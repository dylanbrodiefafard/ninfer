"""Checkpoint access and storage codecs for the Mistral 5 Nano reference forward.

The model mathematics is docs/maintainer/mistral5-nano-model.md; section numbers below refer to
it.
The checkpoint is the Mistral-format `NemoChonk-Nano-95B-A7B-Preview` directory: `params.json` and
the `consolidated-*.safetensors` shards named by `consolidated.safetensors.index.json`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

# OCP E2M1 values by 4-bit code; bit 3 is the sign (spec Section 5.3).
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)  # fmt: skip
_UE8M0_BIAS = 127
_UE8M0_NAN = 255
_E4M3_MAX = 448.0
MX_BLOCK = 32


@dataclass(frozen=True)
class Block:
    """One of the 40 blocks of spec Section 0: a mixer and at most one following FFN.

    `mixer_prefix` holds the mixer's tensors and, for an MoE FFN, the FFN's as well; a dense FFN's
    tensors live under its own sublayer index (`ffn_prefix`).
    """

    index: int
    mixer: str  # "gdp" or "attention"
    ffn: str | None  # None, "dense" or "moe"
    mixer_prefix: str
    ffn_prefix: str | None


def parse_blocks(pattern: str) -> list[Block]:
    """Splits `hybrid_layer_pattern` into blocks (spec Section 0, `common/layer_pattern.py`)."""
    blocks: list[Block] = []
    for match in re.finditer(r"([M*])([-E]?)", pattern):
        mixer_sublayer = match.start()
        mixer = "gdp" if match.group(1) == "M" else "attention"
        ffn = {"": None, "-": "dense", "E": "moe"}[match.group(2)]
        ffn_prefix = None
        if ffn == "dense":
            ffn_prefix = f"layers.{mixer_sublayer + 1}."
        elif ffn == "moe":
            ffn_prefix = f"layers.{mixer_sublayer}."
        blocks.append(Block(len(blocks), mixer, ffn, f"layers.{mixer_sublayer}.", ffn_prefix))
    if "".join(m.group(0) for m in re.finditer(r"[M*][-E]?", pattern)) != pattern:
        raise ValueError(f"unparsable hybrid_layer_pattern: {pattern}")
    return blocks


class Checkpoint:
    """Lazy, read-only tensor access to the safetensors shards."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.params = json.loads((directory / "params.json").read_text())
        index = json.loads((directory / "consolidated.safetensors.index.json").read_text())
        self._shard_of: dict[str, str] = index["weight_map"]
        self._handles = {
            shard: safe_open(str(directory / shard), framework="pt", device="cpu")
            for shard in sorted(set(self._shard_of.values()))
        }
        self.blocks = parse_blocks(self.params["hybrid_layer_pattern"])

    def has(self, name: str) -> bool:
        return name in self._shard_of

    def get(self, name: str, device: torch.device | str = "cpu") -> torch.Tensor:
        """The stored tensor, in its stored dtype, on `device`."""
        return self._handles[self._shard_of[name]].get_tensor(name).to(device)

    def float32(self, name: str, device: torch.device | str) -> torch.Tensor:
        """The stored tensor widened exactly to FP32 (every stored float dtype is exact in FP32)."""
        return self.get(name, device).float()


def decode_mxfp4(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Exact FP32 value of an MXFP4 matrix (spec Section 5.3).

    codes is U8 [rows, K/2] with element 2j in the low nibble of byte j and 2j+1 in the high
    nibble; scales is U8 [rows, K/32] holding UE8M0 exponents with bias 127. Every product
    code * 2^(e-127) is exact in FP32 (subnormal for the smallest exponents, never rounded).
    """
    if codes.dtype != torch.uint8 or scales.dtype != torch.uint8:
        raise TypeError("MXFP4 codes and scales are U8")
    rows, half_k = codes.shape
    k = 2 * half_k
    if scales.shape != (rows, k // MX_BLOCK):
        raise ValueError(
            f"scale shape {tuple(scales.shape)} does not match codes {tuple(codes.shape)}"
        )
    if bool((scales == _UE8M0_NAN).any()):
        raise ValueError("UE8M0 scale 0xFF encodes NaN")
    table = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=codes.device)
    low = table[(codes & 0xF).long()]
    high = table[(codes >> 4).long()]
    values = torch.stack((low, high), dim=-1).reshape(rows, k)
    exponents = (scales.to(torch.int32) - _UE8M0_BIAS).repeat_interleave(MX_BLOCK, dim=1)
    return torch.ldexp(values, exponents)


def ceil_pow2_scale(amax: torch.Tensor) -> torch.Tensor:
    """2^ceil(log2(amax/448)) in FP32, and 1 where amax is zero (spec Sections 3.3, 5.2).

    amax/448 is the FP32 quotient the reference forms; the exponent is taken exactly with frexp,
    so no log2 rounding enters. A zero group's scale is irrelevant: every code of it is zero.
    """
    ratio = amax.float() / _E4M3_MAX
    mantissa, exponent = torch.frexp(ratio)  # ratio = mantissa * 2^exponent, mantissa in [0.5, 1)
    exponent = torch.where(mantissa == 0.5, exponent - 1, exponent)
    scale = torch.ldexp(torch.ones_like(ratio), exponent)
    return torch.where(amax > 0, scale, torch.ones_like(scale))


def quantize_e4m3(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """FP32 value of E4M3FN(clamp(x/scale, +-448)) * scale with round-to-nearest-even codes."""
    codes = (x / scale).clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn)
    return codes.float() * scale


def mxfp8_weight(weight: torch.Tensor, qscale: torch.Tensor) -> torch.Tensor:
    """The served MXFP8 value of a BF16 master weight with its stored power-of-two scales.

    weight is [out, K]; qscale is FP32 [out, K/32] (spec Section 5.2).
    """
    scale = qscale.float().repeat_interleave(MX_BLOCK, dim=1)
    return quantize_e4m3(weight.float(), scale)


def mx_group_quantize(x: torch.Tensor, group: int) -> torch.Tensor:
    """Dynamic FP8 quantization of the last axis in groups of `group` with the ceil-pow2 rule.

    Used for MXFP8 activations (group 32), the FP8 KV cache (group 128) and the indexer's FP8
    query and key rows (group 128). Returns the dequantized FP32 values.
    """
    shape = x.shape
    if shape[-1] % group:
        raise ValueError(f"last axis {shape[-1]} is not a multiple of {group}")
    grouped = x.float().reshape(*shape[:-1], shape[-1] // group, group)
    scale = ceil_pow2_scale(grouped.abs().amax(dim=-1, keepdim=True))
    return quantize_e4m3(grouped, scale).reshape(shape)


def _round_e2m1(x: torch.Tensor) -> torch.Tensor:
    """E2M1 value of x (|x| <= 6 after saturation), rounding to nearest with ties to the even
    code. The representable magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4, 6 with codes 0..7."""
    grid = torch.tensor(_E2M1_VALUES[:8], dtype=torch.float32, device=x.device)
    magnitude = x.abs().clamp(max=6.0)
    distance = (magnitude.unsqueeze(-1) - grid).abs()
    nearest = distance.min(dim=-1, keepdim=True).values
    # among equidistant codes keep the even one; distances are exact in FP32 for these values
    candidates = (distance == nearest) & (torch.arange(8, device=x.device) % 2 == 0)
    candidates |= (distance == nearest) & ~candidates.any(dim=-1, keepdim=True)
    code = candidates.int().argmax(dim=-1)
    return torch.copysign(grid[code], x)


def nvfp4_g16_quantize(x: torch.Tensor) -> torch.Tensor:
    """NInfer's NVFP4-G16 KV codec (include/ninfer/ops/qsa.h, QsaKvFormat::NVFP4G16) applied to
    the last axis: per 16 values, scale = E4M3_rn_satfinite(amax/6) and code =
    E2M1_rn_satfinite(x/scale), every code zero where the scale encodes zero. Returns the
    dequantized FP32 values."""
    shape = x.shape
    if shape[-1] % 16:
        raise ValueError(f"last axis {shape[-1]} is not a multiple of 16")
    grouped = x.float().reshape(*shape[:-1], shape[-1] // 16, 16)
    amax = grouped.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 6.0).clamp(max=_E4M3_MAX).to(torch.float8_e4m3fn).float()
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    values = torch.where(scale > 0, _round_e2m1(grouped / safe) * scale, torch.zeros_like(grouped))
    return values.reshape(shape)
