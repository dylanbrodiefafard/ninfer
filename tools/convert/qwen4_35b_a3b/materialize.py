"""Source tensors and study payloads to stored payloads of `qwen4-35b-a3b` objects.

Every checkpoint transform is an exact move of source words. FP8 objects are the round-to-nearest
encoding of their checkpoint rows (`fp8_rtn_rows`) or, in `gptq` mode, the study's records copied
word for word with only the attention input's query and key rows round-to-nearest. The validator
derives its expected values independently (`validate.py`).
"""

from __future__ import annotations

import sys

import torch

from tools.artifact.container import TensorSpec
from tools.artifact.layouts import encode_direct, encode_fp8_row_scaled
from tools.convert.common.safetensors import ShardReader

from .inventory import (
    BF16,
    FP32,
    I32,
    INDEX_QUERY,
    MOE_CONTROL_ROWS,
    QK_KEYS,
    QSA_HEAD_DIM,
    QSA_HEADS,
    QSA_KV,
    QSA_QUERY,
    ObjectPlan,
    Transform,
)
from .study import Study


def source(reader: ShardReader, name: str, dtype: torch.dtype) -> torch.Tensor:
    tensor = reader.get(name)
    if tensor.dtype != dtype:
        raise ValueError(f"{name}: expected {dtype}, got {tensor.dtype}")
    return tensor


def pack_moe_control(router: torch.Tensor, shared_gate: torch.Tensor) -> torch.Tensor:
    """Router rows 0..255, the shared-expert gate row 256, positive-zero rows 257..287."""

    padding = torch.zeros(
        (MOE_CONTROL_ROWS - router.shape[0] - shared_gate.shape[0], router.shape[1]),
        dtype=router.dtype,
    )
    return torch.cat((router, shared_gate, padding), dim=0)


def int64_words(values: torch.Tensor) -> torch.Tensor:
    """Exact little-endian `(low, high)` I32 word pairs of int64 values."""

    if sys.byteorder != "little":
        raise RuntimeError("int64 word split assumes a little-endian host")
    return values.contiguous().view(torch.int32).reshape(-1, 2)


def materialize(plan: ObjectPlan, reader: ShardReader) -> torch.Tensor:
    """Build the logical stored tensor of one checkpoint-derived plan."""

    spec = plan.spec
    assert isinstance(spec, TensorSpec)
    transform = plan.transform
    if transform is Transform.INT64_WORDS:
        tensor = int64_words(source(reader, plan.sources[0], torch.int64))
    elif transform is Transform.WIDEN_FP32:
        tensor = source(reader, plan.sources[0], torch.bfloat16).to(torch.float32)
    else:
        parts = [source(reader, name, torch.bfloat16) for name in plan.sources]
        if transform is Transform.ROWS:
            tensor = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        elif transform is Transform.INDEX_QUERY:
            tensor = parts[0][:INDEX_QUERY]
        elif transform is Transform.INDEX_KEY:
            tensor = parts[0][INDEX_QUERY:]
        elif transform is Transform.MOE_CONTROL:
            tensor = pack_moe_control(parts[0], parts[1])
        elif transform is Transform.CONV_TAP_MAJOR:
            tensor = parts[0].reshape(parts[0].shape[0], -1).t()
        elif transform is Transform.CONV_TAPS_FASTEST:
            tensor = parts[0].reshape(parts[0].shape[0], -1)
        else:
            raise ValueError(f"{spec.name}: transform {transform} is not a checkpoint transform")
    if tuple(tensor.shape) != spec.shape:
        raise ValueError(f"{spec.name}: source yields {tuple(tensor.shape)}, expected {spec.shape}")
    return tensor.contiguous()


def encode_payload(spec: TensorSpec, tensor: torch.Tensor) -> bytes:
    """The direct-word payload of a checkpoint-derived tensor (BF16, FP32 or I32)."""

    if spec.format not in (BF16, FP32, I32):
        raise ValueError(f"{spec.name}: {spec.format} is not a direct checkpoint format")
    return encode_direct(tensor, spec.format)


def fp8_rtn_rows(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Round-to-nearest FP8 row encoding of BF16 rows `[M,N]`: (E4M3FN codes uint8, BF16 scales).

    Multiplier `BF16(amax / 448)` from an FP32 division, codes `E4M3FN_rne(clamp(x / s, -448,
    448))` with `s` the multiplier in FP32 (1e-30 for an all-zero row), all in FP32 on the CPU
    (contract, Section 3.2).
    """

    if weight.dtype != torch.bfloat16 or weight.dim() != 2:
        raise ValueError("fp8_rtn_rows takes a BF16 matrix")
    values = weight.float()
    scales = (values.abs().amax(dim=-1, keepdim=True) / 448).to(torch.bfloat16)
    divisor = torch.where(scales > 0, scales.float(), torch.full_like(scales.float(), 1e-30))
    codes = (values / divisor).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    return codes, scales.reshape(-1)


def attention_input_rows() -> torch.Tensor:
    """Source row of each `[query, key, gate, value]` row in `q_proj | k_proj | v_proj` order.

    `q_proj` holds 16 heads of `[query 256, gate 256]`; query row `256 h + d` is `q_proj` row
    `512 h + d` and gate row `256 h + d` is `q_proj` row `512 h + 256 + d`.
    """

    heads = torch.arange(QSA_HEADS * 2 * QSA_HEAD_DIM).reshape(QSA_HEADS, 2, QSA_HEAD_DIM)
    query, gate = heads[:, 0].reshape(-1), heads[:, 1].reshape(-1)
    key = torch.arange(2 * QSA_QUERY, 2 * QSA_QUERY + QSA_KV)
    value = key + QSA_KV
    return torch.cat((query, key, gate, value))


def encode_fp8_payload(plan: ObjectPlan, reader: ShardReader, study: Study | None) -> bytes:
    """Stored payload of an FP8 object: round-to-nearest rows, or the study's records when given.

    Study codes and multipliers are copied exactly; the attention input's query and key rows are
    round-to-nearest in both modes.
    """

    spec = plan.spec
    assert isinstance(spec, TensorSpec)
    columns = spec.shape[1]
    if plan.transform is Transform.FP8_ROWS:
        words = []
        for key, name in zip(plan.sources, plan.reference, strict=True):
            if study is None:
                words.append(fp8_rtn_rows(source(reader, name, torch.bfloat16)))
            else:
                rows = reader.metadata([name])[name].shape[0]
                words.append(study.fp8(key, (rows, columns)))
        codes = torch.cat([code for code, _ in words])
        scales = torch.cat([scale for _, scale in words])
        return encode_fp8_row_scaled(codes, scales, spec.shape)
    if plan.transform is Transform.FP8_ATTENTION_INPUT:
        q_name, k_name, v_name = plan.reference
        parts = [
            fp8_rtn_rows(source(reader, q_name, torch.bfloat16)),
            fp8_rtn_rows(source(reader, k_name, torch.bfloat16)),
            fp8_rtn_rows(source(reader, v_name, torch.bfloat16))
            if study is None
            else study.fp8(plan.sources[0], (QSA_KV, columns)),
        ]
        rows = attention_input_rows()
        codes = torch.cat([code for code, _ in parts])[rows]
        scales = torch.cat([scale for _, scale in parts])[rows]
        return encode_fp8_row_scaled(codes, scales, spec.shape)
    raise ValueError(f"{spec.name}: transform {plan.transform} is not an FP8 transform")


__all__ = [
    "QK_KEYS",
    "attention_input_rows",
    "encode_fp8_payload",
    "encode_payload",
    "fp8_rtn_rows",
    "materialize",
]
