"""MXFP8 (`FP8_E4M3FN_G32_UE8M0`) encoding of BF16 checkpoint matrices.

Contract: `docs/maintainer/mistral5-nano-artifact.md`, Section 3. Every 1x32 K block of a row has
the UE8M0 scale byte `s = 127 + ceil(log2(amax / 448))` (`s = 127` for an all-zero block), and
each code is `e4m3_rne(clamp(W / 2^(s - 127), +-448))`. A stored `qscale_weight` must be exactly
`2^(s - 127)`; the converter fails on any block where it is not. The validator re-derives both
independently (`validate.py`).

All arithmetic is on the CPU. `W / 2^(s - 127)` is an exact power-of-two scaling of a BF16 value
in FP32 (a result that underflows FP32's normal range lies far below E4M3FN's smallest subnormal
half-step, 2^-10, so it encodes to signed zero either way), and PyTorch's FP32 to `float8_e4m3fn`
conversion rounds a finite value within +-448 to nearest, ties to even.
"""

from __future__ import annotations

import torch

GROUP = 32
E4M3_MAX = 448.0
SCALE_MIN = 10
SCALE_MAX = 246
_UE8M0_BIAS = 127


class Mxfp8Error(ValueError):
    """A matrix cannot be encoded under the contract's MXFP8 rule."""


def _grouped(weight: torch.Tensor) -> torch.Tensor:
    rows, columns = weight.shape
    return weight.float().reshape(rows, columns // GROUP, GROUP)


def rule_scale_bytes(weight: torch.Tensor) -> torch.Tensor:
    """The ceil-power-of-two UE8M0 scale byte of every 1x32 block, as int32 ``[N, K / 32]``.

    `amax / 448` is rounded to FP32; it is never rounded onto a power of two, because a BF16
    `amax` has an 8-bit significand `m` and `m / 7` is within `1 / 7` of a power of two only when
    it equals one exactly. Its exact exponent comes from `frexp`, so no `log2` rounding enters.
    """

    amax = _grouped(weight).abs().amax(dim=-1)
    mantissa, exponent = torch.frexp(amax / E4M3_MAX)  # ratio = mantissa * 2^exponent
    ceil_log2 = torch.where(mantissa == 0.5, exponent - 1, exponent)
    return torch.where(amax > 0, _UE8M0_BIAS + ceil_log2, _UE8M0_BIAS).to(torch.int32)


def stored_scale_bytes(qscale: torch.Tensor, name: str) -> torch.Tensor:
    """The UE8M0 bytes of an FP32 `qscale_weight`, which must hold only powers of two."""

    if qscale.dtype != torch.float32:
        raise Mxfp8Error(f"{name}: qscale_weight must be FP32, got {qscale.dtype}")
    mantissa, exponent = torch.frexp(qscale)
    if not bool(((mantissa == 0.5) & torch.isfinite(qscale)).all()):
        raise Mxfp8Error(f"{name}: qscale_weight holds a value that is not a power of two")
    return (_UE8M0_BIAS + exponent - 1).to(torch.int32)


def encode(
    weight: torch.Tensor, qscale: torch.Tensor | None, name: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """E4M3FN codes uint8 ``[N, K]`` and UE8M0 scale bytes uint8 ``[N, K / 32]`` of a BF16 matrix.

    With `qscale` (FP32 ``[N, K / 32]``) the stored scales are used after checking that each equals
    the rule's. Raises `Mxfp8Error` on a mismatch or on a scale outside ``[10, 246]``.
    """

    if weight.dtype != torch.bfloat16 or weight.dim() != 2 or weight.shape[1] % GROUP:
        raise Mxfp8Error(f"{name}: expected a BF16 matrix with K divisible by {GROUP}")
    scales = rule_scale_bytes(weight)
    if qscale is not None:
        if tuple(qscale.shape) != tuple(scales.shape):
            raise Mxfp8Error(
                f"{name}: qscale_weight shape {tuple(qscale.shape)} is not {tuple(scales.shape)}"
            )
        stored = stored_scale_bytes(qscale, name)
        mismatch = stored != scales
        if bool(mismatch.any()):
            row, group = (int(index) for index in mismatch.nonzero()[0])
            raise Mxfp8Error(
                f"{name}: {int(mismatch.sum())} stored scales differ from the ceil-power-of-two "
                f"rule; first at row {row}, group {group}: stored {int(stored[row, group])}, "
                f"rule {int(scales[row, group])}"
            )
    out_of_range = (scales < SCALE_MIN) | (scales > SCALE_MAX)
    if bool(out_of_range.any()):
        raise Mxfp8Error(
            f"{name}: {int(out_of_range.sum())} scale bytes outside [{SCALE_MIN}, {SCALE_MAX}] "
            f"(range {int(scales.min())}..{int(scales.max())})"
        )
    # 2^(127 - s) built from its FP32 exponent field; s in [10, 246] keeps it a normal number.
    inverse = ((2 * _UE8M0_BIAS - scales) << 23).view(torch.float32).unsqueeze(-1)
    scaled = _grouped(weight) * inverse
    codes = scaled.clamp_(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8)
    return codes.reshape(weight.shape), scales.to(torch.uint8)
