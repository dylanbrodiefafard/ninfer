"""Closed registry of persistent NInfer tensor numeric formats."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from types import MappingProxyType
from typing import TypeAlias


@dataclass(frozen=True, slots=True)
class DirectFormat:
    """One fixed-width word per logical tensor element."""

    name: str
    word_bytes: int


@dataclass(frozen=True, slots=True)
class QuantFormat:
    """Signed grouped codes with one binary16 multiplier per group."""

    name: str
    bits: int
    group_size: int
    qmin: int
    qmax: int


@dataclass(frozen=True, slots=True)
class Nvfp4Format:
    """E2M1 weights with one E4M3FN scale word per K-axis group."""

    name: str
    group_size: int


@dataclass(frozen=True, slots=True)
class Fp8RowFormat:
    """E4M3FN weights with one BF16 multiplier per logical row."""

    name: str


@dataclass(frozen=True, slots=True)
class ExpertCodeFormat:
    """FP4 routed-expert codes with one E4M3FN scale per K group and an external multiplier.

    ``code_bits`` is 4 for native E2M1 nibbles and 3 for indices into an external eight-entry
    E2M1 book. The per-matrix FP32 multiplier and the book are separate model-role tensors.
    """

    name: str
    code_bits: int
    group_size: int


@dataclass(frozen=True, slots=True)
class GgmlBlockFormat:
    """A GGUF weight codec admitted exactly: fixed-size blocks of ``block_elems`` K-consecutive
    weights, each ``block_bytes`` long, whose bit fields and normative values are those of ggml
    (``tensor-formats.md`` Section 3.6)."""

    name: str
    block_bytes: int
    block_elems: int


@dataclass(frozen=True, slots=True)
class MicroscalingFormat:
    """A format whose scale is one power of two per ``group_size`` K-consecutive weights, each
    weight a ``code_bits``-bit code: an OCP element (``tensor-formats.md`` Section 3.7) or an index
    into one of the format's fixed books (Section 3.8)."""

    name: str
    code_bits: int
    group_size: int


@dataclass(frozen=True, slots=True)
class VectorBookFormat:
    """Vector-coded weights (``tensor-formats.md`` Section 3.9): each ``code_bits``-bit code selects
    ``code_weights`` K-consecutive weights from the book of their ``group_size`` weights."""

    name: str
    code_bits: int
    code_weights: int
    group_size: int


NumericFormat: TypeAlias = (
    DirectFormat
    | QuantFormat
    | Nvfp4Format
    | Fp8RowFormat
    | ExpertCodeFormat
    | GgmlBlockFormat
    | MicroscalingFormat
    | VectorBookFormat
)


BF16 = DirectFormat("BF16", 2)
FP32 = DirectFormat("FP32", 4)
I32 = DirectFormat("I32", 4)

Q4G64_F16S = QuantFormat("Q4G64_F16S", 4, 64, -8, 7)
Q5G64_F16S = QuantFormat("Q5G64_F16S", 5, 64, -16, 15)
Q6G64_F16S = QuantFormat("Q6G64_F16S", 6, 64, -32, 31)
W8G32_F16S = QuantFormat("W8G32_F16S", 8, 32, -127, 127)
NVFP4 = Nvfp4Format("NVFP4", 16)
FP8_E4M3FN_ROW_BF16S = Fp8RowFormat("FP8_E4M3FN_ROW_BF16S")
F3G32_E4M3FN = ExpertCodeFormat("F3G32_E4M3FN", 3, 32)
E2M1G16_E4M3FN = ExpertCodeFormat("E2M1G16_E4M3FN", 4, 16)
GGML_IQ1_M = GgmlBlockFormat("GGML_IQ1_M", 56, 256)
GGML_IQ2_XXS = GgmlBlockFormat("GGML_IQ2_XXS", 66, 256)
GGML_IQ2_XS = GgmlBlockFormat("GGML_IQ2_XS", 74, 256)
GGML_Q5_K = GgmlBlockFormat("GGML_Q5_K", 176, 256)
MXFP4_E2M1 = MicroscalingFormat("MXFP4_E2M1", 4, 32)
MXB3_BOOK64 = MicroscalingFormat("MXB3_BOOK64", 3, 32)
VQ4B6_BOOK32 = VectorBookFormat("VQ4B6_BOOK32", 6, 4, 32)
VQ4B7_BOOK16 = VectorBookFormat("VQ4B7_BOOK16", 7, 4, 32)


DIRECT_FORMATS = MappingProxyType({item.name: item for item in (BF16, FP32, I32)})
QUANT_FORMATS = MappingProxyType(
    {item.name: item for item in (Q4G64_F16S, Q5G64_F16S, Q6G64_F16S, W8G32_F16S)}
)
NVFP4_FORMATS = MappingProxyType({NVFP4.name: NVFP4})
FP8_ROW_FORMATS = MappingProxyType({FP8_E4M3FN_ROW_BF16S.name: FP8_E4M3FN_ROW_BF16S})
EXPERT_CODE_FORMATS = MappingProxyType({item.name: item for item in (F3G32_E4M3FN, E2M1G16_E4M3FN)})
GGML_BLOCK_FORMATS = MappingProxyType(
    {item.name: item for item in (GGML_IQ1_M, GGML_IQ2_XXS, GGML_IQ2_XS, GGML_Q5_K)}
)
MICROSCALING_FORMATS = MappingProxyType({item.name: item for item in (MXFP4_E2M1, MXB3_BOOK64)})
VECTOR_BOOK_FORMATS = MappingProxyType({item.name: item for item in (VQ4B6_BOOK32, VQ4B7_BOOK16)})
NUMERIC_FORMATS = MappingProxyType(
    {
        **DIRECT_FORMATS,
        **QUANT_FORMATS,
        **NVFP4_FORMATS,
        **FP8_ROW_FORMATS,
        **EXPERT_CODE_FORMATS,
        **GGML_BLOCK_FORMATS,
        **MICROSCALING_FORMATS,
        **VECTOR_BOOK_FORMATS,
    }
)


_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def decode_e2m1_word(word: int) -> float:
    """Decode one exact four-bit E2M1 word, including signed zero."""

    if type(word) is not int or not 0 <= word <= 0xF:
        raise ValueError("E2M1 word must be an integer in [0, 15]")
    magnitude = _E2M1_MAGNITUDES[word & 0x7]
    return math.copysign(magnitude, -1.0 if word & 0x8 else 1.0)


def decode_e4m3fn_word(word: int) -> float:
    """Decode one exact eight-bit E4M3FN word."""

    if type(word) is not int or not 0 <= word <= 0xFF:
        raise ValueError("E4M3FN word must be an integer in [0, 255]")
    sign = -1.0 if word & 0x80 else 1.0
    exponent = (word >> 3) & 0xF
    fraction = word & 0x7
    if exponent == 0:
        if fraction == 0:
            return math.copysign(0.0, sign)
        return sign * fraction * (2.0**-9)
    if exponent == 0xF and fraction == 0x7:
        return math.copysign(math.nan, sign)
    return sign * (1.0 + fraction / 8.0) * (2.0 ** (exponent - 7))


def valid_nvfp4_scale_word(word: int) -> bool:
    """Return whether *word* is an admitted nonnegative finite E4M3FN scale."""

    return type(word) is int and 0 <= word <= 0xFF and word & 0x80 == 0 and word != 0x7F


def valid_fp8_weight_word(word: int) -> bool:
    """Return whether *word* is a finite E4M3FN weight code."""

    return type(word) is int and 0 <= word <= 0xFF and (word & 0x7F) != 0x7F


def valid_fp8_row_scale_word(word: int) -> bool:
    """Return whether *word* is a nonnegative finite BF16 multiplier."""

    if type(word) is not int or not 0 <= word <= 0xFFFF or word & 0x8000:
        return False
    value = struct.unpack("<f", struct.pack("<I", word << 16))[0]
    return math.isfinite(value)


def valid_positive_fp32_word(word: int) -> bool:
    """Return whether an IEEE binary32 word represents a finite positive value."""

    if type(word) is not int or not 0 <= word <= 0xFFFFFFFF:
        return False
    value = struct.unpack("<f", struct.pack("<I", word))[0]
    return math.isfinite(value) and value > 0.0


def get_format(name: str) -> NumericFormat:
    """Return the registered format named *name*."""

    try:
        return NUMERIC_FORMATS[name]
    except KeyError:
        raise ValueError(f"unknown numeric format: {name!r}") from None


__all__ = [
    "BF16",
    "DIRECT_FORMATS",
    "E2M1G16_E4M3FN",
    "EXPERT_CODE_FORMATS",
    "F3G32_E4M3FN",
    "FP8_E4M3FN_ROW_BF16S",
    "FP8_ROW_FORMATS",
    "FP32",
    "GGML_BLOCK_FORMATS",
    "GGML_IQ1_M",
    "GGML_IQ2_XS",
    "GGML_IQ2_XXS",
    "GGML_Q5_K",
    "I32",
    "MICROSCALING_FORMATS",
    "MXB3_BOOK64",
    "MXFP4_E2M1",
    "NUMERIC_FORMATS",
    "NVFP4",
    "NVFP4_FORMATS",
    "Q4G64_F16S",
    "Q5G64_F16S",
    "Q6G64_F16S",
    "QUANT_FORMATS",
    "VECTOR_BOOK_FORMATS",
    "VQ4B6_BOOK32",
    "VQ4B7_BOOK16",
    "W8G32_F16S",
    "DirectFormat",
    "ExpertCodeFormat",
    "Fp8RowFormat",
    "GgmlBlockFormat",
    "MicroscalingFormat",
    "NumericFormat",
    "Nvfp4Format",
    "QuantFormat",
    "VectorBookFormat",
    "decode_e2m1_word",
    "decode_e4m3fn_word",
    "get_format",
    "valid_fp8_row_scale_word",
    "valid_fp8_weight_word",
    "valid_nvfp4_scale_word",
    "valid_positive_fp32_word",
]
