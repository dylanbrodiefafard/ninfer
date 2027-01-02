"""Persistent tensor layouts shared by NInfer converters and reference models.

This module maps already-selected numeric words to their registered byte layout.
It deliberately does not quantize floating-point source weights or assign model
roles to tensors.
"""

from __future__ import annotations

import operator
import struct
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from math import prod
from types import MappingProxyType
from typing import TypeAlias

import torch

from .numeric import (
    DirectFormat,
    ExpertCodeFormat,
    Fp8RowFormat,
    Mxfp4ExpertFormat,
    Mxfp8Format,
    NumericFormat,
    Nvfp4Format,
    QuantFormat,
    get_format,
    valid_positive_fp32_word,
)

PLANE_ALIGNMENT = 256
K_ALIGNMENT = 128
_PACK_TEMP_BYTES = 4 * 1024 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class Layout:
    name: str
    alignment: int
    formats: frozenset[str]


@dataclass(frozen=True, slots=True)
class RowSplitGeometry:
    n: int
    k: int
    k_pad: int
    groups_per_row: int
    base_bytes_per_group: int
    high_bytes_per_group: int
    base_row_bytes: int
    high_row_bytes: int
    scale_row_bytes: int
    base_offset: int
    base_bytes: int
    high_offset: int
    high_bytes: int
    scale_offset: int
    scale_bytes: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class BlockScaleGeometry:
    n: int
    k: int
    groups_per_row: int
    k_tiles: int
    code_plane_bytes: int
    scale_plane_offset: int
    scale_plane_bytes: int
    weight_divisor_offset: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class ExpertTilesGeometry:
    """Byte geometry of ``moe-expert-tiles-v1`` for ``[experts, hidden, intermediate]``."""

    experts: int
    hidden: int
    intermediate: int
    code_bits: int
    group_size: int
    gate_up_tiles: int
    gate_up_k_chunks: int
    down_tiles: int
    down_k_chunks: int
    chunk_bytes: int
    record_bytes: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class RowScaleGeometry:
    n: int
    k: int
    code_plane_bytes: int
    scale_plane_offset: int
    scale_plane_bytes: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class RowGroupScaleGeometry:
    """Byte geometry of ``row-group-scale-v1`` for ``[n, k]``."""

    n: int
    k: int
    groups_per_row: int
    code_plane_bytes: int
    scale_plane_offset: int
    scale_plane_bytes: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class UngatedExpertTilesGeometry:
    """Byte geometry of ``moe-expert-tiles-ungated-v2`` for ``[experts, hidden, intermediate]``."""

    experts: int
    hidden: int
    intermediate: int
    up_tiles: int
    up_k_chunks: int
    down_tiles: int
    down_k_chunks: int
    chunk_bytes: int
    record_bytes: int
    payload_bytes: int


Plane: TypeAlias = bytes | bytearray | memoryview | torch.Tensor
Payload: TypeAlias = bytes | bytearray | memoryview | torch.Tensor


@dataclass(frozen=True, slots=True)
class RowPlanes:
    """Three plane spans for one or more rows, without inter-plane padding."""

    base: Plane
    high: Plane
    scale: Plane
    rows: int


CONTIGUOUS_LE_V1 = Layout("contiguous-le-v1", 256, frozenset(("BF16", "FP32", "I32")))
ROW_SPLIT_K128_V1 = Layout(
    "row-split-k128-v1",
    256,
    frozenset(("Q4G64_F16S", "Q5G64_F16S", "Q6G64_F16S", "W8G32_F16S")),
)
BLOCKSCALE_K16_M128X4_V1 = Layout(
    "blockscale-k16-m128x4-v1",
    256,
    frozenset(("NVFP4",)),
)
ROW_SCALE_V1 = Layout(
    "row-scale-v1",
    256,
    frozenset(("FP8_E4M3FN_ROW_BF16S",)),
)
MOE_EXPERT_TILES_V1 = Layout(
    "moe-expert-tiles-v1",
    256,
    frozenset(("F3G32_E4M3FN", "E2M1G16_E4M3FN")),
)
ROW_GROUP_SCALE_V1 = Layout(
    "row-group-scale-v1",
    256,
    frozenset(("FP8_E4M3FN_G32_UE8M0",)),
)
# Ungated expert records are read one at a time with O_DIRECT, so the bank starts on a 4096-byte
# block.
MOE_EXPERT_TILES_UNGATED_V2 = Layout(
    "moe-expert-tiles-ungated-v2",
    4096,
    frozenset(("E2M1G32_UE8M0",)),
)

LAYOUTS = MappingProxyType(
    {
        layout.name: layout
        for layout in (
            CONTIGUOUS_LE_V1,
            ROW_SPLIT_K128_V1,
            BLOCKSCALE_K16_M128X4_V1,
            ROW_SCALE_V1,
            MOE_EXPERT_TILES_V1,
            ROW_GROUP_SCALE_V1,
            MOE_EXPERT_TILES_UNGATED_V2,
        )
    }
)


def align_up(value: int, alignment: int) -> int:
    if value < 0 or alignment <= 0:
        raise ValueError("align_up requires a nonnegative value and positive alignment")
    return (value + alignment - 1) // alignment * alignment


def get_layout(name: str) -> Layout:
    try:
        return LAYOUTS[name]
    except KeyError:
        raise ValueError(f"unknown tensor layout: {name!r}") from None


def _format(value: str | NumericFormat) -> NumericFormat:
    if isinstance(value, str):
        return get_format(value)
    registered = get_format(value.name)
    if value != registered:
        raise ValueError(f"numeric format does not match registered {value.name!r}")
    return registered


def _layout(value: str | Layout) -> Layout:
    if isinstance(value, str):
        return get_layout(value)
    registered = get_layout(value.name)
    if value != registered:
        raise ValueError(f"layout does not match registered {value.name!r}")
    return registered


def _shape(value: Sequence[int], *, rank: int | None = None) -> tuple[int, ...]:
    dims = []
    for dim in value:
        if isinstance(dim, bool):
            raise ValueError("shape dimensions must be positive integers")
        try:
            item = operator.index(dim)
        except TypeError:
            raise ValueError("shape dimensions must be positive integers") from None
        if item <= 0:
            raise ValueError("shape dimensions must be positive integers")
        dims.append(item)
    result = tuple(dims)
    if rank is not None and len(result) != rank:
        raise ValueError(f"layout requires rank {rank}, got rank {len(result)}")
    return result


def row_split_geometry(format: str | QuantFormat, shape: Sequence[int]) -> RowSplitGeometry:
    spec = _format(format)
    if not isinstance(spec, QuantFormat):
        raise ValueError("row-split-k128-v1 requires a grouped quantized format")
    n, k = _shape(shape, rank=2)
    k_pad = align_up(k, K_ALIGNMENT)
    groups_per_row = k_pad // spec.group_size
    base_bytes_per_group = spec.group_size if spec.bits == 8 else spec.group_size // 2
    high_bytes_per_group = 0 if spec.bits in (4, 8) else spec.group_size * (spec.bits - 4) // 8
    base_row_bytes = groups_per_row * base_bytes_per_group
    high_row_bytes = groups_per_row * high_bytes_per_group
    scale_row_bytes = groups_per_row * 2
    base_bytes = n * base_row_bytes
    high_bytes = n * high_row_bytes
    scale_bytes = n * scale_row_bytes
    high_offset = align_up(base_bytes, PLANE_ALIGNMENT)
    scale_offset = high_offset + align_up(high_bytes, PLANE_ALIGNMENT)
    return RowSplitGeometry(
        n=n,
        k=k,
        k_pad=k_pad,
        groups_per_row=groups_per_row,
        base_bytes_per_group=base_bytes_per_group,
        high_bytes_per_group=high_bytes_per_group,
        base_row_bytes=base_row_bytes,
        high_row_bytes=high_row_bytes,
        scale_row_bytes=scale_row_bytes,
        base_offset=0,
        base_bytes=base_bytes,
        high_offset=high_offset,
        high_bytes=high_bytes,
        scale_offset=scale_offset,
        scale_bytes=scale_bytes,
        payload_bytes=scale_offset + scale_bytes,
    )


def block_scale_geometry(format: str | Nvfp4Format, shape: Sequence[int]) -> BlockScaleGeometry:
    spec = _format(format)
    if not isinstance(spec, Nvfp4Format):
        raise ValueError("blockscale-k16-m128x4-v1 requires NVFP4")
    n, k = _shape(shape, rank=2)
    if n % 128 != 0 or k % 64 != 0:
        raise ValueError(
            "blockscale-k16-m128x4-v1 requires N divisible by 128 and K divisible by 64"
        )
    code_plane_bytes = n * k // 2
    scale_plane_offset = align_up(code_plane_bytes, PLANE_ALIGNMENT)
    scale_plane_bytes = n * k // spec.group_size
    weight_divisor_offset = scale_plane_offset + scale_plane_bytes
    return BlockScaleGeometry(
        n=n,
        k=k,
        groups_per_row=k // spec.group_size,
        k_tiles=k // 64,
        code_plane_bytes=code_plane_bytes,
        scale_plane_offset=scale_plane_offset,
        scale_plane_bytes=scale_plane_bytes,
        weight_divisor_offset=weight_divisor_offset,
        payload_bytes=weight_divisor_offset + 4,
    )


def row_scale_geometry(format: str | Fp8RowFormat, shape: Sequence[int]) -> RowScaleGeometry:
    spec = _format(format)
    if not isinstance(spec, Fp8RowFormat):
        raise ValueError("row-scale-v1 requires a row-scaled FP8 format")
    n, k = _shape(shape, rank=2)
    code_plane_bytes = n * k
    scale_plane_offset = align_up(code_plane_bytes, PLANE_ALIGNMENT)
    scale_plane_bytes = n * 2
    return RowScaleGeometry(
        n=n,
        k=k,
        code_plane_bytes=code_plane_bytes,
        scale_plane_offset=scale_plane_offset,
        scale_plane_bytes=scale_plane_bytes,
        payload_bytes=scale_plane_offset + scale_plane_bytes,
    )


# row-group-scale-v1 requires K to be a multiple of 256, so every row's scale bytes start 8-byte
# aligned within the scale plane, and the code plane's N*K bytes end on a 256-byte boundary: the
# scale plane at align_up(N*K, 256) follows the codes without a gap.
ROW_GROUP_SCALE_K_ALIGNMENT = 256


def row_group_scale_geometry(
    format: str | Mxfp8Format, shape: Sequence[int]
) -> RowGroupScaleGeometry:
    spec = _format(format)
    if not isinstance(spec, Mxfp8Format):
        raise ValueError("row-group-scale-v1 requires an MXFP8 format")
    n, k = _shape(shape, rank=2)
    if k % ROW_GROUP_SCALE_K_ALIGNMENT:
        raise ValueError(
            f"row-group-scale-v1 requires K divisible by {ROW_GROUP_SCALE_K_ALIGNMENT}"
        )
    code_plane_bytes = n * k
    scale_plane_offset = align_up(code_plane_bytes, PLANE_ALIGNMENT)
    scale_plane_bytes = n * (k // spec.group_size)
    return RowGroupScaleGeometry(
        n=n,
        k=k,
        groups_per_row=k // spec.group_size,
        code_plane_bytes=code_plane_bytes,
        scale_plane_offset=scale_plane_offset,
        scale_plane_bytes=scale_plane_bytes,
        payload_bytes=scale_plane_offset + scale_plane_bytes,
    )


# moe-expert-tiles-v1 chunk geometry. A chunk covers 32 matrix rows and 128 consecutive K; lane
# L = 4 g + c of a chunk owns rows g + 8 k (k in [0,4)) and K offsets 32 c .. 32 c + 31. A gate|up
# chunk holds 16 gate rows then the 16 up rows of the same intermediate indices.
EXPERT_CHUNK_ROWS = 32
EXPERT_CHUNK_K = 128
EXPERT_GATE_UP_TILE_ROWS = 16
EXPERT_CHUNK_LANES = 32
F3_UNIT_CODES = 32


def _expert_chunk_bytes(spec: ExpertCodeFormat) -> int:
    """Bytes of one chunk: its E4M3FN scale words, then its codes."""

    elements = EXPERT_CHUNK_ROWS * EXPERT_CHUNK_K
    return elements // spec.group_size + elements * spec.code_bits // 8


def expert_tiles_geometry(
    format: str | ExpertCodeFormat, shape: Sequence[int]
) -> ExpertTilesGeometry:
    spec = _format(format)
    if not isinstance(spec, ExpertCodeFormat):
        raise ValueError("moe-expert-tiles-v1 requires F3G32_E4M3FN or E2M1G16_E4M3FN")
    experts, hidden, intermediate = _shape(shape, rank=3)
    if hidden % EXPERT_CHUNK_K or intermediate % EXPERT_CHUNK_K:
        raise ValueError("moe-expert-tiles-v1 requires hidden and intermediate divisible by 128")
    gate_up_tiles = intermediate // EXPERT_GATE_UP_TILE_ROWS
    gate_up_k_chunks = hidden // EXPERT_CHUNK_K
    down_tiles = hidden // EXPERT_CHUNK_ROWS
    down_k_chunks = intermediate // EXPERT_CHUNK_K
    chunk_bytes = _expert_chunk_bytes(spec)
    chunks = gate_up_tiles * gate_up_k_chunks + down_tiles * down_k_chunks
    record_bytes = align_up(chunks * chunk_bytes, PLANE_ALIGNMENT)
    return ExpertTilesGeometry(
        experts=experts,
        hidden=hidden,
        intermediate=intermediate,
        code_bits=spec.code_bits,
        group_size=spec.group_size,
        gate_up_tiles=gate_up_tiles,
        gate_up_k_chunks=gate_up_k_chunks,
        down_tiles=down_tiles,
        down_k_chunks=down_k_chunks,
        chunk_bytes=chunk_bytes,
        record_bytes=record_bytes,
        payload_bytes=experts * record_bytes,
    )


# moe-expert-tiles-ungated-v2 up chunk: 128 UE8M0 scale bytes (one per local row and 32 K), then
# 32 x 128 E2M1 codes, two per byte. The down plane takes the same bytes per 32 x 128 elements.
UNGATED_EXPERT_CHUNK_BYTES = EXPERT_CHUNK_ROWS * EXPERT_CHUNK_K // 32 + (
    EXPERT_CHUNK_ROWS * EXPERT_CHUNK_K // 2
)
_UNGATED_CODE_OFFSET = EXPERT_CHUNK_ROWS * EXPERT_CHUNK_K // 32
# Rows of one group of the down plane, whose codes of one column are contiguous.
UNGATED_DOWN_GROUP_ROWS = 128


def ungated_expert_tiles_geometry(
    format: str | Mxfp4ExpertFormat, shape: Sequence[int]
) -> UngatedExpertTilesGeometry:
    spec = _format(format)
    if not isinstance(spec, Mxfp4ExpertFormat):
        raise ValueError("moe-expert-tiles-ungated-v2 requires E2M1G32_UE8M0")
    experts, hidden, intermediate = _shape(shape, rank=3)
    if hidden % EXPERT_CHUNK_K or intermediate % EXPERT_CHUNK_K:
        raise ValueError(
            "moe-expert-tiles-ungated-v2 requires hidden and intermediate divisible by 128"
        )
    up_tiles = intermediate // EXPERT_CHUNK_ROWS
    up_k_chunks = hidden // EXPERT_CHUNK_K
    down_tiles = hidden // EXPERT_CHUNK_ROWS
    down_k_chunks = intermediate // EXPERT_CHUNK_K
    chunks = up_tiles * up_k_chunks + down_tiles * down_k_chunks
    record_bytes = align_up(chunks * UNGATED_EXPERT_CHUNK_BYTES, PLANE_ALIGNMENT)
    return UngatedExpertTilesGeometry(
        experts=experts,
        hidden=hidden,
        intermediate=intermediate,
        up_tiles=up_tiles,
        up_k_chunks=up_k_chunks,
        down_tiles=down_tiles,
        down_k_chunks=down_k_chunks,
        chunk_bytes=UNGATED_EXPERT_CHUNK_BYTES,
        record_bytes=record_bytes,
        payload_bytes=experts * record_bytes,
    )


def encoded_size(
    layout: str | Layout,
    format: str | NumericFormat,
    shape: Sequence[int],
) -> int:
    layout_spec = _layout(layout)
    numeric_spec = _format(format)
    if numeric_spec.name not in layout_spec.formats:
        raise ValueError(
            f"layout {layout_spec.name!r} does not accept format {numeric_spec.name!r}"
        )
    if layout_spec is CONTIGUOUS_LE_V1:
        if not isinstance(numeric_spec, DirectFormat):
            raise ValueError("contiguous-le-v1 requires a direct format")
        dims = _shape(shape)
        if len(dims) > 16:
            raise ValueError("contiguous-le-v1 supports rank 0 through 16")
        return prod(dims) * numeric_spec.word_bytes
    if layout_spec is ROW_SPLIT_K128_V1:
        if not isinstance(numeric_spec, QuantFormat):
            raise ValueError("row-split-k128-v1 requires a grouped quantized format")
        return row_split_geometry(numeric_spec, shape).payload_bytes
    if layout_spec is BLOCKSCALE_K16_M128X4_V1:
        if not isinstance(numeric_spec, Nvfp4Format):
            raise ValueError("blockscale-k16-m128x4-v1 requires NVFP4")
        return block_scale_geometry(numeric_spec, shape).payload_bytes
    if layout_spec is ROW_SCALE_V1:
        if not isinstance(numeric_spec, Fp8RowFormat):
            raise ValueError("row-scale-v1 requires a row-scaled FP8 format")
        return row_scale_geometry(numeric_spec, shape).payload_bytes
    if layout_spec is MOE_EXPERT_TILES_V1:
        if not isinstance(numeric_spec, ExpertCodeFormat):
            raise ValueError("moe-expert-tiles-v1 requires an expert code format")
        return expert_tiles_geometry(numeric_spec, shape).payload_bytes
    if layout_spec is ROW_GROUP_SCALE_V1:
        if not isinstance(numeric_spec, Mxfp8Format):
            raise ValueError("row-group-scale-v1 requires an MXFP8 format")
        return row_group_scale_geometry(numeric_spec, shape).payload_bytes
    if layout_spec is MOE_EXPERT_TILES_UNGATED_V2:
        if not isinstance(numeric_spec, Mxfp4ExpertFormat):
            raise ValueError("moe-expert-tiles-ungated-v2 requires an MXFP4 expert format")
        return ungated_expert_tiles_geometry(numeric_spec, shape).payload_bytes
    raise ValueError(f"unsupported tensor layout: {layout_spec.name!r}")


_DIRECT_DTYPES = {
    "BF16": torch.bfloat16,
    "FP32": torch.float32,
    "I32": torch.int32,
}


def encode_direct(tensor: torch.Tensor, format: str | DirectFormat) -> bytes:
    """Encode exact direct-format words; implicit dtype conversion is forbidden."""

    spec = _format(format)
    if not isinstance(spec, DirectFormat):
        raise ValueError("direct encoding requires BF16, FP32, or I32")
    expected_dtype = _DIRECT_DTYPES[spec.name]
    if tensor.dtype != expected_dtype:
        raise TypeError(f"{spec.name} encoding requires {expected_dtype}, got {tensor.dtype}")
    if tensor.dim() > 16 or any(dim <= 0 for dim in tensor.shape):
        raise ValueError("contiguous-le-v1 requires rank 0..16 with positive dimensions")
    host = tensor.detach().contiguous().cpu().reshape(-1)
    raw = host.view(torch.uint8).reshape(host.numel(), spec.word_bytes)
    if sys.byteorder != "little":
        raw = raw.flip(1)
    return raw.reshape(-1).numpy().tobytes()


def _payload_length(payload: Payload) -> int:
    if isinstance(payload, torch.Tensor):
        if payload.dtype != torch.uint8 or payload.dim() != 1 or not payload.is_contiguous():
            raise TypeError("tensor payloads must be contiguous one-dimensional uint8 tensors")
        return payload.numel()
    return memoryview(payload).nbytes


def _payload_tensor(payload: Payload, device: torch.device) -> torch.Tensor:
    if isinstance(payload, torch.Tensor):
        _payload_length(payload)
        return payload if payload.device == device else payload.to(device)
    raw = bytearray(payload)
    if not raw:
        return torch.empty(0, dtype=torch.uint8, device=device)
    host = torch.frombuffer(raw, dtype=torch.uint8)
    return host if device.type == "cpu" else host.to(device)


def decode_direct(
    payload: Payload,
    format: str | DirectFormat,
    shape: Sequence[int],
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Decode exact direct-format words into their registered torch dtype."""

    spec = _format(format)
    if not isinstance(spec, DirectFormat):
        raise ValueError("direct decoding requires BF16, FP32, or I32")
    dims = _shape(shape)
    if len(dims) > 16:
        raise ValueError("contiguous-le-v1 supports rank 0 through 16")
    expected = prod(dims) * spec.word_bytes
    if _payload_length(payload) != expected:
        raise ValueError(
            f"direct payload has {_payload_length(payload)} bytes, expected {expected}"
        )
    target = torch.device(device)
    raw = _payload_tensor(payload, target)
    if sys.byteorder != "little" and target.type == "cpu":
        raw = raw.reshape(-1, spec.word_bytes).flip(1).contiguous().reshape(-1)
    return raw.view(_DIRECT_DTYPES[spec.name]).reshape(dims)


def _exact_uint8_matrix(tensor: torch.Tensor, shape: tuple[int, int], label: str) -> torch.Tensor:
    if tensor.dtype != torch.uint8 or tuple(tensor.shape) != shape:
        raise TypeError(f"{label} must be uint8 with shape {shape}")
    return tensor.detach().contiguous().cpu()


def _exact_bf16_vector(tensor: torch.Tensor, length: int, label: str) -> torch.Tensor:
    if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != (length,):
        raise TypeError(f"{label} must be BF16 with shape ({length},)")
    return tensor.detach().contiguous().cpu()


def _validate_fp8_row_words(codes: torch.Tensor, scales: torch.Tensor) -> None:
    if bool(((codes & 0x7F) == 0x7F).any()):
        raise ValueError("row-scaled FP8 codes must be finite E4M3FN words")
    scale_words = scales.view(torch.int16).to(torch.int32) & 0xFFFF
    invalid_scales = ((scale_words & 0x8000) != 0) | ((scale_words & 0x7F80) == 0x7F80)
    if bool(invalid_scales.any()):
        raise ValueError("row-scaled FP8 scales must be nonnegative finite BF16 words")
    zero_scale = scale_words == 0
    nonzero_code = (codes & 0x7F) != 0
    if bool((zero_scale.unsqueeze(1) & nonzero_code).any()):
        raise ValueError("a zero row scale requires only signed-zero FP8 codes")


def encode_fp8_row_scaled(
    code_words: torch.Tensor,
    row_scales: torch.Tensor,
    shape: Sequence[int],
) -> bytes:
    """Encode exact E4M3FN code words and BF16 row multipliers."""

    geometry = row_scale_geometry("FP8_E4M3FN_ROW_BF16S", shape)
    codes = _exact_uint8_matrix(
        code_words,
        (geometry.n, geometry.k),
        "row-scaled FP8 codes",
    )
    scales = _exact_bf16_vector(
        row_scales,
        geometry.n,
        "row-scaled FP8 scales",
    )
    _validate_fp8_row_words(codes, scales)
    payload = bytearray(geometry.payload_bytes)
    payload[: geometry.code_plane_bytes] = codes.numpy().tobytes()
    scale_begin = geometry.scale_plane_offset
    payload[scale_begin : scale_begin + geometry.scale_plane_bytes] = encode_direct(scales, "BF16")
    return bytes(payload)


def decode_fp8_row_scaled_words(
    payload: Payload,
    shape: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode exact E4M3FN code words and BF16 row multipliers."""

    geometry = row_scale_geometry("FP8_E4M3FN_ROW_BF16S", shape)
    if _payload_length(payload) != geometry.payload_bytes:
        raise ValueError(
            f"row-scaled FP8 payload has {_payload_length(payload)} bytes, "
            f"expected {geometry.payload_bytes}"
        )
    raw = _payload_tensor(payload, torch.device("cpu"))
    codes = raw[: geometry.code_plane_bytes].clone().reshape(geometry.n, geometry.k)
    scale_begin = geometry.scale_plane_offset
    scale_bytes = raw[scale_begin : scale_begin + geometry.scale_plane_bytes]
    scales = decode_direct(scale_bytes, "BF16", (geometry.n,))
    _validate_fp8_row_words(codes, scales)
    return codes, scales


def dequantize_fp8_row_scaled(
    payload: Payload,
    shape: Sequence[int],
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reconstruct a row-scaled FP8 matrix from its exact stored words."""

    codes, scales = decode_fp8_row_scaled_words(payload, shape)
    return (codes.view(torch.float8_e4m3fn).float() * scales.float().unsqueeze(1)).to(dtype)


def _validate_mxfp8_words(codes: torch.Tensor, scales: torch.Tensor, spec: Mxfp8Format) -> None:
    if bool(((codes & 0x7F) == 0x7F).any()):
        raise ValueError("MXFP8 codes must be finite E4M3FN words")
    if bool(((scales < spec.scale_min) | (scales > spec.scale_max)).any()):
        raise ValueError(f"MXFP8 scale bytes must lie in [{spec.scale_min}, {spec.scale_max}]")


def encode_fp8_row_group_scaled(
    code_words: torch.Tensor,
    scale_words: torch.Tensor,
    shape: Sequence[int],
) -> bytes:
    """Encode exact E4M3FN code words and UE8M0 group scale bytes as ``row-group-scale-v1``.

    ``code_words`` is uint8 ``[N, K]``. ``scale_words`` is uint8 ``[N, K / 32]``; column ``g`` of
    a row scales its codes ``32 g .. 32 g + 31`` by ``2^(s - 127)``. Raises ``ValueError`` on a
    NaN code or a scale byte outside the format's range.
    """

    spec = get_format("FP8_E4M3FN_G32_UE8M0")
    assert isinstance(spec, Mxfp8Format)
    geometry = row_group_scale_geometry(spec, shape)
    codes = _exact_uint8_matrix(code_words, (geometry.n, geometry.k), "MXFP8 codes")
    scales = _exact_uint8_matrix(
        scale_words, (geometry.n, geometry.groups_per_row), "MXFP8 scale bytes"
    )
    _validate_mxfp8_words(codes, scales, spec)
    payload = bytearray(geometry.payload_bytes)
    payload[: geometry.code_plane_bytes] = codes.numpy().tobytes()
    payload[geometry.scale_plane_offset :] = scales.numpy().tobytes()
    return bytes(payload)


def decode_fp8_row_group_scaled_words(
    payload: Payload,
    shape: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode exact E4M3FN code words ``[N, K]`` and UE8M0 scale bytes ``[N, K / 32]``.

    Rejects NaN codes and scale bytes outside the format's range.
    """

    spec = get_format("FP8_E4M3FN_G32_UE8M0")
    assert isinstance(spec, Mxfp8Format)
    geometry = row_group_scale_geometry(spec, shape)
    if _payload_length(payload) != geometry.payload_bytes:
        raise ValueError(
            f"MXFP8 payload has {_payload_length(payload)} bytes, expected {geometry.payload_bytes}"
        )
    raw = _payload_tensor(payload, torch.device("cpu"))
    codes = raw[: geometry.code_plane_bytes].clone().reshape(geometry.n, geometry.k)
    scales = raw[geometry.scale_plane_offset :].clone().reshape(geometry.n, geometry.groups_per_row)
    _validate_mxfp8_words(codes, scales, spec)
    return codes, scales


def swizzle_nvfp4_scales(natural_scales: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    """Map natural ``[N,K/16]`` E4M3FN words to the registered scale layout."""

    geometry = block_scale_geometry("NVFP4", shape)
    source = _exact_uint8_matrix(
        natural_scales,
        (geometry.n, geometry.groups_per_row),
        "NVFP4 scales",
    )
    return (
        source.reshape(geometry.n // 128, 4, 32, geometry.k_tiles, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(-1)
    )


def unswizzle_nvfp4_scales(stored_scales: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    """Recover natural ``[N,K/16]`` E4M3FN words from registered layout bytes."""

    geometry = block_scale_geometry("NVFP4", shape)
    if (
        stored_scales.dtype != torch.uint8
        or stored_scales.dim() != 1
        or stored_scales.numel() != geometry.scale_plane_bytes
    ):
        raise TypeError(
            "stored NVFP4 scales must be one-dimensional uint8 with "
            f"{geometry.scale_plane_bytes} elements"
        )
    source = stored_scales.detach().contiguous().cpu()
    return (
        source.reshape(geometry.n // 128, geometry.k_tiles, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(geometry.n, geometry.groups_per_row)
    )


def _positive_fp32_word(value: torch.Tensor | bytes | bytearray | memoryview) -> bytes:
    if isinstance(value, torch.Tensor):
        if value.dtype != torch.float32 or value.numel() != 1:
            raise TypeError("NVFP4 weight divisor must be one FP32 word")
        raw = encode_direct(value.reshape(()), "FP32")
    else:
        raw = bytes(value)
        if len(raw) != 4:
            raise TypeError("NVFP4 weight divisor must contain exactly four bytes")
    word = struct.unpack("<I", raw)[0]
    if not valid_positive_fp32_word(word):
        raise ValueError("NVFP4 weight divisor must be finite and positive")
    return raw


def encode_nvfp4(
    packed_codes: torch.Tensor,
    natural_scales: torch.Tensor,
    weight_divisor: torch.Tensor | bytes | bytearray | memoryview,
    shape: Sequence[int],
) -> bytes:
    """Encode exact source NVFP4 words without numerical conversion."""

    geometry = block_scale_geometry("NVFP4", shape)
    codes = _exact_uint8_matrix(
        packed_codes,
        (geometry.n, geometry.k // 2),
        "NVFP4 packed codes",
    )
    scales = _exact_uint8_matrix(
        natural_scales,
        (geometry.n, geometry.groups_per_row),
        "NVFP4 scales",
    )
    invalid = ((scales & 0x80) != 0) | (scales == 0x7F)
    if bool(invalid.any()):
        raise ValueError("NVFP4 scales must be nonnegative finite E4M3FN words")
    divisor = _positive_fp32_word(weight_divisor)
    swizzled = swizzle_nvfp4_scales(scales, shape)
    payload = bytearray(geometry.payload_bytes)
    payload[: geometry.code_plane_bytes] = codes.numpy().tobytes()
    payload[
        geometry.scale_plane_offset : geometry.scale_plane_offset + geometry.scale_plane_bytes
    ] = swizzled.numpy().tobytes()
    payload[geometry.weight_divisor_offset :] = divisor
    return bytes(payload)


def decode_nvfp4_words(
    payload: Payload,
    shape: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode exact packed code, natural scale, and divisor words."""

    geometry = block_scale_geometry("NVFP4", shape)
    if _payload_length(payload) != geometry.payload_bytes:
        raise ValueError(
            f"NVFP4 payload has {_payload_length(payload)} bytes, expected {geometry.payload_bytes}"
        )
    raw = _payload_tensor(payload, torch.device("cpu"))
    codes = raw[: geometry.code_plane_bytes].clone().reshape(geometry.n, geometry.k // 2)
    stored_scales = raw[
        geometry.scale_plane_offset : geometry.scale_plane_offset + geometry.scale_plane_bytes
    ]
    scales = unswizzle_nvfp4_scales(stored_scales, shape)
    invalid = ((scales & 0x80) != 0) | (scales == 0x7F)
    if bool(invalid.any()):
        raise ValueError("NVFP4 scales must be nonnegative finite E4M3FN words")
    divisor_bytes = bytes(raw[geometry.weight_divisor_offset :].numpy())
    divisor_word = struct.unpack("<I", divisor_bytes)[0]
    if not valid_positive_fp32_word(divisor_word):
        raise ValueError("NVFP4 weight divisor must be finite and positive")
    divisor = torch.frombuffer(bytearray(divisor_bytes), dtype=torch.float32).reshape(())
    return codes, scales, divisor


def _pack_low_nibbles(codes: torch.Tensor) -> torch.Tensor:
    groups, group_size = codes.shape
    out = torch.empty((groups, group_size // 2), dtype=torch.uint8, device=codes.device)
    chunk = max(1, _PACK_TEMP_BYTES // max(1, group_size * 2))
    for begin in range(0, groups, chunk):
        end = min(groups, begin + chunk)
        unsigned = codes[begin:end].to(torch.int16) & 0x0F
        out[begin:end] = (unsigned[:, 0::2] | (unsigned[:, 1::2] << 4)).to(torch.uint8)
    return out


def _pack_high_bits(codes: torch.Tensor, bits: int) -> torch.Tensor:
    groups, group_size = codes.shape
    high_bits = bits - 4
    bytes_per_group = group_size * high_bits // 8
    out = torch.empty((groups, bytes_per_group), dtype=torch.uint8, device=codes.device)
    shifts = torch.arange(high_bits, device=codes.device, dtype=torch.int32)
    bit_weights = 1 << torch.arange(8, device=codes.device, dtype=torch.int32)
    chunk = max(
        1,
        _PACK_TEMP_BYTES // max(1, group_size * high_bits * torch.int32.itemsize),
    )
    mask = (1 << bits) - 1
    for begin in range(0, groups, chunk):
        end = min(groups, begin + chunk)
        upper = ((codes[begin:end].to(torch.int32) & mask) >> 4) & ((1 << high_bits) - 1)
        unpacked = ((upper.unsqueeze(-1) >> shifts) & 1).reshape(end - begin, bytes_per_group, 8)
        out[begin:end] = (unpacked * bit_weights).sum(-1).to(torch.uint8)
    return out


def _pack_codes(codes: torch.Tensor, spec: QuantFormat) -> tuple[torch.Tensor, torch.Tensor]:
    if spec.bits == 8:
        return (
            codes.contiguous().view(torch.uint8),
            torch.empty((codes.shape[0], 0), dtype=torch.uint8, device=codes.device),
        )
    base = _pack_low_nibbles(codes)
    high = (
        torch.empty((codes.shape[0], 0), dtype=torch.uint8, device=codes.device)
        if spec.bits == 4
        else _pack_high_bits(codes, spec.bits)
    )
    return base, high


def encode_row_split(
    codes: torch.Tensor,
    scales: torch.Tensor,
    format: str | QuantFormat,
    shape: Sequence[int],
) -> bytes:
    """Pack physical grouped codes and scales into a row-split payload.

    ``codes`` has shape ``[N, groups_per_row, group_size]`` and dtype int8.
    ``scales`` has shape ``[N, groups_per_row]`` and dtype float16. The caller
    owns quantization and the required zero-filled physical padding groups.
    """

    spec = _format(format)
    if not isinstance(spec, QuantFormat):
        raise ValueError("row-split encoding requires a grouped quantized format")
    geometry = row_split_geometry(spec, shape)
    expected_codes = (geometry.n, geometry.groups_per_row, spec.group_size)
    expected_scales = (geometry.n, geometry.groups_per_row)
    if codes.dtype != torch.int8 or tuple(codes.shape) != expected_codes:
        raise TypeError(f"codes must be int8 with shape {expected_codes}")
    if scales.dtype != torch.float16 or tuple(scales.shape) != expected_scales:
        raise TypeError(f"scales must be float16 with shape {expected_scales}")
    if codes.device != scales.device:
        raise ValueError("codes and scales must be on the same device")
    grouped = codes.reshape(-1, spec.group_size)
    base, high = _pack_codes(grouped, spec)
    planes = RowPlanes(
        base.reshape(-1),
        high.reshape(-1),
        scales.contiguous().view(torch.uint8).reshape(-1),
        geometry.n,
    )
    payload = assemble_row_planes(planes, spec, geometry.k)
    assert isinstance(payload, torch.Tensor)
    return payload.cpu().numpy().tobytes()


def _byte_view(payload: bytes | bytearray | memoryview) -> memoryview:
    view = memoryview(payload)
    if not view.c_contiguous:
        raise TypeError("byte payloads must be contiguous")
    return view.cast("B")


def split_row_planes(
    payload: Payload,
    geometry: RowSplitGeometry,
    row_begin: int = 0,
    row_count: int | None = None,
) -> RowPlanes:
    """Return non-owning plane spans for a consecutive row range."""

    if _payload_length(payload) != geometry.payload_bytes:
        raise ValueError(
            f"row-split payload has {_payload_length(payload)} bytes, "
            f"expected {geometry.payload_bytes}"
        )
    count = geometry.n - row_begin if row_count is None else row_count
    if row_begin < 0 or count <= 0 or row_begin + count > geometry.n:
        raise IndexError("row range is outside the row-split tensor")
    source: memoryview | torch.Tensor
    source = payload if isinstance(payload, torch.Tensor) else _byte_view(payload)
    base_begin = geometry.base_offset + row_begin * geometry.base_row_bytes
    high_begin = geometry.high_offset + row_begin * geometry.high_row_bytes
    scale_begin = geometry.scale_offset + row_begin * geometry.scale_row_bytes
    return RowPlanes(
        source[base_begin : base_begin + count * geometry.base_row_bytes],
        source[high_begin : high_begin + count * geometry.high_row_bytes],
        source[scale_begin : scale_begin + count * geometry.scale_row_bytes],
        count,
    )


def _sequence_rows(rows: Sequence[int], n: int) -> list[int]:
    result = []
    for row in rows:
        if isinstance(row, bool):
            raise TypeError("row indices must be integers")
        try:
            index = operator.index(row)
        except TypeError:
            raise TypeError("row indices must be integers") from None
        if index < 0 or index >= n:
            raise IndexError("row index is outside the row-split tensor")
        result.append(index)
    if not result:
        raise ValueError("at least one row is required")
    return result


def gather_row_planes(
    payload: Payload,
    geometry: RowSplitGeometry,
    rows: Sequence[int] | torch.Tensor,
) -> RowPlanes:
    """Materialize arbitrary rows independently in each physical plane."""

    full = split_row_planes(payload, geometry)
    if isinstance(payload, torch.Tensor):
        if isinstance(rows, torch.Tensor):
            if rows.dim() != 1 or rows.numel() == 0:
                raise ValueError("rows must be a nonempty one-dimensional tensor")
            if rows.dtype not in (torch.int32, torch.int64):
                raise TypeError("row-index tensors must use int32 or int64")
            indices = rows.to(device=payload.device, dtype=torch.long)
        else:
            indices = torch.tensor(
                _sequence_rows(rows, geometry.n), dtype=torch.long, device=payload.device
            )
        count = indices.numel()

        def gather(plane: torch.Tensor, row_bytes: int) -> torch.Tensor:
            if row_bytes == 0:
                return plane[:0]
            return plane.reshape(geometry.n, row_bytes).index_select(0, indices).reshape(-1)

        assert isinstance(full.base, torch.Tensor)
        assert isinstance(full.high, torch.Tensor)
        assert isinstance(full.scale, torch.Tensor)
        return RowPlanes(
            gather(full.base, geometry.base_row_bytes),
            gather(full.high, geometry.high_row_bytes),
            gather(full.scale, geometry.scale_row_bytes),
            count,
        )

    if isinstance(rows, torch.Tensor):
        indices_list = _sequence_rows(rows.detach().cpu().tolist(), geometry.n)
    else:
        indices_list = _sequence_rows(rows, geometry.n)

    def gather_bytes(plane: Plane, row_bytes: int) -> bytes:
        if row_bytes == 0:
            return b""
        return b"".join(
            plane[index * row_bytes : (index + 1) * row_bytes] for index in indices_list
        )

    return RowPlanes(
        gather_bytes(full.base, geometry.base_row_bytes),
        gather_bytes(full.high, geometry.high_row_bytes),
        gather_bytes(full.scale, geometry.scale_row_bytes),
        len(indices_list),
    )


def _plane_length(plane: Plane) -> int:
    if isinstance(plane, torch.Tensor):
        if plane.dtype != torch.uint8 or plane.dim() != 1 or not plane.is_contiguous():
            raise TypeError("row planes must be contiguous one-dimensional uint8 tensors")
        return plane.numel()
    return memoryview(plane).nbytes


def _validate_planes(planes: RowPlanes, geometry: RowSplitGeometry) -> None:
    if planes.rows != geometry.n:
        raise ValueError(f"row planes contain {planes.rows} rows, expected {geometry.n}")
    actual = (
        _plane_length(planes.base),
        _plane_length(planes.high),
        _plane_length(planes.scale),
    )
    expected = (geometry.base_bytes, geometry.high_bytes, geometry.scale_bytes)
    if actual != expected:
        raise ValueError(f"row plane sizes are {actual}, expected {expected}")


def assemble_row_planes(
    planes: RowPlanes,
    format: str | QuantFormat,
    logical_k: int,
) -> bytes | torch.Tensor:
    """Assemble plane spans as a standalone row-split payload."""

    spec = _format(format)
    if not isinstance(spec, QuantFormat):
        raise ValueError("row plane assembly requires a grouped quantized format")
    geometry = row_split_geometry(spec, (planes.rows, logical_k))
    _validate_planes(planes, geometry)
    values = (planes.base, planes.high, planes.scale)
    tensor_mode = isinstance(planes.base, torch.Tensor)
    if any(isinstance(value, torch.Tensor) != tensor_mode for value in values):
        raise TypeError("row planes must all be tensors or all be byte buffers")
    if tensor_mode:
        assert isinstance(planes.base, torch.Tensor)
        assert isinstance(planes.high, torch.Tensor)
        assert isinstance(planes.scale, torch.Tensor)
        if planes.high.device != planes.base.device or planes.scale.device != planes.base.device:
            raise ValueError("tensor row planes must be on the same device")
        payload = torch.zeros(geometry.payload_bytes, dtype=torch.uint8, device=planes.base.device)
        payload[: geometry.base_bytes].copy_(planes.base)
        if geometry.high_bytes:
            payload[geometry.high_offset : geometry.high_offset + geometry.high_bytes].copy_(
                planes.high
            )
        payload[geometry.scale_offset : geometry.scale_offset + geometry.scale_bytes].copy_(
            planes.scale
        )
        return payload

    payload = bytearray(geometry.payload_bytes)
    payload[: geometry.base_bytes] = bytes(planes.base)
    if geometry.high_bytes:
        payload[geometry.high_offset : geometry.high_offset + geometry.high_bytes] = bytes(
            planes.high
        )
    payload[geometry.scale_offset : geometry.scale_offset + geometry.scale_bytes] = bytes(
        planes.scale
    )
    return bytes(payload)


def _plane_tensor(plane: Plane, device: torch.device) -> torch.Tensor:
    if isinstance(plane, torch.Tensor):
        _plane_length(plane)
        return plane if plane.device == device else plane.to(device)
    raw = bytearray(plane)
    if not raw:
        return torch.empty(0, dtype=torch.uint8, device=device)
    host = torch.frombuffer(raw, dtype=torch.uint8)
    return host if device.type == "cpu" else host.to(device)


def _planes_on_device(
    source: Payload | RowPlanes,
    geometry: RowSplitGeometry,
    device: torch.device,
) -> RowPlanes:
    if isinstance(source, RowPlanes):
        _validate_planes(source, geometry)
        return RowPlanes(
            _plane_tensor(source.base, device),
            _plane_tensor(source.high, device),
            _plane_tensor(source.scale, device),
            source.rows,
        )
    if _payload_length(source) != geometry.payload_bytes:
        raise ValueError(
            f"row-split payload has {_payload_length(source)} bytes, "
            f"expected {geometry.payload_bytes}"
        )
    resident = _payload_tensor(source, device)
    return split_row_planes(resident, geometry)


@lru_cache(maxsize=32)
def _high_indices(
    device_type: str,
    device_index: int | None,
    bits: int,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = (
        torch.device(device_type)
        if device_index is None
        else torch.device(device_type, device_index)
    )
    if bits in (4, 8):
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty
    bit_positions = torch.arange(group_size, device=device, dtype=torch.long) * (bits - 4)
    return bit_positions // 8, bit_positions % 8


def _unpack_codes(
    planes: RowPlanes,
    spec: QuantFormat,
    geometry: RowSplitGeometry,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert isinstance(planes.base, torch.Tensor)
    assert isinstance(planes.high, torch.Tensor)
    assert isinstance(planes.scale, torch.Tensor)
    groups = geometry.n * geometry.groups_per_row
    scales = planes.scale.view(torch.float16).reshape(geometry.n, geometry.groups_per_row)
    if spec.bits == 8:
        codes = planes.base.view(torch.int8).reshape(
            geometry.n, geometry.groups_per_row, spec.group_size
        )
        return scales, codes
    packed = planes.base.reshape(groups, geometry.base_bytes_per_group).to(torch.int16)
    low = torch.empty((groups, spec.group_size), dtype=torch.int16, device=packed.device)
    low[:, 0::2] = packed & 0x0F
    low[:, 1::2] = (packed >> 4) & 0x0F
    if spec.bits == 4:
        unsigned = low
    else:
        byte_indices, shifts = _high_indices(
            packed.device.type, packed.device.index, spec.bits, spec.group_size
        )
        high = (
            planes.high.reshape(groups, geometry.high_bytes_per_group)
            .index_select(1, byte_indices)
            .to(torch.int16)
            >> shifts
        ) & ((1 << (spec.bits - 4)) - 1)
        unsigned = low | (high << 4)
    sign = 1 << (spec.bits - 1)
    codes = torch.where((unsigned & sign) != 0, unsigned - (1 << spec.bits), unsigned)
    return scales, codes.to(torch.int8).reshape(
        geometry.n, geometry.groups_per_row, spec.group_size
    )


def decode_row_split_codes(
    source: Payload | RowPlanes,
    format: str | QuantFormat,
    shape: Sequence[int],
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode binary16 scales and physical signed-code groups.

    The returned shapes are ``[N, groups_per_row]`` and
    ``[N, groups_per_row, group_size]``. Logical K padding is retained here so
    kernels can consume group geometry directly; :func:`dequantize_row_split`
    removes it from the reconstructed tensor.
    """

    spec = _format(format)
    if not isinstance(spec, QuantFormat):
        raise ValueError("row-split decoding requires a grouped quantized format")
    geometry = row_split_geometry(spec, shape)
    planes = _planes_on_device(source, geometry, torch.device(device))
    return _unpack_codes(planes, spec, geometry)


def _scales(scale: torch.Tensor) -> torch.Tensor:
    return scale.view(torch.float16).reshape(-1, 1).float()


def _low_g64(base: torch.Tensor, groups: int) -> torch.Tensor:
    packed = base.reshape(groups, 32).to(torch.int16)
    return torch.stack((packed & 0x0F, (packed >> 4) & 0x0F), dim=-1).reshape(groups, 64)


def _dequant4(base, _high, scale, _byte_indices, _shifts):
    scales = _scales(scale)
    unsigned = _low_g64(base, scales.numel())
    codes = torch.where((unsigned & 8) != 0, unsigned - 16, unsigned).float()
    return (codes * scales).to(torch.bfloat16)


def _dequant5(base, high, scale, byte_indices, shifts):
    scales = _scales(scale)
    groups = scales.numel()
    upper = (high.reshape(groups, 8).index_select(1, byte_indices).to(torch.int16) >> shifts) & 1
    unsigned = _low_g64(base, groups) | (upper << 4)
    codes = torch.where((unsigned & 16) != 0, unsigned - 32, unsigned).float()
    return (codes * scales).to(torch.bfloat16)


def _dequant6(base, high, scale, byte_indices, shifts):
    scales = _scales(scale)
    groups = scales.numel()
    upper = (high.reshape(groups, 16).index_select(1, byte_indices).to(torch.int16) >> shifts) & 3
    unsigned = _low_g64(base, groups) | (upper << 4)
    codes = torch.where((unsigned & 32) != 0, unsigned - 64, unsigned).float()
    return (codes * scales).to(torch.bfloat16)


def _dequant8(base, _high, scale, _byte_indices, _shifts):
    scales = _scales(scale)
    codes = base.view(torch.int8).reshape(scales.numel(), -1).float()
    return (codes * scales).to(torch.bfloat16)


_EAGER_DEQUANTIZERS = {
    4: _dequant4,
    5: _dequant5,
    6: _dequant6,
    8: _dequant8,
}


@lru_cache(maxsize=4)
def _compiled_dequantizer(bits: int):
    return torch.compile(_EAGER_DEQUANTIZERS[bits], dynamic=True, fullgraph=True)


def dequantize_row_split(
    source: Payload | RowPlanes,
    format: str | QuantFormat,
    shape: Sequence[int],
    device: torch.device | str = "cpu",
    *,
    dtype: torch.dtype = torch.bfloat16,
    compiled: bool = False,
) -> torch.Tensor:
    """Reconstruct a logical ``[N,K]`` tensor from a row-split payload."""

    spec = _format(format)
    if not isinstance(spec, QuantFormat):
        raise ValueError("row-split dequantization requires a grouped quantized format")
    if not dtype.is_floating_point:
        raise TypeError("dequantized output dtype must be floating point")
    geometry = row_split_geometry(spec, shape)
    target = torch.device(device)
    planes = _planes_on_device(source, geometry, target)
    if dtype == torch.bfloat16:
        byte_indices, shifts = _high_indices(target.type, target.index, spec.bits, spec.group_size)
        function = (
            _compiled_dequantizer(spec.bits)
            if compiled and target.type == "cuda"
            else _EAGER_DEQUANTIZERS[spec.bits]
        )
        assert isinstance(planes.base, torch.Tensor)
        assert isinstance(planes.high, torch.Tensor)
        assert isinstance(planes.scale, torch.Tensor)
        physical = function(planes.base, planes.high, planes.scale, byte_indices, shifts).reshape(
            geometry.n, geometry.k_pad
        )
        return physical[:, : geometry.k]
    scales, codes = _unpack_codes(planes, spec, geometry)
    physical = (codes.float() * scales.float().unsqueeze(-1)).reshape(geometry.n, geometry.k_pad)
    return physical[:, : geometry.k].to(dtype)


@dataclass(frozen=True, slots=True)
class ExpertMatrixWords:
    """Natural-order stored words of one routed-expert matrix ``[rows, K]``.

    ``codes`` is uint8 ``[rows, K]``: an E2M1 nibble for ``E2M1G16_E4M3FN`` or a book index in
    ``0..7`` for ``F3G32_E4M3FN``. ``scales`` is uint8 ``[rows, K / group]`` E4M3FN words.
    """

    codes: torch.Tensor
    scales: torch.Tensor


@dataclass(frozen=True, slots=True)
class ExpertRecordWords:
    gate: ExpertMatrixWords
    up: ExpertMatrixWords
    down: ExpertMatrixWords


def _expert_spec(format: str | ExpertCodeFormat) -> ExpertCodeFormat:
    spec = _format(format)
    if not isinstance(spec, ExpertCodeFormat):
        raise ValueError("expert record codecs require an expert code format")
    return spec


def _check_expert_words(
    words: ExpertMatrixWords, spec: ExpertCodeFormat, rows: int, columns: int, label: str
) -> None:
    if words.codes.dtype != torch.uint8 or tuple(words.codes.shape) != (rows, columns):
        raise TypeError(f"{label} codes must be uint8 with shape {(rows, columns)}")
    scale_shape = (rows, columns // spec.group_size)
    if words.scales.dtype != torch.uint8 or tuple(words.scales.shape) != scale_shape:
        raise TypeError(f"{label} scales must be uint8 with shape {scale_shape}")
    if bool((words.codes >> spec.code_bits).any()):
        raise ValueError(f"{label} codes exceed {spec.code_bits} bits")
    if bool((((words.scales & 0x80) != 0) | (words.scales == 0x7F)).any()):
        raise ValueError(f"{label} scales must be nonnegative finite E4M3FN words")


def _pack_f3_units(codes: torch.Tensor) -> torch.Tensor:
    """Pack ``[..., 32]`` book indices into the three little-endian code words of each unit.

    Code ``i < 24`` occupies the low three bits of nibble ``i % 8`` of word ``i // 8``. Bit ``j``
    of code ``24 + n`` occupies the most significant bit of nibble ``n`` of word ``j``. Returns
    ``[..., 12]`` bytes, word 0 first.
    """

    lead = codes.shape[:-1]
    unit = codes.to(torch.int64)
    low = unit[..., :24].reshape(*lead, 3, 8)
    high = unit[..., 24:]
    planes = torch.arange(3, dtype=torch.int64, device=codes.device).reshape(3, 1)
    sliced = ((high.unsqueeze(-2) >> planes) & 1) << 3
    nibble_shift = 4 * torch.arange(8, dtype=torch.int64, device=codes.device)
    words = ((low | sliced) << nibble_shift).sum(-1)
    byte_shift = 8 * torch.arange(4, dtype=torch.int64, device=codes.device)
    return ((words.unsqueeze(-1) >> byte_shift) & 0xFF).to(torch.uint8).reshape(*lead, 12)


def _encode_expert_chunks(
    codes: torch.Tensor, scales: torch.Tensor, spec: ExpertCodeFormat
) -> torch.Tensor:
    """Encode ``[chunks, 32, 128]`` codes and their scales as chunk byte strings.

    Local row ``rho = g + 8 k`` and K offset ``32 c + i`` belong to lane ``L = 4 g + c``. F3: the
    unit scale of (rho, c) is byte ``4 L + k`` and its code word ``j`` is the word at
    ``128 + 16 (32 j + L) + 4 k``. E2M1: the scale of (rho, c, h) is byte ``8 L + 2 k + h``, and
    the code byte at ``256 + 16 (32 j + L) + 4 k + b`` holds K offsets ``32 c + 8 j + 2 b`` (low
    nibble) and the next one (high nibble).
    """

    chunks = codes.shape[0]
    lanes_k = (chunks, 4, 8, 4)  # (chunk, k, g, c)
    if spec.code_bits == 3:
        scale_bytes = scales.reshape(*lanes_k).permute(0, 2, 3, 1)
        units = _pack_f3_units(codes.reshape(chunks, EXPERT_CHUNK_ROWS, 4, F3_UNIT_CODES))
        code_bytes = units.reshape(*lanes_k, 3, 4).permute(0, 4, 2, 3, 1, 5)
    else:
        scale_bytes = scales.reshape(*lanes_k, 2).permute(0, 2, 3, 1, 4)
        packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
        code_bytes = packed.reshape(*lanes_k, 4, 4).permute(0, 4, 2, 3, 1, 5)
    return torch.cat((scale_bytes.reshape(chunks, -1), code_bytes.reshape(chunks, -1)), dim=-1)


def encode_expert_tiles_record(
    words: ExpertRecordWords,
    format: str | ExpertCodeFormat,
    hidden: int,
    intermediate: int,
) -> torch.Tensor:
    """Encode one routed expert's exact stored words as a ``moe-expert-tiles-v1`` record.

    Gate and up are ``[intermediate, hidden]``, down is ``[hidden, intermediate]``. Gate|up chunk
    ``(r, q)`` is chunk ``r * hidden / 128 + q``; down chunk ``(r, q)`` follows all gate|up chunks
    at ``r * intermediate / 128 + q``. Returns a contiguous uint8 tensor of ``record_bytes``;
    record padding is zero.
    """

    spec = _expert_spec(format)
    geometry = expert_tiles_geometry(spec, (1, hidden, intermediate))
    for label, matrix, rows, columns in (
        ("gate", words.gate, intermediate, hidden),
        ("up", words.up, intermediate, hidden),
        ("down", words.down, hidden, intermediate),
    ):
        _check_expert_words(matrix, spec, rows, columns, label)

    def chunked(matrix: torch.Tensor, tiles: int, k_chunks: int) -> torch.Tensor:
        columns = matrix.shape[-1] // k_chunks
        return (
            matrix.reshape(tiles, EXPERT_CHUNK_ROWS, k_chunks, columns)
            .permute(0, 2, 1, 3)
            .reshape(tiles * k_chunks, EXPERT_CHUNK_ROWS, columns)
        )

    def gate_up(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        tiles = geometry.gate_up_tiles
        stacked = torch.stack(
            (
                gate.reshape(tiles, EXPERT_GATE_UP_TILE_ROWS, -1),
                up.reshape(tiles, EXPERT_GATE_UP_TILE_ROWS, -1),
            ),
            dim=1,
        )
        return chunked(
            stacked.reshape(tiles * EXPERT_CHUNK_ROWS, -1), tiles, geometry.gate_up_k_chunks
        )

    codes = torch.cat(
        (
            gate_up(words.gate.codes, words.up.codes),
            chunked(words.down.codes, geometry.down_tiles, geometry.down_k_chunks),
        )
    )
    scales = torch.cat(
        (
            gate_up(words.gate.scales, words.up.scales),
            chunked(words.down.scales, geometry.down_tiles, geometry.down_k_chunks),
        )
    )
    body = _encode_expert_chunks(codes, scales, spec).reshape(-1)
    record = torch.zeros(geometry.record_bytes, dtype=torch.uint8)
    record[: body.numel()] = body
    return record


@dataclass(frozen=True, slots=True)
class _ExpertMatrixIndex:
    code_byte: torch.Tensor
    code_shift: torch.Tensor
    sliced: torch.Tensor
    scale_byte: torch.Tensor


# Byte distance between consecutive F3 code words w_j of one unit (16 bytes x 32 lanes).
_F3_WORD_STRIDE = 16 * EXPERT_CHUNK_LANES


def _matrix_index(
    spec: ExpertCodeFormat, chunk_base: torch.Tensor, rho: torch.Tensor, kappa: torch.Tensor
) -> _ExpertMatrixIndex:
    """Byte addresses of each matrix element from its chunk, local row and chunk K offset."""

    g, k = rho % 8, rho // 8
    c, i = kappa // 32, kappa % 32
    lane = 4 * g + c
    if spec.code_bits == 3:
        scale_byte = chunk_base + 4 * lane + k
        sliced = i >= 24
        j = torch.where(sliced, torch.zeros_like(i), i // 8)
        nibble = torch.where(sliced, i - 24, i % 8)
        code_byte = chunk_base + 128 + 16 * (32 * j + lane) + 4 * k + nibble // 2
        code_shift = 4 * (nibble % 2) + torch.where(sliced, 3, 0)
    else:
        scale_byte = chunk_base + 8 * lane + 2 * k + i // 16
        sliced = torch.zeros_like(i, dtype=torch.bool)
        code_byte = chunk_base + 256 + 16 * (32 * (i // 8) + lane) + 4 * k + (i % 8) // 2
        code_shift = 4 * (i % 2)
    return _ExpertMatrixIndex(code_byte, code_shift, sliced, scale_byte)


@lru_cache(maxsize=4)
def _expert_record_index(
    format_name: str, hidden: int, intermediate: int
) -> tuple[_ExpertMatrixIndex, _ExpertMatrixIndex, _ExpertMatrixIndex]:
    spec = _expert_spec(format_name)
    geometry = expert_tiles_geometry(spec, (1, hidden, intermediate))
    chunk = geometry.chunk_bytes

    def gate_up(row_offset: int) -> _ExpertMatrixIndex:
        rows = torch.arange(intermediate, dtype=torch.int64).reshape(-1, 1)
        columns = torch.arange(hidden, dtype=torch.int64).reshape(1, -1)
        tile = rows // EXPERT_GATE_UP_TILE_ROWS
        rho = rows % EXPERT_GATE_UP_TILE_ROWS + row_offset
        base = (tile * geometry.gate_up_k_chunks + columns // EXPERT_CHUNK_K) * chunk
        base, rho, kappa = torch.broadcast_tensors(base, rho, columns % EXPERT_CHUNK_K)
        return _matrix_index(spec, base, rho, kappa)

    rows = torch.arange(hidden, dtype=torch.int64).reshape(-1, 1)
    columns = torch.arange(intermediate, dtype=torch.int64).reshape(1, -1)
    down_first = geometry.gate_up_tiles * geometry.gate_up_k_chunks
    tile = rows // EXPERT_CHUNK_ROWS
    base = (down_first + tile * geometry.down_k_chunks + columns // EXPERT_CHUNK_K) * chunk
    base, rho, kappa = torch.broadcast_tensors(
        base, rows % EXPERT_CHUNK_ROWS, columns % EXPERT_CHUNK_K
    )
    down = _matrix_index(spec, base, rho, kappa)
    return gate_up(0), gate_up(EXPERT_GATE_UP_TILE_ROWS), down


def _decode_matrix(
    record: torch.Tensor, index: _ExpertMatrixIndex, spec: ExpertCodeFormat
) -> ExpertMatrixWords:
    group_scale = index.scale_byte[:, :: spec.group_size]
    scales = record[group_scale]
    first = record[index.code_byte].to(torch.int32) >> index.code_shift
    if spec.code_bits == 4:
        return ExpertMatrixWords((first & 0xF).to(torch.uint8), scales)
    second = record[torch.where(index.sliced, index.code_byte + _F3_WORD_STRIDE, index.code_byte)]
    third = record[
        torch.where(index.sliced, index.code_byte + 2 * _F3_WORD_STRIDE, index.code_byte)
    ]
    sliced = (
        (first & 1)
        | (((second.to(torch.int32) >> index.code_shift) & 1) << 1)
        | (((third.to(torch.int32) >> index.code_shift) & 1) << 2)
    )
    return ExpertMatrixWords(torch.where(index.sliced, sliced, first & 7).to(torch.uint8), scales)


def decode_expert_tiles_record(
    record: Payload,
    format: str | ExpertCodeFormat,
    hidden: int,
    intermediate: int,
) -> ExpertRecordWords:
    """Recover the natural-order stored words of one ``moe-expert-tiles-v1`` record.

    The decoder addresses every element from the layout formulas independently of the encoder's
    tensor reshapes. It rejects nonzero record padding and invalid scale words.
    """

    spec = _expert_spec(format)
    geometry = expert_tiles_geometry(spec, (1, hidden, intermediate))
    if _payload_length(record) != geometry.record_bytes:
        raise ValueError(
            f"expert record has {_payload_length(record)} bytes, expected {geometry.record_bytes}"
        )
    raw = _payload_tensor(record, torch.device("cpu"))
    chunks = (
        geometry.gate_up_tiles * geometry.gate_up_k_chunks
        + geometry.down_tiles * geometry.down_k_chunks
    )
    used = chunks * geometry.chunk_bytes
    if bool(raw[used:].any()):
        raise ValueError("expert record padding must be zero")
    gate, up, down = _expert_record_index(spec.name, hidden, intermediate)
    words = ExpertRecordWords(
        _decode_matrix(raw, gate, spec),
        _decode_matrix(raw, up, spec),
        _decode_matrix(raw, down, spec),
    )
    for label, matrix, rows, columns in (
        ("gate", words.gate, intermediate, hidden),
        ("up", words.up, intermediate, hidden),
        ("down", words.down, hidden, intermediate),
    ):
        _check_expert_words(matrix, spec, rows, columns, label)
    return words


@dataclass(frozen=True, slots=True)
class Mxfp4MatrixWords:
    """Natural-order stored words of one MXFP4 routed-expert matrix ``[rows, K]``.

    ``codes`` is uint8 ``[rows, K / 2]``: byte ``j`` of a row holds the E2M1 code of K ``2 j`` in
    its low nibble and that of K ``2 j + 1`` in its high nibble. ``scales`` is uint8
    ``[rows, K / 32]`` UE8M0 bytes.
    """

    codes: torch.Tensor
    scales: torch.Tensor


@dataclass(frozen=True, slots=True)
class UngatedExpertWords:
    """One ungated routed expert: up ``[intermediate, hidden]``, down ``[hidden, intermediate]``."""

    up: Mxfp4MatrixWords
    down: Mxfp4MatrixWords


_MXFP4_EXPERT_FORMAT = "E2M1G32_UE8M0"


def _check_mxfp4_words(words: Mxfp4MatrixWords, rows: int, columns: int, label: str) -> None:
    spec = get_format(_MXFP4_EXPERT_FORMAT)
    assert isinstance(spec, Mxfp4ExpertFormat)
    code_shape = (rows, columns // 2)
    if words.codes.dtype != torch.uint8 or tuple(words.codes.shape) != code_shape:
        raise TypeError(f"{label} codes must be uint8 with shape {code_shape}")
    scale_shape = (rows, columns // spec.group_size)
    if words.scales.dtype != torch.uint8 or tuple(words.scales.shape) != scale_shape:
        raise TypeError(f"{label} scales must be uint8 with shape {scale_shape}")
    if bool(((words.scales < spec.scale_min) | (words.scales > spec.scale_max)).any()):
        raise ValueError(
            f"{label} UE8M0 scale bytes must lie in [{spec.scale_min}, {spec.scale_max}]"
        )


def _ungated_chunks(words: Mxfp4MatrixWords, tiles: int, k_chunks: int) -> torch.Tensor:
    """The ``[tiles * k_chunks, 2176]`` chunk bytes of one matrix; chunk ``(r, q)`` is row
    ``r * k_chunks + q``.

    Local row ``rho = g + 8 k`` of tile ``r`` is matrix row ``32 r + rho``, and packed byte
    ``16 c + 4 j + b`` of chunk ``q`` holds K offsets ``32 c + 8 j + 2 b`` and the next one, so
    the natural ``(r, k, g, q, c, j, b)`` code order becomes the chunk's ``(r, q, j, g, c, k, b)``
    and the natural ``(r, k, g, q, c)`` scale order becomes ``(r, q, g, c, k)``: byte ``4 L + k``
    with lane ``L = 4 g + c`` for a scale, ``128 + 16 (32 j + L) + 4 k + b`` for a code byte.
    """

    chunks = tiles * k_chunks
    codes = words.codes.reshape(tiles, 4, 8, k_chunks, 4, 4, 4).permute(0, 3, 5, 2, 4, 1, 6)
    scales = words.scales.reshape(tiles, 4, 8, k_chunks, 4).permute(0, 3, 2, 4, 1)
    return torch.cat(
        (scales.reshape(chunks, _UNGATED_CODE_OFFSET), codes.reshape(chunks, -1)), dim=1
    )


def _ungated_down_plane(words: Mxfp4MatrixWords, hidden: int, intermediate: int) -> torch.Tensor:
    """The down plane: every column's codes by 128-row group, then the scales of each group.

    Row ``128 R + g + 8 m`` is ``(R, m, g)``. The codes of column ``k`` in the natural
    ``(R, m, g, k)`` order become ``(k, R, g, m)``, two consecutive ``m`` to a byte, the even one
    in the low nibble. The scales, one per row and 32 K ``(q, c)``, become ``(R, q, g, c, m)``.
    """

    groups = hidden // UNGATED_DOWN_GROUP_ROWS
    nibbles = torch.stack((words.codes & 0xF, words.codes >> 4), dim=-1)
    codes = nibbles.reshape(groups, 16, 8, intermediate).permute(3, 0, 2, 1).contiguous()
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    scales = words.scales.reshape(groups, 16, 8, intermediate // EXPERT_CHUNK_K, 4)
    return torch.cat((packed.reshape(-1), scales.permute(0, 3, 2, 4, 1).reshape(-1)))


def encode_ungated_expert_tiles_record(
    words: UngatedExpertWords, hidden: int, intermediate: int
) -> torch.Tensor:
    """Encode one ungated routed expert's exact words as a ``moe-expert-tiles-ungated-v2`` record.

    Up chunk ``(r, q)`` is chunk ``r * hidden / 128 + q``; the down plane follows the up chunks.
    Returns a contiguous uint8 tensor of
    ``record_bytes``; record padding is zero. Raises ``ValueError`` on a scale byte outside
    ``[2, 252]``.
    """

    geometry = ungated_expert_tiles_geometry(_MXFP4_EXPERT_FORMAT, (1, hidden, intermediate))
    _check_mxfp4_words(words.up, intermediate, hidden, "up")
    _check_mxfp4_words(words.down, hidden, intermediate, "down")
    body = torch.cat(
        (
            _ungated_chunks(words.up, geometry.up_tiles, geometry.up_k_chunks).reshape(-1),
            _ungated_down_plane(words.down, hidden, intermediate),
        )
    )
    if body.numel() == geometry.record_bytes:
        return body
    record = torch.zeros(geometry.record_bytes, dtype=torch.uint8)
    record[: body.numel()] = body
    return record


@dataclass(frozen=True, slots=True)
class _UngatedMatrixIndex:
    code_byte: torch.Tensor  # int64 [rows, K]: the record byte holding each code
    code_shift: torch.Tensor  # int64, broadcasts to [rows, K]: 0 for the low nibble, 4 for the high
    scale_byte: torch.Tensor  # int64 [rows, K / 32]: the record byte of each scale


def _ungated_up_index(rows: int, columns: int) -> _UngatedMatrixIndex:
    """Record byte addresses of every element of up ``[rows, columns]``, from the layout."""

    row = torch.arange(rows, dtype=torch.int64).reshape(-1, 1)
    column = torch.arange(columns, dtype=torch.int64).reshape(1, -1)
    base = (
        (row // EXPERT_CHUNK_ROWS) * (columns // EXPERT_CHUNK_K) + column // EXPERT_CHUNK_K
    ) * UNGATED_EXPERT_CHUNK_BYTES
    rho, kappa = row % EXPERT_CHUNK_ROWS, column % EXPERT_CHUNK_K
    g, k = rho % 8, rho // 8
    c, i = kappa // 32, kappa % 32
    lane = 4 * g + c
    code_byte = base + _UNGATED_CODE_OFFSET + 16 * (32 * (i // 8) + lane) + 4 * k + (i % 8) // 2
    scale_byte = base + 4 * lane + k
    return _UngatedMatrixIndex(code_byte, 4 * (i % 2), scale_byte[:, ::32].contiguous())


def _ungated_down_index(plane: int, rows: int, columns: int) -> _UngatedMatrixIndex:
    """Record byte addresses of every element of down ``[rows, columns]``, from the layout."""

    row = torch.arange(rows, dtype=torch.int64).reshape(-1, 1)
    column = torch.arange(columns, dtype=torch.int64).reshape(1, -1)
    group, rho = row // UNGATED_DOWN_GROUP_ROWS, row % UNGATED_DOWN_GROUP_ROWS
    g, m = rho % 8, rho // 8
    code_byte = plane + column * (rows // 2) + 64 * group + 8 * g + m // 2
    unit = torch.arange(columns // 32, dtype=torch.int64).reshape(1, -1)
    q, c = unit // 4, unit % 4
    scales = plane + columns * (rows // 2)
    chunk = group * (columns // EXPERT_CHUNK_K) + q
    return _UngatedMatrixIndex(code_byte, 4 * (m % 2), scales + 512 * chunk + 16 * (4 * g + c) + m)


@lru_cache(maxsize=2)
def _ungated_record_index(
    hidden: int, intermediate: int
) -> tuple[_UngatedMatrixIndex, _UngatedMatrixIndex]:
    geometry = ungated_expert_tiles_geometry(_MXFP4_EXPERT_FORMAT, (1, hidden, intermediate))
    down_plane = geometry.up_tiles * geometry.up_k_chunks * geometry.chunk_bytes
    return (
        _ungated_up_index(intermediate, hidden),
        _ungated_down_index(down_plane, hidden, intermediate),
    )


def _decode_mxfp4_matrix(record: torch.Tensor, index: _UngatedMatrixIndex) -> Mxfp4MatrixWords:
    nibbles = (record[index.code_byte] >> index.code_shift.to(torch.uint8)) & 0xF
    return Mxfp4MatrixWords(nibbles[:, 0::2] | (nibbles[:, 1::2] << 4), record[index.scale_byte])


def decode_ungated_expert_tiles_record(
    record: Payload, hidden: int, intermediate: int
) -> UngatedExpertWords:
    """Recover the natural-order words of one ``moe-expert-tiles-ungated-v2`` record.

    The decoder addresses every code and scale from the layout formulas, independently of the
    encoder's tensor reshapes. It rejects nonzero record padding and scale bytes outside
    ``[2, 252]``.
    """

    geometry = ungated_expert_tiles_geometry(_MXFP4_EXPERT_FORMAT, (1, hidden, intermediate))
    if _payload_length(record) != geometry.record_bytes:
        raise ValueError(
            f"expert record has {_payload_length(record)} bytes, expected {geometry.record_bytes}"
        )
    raw = _payload_tensor(record, torch.device("cpu"))
    used = (
        geometry.up_tiles * geometry.up_k_chunks + geometry.down_tiles * geometry.down_k_chunks
    ) * geometry.chunk_bytes
    if bool(raw[used:].any()):
        raise ValueError("expert record padding must be zero")
    up, down = _ungated_record_index(hidden, intermediate)
    words = UngatedExpertWords(_decode_mxfp4_matrix(raw, up), _decode_mxfp4_matrix(raw, down))
    _check_mxfp4_words(words.up, intermediate, hidden, "up")
    _check_mxfp4_words(words.down, hidden, intermediate, "down")
    return words


__all__ = [
    "BLOCKSCALE_K16_M128X4_V1",
    "CONTIGUOUS_LE_V1",
    "K_ALIGNMENT",
    "LAYOUTS",
    "MOE_EXPERT_TILES_UNGATED_V2",
    "MOE_EXPERT_TILES_V1",
    "PLANE_ALIGNMENT",
    "ROW_GROUP_SCALE_V1",
    "ROW_SCALE_V1",
    "ROW_SPLIT_K128_V1",
    "UNGATED_EXPERT_CHUNK_BYTES",
    "BlockScaleGeometry",
    "ExpertMatrixWords",
    "ExpertRecordWords",
    "ExpertTilesGeometry",
    "Layout",
    "Mxfp4MatrixWords",
    "RowGroupScaleGeometry",
    "RowPlanes",
    "RowScaleGeometry",
    "RowSplitGeometry",
    "UngatedExpertTilesGeometry",
    "UngatedExpertWords",
    "align_up",
    "assemble_row_planes",
    "block_scale_geometry",
    "decode_direct",
    "decode_expert_tiles_record",
    "decode_fp8_row_group_scaled_words",
    "decode_fp8_row_scaled_words",
    "decode_nvfp4_words",
    "decode_row_split_codes",
    "decode_ungated_expert_tiles_record",
    "dequantize_fp8_row_scaled",
    "dequantize_row_split",
    "encode_direct",
    "encode_expert_tiles_record",
    "encode_fp8_row_group_scaled",
    "encode_fp8_row_scaled",
    "encode_nvfp4",
    "encode_row_split",
    "encode_ungated_expert_tiles_record",
    "encoded_size",
    "expert_tiles_geometry",
    "gather_row_planes",
    "get_layout",
    "row_group_scale_geometry",
    "row_scale_geometry",
    "row_split_geometry",
    "split_row_planes",
    "swizzle_nvfp4_scales",
    "ungated_expert_tiles_geometry",
    "unswizzle_nvfp4_scales",
]
