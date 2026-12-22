"""Registered tensor layouts and byte geometry, independent of tensor libraries."""

from __future__ import annotations

import operator
from collections.abc import Sequence
from dataclasses import dataclass
from math import prod
from types import MappingProxyType

from .numeric import (
    GGML_BLOCK_FORMATS,
    MICROSCALING_FORMATS,
    VECTOR_BOOK_FORMATS,
    DirectFormat,
    ExpertCodeFormat,
    Fp8RowFormat,
    GgmlBlockFormat,
    MicroscalingFormat,
    NumericFormat,
    Nvfp4Format,
    QuantFormat,
    VectorBookFormat,
    get_format,
)

PLANE_ALIGNMENT = 256
K_ALIGNMENT = 128

SUPER_K = 256
TILE_ROWS = 16
IQ_TILE_FORMATS = frozenset(
    (
        "GGML_IQ1_M",
        "GGML_IQ2_XXS",
        "GGML_IQ2_XS",
        "MXFP4_E2M1",
        "MXB3_BOOK64",
        "VQ4B6_BOOK32",
        "VQ4B7_BOOK16",
    )
)
BLOCK_ROW_FORMATS = frozenset(("GGML_Q5_K",))
# Bytes of one MXFP4_E2M1 row segment (Section 8.6): eight UE8M0 scales, then 128 code bytes.
MXFP4_SEGMENT_BYTES = 136
# Bytes of one MXB3_BOOK64 row segment (Section 8.7): a base word, eight descriptors, 96 code bytes.
MXB3_SEGMENT_BYTES = 105
# Bytes of one VQ4B6_BOOK32 row segment (Section 8.8): a base byte, eight descriptors, 48 code bytes.
VQ4B6_SEGMENT_BYTES = 57
# Bytes of one VQ4B7_BOOK16 row segment (Section 8.9): the same with 56 code bytes.
VQ4B7_SEGMENT_BYTES = 65
# Bytes of the book table that ends each VQ4B6_BOOK32 or VQ4B7_BOOK16 plane.
VQ4_TABLE_BYTES = 4096
_SEGMENT_BYTES = {
    "MXFP4_E2M1": MXFP4_SEGMENT_BYTES,
    "MXB3_BOOK64": MXB3_SEGMENT_BYTES,
    "VQ4B6_BOOK32": VQ4B6_SEGMENT_BYTES,
    "VQ4B7_BOOK16": VQ4B7_SEGMENT_BYTES,
}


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

IQ_LANE_TILES_V1 = Layout("iq-lane-tiles-v1", 256, IQ_TILE_FORMATS)
GGML_BLOCK_ROWS_V1 = Layout("ggml-block-rows-v1", 256, BLOCK_ROW_FORMATS)

LAYOUTS = MappingProxyType(
    {
        layout.name: layout
        for layout in (
            CONTIGUOUS_LE_V1,
            ROW_SPLIT_K128_V1,
            BLOCKSCALE_K16_M128X4_V1,
            ROW_SCALE_V1,
            MOE_EXPERT_TILES_V1,
            IQ_LANE_TILES_V1,
            GGML_BLOCK_ROWS_V1,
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


@dataclass(frozen=True, slots=True)
class IqLaneTilesGeometry:
    """Byte geometry of `iq-lane-tiles-v1` for ``[experts, rows, K]``."""

    experts: int
    rows: int
    k: int
    block_bytes: int
    tiles: int
    k_blocks: int
    chunk_bytes: int
    table_bytes: int
    plane_bytes: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class GgmlBlockRowsGeometry:
    """Byte geometry of `ggml-block-rows-v1` for ``[..., rows, K]``."""

    rows: int  # product of every dimension but K
    k: int
    block_bytes: int
    row_bytes: int
    payload_bytes: int


def _ggml_format(format: str | GgmlBlockFormat, allowed: frozenset[str], layout: str):
    spec = get_format(format) if isinstance(format, str) else format
    if not isinstance(spec, GgmlBlockFormat) or spec.name not in allowed:
        raise ValueError(f"{layout} requires one of {sorted(allowed)}")
    if GGML_BLOCK_FORMATS[spec.name] != spec:
        raise ValueError(f"numeric format does not match registered {spec.name!r}")
    return spec


def _tile_format(
    format: str | GgmlBlockFormat | MicroscalingFormat | VectorBookFormat,
) -> tuple[str, int]:
    """The name and row segment bytes of a format `iq-lane-tiles-v1` admits."""
    spec = get_format(format) if isinstance(format, str) else format
    if isinstance(spec, MicroscalingFormat | VectorBookFormat):
        registered = {**MICROSCALING_FORMATS, **VECTOR_BOOK_FORMATS}
        if spec.name not in IQ_TILE_FORMATS or registered[spec.name] != spec:
            raise ValueError(f"iq-lane-tiles-v1 requires one of {sorted(IQ_TILE_FORMATS)}")
        return spec.name, _SEGMENT_BYTES[spec.name]
    spec = _ggml_format(spec, IQ_TILE_FORMATS, "iq-lane-tiles-v1")
    return spec.name, spec.block_bytes


def _positive_shape(shape: Sequence[int], ranks: tuple[int, ...], layout: str) -> tuple[int, ...]:
    dims = tuple(int(d) for d in shape)
    if len(dims) not in ranks or any(d <= 0 for d in dims):
        raise ValueError(f"{layout} requires a positive shape of rank {ranks}")
    return dims


def iq_lane_tiles_geometry(
    format: str | GgmlBlockFormat | MicroscalingFormat, shape: Sequence[int]
) -> IqLaneTilesGeometry:
    name, block_bytes = _tile_format(format)
    experts, rows, k = _positive_shape(shape, (3,), "iq-lane-tiles-v1")
    if rows % TILE_ROWS or k % SUPER_K:
        raise ValueError("iq-lane-tiles-v1 requires rows divisible by 16 and K divisible by 256")
    tiles, k_blocks = rows // TILE_ROWS, k // SUPER_K
    chunk_bytes = TILE_ROWS * block_bytes
    table_bytes = VQ4_TABLE_BYTES if name in VECTOR_BOOK_FORMATS else 0
    plane_bytes = tiles * k_blocks * chunk_bytes + table_bytes
    return IqLaneTilesGeometry(
        experts=experts,
        rows=rows,
        k=k,
        block_bytes=block_bytes,
        tiles=tiles,
        k_blocks=k_blocks,
        chunk_bytes=chunk_bytes,
        table_bytes=table_bytes,
        plane_bytes=plane_bytes,
        payload_bytes=experts * plane_bytes,
    )


def ggml_block_rows_geometry(
    format: str | GgmlBlockFormat, shape: Sequence[int]
) -> GgmlBlockRowsGeometry:
    spec = _ggml_format(format, BLOCK_ROW_FORMATS, "ggml-block-rows-v1")
    dims = _positive_shape(shape, (2, 3), "ggml-block-rows-v1")
    k = dims[-1]
    if k % spec.block_elems:
        raise ValueError(f"ggml-block-rows-v1 requires K divisible by {spec.block_elems}")
    rows = prod(dims[:-1])
    row_bytes = k // spec.block_elems * spec.block_bytes
    return GgmlBlockRowsGeometry(
        rows=rows,
        k=k,
        block_bytes=spec.block_bytes,
        row_bytes=row_bytes,
        payload_bytes=rows * row_bytes,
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
    if layout_spec is IQ_LANE_TILES_V1:
        if not isinstance(numeric_spec, GgmlBlockFormat | MicroscalingFormat | VectorBookFormat):
            raise ValueError(
                "iq-lane-tiles-v1 requires a GGML IQ format, MXFP4_E2M1, MXB3_BOOK64, "
                "VQ4B6_BOOK32 or VQ4B7_BOOK16"
            )
        return iq_lane_tiles_geometry(numeric_spec, shape).payload_bytes
    if layout_spec is GGML_BLOCK_ROWS_V1:
        if not isinstance(numeric_spec, GgmlBlockFormat):
            raise ValueError("ggml-block-rows-v1 requires GGML_Q5_K")
        return ggml_block_rows_geometry(numeric_spec, shape).payload_bytes
    raise ValueError(f"unsupported tensor layout: {layout_spec.name!r}")
