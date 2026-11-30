"""Layouts of the admitted GGUF codecs and of `MXFP4_E2M1`: `iq-lane-tiles-v1` and
`ggml-block-rows-v1`.

`ggml-block-rows-v1` stores GGUF super-blocks unchanged in row-major order. `iq-lane-tiles-v1`
rearranges the 256-weight row segments of 16 consecutive rows into one chunk of per-lane streams
(the record contract of `docs/maintainer/storage-layouts.md` Section 8 shared by the sm_120a and
gfx1201 expert kernels). A row segment is a GGUF super-block, or for `MXFP4_E2M1` the 136-byte
segment of Section 8.6 (eight UE8M0 scales, then 128 bytes of E2M1 code pairs). A chunk holds
exactly the bits of its 16 segments: every stream field is a copy of one segment bit field, so the
chunk is a fixed permutation of the segments' bits. This module builds that permutation once per
format from the field placement rules and applies it with numpy; it never decodes a weight. The
independent value decoders of the layout live in
`tools/reference/deepseek_v4_1_flash/ninfer_decode.py`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from math import prod

import numpy as np

from .numeric import (
    GGML_BLOCK_FORMATS,
    MICROSCALING_FORMATS,
    GgmlBlockFormat,
    MicroscalingFormat,
    get_format,
)

SUPER_K = 256
TILE_ROWS = 16
LANES = 32
SUB_BLOCKS = 8  # 32-weight sub-blocks per super-block

IQ_TILE_FORMATS = frozenset(("GGML_IQ1_M", "GGML_IQ2_XXS", "GGML_IQ2_XS", "MXFP4_E2M1"))
BLOCK_ROW_FORMATS = frozenset(("GGML_Q5_K",))
# Bytes of one MXFP4_E2M1 row segment (Section 8.6): eight UE8M0 scales, then 128 code bytes.
MXFP4_SEGMENT_BYTES = 136
# tensor-formats.md Section 3.7: the largest admitted UE8M0 word, so every value is finite in
# binary32 (6 * 2^(252 - 127) = 1.5 * 2^127).
MXFP4_MAX_SCALE_WORD = 252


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


def _tile_format(format: str | GgmlBlockFormat | MicroscalingFormat) -> tuple[str, int]:
    """The name and row segment bytes of a format `iq-lane-tiles-v1` admits."""
    spec = get_format(format) if isinstance(format, str) else format
    if isinstance(spec, MicroscalingFormat):
        if spec.name not in IQ_TILE_FORMATS or MICROSCALING_FORMATS[spec.name] != spec:
            raise ValueError(f"iq-lane-tiles-v1 requires one of {sorted(IQ_TILE_FORMATS)}")
        return spec.name, MXFP4_SEGMENT_BYTES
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
    _, block_bytes = _tile_format(format)
    experts, rows, k = _positive_shape(shape, (3,), "iq-lane-tiles-v1")
    if rows % TILE_ROWS or k % SUPER_K:
        raise ValueError("iq-lane-tiles-v1 requires rows divisible by 16 and K divisible by 256")
    tiles, k_blocks = rows // TILE_ROWS, k // SUPER_K
    chunk_bytes = TILE_ROWS * block_bytes
    plane_bytes = tiles * k_blocks * chunk_bytes
    return IqLaneTilesGeometry(
        experts=experts,
        rows=rows,
        k=k,
        block_bytes=block_bytes,
        tiles=tiles,
        k_blocks=k_blocks,
        chunk_bytes=chunk_bytes,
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


# --- iq-lane-tiles-v1 chunk permutation ---------------------------------------------------------
#
# Input bit b of a chunk's source is bit (b % 8) of byte (b // 8) of the 16 GGUF blocks of local
# rows rho = 0..15 concatenated in rho order. Lane L = 4 g + t owns rows g (r = 0) and g + 8
# (r = 1); entry e = 2 ib + r names its (row, sub-block) pair. Every multi-byte stream field is
# little-endian, so its bit i is bit (i % 8) of its byte i // 8.


class _Placement:
    def __init__(self, chunk_bytes: int, block_bytes: int):
        self.block_bytes = block_bytes
        self.source = np.full(8 * chunk_bytes, -1, dtype=np.int64)

    def field(self, out_bit: int, rho: int, src_bit: int, width: int) -> None:
        """Output bits [out_bit, out_bit + width) copy bits [src_bit, src_bit + width) of row
        rho's block."""
        base = 8 * self.block_bytes * rho + src_bit
        target = self.source[out_bit : out_bit + width]
        if (target != -1).any():
            raise AssertionError("output bit placed twice")
        target[:] = base + np.arange(width)

    def done(self) -> np.ndarray:
        src = self.source
        if (src < 0).any() or not np.array_equal(np.sort(src), np.arange(src.size)):
            raise AssertionError("chunk placement is not a bijection of the block bits")
        return src


def _lanes():
    for lane in range(LANES):
        yield lane, lane >> 2, lane & 3


def _iq2_xxs_source(p: _Placement) -> None:
    # Block: f16 d at byte 0; sub-block ib owns bytes 2 + 8 ib .. + 7: grid indices (byte l for
    # group l), then a u32 with the 7-bit sign index of group l at bits 7 l and ls at bits 28..31.
    for lane, g, t in _lanes():
        for ib in range(SUB_BLOCKS):
            aux1 = 8 * (2 + 8 * ib + 4)
            for r in range(2):
                rho, e = g + 8 * r, 2 * ib + r
                p.field(8 * (16 * lane + e), rho, 8 * (2 + 8 * ib + t), 8)
                half = 8 * (512 + 16 * lane + 8 * (ib >> 2))
                p.field(half + 7 * (2 * (ib & 3) + r), rho, aux1 + 7 * t, 7)
        for k in range(2):
            ib = 2 * t + k
            half = 8 * (512 + 16 * lane + 8 * k)
            for r in range(2):
                p.field(half + 56 + 4 * r, g + 8 * r, 8 * (2 + 8 * ib + 4) + 28, 4)
    for g in range(8):
        for r in range(2):
            p.field(8 * (1024 + 4 * g + 2 * r), g + 8 * r, 0, 16)


def _iq2_xs_source(p: _Placement) -> None:
    # Block: f16 d at byte 0; qs[32] u16 at byte 2 (code k: 9-bit grid index, 7-bit sign index);
    # scales[8] at byte 66 (low nibble: first 16 weights of sub-block ib, high nibble: second 16).
    for lane, g, t in _lanes():
        for ib in range(SUB_BLOCKS):
            for r in range(2):
                e = 2 * ib + r
                stream = 0 if ib < 4 else 512
                p.field(
                    8 * (stream + 16 * lane + 2 * (e & 7)),
                    g + 8 * r,
                    8 * (2 + 2 * (4 * ib + t)),
                    16,
                )
        for k in range(2):
            for r in range(2):
                p.field(8 * (1024 + 4 * lane + 2 * k + r), g + 8 * r, 8 * (66 + 2 * t + k), 8)
    for g in range(8):
        for r in range(2):
            p.field(8 * (1152 + 4 * g + 2 * r), g + 8 * r, 0, 16)


def _iq1_m_source(p: _Placement) -> None:
    # Block: qs[32] at byte 0; qh[16] at byte 32 (group l of sub-block ib: nibble l % 2 of
    # qh[2 ib + l // 2]); four u16 scale words at byte 48: word w holds the 3-bit scales of
    # sub-blocks 2 w (bits 0..5) and 2 w + 1 (bits 6..11), first half then second, and bits
    # 12..15 hold bits 4 w .. 4 w + 3 of the FP16 super-block scale d.
    for lane, g, t in _lanes():
        for ib in range(SUB_BLOCKS):
            for r in range(2):
                rho, e = g + 8 * r, 2 * ib + r
                p.field(8 * (16 * lane + e), rho, 8 * (4 * ib + t), 8)
                p.field(
                    8 * (512 + 8 * lane) + 4 * e, rho, 8 * (32 + 2 * ib + (t >> 1)) + 4 * (t & 1), 4
                )
    for g in range(8):
        for r in range(2):
            rho = g + 8 * r
            for ib in range(SUB_BLOCKS):
                for h in range(2):
                    src = 8 * (48 + 2 * (ib // 2)) + 6 * (ib % 2) + 3 * h
                    p.field(8 * (768 + 12 * g) + 3 * (16 * r + 2 * ib + h), rho, src, 3)
            for w in range(4):
                p.field(8 * (864 + 4 * g + 2 * r) + 4 * w, rho, 8 * (48 + 2 * w) + 12, 4)


def _mxfp4_e2m1_source(p: _Placement) -> None:
    # Segment: byte ib is the UE8M0 scale of sub-block ib; byte 8 + j holds the E2M1 codes of
    # weights 2 j (low nibble) and 2 j + 1 (high nibble), so the eight codes of group t of
    # sub-block ib are the four bytes 8 + 16 ib + 4 t .. + 3, code k in bits 4 k .. 4 k + 3.
    for lane, g, t in _lanes():
        for ib in range(SUB_BLOCKS):
            for r in range(2):
                e = 2 * ib + r
                p.field(
                    8 * (512 * (e >> 2) + 16 * lane + 4 * (e & 3)),
                    g + 8 * r,
                    8 * (8 + 16 * ib + 4 * t),
                    32,
                )
    for g in range(8):
        for r in range(2):
            for ib in range(SUB_BLOCKS):
                p.field(8 * (2048 + 16 * g + 8 * r + ib), g + 8 * r, 8 * ib, 8)


_SOURCES = {
    "GGML_IQ2_XXS": _iq2_xxs_source,
    "GGML_IQ2_XS": _iq2_xs_source,
    "GGML_IQ1_M": _iq1_m_source,
    "MXFP4_E2M1": _mxfp4_e2m1_source,
}


@cache
def chunk_bit_source(format_name: str) -> np.ndarray:
    """``source[p]``: the bit of the 16 concatenated row segments that output chunk bit p
    holds."""
    name, block_bytes = _tile_format(format_name)
    placement = _Placement(TILE_ROWS * block_bytes, block_bytes)
    _SOURCES[name](placement)
    source = placement.done()
    source.setflags(write=False)
    return source


@cache
def _chunk_bit_inverse(format_name: str) -> np.ndarray:
    source = chunk_bit_source(format_name)
    inverse = np.empty_like(source)
    inverse[source] = np.arange(source.size)
    inverse.setflags(write=False)
    return inverse


def _permute_bits(rows: np.ndarray, index: np.ndarray) -> np.ndarray:
    bits = np.unpackbits(rows, axis=1, bitorder="little")
    return np.packbits(np.take(bits, index, axis=1), axis=1, bitorder="little")


def encode_iq_lane_tiles_plane(blocks: np.ndarray, format_name: str) -> np.ndarray:
    """One expert's `iq-lane-tiles-v1` plane from its row segments.

    ``blocks`` is uint8 ``[rows, K / 256, block_bytes]``: row n's segments in K order (GGUF
    super-blocks unchanged, or the `MXFP4_E2M1` segments of `mxfp4_e2m1_segments`). Returns the
    plane, uint8 ``[tiles * K / 256 * chunk_bytes]``, with chunk (m, q) (rows 16 m .. 16 m + 15,
    segment q) at byte (m * K / 256 + q) * chunk_bytes.
    """
    name, block_bytes = _tile_format(format_name)
    if blocks.dtype != np.uint8 or blocks.ndim != 3 or blocks.shape[2] != block_bytes:
        raise TypeError(f"blocks must be uint8 [rows, K/256, {block_bytes}]")
    rows, k_blocks, _ = blocks.shape
    if rows % TILE_ROWS:
        raise ValueError("iq-lane-tiles-v1 requires rows divisible by 16")
    chunks = (
        blocks.reshape(rows // TILE_ROWS, TILE_ROWS, k_blocks, block_bytes)
        .transpose(0, 2, 1, 3)
        .reshape(-1, TILE_ROWS * block_bytes)
    )
    return _permute_bits(chunks, chunk_bit_source(name)).reshape(-1)


def decode_iq_lane_tiles_plane(
    plane: np.ndarray, format_name: str, rows: int, k: int
) -> np.ndarray:
    """The row segments ``[rows, K / 256, block_bytes]`` of one `iq-lane-tiles-v1` plane."""
    name, block_bytes = _tile_format(format_name)
    geometry = iq_lane_tiles_geometry(name, (1, rows, k))
    plane = np.ascontiguousarray(plane, dtype=np.uint8).reshape(-1)
    if plane.size != geometry.plane_bytes:
        raise ValueError(f"plane has {plane.size} bytes, expected {geometry.plane_bytes}")
    chunks = _permute_bits(plane.reshape(-1, geometry.chunk_bytes), _chunk_bit_inverse(name))
    return (
        chunks.reshape(geometry.tiles, geometry.k_blocks, TILE_ROWS, block_bytes)
        .transpose(0, 2, 1, 3)
        .reshape(rows, geometry.k_blocks, block_bytes)
    )


def mxfp4_e2m1_segments(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """The `MXFP4_E2M1` row segments ``[rows, K / 256, 136]`` of one matrix.

    ``codes`` is uint8 ``[rows, K / 2]`` (weight 2 j in the low nibble of byte j, weight 2 j + 1
    in its high nibble) and ``scales`` uint8 ``[rows, K / 32]`` (the UE8M0 word of each 32-weight
    group). Every scale must be an admitted word, at most ``MXFP4_MAX_SCALE_WORD``.
    """
    if codes.dtype != np.uint8 or scales.dtype != np.uint8 or codes.ndim != 2 or scales.ndim != 2:
        raise TypeError("codes and scales must be uint8 matrices")
    rows, half_k = codes.shape
    k = 2 * half_k
    if k % SUPER_K or scales.shape != (rows, k // 32):
        raise ValueError("MXFP4_E2M1 needs K divisible by 256 and one scale per 32 weights")
    if (scales > MXFP4_MAX_SCALE_WORD).any():
        raise ValueError(f"MXFP4_E2M1 scale words must not exceed {MXFP4_MAX_SCALE_WORD}")
    k_blocks = k // SUPER_K
    segments = np.empty((rows, k_blocks, MXFP4_SEGMENT_BYTES), dtype=np.uint8)
    segments[:, :, :SUB_BLOCKS] = scales.reshape(rows, k_blocks, SUB_BLOCKS)
    segments[:, :, SUB_BLOCKS:] = codes.reshape(rows, k_blocks, SUPER_K // 2)
    return segments
