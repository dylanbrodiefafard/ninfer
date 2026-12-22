"""Layouts of the admitted GGUF codecs, `MXFP4_E2M1`, `MXB3_BOOK64`, `VQ4B6_BOOK32` and
`VQ4B7_BOOK16`: `iq-lane-tiles-v1` and `ggml-block-rows-v1`.

`ggml-block-rows-v1` stores GGUF super-blocks unchanged in row-major order. `iq-lane-tiles-v1`
rearranges the 256-weight row segments of 16 consecutive rows into one chunk of per-lane streams
(the record contract of `docs/maintainer/storage-layouts.md` Section 8 shared by the sm_120a and
gfx1201 expert kernels). A row segment is a GGUF super-block, or for `MXFP4_E2M1` the 136-byte
segment of Section 8.6 (eight UE8M0 scales, then 128 bytes of E2M1 code pairs), or for
`MXB3_BOOK64` the 105-byte segment of Section 8.7 and for `VQ4B6_BOOK32` and `VQ4B7_BOOK16`
the 57-byte and 65-byte segments of Sections 8.8 and 8.9. A chunk holds
exactly the bits of its 16 segments: every stream field is a copy of one segment bit field, so the
chunk is a fixed permutation of the segments' bits. This module builds that permutation once per
format from the field placement rules and applies it with numpy; it never decodes a weight. The
independent value decoders of the layout live in
`tools/reference/deepseek_v4_1_flash/ninfer_decode.py`.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from .geometry import (
    MXFP4_SEGMENT_BYTES,
    SUPER_K,
    TILE_ROWS,
    _tile_format,
    iq_lane_tiles_geometry,
)

LANES = 32
SUB_BLOCKS = 8  # 32-weight sub-blocks per super-block

# tensor-formats.md Section 3.7: the largest admitted UE8M0 word, so every value is finite in
# binary32 (6 * 2^(252 - 127) = 1.5 * 2^127).
MXFP4_MAX_SCALE_WORD = 252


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


def _mxb3_book64_source(p: _Placement) -> None:
    # Segment: byte 0 is the base word, byte 1 + ib the descriptor of sub-block ib, and weight k of
    # sub-block ib has its 3-bit code at bit 3 k of byte 9 + 12 ib. Sub-blocks 4 q .. 4 q + 3 of a
    # lane's row share word 2 q + r of the three code streams: code j of sub-block 4 q + s is in
    # bits 4 j .. 4 j + 2 of stream s's word for s < 3, and bit b of code j of sub-block 4 q + 3 in
    # bit 4 j + 3 of stream b's word.
    for lane, g, t in _lanes():
        for ib in range(SUB_BLOCKS):
            for r in range(2):
                rho, s = g + 8 * r, ib & 3
                word = 8 * (16 * lane + 4 * (2 * (ib >> 2) + r))
                for j in range(8):
                    code = 8 * (9 + 12 * ib) + 3 * (8 * t + j)
                    if s < 3:
                        p.field(8 * 512 * s + word + 4 * j, rho, code, 3)
                    else:
                        for b in range(3):
                            p.field(8 * 512 * b + word + 4 * j + 3, rho, code + b, 1)
    for g in range(8):
        for r in range(2):
            for ib in range(SUB_BLOCKS):
                p.field(8 * (1536 + 16 * g + 8 * r + ib), g + 8 * r, 8 * (1 + ib), 8)
            p.field(8 * (1664 + 2 * g + r), g + 8 * r, 0, 8)


def _vq4b6_book32_source(p: _Placement) -> None:
    # Segment: byte 0 is the base byte, byte 1 + ib the descriptor of sub-block ib, and its group m
    # (weights 4 m .. 4 m + 3) has its 6-bit code at bit 6 m of byte 9 + 6 ib. A lane's row has
    # sixteen codes n = 2 ib + h, h the half of the lane's eight weights: codes 0 .. 14 fill bits
    # 0 .. 29 of the row's three words, five to a word, and code 15 their top two bits.
    for lane, g, t in _lanes():
        for r in range(2):
            words = [
                8 * (16 * lane + 4 * r),
                8 * (16 * lane + 4 * (2 + r)),
                8 * (512 + 8 * lane + 4 * r),
            ]
            for n in range(16):
                code = 8 * (9 + 6 * (n >> 1)) + 6 * (2 * t + (n & 1))
                if n < 15:
                    p.field(words[n // 5] + 6 * (n % 5), g + 8 * r, code, 6)
                else:
                    for u in range(3):
                        p.field(words[u] + 30, g + 8 * r, code + 2 * u, 2)
    for g in range(8):
        for r in range(2):
            for ib in range(SUB_BLOCKS):
                p.field(8 * (768 + 16 * g + 8 * r + ib), g + 8 * r, 8 * (1 + ib), 8)
            p.field(8 * (896 + 2 * g + r), g + 8 * r, 0, 8)


def _vq4b7_book16_source(p: _Placement) -> None:
    # Segment as for VQ4B6_BOOK32, with group m's 7-bit code at bit 7 m of byte 9 + 7 ib. A lane's row
    # joins its sixteen codes n = 2 ib + h into one 112-bit stream, code n at bit 7 n, and stores it as
    # three words and a halfword.
    for lane, g, t in _lanes():
        for r in range(2):
            pieces = [
                8 * (16 * lane + 4 * r),
                8 * (16 * lane + 4 * (2 + r)),
                8 * (512 + 8 * lane + 4 * r),
                8 * (768 + 4 * lane + 2 * r),
            ]
            for n in range(16):
                code = 8 * (9 + 7 * (n >> 1)) + 7 * (2 * t + (n & 1))
                for bit in range(7):
                    at = 7 * n + bit
                    p.field(pieces[at // 32] + at % 32, g + 8 * r, code + bit, 1)
    for g in range(8):
        for r in range(2):
            for ib in range(SUB_BLOCKS):
                p.field(8 * (896 + 16 * g + 8 * r + ib), g + 8 * r, 8 * (1 + ib), 8)
            p.field(8 * (1024 + 2 * g + r), g + 8 * r, 0, 8)


_SOURCES = {
    "GGML_IQ2_XXS": _iq2_xxs_source,
    "GGML_IQ2_XS": _iq2_xs_source,
    "GGML_IQ1_M": _iq1_m_source,
    "MXFP4_E2M1": _mxfp4_e2m1_source,
    "MXB3_BOOK64": _mxb3_book64_source,
    "VQ4B6_BOOK32": _vq4b6_book32_source,
    "VQ4B7_BOOK16": _vq4b7_book16_source,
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
def chunk_bit_inverse(format_name: str) -> np.ndarray:
    """Read-only map from each row-segment bit to its source bit in the stored chunk."""
    source = chunk_bit_source(format_name)
    inverse = np.empty_like(source)
    inverse[source] = np.arange(source.size)
    inverse.setflags(write=False)
    return inverse


def _permute_bits(rows: np.ndarray, index: np.ndarray) -> np.ndarray:
    bits = np.unpackbits(rows, axis=1, bitorder="little")
    return np.packbits(np.take(bits, index, axis=1), axis=1, bitorder="little")


def encode_iq_lane_tiles_plane(
    blocks: np.ndarray, format_name: str, table: np.ndarray | None = None
) -> np.ndarray:
    """One expert's `iq-lane-tiles-v1` plane from its row segments.

    ``blocks`` is uint8 ``[rows, K / 256, block_bytes]``: row n's segments in K order (GGUF
    super-blocks unchanged, or the segments of `mxfp4_e2m1_segments`, `mxb3.pack_segments` or
    `vq4_encode.encode`).
    ``table`` holds the 4096 bytes of a VQ4B6_BOOK32 or VQ4B7_BOOK16 plane's books; the other formats take none.
    Returns the plane, uint8 ``[plane_bytes]``, with chunk (m, q) (rows 16 m .. 16 m + 15,
    segment q) at byte (m * K / 256 + q) * chunk_bytes and the table after the last chunk.
    """
    name, block_bytes = _tile_format(format_name)
    if blocks.dtype != np.uint8 or blocks.ndim != 3 or blocks.shape[2] != block_bytes:
        raise TypeError(f"blocks must be uint8 [rows, K/256, {block_bytes}]")
    rows, k_blocks, _ = blocks.shape
    if rows % TILE_ROWS:
        raise ValueError("iq-lane-tiles-v1 requires rows divisible by 16")
    table_bytes = iq_lane_tiles_geometry(name, (1, rows, k_blocks * SUPER_K)).table_bytes
    end = np.zeros(0, np.uint8) if table is None else np.ascontiguousarray(table).view(np.uint8)
    if end.size != table_bytes:
        raise ValueError(f"a {name} plane needs a table of {table_bytes} bytes")
    chunks = (
        blocks.reshape(rows // TILE_ROWS, TILE_ROWS, k_blocks, block_bytes)
        .transpose(0, 2, 1, 3)
        .reshape(-1, TILE_ROWS * block_bytes)
    )
    tiles = _permute_bits(chunks, chunk_bit_source(name)).reshape(-1)
    return np.concatenate((tiles, end.reshape(-1))) if table_bytes else tiles


def decode_iq_lane_tiles_plane(
    plane: np.ndarray, format_name: str, rows: int, k: int
) -> np.ndarray:
    """The row segments ``[rows, K / 256, block_bytes]`` of one `iq-lane-tiles-v1` plane, without
    its table."""
    name, block_bytes = _tile_format(format_name)
    geometry = iq_lane_tiles_geometry(name, (1, rows, k))
    plane = np.ascontiguousarray(plane, dtype=np.uint8).reshape(-1)
    if plane.size != geometry.plane_bytes:
        raise ValueError(f"plane has {plane.size} bytes, expected {geometry.plane_bytes}")
    tiles = plane[: plane.size - geometry.table_bytes]
    chunks = _permute_bits(tiles.reshape(-1, geometry.chunk_bytes), chunk_bit_inverse(name))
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
