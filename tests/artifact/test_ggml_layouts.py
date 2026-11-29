"""`iq-lane-tiles-v1` and `ggml-block-rows-v1` against their storage-layouts.md definitions.

The field check reads every stream field of a chunk where `storage-layouts.md` Section 8 places
it and compares it with the GGUF block field of `tensor-formats.md` Section 3.6, one scalar at a
time; it shares no code with the vectorized bit-permutation encoder.
"""

from __future__ import annotations

import numpy as np
import pytest

from tools.artifact.ggml_layouts import (
    decode_iq_lane_tiles_plane,
    encode_iq_lane_tiles_plane,
    ggml_block_rows_geometry,
    iq_lane_tiles_geometry,
)
from tools.artifact.layouts import encoded_size

BLOCK = {"GGML_IQ2_XXS": 66, "GGML_IQ2_XS": 74, "GGML_IQ1_M": 56}


def _u(raw: bytes, byte: int, count: int) -> int:
    return int.from_bytes(raw[byte : byte + count], "little")


def _bits(raw: bytes, bit: int, width: int) -> int:
    return (int.from_bytes(raw, "little") >> bit) & ((1 << width) - 1)


def _gguf_fields(fmt: str, block: bytes, ib: int, t: int) -> dict[str, int]:
    """The GGUF fields of group t of sub-block ib (tensor-formats.md Section 3.6)."""
    if fmt == "GGML_IQ2_XXS":
        aux = _u(block, 2 + 8 * ib + 4, 4)
        return {
            "index": block[2 + 8 * ib + t],
            "sign": (aux >> (7 * t)) & 127,
            "scale": aux >> 28,
            "d": _u(block, 0, 2),
        }
    if fmt == "GGML_IQ2_XS":
        return {
            "code": _u(block, 2 + 2 * (4 * ib + t), 2),
            "scale_byte": block[66 + ib],
            "d": _u(block, 0, 2),
        }
    words = [_u(block, 48 + 2 * w, 2) for w in range(4)]
    d = sum(((words[w] >> 12) & 15) << (4 * w) for w in range(4))
    nibble = (block[32 + 2 * ib + t // 2] >> (4 * (t % 2))) & 15
    return {
        "qs": block[4 * ib + t],
        "qh": nibble,
        "scale0": (words[ib // 2] >> (6 * (ib % 2))) & 7,
        "scale1": (words[ib // 2] >> (6 * (ib % 2) + 3)) & 7,
        "d": d,
    }


def _chunk_fields(fmt: str, chunk: bytes, lane: int, ib: int, r: int) -> dict[str, int]:
    """The same fields read from the lane streams (storage-layouts.md Sections 8.2-8.4)."""
    g, e = lane // 4, 2 * ib + r
    if fmt == "GGML_IQ2_XXS":
        word = _u(chunk, 512 + 16 * lane + 8 * (ib // 4), 8)
        # ls of sub-block ib, row (g, r) is in lane (g, ib // 2), word ib % 2, bits 56 + 4 r.
        ls_word = _u(chunk, 512 + 16 * (4 * g + ib // 2) + 8 * (ib % 2), 8)
        return {
            "index": chunk[16 * lane + e],
            "sign": (word >> (7 * (2 * (ib % 4) + r))) & 127,
            "scale": (ls_word >> (56 + 4 * r)) & 15,
            "d": _u(chunk, 1024 + 4 * g + 2 * r, 2),
        }
    if fmt == "GGML_IQ2_XS":
        at = 16 * lane + 2 * e if ib < 4 else 512 + 16 * lane + 2 * (e - 8)
        return {
            "code": _u(chunk, at, 2),
            "scale_byte": chunk[1024 + 4 * (4 * g + ib // 2) + 2 * (ib % 2) + r],
            "d": _u(chunk, 1152 + 4 * g + 2 * r, 2),
        }
    scales = chunk[768 + 12 * g : 768 + 12 * g + 12]
    return {
        "qs": chunk[16 * lane + e],
        "qh": (_u(chunk, 512 + 8 * lane, 8) >> (4 * e)) & 15,
        "scale0": _bits(scales, 3 * (16 * r + 2 * ib), 3),
        "scale1": _bits(scales, 3 * (16 * r + 2 * ib + 1), 3),
        "d": _u(chunk, 864 + 4 * g + 2 * r, 2),
    }


@pytest.mark.parametrize("fmt", sorted(BLOCK))
def test_every_stream_field_is_its_gguf_field(fmt):
    rng = np.random.default_rng(29)
    blocks = rng.integers(0, 256, size=(32, 2, BLOCK[fmt]), dtype=np.uint8)
    plane = encode_iq_lane_tiles_plane(blocks, fmt)
    geometry = iq_lane_tiles_geometry(fmt, (1, 32, 512))
    assert plane.size == geometry.plane_bytes == blocks.size
    for m in range(2):
        for q in range(2):
            at = (m * 2 + q) * geometry.chunk_bytes
            chunk = plane[at : at + geometry.chunk_bytes].tobytes()
            for lane in range(32):
                for ib in range(8):
                    for r in range(2):
                        row = 16 * m + lane // 4 + 8 * r
                        source = _gguf_fields(fmt, blocks[row, q].tobytes(), ib, lane % 4)
                        assert _chunk_fields(fmt, chunk, lane, ib, r) == source
    assert np.array_equal(decode_iq_lane_tiles_plane(plane, fmt, 32, 512), blocks)


def test_geometry_and_registry():
    assert encoded_size("iq-lane-tiles-v1", "GGML_IQ2_XS", (192, 4608, 5120)) == 192 * 6819840
    assert encoded_size("iq-lane-tiles-v1", "GGML_IQ1_M", (192, 5120, 2304)) == 192 * 2580480
    assert encoded_size("ggml-block-rows-v1", "GGML_Q5_K", (8, 1024, 4096)) == 23068672
    assert ggml_block_rows_geometry("GGML_Q5_K", (129280, 5120)).row_bytes == 3520
    with pytest.raises(ValueError):
        encoded_size("iq-lane-tiles-v1", "GGML_Q5_K", (1, 16, 256))
    with pytest.raises(ValueError):
        encoded_size("ggml-block-rows-v1", "GGML_IQ1_M", (16, 256))
    with pytest.raises(ValueError):
        iq_lane_tiles_geometry("GGML_IQ2_XXS", (1, 24, 256))
    with pytest.raises(ValueError):
        ggml_block_rows_geometry("GGML_Q5_K", (4, 320))
