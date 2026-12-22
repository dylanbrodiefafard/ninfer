"""`iq-lane-tiles-v1` and `ggml-block-rows-v1` against their storage-layouts.md definitions.

The field check reads every stream field of a chunk where `storage-layouts.md` Section 8 places
it and compares it with the block field of `tensor-formats.md` Sections 3.6 to 3.10, one scalar
at a time; it shares no code with the vectorized bit-permutation encoder.
"""

from __future__ import annotations

import numpy as np
import pytest

from tools.artifact.geometry import encoded_size, ggml_block_rows_geometry, iq_lane_tiles_geometry
from tools.artifact.ggml_layouts import decode_iq_lane_tiles_plane, encode_iq_lane_tiles_plane

BLOCK = {
    "GGML_IQ2_XXS": 66,
    "GGML_IQ2_XS": 74,
    "GGML_IQ1_M": 56,
    "MXFP4_E2M1": 136,
    "MXB3_BOOK64": 105,
    "VQ4B6_BOOK32": 57,
    "VQ4B7_BOOK16": 65,
}


def _u(raw: bytes, byte: int, count: int) -> int:
    return int.from_bytes(raw[byte : byte + count], "little")


def _bits(raw: bytes, bit: int, width: int) -> int:
    return (int.from_bytes(raw, "little") >> bit) & ((1 << width) - 1)


def _gguf_fields(fmt: str, block: bytes, ib: int, t: int) -> dict[str, int]:
    """The fields of group t of sub-block ib (tensor-formats.md Sections 3.6 to 3.10)."""
    if fmt == "MXFP4_E2M1":
        # Weights 32 ib + 8 t + k, k < 8: code bytes 8 + 16 ib + 4 t .. +3, the even weight low.
        return {"codes": _u(block, 8 + 16 * ib + 4 * t, 4), "scale": block[ib]}
    if fmt == "VQ4B6_BOOK32":
        codes = _u(block, 9 + 6 * ib, 6) >> (12 * t)
        return {
            **{f"code{h}": (codes >> (6 * h)) & 63 for h in range(2)},
            "descriptor": block[1 + ib],
            "base": block[0],
        }
    if fmt == "VQ4B7_BOOK16":
        codes = _u(block, 9 + 7 * ib, 7) >> (14 * t)
        return {
            **{f"code{h}": (codes >> (7 * h)) & 127 for h in range(2)},
            "descriptor": block[1 + ib],
            "base": block[0],
        }
    if fmt == "MXB3_BOOK64":
        codes = _u(block, 9 + 12 * ib, 12) >> (24 * t)
        return {
            **{f"code{j}": (codes >> (3 * j)) & 7 for j in range(8)},
            "descriptor": block[1 + ib],
            "base": block[0],
        }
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
    """The same fields read from the lane streams (storage-layouts.md Sections 8.2-8.4, 8.6-8.9)."""
    g, e = lane // 4, 2 * ib + r
    if fmt == "MXFP4_E2M1":
        return {
            "codes": _u(chunk, 512 * (e // 4) + 16 * lane + 4 * (e % 4), 4),
            "scale": chunk[2048 + 16 * g + 8 * r + ib],
        }
    if fmt == "VQ4B6_BOOK32":
        words = [_u(chunk, 16 * lane + 4 * (2 * u + r), 4) for u in range(2)]
        words.append(_u(chunk, 512 + 8 * lane + 4 * r, 4))
        codes = [(words[n // 5] >> (6 * (n % 5))) & 63 for n in range(15)]
        codes.append(sum((words[u] >> 30) << (2 * u) for u in range(3)))
        return {
            **{f"code{h}": codes[2 * ib + h] for h in range(2)},
            "descriptor": chunk[768 + 16 * g + 8 * r + ib],
            "base": chunk[896 + 2 * g + r],
        }
    if fmt == "VQ4B7_BOOK16":
        stream = sum(_u(chunk, 16 * lane + 4 * (2 * u + r), 4) << (32 * u) for u in range(2))
        stream |= _u(chunk, 512 + 8 * lane + 4 * r, 4) << 64
        stream |= _u(chunk, 768 + 4 * lane + 2 * r, 2) << 96
        return {
            **{f"code{h}": (stream >> (7 * (2 * ib + h))) & 127 for h in range(2)},
            "descriptor": chunk[896 + 16 * g + 8 * r + ib],
            "base": chunk[1024 + 2 * g + r],
        }
    if fmt == "MXB3_BOOK64":
        at = 16 * lane + 4 * (2 * (ib // 4) + r)
        words = [_u(chunk, 512 * s + at, 4) for s in range(3)]
        s = ib % 4
        return {
            **{
                f"code{j}": (words[s] >> (4 * j)) & 7
                if s < 3
                else sum(((words[b] >> (4 * j + 3)) & 1) << b for b in range(3))
                for j in range(8)
            },
            "descriptor": chunk[1536 + 16 * g + 8 * r + ib],
            "base": chunk[1664 + 2 * g + r],
        }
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


def _table(rng, geometry):
    """Random bytes for the decode table of a plane that holds one."""
    size = geometry.table_bytes
    return rng.integers(0, 256, size, dtype=np.uint8) if size else None


@pytest.mark.parametrize("fmt", sorted(BLOCK))
def test_every_stream_field_is_its_gguf_field(fmt):
    rng = np.random.default_rng(29)
    blocks = rng.integers(0, 256, size=(32, 2, BLOCK[fmt]), dtype=np.uint8)
    if fmt == "MXFP4_E2M1":
        blocks[..., :8] %= 253  # scale words above 252 are not admitted
    geometry = iq_lane_tiles_geometry(fmt, (1, 32, 512))
    table = _table(rng, geometry)
    plane = encode_iq_lane_tiles_plane(blocks, fmt, table)
    assert plane.size == geometry.plane_bytes == blocks.size + geometry.table_bytes
    assert table is None or np.array_equal(plane[blocks.size :], table)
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


@pytest.mark.parametrize(
    "fmt",
    (
        "GGML_IQ2_XXS",
        "GGML_IQ2_XS",
        "GGML_IQ1_M",
        "MXB3_BOOK64",
        "VQ4B6_BOOK32",
        "VQ4B7_BOOK16",
    ),
)
def test_delta_gate_up_lanes_keep_projection_and_rows(fmt):
    from tools.convert.deepseek_v4_1_flash.convert import gate_up_lane_plane

    rng = np.random.default_rng(614)
    g, u = rng.integers(0, 256, (2, 16, 2, BLOCK[fmt]), dtype=np.uint8)
    geometry = iq_lane_tiles_geometry(fmt, (1, 32, 512))
    plane = gate_up_lane_plane(g, u, fmt, _table(rng, geometry))
    for tile_y in range(2):
        for tile_x in range(2):
            offset = (tile_y * 2 + tile_x) * geometry.chunk_bytes
            chunk = plane[offset : offset + geometry.chunk_bytes].tobytes()
            for lane in range(32):
                row = tile_y * 8 + lane // 4
                for ib in range(8):
                    assert _chunk_fields(fmt, chunk, lane, ib, 0) == _gguf_fields(
                        fmt, g[row, tile_x].tobytes(), ib, lane % 4
                    )
                    assert _chunk_fields(fmt, chunk, lane, ib, 1) == _gguf_fields(
                        fmt, u[row, tile_x].tobytes(), ib, lane % 4
                    )


def test_geometry_and_registry():
    assert encoded_size("iq-lane-tiles-v1", "GGML_IQ2_XS", (192, 4608, 5120)) == 192 * 6819840
    assert encoded_size("iq-lane-tiles-v1", "GGML_IQ1_M", (192, 5120, 2304)) == 192 * 2580480
    assert encoded_size("iq-lane-tiles-v1", "MXFP4_E2M1", (64, 4608, 5120)) == 64 * 12533760
    assert encoded_size("iq-lane-tiles-v1", "MXFP4_E2M1", (64, 5120, 2304)) == 64 * 6266880
    assert encoded_size("iq-lane-tiles-v1", "MXB3_BOOK64", (3, 4608, 5120)) == 3 * 9676800
    assert encoded_size("iq-lane-tiles-v1", "MXB3_BOOK64", (3, 5120, 2304)) == 3 * 4838400
    assert encoded_size("iq-lane-tiles-v1", "VQ4B6_BOOK32", (3, 4608, 5120)) == 3 * 5257216
    assert encoded_size("iq-lane-tiles-v1", "VQ4B6_BOOK32", (3, 5120, 2304)) == 3 * 2630656
    assert encoded_size("iq-lane-tiles-v1", "VQ4B7_BOOK16", (3, 4608, 5120)) == 3 * 5994496
    assert encoded_size("iq-lane-tiles-v1", "VQ4B7_BOOK16", (3, 5120, 2304)) == 3 * 2999296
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


def test_mxfp4_rejects_scales_above_252():
    from tools.artifact.ggml_layouts import mxfp4_e2m1_segments

    codes = np.zeros((16, 128), dtype=np.uint8)
    scales = np.full((16, 8), 127, dtype=np.uint8)
    assert mxfp4_e2m1_segments(codes, scales).shape == (16, 1, 136)
    scales[3, 5] = 253
    with pytest.raises(ValueError):
        mxfp4_e2m1_segments(codes, scales)
