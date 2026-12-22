"""`MXB3_BOOK64`: the book table, the segment formula, the encoder and the stored-plane decoder.

The segment decoder here evaluates `tensor-formats.md` Section 3.8 one weight at a time. The
encoder is compared with an exhaustive search over books and entries in exact arithmetic.
"""

from __future__ import annotations

import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from tools.artifact.geometry import MXB3_SEGMENT_BYTES as SEGMENT_BYTES
from tools.artifact.ggml_layouts import encode_iq_lane_tiles_plane
from tools.artifact.mxb3 import BOOKS, pack_segments
from tools.convert.deepseek_v4_1_flash.mxb3_encode import encode
from tools.reference.deepseek_v4_1_flash.ninfer_decode import decode_mxb3_book64_plane

E2M1 = [Fraction(v, 2) for v in (0, 1, 2, 3, 4, 6, 8, 12)]
ROOT = Path(__file__).resolve().parents[2]


def segment_values(segment: bytes) -> list[Fraction]:
    out = []
    for ib in range(8):
        descriptor = segment[1 + ib]
        codes = int.from_bytes(segment[9 + 12 * ib : 21 + 12 * ib], "little")
        scale = Fraction(2) ** (segment[0] - (descriptor >> 6) - 131)
        out += [BOOKS[descriptor & 63][(codes >> (3 * k)) & 7] * scale for k in range(32)]
    return out


def source_values(codes: np.ndarray, scales: np.ndarray) -> list[list[Fraction]]:
    rows = []
    for row_codes, row_scales in zip(codes, scales, strict=True):
        words = [(int(b) >> shift) & 15 for b in row_codes for shift in (0, 4)]
        rows.append(
            [
                (-1 if w & 8 else 1) * E2M1[w & 7] * Fraction(2) ** (int(row_scales[k // 32]) - 127)
                for k, w in enumerate(words)
            ]
        )
    return rows


def random_source(rng, rows, k):
    codes = rng.integers(0, 256, (rows, k // 2), dtype=np.uint8)
    scales = rng.integers(117, 121, (rows, k // 32), dtype=np.uint8)
    return codes, scales


def test_books_match_the_kernel_table():
    assert len(BOOKS) == 64 and len(set(BOOKS)) == 64
    for book in BOOKS:
        assert len(book) == 8 and list(book) == sorted(set(book)) and max(map(abs, book)) <= 96
    header = (ROOT / "src/ops/kernel/iq_grids.h").read_text()
    table = header[header.index("kMxb3Books[64] = {") :]
    words = re.findall(r"0x([0-9a-f]{16})ULL", table[: table.index("};")])
    assert [tuple(np.frombuffer(bytes.fromhex(w)[::-1], np.int8).tolist()) for w in words] == [
        tuple(book) for book in BOOKS
    ]


def test_every_book_offset_and_code_decodes_through_the_tiles():
    rng = np.random.default_rng(1)
    segments = rng.integers(0, 256, (32, 8, SEGMENT_BYTES), dtype=np.uint8)
    segments[..., 0] = rng.integers(8, 253, segments.shape[:2])
    segments[0, 0, 0], segments[0, 1, 0] = 8, 252
    # Every descriptor byte with every code.
    segments[..., 1:9] = np.arange(2048).reshape(32, 8, 8) % 256
    every_code = sum((k % 8) << (3 * k) for k in range(32))
    segments[:4, :, 9:] = np.frombuffer(every_code.to_bytes(12, "little") * 8, np.uint8)
    got = decode_mxb3_book64_plane(encode_iq_lane_tiles_plane(segments, "MXB3_BOOK64"), 32, 2048)
    for row in range(32):
        want = [v for q in range(8) for v in segment_values(segments[row, q].tobytes())]
        assert [Fraction(float(v)) for v in got[row]] == want


def test_encoder_is_the_exhaustive_optimum():
    rng = np.random.default_rng(2)
    codes, scales = random_source(rng, 4, 256)
    # Exponents farther apart than a segment stores, a zero sub-block and a zero segment.
    scales[1, :] = [120, 119, 118, 117, 116, 114, 110, 90]
    codes[2, 16:32] = 0x80
    scales[2, 1] = 0
    codes[3] = 0
    importance = rng.integers(1, 1 << 24, 256).astype(np.float64)
    importance.reshape(8, 32)[:, 0] = 1 << 24  # the scaling to integers is then exact
    segments = encode(codes, scales, importance)
    source = source_values(codes, scales)
    for row in range(4):
        got = segment_values(segments[row, 0].tobytes())
        for ib in range(8):
            span = slice(32 * ib, 32 * ib + 32)
            weights = [Fraction(int(w)) for w in importance[span]]
            values = source[row][span]
            unit = Fraction(2) ** (
                int(segments[row, 0, 0]) - (int(segments[row, 0, 1 + ib]) >> 6) - 131
            )
            best = min(
                sum(
                    w * min((v - e * unit) ** 2 for e in book)
                    for w, v in zip(weights, values, strict=True)
                )
                for book in BOOKS
            )
            error = sum(
                w * (v - q) ** 2 for w, v, q in zip(weights, values, got[span], strict=True)
            )
            assert error == best
    assert segments[1, 0, 0] == 120
    assert (segments[1, 0, 1:9] >> 6).tolist() == [0, 1, 2, 3, 3, 3, 3, 3]
    assert not any(segment_values(segments[3, 0].tobytes()))


def test_encoder_input_contract():
    codes, scales = random_source(np.random.default_rng(3), 2, 256)
    codes |= 1  # no zero sub-block
    ones = np.ones(256)
    # The common factor of the importance does not matter, and columns without any weigh alike.
    assert np.array_equal(encode(codes, scales, ones), encode(codes, scales, 7.0 * ones))
    assert np.array_equal(encode(codes, scales, ones), encode(codes, scales, 0.0 * ones))
    for word in (7, 253):
        bad = scales.copy()
        bad[1, 3] = word
        with pytest.raises(ValueError, match="exponent words"):
            encode(codes, bad, ones)
    for bad in (-ones, ones * np.nan):
        with pytest.raises(ValueError, match="importance"):
            encode(codes, scales, bad)
    with pytest.raises(ValueError, match="base word"):
        pack_segments(
            *(np.zeros(s, np.int64) for s in ((1, 1), (1, 1, 8), (1, 1, 8), (1, 1, 8, 32)))
        )


def fnv1a(data: bytes) -> int:
    value = 0xCBF29CE484222325
    for byte in data:
        value = (value ^ byte) * 0x100000001B3 % (1 << 64)
    return value


def test_golden_chunk_matches_the_cpp_reference():
    """The digests of `tests/ops/test_mxb3_record_reference.cpp`, on the input it describes."""
    rho, i = np.arange(16)[:, None], np.arange(SEGMENT_BYTES)[None, :]
    segments = ((37 * rho + 101 * i + i * i // 7) % 256).astype(np.uint8)
    segments[:, 0] = 8 + 16 * np.arange(16)
    plane = encode_iq_lane_tiles_plane(segments[:, None, :], "MXB3_BOOK64")
    values = decode_mxb3_book64_plane(plane, 16, 256)
    source = (ROOT / "tests/ops/test_mxb3_record_reference.cpp").read_text()
    for name, data in (("Chunk", plane.tobytes()), ("Value", values.astype("<f4").tobytes())):
        assert f"k{name}Digest = 0x{fnv1a(data):016x}ULL" in source
