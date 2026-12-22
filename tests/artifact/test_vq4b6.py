"""`VQ4B6_BOOK32`: the book tables, the tile layout with the reference decoder, and the encoder.

The oracle here reads a row segment field by field from `docs/maintainer/tensor-formats.md` Section
3.9 in exact rational arithmetic.
"""

import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from tools.artifact.geometry import VQ4B6_SEGMENT_BYTES as SEGMENT_BYTES
from tools.artifact.ggml_layouts import encode_iq_lane_tiles_plane
from tools.artifact.vq4b6 import BOOKS, SCALE_PER_RMS
from tools.convert.deepseek_v4_1_flash.vq4_encode import encode
from tools.reference.deepseek_v4_1_flash.ninfer_decode import decode_vq4b6_book32_plane

ROOT = Path(__file__).resolve().parents[2]


def row_scale(base: int) -> Fraction:
    return Fraction(8 + base % 8, 8) * Fraction(2) ** (base // 8 - 32)


def code_values(book: int, code: int) -> list[int]:
    entry = BOOKS[book, code % 32].tolist()
    return [-1 - v for v in entry] if code >= 32 else entry


def segment_fields(segment: bytes):
    codes = [
        [
            int.from_bytes(segment[9 + 6 * ib : 15 + 6 * ib], "little") >> (6 * m) & 63
            for m in range(8)
        ]
        for ib in range(8)
    ]
    return segment[0], [d % 32 for d in segment[1:9]], [d >> 5 for d in segment[1:9]], codes


def segment_values(segment: bytes) -> list[Fraction]:
    base, books, gains, codes = segment_fields(segment)
    return [
        v * (7 + gains[ib]) * row_scale(base)
        for ib in range(8)
        for code in codes[ib]
        for v in code_values(books[ib], code)
    ]


def test_books_are_distinct_and_equal_the_kernel_table():
    assert BOOKS.shape == (32, 32, 4) and BOOKS.dtype == np.int8
    for book in range(32):
        codes = {tuple(code_values(book, code)) for code in range(64)}
        assert len(codes) == 64
    header = (ROOT / "src/ops/kernel/iq_grids.h").read_text()
    table = header[header.index("kVq4b6Books[1024] = {") :]
    words = [int(w, 16) for w in re.findall(r"0x([0-9a-f]{8})U", table[: table.index("};")])]
    assert np.array_equal(np.array(words, "<u4"), BOOKS.reshape(-1, 4).copy().view("<u4")[:, 0])


def test_every_descriptor_and_code_decodes_through_the_tiles():
    rng = np.random.default_rng(1)
    segments = rng.integers(0, 256, (32, 8, SEGMENT_BYTES), dtype=np.uint8)
    segments[..., 0] = np.arange(256).reshape(32, 8)
    segments[..., 1:9] = np.arange(2048).reshape(32, 8, 8) % 256
    plane = encode_iq_lane_tiles_plane(segments, "VQ4B6_BOOK32")
    got = decode_vq4b6_book32_plane(plane, 32, 2048)
    for row in range(32):
        want = [v for q in range(8) for v in segment_values(segments[row, q].tobytes())]
        assert [Fraction(float(v)) for v in got[row]] == want


def source_rows(rng, count, columns):
    """Rows with the shape of the target's weights: a scale per 32 weights and a few large ones."""
    scale = np.exp2(rng.integers(-8, -5, (count, columns // 32))).repeat(32, axis=1)
    return (rng.standard_t(6, (count, columns)) * scale).astype(np.float32)


def test_encoder_takes_the_best_code_and_descriptor():
    rng = np.random.default_rng(2)
    rows = source_rows(rng, 2, 256)
    importance = rng.random(256).astype(np.float32) + 0.01
    weight = np.maximum(importance / importance.sum(dtype=np.float64) * 256, 1e-9)
    values = np.array([[code_values(b, c) for c in range(64)] for b in range(32)], np.float64)
    for row, segment in zip(
        rows.astype(np.float64), encode(rows, importance, threads=1), strict=True
    ):
        _, books, gains, codes = segment_fields(segment[0].tobytes())
        scale = np.sqrt((weight * row**2).sum() / weight.sum()) * SCALE_PER_RMS
        for ib in range(8):
            x = row[32 * ib : 32 * ib + 32].reshape(8, 1, 1, 1, 4)
            w = weight[32 * ib : 32 * ib + 32].reshape(8, 1, 1, 1, 4)
            level = np.arange(7, 15).reshape(8, 1, 1, 1)
            error = (w * (values * level * scale - x) ** 2).sum(-1)  # [m, gain, book, code]
            total = error.min(-1).sum(0)
            assert total[gains[ib], books[ib]] <= total.min() * (1 + 1e-5)
            chosen = error[np.arange(8), gains[ib], books[ib], codes[ib]]
            best = error[:, gains[ib], books[ib]].min(-1)
            assert (chosen <= best + 1e-5 * total.min()).all()


def test_encoder_keeps_each_rows_length_and_the_base_near_its_scale():
    rng = np.random.default_rng(3)
    rows = source_rows(rng, 6, 5120)
    rows[1] = 0
    importance = (rng.random(5120) ** 4).astype(np.float32)
    segments = encode(rows, importance, threads=3)
    assert np.array_equal(segments, encode(rows, importance, threads=1))
    assert np.array_equal(segments, encode(rows, 3 * importance, threads=2))
    decoded = np.array(
        [[float(v) for s in row for v in segment_values(s.tobytes())] for row in segments]
    )
    overlap = (importance * decoded * rows).sum(1)
    energy = (importance * rows.astype(np.float64) ** 2).sum(1)
    used = np.arange(6) != 1
    assert np.allclose(overlap[used], energy[used], rtol=0.01)
    error = (importance * (decoded - rows) ** 2).sum(1)
    assert (error[used] < 0.25 * energy[used]).all()
    assert (segments[1, :, 0] == 0).all() and np.abs(decoded[1]).max() < 1e-6


def test_encoder_input_contract():
    rows, ones = np.ones((2, 256), np.float32), np.ones(256, np.float32)
    assert np.array_equal(encode(rows, ones, threads=1), encode(rows, 0 * ones, threads=1))
    with pytest.raises(ValueError, match="too large"):
        encode(rows * 1e6, ones, threads=1)
    for bad in (-ones, ones * np.nan):
        with pytest.raises(ValueError, match="importance"):
            encode(rows, bad, threads=1)
    with pytest.raises(ValueError, match="finite"):
        encode(rows * np.inf, ones, threads=1)
    with pytest.raises(ValueError, match="divisible"):
        encode(rows[:, :128], ones[:128], threads=1)


def fnv1a(data: bytes) -> int:
    value = 0xCBF29CE484222325
    for byte in data:
        value = (value ^ byte) * 0x100000001B3 % (1 << 64)
    return value


def test_golden_chunk_matches_the_cpp_reference():
    """The digests of `tests/ops/test_vq4b6_record_reference.cpp`, on the input it describes."""
    rho, i = np.arange(16)[:, None], np.arange(SEGMENT_BYTES)[None, :]
    segments = ((37 * rho + 101 * i + i * i // 7) % 256).astype(np.uint8)
    segments[:, 0] = 1 + 17 * np.arange(16)
    plane = encode_iq_lane_tiles_plane(segments[:, None, :], "VQ4B6_BOOK32")
    values = decode_vq4b6_book32_plane(plane, 16, 256)
    source = (ROOT / "tests/ops/test_vq4b6_record_reference.cpp").read_text()
    for name, data in (("Chunk", plane.tobytes()), ("Value", values.astype("<f4").tobytes())):
        assert f"k{name}Digest = 0x{fnv1a(data):016x}ULL" in source, f"{name} {fnv1a(data):016x}"
