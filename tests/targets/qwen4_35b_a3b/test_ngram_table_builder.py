"""Qwen4-35B-A3B n-gram table builder and verifier (no GPU).

The codec is checked against a scalar oracle written from the contract's formula
(`docs/maintainer/qwen4-35b-a3b-artifact.md`, Section 9) on crafted rows; the page layout against
the stated addressing; and a small synthetic checkpoint with the real tensor names goes through
build and verification, after which corrupted record, padding and header bytes are rejected.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from tools.convert.qwen4_35b_a3b import ngram_table as nt


def _bf16_words(values: np.ndarray) -> np.ndarray:
    """Exact BF16 words of values that BF16 represents (the tests use only such values)."""

    words = (np.asarray(values, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
    restored = (words.astype(np.uint32) << 16).view(np.float32)
    assert np.array_equal(restored.view(np.uint32), np.asarray(values, np.float32).view(np.uint32))
    return words


def _scalar_record(row_words: np.ndarray) -> bytes:
    """One record from the contract's formula, element by element."""

    values = [float((np.uint32(word) << np.uint32(16)).view(np.float32)) for word in row_words]
    absmax = np.float32(max(abs(value) for value in values))
    scale = np.float16(absmax / np.float32(127.0))
    divisor = np.float32(scale) if scale > 0 else np.float32(1.0)
    codes = []
    for value in values:
        quotient = float(np.float32(value) / divisor)
        codes.append(max(-127, min(127, round(quotient))))  # Python round: half to even
    return struct.pack("<e", float(scale)) + struct.pack(f"<{nt.DIM}b", *codes)


def _crafted_rows() -> np.ndarray:
    rows = []
    rows.append(np.zeros(nt.DIM))  # all zero: scale 0, codes 0
    rows.append(np.full(nt.DIM, -0.0))  # negative zeros: abs max +0, every byte 0
    # 127 has scale exactly 1: quotients k + 0.5 tie to even.
    tie = np.zeros(nt.DIM)
    tie[0], tie[1:9] = 127.0, [0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 3.5, -0.0]
    rows.append(tie)
    # A scale that underflows to the smallest FP16 subnormal forces clamping at +-127.
    clamp = np.zeros(nt.DIM)
    clamp[0], clamp[1], clamp[2] = 1.0e-5, -1.0e-5, 5.0e-6
    rows.append(clamp)
    # A scale below half the smallest subnormal rounds to 0: every code is 0.
    vanish = np.zeros(nt.DIM)
    vanish[0] = 1.0e-6
    rows.append(vanish)
    # FP16 scale rounding: amax / 127 is not an FP16 value.
    rows.append(np.linspace(-3.3, 2.9, nt.DIM))
    rng = np.random.default_rng(7)
    rows.extend(rng.normal(scale=0.02, size=(10, nt.DIM)))
    values = np.asarray(rows, dtype=np.float32)
    # Round the random rows to BF16 first so every value is exact.
    values = ((values.view(np.uint32) + 0x8000) & 0xFFFF0000).view(np.float32)
    return _bf16_words(values)


def test_codec_matches_scalar_formula() -> None:
    words = _crafted_rows()
    expected = np.frombuffer(b"".join(_scalar_record(row) for row in words), np.uint8)
    built = nt.encode_records(words)
    oracle = nt.oracle_records(torch.from_numpy(words.view(np.int16))).numpy()
    assert np.array_equal(built.reshape(-1), expected)
    assert np.array_equal(oracle.reshape(-1), expected)
    assert not built[0].any() and not built[1].any()
    tie_codes = built[2, 2:11].view(np.int8).tolist()
    assert tie_codes == [127, 0, 2, 2, 0, -2, -2, 4, 0]
    clamp_scale = built[3, :2].view(np.float16)[0]
    assert clamp_scale == np.float16(2.0**-24)
    assert built[3, 2:5].view(np.int8).tolist() == [127, -127, 84]
    assert not built[4].any()


def test_builder_rejects_nonfinite_rows() -> None:
    words = _bf16_words(np.zeros((1, nt.DIM), np.float32))
    words[0, 3] = 0x7FC0  # BF16 NaN
    with pytest.raises(nt.TableError):
        nt.encode_records(words)


def test_page_addressing() -> None:
    records = np.arange(40 * nt.ROW_BYTES, dtype=np.uint64).astype(np.uint8)
    records = records.reshape(40, nt.ROW_BYTES)
    pages = nt.pack_pages(records)
    assert pages.shape == (2, nt.PAGE_BYTES)
    assert nt.ROWS_PER_PAGE == 31 and nt.ROW_BYTES == 130
    for row in range(40):
        page, slot = divmod(row, nt.ROWS_PER_PAGE)
        start = slot * nt.ROW_BYTES
        assert np.array_equal(pages[page, start : start + nt.ROW_BYTES], records[row])
    assert not pages[:, nt.ROWS_PER_PAGE * nt.ROW_BYTES :].any()
    assert not pages[1, 9 * nt.ROW_BYTES :].any()


_SHARD_ROWS = (50, 50, 23)
_HEAD_SIZES = [5, 7, 3, 9, 4, 6, 8, 5, 7, 6, 4, 9, 3, 5, 8, 7]


def _write_checkpoint(directory: Path, *, shard_dtype=torch.bfloat16, sizes=None) -> None:
    rng = np.random.default_rng(3)
    sizes = _HEAD_SIZES if sizes is None else sizes
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).tolist()
    tensors = {}
    for shard, rows in enumerate(_SHARD_ROWS):
        values = torch.from_numpy(rng.normal(scale=0.05, size=(rows, nt.DIM)).astype(np.float32))
        tensors[nt.shard_name(shard)] = values.to(shard_dtype)
    constants = {
        nt.PREFIX + "layer_multipliers": torch.tensor([3, -5, 7], dtype=torch.int64),
        nt.PREFIX + "ngram_heads_offsets": torch.tensor(offsets, dtype=torch.int64),
        nt.PREFIX + "ngram_heads_vocab_sizes": torch.tensor(sizes, dtype=torch.int64),
    }
    # Two files, with the constants and the last shard in the second, as an indexed checkpoint.
    first = {nt.shard_name(shard): tensors[nt.shard_name(shard)] for shard in (0, 1)}
    second = {nt.shard_name(2): tensors[nt.shard_name(2)], **constants}
    save_file(first, str(directory / "model-00001-of-00002.safetensors"))
    save_file(second, str(directory / "model-00002-of-00002.safetensors"))
    weight_map = dict.fromkeys(first, "model-00001-of-00002.safetensors")
    weight_map.update(dict.fromkeys(second, "model-00002-of-00002.safetensors"))
    weight_map["model.language_model.embed_tokens.weight"] = "model-00001-of-00002.safetensors"
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))


@pytest.fixture
def built(tmp_path: Path) -> tuple[nt.Source, Path]:
    model = tmp_path / "model"
    model.mkdir()
    _write_checkpoint(model)
    source = nt.open_source(model)
    table = tmp_path / "table" / "ngram_table.int8.bin"
    table.parent.mkdir()
    nt.build(source, table, log=lambda _: None)
    return source, table


def test_build_and_verify_round_trip(built: tuple[nt.Source, Path]) -> None:
    source, table = built
    rows = sum(_SHARD_ROWS)
    assert source.rows == rows
    assert table.stat().st_size == nt.PAGE_BYTES * (1 + -(-rows // 31))
    assert not table.with_name(table.name + ".partial").exists()
    header = json.loads(table.read_bytes()[: nt.PAGE_BYTES].rstrip(b"\0"))
    assert list(header) == [
        "format",
        "rows",
        "dim",
        "row_bytes",
        "rows_per_page",
        "page_bytes",
        "body_offset",
        "source_dtype",
        "layer_multipliers",
        "ngram_heads_offsets",
        "ngram_heads_vocab_sizes",
    ]
    assert header["rows"] == rows and header["layer_multipliers"] == [3, -5, 7]
    # Row 60 (shard 1, local row 10) sits in page 1, slot 29.
    data = table.read_bytes()
    record = data[nt.PAGE_BYTES * 2 + 29 * nt.ROW_BYTES :][: nt.ROW_BYTES]
    with nt.RowReader(source) as reader:
        assert record == nt.encode_records(reader.read(60, 1)).tobytes()
    result = nt.verify(source, table, log=lambda _: None)
    assert result.rows == rows and result.pages == 4
    assert 0 < result.max_error_over_scale <= 0.5
    receipt = json.loads(nt.write_receipt(table, source, result, 1.0).read_text())
    assert receipt["verification"]["body_pages_checked"] == 4
    with pytest.raises(nt.TableError):
        nt.build(source, table, log=lambda _: None)


@pytest.mark.parametrize(
    "offset",
    [
        nt.PAGE_BYTES + 5,  # a record byte of page 0
        2 * nt.PAGE_BYTES - 1,  # the zero tail of page 0
        4 * nt.PAGE_BYTES + 30 * nt.ROW_BYTES,  # an unused record of the last page
        17,  # the header page
    ],
)
def test_verify_rejects_a_changed_byte(built: tuple[nt.Source, Path], offset: int) -> None:
    source, table = built
    data = bytearray(table.read_bytes())
    data[offset] ^= 0x01
    table.write_bytes(bytes(data))
    with pytest.raises(nt.TableError):
        nt.verify(source, table, log=lambda _: None)


def test_verify_rejects_a_truncated_table(built: tuple[nt.Source, Path]) -> None:
    source, table = built
    table.write_bytes(table.read_bytes()[: -nt.PAGE_BYTES])
    with pytest.raises(nt.TableError):
        nt.verify(source, table, log=lambda _: None)


def test_source_rejects_bad_checkpoints(tmp_path: Path) -> None:
    for name, kwargs in (
        ("dtype", {"shard_dtype": torch.float16}),
        ("empty head", {"sizes": [*_HEAD_SIZES[:15], 0]}),
        ("overflow", {"sizes": [*_HEAD_SIZES[:15], 200]}),
    ):
        model = tmp_path / name
        model.mkdir()
        _write_checkpoint(model, **kwargs)
        with pytest.raises(nt.TableError):
            nt.open_source(model)
    model = tmp_path / "geometry"
    model.mkdir()
    _write_checkpoint(model)
    with pytest.raises(nt.TableError):
        nt.require_checkpoint_geometry(nt.open_source(model))
