"""Build and verify the Qwen4-35B-A3B n-gram (PLE) table (`docs/maintainer/qwen4-35b-a3b-artifact.md`,
Section 9).

The table is the checkpoint's 128 BF16 shards of
`model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight`, concatenated
along rows in shard order, re-encoded as `int8_row` records (an FP16 row scale, then 128 int8
codes; 130 bytes) packed 31 to a 4 KiB page behind a 4 KiB JSON header page:

    scale  = FP16_rne(FP32(max_k |x_k|) / 127)               (FP32 division)
    code_k = clamp(round_half_even(FP32(x_k / s)), -127, 127) (FP32 division)
    s      = FP32(scale), or 1 when scale is zero

    python3 -I -c 'import runpy, sys; from pathlib import Path; sys.path.insert(0, str(Path.cwd())); \\
        runpy.run_module("tools.convert.qwen4_35b_a3b.ngram_table", run_name="__main__")' \\
      --model /ssdpool2nvme/local_llm/models/qwen4-35b-a3b-bf16 \\
      --out /home/battlefront/ai/qwen4-35b-a3b-ngram/ngram_table.int8.bin

The builder reads the shards straight from the safetensors files (header offsets, bounded row
blocks), writes `<out>.partial`, fsyncs and renames it, then verifies the whole file. The verifier
(`--verify-only` on an existing table) checks the header page byte for byte and every body page
byte against an independent re-encoding of the checkpoint rows (the builder encodes in NumPy, the
verifier in PyTorch), including the zero page tails and unused records. Both write
`<out>.receipt.json`. Only the source's data bytes are read; no Python code of the checkpoint runs.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import struct
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

PREFIX = "model.language_model.layers.1.ple.ple_embedding."
CONSTANT_NAMES = ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")
DIM = 128
ROW_BYTES = 2 + DIM
PAGE_BYTES = 4096
ROWS_PER_PAGE = PAGE_BYTES // ROW_BYTES
HEADS = 16
# The registered checkpoint's geometry, which the command line requires.
CHECKPOINT_SHARDS = 128
CHECKPOINT_SHARD_ROWS = 1250028
# Rows per source read; a block of BF16 rows is 64 MiB.
BLOCK_ROWS = 1 << 18
# Body pages per verification step (about 32 MiB of table).
VERIFY_PAGES = 8192


class TableError(ValueError):
    """A malformed source checkpoint or a table that differs from its contract."""


@dataclass(frozen=True, slots=True)
class TensorLocation:
    """One source tensor's file, absolute data offset, shape and safetensors dtype."""

    path: Path
    offset: int
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True, slots=True)
class Source:
    """The n-gram shards (in shard order) and hash constants of one checkpoint."""

    shards: tuple[TensorLocation, ...]
    constants: dict[str, list[int]]

    @property
    def rows(self) -> int:
        return sum(shard.shape[0] for shard in self.shards)


def shard_name(shard: int) -> str:
    return f"{PREFIX}ngram_embedding.shard_{shard}.weight"


# Element widths of the dtypes whose data ranges are checked (the n-gram tensors are BF16 and I64).
_DTYPE_BYTES = {"BF16": 2, "I64": 8}


def _safetensors_entries(path: Path) -> dict[str, TensorLocation]:
    with path.open("rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(length))
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        begin, end = info["data_offsets"]
        location = TensorLocation(path, 8 + length + begin, tuple(info["shape"]), info["dtype"])
        width = _DTYPE_BYTES.get(info["dtype"])
        if (
            width is not None
            and end - begin != int(np.prod(location.shape, dtype=np.int64)) * width
        ):
            raise TableError(f"{path.name}: {name} data range does not match its shape")
        out[name] = location
    return out


def _read_int64(location: TensorLocation) -> list[int]:
    if location.dtype != "I64" or len(location.shape) != 1:
        raise TableError(f"{location.path.name}: hash constant is not a 1-D int64 tensor")
    count = location.shape[0]
    with location.path.open("rb") as handle:
        handle.seek(location.offset)
        data = handle.read(8 * count)
    return [int(value) for value in np.frombuffer(data, dtype="<i8")]


def open_source(model_dir: Path) -> Source:
    """Locate the shards and constants through the checkpoint's safetensors index.

    The shard count is the number of consecutive `shard_{s}` tensors from 0. Every shard must be
    BF16 `[rows, 128]`; the heads must be ascending and contiguous from row 0 and end inside the
    table (the checkpoint pads the last head's end up to a multiple of 512 rows).
    """

    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    files = sorted({file for name, file in index.items() if name.startswith(PREFIX)})
    entries: dict[str, TensorLocation] = {}
    for file in files:
        for name, location in _safetensors_entries(model_dir / file).items():
            if name.startswith(PREFIX):
                entries[name] = location
    count = 0
    while shard_name(count) in entries:
        count += 1
    extra = [
        name
        for name in entries
        if name.startswith(PREFIX + "ngram_embedding.")
        and name not in {shard_name(s) for s in range(count)}
    ]
    if count == 0 or extra:
        raise TableError(f"n-gram shards are not consecutive from 0 ({count} found, extra {extra})")
    shards = tuple(entries[shard_name(s)] for s in range(count))
    for s, shard in enumerate(shards):
        if shard.dtype != "BF16" or len(shard.shape) != 2 or shard.shape[1] != DIM:
            raise TableError(f"shard {s} is {shard.dtype} {shard.shape}, not BF16 [rows,{DIM}]")
    missing = [name for name in CONSTANT_NAMES if PREFIX + name not in entries]
    if missing:
        raise TableError(f"checkpoint lacks the hash constants {missing}")
    constants = {name: _read_int64(entries[PREFIX + name]) for name in CONSTANT_NAMES}
    source = Source(shards, constants)
    check_constants(constants, source.rows)
    return source


def check_constants(constants: dict[str, list[int]], rows: int) -> None:
    """Three multipliers and 16 positive head sizes tiling [0, end) contiguously, end <= rows."""

    if len(constants["layer_multipliers"]) != 3:
        raise TableError("layer_multipliers must hold three values")
    offsets, sizes = constants["ngram_heads_offsets"], constants["ngram_heads_vocab_sizes"]
    if len(offsets) != HEADS or len(sizes) != HEADS:
        raise TableError(f"the hash needs {HEADS} head offsets and sizes")
    expected = 0
    for head, (offset, size) in enumerate(zip(offsets, sizes, strict=True)):
        if offset != expected or size < 1:
            raise TableError(f"head {head} does not continue the head rows contiguously")
        expected = offset + size
    if expected > rows:
        raise TableError(f"the heads need {expected} rows; the shards hold {rows}")


def expected_header(source: Source) -> dict[str, object]:
    """The JSON header, in its written key order."""

    return {
        "format": "int8_row",
        "rows": source.rows,
        "dim": DIM,
        "row_bytes": ROW_BYTES,
        "rows_per_page": ROWS_PER_PAGE,
        "page_bytes": PAGE_BYTES,
        "body_offset": PAGE_BYTES,
        "source_dtype": "BF16",
        **source.constants,
    }


def header_page(source: Source) -> bytes:
    blob = json.dumps(expected_header(source)).encode()
    if len(blob) >= PAGE_BYTES:
        raise TableError("header does not fit its page")
    return blob + bytes(PAGE_BYTES - len(blob))


def body_pages(rows: int) -> int:
    return -(-rows // ROWS_PER_PAGE)


def table_bytes(rows: int) -> int:
    return PAGE_BYTES * (1 + body_pages(rows))


class RowReader:
    """Raw BF16 words of global row ranges across the shards, read with pread."""

    def __init__(self, source: Source) -> None:
        self._shards = source.shards
        self._starts = np.cumsum([0] + [shard.shape[0] for shard in source.shards])
        self._fds: dict[Path, int] = {}

    def __enter__(self) -> RowReader:
        return self

    def __exit__(self, *exc: object) -> None:
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()

    def _fd(self, path: Path) -> int:
        if path not in self._fds:
            self._fds[path] = os.open(path, os.O_RDONLY)
        return self._fds[path]

    def read(self, first: int, count: int) -> np.ndarray:
        """uint16 [count, 128] BF16 words of rows [first, first + count)."""

        out = np.empty((count, DIM), dtype=np.uint16)
        done = 0
        while done < count:
            row = first + done
            shard = int(np.searchsorted(self._starts, row, side="right")) - 1
            local = row - int(self._starts[shard])
            take = min(count - done, int(self._starts[shard + 1]) - row)
            location = self._shards[shard]
            fd = self._fd(location.path)
            want = take * DIM * 2
            offset = location.offset + local * DIM * 2
            data = os.pread(fd, want, offset)
            if len(data) != want:
                raise TableError(f"{location.path.name}: short read at {offset}")
            # The source pages are not reused; drop them from the page cache.
            os.posix_fadvise(fd, offset, want, os.POSIX_FADV_DONTNEED)
            out[done : done + take] = np.frombuffer(data, dtype="<u2").reshape(take, DIM)
            done += take
        return out


def encode_records(words: np.ndarray) -> np.ndarray:
    """uint8 [n, 130] `int8_row` records of uint16 [n, 128] BF16 words (the builder, NumPy)."""

    values = (words.astype(np.uint32) << 16).view(np.float32)
    if not np.isfinite(values).all():
        raise TableError("source rows contain NaN or infinity")
    absmax = np.abs(values).max(axis=1)
    scale = (absmax / np.float32(127.0)).astype(np.float16)
    if not np.isfinite(scale).all():
        raise TableError("a row's scale overflows FP16")
    divisor = np.where(scale > 0, scale.astype(np.float32), np.float32(1.0))
    codes = np.clip(np.rint(values / divisor[:, None]), -127, 127).astype(np.int8)
    return np.concatenate([scale.view(np.uint8).reshape(-1, 2), codes.view(np.uint8)], axis=1)


def oracle_records(words: torch.Tensor) -> torch.Tensor:
    """The verifier's independent encoding of int16 [n, 128] BF16 words (PyTorch)."""

    values = words.view(torch.bfloat16).to(torch.float32)
    scale = (values.abs().amax(dim=1) / 127.0).to(torch.float16)
    divisor = torch.where(scale > 0, scale.to(torch.float32), torch.ones_like(values[:, 0]))
    codes = torch.round(values / divisor[:, None]).clamp(-127, 127).to(torch.int8)
    return torch.cat((scale.view(torch.uint8).reshape(-1, 2), codes.view(torch.uint8)), dim=1)


def pack_pages(records: np.ndarray) -> np.ndarray:
    """uint8 [pages, 4096] pages of whole records, zero beyond the last record of each page."""

    pages = body_pages(records.shape[0])
    out = np.zeros((pages, PAGE_BYTES), dtype=np.uint8)
    flat = np.zeros((pages * ROWS_PER_PAGE, ROW_BYTES), dtype=np.uint8)
    flat[: records.shape[0]] = records
    out[:, : ROWS_PER_PAGE * ROW_BYTES] = flat.reshape(pages, -1)
    return out


Log = Callable[[str], None]


def build(source: Source, out: Path, log: Log = print) -> float:
    """Write the table to `<out>.partial`, fsync, rename to `out`; returns elapsed seconds."""

    if out.exists():
        raise TableError(f"{out} exists")
    partial = out.with_name(out.name + ".partial")
    started = time.perf_counter()
    rows = source.rows
    # Blocks are whole pages, so every write is page aligned.
    block = (BLOCK_ROWS // ROWS_PER_PAGE) * ROWS_PER_PAGE
    fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        written = os.pwrite(fd, header_page(source), 0)
        offset = written
        with RowReader(source) as reader:
            for first in range(0, rows, block):
                count = min(block, rows - first)
                pages = pack_pages(encode_records(reader.read(first, count)))
                data = pages.tobytes()
                if os.pwrite(fd, data, offset) != len(data):
                    raise TableError(f"short write at {offset}")
                # Write back and drop each block so 21 GB of dirty pages never accumulate.
                os.fdatasync(fd)
                os.posix_fadvise(fd, offset, len(data), os.POSIX_FADV_DONTNEED)
                offset += len(data)
                if (first // block) % 64 == 0:
                    log(f"rows {first + count}/{rows} ({time.perf_counter() - started:.0f}s)")
        os.fsync(fd)
    finally:
        os.close(fd)
    if partial.stat().st_size != table_bytes(rows):
        raise TableError(f"{partial} has {partial.stat().st_size} bytes, not {table_bytes(rows)}")
    partial.rename(out)
    return time.perf_counter() - started


@dataclass(frozen=True, slots=True)
class Verification:
    rows: int
    pages: int
    max_abs_error: float
    max_error_over_scale: float
    seconds: float


class _NamedRows:
    """The verifier's own access to the checkpoint: shards located by tensor name through the
    safetensors index and read with `safe_open(...).get_slice`, independent of the builder's
    header parsing, offsets and shard order (`open_source`, `RowReader`)."""

    def __init__(self, model_dir: Path) -> None:
        self._model_dir = model_dir
        self._files = json.loads((model_dir / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self._shard_rows: list[int] = []
        while shard_name(len(self._shard_rows)) in self._files:
            with safe_open(self._path(shard_name(len(self._shard_rows))), framework="pt") as f:
                shape = f.get_slice(shard_name(len(self._shard_rows))).get_shape()
            self._shard_rows.append(int(shape[0]))
        self.rows = sum(self._shard_rows)

    def _path(self, name: str) -> str:
        return str(self._model_dir / self._files[name])

    def header_page(self) -> bytes:
        """The header page from the contract's field list and the checkpoint's int64 tensors."""

        constants = {}
        for name in CONSTANT_NAMES:
            with safe_open(self._path(PREFIX + name), framework="pt") as f:
                constants[name] = [int(value) for value in f.get_tensor(PREFIX + name).tolist()]
        header = {
            "format": "int8_row",
            "rows": self.rows,
            "dim": 128,
            "row_bytes": 130,
            "rows_per_page": 31,
            "page_bytes": 4096,
            "body_offset": 4096,
            "source_dtype": "BF16",
            **constants,
        }
        blob = json.dumps(header).encode()
        return blob + bytes(PAGE_BYTES - len(blob))

    def read(self, first: int, count: int) -> torch.Tensor:
        """int16 [count, 128] BF16 words of global rows [first, first + count)."""

        parts = []
        shard, start = 0, 0
        while start + self._shard_rows[shard] <= first:
            start += self._shard_rows[shard]
            shard += 1
        while count > 0:
            name = shard_name(shard)
            begin = first - start
            take = min(count, self._shard_rows[shard] - begin)
            with safe_open(self._path(name), framework="pt") as f:
                rows = f.get_slice(name)[begin : begin + take]
            parts.append(rows.view(torch.int16))
            first, count = first + take, count - take
            start += self._shard_rows[shard]
            shard += 1
        return torch.cat(parts)


def verify(model_dir: Path, table: Path, log: Log = print) -> Verification:
    """Check the size, the header page and every body byte of `table` against the checkpoint.

    The source rows and header come from `_NamedRows`, the encoding from `oracle_records`; none
    of the builder's source reading or encoding is reused. Raises TableError at the first page
    that differs, naming it.
    """

    started = time.perf_counter()
    source = _NamedRows(model_dir)
    rows = source.rows
    size = table.stat().st_size
    if size != table_bytes(rows):
        raise TableError(f"{table} has {size} bytes, not {table_bytes(rows)}")
    pages = body_pages(rows)
    max_abs = 0.0
    max_over_scale = 0.0
    fd = os.open(table, os.O_RDONLY)
    try:
        if os.pread(fd, PAGE_BYTES, 0) != source.header_page():
            raise TableError(f"{table}: header page differs from the expected header")
        for first_page in range(0, pages, VERIFY_PAGES):
            page_count = min(VERIFY_PAGES, pages - first_page)
            first_row = first_page * ROWS_PER_PAGE
            count = min(page_count * ROWS_PER_PAGE, rows - first_row)
            offset = PAGE_BYTES * (1 + first_page)
            data = os.pread(fd, page_count * PAGE_BYTES, offset)
            os.posix_fadvise(fd, offset, len(data), os.POSIX_FADV_DONTNEED)
            stored = torch.frombuffer(bytearray(data), dtype=torch.uint8).reshape(
                page_count, PAGE_BYTES
            )
            words = source.read(first_row, count)
            records = oracle_records(words)
            expected = torch.zeros((page_count * ROWS_PER_PAGE, ROW_BYTES), dtype=torch.uint8)
            expected[:count] = records
            expected_pages = torch.zeros_like(stored)
            expected_pages[:, : ROWS_PER_PAGE * ROW_BYTES] = expected.reshape(page_count, -1)
            differs = (stored != expected_pages).any(dim=1)
            if bool(differs.any()):
                bad = first_page + int(differs.nonzero()[0, 0])
                raise TableError(f"{table}: body page {bad} differs from the re-encoded rows")
            values = words.view(torch.bfloat16).to(torch.float32)
            scale = records[:, :2].contiguous().view(torch.float16).to(torch.float32)
            codes = records[:, 2:].contiguous().view(torch.int8).to(torch.float32)
            error = (codes * scale - values).abs()
            max_abs = max(max_abs, float(error.max()))
            positive = scale[:, 0] > 0
            if bool(positive.any()):
                over = error[positive].amax(dim=1) / scale[positive, 0]
                max_over_scale = max(max_over_scale, float(over.max()))
            if (first_page // VERIFY_PAGES) % 64 == 0:
                log(f"verified pages {first_page + page_count}/{pages}")
    finally:
        os.close(fd)
    return Verification(rows, pages, max_abs, max_over_scale, time.perf_counter() - started)


def require_checkpoint_geometry(source: Source) -> None:
    """The registered checkpoint: 128 shards of 1,250,028 rows."""

    shapes = {shard.shape[0] for shard in source.shards}
    if len(source.shards) != CHECKPOINT_SHARDS or shapes != {CHECKPOINT_SHARD_ROWS}:
        raise TableError(
            f"expected {CHECKPOINT_SHARDS} shards of {CHECKPOINT_SHARD_ROWS} rows, found "
            f"{len(source.shards)} with row counts {sorted(shapes)}"
        )


def write_receipt(
    table: Path, source: Source, verification: Verification, build_seconds: float | None
) -> Path:
    receipt = {
        "table": str(table.resolve()),
        "bytes": table.stat().st_size,
        "header": expected_header(source),
        "source_shards": [
            {"file": str(shard.path), "offset": shard.offset, "rows": shard.shape[0]}
            for shard in source.shards
        ],
        "build_seconds": None if build_seconds is None else round(build_seconds, 1),
        "verification": {
            "rows_checked": verification.rows,
            "body_pages_checked": verification.pages,
            "header_page_checked": True,
            "max_abs_decode_error": verification.max_abs_error,
            "max_decode_error_over_scale": verification.max_error_over_scale,
            "seconds": round(verification.seconds, 1),
        },
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }
    path = table.with_name(table.name + ".receipt.json")
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", type=Path, required=True, help="BF16 checkpoint directory")
    parser.add_argument("--out", type=Path, required=True, help="table path (create-only)")
    parser.add_argument("--verify-only", action="store_true", help="verify an existing table")
    parser.add_argument("--threads", type=int, default=8, help="PyTorch threads of the verifier")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    def log(message: str) -> None:
        print(message, flush=True)

    source = open_source(args.model)
    require_checkpoint_geometry(source)
    build_seconds = None
    if not args.verify_only:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        build_seconds = build(source, args.out, log)
        log(f"wrote {args.out} ({args.out.stat().st_size} bytes) in {build_seconds:.0f}s")
    verification = verify(args.model, args.out, log)
    receipt = write_receipt(args.out, source, verification, build_seconds)
    log(
        f"verified {verification.rows} rows in {verification.pages} pages "
        f"({verification.seconds:.0f}s); receipt {receipt}"
    )


if __name__ == "__main__":
    main()
