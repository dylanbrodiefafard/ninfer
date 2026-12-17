"""Write the DeepSeek-V4.1-Flash Engram tier file from GGUF rows and corpus row counts.

The file (`docs/maintainer/deepseek-v4.1-flash-artifact.md`, "Engram tier file") is a 4 KiB JSON
header, the 768,022,850 IQ4_NL rows of both Engram tables in 4 KiB pages of 28 rows, and the
hot-row section: the highest-ranked rows by local corpus count, 27 per 4 KiB page with their row
ids, so a RAM tier of capacity N loads the section's first pages sequentially. Rows are copied
byte for byte from the Coder table or the 1214 Q2_K table; nothing is decoded.

    python3 -m tools.convert.deepseek_v4_1_flash.engram_tier \\
      --gguf-dir /home/battlefront/ai/deepseek-v4.1-flash-gsq-rco-coder-gguf \\
      --artifact /home/battlefront/ai/deepseek-v4.1-flash-ninfer/deepseek-v4.1-flash-gsq-rco-coder.ninfer \\
      --counts out/deepseek-v41/engram-counts \\
      --out /home/battlefront/ai/deepseek-v4.1-flash-ninfer/deepseek-v4.1-engram-iq4nl.bin

The output must not exist. `--counts` holds the `engram_counts` outputs (`counts_rank.u32.npy`,
`counts_heldout.u32.npy`); their sum per row is the ranking count. The exhaustive byte check of
the written file is the independent `tools.reference.deepseek_v4_1_flash.verify_engram_tier`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from tools.artifact.container import Artifact

from .checkpoint import ENGRAM_SOURCE_SHA256, artifact_checkpoint, tensor_content_identity
from .gguf import GgufModel, GgufTensor, coder_shard_paths, read_shard
from .inventory import (
    ENGRAM_BINDING_TENSORS,
    ENGRAM_LAYERS,
    ENGRAM_MODULE_ROWS,
    ENGRAM_ROW,
    ENGRAM_ROWS,
    HASH_MULTIPLIERS,
    HEAD_OFFSETS,
    HEAD_SIZES,
    TOKEN_MAP,
)

FORMAT = "deepseek-v4.1-engram-iq4nl"
VERSION = 1
HEADER_BYTES = 4096
PAGE_BYTES = 4096
ROW_BYTES = 144  # 256 IQ4_NL values: 8 blocks of {f16 d; u8 nibbles[16]}
ROWS_PER_PAGE = 28  # 28 * 144 = 4032; the last 64 bytes of a page are zero
HOT_PER_PAGE = 27  # u32 ids [27] at byte 0, zero to 112, rows at 112 + 144 j, zero from 4000
HOT_ROW_OFFSET = 112
DEFAULT_HOT_BYTES = 16 << 30
HOT_PAGE = np.dtype(
    [
        ("ids", "<u4", (HOT_PER_PAGE,)),
        ("pad", "u1", (HOT_ROW_OFFSET - 4 * HOT_PER_PAGE,)),
        ("rows", "u1", (HOT_PER_PAGE, ROW_BYTES)),
        ("tail", "u1", (PAGE_BYTES - HOT_ROW_OFFSET - HOT_PER_PAGE * ROW_BYTES,)),
    ]
)
assert HOT_PAGE.itemsize == PAGE_BYTES
SOURCE_TENSOR = "per_layer_token_embd.weight"
CHUNK_PAGES = 1 << 16  # 256 MiB of pages per sequential step


def _log(message: str) -> None:
    print(message, flush=True)


def page_count(rows: int) -> int:
    return -(-rows // ROWS_PER_PAGE)


def rank_hot_rows(counts: np.ndarray, hot_rows: int) -> np.ndarray:
    """Row ids of the `hot_rows` highest counts, by count descending and row id ascending (module 0,
    rows below 384,006,168, therefore ranks ahead of module 1 at equal counts). Every hot row must
    have a positive count."""
    if counts.dtype != np.uint32 or counts.ndim != 1:
        raise TypeError("counts must be a uint32 vector")
    cap = 1 << 24
    histogram = np.bincount(np.minimum(counts, cap), minlength=cap + 1)
    at_least = np.cumsum(histogram[::-1])[::-1]  # at_least[v]: rows with count >= v (v <= cap)
    if at_least[1] < hot_rows:
        raise ValueError(f"only {at_least[1]} rows have a positive count; {hot_rows} requested")
    threshold = int(np.flatnonzero(at_least >= hot_rows)[-1])
    if threshold >= cap:
        raise ValueError("hot-row threshold exceeds the histogram cap")
    above = np.flatnonzero(counts > threshold)
    keys = (
        (np.uint64(0xFFFFFFFF) - counts[above].astype(np.uint64)) << np.uint64(32)
    ) | above.astype(np.uint64)
    keys.sort()
    ranked = (keys & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    ties = np.flatnonzero(counts == threshold)[: hot_rows - ranked.size].astype(np.uint32)
    out = np.concatenate((ranked, ties))
    if out.size != hot_rows:
        raise AssertionError("hot-row selection size")
    return out


def load_counts(counts_dir: Path) -> tuple[np.ndarray, dict]:
    paths = [counts_dir / "counts_rank.u32.npy", counts_dir / "counts_heldout.u32.npy"]
    parts = [np.load(path, mmap_mode="r") for path in paths]
    if any(p.dtype != np.uint32 or p.shape != (ENGRAM_ROWS,) for p in parts):
        raise ValueError("row counts must be uint32 [768022850]")
    total = parts[0].astype(np.uint64) + parts[1]
    if total.max() > 0xFFFFFFFF:
        raise ValueError("summed row count exceeds uint32")
    digests = {}
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as f:
            while chunk := f.read(64 << 20):
                digest.update(chunk)
        digests[path.name] = digest.hexdigest()
    return total.astype(np.uint32), digests


def source_1214(directory: Path, artifact: Artifact) -> tuple[Path, GgufTensor]:
    """Verify the native 1214 GGUF has the exact addressing encoded in the artifact."""
    stem = "DeepSeek-V4.1-Flash-1214-Q2_K-{:05d}-of-00006.gguf"
    metadata = read_shard(directory / stem.format(1), 0).metadata
    table = read_shard(directory / stem.format(5), 4)
    for shard, index in ((metadata, 0), (table.metadata, 4)):
        if shard.get("split.no") != index or shard.get("split.count") != 6:
            raise ValueError(f"unexpected split metadata for 1214 Engram source shard {index + 1}")
    for name, expected in {
        "general.architecture": "deepseek41",
        "deepseek41.ple.layers": list(ENGRAM_LAYERS),
        "deepseek41.ple.ngram_size": 4,
        "deepseek41.ple.heads_per_ngram": 8,
        "deepseek41.embedding_length_per_layer_input": ENGRAM_ROW,
        "deepseek41.engram.pad_token_id": 2,
    }.items():
        if not np.array_equal(metadata.get(name), expected):
            raise ValueError(f"unexpected 1214 Engram source metadata: {name}")
    for key, name, dtype in (
        ("deepseek41.engram.token_map", TOKEN_MAP, "<i4"),
        ("deepseek41.ple.layer_multipliers", HASH_MULTIPLIERS, "<i8"),
        ("deepseek41.ple.head_vocab_sizes", HEAD_SIZES, "<i8"),
        ("deepseek41.ple.head_offsets", HEAD_OFFSETS, "<i8"),
    ):
        expected = np.frombuffer(artifact.payload(name), dtype=dtype)
        if not np.array_equal(metadata.get(key), expected):
            raise ValueError(f"1214 Engram metadata {key} does not match the artifact")
    if len(table.tensors) != 1 or table.tensors[0].name != SOURCE_TENSOR:
        raise ValueError(f"{table.path}: expected only {SOURCE_TENSOR}")
    return table.path, table.tensors[0]


def write_tier(
    source_path: Path,
    source_offset: int,
    artifact_path: Path,
    counts: np.ndarray,
    ranking: dict,
    output: Path,
    hot_bytes: int,
) -> dict:
    with Artifact(artifact_path) as artifact:
        checkpoint = artifact_checkpoint(artifact)
        binding = tensor_content_identity(artifact, ENGRAM_BINDING_TENSORS)
        sizes = np.frombuffer(artifact.payload(HEAD_SIZES), dtype="<i8").copy()
        offsets = np.frombuffer(artifact.payload(HEAD_OFFSETS), dtype="<i8").copy()
    hot_pages = hot_bytes // PAGE_BYTES
    if hot_pages <= 0 or hot_bytes % PAGE_BYTES:
        raise ValueError("--hot-bytes must be a positive multiple of 4096")
    hot_rows = hot_pages * HOT_PER_PAGE
    started = time.perf_counter()
    hot_ids = rank_hot_rows(counts, hot_rows)
    _log(f"ranked {hot_rows} hot rows ({time.perf_counter() - started:.0f} s)")

    pages = page_count(ENGRAM_ROWS)
    hot_offset = HEADER_BYTES + pages * PAGE_BYTES
    total_bytes = hot_offset + hot_pages * PAGE_BYTES
    source = np.memmap(source_path, np.uint8, "r")
    if source_offset + ENGRAM_ROWS * ROW_BYTES != source.size:
        raise ValueError(f"{source_path}: expected its header followed by the Engram table")
    fd = os.open(output, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.ftruncate(fd, total_bytes)
        hot = np.memmap(output, HOT_PAGE, "r+", offset=hot_offset, shape=(hot_pages,))
        hot["ids"] = hot_ids.reshape(hot_pages, HOT_PER_PAGE)
        hot_rows_view = hot["rows"]
        order = np.argsort(hot_ids, kind="stable")
        sorted_ids = hot_ids[order]

        source_digest = hashlib.sha256(source[:source_offset])
        os.lseek(fd, HEADER_BYTES, os.SEEK_SET)
        chunk_rows = CHUNK_PAGES * ROWS_PER_PAGE
        for first in range(0, ENGRAM_ROWS, chunk_rows):
            count = min(chunk_rows, ENGRAM_ROWS - first)
            raw = source[
                source_offset + first * ROW_BYTES : source_offset + (first + count) * ROW_BYTES
            ]
            source_digest.update(raw)
            rows = np.asarray(raw).reshape(count, ROW_BYTES)
            chunk_pages = page_count(count)
            block = np.zeros((chunk_pages, PAGE_BYTES), dtype=np.uint8)
            padded = np.zeros((chunk_pages * ROWS_PER_PAGE, ROW_BYTES), dtype=np.uint8)
            padded[:count] = rows
            block[:, : ROWS_PER_PAGE * ROW_BYTES] = padded.reshape(chunk_pages, -1)
            view = memoryview(block).cast("B")
            while view:
                view = view[os.write(fd, view) :]
            lo, hi = np.searchsorted(sorted_ids, [first, first + count])
            ranks = order[lo:hi]
            hot_rows_view[ranks // HOT_PER_PAGE, ranks % HOT_PER_PAGE] = rows[
                sorted_ids[lo:hi] - first
            ]
            if (first // chunk_rows) % 32 == 0:
                _log(f"rows {first + count}/{ENGRAM_ROWS} ({time.perf_counter() - started:.0f} s)")
        hot.flush()
        del hot, hot_rows_view
        digest = source_digest.hexdigest()
        if digest != ENGRAM_SOURCE_SHA256[checkpoint]:
            output.unlink()
            raise ValueError(
                f"{source_path}: SHA-256 {digest} does not match checkpoint {checkpoint}"
            )

        header = {
            "format": FORMAT,
            "version": VERSION,
            "row_codec": "IQ4_NL",
            "row_bytes": ROW_BYTES,
            "rows": ENGRAM_ROWS,
            "page_bytes": PAGE_BYTES,
            "rows_per_page": ROWS_PER_PAGE,
            "pages_offset": HEADER_BYTES,
            "pages": pages,
            "modules": [
                {"layer": layer, "first_row": first, "rows": rows}
                for layer, first, rows in zip(
                    ENGRAM_LAYERS, (0, ENGRAM_MODULE_ROWS[0]), ENGRAM_MODULE_ROWS, strict=True
                )
            ],
            "heads": [
                [int(size), int(offset)] for size, offset in zip(sizes, offsets, strict=True)
            ],
            "artifact_binding": binding,
            "source": {
                "name": source_path.name,
                "bytes": int(source.size),
                "sha256": digest,
            },
            "hot": {
                "offset": hot_offset,
                "pages": hot_pages,
                "rows": hot_rows,
                "rows_per_page": HOT_PER_PAGE,
                "row_offset": HOT_ROW_OFFSET,
                "ranking": ranking,
            },
        }
        encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
        if len(encoded) > HEADER_BYTES:
            raise ValueError(f"tier header is {len(encoded)} bytes, more than {HEADER_BYTES}")
        os.pwrite(fd, encoded + bytes(HEADER_BYTES - len(encoded)), 0)
        os.fsync(fd)
    finally:
        os.close(fd)
    _log(f"wrote {output} ({total_bytes} bytes) in {time.perf_counter() - started:.0f} s")
    return header


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--gguf-dir", type=Path, help="1017 Coder GGUF download")
    source.add_argument("--engram-1214-dir", type=Path, help="1214 Q2_K GGUF shards 1 and 5")
    parser.add_argument("--artifact", type=Path, required=True, help="the converted .ninfer")
    parser.add_argument("--counts", type=Path, required=True, help="engram_counts output directory")
    parser.add_argument("--out", type=Path, required=True, help="tier file path (create-only)")
    parser.add_argument("--hot-bytes", type=int, default=DEFAULT_HOT_BYTES)
    args = parser.parse_args()
    requested = "1214" if args.engram_1214_dir is not None else "1017"
    with Artifact(args.artifact) as artifact:
        actual = artifact_checkpoint(artifact)
        if actual != requested:
            raise ValueError(
                f"artifact checkpoint {actual} does not match Engram source {requested}"
            )
        if args.engram_1214_dir is not None:
            path, tensor = source_1214(args.engram_1214_dir, artifact)
    if args.engram_1214_dir is None:
        model = GgufModel(coder_shard_paths(args.gguf_dir))
        tensor = model.tensors[SOURCE_TENSOR]
        path = model.shards[tensor.shard].path
    if tensor.type_name != "IQ4_NL" or tensor.ne != (ENGRAM_ROW, ENGRAM_ROWS):
        raise ValueError(f"{SOURCE_TENSOR} is not the IQ4_NL Engram table")
    counts, digests = load_counts(args.counts)
    ranking = {
        "count": "counts_rank + counts_heldout per row",
        "tokens": int(counts.sum(dtype=np.uint64)) // 48,
        "counts_sha256": digests,
    }
    header = write_tier(
        path,
        tensor.file_offset,
        args.artifact,
        counts,
        ranking,
        args.out,
        args.hot_bytes,
    )
    receipt = Path(str(args.out) + ".conversion.json")
    receipt.write_text(json.dumps(header, indent=1) + "\n")


if __name__ == "__main__":
    main()
