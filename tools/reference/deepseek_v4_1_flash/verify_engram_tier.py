"""P1 tier gate: the Engram tier file byte for byte against its source, header and ranking.

Independent of the tier writer; written from the "Engram tier file" section of
`docs/maintainer/deepseek-v4.1-flash-artifact.md`. It checks the header fields against the GGUF
metadata and checkpoint, recomputes the source SHA-256 and the artifact binding (`tensor-sha256-v1` of the four
Engram constant tensors, `artifact-container.md` Section 6.1), compares every row of every page
with the source table and requires zero page padding, and checks the hot-row section: every entry's row
equals its source row, the ids are distinct, and they are the highest corpus counts in order
(count descending, row id ascending) with no unlisted row ranking ahead of a listed one.

    python3 -m tools.reference.deepseek_v4_1_flash.verify_engram_tier \\
        --gguf-dir DIR --artifact PATH --counts DIR --tier PATH

Writes `<tier>.p1.json` and exits non-zero on any difference.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from tools.artifact.container import Artifact
from tools.convert.deepseek_v4_1_flash.checkpoint import ENGRAM_SOURCE_SHA256, artifact_checkpoint

from .engram import NUM_EMBEDDINGS, EngramConstants
from .gguf_read import GGUFModel, coder_shards

ROWS = sum(NUM_EMBEDDINGS)
ROW = 144
PAGE = 4096
PER_PAGE = 28
HOT_PER_PAGE = 27
HOT_ROW_OFFSET = 112
STEP_PAGES = 1 << 16
BINDING_TENSORS = (
    "text/engram/hash_multipliers",
    "text/engram/head_offsets",
    "text/engram/head_sizes",
    "text/engram/token_map",
)


def content_identity(artifact, names) -> str:
    digest = hashlib.sha256()
    for name in sorted(names):
        obj = artifact.find(name)
        spelled = json.dumps(
            [name, list(obj.shape), obj.format, obj.layout, [[0, obj.bytes]]], separators=(",", ":")
        )
        digest.update(spelled.encode())
        digest.update(artifact.payload(obj))
    return "tensor-sha256-v1:" + digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--gguf-dir")
    source_group.add_argument("--engram-1214-dir", type=Path)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--counts", type=Path, required=True)
    parser.add_argument("--tier", type=Path, required=True)
    args = parser.parse_args()
    started = time.time()
    failures = []

    requested = "1214" if args.engram_1214_dir is not None else "1017"
    with Artifact(args.artifact) as artifact:
        checkpoint = artifact_checkpoint(artifact)
        if checkpoint != requested:
            parser.error(
                f"artifact checkpoint {checkpoint} does not match Engram source {requested}"
            )
        binding = content_identity(artifact, BINDING_TENSORS)
    tier = np.memmap(args.tier, np.uint8, "r")
    raw_header = bytes(tier[:PAGE])
    # The header is ASCII JSON (the writer escapes non-ASCII), so characters index bytes.
    header, end = json.JSONDecoder().raw_decode(raw_header.decode("latin-1"))
    source = header.get("source", {})
    if source.get("sha256") != ENGRAM_SOURCE_SHA256[checkpoint]:
        parser.error(f"{args.tier}: Engram source SHA-256 does not match checkpoint {checkpoint}")

    if args.engram_1214_dir is not None:
        stem = "DeepSeek-V4.1-Flash-1214-Q2_K-{:05d}-of-00006.gguf"
        gguf = GGUFModel(
            [args.engram_1214_dir / stem.format(i) for i in (1, 5)],
            split_indices=(0, 4),
            split_count=6,
        )
    else:
        gguf = GGUFModel(coder_shards(args.gguf_dir))
    info = gguf.tensors["per_layer_token_embd.weight"]
    shard_path = gguf.paths[info.shard]
    shard = np.memmap(shard_path, np.uint8, "r")
    consts = EngramConstants.from_gguf_metadata(gguf.metadata)

    if any(raw_header[end:]):
        failures.append("header JSON is not followed by zero padding")
    pages = -(-ROWS // PER_PAGE)
    hot = header["hot"]
    expected = {
        "format": "deepseek-v4.1-engram-iq4nl",
        "version": 1,
        "row_codec": "IQ4_NL",
        "row_bytes": ROW,
        "rows": ROWS,
        "page_bytes": PAGE,
        "rows_per_page": PER_PAGE,
        "pages_offset": PAGE,
        "pages": pages,
        "modules": [
            {"layer": 1, "first_row": 0, "rows": NUM_EMBEDDINGS[0]},
            {"layer": 14, "first_row": NUM_EMBEDDINGS[0], "rows": NUM_EMBEDDINGS[1]},
        ],
        "heads": [
            [int(p), int(o)]
            for p, o in zip(consts.primes.reshape(-1), consts.offsets.reshape(-1), strict=True)
        ],
    }
    header_keys = {*expected, "hot", "artifact_binding", "source"}
    if set(header) != header_keys or set(hot) != {
        "offset",
        "pages",
        "rows",
        "rows_per_page",
        "row_offset",
        "ranking",
    }:
        failures.append("header member set")
    count_digests = {}
    for name in ("counts_rank.u32.npy", "counts_heldout.u32.npy"):
        digest = hashlib.sha256()
        with (args.counts / name).open("rb") as f:
            while chunk := f.read(64 << 20):
                digest.update(chunk)
        count_digests[name] = digest.hexdigest()
    if hot.get("ranking", {}).get("counts_sha256") != count_digests:
        failures.append("header ranking does not name the given count files")
    for key, value in expected.items():
        if header.get(key) != value:
            failures.append(f"header {key}")
    hot_offset = PAGE + pages * PAGE
    if (hot["offset"], hot["rows_per_page"], hot["row_offset"]) != (
        hot_offset,
        HOT_PER_PAGE,
        HOT_ROW_OFFSET,
    ):
        failures.append("header hot geometry")
    hot_pages = hot["pages"]
    if hot["rows"] != hot_pages * HOT_PER_PAGE or tier.size != hot_offset + hot_pages * PAGE:
        failures.append("hot section size or file size")
    if header.get("artifact_binding") != binding:
        failures.append("artifact binding")
    if source.get("name") != shard_path.name or source.get("bytes") != shard.size:
        failures.append("header source")
    if (
        info.type_name != "IQ4_NL"
        or info.ne != (256, ROWS)
        or info.data_offset_bytes + ROWS * ROW != shard.size
    ):
        failures.append("source table layout")

    # Hot ids, ranking and order.
    hot_view = tier[hot_offset:].reshape(hot_pages, PAGE)
    ids = hot_view[:, : 4 * HOT_PER_PAGE].copy().view("<u4").reshape(-1)
    pad = hot_view[:, 4 * HOT_PER_PAGE : HOT_ROW_OFFSET]
    tail = hot_view[:, HOT_ROW_OFFSET + HOT_PER_PAGE * ROW :]
    if pad.any() or tail.any():
        failures.append("hot page padding")
    if ids.max() >= ROWS or np.unique(ids).size != ids.size:
        failures.append("hot ids out of range or repeated")
    counts = np.load(args.counts / "counts_rank.u32.npy", mmap_mode="r").astype(np.int64) + np.load(
        args.counts / "counts_heldout.u32.npy", mmap_mode="r"
    )
    hot_counts = counts[ids]
    steps = np.diff(hot_counts)
    tied = steps == 0
    if (steps > 0).any() or (np.diff(ids.astype(np.int64))[tied] <= 0).any():
        failures.append("hot order is not count descending, row id ascending")
    listed = np.zeros(ROWS, dtype=bool)
    listed[ids] = True
    floor = int(hot_counts[-1])
    unlisted = counts[~listed]
    if floor <= 0 or (unlisted > floor).any():
        failures.append("an unlisted row has a higher count than a listed one")
    last_tie_id = int(ids[hot_counts == floor].max())
    if (np.flatnonzero(~listed & (counts == floor)) < last_tie_id).any():
        failures.append("an unlisted row precedes a listed row of equal count")
    del counts, unlisted, listed

    # Every page and hot entry against the source, in one sequential pass over the table.
    digest = hashlib.sha256(shard[: info.data_offset_bytes])
    order = np.argsort(ids, kind="stable")
    sorted_ids = ids[order]
    hot_rows = hot_view[:, HOT_ROW_OFFSET : HOT_ROW_OFFSET + HOT_PER_PAGE * ROW].reshape(
        hot_pages, HOT_PER_PAGE, ROW
    )
    if not np.shares_memory(hot_rows, tier):
        raise AssertionError("hot-row view must not copy the section")
    bad_rows = bad_pad = bad_hot = 0
    step_rows = STEP_PAGES * PER_PAGE
    for first in range(0, ROWS, step_rows):
        count = min(step_rows, ROWS - first)
        src = shard[
            info.data_offset_bytes + first * ROW : info.data_offset_bytes + (first + count) * ROW
        ]
        digest.update(src)
        src = np.asarray(src).reshape(count, ROW)
        page0 = first // PER_PAGE
        n_pages = -(-count // PER_PAGE)
        block = np.asarray(tier[PAGE + page0 * PAGE : PAGE + (page0 + n_pages) * PAGE]).reshape(
            n_pages, PAGE
        )
        stored = block[:, : PER_PAGE * ROW].reshape(n_pages * PER_PAGE, ROW)
        bad_rows += int(np.count_nonzero((stored[:count] != src).any(axis=1)))
        bad_pad += int(np.count_nonzero(block[:, PER_PAGE * ROW :])) + int(
            np.count_nonzero(stored[count:])
        )
        lo, hi = np.searchsorted(sorted_ids, [first, first + count])
        rank = order[lo:hi]
        entries = hot_rows[rank // HOT_PER_PAGE, rank % HOT_PER_PAGE]
        bad_hot += int(
            np.count_nonzero(
                (entries != src[sorted_ids[lo:hi].astype(np.int64) - first]).any(axis=1)
            )
        )
        if (first // step_rows) % 64 == 0:
            print(f"rows {first + count}/{ROWS} ({time.time() - started:.0f} s)", flush=True)
    if source.get("sha256") != digest.hexdigest():
        failures.append("source sha256")
    if bad_rows or bad_pad or bad_hot:
        failures.append(f"rows differ: pages {bad_rows}, padding bytes {bad_pad}, hot {bad_hot}")
    report = {
        "tier": str(args.tier.resolve()),
        "rows_compared": ROWS,
        "hot_rows_compared": int(ids.size),
        "hot_floor_count": floor,
        "failures": failures,
        "seconds": round(time.time() - started),
    }
    Path(str(args.tier) + ".p1.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
