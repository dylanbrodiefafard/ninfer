"""Resume 1214 Engram baseline measurements only while production is offline."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from tools.convert.deepseek_v4_1_flash.checkpoint import ENGRAM_SOURCE_SHA256
from tools.convert.deepseek_v4_1_flash.engram_tier import HOT_PAGE, HOT_PER_PAGE, HOT_ROW_OFFSET

from .engram_hot_rank import ROWS, SCAN_ROWS, cap_address_space, slot_counts
from .engram_scale_index import (
    CHUNK_PAGES,
    PAGE_BYTES,
    advise_consumed,
    read_header,
    scan,
    throttle,
)


class ScaleWindows:
    size = ROWS

    def __init__(self, stream):
        self.stream = stream
        self.offset = stream.tell()

    def __getitem__(self, window):
        start, stop, _ = window.indices(self.size)
        self.stream.seek(self.offset + start * 2)
        values = np.fromfile(self.stream, dtype="<u2", count=stop - start)
        if values.size != stop - start:
            raise ValueError("truncated scale index")
        return values


def hits_for_scale(scales, evaluate, slots):
    hist = np.zeros(0x8000, dtype=np.int64)
    for start in range(0, scales.size, SCAN_ROWS):
        hist += np.bincount(scales[start : start + SCAN_ROWS], minlength=hist.size)
    descending = hist[::-1].cumsum()
    thresholds = hist.size - 1 - np.searchsorted(descending, slots)
    greater = descending[-1] - hist.cumsum()[thresholds]
    ties_left = np.asarray(slots) - greater
    hits = [0] * len(slots)
    for start in range(0, scales.size, SCAN_ROWS):
        part = slice(start, start + SCAN_ROWS)
        values, lookups = scales[part], evaluate[part]
        for i, threshold in enumerate(thresholds):
            hits[i] += int(lookups[values > threshold].sum(dtype=np.uint64))
            if ties_left[i]:
                ties = np.flatnonzero(values == threshold)[: ties_left[i]]
                hits[i] += int(lookups[ties].sum(dtype=np.uint64))
                ties_left[i] -= ties.size
    return hits


def save(path, progress):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def measure_hot(stream, hot, slots, counts, progress, path, rate):
    offset = hot["offset"]
    limits = [min(n, hot["rows"]) for n in slots]
    first = progress["incumbent_rows_read"]
    read_bytes = 0
    stream.seek(offset + (first // HOT_PER_PAGE) * PAGE_BYTES)
    started = time.monotonic()
    while first < max(limits):
        take = min(max(limits) - first, CHUNK_PAGES * HOT_PER_PAGE)
        size = -(-take // HOT_PER_PAGE) * PAGE_BYTES
        raw = stream.read(size)
        if len(raw) != size:
            raise ValueError("truncated Engram hot section")
        ids = np.frombuffer(raw, HOT_PAGE)["ids"].ravel()[:take]
        if (ids >= ROWS).any():
            raise ValueError("Engram hot section has out-of-range row IDs")
        lookups = counts[ids]
        for i, limit in enumerate(limits):
            progress["hits"]["incumbent"][i] += int(
                lookups[: max(0, limit - first)].sum(dtype=np.uint64)
            )
        advise_consumed(stream, offset + (first // HOT_PER_PAGE) * PAGE_BYTES, size)
        first += take
        read_bytes += size
        progress["incumbent_rows_read"] = first
        save(path, progress)
        throttle(started, read_bytes, rate)


def main():
    cap_address_space()
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production-down", action="store_true", required=True)
    for flag in ("table", "rank-dir", "scale-index"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--read-mib-per-second", type=int, default=64)
    args = parser.parse_args()
    if args.read_mib_per_second < 1:
        parser.error("--read-mib-per-second must be positive")
    report_bytes = (args.rank_dir / "report.json").read_bytes()
    report = json.loads(report_bytes)
    heldout = args.rank_dir / "heldout-lookups.u32"
    if heldout.stat().st_size != ROWS * 4:
        raise ValueError("invalid held-out count file size")
    counts = np.memmap(heldout, mode="r", dtype="<u4", shape=(ROWS,))
    denominator = report["heldout_decode_lookups"]
    if not denominator or int(counts.sum(dtype=np.uint64)) != denominator:
        raise ValueError("held-out counts differ from ranking report")
    slots = slot_counts()
    if report["resident_slots"] != slots:
        raise ValueError("ranking report uses a different table geometry")
    path = args.rank_dir / "baselines.json"
    rate = args.read_mib_per_second << 20
    with args.table.open("rb", buffering=0) as table:
        header = read_header(table)
        hot = header["hot"]
        if (
            header["artifact_binding"] != report["artifact_binding"]
            or header["source"]["sha256"] != ENGRAM_SOURCE_SHA256["1214"]
            or hot["offset"] != (1 + header["pages"]) * PAGE_BYTES
            or hot["rows_per_page"] != HOT_PER_PAGE
            or hot["row_offset"] != HOT_ROW_OFFSET
        ):
            raise ValueError("expected the 1214 IQ4_NL table bound to this ranking")
        key = [hashlib.sha256(report_bytes).hexdigest(), header]
        if path.exists():
            progress = json.loads(path.read_text(encoding="utf-8"))
            if progress["inputs"] != key:
                raise ValueError("baseline checkpoint is for a different ranking or table")
        else:
            progress = {
                "inputs": key,
                "capacity_gib": report["capacity_gib"],
                "incumbent_rows_read": 0,
                "hits": {"incumbent": [0] * len(slots)},
            }
        if "scale_max_abs" not in progress["hits"]:
            scan(args.table, args.scale_index, rate)
            with args.scale_index.open("rb") as index:
                index.readline(4096)
                progress["hits"]["scale_max_abs"] = hits_for_scale(
                    ScaleWindows(index), counts, slots
                )
            save(path, progress)
        measure_hot(table, hot, slots, counts, progress, path, rate)
    progress["hit_rates"] = {
        arm: [n / denominator for n in hits] if hits is not None else None
        for arm, hits in (report["hits"] | progress["hits"]).items()
    }
    save(path, progress)


if __name__ == "__main__":
    main()
