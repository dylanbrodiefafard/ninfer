#!/usr/bin/env python3
"""Per-round grammar-mask overlap from an Nsight Systems SQLite export of a node-traced server.

Capture: `nsys launch --trace=cuda,nvtx --cuda-graph-trace=node` around ninfer-serve, then
`nsys start`/`nsys stop` over a constrained wave and `nsys export --type sqlite`.

A grammar round's host node fills the masks inside an NVTX range `token_grammar.masks` while the
target forward runs, then uploads them with a host-to-device copy that the sampler waits for.
For each range:

- the round's sampler is the first kernel matching `--sampler` that starts after the fill
  started (the sampler cannot start before the fill ends, because it waits on the upload);
- the upload ends at the last host-to-device copy that starts after the fill ended and before
  the sampler started and whose size is a whole number of mask rows (`--mask-row-bytes`;
  DeepSeek: ceil(129,280 / 32) words of 4 bytes). The size filter excludes the sampling-config
  upload that the last prefill step issues on the compute stream after the head;
- the forward ends at the last kernel on the sampler's stream that ends before the sampler
  starts (with `--cuda-graph-trace=node` every graph node is its own kernel record).

fill = range duration; slack = forward end - upload end (positive: the masks were ready first);
gap = sampler start - forward end. A round is late when slack < 0. The report also counts the
speculative accept kernels in the capture: speculative rounds build their masks on the host
before the round and are not covered by this overlap measurement.
"""

from __future__ import annotations

import argparse
import bisect
import json
import re
import sqlite3
import statistics
from pathlib import Path

RANGE_NAME = "token_grammar.masks"
DEFAULT_SAMPLER = r"^(sample_row_kernel|sampling_)"
DEEPSEEK_MASK_ROW_BYTES = (129280 + 31) // 32 * 4
SPECULATIVE = r"^speculative_accept_"


def summary(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    ordered = sorted(values)

    def pick(q: float) -> float:
        return round(ordered[min(len(ordered) - 1, int(q * len(ordered)))], 3)

    return {
        "n": len(ordered),
        "mean": round(statistics.fmean(ordered), 3),
        "p50": pick(0.5),
        "p90": pick(0.9),
        "p99": pick(0.99),
        "min": round(ordered[0], 3),
        "max": round(ordered[-1], 3),
    }


def analyze(database: Path, sampler_pattern: str, mask_row_bytes: int) -> dict:
    db = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    strings = dict(db.execute("SELECT id, value FROM StringIds"))
    ranges = sorted(
        (start, end)
        for start, end, text, text_id in db.execute(
            "SELECT start, end, text, textId FROM NVTX_EVENTS WHERE end IS NOT NULL"
        )
        if (text or strings.get(text_id, "")) == RANGE_NAME
    )
    kernels = sorted(
        db.execute("SELECT start, end, streamId, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL")
    )
    sampler = re.compile(sampler_pattern)
    speculative = re.compile(SPECULATIVE)
    names = {key: strings.get(key, "") for key in {row[3] for row in kernels}}
    samples = [(s, e, stream) for s, e, stream, name in kernels if sampler.search(names[name])]
    sample_starts = [row[0] for row in samples]
    copies = sorted(
        (start, end)
        for start, end, size in db.execute(
            "SELECT start, end, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind = 1"
        )
        if size % mask_row_bytes == 0
    )
    copy_starts = [row[0] for row in copies]
    ends_by_stream: dict[int, list[int]] = {}
    for _, end, stream, _ in kernels:
        ends_by_stream.setdefault(stream, []).append(end)
    for ends in ends_by_stream.values():
        ends.sort()
    fill, slack, gap, unmatched = [], [], [], 0
    for start, end in ranges:
        index = bisect.bisect_left(sample_starts, start)
        if index == len(samples):
            unmatched += 1
            continue
        sample_start, _, stream = samples[index]
        first_copy = bisect.bisect_left(copy_starts, end)
        upload_end = max(
            (copy_end for copy_start, copy_end in copies[first_copy:] if copy_start < sample_start),
            default=None,
        )
        ends = ends_by_stream[stream]
        position = bisect.bisect_left(ends, sample_start) - 1
        if upload_end is None or position < 0:
            unmatched += 1
            continue
        forward_end = ends[position]
        fill.append((end - start) / 1e6)
        slack.append((forward_end - upload_end) / 1e6)
        gap.append((sample_start - forward_end) / 1e6)
    span_ms = (kernels[-1][1] - kernels[0][0]) / 1e6 if kernels else 0.0
    return {
        "database": str(database),
        "capture_ms": round(span_ms, 1),
        "grammar_rounds": len(fill),
        "unmatched_ranges": unmatched,
        "speculative_rounds": sum(1 for *_, name in kernels if speculative.search(names[name])),
        "fill_ms": summary(fill),
        "slack_ms": summary(slack),
        "gap_ms": summary(gap),
        "late_rounds": sum(value < 0 for value in slack),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("database", type=Path, nargs="+")
    parser.add_argument("--sampler", default=DEFAULT_SAMPLER, help="regex over kernel short names")
    parser.add_argument("--mask-row-bytes", type=int, default=DEEPSEEK_MASK_ROW_BYTES)
    parser.add_argument(
        "--concurrency",
        type=int,
        nargs="+",
        help="the request concurrency of each capture, recorded as C in its report",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.concurrency and len(args.concurrency) != len(args.database):
        parser.error("--concurrency needs one value per database")
    reports = [analyze(path, args.sampler, args.mask_row_bytes) for path in args.database]
    for report, level in zip(reports, args.concurrency or [], strict=False):
        report["C"] = level
    text = json.dumps(reports, indent=1)
    print(text)
    if args.output:
        args.output.write_text(text)
    # Late rounds fail; a capture without decode grammar rounds (all rows speculating) is
    # reported, and the captures together must contain some.
    late = any(r["late_rounds"] for r in reports)
    return 1 if late or not sum(r["grammar_rounds"] for r in reports) else 0


if __name__ == "__main__":
    raise SystemExit(main())
