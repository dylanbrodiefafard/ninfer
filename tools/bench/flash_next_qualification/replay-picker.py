#!/usr/bin/env python3
"""Frozen-block counterfactual on full-batch, full-walk fixed-K DFlash telemetry.

Truncation preserves the logged block's prefix; it does not recreate the proposals,
round boundaries, expert cache, or generated text of a fresh run at shorter K.
Only arms with measured device timings at this concurrency are scored.
"""

import json
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from compare import batch_telemetry, rows, valid_batch


def full_batches(path, concurrency):
    batches, times = batch_telemetry(rows(path), path)
    for batch, records in batches.items():
        t = times.get(batch)
        if t is None or t["c"] != concurrency or not valid_batch(t, records):
            continue
        if all(
            r["full_walk"] and r["extent"] == t["k"] and r["published"] == 1 + r["accepted"]
            for r in records
        ):
            yield t, records


def replay(batches, costs, prior):
    evidence = defaultdict(lambda: [[0.0, 0.0] for _ in range(max(costs))])
    total_ms = 0.0
    total_tokens = 0
    count = Counter()
    for _, records in batches:

        def expected(k, request):
            alive = total = 1.0
            for failed, n in evidence[request][:k]:
                alive *= 1.0 - (failed + 8 * prior) / (n + 8)
                total += alive
            return total

        k = max(costs, key=lambda k: sum(expected(k, r["id"]) for r in records) / costs[k])
        total_ms += costs[k]
        count[k] += 1
        for r in records:
            accepted = min(k, r["accepted"])
            total_tokens += 1 + accepted
            for i, cell in enumerate(evidence[r["id"]]):
                cell[0] *= 31 / 32
                cell[1] *= 31 / 32
                if i < k and i <= accepted:
                    cell[0] += i == accepted
                    cell[1] += 1
    return dict(tokens_per_device_ms=total_tokens / total_ms, arms=dict(count))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ceiling", type=Path, help="forced ceiling log for one genre")
    parser.add_argument(
        "cost_logs", type=Path, nargs="+", help="matched forced-K logs including ceiling"
    )
    parser.add_argument("-c", "--concurrency", type=int, required=True)
    args = parser.parse_args()
    batches = list(full_batches(args.ceiling, args.concurrency))
    ceiling = {r["k"] for r, _ in batches}
    if len(ceiling) != 1:
        raise ValueError("need a nonempty fixed-ceiling panel")
    max_k = ceiling.pop()
    timings = {}
    for path in args.cost_logs:
        samples = [t for t, _ in full_batches(path, args.concurrency)]
        arms = {t["k"] for t in samples}
        if len(arms) != 1:
            raise ValueError(f"{path}: need one timed forced arm")
        k = arms.pop()
        if k in timings or k > max_k:
            raise ValueError(f"{path}: duplicate arm or arm wider than ceiling")
        timings[k] = samples
    if len(timings) < 2 or max_k not in timings:
        raise ValueError("measure the ceiling and at least one shorter arm")
    c = args.concurrency
    # Normalize to the narrow measured arm's median misses per verification column. The
    # reference differs from production's first incumbent; this is a sensitivity analysis.
    base = min(timings)
    density = median(t["tail_misses"] for t in timings[base]) / (c * (base + 1))
    raw = {k: median(t["replay_ms"] for t in samples) for k, samples in timings.items()}
    corrected = {
        k: median(
            t["replay_ms"]
            - max(
                -0.25 * t["replay_ms"],
                min(0.25 * t["replay_ms"], 0.03 * (t["tail_misses"] - density * c * (k + 1))),
            )
            for t in samples
        )
        for k, samples in timings.items()
    }
    fixed = {
        k: sum(1 + min(k, r["accepted"]) for _, records in batches for r in records)
        / (len(batches) * cost)
        for k, cost in raw.items()
    }
    print(
        json.dumps(
            dict(
                rounds=len(batches),
                timing_observations={k: len(v) for k, v in timings.items()},
                fixed_truncation=fixed,
                raw_ms=raw,
                normalized_ms=corrected,
                cold_proxy=replay(batches, raw, 0.35),
                warm_proxy=replay(batches, raw, 0.23),
                miss_corrected_proxy=replay(batches, corrected, 0.23),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
