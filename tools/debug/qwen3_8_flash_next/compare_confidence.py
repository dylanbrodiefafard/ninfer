#!/usr/bin/env python3
"""Compare complete Flash-Next confidence ABBA cells over matching decode-round boundaries."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ARMS = ("A1", "B1", "B2", "A2")


def totals(path, concurrency, helper):
    batches = defaultdict(list)
    timings = {}
    requests = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            match row["type"]:
                case "drops":
                    if row["count"] != 0:
                        raise ValueError("dropped telemetry")
                case "request":
                    if row["id"] in requests or row["outcome"] != 0:
                        raise ValueError("duplicate or unsuccessful request")
                    requests[row["id"]] = row["output_tokens"]
                case "round":
                    batches[row["batch"]].append(row)
                case "timing":
                    if row["batch"] in timings:
                        raise ValueError(f"duplicate timing for batch {row['batch']}")
                    timings[row["batch"]] = row
    if batches.keys() != timings.keys():
        raise ValueError("timing and round batch IDs differ")
    if len(requests) != (16 if concurrency == 1 else 4 * concurrency):
        raise ValueError("wrong request panel size")
    published_by_request = Counter()
    for rows in batches.values():
        for row in rows:
            published_by_request[row["id"]] += row["published"]
    if published_by_request != {req: outputs - 1 for req, outputs in requests.items()}:
        raise ValueError("request output lengths disagree with decode row totals")
    published = wall_ms = replay_ms = 0
    all_published = all_wall_ms = all_replay_ms = 0
    draft_verify = Counter()
    confidence_cuts = 0
    matched_acceptance = defaultdict(list)
    tail_misses = 0
    for batch, rows in batches.items():
        timing = timings[batch]
        c, k, draft_k = (timing[f] for f in ("c", "k", "draft_k"))
        if (
            not 1 <= c <= concurrency
            or len(rows) != c
            or len({r["id"] for r in rows}) != c
            or timing["helper"] != helper
            or any(
                (r["c"], r["k"], r["draft_k"], r["helper"]) != (c, k, draft_k, helper) for r in rows
            )
        ):
            raise ValueError(f"inconsistent or incomplete batch {batch}")
        if timing["valid"] is not True or any(
            not math.isfinite(timing.get(f, math.nan)) or timing[f] <= 0
            for f in ("wall_ms", "replay_ms")
        ):
            raise ValueError(f"invalid wall or device timing for batch {batch}")
        if not 0 <= k <= draft_k or (draft_k != k and c != 1):
            raise ValueError(f"invalid confidence widths in batch {batch}")
        tokens = sum(r["published"] for r in rows)
        all_published += tokens
        all_wall_ms += timing["wall_ms"]
        all_replay_ms += timing["replay_ms"]
        if c == concurrency:
            published += tokens
            wall_ms += timing["wall_ms"]
            replay_ms += timing["replay_ms"]
            draft_verify[f"{draft_k}->{k}"] += 1
            confidence_cuts += sum(k < r["draft_extent"] == draft_k for r in rows)
            tail_misses += timing["tail_misses"]
            matched_acceptance[k].extend(
                r["accepted"] for r in rows if r["full_walk"] and r["extent"] == k == draft_k > 0
            )
    if not wall_ms or not published:
        raise ValueError("no full-concurrency published decode work")
    return dict(
        full_tokens_per_wall_ms=published / wall_ms,
        all_tokens_per_wall_ms=all_published / all_wall_ms,
        full_tokens_per_replay_ms=published / replay_ms,
        all_tokens_per_replay_ms=all_published / all_replay_ms,
        full_draft_verify_batches=draft_verify,
        full_room_confidence_cuts=confidence_cuts,
        full_tail_misses=tail_misses,
        matched_acceptance={
            k: dict(rows=len(v), mean=mean(v)) for k, v in matched_acceptance.items() if v
        },
    )


def effect(values):
    a1, b1, b2, a2 = values
    spread = max(abs(a2 - a1) / mean((a1, a2)), abs(b2 - b1) / mean((b1, b2)))
    pairs = (b1 / a1 - 1, b2 / a2 - 1)
    return dict(
        delta_pct=100 * (mean((b1, b2)) / mean((a1, a2)) - 1),
        paired_delta_pct=[100 * v for v in pairs],
        repeat_spread_pct=100 * spread,
        consistent_regression=all(v < -spread for v in pairs),
    )


def compare(root, helper):
    for concurrency in (1, 4) if helper else (1,):
        for genre in ("prose", "code"):
            cell = f"c{concurrency}-{genre}.spec.jsonl"
            sessions = {}
            try:
                for arm in ARMS:
                    sessions[arm] = totals(root / arm / cell, concurrency, helper)
            except (KeyError, TypeError, ValueError, OSError) as error:
                print(
                    json.dumps(dict(cell=cell, status="inconclusive", arm=arm, reason=str(error)))
                )
                return 2
            print(
                json.dumps(
                    dict(
                        cell=cell,
                        status="complete",
                        sessions=sessions,
                        full_wall=effect([s["full_tokens_per_wall_ms"] for s in sessions.values()]),
                        all_wall=effect([s["all_tokens_per_wall_ms"] for s in sessions.values()]),
                    )
                )
            )
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--helper", action="store_true")
    args = parser.parse_args()
    raise SystemExit(compare(args.root, args.helper))
