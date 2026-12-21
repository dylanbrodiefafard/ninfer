#!/usr/bin/env python3
"""Build simulator worlds from a traced campaign directory.

Reads CAMPAIGN/<target>/<workload>/<law>/b<block>/<variant>_c<C>/ with points/*.json (a
serve_concurrency report) and server/*.chain.jsonl (the chain log of a traced run), for
variants k0..kmax (forced widths) and new (the controller), and writes one world per (target,
workload, law, block, C) holding every forced width:

  point <target> <workload> <law> <block> <C> <kmax> <prompt_tokens>
  price <k> <mean_seconds> <log_sd> <rate_tok_s>   forced width k's full-C clean rounds
  ztape <k> <n> z...                               their standardized log round times, in order
  hop <k> <h> <trials> <successes>                 forced width k's hop-h acceptance counts
  lane <n> d...                                    Kmax accepted depths of one request, in order
  live <variant> <rate_tok_s>                      measured decode rate of every variant
  share <role> <time_share>                        the controller run's role time shares
  armshare <k> <time_share>                        the controller run's arm time shares

Stdlib only; run with python3 -I.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import statistics
import sys
from pathlib import Path

# Chain log schemas whose start, batch, row and request fields read here are identical (schema 3
# added trace fields only).
CHAIN_LOG_SCHEMAS = (2, 3)


def report_rate(report: dict) -> float:
    metrics = report["metrics"]
    if report["suite"] == "decode-saturation":
        return metrics["steady"]["decode_tokens_per_second"]
    if report["suite"] == "decode-wave":
        return metrics["wave_decode_tokens_per_second"]
    return metrics["decode_tokens_per_second"]


def read_chain_log(path: Path) -> tuple[dict, list[dict], dict[int, list[dict]], dict]:
    version, start, batches, rows, requests = None, None, [], collections.defaultdict(list), {}
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            kind = record.get("type")
            if kind == "session":
                version = record.get("version")
            elif kind == "start":
                start = record
            elif kind == "batch":
                batches.append(record)
            elif kind == "row":
                rows[record["batch"]].append(record)
            elif kind == "request":
                requests[record["id"]] = record
    if version not in CHAIN_LOG_SCHEMAS or start is None:
        raise SystemExit(
            f"{path}: not a chain log of schema {' or '.join(map(str, CHAIN_LOG_SCHEMAS))}"
        )
    return start, batches, rows, requests


def full_clean_rounds(start: dict, batches: list[dict]) -> list[dict]:
    return [
        b
        for b in batches
        if b["c"] == start["lanes"] and b.get("timing") == "clean" and not b.get("discarded")
    ]


def only(directory: Path, pattern: str) -> Path | None:
    return next(iter(sorted(directory.glob(pattern))), None)


def forced_lines(k: int, kmax: int, c: int, directory: Path) -> tuple[list[str], int] | None:
    """World lines of forced width k, and the measured requests' prompt length at Kmax."""
    log = only(directory / "server", "*.chain.jsonl")
    point = only(directory / "points", "*.json")
    if log is None or point is None:
        return None
    start, batches, rows, requests = read_chain_log(log)
    seconds = [b["seconds"] for b in full_clean_rounds(start, batches)]
    if len(seconds) < 2:
        return None
    log_seconds = [math.log(t) for t in seconds]
    mean, sd = statistics.fmean(log_seconds), statistics.pstdev(log_seconds)
    rate = report_rate(json.loads(point.read_text()))
    lines = [
        f"price {k} {statistics.fmean(seconds):.9g} {sd:.6g} {rate:.6g}",
        f"ztape {k} {len(log_seconds)} " + " ".join(f"{(x - mean) / sd:.4f}" for x in log_seconds),
    ]
    hops = collections.defaultdict(lambda: [0, 0])
    for batch in batches:
        for row in rows[batch["batch"]]:
            for h in range(1, row["extent"] + 1):
                if row["depth"] >= h - 1:
                    hops[h][0] += 1
                    hops[h][1] += row["depth"] >= h
    lines += [f"hop {k} {h} {n} {a}" for h, (n, a) in sorted(hops.items())]
    prompt_tokens = 0
    if k == kmax:
        depths = collections.defaultdict(list)
        for batch in batches:
            for row in rows[batch["batch"]]:
                depths[row["id"]].append(row["depth"])
        measured = sorted(depths, key=lambda q: -len(depths[q]))[:c]
        lines += [f"lane {len(depths[q])} " + " ".join(map(str, depths[q])) for q in measured]
        prompt_tokens = max(
            (requests[q]["prompt_tokens"] for q in measured if q in requests), default=0
        )
    return lines, prompt_tokens


def controller_lines(directory: Path) -> list[str]:
    log = only(directory / "server", "*.chain.jsonl")
    if log is None:
        return []
    start, batches, _, _ = read_chain_log(log)
    full = full_clean_rounds(start, batches)
    total = sum(b["seconds"] for b in full)
    roles, arms = collections.Counter(), collections.Counter()
    for batch in full:
        roles[batch.get("role", "use")] += batch["seconds"]
        arms[batch["arm"]] += batch["seconds"]
    return [f"share {r} {s / total:.5f}" for r, s in sorted(roles.items())] + [
        f"armshare {k} {s / total:.5f}" for k, s in sorted(arms.items())
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign", type=Path, help="traced campaign directory")
    parser.add_argument("out", type=Path, help="directory to write the worlds to")
    args = parser.parse_args()
    cells = collections.defaultdict(dict)
    for point in args.campaign.glob("*/*/*/b*/*/points/*.json"):
        variant_dir = point.parents[1]
        variant, c = variant_dir.name.rsplit("_c", 1)
        block_dir = variant_dir.parent
        law_dir = block_dir.parent
        workload_dir = law_dir.parent
        key = (
            workload_dir.parent.name,
            workload_dir.name,
            law_dir.name,
            int(block_dir.name[1:]),
            int(c),
        )
        cells[key][variant] = variant_dir
    args.out.mkdir(parents=True, exist_ok=True)
    for (target, workload, law, block, c), variants in sorted(cells.items()):
        forced = sorted(
            (int(v[1:]), d) for v, d in variants.items() if v[0] == "k" and v[1:].isdigit()
        )
        if (
            "new" not in variants
            or not forced
            or [k for k, _ in forced] != list(range(len(forced)))
        ):
            print(
                f"skipping {target}/{workload}/{law}/b{block}/c{c}: needs new and k0..kmax",
                file=sys.stderr,
            )
            continue
        kmax = forced[-1][0]
        lines, prompt_tokens = [], 0
        for k, directory in forced:
            result = forced_lines(k, kmax, c, directory)
            if result is None:
                print(f"skipping {directory}: no traced forced rounds", file=sys.stderr)
                break
            lines += result[0]
            prompt_tokens = max(prompt_tokens, result[1])
        else:
            for variant, directory in sorted(variants.items()):
                point = only(directory / "points", "*.json")
                if point is not None:
                    lines.append(f"live {variant} {report_rate(json.loads(point.read_text())):.6g}")
            lines += controller_lines(variants["new"])
            name = f"{target}_{workload}_{law}_c{c}_b{block}.txt"
            head = f"point {target} {workload} {law} {block} {c} {kmax} {prompt_tokens}"
            (args.out / name).write_text("\n".join([head, *lines]) + "\n")
            print(name)


if __name__ == "__main__":
    main()
