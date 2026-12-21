#!/usr/bin/env python3
"""Build a content tape pool for stream.cpp: per-request accepted-depth tapes of the widest
width, labelled by content kind, with each kind's pooled hop conditionals.

  pool.py OUT --kind NAME=GLOB [--kind NAME=GLOB ...] [--kmax K] [--segment N]

A source file is one of
  * a simulator world (extract.py): its lane tapes are cut into segments of --segment rounds, so
    one long request yields several stream requests;
  * a qwen4 speculation log (--speculation-log): complete walks of rounds drafting K, requests of
    at least 64 such rounds.
Output: 'kind <name> <kmax> a_1..a_kmax', then 'tape <name> <n> d...' per request.
Stdlib only; run with python3 -I.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
from pathlib import Path

MIN_SPECULATION_ROUNDS = 64


def conditionals(tapes: list[list[int]], kmax: int) -> list[float]:
    trials, successes = [0] * (kmax + 1), [0] * (kmax + 1)
    for tape in tapes:
        for depth in tape:
            for h in range(1, kmax + 1):
                if depth >= h - 1:
                    trials[h] += 1
                    successes[h] += depth >= h
    return [successes[h] / trials[h] if trials[h] else 0.0 for h in range(1, kmax + 1)]


def world_tapes(path: Path, segment: int) -> list[list[int]]:
    tapes = []
    with path.open() as stream:
        for line in stream:
            if line.startswith("lane "):
                depths = list(map(int, line.split()[2:]))
                tapes += [
                    depths[i : i + segment] for i in range(0, len(depths) - segment + 1, segment)
                ]
    return tapes


def speculation_tapes(path: Path, kmax: int) -> list[list[int]]:
    per_request = collections.defaultdict(list)
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            if (
                record.get("type") == "round"
                and record.get("full_walk")
                and record.get("k") == kmax
            ):
                per_request[record["id"]].append(min(record["accepted"], kmax))
    return [t for t in per_request.values() if len(t) >= MIN_SPECULATION_ROUNDS]


def source_tapes(path: Path, kmax: int, segment: int) -> list[list[int]]:
    with path.open() as stream:
        first = stream.readline()
    if first.startswith("point "):
        return world_tapes(path, segment)
    if json.loads(first).get("type") == "session":
        return speculation_tapes(path, kmax)
    raise SystemExit(f"{path}: neither a world nor a speculation log")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--kind", action="append", required=True, metavar="NAME=GLOB")
    parser.add_argument("--kmax", type=int, default=7)
    parser.add_argument(
        "--segment", type=int, default=512, help="world lane segment length in rounds"
    )
    args = parser.parse_args()
    lines = []
    for spec in args.kind:
        name, _, pattern = spec.partition("=")
        tapes = []
        for path in sorted(glob.glob(pattern)):
            tapes += source_tapes(Path(path), args.kmax, args.segment)
        if not tapes:
            raise SystemExit(f"kind {name}: no tapes in {pattern}")
        rates = conditionals(tapes, args.kmax)
        lines.append(f"kind {name} {args.kmax} " + " ".join(f"{x:.4f}" for x in rates))
        lines += [f"tape {name} {len(t)} " + " ".join(map(str, t)) for t in tapes]
        mean_rounds = sum(map(len, tapes)) / len(tapes)
        print(
            f"{name}: {len(tapes)} tapes, mean {mean_rounds:.0f} rounds, hops {' '.join(f'{x:.3f}' for x in rates)}"
        )
    args.out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
