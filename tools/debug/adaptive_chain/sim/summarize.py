#!/usr/bin/env python3
"""Aggregate sim.cpp output over blocks: per (target, workload, law, C) the mean simulated and live
controller / best fixed width, alarm (confirm + reference) and K0 time shares, and the mean
forced-rate prediction error per width. Stdlib only; run with python3 -I.

  summarize.py SIM_OUTPUT
"""

from __future__ import annotations

import collections
import math
import re
import statistics
import sys

HEAD = re.compile(
    r"(\S+)_(reason|long|corpus|wave)_(\S+)_c(\d+)_b(\d+)\.txt\s*\*?\s*sim new/F (\S+) live new/F (\S+)"
)
PAIR = re.compile(r"(\w+) ([\d.]+)/([\d.]+)%?")


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else math.nan


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    cells = collections.defaultdict(lambda: collections.defaultdict(list))
    cell = None
    with open(sys.argv[1]) as stream:
        for line in stream:
            head = HEAD.match(line)
            if head:
                cell = (head[1], head[2], head[3], int(head[4]))
                cells[cell]["sim"].append(float(head[6]))
                cells[cell]["live"].append(float(head[7]))
                continue
            text = line.strip()
            if cell is None:
                continue
            pairs = {name: (float(a), float(b)) for name, a, b in PAIR.findall(text)}
            if text.startswith("forced"):
                for name, (simulated, live) in pairs.items():
                    if live > 0:
                        cells[cell][f"err{name[1:]}"].append(math.log(simulated / live))
            elif text.startswith("roles"):
                for i, side in enumerate(("alarm_sim", "alarm_live")):
                    cells[cell][side].append(
                        sum(pairs.get(r, (0.0, 0.0))[i] for r in ("confirm", "reference"))
                    )
            elif text.startswith("arms"):
                simulated, live = pairs.get("k0", (0.0, 0.0))
                cells[cell]["k0_sim"].append(simulated)
                cells[cell]["k0_live"].append(live)
    for key in sorted(cells):
        c = cells[key]
        errors = " ".join(f"k{k}:{100 * mean(c[f'err{k}']):+.1f}" for k in range(8) if c[f"err{k}"])
        print(
            f"{'/'.join(map(str, key)):38s} n={len(c['sim']):2d} new/F sim {mean(c['sim']):.3f} "
            f"live {mean(c['live']):.3f} | alarm% sim {mean(c['alarm_sim']):4.1f} live "
            f"{mean(c['alarm_live']):4.1f} | K0% sim {mean(c['k0_sim']):4.1f} live {mean(c['k0_live']):4.1f} | "
            f"forced err% {errors}"
        )


if __name__ == "__main__":
    main()
