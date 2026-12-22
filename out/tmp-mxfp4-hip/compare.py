"""Times of PLAN=compare: compare.py RESULTS OLD NEW... prints each build's time per call and its change.

A time is the mean over the rounds of the chained time per call; the spread is the largest difference
between two rounds of the same build, relative to that mean.
"""

import re
import sys
from collections import defaultdict
from pathlib import Path

results, builds = Path(sys.argv[1]), sys.argv[2:]
times = defaultdict(list)
for build in builds:
    for log in sorted(results.glob(f"time-?-{build}.log")):
        codec = None
        for line in log.read_text().splitlines():
            if found := re.match(r"(\w+)/\w+: record", line):
                codec = found[1]
            elif found := re.search(r"T=(\d+) .*chained\s+([\d.]+) us", line):
                times[codec, int(found[1]), build].append(float(found[2]))


def mean(values):
    return sum(values) / len(values)


print("format   tokens " + "".join(f"{build:>24}" for build in builds))
for codec, tokens in dict.fromkeys(key[:2] for key in times):
    base = mean(times[codec, tokens, builds[0]])
    row = f"{codec:8} {tokens:6} "
    for build in builds:
        values = times[codec, tokens, build]
        if not values:
            row += f"{'-':>24}"
            continue
        change = 100 * (mean(values) / base - 1)
        spread = 100 * (max(values) - min(values)) / mean(values)
        row += f"{mean(values):9.1f} {change:+6.1f}% ~{spread:4.1f}%"
    print(row)
