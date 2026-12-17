#!/usr/bin/env python3
"""Compare the 1017 list with the attainable top-64 DSpark route coverage."""

import argparse
import json
from pathlib import Path

KEEP = Path("tools/convert/deepseek_v4_1_flash/dspark_kept_experts.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=Path)
    args = parser.parse_args()
    old = json.loads(KEEP.read_text())["stages"]
    receipt = json.loads(args.counts.read_text())
    if receipt["rounds"] != 2000:
        parser.error("expected 2000 complete rounds")
    counts = receipt["route_counts"]
    total_old = total_top = 0
    for stage in map(str, range(3)):
        hits = counts[stage]
        if len(hits) != 128 or any(type(n) is not int or n < 0 for n in hits) or sum(hits) != 30000:
            parser.error(f"invalid route histogram at stage {stage}")
        baseline = sum(hits[e] for e in old[stage])
        candidate = sum(sorted(hits, reverse=True)[:64])
        total_old += baseline
        total_top += candidate
        print(
            f"Stage {stage}: {baseline / 300:.2f}% -> {candidate / 300:.2f}% "
            f"(+{(candidate - baseline) / 300:.2f} pp)"
        )
    print(
        f"Pooled:  {total_old / 900:.2f}% -> {total_top / 900:.2f}% "
        f"(+{(total_top - total_old) / 900:.2f} pp)"
    )


if __name__ == "__main__":
    main()
