"""Choose add-back candidates from an attribution run: census tier-1 records, the top-|est|
units, seeded random routed controls, two indexer arms (structurally unscored by attribution)
and the full model. Prints the --arms string only (unit IDs).

usage: pick.py ATTR_JSON [--top 6 per class] [--random 3 per routed class] [--seed 0] [--metric 0]
"""

import argparse
import json
import random
from pathlib import Path

TIER1 = [
    "0:16",
    "11:335",
    "14:199",
    "16:3",
    "16:375",
    "18:315",
    "18:350",
    "19:316",
    "21:43",
    "23:315",
    "23:319",
    "26:31",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("attr")
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--random", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--metric", type=int, default=0)
    ap.add_argument("--tier1", type=int, default=len(TIER1))
    args = ap.parse_args()
    units = json.loads(Path(args.attr).read_text())["units"]
    m = args.metric
    chosen = list(TIER1[: args.tier1])
    # Top-|est| units per class, so every class gets its own correlation.
    for kind in ("pruned", "iq", "dense"):
        ranked = sorted(
            (k for k, u in units.items() if u["kind"] == kind and k not in chosen),
            key=lambda k: -abs(units[k]["est"][m]),
        )
        chosen += ranked[: args.top]
    rng = random.Random(args.seed)
    for kind in ("pruned", "iq"):
        pool = sorted(k for k, u in units.items() if u["kind"] == kind and k not in chosen)
        chosen += rng.sample(pool, min(args.random, len(pool)))
    chosen += ["20:indexer", "2:indexer", "head", "full"]
    print(",".join(chosen))


if __name__ == "__main__":
    main()
