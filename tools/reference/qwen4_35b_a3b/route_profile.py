#!/usr/bin/env python3
"""Package reference-harness route counts as a route-profile JSON and report record skew.

Input: one or more `routing_counts.npy` arrays, int64 [40, 256] unweighted top-8 selections per
(layer, expert) record over every position of a panel (the study harness writes them under
routes/<panel>/). Each panel's counts are written as JSON in the shape of the Flash-Next server
route profile (version 1, `identity`, `rounds`, `decode_lookups` [layers][experts]): a
teacher-forced position is one C1 non-speculative decode round, whose eight routed experts are
distinct, so per-position selections equal unique lookups per round. Cache fields (`codecs`,
`miss_bytes`, `hit_rate`, `uptime_s`) do not exist for a reference pass and are omitted.

Skew: records are ranked by their count (ties by record index); the report gives the share of all
lookups that fall in the coldest 5% and 10% of the 10,240 records, both ranked by the panel's own
counts and, for every other panel, ranked by the first panel's counts (the placement prior's view).
"""

import argparse
import json
from pathlib import Path

import numpy as np

LAYERS, EXPERTS, TOPK = 40, 256, 8
IDENTITY = {"model_id": "qwen4-35b-a3b", "weights_id": "bf16-reference"}
FRACTIONS = (0.05, 0.10)


def read_counts(path: Path) -> np.ndarray:
    counts = np.load(path)
    if counts.shape != (LAYERS, EXPERTS) or counts.dtype != np.int64 or (counts < 0).any():
        raise ValueError(f"{path}: expected nonnegative int64 [{LAYERS}, {EXPERTS}]")
    per_layer = counts.sum(1)
    if (per_layer != per_layer[0]).any() or per_layer[0] % TOPK:
        raise ValueError(
            f"{path}: layers disagree on the selection total or it is not a multiple of 8"
        )
    return counts


def cold_share(counts: np.ndarray, ranking: np.ndarray, fraction: float) -> float:
    """Share of lookups in the `fraction` of records that `ranking` orders coldest first."""
    n = round(fraction * ranking.size)
    return float(counts.reshape(-1)[ranking[:n]].sum() / counts.sum())


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--panel",
        nargs=2,
        action="append",
        metavar=("NAME", "COUNTS_NPY"),
        required=True,
        help="panel name and its routing_counts.npy; the first panel ranks the others",
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if len({name for name, _ in args.panel}) != len(args.panel):
        raise ValueError("panel names must be unique")
    panels = {name: read_counts(Path(path)) for name, path in args.panel}
    prior_name = args.panel[0][0]
    prior_rank = np.argsort(panels[prior_name].reshape(-1), kind="stable")
    report = {"records": LAYERS * EXPERTS, "ranked_by": prior_name, "panels": {}}
    for name, counts in panels.items():
        rounds = int(counts[0].sum() // TOPK)
        profile = {
            "version": 1,
            "identity": IDENTITY,
            "source": f"BF16 reference harness, teacher-forced panel {name}",
            "rounds": rounds,
            "decode_lookups": counts.tolist(),
        }
        path = args.out_dir / f"route-profile-{name}.json"
        path.write_text(json.dumps(profile) + "\n")
        own_rank = np.argsort(counts.reshape(-1), kind="stable")
        report["panels"][name] = {
            "profile": str(path),
            "rounds": rounds,
            "zero_records": int((counts == 0).sum()),
            "own_ranking": {f"coldest_{f:.0%}": cold_share(counts, own_rank, f) for f in FRACTIONS},
            f"{prior_name}_ranking": {
                f"coldest_{f:.0%}": cold_share(counts, prior_rank, f) for f in FRACTIONS
            },
            "hottest_record_share": float(counts.max() / counts.sum()),
        }
    text = json.dumps(report, indent=2) + "\n"
    (args.out_dir / "route-skew.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
