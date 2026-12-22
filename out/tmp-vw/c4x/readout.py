"""Compare the test arms with the served pack, by workload. Prints numbers only.

KL is the mean over scored rows of KL(full || arm). `gain` is packed minus arm (positive: closer to
the full model). `turn` rows also report the mean distance of log P(think-close) and log P(end of
turn) from the full model, and `start` rows the log-odds of starting with prose. Intervals are 95%
bootstraps over clusters (task, story, function or session), two clusters or fewer have none.

With --verdict it also applies the rule fixed before the run (plans/deepseek-1214-c4-experts.md):
  1. An arm fails if the paired KL of any workload is worse than `packed` by more than 0.002 nats on
     average, if its prose log-odds are not lower, or if a turn distance grows by more than 0.1.
  2. Among the others, the lowest weighted mean KL wins; an arm with fewer 3-bit experts wins if it
     is within 0.002 nats of that.

usage: readout.py [--verdict ARMS.json] RESULT_DIR...    (each is runs/NAME-SEAL/result)
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

KL_MARGIN = 0.002  # Nats.
TURN_MARGIN = 0.1  # Log-probability.


def load(directories):
    """workload -> cluster -> list of {arm: scores}."""
    rows, arms = defaultdict(lambda: defaultdict(list)), []
    for directory in directories:
        for path in sorted(directory.glob("scores*.json")):
            saved = json.loads(path.read_text())
            arms.extend(a for a in saved["arms"] if a not in arms)
            for key, scores in saved["head"].items():
                group = saved["panel_probes"]
                name = next(g for g, probes in group.items() if key in probes)
                workload = name.split("-")[0].replace("served", "start")
                rows[workload][name].append(scores)
    return rows, arms


def interval(per_cluster):
    if len(per_cluster) < 3:
        return ""
    sums = np.array([(sum(v), len(v)) for v in per_cluster], float)
    draws = np.random.default_rng(0).integers(len(sums), size=(4000, len(sums)))
    picked = sums[draws].sum(1)
    low, high = np.percentile(picked[:, 0] / picked[:, 1], [2.5, 97.5])
    return f" [{low:+.4f}, {high:+.4f}]"


def prose(score):
    """Log-odds that a turn starts with anything but the break before a tool call."""
    call = min(score["target"], -1e-9)
    return float(np.log(-np.expm1(call)) - call)


def line(label, clusters, value):
    values = [[value(row) for row in rows] for rows in clusters]
    mean = np.mean([x for v in values for x in v])
    print(f"    {label:22s} {mean:+.4f}{interval(values)}")


def verdict(rows, arms, weights):
    """Weighted KL and the fixed rule. A workload's value is the mean over all of its rows."""
    packed, tested = "packed", [a for a in arms if a.startswith("book-") or a == "packed"]

    def mean(workload, value):
        return float(np.mean([value(r) for group in rows[workload].values() for r in group]))

    absent = sorted(set(weights) - set(rows))
    if absent or not {"start", "turn"} <= set(rows):
        print(f"verdict: incomplete, no scores for {absent or 'start or turn'}")
        return
    scored, passed = {}, []
    for arm in tested:
        kl = {w: mean(w, lambda r, a=arm: r[a]["kl_full"]) for w in weights}
        base = {w: mean(w, lambda r: r[packed]["kl_full"]) for w in weights}
        scored[arm] = sum(weights[w] * kl[w] for w in weights) / sum(weights.values())
        reasons = [w for w in weights if kl[w] - base[w] > KL_MARGIN]
        if arm != packed:
            if mean("start", lambda r, a=arm: prose(r[a]) - prose(r[packed])) >= 0:
                reasons.append("prose")
            for f in ("tc", "eos"):
                growth = mean(
                    "turn",
                    lambda r, a=arm, f=f: (
                        abs(r[a][f] - r["full"][f]) - abs(r[packed][f] - r["full"][f])
                    ),
                )
                if growth > TURN_MARGIN:
                    reasons.append(f)
        print(
            f"  {arm:12s} weighted KL {scored[arm]:.4f}  {'fails: ' + ' '.join(reasons) if reasons else 'passes'}"
        )
        if not reasons:
            passed.append(arm)
    least = min(scored[a] for a in passed)
    # `arms` lists the mixes by rising number of 3-bit experts, after `packed`.
    print("verdict:", next(a for a in passed if scored[a] <= least + KL_MARGIN))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verdict", type=Path)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    rows, arms = load(args.results)
    if not rows:
        parser.error("no scores found")
    tested = [a for a in arms if a != "full"]
    for workload, groups in sorted(rows.items()):
        clusters = list(groups.values())
        print(f"{workload}: {sum(map(len, clusters))} rows, {len(clusters)} groups")
        for arm in tested:
            print(f"  {arm}")
            line("KL", clusters, lambda r, a=arm: r[a]["kl_full"])
            if arm not in ("packed", "null"):
                line("KL gain", clusters, lambda r, a=arm: r["packed"]["kl_full"] - r[a]["kl_full"])
            if workload == "turn":
                for field in ("tc", "eos"):
                    line(
                        f"{field} distance",
                        clusters,
                        lambda r, a=arm, f=field: abs(r[a][f] - r["full"][f]),
                    )
            if workload == "start":
                line("prose log-odds", clusters, lambda r, a=arm: prose(r[a]))
                line("minus full", clusters, lambda r, a=arm: prose(r[a]) - prose(r["full"]))
    if args.verdict:
        verdict(rows, arms, json.loads(args.verdict.read_text())["weights"])


if __name__ == "__main__":
    main()
