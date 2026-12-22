"""Compare the test arms with the served pack, by workload. Prints numbers only.

KL is the mean over scored rows of KL(full || arm). `gain` is packed minus arm (positive: closer to
the full model). `turn` rows also report the mean distance of log P(think-close) and log P(end of
turn) from the full model, and `start` rows the log-odds of starting with prose. Intervals are 95%
bootstraps over clusters (task, story, function or session), two clusters or fewer have none.

With --verdict it also applies the rule fixed before any score was read:

  1. An arm fails on a workload if its paired KL against `packed` is worse by more than 0.002 nats on
     average and the 95% interval of the difference lies above zero. It fails on turn starts if prose
     is more likely than in `packed`, and on turn control if a distance grows by more than 0.1, in both
     cases with the same condition on the interval.
     Coding is a hard limit without the 0.002: an arm fails if it is worse on average and the interval
     lies above zero, whatever its weighted score. Without coding scores no arm can pass.
  2. A passing arm stays in only if it is clearly better than `packed`: the paired 95% interval must lie
     on the better side of zero for the weighted KL or for prose at turn starts.
  3. Of those, the lowest weighted mean KL wins. If a 3-bit arm with fewer 3-bit experts is within 0.002
     nats of it, or their paired 95% interval contains zero, that arm wins. If none is left, `packed` stays.

Intervals resample groups. With fewer than four groups they resample blocks of 32 consecutive rows, which
covers the chosen texts only and says nothing about other texts: those workloads are named. Without all
weighted workloads the verdict is provisional, on the weights of those present.

The verdict judges the arms named book-N, `reencoded` and, for the final packs, `final` and `backup`. The coding loss is split
where a removals-only arm (drop-N) exists: what it loses comes from removed experts, the rest from codecs.

usage: readout.py [--verdict] [--weights JSON] RESULT_DIR...    (each is runs/NAME-SEAL/result)
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from arms import WEIGHTS

KL_MARGIN = 0.002  # Nats.
TURN_MARGIN = 0.1  # Log-probability.
MIN_GROUPS = 4
# Texts that share much with a fit; their workloads are also shown without them.
OVERLAP = {"offdec": "offdec-fn_001CD2A8", "code": "code-0020"}
NAMED = ("reencoded", "final", "backup")  # Judged beside the book arms.
BLOCK = 32  # Rows.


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


def draws(rows, workload, value, count=4000):
    """Mean of `value` over the rows of a workload, and its bootstrap over groups or blocks."""
    units = list(rows[workload].values())
    if len(units) < MIN_GROUPS:
        units = [g[at : at + BLOCK] for g in units for at in range(0, len(g), BLOCK)]
    sums = np.array([(sum(map(value, u)), len(u)) for u in units], float)
    mean = float(sums[:, 0].sum() / sums[:, 1].sum())
    # The same groups are drawn for every arm, so differences between arms stay paired.
    seed = np.random.default_rng([len(sums), *workload.encode()])
    picked = sums[seed.integers(len(sums), size=(count, len(sums)))].sum(1)
    return mean, picked[:, 0] / picked[:, 1]


def above_zero(sample):
    return np.percentile(sample, 2.5) > 0


def verdict(rows, arms, weights):
    # A part may have scored fewer arms than the others.
    everywhere = set.intersection(
        *(set(r) for groups in rows.values() for g in groups.values() for r in g)
    )
    named = [a for a in arms if a.startswith("book-") or a in NAMED]
    if partial := [a for a in named if a not in everywhere]:
        print("  not judged, because some parts did not score them:", " ".join(partial))
    books = [a for a in named if a in everywhere]  # By rising number of 3-bit experts.
    present = {w: x for w, x in weights.items() if w in rows}
    absent = sorted({*weights, "start", "turn"} - set(rows))
    if "code" not in rows:
        print("verdict: none without coding scores")
        return
    few = sorted(w for w in {*present, "start", "turn"} & set(rows) if len(rows[w]) < MIN_GROUPS)
    if not present:
        raise SystemExit("no weighted workload has scores")
    total = sum(present.values())

    def weighted(value):
        """The weighted mean of a per-row value and its joint bootstrap."""
        parts = [(x / total, *draws(rows, w, value)) for w, x in present.items()]
        return (
            sum(x * mean for x, mean, _ in parts),
            sum(x * sample for x, _, sample in parts),
        )

    def failures(arm):
        tests = [(w, w, 0 if w == "code" else KL_MARGIN, lambda r: r[arm]["kl_full"] - r["packed"]["kl_full"])
                 for w in present]  # fmt: skip
        if "start" in rows:
            tests.append(("prose", "start", 0, lambda r: prose(r[arm]) - prose(r["packed"])))
        if "turn" in rows:
            for f in ("tc", "eos"):
                tests.append(
                    (f, "turn", TURN_MARGIN, lambda r, f=f: abs(r[arm][f] - r["full"][f])
                     - abs(r["packed"][f] - r["full"][f]))
                )  # fmt: skip
        for label, workload, margin, value in tests:
            mean, sample = draws(rows, workload, value)
            if mean > margin and above_zero(sample):
                yield label

    scored, passed = {}, []
    for arm in ("packed", *books):
        scored[arm], _ = weighted(lambda r, a=arm: r[a]["kl_full"])
        failed = [] if arm == "packed" else list(failures(arm))
        print(
            f"  {arm:10s} weighted KL {scored[arm]:.4f}",
            " ".join(["fails:", *failed] if failed else []),
        )
        if arm != "packed" and not failed:
            passed.append(arm)
    for arm in (a for a in arms if a.startswith("drop-")):
        book = arm.replace("drop", "book")
        if not {arm, book} <= {k for g in rows["code"].values() for r in g for k in r}:
            continue
        for label, worse, than in (
            (f"{book} - packed", book, "packed"),
            ("  from removed experts", arm, "packed"),
            ("  from codecs", book, arm),
        ):
            mean, sample = draws(
                rows, "code", lambda r, a=worse, b=than: r[a]["kl_full"] - r[b]["kl_full"]
            )
            low, high = np.percentile(sample, [2.5, 97.5])
            print(f"  coding KL, {label:24s} {mean:+.4f} [{low:+.4f}, {high:+.4f}]")
    if few:
        print("  intervals over blocks of rows, few texts:", " ".join(few))
    better = []
    for arm in passed:
        _, gain = weighted(lambda r, a=arm: r["packed"]["kl_full"] - r[a]["kl_full"])
        clear = ["weighted KL"] if above_zero(gain) else []
        if "start" in rows:
            _, gain = draws(rows, "start", lambda r, a=arm: prose(r["packed"]) - prose(r[a]))
            clear += ["prose"] if above_zero(gain) else []
        print(f"  {arm} is clearly better than packed on:", ", ".join(clear) or "nothing")
        if clear:
            better.append(arm)
    choice = "packed"
    if better:
        best = min(better, key=scored.get)
        for arm in better:  # The first that ties with the best has the fewest 3-bit experts.
            _, gap = weighted(lambda r, a=arm: r[a]["kl_full"] - r[best]["kl_full"])
            if scored[arm] <= scored[best] + KL_MARGIN or not above_zero(gap):
                choice = arm
                break
    state = f"provisional, without {' '.join(absent)}" if absent else "complete"
    print(f"verdict ({state}): {choice}")


def compare_packs(rows):
    """Print `final` minus `backup`, two packs scored on the same rows; negative: `final` is better."""
    for workload in sorted(rows):
        values = {"KL": lambda r: r["final"]["kl_full"] - r["backup"]["kl_full"]}
        if workload == "start":
            values["prose log-odds"] = lambda r: prose(r["final"]) - prose(r["backup"])
        if workload == "turn":
            for f in ("tc", "eos"):
                values[f"{f} distance"] = lambda r, f=f: (
                    abs(r["final"][f] - r["full"][f]) - abs(r["backup"][f] - r["full"][f])
                )
        for label, value in values.items():
            mean, sample = draws(rows, workload, value)
            low, high = np.percentile(sample, [2.5, 97.5])
            print(f"  final - backup, {workload} {label}: {mean:+.4f} [{low:+.4f}, {high:+.4f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verdict", action="store_true")
    parser.add_argument("--weights", type=json.loads, default=WEIGHTS)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    rows, arms = load(args.results)
    if not rows:
        parser.error("no scores found")
    tested = [a for a in arms if a != "full"]
    shown = []
    for workload, groups in sorted(rows.items()):
        shown.append((workload, workload, groups))
        less = {k: g for k, g in groups.items() if k != OVERLAP.get(workload)}
        if less and len(less) < len(groups):
            shown.append((f"{workload} without {OVERLAP[workload]}", workload, less))
    for title, workload, groups in shown:
        clusters = list(groups.values())
        note = ", calibration contexts: a guardrail only" if workload == "turn" else ""
        print(f"{title}: {sum(map(len, clusters))} rows, {len(clusters)} groups{note}")
        for arm in tested:
            if any(arm not in r for g in clusters for r in g):
                continue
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
    if {"final", "backup"} <= set(arms):
        compare_packs(rows)
    if args.verdict:
        verdict(rows, arms, args.weights)


if __name__ == "__main__":
    main()
