"""Report where the reference starts and leaves prose with thinking off, per weight arm.

Probabilities are at temperature 1 and top-p 1, as served, so a mean over turn starts is the rate at
which that arm would open such turns with prose.

  start   P(prose) at a turn start = 1 - P(tool call opener) - P(end) - P(</think>)
          `first`   first turn of a try: exact, and the primary result
          `middle`  later turns that the hosted model did not end on
          `final`   the turn on which the hosted model stopped working: here prose is right, and a
                    fall means that the arm would go on calling tools (longer tries)
  leave   P(stop writing) at the end of a paragraph: end of turn, </think>, or a paragraph break
          followed by a tool call. A fall means longer prose

`middle`, `final` and `leave` of `turn` are secondary: use them only if `late` agrees with `turn`.

Contrasts are paired log-odds differences, as in news_report.py: pruning (prsrc - full),
quantization of the experts (priq - prsrc) and of the rest (packed - priq), compression
(packed - full) and noise (null - full). `prompt` is served - hosted for one function and arm.
Intervals resample whole functions.

How to read `served` and `hosted`, the two first prompts of each function:
  served: packed high, full low          compression; the steps show which part
  served: both high                      the prompt, not the weights; hosted low in full confirms it
  served: packed low                     the served build wrote prose there in 12 of 15: suspect our
                                         server or this scoring

usage: off_report.py RESULT.json [...]    all shards of one or more runs with the same arms
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from news_report import load

CONTRASTS = (
    ("pruning", "prsrc", "full"),
    ("quant experts", "priq", "prsrc"),
    ("quant rest", "packed", "priq"),
    ("compression", "packed", "full"),
    ("noise", "null", "full"),
)
FLOOR = 1e-7  # About the resolution of 1 - sum(p) from the runner's FP32 log-probabilities.
DRAWS = 10_000


def join(paths):
    """Load each run on its own, then join runs of the same arms and of disjoint groups."""
    runs = defaultdict(list)
    for path in paths:
        report = json.loads(path.read_text())
        runs[report["panel_identity"]].append((path, report["arm_specs"], report["group_order"]))
    specs = [run[0][1] for run in runs.values()]
    names = [name for run in runs.values() for name in run[0][2]]
    if any(s != specs[0] for s in specs) or len(set(names)) != len(names):
        raise SystemExit("the runs differ in arms or share groups")
    joined = {"probes": {}, "head": {}}
    for run in runs.values():
        arms, merged = load([path for path, *_ in run])
        for key, values in joined.items():
            values.update(merged[key])
    return arms, joined


def logit(p):
    p = min(max(p, FLOOR), 1 - FLOOR)
    return math.log(p) - math.log1p(-p)


def ends(h):
    return math.exp(h["eos"]) + math.exp(h["tc"])


def decisions(arms, merged):
    """Return {(set, kind, try, turn, part): (probe, {arm: probability})}."""
    rows, breaks = {}, {}
    for key, probe in merged["probes"].items():
        place = (probe["group"].split("-")[0], probe["try"], probe["turn"], probe.get("part"))
        head = merged["head"][key]
        if probe["kind"] == "open":
            breaks[place] = head
        elif probe["kind"] == "start":
            slot = "final" if probe["last"] else "middle" if probe["turn"] else "first"
            rows[place[0], slot, *place[1:]] = (
                probe,
                {a: 1 - math.exp(head[a]["target"]) - ends(head[a]) for a in arms},
            )
        elif probe["kind"] == "end":
            rows[place[0], "leave", *place[1:]] = (probe, {a: ends(head[a]) for a in arms})
    for (group, slot, *place), (probe, chance) in rows.items():
        after = breaks.get((group, *place))
        # At the end of a message the break token was not written, so only the ends count.
        if slot == "leave" and after is not None and probe["wrote"] != "stop":
            head = merged["head"][f"{probe['seq']}@{probe['pos']}"]
            for a in arms:
                chance[a] += math.exp(head[a]["target"] + after[a]["target"])
    return rows


def interval(by_try):
    """Mean over decisions, with a 95% bootstrap over tries."""
    sums = np.array([(sum(v), len(v)) for v in by_try.values()])
    picks = np.random.default_rng(0).integers(len(sums), size=(DRAWS, len(sums)))
    draws = sums[picks].sum(axis=1)
    low, high = np.quantile(draws[:, 0] / draws[:, 1], (0.025, 0.975))
    return sums[:, 0].sum() / sums[:, 1].sum(), low, high


def summarize(name, rows, arms):
    tries = sorted({probe["try"] for probe, _ in rows})
    print(f"\n{name}: {len(rows)} decisions, {len(tries)} tries")
    prose = sum(probe["wrote"] == "prose" for probe, _ in rows)
    if rows[0][0]["kind"] == "start":
        print(f"  prose was written in {prose} of {len(rows)}")
    print("  mean P  " + "  ".join(f"{a} {np.mean([c[a] for _, c in rows]):.3f}" for a in arms))
    for contrast, a, b in CONTRASTS:
        if a not in arms or b not in arms:
            continue
        by_try = defaultdict(list)
        for probe, chance in rows:
            by_try[probe["try"]].append(logit(chance[a]) - logit(chance[b]))
        mean, low, high = interval(by_try)
        each = " ".join(f"{np.mean(by_try[t]):+.2f}" for t in tries)
        print(f"  {contrast:13} {mean:+.2f} [{low:+.2f}, {high:+.2f}]  by try: {each}")


def prompts(rows, arms):
    """Compare the two first prompts of each function: P(prose), and the paired effect."""
    pairs = {
        place[0]: (chance, rows["hosted", slot, *place][1])
        for (group, slot, *place), (_, chance) in rows.items()
        if group == "served" and ("hosted", slot, *place) in rows
    }
    if not pairs:
        return
    print(f"\nprompt effect, served - hosted: {len(pairs)} functions")
    for a in arms:
        effect = {f: [logit(s[a]) - logit(h[a])] for f, (s, h) in pairs.items()}
        mean, low, high = interval(effect)
        print(f"  {a:7} {mean:+.2f} [{low:+.2f}, {high:+.2f}]")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("results", type=Path, nargs="+")
    arms, merged = join(parser.parse_args().results)
    rows = decisions(arms, merged)
    sets = defaultdict(list)
    for (group, slot, *_), row in rows.items():
        sets[group, slot].append(row)
    order = ("first", "middle", "final", "leave")
    for (group, slot), chosen in sorted(
        sets.items(), key=lambda s: (s[0][0], order.index(s[0][1]))
    ):
        secondary = " (secondary)" if group == "turn" and slot != "first" else ""
        summarize(f"{group} {slot}{secondary}", chosen, arms)
    prompts(rows, arms)
    for (group, _, *place), (probe, chance) in sorted(rows.items(), key=str):
        if group in ("served", "hosted"):
            values = "  ".join(f"{a} {chance[a]:.3f}" for a in arms)
            print(f"  {group} {place[0]}: {values}  wrote {probe['wrote']}")
    opener = [
        math.exp(merged["head"][k][a]["target"])
        for k, p in merged["probes"].items() if p["kind"] == "opener" for a in arms
    ]  # fmt: skip
    if opener:
        print(f"\ncheck: P(call block | opener) is at least {min(opener):.4f}; near 1 is needed")
    for (group, slot, *place), (_, chance) in rows.items():
        same = rows.get(("turn", slot, *place))
        if group in ("late", "ours") and same is not None:
            print(f"{group} against turn, {place[0]} turn {place[1]}: " + "  ".join(
                f"{a} {chance[a]:.3f}/{same[1][a]:.3f}" for a in arms))  # fmt: skip


if __name__ == "__main__":
    main()
