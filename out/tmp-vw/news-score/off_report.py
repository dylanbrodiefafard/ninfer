"""Report where the reference starts and leaves prose with thinking off, per weight arm.

Probabilities are at temperature 1 and top-p 1, as served, so a mean over turn starts is the rate at
which that arm would open such turns with prose.

  start   P(prose) at a turn start = 1 - P(tool call opener) - P(end) - P(</think>)
          `first`   first turn of a try. Served: 12 of 15 local tries opened with prose, 2 of the
                    same 15 hosted ones. In log-odds that gap is about +3.3
          `middle`  later turns that the hosted model did not end on
          `final`   the turn on which the hosted model stopped working: here prose is right, and a
                    fall means that the arm would go on calling tools (longer tries)
  leave   P(stop writing) at the end of a paragraph: end of turn, </think>, or a paragraph break
          followed by a tool call. A fall means longer prose

Contrasts are paired log-odds differences, as in news_report.py: pruning (prsrc - full),
quantization of the experts (priq - prsrc) and of the rest (packed - priq), compression
(packed - full) and noise (null - full). Intervals resample whole tries; with six tries they are
rough, so read the per-try values too.

How to read it:
  full opens `first` with prose about as often as packed   the weights are not the cause; hosted and
                                         local then differ by the prompt (`ours`) or by hosting
  packed also opens `first` directly     the weights are not the cause; suspect our server, which
                                         opened such turns with prose
  packed high, prsrc like full           quantization: raise precision
  prsrc already high                     pruning: the removed experts carry the habit
  `ours` above `turn` in full too        our prompt text raises prose; fix it in the server
  `late` far from the same turn          the decode-mode approximation of `turn` does not hold there

usage: off_report.py RESULT.json [SHARD.json ...]
"""

import argparse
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


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("results", type=Path, nargs="+")
    arms, merged = load(parser.parse_args().results)
    rows = decisions(arms, merged)
    sets = defaultdict(list)
    for (group, slot, *_), row in rows.items():
        sets[group, slot].append(row)
    order = ("first", "middle", "final", "leave")
    for (group, slot), chosen in sorted(
        sets.items(), key=lambda s: (s[0][0], order.index(s[0][1]))
    ):
        summarize(f"{group} {slot}", chosen, arms)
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
