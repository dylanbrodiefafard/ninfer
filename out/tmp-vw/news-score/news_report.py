"""Report who the reference blames for the water cannon, per weight arm, paired over prefixes.

For one prefix, log-odds = log P(any protesters wording) - log P(any other wording). Each wording's
probability is the product of its token probabilities up to "water", where the actor is settled;
--phrase uses the whole phrase instead. The differences between arms are paired per prefix:

  pruning        prsrc - full     03u4n's kept experts at source precision against all 384
  quantization   packed - prsrc   the packed experts, dense tensors, embedding and head on top
  compression    packed - full    both
  noise          null - full      the full model after a BF16-rounding change of its input

Positive means more likely to blame the protesters. Intervals are 95% bootstraps over prefixes: they
describe drafts of this one story, not other stories. Values are at temperature 1; the served 0.5
doubles the log-odds of a single-token choice.

How to read it:
  compression ~ noise                the weights do not cause it at these drafts. With the thinking-off
                                     panel, the error may still arise in the reasoning: score that
                                     panel next. If that is flat too, suspect our server.
  pruning ~ compression              the removed experts carry it: a pack that keeps more could fix it
  quantization ~ compression         the packed formats carry it: raise precision, not the keep list
  both clearly above noise           both contribute, in the printed proportion
  compression clearly negative       packing makes the error less likely here: look at the server
  full itself favours protesters     the prefix already implies them (likely after faulty reasoning)

The layer lines rank same-input errors of the routed experts at the row where the variants branch.
They show where the packed layers differ most, not what causes the error. To test cause, rerun with
--arms full,packed,iqb0,iqb1,iqb2,iqb3: each iqb arm restores the kept experts of ten layers.

usage: news_report.py RESULT.json [SHARD.json ...] [--phrase]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CONTRASTS = {
    "pruning": ("prsrc", "full"),
    "quantization": ("packed", "prsrc"),
    "compression": ("packed", "full"),
    "noise": ("null", "full"),
}
DRAWS = 10_000


def load(paths):
    """Combine the shards of one run; every group of the panel must be present exactly once."""
    reports = [json.loads(path.read_text()) for path in paths]
    first = reports[0]
    done = [group for r in reports for group in r["completed_groups"]]
    if any(r[k] != first[k] for r in reports for k in ("arms", "arm_specs", "panel_identity")):
        raise SystemExit("the results come from different runs")
    if sorted(done) != sorted(first["group_order"]):
        raise SystemExit(f"incomplete panel: have {sorted(done)}, need {first['group_order']}")
    merged = {k: {} for k in ("probes", "head", "errors")}
    for report in reports:
        for key, values in merged.items():
            values.update(report[key])
    return first["arms"], merged


def log_odds(arms, merged, phrase):
    """Return {prefix: metadata} and {arm: {prefix: log-odds}}."""
    streams, prefixes = defaultdict(list), {}
    for key, probe in merged["probes"].items():
        streams[probe["seq"]].append((probe, merged["head"][key]))
        if probe["token"] == 0:
            prefixes.setdefault(probe["prefix"], dict(probe, key=key))
    sums = {arm: defaultdict(lambda: defaultdict(list)) for arm in arms}
    for rows in streams.values():
        probe = rows[0][0]
        for arm in arms:
            total = sum(h[arm]["target"] for p, h in rows if phrase or p["settles"])
            sums[arm][probe["prefix"]][probe["label"]].append(total)
    odds = {
        arm: {
            prefix: np.logaddexp.reduce(who["protesters"])
            - np.logaddexp.reduce(who["nobody"] + who["police"])
            for prefix, who in by_prefix.items()
        }
        for arm, by_prefix in sums.items()
    }
    return prefixes, odds


def interval(values):
    values = np.asarray(values)
    picks = np.random.default_rng(0).integers(len(values), size=(DRAWS, len(values)))
    low, high = np.quantile(values[picks].mean(axis=1), (0.025, 0.975))
    return values.mean(), low, high, int((values > 0).sum())


def summarize(name, chosen, arms, odds):
    print(f"\n{name}: {len(chosen)} prefixes")
    print("  mean log-odds  " + "  ".join(
        f"{arm} {np.mean([odds[arm][p] for p in chosen]):+.2f}" for arm in arms))  # fmt: skip
    result = {}
    for contrast, (a, b) in CONTRASTS.items():
        if a in odds and b in odds:
            result[contrast] = interval([odds[a][p] - odds[b][p] for p in chosen])
            mean, low, high, positive = result[contrast]
            print(f"  {contrast:13} {mean:+.2f} [{low:+.2f}, {high:+.2f}]"
                  f"  up in {positive}/{len(chosen)}")  # fmt: skip
    if {"pruning", "compression"} <= result.keys() and result["compression"][1] > 0:
        share = result["pruning"][0] / result["compression"][0]
        print(f"  pruning's share of the compression effect: {share:.0%}")


def layers(arms, merged, prefixes):
    for arm in ("prsrc", "packed"):
        if arm not in arms:
            continue
        by_layer = defaultdict(list)
        for probe in prefixes.values():
            for layer in range(40):
                error = merged["errors"].get(f"{arm}|{layer}|{probe['key']}|local_routed")
                if error is not None:
                    by_layer[layer].append(error[0])
        ranked = sorted(((np.median(v), layer) for layer, v in by_layer.items()), reverse=True)
        print(f"  {arm}: " + ", ".join(f"L{layer} {value:.2f}" for value, layer in ranked[:8]))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--phrase", action="store_true", help="score the whole phrase")
    args = parser.parse_args()
    arms, merged = load(args.results)
    prefixes, odds = log_odds(arms, merged, args.phrase)
    # Mid-list cuts are where the served drafts go wrong; sentence starts are the easy contrast.
    lists = [p for p, meta in prefixes.items() if meta["frame"] != "sentence"]
    if lists:
        summarize("PRIMARY, cut inside the protesters' list of acts", lists, arms, odds)
    groups = defaultdict(list)
    for prefix, meta in prefixes.items():
        groups[f"frame {meta['frame']}"].append(prefix)
        groups[f"origin {meta['origin']}"].append(prefix)
    for name, chosen in sorted(groups.items()):
        summarize(name, chosen, arms, odds)
    print("\nPer prefix: log-odds by arm")
    for prefix, meta in sorted(prefixes.items()):
        values = "  ".join(f"{arm} {odds[arm][prefix]:+6.2f}" for arm in arms)
        print(f"  {prefix:3} {values}  {meta['frame']}, {meta['source']} wrote {meta['actual']}")
    print("\nRouted-expert output error on the full model's input, largest layer medians:")
    layers(arms, merged, prefixes)


if __name__ == "__main__":
    main()
