"""Attribution estimate vs measured add-back effect, per metric. Prints numbers and unit IDs only.

usage: correlate.py ATTR_JSON ADDBACK_JSON [--context NAME]
A single-unit arm (one modification: L:e, L:class, head, embed) is compared with that unit's
estimate summed over the contexts both runs share; a unit with no estimate (indexer, or a record
that no token routes to) has estimate 0.
"""

import json
import sys
from pathlib import Path

import numpy as np


def ranks(x):
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    # average ties
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def main():
    attr = json.loads(Path(sys.argv[1]).read_text())
    add = json.loads(Path(sys.argv[2]).read_text())
    if attr["metrics"] != add["metrics"]:
        raise SystemExit("metric lists differ")
    if set(attr["contexts"]) != set(add["values"]):
        print(
            "note: attribution contexts",
            attr["contexts"],
            "add-back contexts",
            sorted(add["values"]),
        )
    units = attr["units"]
    rows = []
    for arm in add["arms"]:
        mods = add.get("mods", {}).get(arm, [arm.replace("_", ":")])
        if len(mods) != 1 or mods[0] == "full":
            continue
        if arm.endswith("indexer"):
            meas = sum(sum(abs(x) for x in add["values"][c][arm]["effect"]) for c in add["values"])
            print(
                f"{arm.replace('_', ':')}: measured only (attribution holds top-k fixed), |effect| sum {meas:.4f}"
            )
            continue
        key = mods[0]
        est = np.array(units.get(key, {"est": [0.0] * len(attr["metrics"])})["est"])
        meas = sum(np.array(add["values"][c][arm]["effect"]) for c in add["values"])
        rows.append((key, est, meas))
    full = [add["values"][c].get("full") for c in add["values"]]
    if all(full):
        gap = sum(np.array(f["effect"]) for f in full)
        print("full-minus-packed gap per metric:", np.round(gap, 4).tolist())
    print(
        f"{'unit':>16} " + " ".join(f"{m + ' est':>11} {m + ' meas':>11}" for m in attr["metrics"])
    )
    for key, est, meas in rows:
        print(
            f"{key:>16} " + " ".join(f"{e:11.4f} {m:11.4f}" for e, m in zip(est, meas, strict=True))
        )
    out = {}
    for k, m in enumerate(attr["metrics"]):
        e = np.array([r[1][k] for r in rows])
        y = np.array([r[2][k] for r in rows])
        pear = (
            float(np.corrcoef(e, y)[0, 1])
            if len(rows) > 2 and e.std() and y.std()
            else float("nan")
        )
        spear = float(np.corrcoef(ranks(e), ranks(y))[0, 1]) if len(rows) > 2 else float("nan")
        sign = float(np.mean(np.sign(e) == np.sign(y)))
        slope = float((e @ y) / (e @ e)) if e @ e else float("nan")
        out[m] = {
            "n": len(rows),
            "pearson": pear,
            "spearman": spear,
            "sign_agree": sign,
            "slope_meas_on_est": slope,
        }
        print(
            f"{m}: n {len(rows)} pearson {pear:.3f} spearman {spear:.3f} sign agreement {sign:.2f} slope {slope:.3f}"
        )
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(
            json.dumps({"rows": [(k, e.tolist(), y.tolist()) for k, e, y in rows], "stats": out})
        )


if __name__ == "__main__":
    main()
