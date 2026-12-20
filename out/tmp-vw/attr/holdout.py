"""Held-out joint add-back summary in c3fwd's net-recovery terms (numbers only).

usage: holdout.py addback.json [--sessions a,b] [--sum JOINT=PART,PART,...]...

The comparator is W0, the sealed candidate-3 build `max-max-1214-protected-03`: addback.json must
come from a run whose base (`--run`) is that build; its `base` arm is reported as `w0`. Any other
base is refused.

Per decision class (c3fwd's `probe_class`; each probe scores its decision token), for every arm:
mean |log P_arm - log P_full| and net recovery (|w0| - |arm|) / (|w0| - |noise|) with c3fwd's 90%
bootstrap over contexts (calibration sessions; the turns of one session are one context, as
c3fwd's `seq`). `noise` is c3fwd's null arm; `null` is W0 rerun from layer 0, reported as its mean
|log P_null - log P_w0| (the run-to-run floor of single-arm effects). The `rows/tc` and `rows/eos`
classes score log P(think-close) and log P(EOS) at every decision row (the attribution metric).
--sum JOINT=PART,... prints the summed net recoveries of the parts beside the joint arm's
(each recovery is linear in the arm's gap with a shared denominator, so additive effects sum).
--sessions restricts the contexts (e.g. c3fwd's held-out half).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/tmp/claude-1000/s/926272966620/scratchpad/c3tests")
import analyze
import seqs as S

W0_RUN = "max-max-1214-protected-03"
COL = {"tc": 0, "eos": 1, "target": 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("addback", type=Path)
    ap.add_argument("--sessions", default="")
    ap.add_argument("--sum", action="append", default=[])
    args = ap.parse_args()
    doc = json.loads(args.addback.read_text())
    if Path(doc.get("run", "")).name != W0_RUN:
        raise SystemExit(f"base is {doc.get('run')!r}, not {W0_RUN}: no W0 comparator")
    for need in ("full", "noise"):
        if need not in doc["arms"]:
            raise SystemExit(f"arm {need!r} missing")
    sums = {}
    for item in args.sum:
        joint, _, parts = item.partition("=")
        sums[joint] = parts.split(",")
        for a in (joint, *sums[joint]):
            if a not in doc["arms"]:
                raise SystemExit(f"--sum: arm {a!r} missing")
    keep = set(args.sessions.split(",")) if args.sessions else None
    labels = set(doc["labels"].split(",")) if doc.get("labels") else None
    names = list(doc["values"])
    loaded = {
        s.name: s
        for s in S.load(
            names, manifest=doc["manifest"], max_tokens=doc.get("max_tokens"), labels=labels
        )
    }
    rows = {}
    for name, values in doc["values"].items():
        session = name.split("-")[0]
        if keep is not None and session not in keep:
            continue
        probes = loaded[name].probes
        res = {("w0" if a == "base" else a): v for a, v in values.items()}
        if any(len(v["terms"]) != len(probes) for v in res.values()):
            raise SystemExit(f"{name}: terms do not match the manifest probes")
        for i, p in enumerate(probes):
            cls = analyze.probe_class(p)
            for tok in analyze.decision_fields(cls):
                rows.setdefault(f"{cls}/{tok}", []).append(
                    (session, {a: v["terms"][i][COL[tok]] for a, v in res.items()})
                )
            for tok in ("tc", "eos"):
                rows.setdefault(f"rows/{tok}", []).append(
                    (session, {a: v["terms"][i][COL[tok]] for a, v in res.items()})
                )
    if not rows:
        raise SystemExit("no probes selected")
    out = {}
    for key, items in sorted(rows.items()):
        seq = np.array([x[0] for x in items])
        lp = {a: np.array([x[1][a] for x in items]) for a in items[0][1]}
        full = lp["full"]
        gw, gn = abs(lp["w0"] - full), abs(lp["noise"] - full)
        entry = {
            "n": len(items),
            "contexts": len(set(seq)),
            "w0_abs_gap": float(gw.mean()),
            "noise_abs_gap": float(gn.mean()),
        }
        if "null" in lp:
            entry["null_vs_w0_abs"] = float(abs(lp["null"] - lp["w0"]).mean())
        sel = np.ones(len(items), bool)
        for a in lp:
            if a in ("full", "noise", "w0"):
                continue
            net, ci = analyze.net_recovery(gw, abs(lp[a] - full), gn, seq, sel)
            entry[a] = {"abs_gap": float(abs(lp[a] - full).mean()), "net_vs_w0": net, "ci90": ci}
        for joint, parts in sums.items():
            entry[joint]["sum_of_parts"] = float(sum(entry[p]["net_vs_w0"] for p in parts))
        out[key] = entry
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
