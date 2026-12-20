"""Validation report: estimate vs measured add-back per unit class and pooled, and the top-ranked
units not protected (native) in W0. Numbers and unit IDs only.

usage: report.py ATTR_JSON ADDBACK_JSON OUT_JSON [--top 25]
"""

import json
import sys
from pathlib import Path

import numpy as np

W0 = Path(
    "/ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-1214-max-c2/out/tmp-vw/runs/max-max-1214-protected-03/step1/native.json"
)


def ranks(x):
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):
        r[x == v] = r[x == v].mean()
    return r


def stats(e, y):
    e, y = np.asarray(e, float), np.asarray(y, float)
    n = len(e)
    if n < 3 or e.std() == 0 or y.std() == 0:
        return {"n": n, "pearson": None, "spearman": None}
    return {
        "n": n,
        "pearson": float(np.corrcoef(e, y)[0, 1]),
        "spearman": float(np.corrcoef(ranks(e), ranks(y))[0, 1]),
        "sign_agree": float(np.mean(np.sign(e) == np.sign(y))),
        "slope": float(e @ y / (e @ e)),
    }


def main():
    attr = json.loads(Path(sys.argv[1]).read_text())
    add = json.loads(Path(sys.argv[2]).read_text())
    top = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 25
    units, metrics = attr["units"], attr["metrics"]
    rows = []
    for arm in add["arms"]:
        mods = add["mods"][arm]
        if len(mods) != 1 or mods[0] == "full" or mods[0].endswith(":indexer"):
            continue
        u = units.get(mods[0])
        meas = sum(np.array(add["values"][c][arm]["effect"]) for c in add["values"])
        kind = u["kind"] if u else ("dense" if not mods[0].split(":")[-1].isdigit() else "unrouted")
        z = [0.0] * len(metrics)
        rows.append(
            dict(
                unit=mods[0],
                kind=kind,
                est=u["est"] if u else z,
                direct=u["direct"] if u else z,
                redist=u["redist"] if u else z,
                meas=meas.tolist(),
            )
        )
    out = {"metrics": metrics, "rows": rows, "classes": {}, "flags": []}
    gap = [add["values"][c].get("full") for c in add["values"]]
    if all(gap):
        out["full_gap"] = sum(np.array(g["effect"]) for g in gap).tolist()
    idx = [
        add["values"][c][a]["effect"]
        for c in add["values"]
        for a in add["arms"]
        if add["mods"][a][0].endswith(":indexer")
    ]
    out["indexer_measured"] = idx
    for k, m in enumerate(metrics):
        sel = {
            "pooled": list(rows),
            "iq": [r for r in rows if r["kind"] == "iq"],
            "pruned": [r for r in rows if r["kind"] == "pruned"],
            "dense": [r for r in rows if r["kind"] in ("dense", "head", "embed")],
        }
        for name, rs in sel.items():
            out["classes"][f"{m}/{name}"] = stats(
                [r["est"][k] for r in rs], [r["meas"][k] for r in rs]
            )
        pr = sel["pruned"]
        out["classes"][f"{m}/pruned_direct"] = stats(
            [r["direct"][k] for r in pr], [r["meas"][k] for r in pr]
        )
        out["classes"][f"{m}/pruned_redist"] = stats(
            [r["redist"][k] for r in pr], [r["meas"][k] for r in pr]
        )
    for key, s in out["classes"].items():
        flag = s["spearman"] is None or s["spearman"] < 0.8
        if flag:
            out["flags"].append(key)
        sp = "n/a" if s["spearman"] is None else f"{s['spearman']:.3f}"
        pe = "n/a" if s["pearson"] is None else f"{s['pearson']:.3f}"
        print(f"{key:>22}: n {s['n']:3d} spearman {sp} pearson {pe}{'  FLAG' if flag else ''}")
    print("full-minus-packed gap:", out.get("full_gap"))
    native = json.loads(Path(W0).read_text())
    cand = [
        (k, u)
        for k, u in units.items()
        if u["kind"] in ("iq", "pruned")
        and int(k.split(":")[1]) not in native[int(k.split(":")[0])]
    ]
    for k, m in enumerate(metrics):
        best = sorted(cand, key=lambda t: -abs(t[1]["est"][k]))[:top]
        out[f"top_unprotected_{m}"] = [
            (key, u["kind"], u["est"][k], u["direct"][k], u["redist"][k], u["rows"])
            for key, u in best
        ]
        print(
            f"top unprotected in W0 by |{m}|:",
            ", ".join(f"{key} {u['kind']} {u['est'][k]:+.4f}" for key, u in best[:15]),
        )
    Path(sys.argv[3]).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
