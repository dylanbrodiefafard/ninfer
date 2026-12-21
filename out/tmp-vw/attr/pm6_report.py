"""Summarize completed PM6 pairs, retaining separate context-level evidence."""

import os

import numpy as np
from pm6_plan import (
    ARMS,
    BASE,
    DROPS,
    KL,
    ORDER,
    RAISES,
    completed,
    panel_input,
    publish,
    weights_binding,
)


def means(terms):
    return np.asarray(terms).mean(axis=0).tolist()


def contrast(values):
    def effect(after, before, key):
        m = values[key]["terms"]
        a, b, full = (np.asarray(m[k]) for k in (after, before, "full"))
        return {
            "signed_shift": means(a - b),
            "absolute_gap_reduction": means(abs(b - full) - abs(a - full)),
        }

    out = {}
    for name, after, before in (
        ("b_vs_cal1", "b", "cal1"),
        ("combined", "b", "w0"),
        ("raises_on_w0", "raises", "w0"),
        ("drops_after_raises", "b", "raises"),
    ):
        parts = {key: effect(after, before, key) for key in ("loop", "control")}
        parts["loop_minus_control"] = {
            k: (np.asarray(parts["loop"][k]) - parts["control"][k]).tolist() for k in parts["loop"]
        }
        out[name] = parts
    return out


def diagnostic(values):
    layers, next_records, changed_records = [], [], []
    groups = zip(values["loop"]["layers"], values["control"]["layers"], strict=True)
    for occurrence, control in groups:
        layer = occurrence["layer"]
        arms = {}
        for arm in ARMS[1:]:
            a, b = (v["arms"][arm] for v in (occurrence, control))
            keys = ("residual_rel_rms", "premix_rel_rms", "missed_route_mass")
            arms[arm] = {k: {"loop": a[k], "control": b[k], "delta": a[k] - b[k]} for k in keys}
            if arm == "b":
                for expert, record in a["records"].items():
                    miss, c_miss = (
                        record.get("miss", 0),
                        b["records"].get(expert, {}).get("miss", 0),
                    )
                    if miss > c_miss and record["kind"] == "pruned":
                        next_records.append((layer, int(expert), miss - c_miss, miss, c_miss))
        layers.append({"layer": layer, "arms": arms})
        for ids, kind in ((RAISES, "raise"), (DROPS, "drop")):
            for record_layer, e in sorted(ids):
                if record_layer != layer:
                    continue
                changed_records.append(
                    {
                        "layer": layer,
                        "expert": e,
                        "kind": kind,
                        **{
                            cohort: {
                                k: arm["records"].get(str(e), {}) for k, arm in v["arms"].items()
                            }
                            for cohort, v in (("loop", occurrence), ("control", control))
                        },
                    }
                )
    return {
        "layers": layers,
        "layer_rank_by_b_excess_over_cal1": [
            r["layer"]
            for r in sorted(
                layers,
                key=lambda r: (
                    r["arms"]["cal1"]["residual_rel_rms"]["delta"]
                    - r["arms"]["b"]["residual_rel_rms"]["delta"]
                ),
            )
        ],
        "top_b_pruned_by_excess_missed_full_mass": sorted(
            next_records, key=lambda r: (-r[2], r[:2])
        )[:25],
        "changed_records": changed_records,
    }


def summarize(result):
    values = result["values"]
    gaps = {
        key: {arm: np.asarray(m["terms"][arm]) - m["terms"]["full"] for arm in ARMS[1:]}
        for key, m in values.items()
    }
    return {
        "seconds": result["seconds"],
        "metrics": result["metrics"],
        "full_relative_logp": {
            key: {arm: means(delta) for arm, delta in arms.items()} for key, arms in gaps.items()
        },
        "full_relative_mean_absolute_logp_gap_nats": {
            key: {arm: means(abs(delta)) for arm, delta in arms.items()}
            for key, arms in gaps.items()
        },
        KL: {key: {arm: means(m[KL][arm]) for arm in ARMS} for key, m in values.items()},
        "interventions": contrast(values),
        **diagnostic(values),
    }


def main():
    os.umask(0o077)
    weights = weights_binding()
    results = {}
    for name, _ in ORDER:
        directory = BASE / name
        try:
            panel, _ = panel_input(directory)
        except (FileNotFoundError, ValueError, TypeError, KeyError):
            print(f"{name}: no valid prepared panel")
            continue
        result = completed(directory, {"panel": panel, "weights": weights})
        if result is not None:
            results[directory.name] = summarize(result)
    # Empty is authoritative too: an old summary must not describe invalid/stale results.
    publish(BASE / "summary.json", results)
    print("summarized " + (", ".join(results) or "no completed PM6 chunks"))


if __name__ == "__main__":
    main()
