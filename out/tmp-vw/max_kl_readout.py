"""Read report-only absolute KL for a 4a attempt, without consulting its verdict."""

import argparse
import json
import math
from contextlib import suppress
from pathlib import Path

ARMS = ("cal1", "candidate")
VIEWS = ("work", "decomp")


def summarize(pair_metrics, family_ids, families, counts):
    """Reduce full-to-arm KL over equal-weight families and agreement over tokens."""
    import numpy as np
    from tools.reference.deepseek_v4_1_flash.measure_sensitivity import paired_reduction

    units = np.arange(len(counts))
    zeros = np.zeros(len(counts))
    by_family = {}
    report = dict(rows=len(pair_metrics), families=len(counts), family_mean_kl_nats=by_family)
    cal1_kl, cal1_agree, candidate_kl, candidate_agree = pair_metrics.astype(np.float64).T
    for arm, kl, agree in (
        ("cal1", cal1_kl, cal1_agree),
        ("candidate", candidate_kl, candidate_agree),
    ):
        means = np.bincount(families, weights=kl) / counts
        # The reference reducer seeds the same whole-family draws as the paired gain.
        mean, ci, _ = paired_reduction(means, zeros, units, len(counts))
        report[arm] = dict(
            mean_kl_nats=mean,
            paired_family_ci95_nats=ci.tolist(),
            mean_top1_agreement=float(agree.mean()),
        )
        by_family[arm] = dict(zip(map(str, family_ids), means.tolist(), strict=True))
    return report


def write_absolute_kl(work, view, pair_metrics, family_ids, families, counts):
    """Publish a diagnostic separately from the paired gain; errors are report-only."""
    try:
        from max_leak import replace_seal

        report = summarize(pair_metrics, family_ids, families, counts)
        replace_seal(work / f"kl-absolute-{view}.json", report)
    except Exception:
        with suppress(OSError):
            print(f"{view}: absolute KL unavailable", flush=True)


def read_absolute_kl(work, view):
    """Return a complete panel or an unavailable status, never a partial measurement."""

    def finite(value):
        return type(value) in (int, float) and math.isfinite(value)

    try:
        report = json.loads((work / f"kl-absolute-{view}.json").read_bytes())
        rows, n_families = report["rows"], report["families"]
        if type(rows) is not int or type(n_families) is not int or not 2 <= n_families <= rows:
            return {"status": "unavailable"}
        by_family = report["family_mean_kl_nats"]
        for arm in ARMS:
            summary, families = report[arm], by_family[arm]
            ci = summary["paired_family_ci95_nats"]
            if not (
                finite(summary["mean_kl_nats"])
                and finite(summary["mean_top1_agreement"])
                and isinstance(ci, list)
                and len(ci) == 2
                and all(map(finite, ci))
                and isinstance(families, dict)
                and len(families) == n_families
                and all(map(finite, families.values()))
            ):
                return {"status": "unavailable"}
        if by_family["cal1"].keys() == by_family["candidate"].keys():
            return dict(report, status="available")
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        pass
    return {"status": "unavailable"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="4a attempt directory")
    args = parser.parse_args()
    print(json.dumps({view: read_absolute_kl(args.work, view) for view in VIEWS}, indent=2))
