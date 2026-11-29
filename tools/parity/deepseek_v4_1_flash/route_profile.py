"""Routed-expert skew of NInfer's own DeepSeek-V4.1-Flash traffic (plans/deepseek-v4.1-flash.md 8.1).

Reads the parity driver's route files (`*.routes.npy`, int16 [T, 40, 6]) and reports, per budget
of device expert bytes, the share of their lookups that a placement of that many bytes serves:
trained on the M0 llama.cpp route dumps (`--dump`, as `tools/convert/deepseek_v4_1_flash/
route_counts.py` reads them, the placement the Program compiles), in hindsight on the NInfer
traffic itself, and uniform. A placement admits records by lookup count per record byte, as
`plan_expert_placement` does. With `--reference`, it also reports the per-layer agreement of the
NInfer routes of teacher-forced panels with the reference forward's routes (`route_ids`
[40, T, 6] of the `.npz`), as the fraction of route sets that are equal.

    python3 -m tools.parity.deepseek_v4_1_flash.route_profile --dump M0/teacher --dump M0/gen \
        --routes OUT/*.gen.routes.npy [--reference REF/p3_0.exact.npz OUT/p3_0.prefill4096.routes.npy]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.convert.deepseek_v4_1_flash.route_counts import EXPERTS, LAYERS, read_dump

# Record bytes per layer (ninfer/ops/iq_expert_record.h, the codec table of
# docs/maintainer/deepseek-v4.1-flash-artifact.md Section 6).
PAIR_BYTES = {
    ("IQ1_M", "IQ1_M"): 7_741_440,
    ("IQ1_M", "IQ2_XXS"): 8_202_240,
    ("IQ2_XXS", "IQ1_M"): 8_663_040,
    ("IQ2_XXS", "IQ2_XXS"): 9_123_840,
    ("IQ2_XS", "IQ1_M"): 9_400_320,
    ("IQ2_XXS", "IQ2_XS"): 9_492_480,
    ("IQ2_XS", "IQ2_XXS"): 9_861_120,
    ("IQ2_XS", "IQ2_XS"): 10_229_760,
}
LAYER_PAIRS = {
    **dict.fromkeys((7, 8), ("IQ1_M", "IQ2_XXS")),
    **dict.fromkeys((11, 12, 15, 24, 29, 31, 32, 36, 37), ("IQ2_XXS", "IQ1_M")),
    **dict.fromkeys((10, 18, 22, 25, 28), ("IQ2_XXS", "IQ2_XXS")),
    **dict.fromkeys((17, 19, 27, 34, 35), ("IQ2_XS", "IQ1_M")),
    **dict.fromkeys((23, 26, 33), ("IQ2_XXS", "IQ2_XS")),
    38: ("IQ2_XS", "IQ2_XXS"),
    39: ("IQ2_XS", "IQ2_XS"),
}
RECORD_BYTES = np.array(
    [PAIR_BYTES[LAYER_PAIRS.get(layer, ("IQ1_M", "IQ1_M"))] for layer in range(LAYERS)],
    dtype=np.float64,
)


def counts_of(routes: np.ndarray) -> np.ndarray:
    counts = np.zeros((LAYERS, EXPERTS), dtype=np.int64)
    for layer in range(LAYERS):
        counts[layer] = np.bincount(routes[:, layer].reshape(-1), minlength=EXPERTS)
    return counts


def placement(counts: np.ndarray, budget: float) -> np.ndarray:
    """Device set of a greedy placement by count per byte (ties: lower layer, lower expert)."""
    value = counts / RECORD_BYTES[:, None]
    order = np.lexsort((np.arange(LAYERS * EXPERTS), -value.reshape(-1)))
    device = np.zeros(LAYERS * EXPERTS, dtype=bool)
    used = 0.0
    sizes = np.repeat(RECORD_BYTES, EXPERTS)
    for record in order:
        if used + sizes[record] <= budget:
            device[record] = True
            used += sizes[record]
    return device.reshape(LAYERS, EXPERTS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dump", type=Path, action="append", required=True)
    parser.add_argument("--routes", type=Path, nargs="+", required=True)
    parser.add_argument("--budgets-gb", type=float, nargs="+", default=[16.8, 24.7])
    parser.add_argument("--reference", nargs=2, action="append", type=Path, default=[])
    args = parser.parse_args()

    m0 = sum(read_dump(d)[0].astype(np.int64) for d in args.dump)
    routes = np.concatenate([np.load(p) for p in args.routes]).astype(np.int64)
    traffic = counts_of(routes)
    total = traffic.sum()
    out = {"tokens": int(routes.shape[0]), "budgets": []}
    for gb in args.budgets_gb:
        budget = gb * 1e9
        trained = placement(m0, budget)
        hindsight = placement(traffic, budget)
        out["budgets"].append(
            {
                "device_gb": gb,
                "share_m0_trained": float(traffic[trained].sum() / total),
                "share_hindsight": float(traffic[hindsight].sum() / total),
                "share_uniform": float(budget / (RECORD_BYTES.sum() * EXPERTS)),
                "m0_trained_records": int(trained.sum()),
            }
        )
    agreement = []
    for reference, engine in args.reference:
        ref = np.load(reference)["route_ids"].astype(np.int64)  # [40, T, 6]
        eng = np.load(engine).astype(np.int64)  # [T, 40, 6]
        ref_sets = np.sort(np.swapaxes(ref, 0, 1), axis=-1)
        agreement.append(np.all(ref_sets == np.sort(eng, axis=-1), axis=-1).mean(axis=0))
    if agreement:
        per_layer = np.mean(agreement, axis=0)
        out["route_set_agreement"] = {
            "mean": float(per_layer.mean()),
            "min_layer": int(per_layer.argmin()),
            "min": float(per_layer.min()),
        }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
