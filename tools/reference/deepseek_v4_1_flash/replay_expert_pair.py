"""Replay S10 band and layer-aware maps on the existing M0 route dumps (CPU only).

Uses each group's actual distinct experts, per-column helper reach, and per-layer bottleneck
under the provisional transfer model. This is a decode-cost comparison, not a GPU benchmark or
an independent workload: the M0 dumps also supply the compiled prior. The generation panel
uses only tokens generated after each prompt. No tensor payload or model session data is read.

    python3 -m tools.reference.deepseek_v4_1_flash.replay_expert_pair \
        --artifact PATH --teacher-dump M0/dumps/teacher --generation-dump M0/dumps/gen
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .expert_pair_placement import (
    CASES,
    EXPERTS,
    LAYERS,
    READ_RATES,
    ROUNDS,
    ROUTES,
    WEIGHTS,
    Oracle,
    decode_bottleneck,
    record_bytes,
)


def group_indices(sequences, columns: int, *, generation_only: bool) -> np.ndarray:
    """Take disjoint contiguous groups without crossing a prompt or sequence boundary."""
    groups = []
    for seq in sequences:
        start = seq["start"] + (seq["n_prompt"] if generation_only else 0)
        end = seq["start"] + seq["n_tokens"]
        groups.append(np.arange(start, end - (end - start) % columns).reshape(-1, columns))
    return np.concatenate(groups)


def replay(root: Path, sizes, cold_link, maps, *, generation_only: bool):
    raw = np.memmap(root / "routes.i16", mode="r", dtype="<i2").reshape(-1, LAYERS, ROUTES)
    meta = json.loads((root / "meta.json").read_text())
    if (meta["n_tokens"], meta["layers"], meta["topk"]) != raw.shape:
        raise ValueError(f"{root}: route shape differs from metadata")
    if raw.min() < 0 or raw.max() >= EXPERTS:
        raise ValueError(f"{root}: route outside the kept expert IDs")
    sequences = [json.loads(line) for line in (root / "sequences.jsonl").read_text().splitlines()]
    if any(
        not 0 <= s["start"] <= s["start"] + s["n_tokens"] <= len(raw)
        or not 0 <= s["n_prompt"] <= s["n_tokens"]
        for s in sequences
    ):
        raise ValueError(f"{root}: sequence outside route dump")
    decode_ms = np.zeros((len(maps), len(ROUNDS)))
    cold_layers = np.zeros_like(decode_ms)
    for r, columns in enumerate(ROUNDS):
        groups = group_indices(sequences, int(columns), generation_only=generation_only)
        if len(groups) == 0:
            raise ValueError(f"{root}: no groups of {columns} columns")
        for layer, stride in enumerate(sizes):
            routes = raw[:, layer][groups]
            order = np.sort(routes.reshape(len(groups), -1), axis=1)
            unique = np.ones(order.shape, dtype=bool)
            unique[:, 1:] = order[:, :-1] != order[:, 1:]
            for i, owner in enumerate(maps):
                side = owner.reshape(LAYERS, EXPERTS)[layer]
                compact = [(side[routes] == remote).any(axis=-1).sum(axis=-1) for remote in (1, 2)]
                reached = [width > 0 for width in compact]
                read_seconds = [
                    np.count_nonzero((side[order] == s) & unique, axis=1) * stride / rate
                    for s, rate in enumerate(READ_RATES)
                ]
                decode_ms[i, r] += (
                    decode_bottleneck(read_seconds, compact, reached, cold_link).mean() * 1e3
                )
                cold_layers[i, r] += reached[1].mean()
    return decode_ms, cold_layers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--teacher-dump", type=Path, required=True)
    parser.add_argument("--generation-dump", type=Path, required=True)
    args = parser.parse_args()
    sizes = record_bytes(args.artifact)
    oracle = Oracle(sizes)
    for budget in ("nominal", "tight"):
        case = CASES[budget]
        placement = oracle.solve(case)
        maps = {"band": placement.band}
        if placement.greedy is not None:
            maps["greedy"] = placement.greedy
        selected = "band" if placement.selected is placement.band else "greedy"
        print(f"{budget}: selects {selected}")
        for panel, path in (("teacher", args.teacher_dump), ("generation", args.generation_dump)):
            times, reach = replay(
                path,
                sizes,
                case.cold_link,
                list(maps.values()),
                generation_only=panel == "generation",
            )
            for name, by_round, cold_reach in zip(maps, times, reach, strict=True):
                print(
                    f"  {panel} {name}: {by_round @ WEIGHTS:.4f} ms weighted; "
                    f"C1/4/8/12 ms={by_round.round(4).tolist()}, "
                    f"cold layers reached={cold_reach.round(2).tolist()}"
                )


if __name__ == "__main__":
    main()
