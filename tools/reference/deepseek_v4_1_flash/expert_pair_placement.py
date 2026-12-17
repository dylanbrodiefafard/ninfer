"""Conformance oracle for S10's ranked IQ pair placement, not a quality benchmark.

Reads the .ninfer record descriptors, checkpoint norm and keep IDs (no expert weights),
then selects the compiled marginal counts used by the Engine.
Enumerates every feasible band cut without the C++ incremental update. Reimplements the
specified suffix heuristic, so a matching digest checks conformance, not its optimality.

    python3 -m tools.reference.deepseek_v4_1_flash.expert_pair_placement --artifact PATH
"""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tools.artifact.container import Artifact, TensorObject
from tools.convert.deepseek_v4_1_flash.checkpoint import artifact_checkpoint

LAYERS = 40
EXPERTS = 192
ROUTES = 6
ROUNDS = np.array([1, 4, 8, 12])
WEIGHTS = np.array([0.62, 0.22, 0.12, 0.04])
READ_RATES = (1.2e12, 0.45e12, 0.45e12)
FAST_LINK = 26e9
COLUMN_BYTES = 16_048
PREFILL_COLUMNS = 4096
MAX_PREFILL_WEIGHT = 2.0
MAX_DECODE_TRADEOFF = 0.01
MIN_REFINEMENT_GAIN = 0.06
RUNTIME = Path(__file__).resolve().parents[3] / "src/targets/deepseek_v4_1_flash/impl/runtime"
KEEP_TENSOR = "text/routed_experts/kept_experts"


@dataclass(frozen=True)
class Case:
    budgets: tuple[int, int, int]
    cold_link: float = 6.5e9


CASES = {
    "nominal": Case((16_800_000_000, 32_800_000_000, 32_800_000_000)),
    "tight": Case((9_500_000_000, 31_000_000_000, 26_000_000_000)),
    "slow": Case((16_800_000_000, 32_800_000_000, 32_800_000_000), cold_link=1e9),
}


def record_bytes(path: Path) -> np.ndarray:
    """Return the encoded byte stride per layer from its gate/up and down descriptors."""
    sizes = []
    with Artifact.open(path) as artifact:
        if (artifact.identity.model_id, artifact.identity.weights_id) != (
            "deepseek-v4.1-flash",
            "gsq-rco-coder",
        ):
            raise ValueError("expected a DeepSeek-V4.1-Flash GSQ-RCO artifact")
        for layer in range(LAYERS):
            size = 0
            for plane in ("gate_up", "down"):
                tensor = artifact.find(f"text/layers/{layer}/routed_experts/{plane}")
                if (
                    not isinstance(tensor, TensorObject)
                    or tensor.layout != "iq-lane-tiles-v1"
                    or tensor.shape[0] != EXPERTS
                    or tensor.bytes % EXPERTS
                ):
                    raise ValueError(f"invalid IQ layer {layer} descriptor: {plane}")
                size += tensor.bytes // EXPERTS
            sizes.append(size)
    return np.array(sizes, dtype=np.int64)


def compiled_counts(path: Path) -> np.ndarray:
    with Artifact.open(path) as artifact:
        if artifact_checkpoint(artifact) == "1017":
            text = (RUNTIME / "expert_route_counts.h").read_text()
        else:
            text = (RUNTIME / "expert_route_counts_1214.h").read_text()
            keep = artifact.find(KEEP_TENSOR)
            if (
                not isinstance(keep, TensorObject)
                or keep.shape != (LAYERS, EXPERTS)
                or keep.format != "I32"
                or keep.layout != "contiguous-le-v1"
            ):
                raise ValueError(f"invalid {KEEP_TENSOR} descriptor")
            ids = text.split("kExpertKeep1214 = {", 1)[1].split("};", 1)[0]
            expected = np.array(re.findall(r"(\d+),", ids), dtype="<i4")
            if artifact.payload(keep) != expected.tobytes():
                return np.ones((LAYERS, EXPERTS), dtype=np.uint64)
    return np.array(re.findall(r"(\d+)ULL", text), dtype=np.uint64).reshape(LAYERS, EXPERTS)


def probabilities(counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float64)
    if counts.shape != (LAYERS, EXPERTS) or not np.all(np.isfinite(counts) & (counts >= 0)):
        raise ValueError("expected nonnegative finite counts for each routed record")
    layer_total = counts.sum(axis=1, keepdims=True)
    uniform = np.full_like(counts, ROUTES / EXPERTS)
    return np.divide(ROUTES * counts, layer_total, out=uniform, where=layer_total != 0).clip(0, 1)


def decode_sides(read_seconds, compact_columns, reached, cold_link, exchange=(30e-6, 30e-6)):
    """Busy seconds of one layer, with the primary link carrying both envelopes."""
    primary = read_seconds[0] + 0.68e-3 / LAYERS + sum(compact_columns) * COLUMN_BYTES / FAST_LINK
    hot = read_seconds[1] + exchange[0] * reached[0] + compact_columns[0] * COLUMN_BYTES / FAST_LINK
    cold = (
        read_seconds[2] + exchange[1] * reached[1] + compact_columns[1] * COLUMN_BYTES / cold_link
    )
    return primary, hot, cold


def decode_bottleneck(read_seconds, compact_columns, reached, cold_link):
    primary, hot, cold = decode_sides(read_seconds, compact_columns, reached, cold_link)
    return np.maximum(np.maximum(primary, hot), cold)


@dataclass(frozen=True)
class Cut:
    prefix: int
    hot_end: int
    remote_end: int
    decode: float
    prefill: float


@dataclass(frozen=True)
class Placement:
    band: np.ndarray
    greedy: np.ndarray | None
    selected: np.ndarray
    prefill_weight: float
    fastest_decode: float
    band_costs: tuple[float, float]
    greedy_costs: tuple[float, float] | None


class Oracle:
    def __init__(self, sizes: np.ndarray, counts: np.ndarray):
        q = probabilities(counts)
        hits = np.array([[1 - math.pow(1 - p, int(t)) for t in ROUNDS] for p in q.ravel()])
        rank_weight = (hits * WEIGHTS).sum(axis=1)
        self.order = np.argsort(-rank_weight, kind="stable")
        self.sizes = sizes
        self.bytes = np.r_[0, np.cumsum(sizes[self.order // EXPERTS])]
        self.indices = [np.flatnonzero(self.order // EXPERTS == layer) for layer in range(LAYERS)]
        local_rank = self.order[np.stack(self.indices)]
        q = q.ravel()[local_rank]
        self.reads = np.pad(np.cumsum(hits[local_rank], axis=1), ((0, 0), (1, 0), (0, 0)))
        # Certain records are omitted from the product and counted separately, so a bank that
        # excludes them cannot divide by zero when it takes a ratio of prefix products.
        self.miss = np.pad(
            np.cumprod(np.where(q == 1, 1.0, 1 - q), axis=1), ((0, 0), (1, 0)), constant_values=1
        )
        self.certain = np.pad(np.cumsum(q == 1, axis=1), ((0, 0), (1, 0)))

    def layer_costs(self, layer, prefix, cuts, end, cold_link):
        stride = self.sizes[layer]
        seen = self.certain[layer]
        miss = self.miss[layer]
        hot_miss = np.where(seen[cuts] > seen[prefix], 0, miss[cuts] / miss[prefix])[:, None]
        cold_miss = np.where(seen[end] > seen[cuts], 0, miss[end] / miss[cuts])[:, None]
        reads = self.reads[layer]
        read_seconds = [
            (reads[prefix] + (reads[-1] - reads[end])) * stride / READ_RATES[0],
            (reads[cuts] - reads[prefix]) * stride / READ_RATES[1],
            (reads[end] - reads[cuts]) * stride / READ_RATES[2],
        ]
        compact = [(1 - miss) * ROUNDS for miss in (hot_miss, cold_miss)]
        reached = [1 - miss**ROUNDS for miss in (hot_miss, cold_miss)]
        decode = (decode_bottleneck(read_seconds, compact, reached, cold_link) * WEIGHTS).sum(
            axis=1
        )
        hot = cuts - prefix
        cold = end - cuts
        prefill = np.maximum.reduce(
            [
                (EXPERTS - (end - prefix)) * stride / (PREFILL_COLUMNS * READ_RATES[0])
                + ((hot > 0).astype(int) + (cold > 0)) * COLUMN_BYTES / FAST_LINK,
                hot * stride / (PREFILL_COLUMNS * READ_RATES[1])
                + (hot > 0) * COLUMN_BYTES / FAST_LINK,
                cold * stride / (PREFILL_COLUMNS * READ_RATES[2])
                + (cold > 0) * COLUMN_BYTES / cold_link,
            ]
        )
        return np.column_stack((decode, prefill))

    def ranked_bands(self, case):
        primary_budget, hot_budget, cold_budget = case.budgets
        limit = min(len(self.order) - 1, np.searchsorted(self.bytes, primary_budget, side="right"))
        for prefix in range(limit):
            end = max(
                prefix + 2,
                np.searchsorted(self.bytes, self.bytes[-1] - (primary_budget - self.bytes[prefix])),
            )
            cuts = np.arange(prefix + 1, end)
            cuts = cuts[
                (self.bytes[cuts] - self.bytes[prefix] <= hot_budget)
                & (self.bytes[end] - self.bytes[cuts] <= cold_budget)
            ]
            if len(cuts) == 0:
                continue
            total = np.zeros((len(cuts), 2))
            for layer, ids in enumerate(self.indices):
                lo, hi = np.searchsorted(ids, [prefix, end])
                mids = np.searchsorted(ids, cuts)
                table = self.layer_costs(layer, lo, np.arange(lo, hi + 1), hi, case.cold_link)
                total += table[mids - lo]
            yield prefix, cuts, end, total

    def best_band(self, batches, prefill_weight):
        best = None
        best_score = math.inf
        for prefix, cuts, end, totals in batches:
            score = totals[:, 0] + prefill_weight * totals[:, 1]
            i = len(cuts) - 1 - score[::-1].argmin()
            if score[i] <= best_score:
                best = Cut(prefix, cuts[i], end, *totals[i])
                best_score = score[i]
        if best is None:
            raise ValueError("no feasible ranked split with two nonempty banks")
        return best

    def solve(self, case: Case) -> Placement:
        batches = list(self.ranked_bands(case))
        fastest = self.best_band(batches, 0)
        weight = min(MAX_PREFILL_WEIGHT, MAX_DECODE_TRADEOFF * fastest.decode / fastest.prefill)
        band = self.best_band(batches, weight)
        band_map = np.zeros(len(self.order), dtype=np.uint8)
        band_map[self.order[band.prefix : band.hot_end]] = 1
        band_map[self.order[band.hot_end : band.remote_end]] = 2
        greedy, costs = self.greedy_suffixes(case, band, weight)
        use_greedy = (
            costs is not None
            and costs[0] <= (1 - MIN_REFINEMENT_GAIN) * band.decode
            and costs[0] + weight * costs[1] < band.decode + weight * band.prefill
        )
        selected = greedy if use_greedy else band_map
        decode = costs[0] if use_greedy else band.decode
        assert decode <= (1 + MAX_DECODE_TRADEOFF) * fastest.decode
        return Placement(
            band_map, greedy, selected, weight, fastest.decode, (band.decode, band.prefill), costs
        )

    def greedy_suffixes(self, case, band, weight):
        _, hot_budget, cold_budget = case.budgets
        remote = self.bytes[band.remote_end] - self.bytes[band.prefix]
        intervals = [np.searchsorted(ids, [band.prefix, band.remote_end]) for ids in self.indices]
        tables = [
            self.layer_costs(layer, lo, np.arange(hi, lo - 1, -1), hi, case.cold_link)
            for layer, (lo, hi) in enumerate(intervals)
        ]
        scores = [table[:, 0] + weight * table[:, 1] for table in tables]
        current = np.zeros(LAYERS, dtype=np.int32)
        cold_bytes = 0
        while True:
            best_slope = math.inf
            step = None
            remaining = min(cold_budget - cold_bytes, remote - cold_bytes - 1)
            for layer, values in enumerate(scores):
                n = current[layer]
                add = np.arange(n + 1, min(len(values), n + remaining // self.sizes[layer] + 1))
                if len(add) == 0:
                    continue
                byte_delta = (add - n) * self.sizes[layer]
                slope = (values[add] - values[n]) / byte_delta
                i = slope.argmin()
                if slope[i] < best_slope:
                    best_slope = slope[i]
                    step = layer, add[i], byte_delta[i]
            if step is None or (
                cold_bytes and remote - cold_bytes <= hot_budget and best_slope >= 0
            ):
                break
            layer, n, byte_delta = step
            current[layer] = n
            cold_bytes += byte_delta
        if not cold_bytes or remote - cold_bytes > hot_budget:
            return None, None
        costs = np.stack([table[n] for table, n in zip(tables, current, strict=True)]).sum(axis=0)
        owner = np.zeros(len(self.order), dtype=np.uint8)
        owner[self.order[band.prefix : band.remote_end]] = 1
        for ids, (_, hi), n in zip(self.indices, intervals, current, strict=True):
            owner[self.order[ids[hi - n : hi]]] = 2
        return owner, tuple(costs)


def tier_digest(owner: np.ndarray) -> str:
    digest = 0xCBF29CE484222325
    for tier in owner.flat:
        digest = ((digest ^ int(tier)) * 0x100000001B3) % (1 << 64)
    return f"{digest:016x}"


def describe(owners, sizes):
    by_layer = owners.reshape(LAYERS, EXPERTS)
    return [int(((by_layer == side).sum(axis=1) * sizes).sum()) for side in range(3)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--case", choices=CASES, action="append", help="defaults to all cases")
    args = parser.parse_args()
    sizes = record_bytes(args.artifact)
    oracle = Oracle(sizes, compiled_counts(args.artifact))
    print(f"{LAYERS * EXPERTS:,} routed records, {EXPERTS * sizes.sum():,} bytes")
    for name in args.case or CASES:
        placement = oracle.solve(CASES[name])
        for kind in ("band", "greedy", "selected"):
            owner = getattr(placement, kind)
            if owner is not None:
                print(f"{name} {kind}: {describe(owner, sizes)}, digest={tier_digest(owner)}")
        print(
            f"  prefill weight={placement.prefill_weight:.4f}, "
            f"fastest band decode={placement.fastest_decode * 1e3:.4f} ms, "
            f"band decode={placement.band_costs[0] * 1e3:.4f} ms"
        )
        if placement.greedy_costs is not None:
            print(f"  greedy decode={placement.greedy_costs[0] * 1e3:.4f} ms")


if __name__ == "__main__":
    main()
