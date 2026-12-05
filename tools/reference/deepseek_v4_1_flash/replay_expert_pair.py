"""CPU comparison of S10 placement and mirrors on sequence-held-out route sets.

The byte-exact S10 placement oracle reads only the .ninfer directory. Replay uses actual route
sets within synthetic contiguous rounds, not measured concurrent batches or elapsed GPU time.

    python3 -m tools.reference.deepseek_v4_1_flash.replay_expert_pair \
        --artifact PATH --teacher-dump M0/dumps/teacher --generation-dump M0/dumps/gen \
        --gap-generation S7C/gap/gen-h --out report.json
"""

from __future__ import annotations

import argparse
import heapq
import json
from pathlib import Path

import numpy as np

from .expert_pair_placement import (
    CASES,
    COLUMN_BYTES,
    EXPERTS,
    FAST_LINK,
    LAYERS,
    READ_RATES,
    ROUNDS,
    ROUTES,
    WEIGHTS,
    Case,
    Oracle,
    decode_sides,
    describe,
    record_bytes,
)

P, HOT, COLD = range(3)
CAP_ROUNDS = 1024
MIN_ROUNDS = 256
PAGE_TOKENS = 64
PAGE_BYTES = 56_960
EXTENT_PAGES = 2048
KV_TOKENS = 3_000_000
KV_PAGES = KV_TOKENS // PAGE_TOKENS
NOMINAL_KV_PAGES = (12 * 131_072) // PAGE_TOKENS


def read_dump(root: Path, *, suffix: bool) -> list[np.ndarray]:
    raw = np.memmap(root / "routes.i16", mode="r", dtype="<i2").reshape(-1, LAYERS, ROUTES)
    meta = json.loads((root / "meta.json").read_text())
    if (meta["n_tokens"], meta["layers"], meta["topk"]) != raw.shape:
        raise ValueError(f"{root}: route shape differs from metadata")
    sequences = [json.loads(line) for line in (root / "sequences.jsonl").read_text().splitlines()]
    cursor = 0
    for seq in sequences:
        if seq["start"] != cursor or not 0 <= seq["n_prompt"] <= seq["n_tokens"]:
            raise ValueError(f"{root}: invalid sequence partition")
        cursor += seq["n_tokens"]
    if cursor != len(raw):
        raise ValueError(f"{root}: sequence partition does not cover the route dump")
    return [
        checked_routes(
            raw[seq["start"] + (seq["n_prompt"] if suffix else 0) : seq["start"] + seq["n_tokens"]]
        )
        for seq in sequences
    ]


def checked_routes(raw: np.ndarray) -> np.ndarray:
    if (
        raw.ndim != 3
        or raw.shape[1:] != (LAYERS, ROUTES)
        or not np.issubdtype(raw.dtype, np.integer)
        or len(raw) == 0
        or raw.min() < 0
        or raw.max() >= EXPERTS
        or np.any(np.diff(np.sort(raw, axis=-1), axis=-1) == 0)
    ):
        raise ValueError("expected nonempty [tokens, layer, distinct top-6 experts] routes")
    return raw


def counts(sequences: list[np.ndarray]) -> np.ndarray:
    return np.array(
        [
            sum(np.bincount(seq[:, layer].ravel(), minlength=EXPERTS) for seq in sequences)
            for layer in range(LAYERS)
        ]
    )


def groups(sequences: list[np.ndarray], width: int) -> np.ndarray:
    # Disjoint positions in sequence order. If there are fewer sequences than columns, visit
    # each available lane once before repeating a lane within the same round (a width proxy).
    if width == 1:
        grouped = np.concatenate(sequences)[:, None]
    else:
        lanes = min(width, len(sequences))
        available = [(-len(seq), i) for i, seq in enumerate(sequences)]
        heapq.heapify(available)
        rounds = []
        while len(available) >= lanes:
            batch = []
            for start in range(0, width, lanes):
                step = min(lanes, width - start)
                if len(available) < step:
                    break
                picked = [heapq.heappop(available) for _ in range(step)]
                for remaining, i in picked:
                    batch.append(sequences[i][remaining])
                    if remaining < -1:
                        heapq.heappush(available, (remaining + 1, i))
            if len(batch) == width:
                rounds.append(batch)
        grouped = np.asarray(rounds)

    if len(grouped) == 0:
        raise ValueError(f"no width-{width} rounds")
    if len(grouped) > CAP_ROUNDS:
        grouped = grouped[np.arange(CAP_ROUNDS, dtype=np.int64) * len(grouped) // CAP_ROUNDS]
    return grouped


def ranked_prefix(order: np.ndarray, sizes: np.ndarray, budget: int) -> np.ndarray:
    end = np.searchsorted(np.cumsum(sizes[order // EXPERTS]), budget, side="right")
    return order[:end]


def flex_records(order: np.ndarray, sizes: np.ndarray, extents: int) -> np.ndarray:
    remaining = np.full(extents, EXTENT_PAGES * PAGE_BYTES, dtype=np.int64)
    chosen = []
    for rid in order:
        size = sizes[rid // EXPERTS]
        fits = np.flatnonzero(remaining >= size)
        if fits.size:
            remaining[fits[0]] -= size
            chosen.append(rid)
    return np.array(chosen, dtype=np.int64)


def payload(sizes: np.ndarray, records: np.ndarray) -> int:
    return int(sizes[records // EXPERTS].sum())


def side_times(distinct, columns, size, cold_link, exchange=(30e-6, 30e-6)):
    return np.stack(
        decode_sides(
            [distinct[..., i] * (size / READ_RATES[i]) for i in (P, HOT, COLD)],
            [columns[..., i] for i in (HOT, COLD)],
            [distinct[..., i] > 0 for i in (HOT, COLD)],
            cold_link,
            exchange,
        ),
        axis=-1,
    )


def interleaved_mirrors(owner, order, sizes, budgets):
    """Keep the S10 P tier and interleave the remote tier by rank and occupied bytes."""
    durable = owner.copy()
    used = [0, 0, 0]
    for code in order[owner[order] != P]:
        size = sizes[code // EXPERTS]
        candidates = [side for side in (HOT, COLD) if used[side] + size <= budgets[side]]
        if not candidates:
            raise ValueError("interleaved placement does not fit both banks")
        side = min(candidates, key=lambda side: used[side])
        used[side] += size
        durable[code] = side
    alternate = durable.copy()
    for src, dst in ((HOT, COLD), (COLD, HOT)):
        mirrored = ranked_prefix(order[durable[order] == src], sizes, budgets[dst] - used[dst])
        alternate[mirrored] = dst
    return durable, alternate


class LayerRoutes:
    def __init__(self, routes, size, cold_link):
        self.routes = routes
        self.size = size
        self.cold_link = cold_link
        self.rows = np.arange(len(routes))
        self.sorted = np.sort(routes.reshape(len(routes), -1), axis=1)
        self.first = np.column_stack((np.ones(len(routes), dtype=bool), np.diff(self.sorted) != 0))

    def features(self, owner):
        distinct = np.stack(
            [(self.first & (owner[self.sorted] == side)).sum(axis=1) for side in (P, HOT, COLD)],
            axis=1,
        )
        col_routes = np.stack(
            [(owner[self.routes] == side).sum(axis=-1) for side in (P, HOT, COLD)], axis=2
        )
        return distinct, col_routes

    def static(self, owner):
        distinct, col_routes = self.features(owner)
        return side_times(distinct, (col_routes != 0).sum(axis=1), self.size, self.cold_link)

    def water_fill(self, owner, alternate, *, perturbed=False):
        """Starting at each durable owner, greedily flip the best improving active record.

        All columns using a record follow the same decision. Candidates are ordered by expert
        ID, the tie break. Stop at the first local optimum; this is not an exhaustive optimizer.
        """
        candidates = np.flatnonzero((alternate != owner) & np.isin(np.arange(EXPERTS), self.routes))
        distinct, col_routes = self.features(owner)
        columns = (col_routes != 0).sum(axis=1)
        decision_link = self.cold_link / 1.5 if perturbed else self.cold_link
        exchange = (37.5e-6, 45e-6) if perturbed else (30e-6, 30e-6)
        current = side_times(distinct, columns, self.size, decision_link, exchange)
        if candidates.size == 0:
            return self.static(owner)
        uses = (self.routes[..., None] == candidates).any(axis=2)
        eligible = uses.any(axis=1)
        src = owner[candidates]
        dst = alternate[candidates]
        side = np.arange(3)
        delta = (dst[:, None] == side).astype(int) - (src[:, None] == side)
        while True:
            ds = distinct[:, None, :] + delta[None, :, :]
            removed = (uses & (col_routes[:, :, src] == 1)).sum(axis=1)
            added = (uses & (col_routes[:, :, dst] == 0)).sum(axis=1)
            cs = (
                columns[:, None, :]
                - removed[..., None] * (src[:, None] == side)
                + added[..., None] * (dst[:, None] == side)
            )
            trial = side_times(ds, cs, self.size, decision_link, exchange)
            score = np.where(eligible, trial.max(axis=2), np.inf)
            choice = np.argmin(score, axis=1)
            rows = self.rows[score[self.rows, choice] < current.max(axis=1) - 1e-12]
            if not rows.size:
                return side_times(distinct, columns, self.size, self.cold_link)
            selected = choice[rows]
            distinct[rows] = ds[rows, selected]
            columns[rows] = cs[rows, selected]
            current[rows] = trial[rows, selected]
            takes = uses[rows, :, selected]
            col_routes[rows, :, src[selected]] -= takes
            col_routes[rows, :, dst[selected]] += takes
            eligible[rows, selected] = False

    def prefix(self, owner, alternate):
        """H2→H1 equal-stride prefix; rank once, then score every prefix's exact reach.

        A column reaches H1 at its first moved record and stops reaching H2 only when its
        last H2 record moves. Rank using the initial single-record wire delta, not a series
        of recomputed deltas as in water-fill. Smallest k wins ties.
        """
        candidates = np.flatnonzero((owner != alternate) & np.isin(np.arange(EXPERTS), self.routes))
        if not candidates.size:
            return self.static(owner)
        if np.any((owner[candidates] != COLD) | (alternate[candidates] != HOT)):
            raise ValueError("the prefix arm only balances H2-owned H1 mirrors")
        distinct, col_routes = self.features(owner)
        uses = (self.routes[..., None] == candidates).any(axis=2)
        added = col_routes[:, :, HOT] == 0
        h2_routes = col_routes[:, :, COLD]
        removed = h2_routes > 0
        delta = (uses & added[..., None]).sum(axis=1) * (COLUMN_BYTES / FAST_LINK) - (
            uses & (h2_routes == 1)[..., None]
        ).sum(axis=1) * (COLUMN_BYTES / self.cold_link)
        active = uses.any(axis=1)
        order = np.argsort(np.where(active, delta, np.inf), axis=1, kind="stable")
        rank = np.argsort(order, axis=1) + 1
        first_move = np.min(np.where(uses, rank[:, None, :], len(candidates) + 1), axis=2)
        last_move = np.max(np.where(uses, rank[:, None, :], 0), axis=2)
        k = np.arange(len(candidates) + 1)
        gained = ((first_move[:, :, None] <= k) & added[..., None]).sum(axis=1)
        lost = (
            (last_move[:, :, None] <= k) & (removed & (uses.sum(axis=2) == h2_routes))[..., None]
        ).sum(axis=1)
        columns = np.broadcast_to(
            (col_routes != 0).sum(axis=1)[:, None, :], (*gained.shape, 3)
        ).copy()
        columns[:, :, HOT] += gained
        columns[:, :, COLD] -= lost
        distinct = distinct[:, None, :] + k[None, :, None] * np.array([0, 1, -1])
        times = side_times(distinct, columns, self.size, self.cold_link)
        score = np.where(k <= active.sum(axis=1)[:, None], times.max(axis=2), np.inf)
        return times[self.rows, score.argmin(axis=1)]

    def lower_bound(self):
        """Clairvoyant relaxation: any record may run anywhere, no persistence or VRAM limits.

        For h distinct helper records at least ceil(h/6) columns must reach that helper. Relax
        co-routing to that minimum. Enumerate all integral distinct-record counts by side.
        """
        totals = self.first.sum(axis=1)
        lut = np.zeros(totals.max() + 1)
        for n in np.unique(totals):
            hot, cold = np.tril_indices(n + 1)
            hot -= cold
            distinct = np.stack((n - hot - cold, hot, cold), axis=1)
            min_columns = (distinct + ROUTES - 1) // ROUTES
            lut[n] = side_times(distinct, min_columns, self.size, self.cold_link).max(axis=1).min()
        return lut[totals]


def rank_threshold(owner, ranked_mirrors, training_layers):
    """Choose a cutoff per layer and shape with equal weight per training domain."""

    def cost(assignment):
        return sum(layer.static(assignment).max(axis=1).mean() for layer in training_layers)

    trial = owner.copy()
    best, cutoff = cost(trial), 0
    for index, expert in enumerate(ranked_mirrors, start=1):
        trial[expert] = HOT
        score = cost(trial)
        if score < best:
            best, cutoff = score, index
    chosen = owner.copy()
    chosen[ranked_mirrors[:cutoff]] = HOT
    return chosen


def replay(panels, training_domains, sizes, case, owner, blended, mirrored, flex, symmetric):
    symmetric_owner, symmetric_alt = (m.reshape(LAYERS, EXPERTS) for m in symmetric)
    owner = owner.reshape(LAYERS, EXPERTS)
    blended = blended.reshape(LAYERS, EXPERTS)
    cold_mirror = owner.copy()
    cold_mirror.flat[mirrored] = HOT
    alts = {}
    for occupancy, records in flex.items():
        alt = cold_mirror.copy()
        alt.flat[records] = P
        alts[occupancy] = alt
    report = {name: {} for name in panels}
    for width in map(int, ROUNDS):
        training = [groups(domain, width) for domain in training_domains]
        threshold = np.array(
            [
                rank_threshold(
                    owner[layer],
                    mirrored[mirrored // EXPERTS == layer] % EXPERTS,
                    [LayerRoutes(g[:, :, layer], sizes[layer], case.cold_link) for g in training],
                )
                for layer in range(LAYERS)
            ]
        )
        for name, sequences in panels.items():
            batch = groups(sequences, width)
            bound = 0.0
            time: dict[str, float] = {}
            critical: dict[str, np.ndarray] = {}
            for index, size in enumerate(sizes):
                layer = LayerRoutes(batch[:, :, index], size, case.cold_link)
                lower = layer.lower_bound()
                bound += lower.mean()
                scores = {
                    "s10_band": layer.static(owner[index]),
                    # Same effective map as moving this rank prefix into H1 permanently.
                    "h1_full_always_h1": layer.static(cold_mirror[index]),
                    "h1_threshold": layer.static(threshold[index]),
                    "h1_water_fill": layer.water_fill(owner[index], cold_mirror[index]),
                    "h1_water_fill_perturbed": layer.water_fill(
                        owner[index], cold_mirror[index], perturbed=True
                    ),
                    "h1_prefix": layer.prefix(owner[index], cold_mirror[index]),
                    "symmetric_no_mirrors": layer.static(symmetric_owner[index]),
                    "symmetric_water_fill": layer.water_fill(
                        symmetric_owner[index], symmetric_alt[index]
                    ),
                    "blended_s10_band": layer.static(blended[index]),
                }
                for occupancy, alt in alts.items():
                    scores[f"p_flex_{occupancy}_water_fill"] = layer.water_fill(
                        owner[index], alt[index]
                    )
                for arm, sides in scores.items():
                    best = sides.max(axis=1)
                    if np.any(best + 1e-12 < lower):
                        raise ValueError(f"{arm} scored below the clairvoyant bound")
                    time[arm] = time.get(arm, 0) + best.mean()
                    critical[arm] = critical.get(arm, 0) + np.bincount(
                        sides.argmax(axis=1), minlength=3
                    ) / len(batch)
            report[name][width] = {
                "rounds": len(batch),
                "enough_rounds": len(batch) >= MIN_ROUNDS,
                "clairvoyant_lower_ms": bound * 1e3,
                "moe_ms": {arm: value * 1e3 for arm, value in time.items()},
                "mean_critical_layers": {arm: val.tolist() for arm, val in critical.items()},
            }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--teacher-dump", type=Path, required=True)
    parser.add_argument("--generation-dump", type=Path, required=True)
    parser.add_argument("--gap-generation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sizes = record_bytes(args.artifact)
    teacher = read_dump(args.teacher_dump, suffix=False)
    code_train = teacher[::2]
    gap = {
        domain: [
            checked_routes(np.load(args.gap_generation / f"{domain}{i}.gen.routes.npy"))
            for i in range(4)
        ]
        for domain in ("code", "prose")
    }
    panels = {
        "m0_code_suffix": read_dump(args.generation_dump, suffix=True),
        "m0_code_teacher": teacher[1::2],
        "gap_code": gap["code"],
        "gap_prose": gap["prose"][2:],
    }
    prose_train = gap["prose"][:2]
    code_counts = counts(code_train)
    prose_counts = counts(prose_train)
    # Equal influence per token, not per corpus size; no held-out prose in either fit.
    blend = code_counts / code_counts[0].sum() + prose_counts / prose_counts[0].sum()
    nominal = CASES["nominal"]
    extra_kv = (KV_PAGES - NOMINAL_KV_PAGES) * PAGE_BYTES
    case = Case((nominal.budgets[P] - extra_kv, *nominal.budgets[1:]), nominal.cold_link)
    oracle = Oracle(sizes, code_counts)
    owner = oracle.solve(case).band
    blended = Oracle(sizes, blend).solve(case).band
    used = describe(owner, sizes)
    mirrored = ranked_prefix(
        oracle.order[owner[oracle.order] == COLD], sizes, case.budgets[HOT] - used[HOT]
    )
    flex = {
        pct: flex_records(
            oracle.order[owner[oracle.order] == HOT],
            sizes,
            (KV_PAGES - (KV_PAGES * pct + 99) // 100) // EXTENT_PAGES,
        )
        for pct in (0, 50, 90)
    }
    # 100% reservation lends no extents: the H1-only water-fill arm is that control.
    symmetric = interleaved_mirrors(owner, oracle.order, sizes, case.budgets)
    sym_owner, sym_alt = symmetric
    result = {
        "budgets_bytes": case.budgets,
        "s10_owners_bytes": used,
        "blended_owners_bytes": describe(blended, sizes),
        "h1_mirror_records": len(mirrored),
        "h1_mirror_bytes": payload(sizes, mirrored),
        "interleaved_owner_bytes": describe(sym_owner, sizes),
        "interleaved_mirror_bytes": {
            side: payload(sizes, np.flatnonzero((sym_alt != sym_owner) & (sym_alt == side)))
            for side in (HOT, COLD)
        },
        "p_flex_bytes": {pct: payload(sizes, records) for pct, records in flex.items()},
        "training_tokens": {"code": sum(map(len, code_train)), "prose": sum(map(len, prose_train))},
        "heldout_tokens": {name: sum(map(len, seqs)) for name, seqs in panels.items()},
        "panels": replay(
            panels,
            (code_train, prose_train),
            sizes,
            case,
            owner,
            blended,
            mirrored,
            flex,
            symmetric,
        ),
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Bytes P/H1/H2: {used}; {len(mirrored)} H2 mirrors ({result['h1_mirror_bytes']} B)")
    print(f"P flex payload by KV reservation: {result['p_flex_bytes']}")
    for panel, cells in result["panels"].items():
        n = [cell["rounds"] for cell in cells.values()]
        print(f"{panel} rounds={n}, minimum={MIN_ROUNDS} (C1/4/8/12)")
        for arm in (*cells[1]["moe_ms"], "clairvoyant"):
            ms = np.array(
                [
                    cell["clairvoyant_lower_ms"] if arm == "clairvoyant" else cell["moe_ms"][arm]
                    for cell in cells.values()
                ]
            )
            print(f"  {arm}: {ms @ WEIGHTS:.4f} weighted MoE ms; {ms.round(4).tolist()}")


if __name__ == "__main__":
    main()
