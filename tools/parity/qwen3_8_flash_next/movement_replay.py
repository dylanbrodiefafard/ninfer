"""Offline replay of the runtime expert-movement policy over route-profile snapshots (stdlib only).

Implements the slow policy of docs/maintainer/qwen3.8-flash-next-adaptive-residency.md §17.4 over
a sequence of cumulative server route-profile snapshots and, on the same counts, the static
counterfactual (the startup placement kept fixed). Each record has one durable location: P (5090
fixed slots), H (R9700 bank) or RAM (host tail). The planner (`plan`) and the coverage model
(`coverage`) restate the rules of `plan` and `coverage` in `placement_census.py` (branch
flash-next-residency-3a, tools/parity/qwen3_8_flash_next), which in turn restates the C++
`plan_expert_helper`.

Policy state: `lam` per record (decayed lookup count), the lookup `volume` V, and each record's
`last_move` volume. An epoch with counts c and total D = sum(c) does
`lam = lam * 2**(-D / half_life) + c` and `V += D`. The prior is
`lam = profile * half_life / sum(profile)` with V = 0 and no record moved. Then, per codec and per
boundary pair (hi, lo) in the order (P, RAM), (H, RAM), (P, H) (the last only while the gate is
open), the hottest lo records not moved within `guard` volume zip with the coldest hi records
under the same filter; the zip stops at the first pair that fails
`lam_lo > lam_hi` and `lam_lo >= hysteresis * lam_hi + margin`, or whose modelled gain
`lam_up * (cost_lo - cost_hi) - lam_down * (enter_lo - cost_hi)` is not positive, and a pair of
locations with `cost_lo <= cost_hi` plans nothing. `cost_lo` of RAM is `h * P + (1 - h) * RAM` per
lookup with h the decayed fraction of the codec's RAM lookups that a flex slot served (modelled by
the flex set at the epoch's start; the runtime reads it from the epoch's slot index), `enter_lo` of
RAM is the mapped cost (the arriving record is not flex-held), and the other costs are the table's.
All candidates of the epoch sort by
(gain descending, lo record, hi record); each is accepted unless one of its records is already
claimed this epoch or its queue (Gen5 for (P, RAM), x4 for the other two) holds `epoch_exchanges`
accepted exchanges. An accepted exchange swaps the two records' locations and stamps both
`last_move` with V. An epoch whose counts are all zero still runs the policy.

For every snapshot interval the replay evaluates the adaptive placement as it stands at the start
of the interval and the static placement on that interval's counts. Flex slots (`--flex-slots`)
hold the F3 records outside P with the largest class-weighted `lam` at the start of the interval,
the same set of ranks for both placements: a RAM record weighs `tail_weight` times its `lam`, an H
record (mirror) once; ties go to the lower index. Shares are percentages of the interval's lookups
by where the record is served: pinned (P), mirror (H record in a flex slot), tail-flex (RAM record
in a flex slot), helper (H record served by the R9700) and tail-mapped (RAM record read through
mapped host memory); local is pinned + mirror + tail-flex. The modelled load of a card is the sum
of lookups times the per-lookup cost of the location: the 5090 serves P, flex hits (at the P cost)
and mapped RAM; the R9700 serves H records that are not mirrored.

Snapshots of an adaptive run carry a `movement` object (§17.4). For an interval whose later
snapshot has one, the replay runs one policy epoch per measured epoch of the interval (its
`recent_epochs`) instead of `--epochs-per-snapshot`, and adds `measured`: the interval's lookups
by where each record sat at its epoch's end (shares, in the coverage classes), the exchanges the
server completed per kind, and `location_agreement`, the percentage of records whose location
after the replayed epochs equals the server's. The static placement on the same counts is the
interval's counterfactual of the measured run. The alignment is approximate: the replay splits an
interval's counts evenly over its epochs, server epochs need not end at snapshot writes, and the
server's locations leave out exchanges still queued or in flight, so `location_agreement` below
100% also measures that misalignment.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import struct
import sys
from dataclasses import dataclass, field
from functools import cmp_to_key
from itertools import pairwise
from pathlib import Path

# `python3 -I` puts neither the working directory nor the script directory on the path.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.convert.qwen3_8_flash_next.generate_expert_helper_profile import (
    read_server_profile,
)

ENTRIES = 48 * 512
RECORD_BYTES = (2_764_800, 1_996_800)  # NVFP4 (tag 0), F3G32 (tag 1)
P, H, RAM = 0, 1, 2
LOCATION_NAMES = ("P", "H", "RAM")
# Boundary pairs (hi, lo) in candidate order; the queue is a property of the pair.
PAIRS = ((P, RAM), (H, RAM), (P, H))
PAIR_KINDS = ("P-RAM", "H-RAM", "P-H")
GEN5_QUEUE, X4_QUEUE = 0, 1
PAIR_QUEUES = (GEN5_QUEUE, X4_QUEUE, X4_QUEUE)
SHARE_NAMES = ("pinned", "mirror", "tail-flex", "helper", "tail-mapped")
# The server's served-from classes (movement.recent_epochs[].lookups), in SHARE_NAMES order.
MEASURED_CLASSES = ("P", "mirror", "tail-flex", "H", "mapped")

_NPY_CODES = {
    "|u1": "B",
    "|i1": "b",
    "<u2": "H",
    "<i2": "h",
    "<u4": "I",
    "<i4": "i",
    "<u8": "Q",
    "<i8": "q",
}


@dataclass(frozen=True)
class PolicyParams:
    """Startup parameters of the policy; the defaults are the production ones."""

    half_life: float = float(1 << 25)
    hysteresis: float = 1.25
    margin: float = 16.0
    guard: float = float(1 << 25) / 4
    epoch_exchanges: int = 64
    gate_open: bool = True
    # Per-lookup cost in microseconds for P, H and RAM.
    costs: tuple[float, float, float] = (1.7, 4.5, 42.0)


@dataclass(frozen=True)
class Exchange:
    """The hotter record `up` (in `lo`) trades places with the colder `down` (in `hi`)."""

    kind: str
    up: int
    down: int
    gain: float


@dataclass
class ResidencyState:
    """Mutable policy state; `loc[r]` is the durable location (P, H or RAM) of record r."""

    codecs: list[int]
    loc: list[int]
    lam: list[float]
    volume: float = 0.0
    last_move: list[float] = field(default_factory=list)
    # Per codec, the decayed lookups of RAM records that a flex slot served and that a mapped
    # host read served.
    flex_ram: list[float] = field(default_factory=lambda: [0.0, 0.0])
    mapped_ram: list[float] = field(default_factory=lambda: [0.0, 0.0])

    def __post_init__(self) -> None:
        if not self.last_move:
            self.last_move = [float("-inf")] * len(self.loc)
        if not len(self.codecs) == len(self.loc) == len(self.lam) == len(self.last_move):
            raise ValueError("codecs, locations, lam and last_move must have equal length")

    @classmethod
    def start(
        cls, codecs: list[int], loc: list[int], profile: list[int], params: PolicyParams
    ) -> ResidencyState:
        """The startup state: the prior from the counts that made the placement `loc`."""
        total = sum(profile)
        if total <= 0:
            raise ValueError("the startup profile has no lookups")
        return cls(codecs, list(loc), [v * params.half_life / total for v in profile])

    def cost(self, where: int, codec: int, params: PolicyParams) -> float:
        """Per-lookup cost (microseconds) at `where` for `codec`: a RAM record costs
        h * P + (1 - h) * RAM with h the decayed fraction of the codec's RAM lookups that a flex
        slot served (0 before any)."""
        total = self.flex_ram[codec] + self.mapped_ram[codec]
        if where != RAM or not total > 0.0:
            return params.costs[where]
        hit = self.flex_ram[codec] / total
        return hit * params.costs[P] + (1.0 - hit) * params.costs[RAM]

    def update(
        self, counts: list[int], params: PolicyParams, flex: frozenset[int] = frozenset()
    ) -> list[Exchange]:
        """Apply one epoch of `counts` and return the exchanges it applied, in selection order.

        `flex` holds the records a flex slot held during the epoch; the epoch's lookups of RAM
        records split by it into the per-codec flex and mapped totals."""
        if len(counts) != len(self.lam):
            raise ValueError("counts and records differ in length")
        total = sum(counts)
        decay = 2.0 ** (-total / params.half_life)
        for codec in (0, 1):
            self.flex_ram[codec] *= decay
            self.mapped_ram[codec] *= decay
        # Sum each codec's epoch lookups first and add once, as the runtime does.
        flex_sum, mapped_sum = [0, 0], [0, 0]
        for r, c in enumerate(counts):
            if self.loc[r] == RAM:
                (flex_sum if r in flex else mapped_sum)[self.codecs[r]] += c
        for codec in (0, 1):
            self.flex_ram[codec] += flex_sum[codec]
            self.mapped_ram[codec] += mapped_sum[codec]
        self.lam = [v * decay + c for v, c in zip(self.lam, counts, strict=True)]
        self.volume += total
        candidates = self._candidates(params)
        candidates.sort(key=lambda e: (-e.gain, e.up, e.down))
        claimed: set[int] = set()
        accepted = [0, 0]
        applied: list[Exchange] = []
        for exchange in candidates:
            queue = PAIR_QUEUES[PAIR_KINDS.index(exchange.kind)]
            if (
                exchange.up in claimed
                or exchange.down in claimed
                or accepted[queue] >= params.epoch_exchanges
            ):
                continue
            claimed.update((exchange.up, exchange.down))
            accepted[queue] += 1
            self.loc[exchange.up], self.loc[exchange.down] = (
                self.loc[exchange.down],
                self.loc[exchange.up],
            )
            self.last_move[exchange.up] = self.last_move[exchange.down] = self.volume
            applied.append(exchange)
        return applied

    def _candidates(self, params: PolicyParams) -> list[Exchange]:
        out: list[Exchange] = []
        for codec in sorted(set(self.codecs)):
            movable = [
                r
                for r in range(len(self.loc))
                if self.codecs[r] == codec and self.volume - self.last_move[r] >= params.guard
            ]
            for (hi, lo), kind in zip(PAIRS, PAIR_KINDS, strict=True):
                if (hi, lo) == (P, H) and not params.gate_open:
                    continue
                lo_list = sorted((r for r in movable if self.loc[r] == lo), key=self._hot_first)
                hi_list = sorted((r for r in movable if self.loc[r] == hi), key=self._cold_first)
                cost_hi = self.cost(hi, codec, params)
                leave_gap = self.cost(lo, codec, params) - cost_hi
                # `up` leaves lo at lo's current cost; `down` enters it at the mapped cost (RAM) or
                # lo's table cost (H).
                enter_cost = params.costs[RAM] if lo == RAM else self.cost(lo, codec, params)
                enter_gap = enter_cost - cost_hi
                if not leave_gap > 0.0:
                    continue
                for up, down in zip(lo_list, hi_list, strict=False):
                    up_rate, down_rate = self.lam[up], self.lam[down]
                    if not (
                        up_rate > down_rate
                        and up_rate >= params.hysteresis * down_rate + params.margin
                    ):
                        break
                    gain = up_rate * leave_gap - down_rate * enter_gap
                    if not gain > 0.0:
                        break
                    out.append(Exchange(kind, up, down, gain))
        return out

    def _hot_first(self, r: int) -> tuple[float, int]:
        return (-self.lam[r], r)

    def _cold_first(self, r: int) -> tuple[float, int]:
        # A tie counts the lower index as hotter, so the higher index is colder.
        return (self.lam[r], -r)


def plan(
    codecs: list[int],
    counts: list[int],
    fixed: tuple[int, int],
    budget_bytes: int,
    flex_f3_slots: int,
    record_bytes: tuple[int, int] = RECORD_BYTES,
) -> list[int]:
    """Location (P, H or RAM) per record.

    P: each codec's `fixed` hottest records (ties by lower index); H: the complement under the
    byte budget, skipping what does not fit, in bank order: every NVFP4 record ahead of every F3
    record, each codec by decreasing count / record bytes, while the F3 records this leaves in RAM
    number at most `flex_f3_slots` (the 5090's F3 flex slots); otherwise decreasing count / record
    bytes over both codecs. RAM: the rest.
    """
    if len(codecs) != len(counts):
        raise ValueError("codecs and counts differ in length")
    if any(tag not in (0, 1) for tag in codecs):
        raise ValueError("unsupported codec tag")
    if any(not 0 <= fixed[tag] <= codecs.count(tag) for tag in (0, 1)):
        raise ValueError("fixed capacity is negative or exceeds the codec count")
    if budget_bytes < 0 or budget_bytes % 256:
        raise ValueError("the helper budget is a nonnegative multiple of 256 bytes")
    loc = [RAM] * len(codecs)
    complement: list[int] = []
    for tag in (0, 1):
        order = sorted(
            (i for i in range(len(codecs)) if codecs[i] == tag), key=lambda i: (-counts[i], i)
        )
        for i in order[: fixed[tag]]:
            loc[i] = P
        complement += order[fixed[tag] :]

    # Exact ratio order by cross-multiplication (Python ints do not overflow); NVFP4 (tag 0) first
    # when asked.
    def order(nvfp4_first: bool):
        def compare(a: int, b: int) -> int:
            if nvfp4_first and codecs[a] != codecs[b]:
                return codecs[a] - codecs[b]
            lhs = counts[a] * record_bytes[codecs[b]]
            rhs = counts[b] * record_bytes[codecs[a]]
            return -1 if lhs > rhs else (1 if lhs < rhs else (a > b) - (a < b))

        return sorted(complement, key=cmp_to_key(compare))

    def bank(ranked: list[int]) -> set[int]:
        left, admitted = budget_bytes, set()
        for i in ranked:
            if record_bytes[codecs[i]] <= left:
                left -= record_bytes[codecs[i]]
                admitted.add(i)
        return admitted

    helper = bank(order(True))
    if sum(1 for i in complement if codecs[i] == 1 and i not in helper) > flex_f3_slots:
        helper = bank(order(False))
    for i in helper:
        loc[i] = H
    return loc


def flex_set(
    codecs: list[int], loc: list[int], lam: list[float], flex_slots: int, tail_weight: float
) -> set[int]:
    """The F3 records outside P that the flex slots hold: largest class-weighted `lam` first."""
    weight = {H: 1.0, RAM: tail_weight}
    candidates = sorted(
        (i for i in range(len(loc)) if codecs[i] == 1 and loc[i] != P),
        key=lambda i: (-lam[i] * weight[loc[i]], i),
    )
    return set(candidates[:flex_slots])


def coverage(
    codecs: list[int],
    loc: list[int],
    lam: list[float],
    counts: list[int],
    flex_slots: int,
    tail_weight: float,
    costs: tuple[float, float, float],
) -> dict[str, float]:
    """Shares (percent) of `counts` by serving class, plus `local` and the modelled card loads.

    `load_5090_us` and `load_r9700_us` are the sums of lookups times the per-lookup cost of the
    serving location; a flex hit costs the P cost. Shares are zero when `counts` is all zero.
    """
    flex = flex_set(codecs, loc, lam, flex_slots, tail_weight)
    parts = dict.fromkeys(SHARE_NAMES, 0)
    for i, count in enumerate(counts):
        if loc[i] == P:
            parts["pinned"] += count
        elif loc[i] == H:
            parts["mirror" if i in flex else "helper"] += count
        else:
            parts["tail-flex" if i in flex else "tail-mapped"] += count
    total = sum(counts)
    out: dict[str, float] = {k: (100.0 * v / total if total else 0.0) for k, v in parts.items()}
    out["local"] = out["pinned"] + out["mirror"] + out["tail-flex"]
    local_lookups = parts["pinned"] + parts["mirror"] + parts["tail-flex"]
    out["load_5090_us"] = local_lookups * costs[P] + parts["tail-mapped"] * costs[RAM]
    out["load_r9700_us"] = parts["helper"] * costs[H]
    return out


def split_epochs(counts: list[int], epochs: int) -> list[list[int]]:
    """`epochs` equal-count parts of `counts` (integer division, remainder in the last part)."""
    if epochs < 1:
        raise ValueError("epochs per snapshot must be at least 1")
    base = [c // epochs for c in counts]
    last = [c - (epochs - 1) * b for c, b in zip(counts, base, strict=True)]
    return [base] * (epochs - 1) + [last]


def read_movement(profile: dict) -> dict | None:
    """The `movement` object of a server snapshot, checked, or None for a static run."""
    movement = profile.get("movement")
    if movement is None:
        return None
    locations = movement["locations"]
    if len(locations) != 48 or any(len(row) != 512 for row in locations):
        raise ValueError("movement locations must have shape [48,512]")
    flat = [v for row in locations for v in row]
    if any(v not in (P, H, RAM) for v in flat):
        raise ValueError("movement locations must be 0 (P), 1 (H) or 2 (RAM)")
    epochs = movement["recent_epochs"]
    for epoch in epochs:
        if set(epoch["lookups"]) != set(MEASURED_CLASSES) or set(epoch["exchanges"]) != set(
            PAIR_KINDS
        ):
            raise ValueError("movement epochs need every served-from class and exchange kind")
        values = [*epoch["lookups"].values(), *epoch["exchanges"].values(), epoch["rounds"]]
        if any(type(v) is not int or v < 0 for v in values):
            raise ValueError("movement epoch counters must be nonnegative integers")
        if type(epoch["gate_open"]) is not bool:
            raise ValueError("movement epoch gate_open must be a boolean")
    return {"locations": flat, "recent_epochs": epochs}


def measured_interval(movement: dict, loc: list[int]) -> dict:
    """The `measured` report of an interval from its later snapshot's movement object."""
    epochs = movement["recent_epochs"]
    parts = [sum(epoch["lookups"][name] for epoch in epochs) for name in MEASURED_CLASSES]
    total = sum(parts)
    shares = {
        name: (100.0 * part / total if total else 0.0)
        for name, part in zip(SHARE_NAMES, parts, strict=True)
    }
    shares["local"] = shares["pinned"] + shares["mirror"] + shares["tail-flex"]
    agree = sum(a == b for a, b in zip(loc, movement["locations"], strict=True))
    return {
        "epochs": len(epochs),
        "lookups": total,
        "shares": shares,
        "exchanges": {
            kind: sum(epoch["exchanges"][kind] for epoch in epochs) for kind in PAIR_KINDS
        },
        "location_agreement": 100.0 * agree / len(loc),
    }


def replay(
    codecs: list[int],
    profile: list[int],
    snapshots: list[list[int]],
    fixed: tuple[int, int],
    budget_bytes: int,
    startup_flex_slots: int,
    flex_slots: list[int],
    tail_weight: float,
    params: PolicyParams,
    epochs_per_snapshot: int = 1,
    record_bytes: tuple[int, int] = RECORD_BYTES,
    movements: list[dict | None] | None = None,
) -> list[dict]:
    """One report per snapshot interval; see the module docstring."""
    if len(snapshots) < 2:
        raise ValueError("at least two snapshots are required")
    if movements is not None and len(movements) != len(snapshots):
        raise ValueError("movements must hold one entry per snapshot")
    for before, after in pairwise(snapshots):
        if any(a < b for a, b in zip(after, before, strict=True)):
            raise ValueError("snapshots must be cumulative: a later snapshot has a smaller count")
    static_loc = plan(codecs, profile, fixed, budget_bytes, startup_flex_slots, record_bytes)
    state = ResidencyState.start(codecs, static_loc, profile, params)
    reports = []
    for index, (before, after) in enumerate(pairwise(snapshots)):
        counts = [a - b for a, b in zip(after, before, strict=True)]
        placements = {"adaptive": list(state.loc), "static": static_loc}
        report: dict = {"interval": index, "lookups": sum(counts), "placements": {}}
        for name, loc in placements.items():
            report["placements"][name] = {
                "locations": {
                    LOCATION_NAMES[where]: sum(
                        counts[i] for i in range(len(loc)) if loc[i] == where
                    )
                    for where in (P, H, RAM)
                },
                "by_flex": {
                    str(slots): coverage(
                        codecs, loc, state.lam, counts, slots, tail_weight, params.costs
                    )
                    for slots in flex_slots
                },
            }
        movement = movements[index + 1] if movements is not None else None
        epochs = epochs_per_snapshot
        if movement is not None:
            epochs = max(1, len(movement["recent_epochs"]))
        exchanges = dict.fromkeys(PAIR_KINDS, 0)
        for part in split_epochs(counts, epochs):
            flex = frozenset(
                flex_set(codecs, state.loc, state.lam, startup_flex_slots, tail_weight)
            )
            for exchange in state.update(part, params, flex):
                exchanges[exchange.kind] += 1
        report["exchanges"] = exchanges
        if movement is not None:
            report["measured"] = measured_interval(movement, state.loc)
        reports.append(report)
    return reports


def read_codecs(path: Path) -> list[int]:
    """Codec tags from an NPY v1/v2 array of shape [N] or [48,512] holding 0 or 1."""
    raw = path.read_bytes()
    if raw[:6] != b"\x93NUMPY" or raw[6:8] not in (b"\x01\x00", b"\x02\x00"):
        raise ValueError("expected an NPY v1/v2 array")
    width = 2 if raw[6] == 1 else 4
    start = 8 + width
    length = int.from_bytes(raw[8:start], "little")
    header = ast.literal_eval(raw[start : start + length].decode("latin1"))
    if header["fortran_order"] or header["descr"] not in _NPY_CODES:
        raise ValueError(f"unsupported codecs array: {header}")
    if header["shape"] not in ((ENTRIES,), (48, 512)):
        raise ValueError("codecs must have shape [24576] or [48,512]")
    code = _NPY_CODES[header["descr"]]
    payload = raw[start + length :]
    if len(payload) != ENTRIES * struct.calcsize(code):
        raise ValueError("codecs payload has the wrong byte length")
    tags = [v[0] for v in struct.iter_unpack("<" + code, payload)]
    if any(tag not in (0, 1) for tag in tags):
        raise ValueError("codec tags must be 0 or 1")
    return tags


def read_profile(path: Path) -> list[int]:
    """Counts from a server route-profile JSON or a compiled `expert_helper_profile.h`."""
    if path.suffix == ".json":
        return read_server_profile(path)[0]
    counts = [int(v) for v in re.findall(r"(\d+)ULL", path.read_text())]
    if len(counts) != ENTRIES:
        raise ValueError("expected 24,576 counts in the compiled profile")
    return counts


def format_table(reports: list[dict], flex_slots: list[int]) -> str:
    lines = []
    for report in reports:
        lines.append(
            f"interval {report['interval']}: lookups={report['lookups']} "
            + " ".join(f"{k}={v}" for k, v in report["exchanges"].items())
        )
        if "measured" in report:
            measured = report["measured"]
            shares = " ".join(f"{k}={measured['shares'][k]:6.2f}" for k in (*SHARE_NAMES, "local"))
            lines.append(
                f"  measured epochs={measured['epochs']} {shares} "
                + " ".join(f"{k}={v}" for k, v in measured["exchanges"].items())
                + f" location-agreement={measured['location_agreement']:.2f}%"
            )
        for slots in flex_slots:
            for name, placement in report["placements"].items():
                row = placement["by_flex"][str(slots)]
                shares = " ".join(f"{k}={row[k]:6.2f}" for k in (*SHARE_NAMES, "local"))
                lines.append(
                    f"  flex={slots:<5d} {name:8s} {shares}"
                    f" 5090={row['load_5090_us']:.4g}us r9700={row['load_r9700_us']:.4g}us"
                )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--profile",
        type=Path,
        required=True,
        help="counts that made the startup placement: server profile .json or compiled header",
    )
    parser.add_argument(
        "--snapshots",
        type=Path,
        nargs="+",
        required=True,
        help="cumulative server route profiles in time order (at least two)",
    )
    parser.add_argument(
        "--codecs", type=Path, required=True, help="codec tags, .npy of shape [24576] or [48,512]"
    )
    parser.add_argument("--fixed", required=True, help="P capacities NVFP4,F3")
    parser.add_argument("--helper-budget-bytes", type=int, required=True)
    parser.add_argument(
        "--startup-flex-slots",
        type=int,
        required=True,
        help="the 5090's F3 flex slots at startup, which bound the NVFP4-first bank order",
    )
    parser.add_argument("--flex-slots", default="0", help="comma-separated flex sizes")
    parser.add_argument("--tail-weight", type=float, default=1.0)
    parser.add_argument("--half-life", type=float, default=PolicyParams.half_life)
    parser.add_argument("--hysteresis", type=float, default=PolicyParams.hysteresis)
    parser.add_argument("--margin", type=float, default=PolicyParams.margin)
    parser.add_argument("--guard", type=float, help="volume guard (default half-life / 4)")
    parser.add_argument("--epoch-exchanges", type=int, default=PolicyParams.epoch_exchanges)
    parser.add_argument("--gate", choices=("open", "closed"), default="open")
    parser.add_argument("--epochs-per-snapshot", type=int, default=1)
    parser.add_argument("--json", type=Path, help="write the report as JSON")
    args = parser.parse_args()

    fixed_values = [int(v) for v in args.fixed.split(",")]
    if len(fixed_values) != 2:
        parser.error("--fixed takes NVFP4,F3")
    flex_slots = [int(v) for v in args.flex_slots.split(",")]
    if len(args.snapshots) < 2:
        parser.error("--snapshots takes at least two files")
    params = PolicyParams(
        half_life=args.half_life,
        hysteresis=args.hysteresis,
        margin=args.margin,
        guard=args.half_life / 4 if args.guard is None else args.guard,
        epoch_exchanges=args.epoch_exchanges,
        gate_open=args.gate == "open",
    )
    snapshots = [read_server_profile(path) for path in args.snapshots]
    reports = replay(
        read_codecs(args.codecs),
        read_profile(args.profile),
        [counts for counts, _, _ in snapshots],
        (fixed_values[0], fixed_values[1]),
        args.helper_budget_bytes,
        args.startup_flex_slots,
        flex_slots,
        args.tail_weight,
        params,
        args.epochs_per_snapshot,
        movements=[read_movement(profile) for _, profile, _ in snapshots],
    )
    print(format_table(reports, flex_slots))
    if args.json is not None:
        document = {
            "params": {
                "half_life": params.half_life,
                "hysteresis": params.hysteresis,
                "margin": params.margin,
                "guard": params.guard,
                "epoch_exchanges": params.epoch_exchanges,
                "gate_open": params.gate_open,
                "costs_us": list(params.costs),
                "tail_weight": args.tail_weight,
                "epochs_per_snapshot": args.epochs_per_snapshot,
            },
            "intervals": reports,
        }
        args.json.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
