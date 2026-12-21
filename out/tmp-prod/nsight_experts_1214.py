"""Offline JSON attribution for finished DeepSeek 1214 Nsight Systems SQLite exports."""

import argparse
import json
import re
import sqlite3
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from itertools import accumulate, pairwise
from pathlib import Path
from statistics import median
from typing import NamedTuple

from nsight_capture_1214 import (
    CELLS,
    COMMIT,
    DRAFT_MARKERS,
    JOIN,
    OVERRIDE_CELLS,
    graph_builds,
    settlements,
    span,
    ungraphed_forwards,
    union,
)

CONCURRENCY = {name: cell.concurrency for name, cell in (CELLS | OVERRIDE_CELLS).items()}
EXPERT = re.compile(r"iq_(gate_up|down)_(decode|wide)_kernel")
CODEC = re.compile(r"\b(IqLaneMxfp4|IqLaneIq1M|IqLaneIq2Xxs|IqLaneIq2Xs)\b")
CODECS = dict(IqLaneMxfp4="MXFP4", IqLaneIq1M="IQ1_M", IqLaneIq2Xxs="IQ2_XXS", IqLaneIq2Xs="IQ2_XS")
DSPARK_GEOMETRY = re.compile(r"\bMoeGroupingGeometry<\s*(?:\(int\))?64\s*,\s*(?:\(int\))?3\s*,")
LIMITS = (
    (
        "Critical-path proxy: ranks signatures by sole traced CUDA activity, including copies and "
        "memsets as blockers. It neither reconstructs graph/PDL dependencies nor predicts latency. "
        "Overlapped work can still gate consumers; exclusive work can still be hidden by earlier helper "
        "publication or host work."
    ),
    (
        "Helper join is NVIDIA acquire plus accumulation, not pure wait or R9700 kernel time. "
        "Publish-end to join-start is a possible helper overlap window, not measured R9700 activity. "
        "An earlier local finish can simply move time into the join, even with zero join overlap."
    ),
    (
        "Nsight Systems does not explain memory bandwidth or stalls inside a kernel; use Nsight Compute. "
        "Grid Y gives allocated job slots, not active jobs, distinct records or target routes per codec. "
        "DSpark route assignments are 3 per merge-grid column per stage when the complete shape is visible. "
        "Null means unavailable; no distinct-record denominator is inferred."
    ),
    (
        "GPU time sums launch durations (including in-kernel waits); round share uses the union of "
        "each bucket's intervals over settled wall time. Cell shares are wall-time weighted. "
        "Different buckets can overlap."
    ),
    (
        "Draft-length rows exclude rounds that instantiate a CUDA graph (first use or recapture after "
        "eviction) and count them; cell totals include them. Forwards issued without a graph are "
        "counted in ungraphed_forwards and have no round."
    ),
)


class Kernel(NamedTuple):
    start: int
    end: int
    corr: int
    name: str
    grid_x: int
    grid_y: int
    signature: str


def read_trace(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        tables = {
            name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        devices = db.execute(
            "SELECT DISTINCT deviceId, globalPid FROM CUPTI_ACTIVITY_KIND_KERNEL"
        ).fetchall()
        if len(devices) != 1:
            raise ValueError("expected one CUDA device and process with graph-node kernels")
        device, pid = devices[0]
        gpu = None
        if {"TARGET_INFO_GPU", "TARGET_INFO_CUDA_DEVICE"} <= tables:
            names = db.execute(
                """SELECT DISTINCT g.name FROM TARGET_INFO_GPU g
                JOIN TARGET_INFO_CUDA_DEVICE c ON g.id=c.gpuId WHERE c.cudaId=?""",
                (device,),
            ).fetchall()
            if len(names) == 1 and names[0][0]:
                gpu = names[0][0]
                if "RTX 5090" not in gpu:
                    raise ValueError(f"expected RTX 5090, found {gpu}")
        kernels = list(
            map(
                Kernel._make,
                db.execute(
                    """SELECT k.start,k.end,k.correlationId,s.value,k.gridX,k.gridY,d.value
                    FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
                    LEFT JOIN StringIds d ON k.demangledName=d.id ORDER BY k.start"""
                ),
            )
        )
        api = db.execute(
            """SELECT r.start,r.end,r.correlationId,s.value,r.globalTid
            FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId=s.id
            ORDER BY r.start"""
        ).fetchall()
        dtoh = defaultdict(set)
        transfers = []
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            for start, end, corr, kind, size in db.execute(
                """SELECT start,end,correlationId,copyKind,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
                WHERE deviceId=? AND globalPid=?""",
                (device, pid),
            ):
                transfers.append((start, end))
                if kind == 2:
                    dtoh[corr].add(size)
        if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
            transfers.extend(
                db.execute(
                    "SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMSET WHERE deviceId=? AND globalPid=?",
                    (device, pid),
                )
            )
    return gpu, device, kernels, api, dtoh, union(transfers)


def overlap_ns(left, right):
    return span(left) + span(right) - span(union(left + right))


def single_activity_ns(kernels, transfers):
    """Assign a time slice only when exactly one traced CUDA launch is active."""
    events = []
    for i, (start, end) in enumerate([(k.start, k.end) for k in kernels] + transfers):
        if start < end:
            events.extend(((start, i, True), (end, i, False)))
    active = set()
    result = Counter()
    previous = 0
    for time, i, begins in sorted(events):
        if time > previous and len(active) == 1:
            (sole,) = active
            if sole < len(kernels):
                result[sole] += time - previous
        if begins:
            active.add(i)
        else:
            active.remove(i)
        previous = time
    return result


def draft_routes(kernels):
    """Use one graph's three identical-width, all-local DSpark expert stages."""
    counts = Counter()
    columns = []
    for k in kernels:
        signature = k.signature or ""
        if k.name == "moe_merge_kernel" and DSPARK_GEOMETRY.search(signature):
            columns.append(k.grid_y)
        match = EXPERT.fullmatch(k.name)
        if match:
            if not re.search(r"\bIqLaneMxfp4\b", signature):
                return None
            stage = match[1]
            if stage == "gate_up" and not DSPARK_GEOMETRY.search(signature):
                return None
            counts[stage] += 1
    if counts == {"gate_up": 3, "down": 3} and len(columns) == 3 and len(set(columns)) == 1:
        return 3 * columns[0] if columns[0] and columns[0] > 0 else None
    return None


def helper_windows(kernels, target_corr):
    target = [k for k in kernels if k.corr == target_corr]
    joins = [k for k in target if k.name == JOIN]
    publishes = [k for k in target if k.name == "pair_mailbox_publish"]
    join_spans = union((k.start, k.end) for k in joins)
    if len(publishes) != len(joins):
        return join_spans, None
    previous = 0
    pending = []
    for publish, join in zip(publishes, joins, strict=True):
        if not previous <= publish.start <= publish.end <= join.start:
            return join_spans, None
        pending.append((publish.end, join.start))
        previous = join.end
    return join_spans, union(pending)


def metric_row(values, wall_ns):
    return dict(
        values,
        round_share_pct=100 * values["wall_covered_ns"] / wall_ns,
        ns_per_routed_token=values["gpu_ns"] / values["routed_tokens"]
        if values["routed_tokens"]
        else None,
    )


def top_kernels(tally):
    ranked = sorted(tally.items(), key=lambda item: (-item[1]["sole_cuda_ns"], item[0]))
    return [
        dict(role=key[0], kernel=key[1], signature=key[2], **times)
        for key, times in ranked[:15]
        if times["sole_cuda_ns"] > 0
    ]


def measure(kernels, transfers, target_corr, draft_corrs):
    by_corr = defaultdict(list)
    for k in kernels:
        if k.corr in draft_corrs:
            by_corr[k.corr].append(k)
    routes = {corr: draft_routes(chunk) for corr, chunk in by_corr.items()}
    joins, pending = helper_windows(kernels, target_corr)
    sole = single_activity_ns(kernels, transfers)
    groups = defaultdict(list)
    tally = defaultdict(Counter)
    for i, k in enumerate(kernels):
        role = (
            "target" if k.corr == target_corr else "dspark" if k.corr in routes else "unattributed"
        )
        key = role, k.name, k.signature or k.name
        tally[key].update(launches=1, gpu_ns=k.end - k.start, sole_cuda_ns=sole[i])
        match = EXPERT.fullmatch(k.name)
        if match:
            stage, shape = match.groups()
            codec = CODEC.search(k.signature or "")
            label = CODECS[codec[1]] if codec else "unknown"
            groups[role, label, stage, "compact" if shape == "decode" else "wide"].append((i, k))

    rows = {}
    for key, chunk in groups.items():
        covered = union((k.start, k.end) for _, k in chunk)
        denominators = [routes.get(k.corr) for _, k in chunk]
        rows[key] = dict(
            launches=len(chunk),
            gpu_ns=sum(k.end - k.start for _, k in chunk),
            wall_covered_ns=span(covered),
            sole_cuda_ns=sum(sole[i] for i, _ in chunk),
            overlaps_helper_join_ns=overlap_ns(covered, joins),
            between_publish_and_join_ns=None if pending is None else overlap_ns(covered, pending),
            routed_tokens=None if any(n is None for n in denominators) else sum(denominators),
        )
    return rows, tally, span(joins)


def expert_rows(rows, wall_ns):
    return [
        dict(role=role, codec=codec, projection=stage, shape=shape, **metric_row(values, wall_ns))
        for (role, codec, stage, shape), values in sorted(rows.items())
    ]


def add_rows(totals, rows):
    for key, row in rows.items():
        if key not in totals:
            totals[key] = row.copy()
            continue
        for name, value in row.items():
            old = totals[key][name]
            totals[key][name] = None if old is None or value is None else old + value


def by_draft_length(rounds, round_rows):
    """Total each draft length over its replayed rounds; count graph-building rounds apart."""
    groups = defaultdict(list)
    for report, rows in zip(rounds, round_rows, strict=True):
        groups[report["verify_width"] - 1].append((report, rows))
    lengths = []
    for length, group in sorted(groups.items()):
        replayed = [(report, rows) for report, rows in group if not report["graph_builds"]]
        totals = {}
        for _, rows in replayed:
            add_rows(totals, rows)
        wall_ns = sum(report["wall_ns"] for report, _ in replayed)
        lengths.append(
            dict(
                draft_length=length,
                rounds=len(group),
                graph_build_rounds=len(group) - len(replayed),
                replayed_rounds=len(replayed),
                wall_ns=wall_ns,
                median_round_ns=median(report["wall_ns"] for report, _ in replayed)
                if replayed
                else None,
                helper_join_ns=sum(report["helper_join_ns"] for report, _ in replayed),
                experts=expert_rows(totals, wall_ns),
            )
        )
    return lengths


def analyze(path, concurrency):
    gpu, device, kernels, api, dtoh, transfers = read_trace(path)
    graph_corrs = {corr for _, _, corr, name, _ in api if name.startswith("cudaGraphLaunch")}
    draft_corrs = {k.corr for k in kernels if k.name in DRAFT_MARKERS and k.corr in graph_corrs}
    bounds = settlements(kernels, api, dtoh)
    starts = [k.start for k in kernels]
    max_ends = list(accumulate((k.end for k in kernels), max))
    transfer_starts = [start for start, _ in transfers]
    transfer_ends = [end for _, end in transfers]
    rounds = []
    round_rows = []
    totals = {}
    kernel_totals = defaultdict(Counter)
    for (previous, _, _, _, lo), (current, width, launch, corr, hi) in pairwise(bounds):
        if (
            previous != concurrency
            or current != concurrency
            or lo is None
            or hi is None
            or not lo <= launch < hi
        ):
            continue
        first, last = bisect_left(starts, lo), bisect_left(starts, hi)
        if (first and max_ends[first - 1] > lo) or (last and max_ends[last - 1] > hi):
            continue
        window = kernels[first:last]
        if sum(k.name == JOIN for k in window) != 40 or sum(k.name == COMMIT for k in window) != 3:
            continue
        transfers_in_round = [
            (max(start, lo), min(end, hi))
            for start, end in transfers[
                bisect_right(transfer_ends, lo) : bisect_left(transfer_starts, hi)
            ]
        ]
        rows, tally, join_ns = measure(window, transfers_in_round, corr, draft_corrs)
        rounds.append(
            dict(
                start_ns=lo,
                end_ns=hi,
                wall_ns=hi - lo,
                verify_width=width,
                graph_builds=graph_builds(api, lo, hi),
                helper_join_ns=join_ns,
                experts=expert_rows(rows, hi - lo),
                top_15_critical_path_proxy=top_kernels(tally),
            )
        )
        round_rows.append(rows)
        add_rows(totals, rows)
        for key, times in tally.items():
            kernel_totals[key].update(times)
    if not rounds:
        raise ValueError(f"no complete C{concurrency} decode rounds")
    wall_ns = sum(r["wall_ns"] for r in rounds)
    return dict(
        trace=str(path),
        cuda_device_id=device,
        gpu=gpu,
        concurrency=concurrency,
        settled_rounds=len(rounds),
        wall_ns=wall_ns,
        median_round_ns=median(r["wall_ns"] for r in rounds),
        helper_join_ns=sum(r["helper_join_ns"] for r in rounds),
        experts=expert_rows(totals, wall_ns),
        top_15_critical_path_proxy=top_kernels(kernel_totals),
        ungraphed_forwards=ungraphed_forwards(kernels, bounds),
        draft_lengths=by_draft_length(rounds, round_rows),
        rounds=rounds,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sqlite", type=Path, nargs="+", help="exports from the launcher cell directories"
    )
    parser.add_argument(
        "--concurrency", type=int, help="expected batch size for a single ad hoc export"
    )
    args = parser.parse_args()
    if args.concurrency is not None and (len(args.sqlite) != 1 or not 1 <= args.concurrency <= 16):
        parser.error("--concurrency requires one export and a batch size from 1 to 16")
    cells = []
    for path in args.sqlite:
        cell = path.absolute().parent.name
        if args.concurrency is None and cell not in CONCURRENCY:
            parser.error(f"{path}: not in a known cell directory; pass --concurrency")
        concurrency = CONCURRENCY[cell] if args.concurrency is None else args.concurrency
        try:
            cells.append(dict(cell=cell, **analyze(path, concurrency)))
        except (ValueError, sqlite3.Error) as exc:
            parser.exit(1, f"{path}: {exc}\n")
    print(json.dumps(dict(limits=LIMITS, cells=cells), indent=2))


if __name__ == "__main__":
    main()
