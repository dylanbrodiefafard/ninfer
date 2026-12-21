#!/usr/bin/env python3
"""Checks of the simulator's modelling assumptions on chain logs (schema 2 or 3, traced runs).

  log_checks.py history LOG...      does acceptance depend on the preceding round's width?
  log_checks.py timing LOG...       round-time structure of forced sessions
  log_checks.py recovery LOG...     a width's round time by rounds since a change (adaptive)
  log_checks.py switchback LOG...   switch cost around timer-driven blocks (adaptive)
  log_checks.py common LOG...       is the slow round-time level shared across widths? (adaptive)
  log_checks.py reads LOG...        round time against host expert reads per (C, width)

history: per C, pooled per-hop conditional acceptance of adaptive rounds at width k > 0 by the
preceding round's width (same width for >= 4 rounds = steady, rounds since a change, from K0,
from a wider or narrower width). Timer-driven blocks start independently of acceptance, so their
first versus later rounds ('timer pos') isolate a history effect from the controller's selection.
timing: per (C, width) over full-C clean runs of >= 64 rounds: mean, coefficient of variation,
log-time autocorrelation at lags 1-16, share of time in rounds > 25% above the median and their
mean run length, host expert reads per round and their correlation with round time.
switchback: for A^n B^m A^n with B a timer-driven block (n = 8), the excess of log(A after / A
before) over control windows A^n A^m A^n of A's own runs, and B's first versus later rounds.
common: for the same windows, the slope and correlation of B's log time (relative to B's session
median) on A's surrounding log time (relative to A's): a slope near 1 means one level moves every
width together.
reads: per (C, width) over full-C clean rounds, the least-squares fit of round time on the round's
host expert reads (seconds = base + slope reads), its correlation, and the reads' share of the mean
round time. Under a level that scales every width's misses, width k's log time moves with the level
in proportion to that share, so share_k / share_0 is width k's elasticity relative to K0. Stdlib
only; run with python3 -I.
"""

from __future__ import annotations

import collections
import json
import math
import statistics
import sys
from collections.abc import Iterator
from pathlib import Path

TIMER_ROLES = frozenset({"audit", "challenge", "learn", "anchor"})
HISTORY_TIMER_ROLES = TIMER_ROLES | {"confirm", "reference"}
WINDOW = 8  # rounds of A on each side of a switchback block
MIN_FORCED_RUN = 64
SLOW_FACTOR = 1.25


def load(path: Path) -> tuple[dict, list[dict], dict[int, list[dict]]]:
    start, batches, rows = None, [], collections.defaultdict(list)
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            kind = record.get("type")
            if kind == "start":
                start = record
            elif kind == "batch":
                batches.append(record)
            elif kind == "row":
                rows[record["batch"]].append(record)
    if start is None:
        raise SystemExit(f"{path}: no start record")
    return start, batches, rows


def full_runs(batches: list[dict], lanes: int) -> Iterator[list[dict]]:
    """Maximal runs of consecutive full-C clean rounds."""
    run, previous = [], None
    for batch in batches:
        ok = batch["c"] == lanes and batch.get("timing") == "clean" and not batch.get("discarded")
        if not ok or (previous is not None and batch["batch"] != previous + 1):
            if len(run) > 1:
                yield run
            run = []
        if ok:
            run.append(batch)
        previous = batch["batch"]
    if len(run) > 1:
        yield run


def blocks(run: list[dict]) -> list[tuple[int, int]]:
    """Inclusive index spans of consecutive rounds of one arm and decision block."""
    spans, i = [], 0
    while i < len(run):
        j = i
        while (
            j + 1 < len(run)
            and run[j + 1]["arm"] == run[i]["arm"]
            and run[j + 1].get("block") == run[i].get("block")
        ):
            j += 1
        spans.append((i, j))
        i = j + 1
    return spans


def switchback_windows(run: list[dict]) -> Iterator[tuple[int, int, int]]:
    """(i, j, a): a timer-driven block run[i..j] of another arm inside WINDOW rounds of arm a on each side."""
    arms = [b["arm"] for b in run]
    for i, j in blocks(run):
        if run[i].get("role") not in TIMER_ROLES or i < WINDOW or j + WINDOW >= len(run):
            continue
        a = arms[i - 1]
        if a == arms[i] or any(x != a for x in arms[i - WINDOW : i] + arms[j + 1 : j + 1 + WINDOW]):
            continue
        yield i, j, a


def autocorrelation(xs: list[float], lag: int) -> float:
    m = statistics.fmean(xs)
    variance = statistics.fmean((x - m) ** 2 for x in xs)
    if variance == 0 or len(xs) <= lag:
        return math.nan
    return (
        statistics.fmean((xs[i] - m) * (xs[i + lag] - m) for i in range(len(xs) - lag)) / variance
    )


def correlation(a: list[float], b: list[float]) -> float:
    if len(a) < 3 or statistics.pstdev(a) == 0 or statistics.pstdev(b) == 0:
        return math.nan
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    covariance = statistics.fmean((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
    return covariance / statistics.pstdev(a) / statistics.pstdev(b)


def history(paths: list[Path]) -> None:
    counts = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    for path in paths:
        _, batches, rows = load(path)
        previous, run = None, 0
        for batch in batches:
            if (
                previous is None
                or batch["batch"] != previous["batch"] + 1
                or previous["membership"] != batch["membership"]
            ):
                previous, run = batch, 0
                continue
            k, before = batch["arm"], previous["arm"]
            run = run + 1 if k == before else 0
            previous = batch
            if k == 0 or batch.get("timing") != "clean":
                continue
            if k == before:
                category = "steady" if run >= 4 else f"since-change {run}"
            elif before == 0:
                category = "from K0"
            else:
                category = "from wider" if before > k else "from narrower"
            categories = [category]
            if batch.get("role") in HISTORY_TIMER_ROLES:
                categories.append(f"timer pos{min(batch.get('position', 0), 2)}")
            for name in categories:
                for row in rows[batch["batch"]]:
                    for h in range(1, row["extent"] + 1):
                        if row["depth"] >= h - 1:
                            counts[(batch["c"], name)][h][0] += 1
                            counts[(batch["c"], name)][h][1] += row["depth"] >= h
    for c in sorted({c for c, _ in counts}):
        print(f"C={c}")
        for name in sorted(n for cc, n in counts if cc == c):
            hops = counts[(c, name)]
            cells = "  ".join(
                f"h{h}={a / n:.3f}({n})" for h, (n, a) in sorted(hops.items())[:4] if n >= 20
            )
            print(f"  {name:16s} {cells}")


def timing(paths: list[Path]) -> None:
    sessions = collections.defaultdict(list)
    for path in paths:
        start, batches, _ = load(path)
        for run in full_runs(batches, start["lanes"]):
            if len(run) < MIN_FORCED_RUN:
                continue
            seconds = [b["seconds"] for b in run]
            log_seconds = [math.log(t) for t in seconds]
            median = statistics.median(seconds)
            slow = [t > SLOW_FACTOR * median for t in seconds]
            lengths, n = [], 0
            for is_slow in [*slow, False]:
                if is_slow:
                    n += 1
                elif n:
                    lengths.append(n)
                    n = 0
            reads = [b.get("host_reads", 0) for b in run]
            sessions[(start["lanes"], run[0]["arm"])].append(
                {
                    "mean_ms": statistics.fmean(seconds) * 1e3,
                    "cv": statistics.pstdev(seconds) / statistics.fmean(seconds),
                    "acf": [autocorrelation(log_seconds, lag) for lag in (1, 2, 4, 8, 16)],
                    "slow_share": sum(t for t, s in zip(seconds, slow, strict=True) if s)
                    / sum(seconds),
                    "slow_run": statistics.fmean(lengths) if lengths else 0.0,
                    "reads": statistics.fmean(reads),
                    "reads_corr": correlation(seconds, reads),
                    "rounds": len(run),
                }
            )
    for (c, k), values in sorted(sessions.items()):

        def avg(name: str, values: list[dict] = values) -> float:
            return statistics.fmean(v[name] for v in values)

        acf = "/".join(f"{statistics.fmean(v['acf'][i] for v in values):.2f}" for i in range(5))
        print(
            f"  C={c:2d} k={k} sessions={len(values):2d} rounds={sum(v['rounds'] for v in values):6d} "
            f"mean={avg('mean_ms'):6.2f}ms cv={avg('cv'):.3f} acf1/2/4/8/16={acf} "
            f"slow>25%: {avg('slow_share'):.1%} run={avg('slow_run'):.2f} reads={avg('reads'):.0f} "
            f"corr(t,reads)={avg('reads_corr'):.2f}"
        )


def recovery(paths: list[Path]) -> None:
    relative = collections.defaultdict(list)
    for path in paths:
        start, batches, _ = load(path)
        for run in full_runs(batches, start["lanes"]):
            steady, since, n = collections.defaultdict(list), [], 0
            for i, batch in enumerate(run):
                n = n + 1 if i and batch["arm"] == run[i - 1]["arm"] else 0
                since.append(n)
                if n >= WINDOW:
                    steady[batch["arm"]].append(batch["seconds"])
            reference = {k: statistics.median(v) for k, v in steady.items() if len(v) >= 2 * WINDOW}
            for batch, n in zip(run, since, strict=True):
                if batch["arm"] in reference and n < WINDOW:
                    relative[(start["lanes"], n)].append(batch["seconds"] / reference[batch["arm"]])
    for c in sorted({c for c, _ in relative}):
        cells = " ".join(
            f"{statistics.fmean(relative[(c, n)]):.3f}({len(relative[(c, n)])})"
            for n in range(WINDOW)
            if relative[(c, n)]
        )
        print(f"  C={c:2d} time/steady by rounds since change 0..{WINDOW - 1}: {cells}")


def switchback(paths: list[Path]) -> None:
    switched, control, inner = (
        collections.defaultdict(list),
        collections.defaultdict(list),
        collections.defaultdict(list),
    )
    lengths = (1, 2, 4)
    for path in paths:
        start, batches, _ = load(path)
        c = start["lanes"]
        for run in full_runs(batches, c):
            t = [math.log(b["seconds"]) for b in run]
            arms = [b["arm"] for b in run]
            for i, j, _ in switchback_windows(run):
                m = j - i + 1
                after = statistics.fmean(t[j + 1 : j + 1 + WINDOW])
                switched[(c, m)].append(after - statistics.fmean(t[i - WINDOW : i]))
                if m >= 2:
                    inner[c].append(t[i] - statistics.fmean(t[i + 1 : j + 1]))
            for m in lengths:
                span, k = 2 * WINDOW + m, 0
                while k + span <= len(run):
                    if len(set(arms[k : k + span])) == 1:
                        after = statistics.fmean(t[k + WINDOW + m : k + span])
                        control[(c, m)].append(after - statistics.fmean(t[k : k + WINDOW]))
                        k += span
                    else:
                        k += 1
    for c in sorted({c for c, _ in switched}):
        cells = []
        for m in lengths:
            s, q = switched.get((c, m), []), control.get((c, m), [])
            if len(s) >= 5 and len(q) >= 5:
                excess = statistics.fmean(s) - statistics.fmean(q)
                se = math.sqrt(statistics.pvariance(s) / len(s) + statistics.pvariance(q) / len(q))
                cells.append(
                    f"m={m}: after/before {math.exp(statistics.fmean(s)):.3f}(n={len(s)}) control "
                    f"{math.exp(statistics.fmean(q)):.3f}(n={len(q)}) excess {100 * excess:+.1f}%±{196 * se:.1f}"
                )
        first = inner.get(c, [])
        tail = (
            f" | B first/later {math.exp(statistics.fmean(first)):.3f}(n={len(first)})"
            if len(first) >= 5
            else ""
        )
        print(f"  C={c:2d} " + "; ".join(cells) + tail)


def common(paths: list[Path]) -> None:
    points = collections.defaultdict(list)
    for path in paths:
        start, batches, _ = load(path)
        c = start["lanes"]
        clean = [b for b in batches if b["c"] == c and b.get("timing") == "clean"]
        median = {}
        for k in {b["arm"] for b in clean}:
            seconds = [b["seconds"] for b in clean if b["arm"] == k]
            if len(seconds) >= 4 * WINDOW:
                median[k] = statistics.median(seconds)
        for run in full_runs(batches, c):
            t = [b["seconds"] for b in run]
            for i, j, a in switchback_windows(run):
                b = run[i]["arm"]
                if a not in median or b not in median:
                    continue
                around = t[i - WINDOW : i] + t[j + 1 : j + 1 + WINDOW]
                points[c].append(
                    (
                        statistics.fmean(math.log(x / median[a]) for x in around),
                        statistics.fmean(math.log(x / median[b]) for x in t[i : j + 1]),
                    )
                )
    for c in sorted(points):
        if len(points[c]) < WINDOW:
            continue
        xs, ys = zip(*points[c], strict=True)
        mx, my = statistics.fmean(xs), statistics.fmean(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        syy = sum((y - my) ** 2 for y in ys)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
        print(
            f"  C={c:2d} n={len(xs):4d} sd(A around)={statistics.pstdev(xs):.3f} sd(B)={statistics.pstdev(ys):.3f} "
            f"slope={sxy / sxx:.2f} r={sxy / math.sqrt(sxx * syy):.2f}"
        )


def reads(paths: list[Path]) -> None:
    samples = collections.defaultdict(list)
    for path in paths:
        start, batches, _ = load(path)
        for run in full_runs(batches, start["lanes"]):
            for batch in run:
                samples[(start["lanes"], batch["arm"])].append(
                    (batch.get("host_reads", 0), batch["seconds"])
                )
    for (c, k), points in sorted(samples.items()):
        if len(points) < MIN_FORCED_RUN:
            continue
        xs, ys = zip(*points, strict=True)
        mx, my = statistics.fmean(xs), statistics.fmean(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        if sxx == 0:
            print(f"  C={c:2d} k={k} rounds={len(xs):6d} no host reads")
            continue
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
        syy = sum((y - my) ** 2 for y in ys)
        slope = sxy / sxx
        print(
            f"  C={c:2d} k={k} rounds={len(xs):6d} mean={my * 1e3:6.2f}ms reads={mx:6.1f} "
            f"slope={slope * 1e6:5.1f}us/read base={(my - slope * mx) * 1e3:6.2f}ms "
            f"r={sxy / math.sqrt(sxx * syy):.2f} read share={slope * mx / my:.2f}"
        )


CHECKS = {
    "history": history,
    "timing": timing,
    "recovery": recovery,
    "switchback": switchback,
    "common": common,
    "reads": reads,
}


def main() -> None:
    if len(sys.argv) < 3 or sys.argv[1] not in CHECKS:
        raise SystemExit(__doc__)
    CHECKS[sys.argv[1]]([Path(p) for p in sys.argv[2:]])


if __name__ == "__main__":
    main()
