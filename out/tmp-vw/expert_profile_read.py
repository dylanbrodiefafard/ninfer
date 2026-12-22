#!/usr/bin/env python3
"""Tables of an expert_profile.sh results directory.

expert_profile_read.py RESULTS_DIR
"""

import collections
import itertools
import re
import sqlite3
import statistics
import sys
from pathlib import Path

PHASES = ("group", "gate_up", "down", "merge")
CALL = re.compile(r"moe_group|iq_gate_up|iq_down|moe_merge")
STALL = "smsp__pcsamp_warps_issue_stalled_"


def phase(name):
    for key, text in zip(PHASES, ("moe_group", "iq_gate_up", "iq_down", "moe_merge"), strict=True):
        if text in name:
            return key
    return None


def codec(name):
    found = re.search(r"IqLane(\w+?)(?:<(?:\(int\))?(\d)>)?[,>]", name)
    if not found:
        return "?"
    return {"Vq4": f"VQ4B{found[2]}"}.get(found[1], found[1].upper())


def kernels(path):
    """(start, end, name) of every kernel in ns, in start order."""
    base = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    query = (
        "SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
        "JOIN StringIds s ON s.id = k.demangledName ORDER BY k.start"
    )
    return [row for row in base.execute(query) if CALL.search(row[2])]


def calls(rows):
    """Splits the kernels into calls, each beginning with its grouping kernel."""
    found = []
    for row in rows:
        if phase(row[2]) == "group":
            found.append([])
        if found:
            found[-1].append(row)
    return found


def timing(out):
    print("Calls without a profiler, microseconds")
    for schedule in ("mixed", "uniform", "draft", "several"):
        log = out / f"timing-{schedule}.log"
        if log.exists():
            for name, tokens, us in re.findall(
                r"(\S+/\S+) per-expert T=(\d+)\s+([\d.]+) us", log.read_text()
            ):
                print(f"  {schedule:8} T={tokens} {re.sub(r'/[^+]*', '', name):8} {us}")


def timeline(out):
    print(
        "\nTimeline, median microseconds: kernels, gaps before them (negative: overlap), call period"
    )
    print(
        f"  {'':18}"
        + "".join(f"{p:>9}" for p in PHASES)
        + "".join(f"{'>' + p:>9}" for p in PHASES[1:])
        + f"{'>next':>9}{'period':>9}"
    )
    for schedule in ("mixed", "uniform"):
        for tokens in (1, 4):
            path = out / f"timeline-{schedule}-{tokens}.sqlite"
            if not path.exists():
                continue
            samples = collections.defaultdict(lambda: collections.defaultdict(list))
            found = calls(kernels(path))
            for call, following in itertools.pairwise(found):
                if [phase(k[2]) for k in call] != list(PHASES):
                    continue
                table = samples[codec(call[1][2])]
                for key, (begin, end, _) in zip(PHASES, call, strict=True):
                    table[key].append((end - begin) / 1e3)
                for before, after, key in zip(call, call[1:], PHASES[1:], strict=False):
                    table[">" + key].append((after[0] - before[1]) / 1e3)
                # The last call of a graph launch is followed by host work.
                if following[0][0] - call[-1][1] < 20_000:
                    table[">next"].append((following[0][0] - call[-1][1]) / 1e3)
                    table["period"].append((following[0][0] - call[0][0]) / 1e3)
            keys = (*PHASES, *(">" + p for p in PHASES[1:]), ">next", "period")
            for name, table in samples.items():
                cells = "".join(
                    f"{statistics.median(table[k]):9.2f}" if table[k] else f"{'-':>9}" for k in keys
                )
                print(f"  {schedule:8}T={tokens} {name:7}{cells}")


def draft(out):
    path = out / "draft.sqlite"
    if not path.exists():
        return
    print("\nDraft model's kernels in the Op test (T = 1, 8 and 49), microseconds in launch order")
    rows = kernels(path)
    for index, (begin, end, name) in enumerate(rows):
        if "<64" not in name and "(int)64" not in name:
            continue
        if phase(name) == "gate_up":
            down = rows[index + 1] if index + 1 < len(rows) else (0, 0, "")
            kind = "decode" if "decode" in name else "wide"
            print(
                f"  gate_up {(end - begin) / 1e3:7.2f}  down {(down[1] - down[0]) / 1e3:7.2f}  {kind}"
            )


def value(action, name):
    metric = action.metric_by_name(name)
    return float("nan") if metric is None else metric.as_double()


def loop_range(action, pcs):
    """First and last address of the longest backward branch that spans a matrix product."""

    def text_at(pc):
        try:
            return action.sass_by_pc(pc)
        except Exception:
            return ""

    # The first sample is rarely the first instruction, which branch targets may count from.
    first = min(pcs)
    while text_at(first - 16):
        first -= 16
    code = {pc: text for pc in range(first, max(pcs) + 16, 16) if (text := text_at(pc))}
    best = (0, -1)
    products = [pc for pc, text in code.items() if "MMA" in text]
    for pc, text in code.items():
        if "BRA" not in text or not (target := re.search(r"0x([0-9a-f]+)", text)):
            continue
        # A branch names its target relative to the start of the kernel.
        for base in (0, first):
            begin = base + int(target[1], 16)
            longer = begin < pc and pc - begin > best[1] - best[0]
            if longer and any(begin <= product <= pc for product in products):
                best = (begin, pc)
    return best


def stalls(action):
    """Samples by part of the kernel and reason, and the loop's address range."""
    table = collections.defaultdict(collections.Counter)
    metrics = {}
    for name in action.metric_names():
        if name.startswith(STALL) and not name.endswith("not_issued"):
            metric = action.metric_by_name(name)
            if metric.has_correlation_ids():
                ids = metric.correlation_ids()
                metrics[name[len(STALL) :]] = [
                    (ids.as_uint64(i), metric.as_uint64(i)) for i in range(metric.num_instances())
                ]
    pcs = [pc for samples in metrics.values() for pc, _ in samples]
    if not pcs:
        return table
    begin, end = loop_range(action, pcs)
    for reason, samples in metrics.items():
        for pc, count in samples:
            part = "before" if pc < begin or end < 0 else "loop" if pc <= end else "after"
            table[part][reason] += count
    return table


def counters(out):
    reports = sorted(out.glob("counters-*.ncu-rep"))
    if not reports:
        return
    import ncu_report

    print(
        "\nCounters of the second call. Busy: mean and least SM active cycles against the busiest SM."
    )
    for path in reports:
        context = ncu_report.load_report(str(path))
        actions = [
            r.action_by_idx(a)
            for r in (context.range_by_idx(i) for i in range(context.num_ranges()))
            for a in range(r.num_actions())
        ]
        print(f"\n  {path.stem.removeprefix('counters-')}")
        for action in actions[-len(PHASES) :]:
            time = value(action, "gpu__time_duration.sum")
            read = value(action, "dram__bytes_op_read.sum")
            busiest = value(action, "sm__cycles_active.max") or float("nan")
            loads = value(action, "sm__inst_executed_pipe_lsu_mem_shared_cmd_read.sum")
            conflicts = value(action, "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum")
            print(
                f"    {phase(action.name()) or action.name():8} {time / 1e3:7.2f} us"
                f"  DRAM {read / 1e6:6.2f} MB {read / time if time else 0:6.0f} GB/s"
                f"  blocks {value(action, 'sm__ctas_launched.sum'):5.0f}"
                f" ({value(action, 'sm__ctas_launched.min'):.0f}..{value(action, 'sm__ctas_launched.max'):.0f} per SM)"
                f"  busy {value(action, 'sm__cycles_active.avg') / busiest:4.0%}"
                f" / {value(action, 'sm__cycles_active.min') / busiest:4.0%}"
                f"  shared loads {loads:8.0f}, conflicts {conflicts:8.0f}"
            )
            table = stalls(action)
            total = sum(sum(reasons.values()) for reasons in table.values())
            for part in ("before", "loop", "after"):
                if total and (count := sum(table[part].values())):
                    top = ", ".join(
                        f"{reason} {n / total:.0%}" for reason, n in table[part].most_common(4) if n
                    )
                    print(f"             {part:6} {count / total:4.0%} of samples: {top}")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    timing(out)
    timeline(out)
    draft(out)
    counters(out)


main()
