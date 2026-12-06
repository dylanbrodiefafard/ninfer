#!/usr/bin/env python3
"""Side-by-side Markdown comparison of two run_agent_loop.py runs (for example two models).

Each run is a run_agent_loop.py JSON report or a directory of per-level reports `agent-c<C>.json`
(as the acceptance and comparison scripts write them). For every concurrency level either run
measured, it tabulates from the per-turn records:

- task success: successes / tasks overall and per task id;
- tool-call validity: valid calls of all calls, and the malformed counts by kind (unknown tool,
  unparsable arguments, schema-invalid arguments), bad finishes, leaked markup, stream defects,
  HTTP and transport errors;
- turns per task (mean, median);
- TTFT per turn (median, p95) over server-timed turns (OpenAI turns carrying ninfer timings),
  and over all turns, where Anthropic turns contribute client-measured times (mix shown);
- decode tok/s: decode tokens over decode time summed over server-timed turns, and the per-turn
  median over every turn with a rate;
- wall time per task (median, p95, mean) and per level;
- token counts: prompt, cached prompt, completion and reasoning tokens summed over turns (cached
  and reasoning counts come from OpenAI usage only).

A settings table lists the request settings of both runs and the server snapshot each recorded
(model id, engine target, sampler, scheduler load before each level). Request settings that
should match for a fair comparison (task file, tasks per level, seeds, token limits, effort,
temperature, tool format mix, streaming) are flagged when they differ, as are task lists that
differ at a level, settings that differ between one run's levels, and tasks cut by time (their
failure reflects speed, not the work). Percentiles are nearest-rank. A level interrupted before
its report (an unreachable server, an outer timeout) is compared on its finished tasks and marked
partial.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

# Request settings that must match for the two runs to measure the same work.
FAIRNESS_SETTINGS = (
    "task_file",
    "levels",
    "tasks",
    "anthropic_every",
    "max_turns",
    "max_tokens",
    "thinking_budget",
    "temperature",
    "reasoning_effort",
    "seed",
    "stream",
    "task_timeout",
)
# Settings shown for reference; they identify the endpoint rather than the work.
REFERENCE_SETTINGS = ("model", "host", "port", "deadline", "request_timeout")
MALFORMED_KINDS = ("unknown_tool", "unparsable", "schema_invalid")


def nearest_rank(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


class Run:
    """One run's settings, server snapshots and per-level records."""

    def __init__(self, label: str, path: Path) -> None:
        self.label = label
        self.path = path
        reports = (
            [json.loads(p.read_text(encoding="utf-8")) for p in level_files(path)]
            if path.is_dir()
            else [json.loads(path.read_text(encoding="utf-8"))]
        )
        if not reports:
            raise ValueError(f"{path}: no agent-c*.json reports")
        self.settings: dict = reports[0].get("settings", {})
        # Request settings that differ between this run's own per-level reports.
        self.inconsistent = sorted(
            {
                key
                for report in reports[1:]
                for key in FAIRNESS_SETTINGS
                if key not in ("levels", "tasks")
                and report.get("settings", {}).get(key) != self.settings.get(key)
            }
        )
        self.server: dict = {}
        self.records: dict[int, list[dict]] = {}
        self.level_wall_s: dict[int, float] = {}
        self.partial: set[int] = set()
        for report in reports:
            self.server.update(report.get("server", {}))
            for level in report.get("levels", []):
                self.level_wall_s[int(level["C"])] = level["wall_s"]
            for level, records in report.get("records", {}).items():
                self.records[int(level)] = records
            partial = report.get("partial")
            if partial is not None and int(partial["C"]) not in self.records:
                self.records[int(partial["C"])] = partial["records"]
                self.partial.add(int(partial["C"]))
        # The levels and tasks per level as measured, so one multi-level report and per-level
        # reports of the same work compare equal.
        self.settings = dict(self.settings)
        self.settings["levels"] = " ".join(str(level) for level in sorted(self.records))
        self.settings["tasks"] = " ".join(
            str(len(self.records[level])) for level in sorted(self.records)
        )


def level_files(directory: Path) -> list[Path]:
    paths = directory.glob("agent-c*.json")
    return sorted(paths, key=lambda path: int(path.stem.rsplit("-c", 1)[1]))


def level_metrics(records: list[dict], wall_s: float | None) -> dict:
    turns = [turn for record in records for turn in record["turns"]]
    answered = [turn for turn in turns if "transport_error" not in turn]
    calls = [call for turn in answered for call in turn["calls"]]
    malformed = {kind: sum(call["verdict"] == kind for call in calls) for kind in MALFORMED_KINDS}
    timed = [turn for turn in answered if turn.get("decode_ms")]
    decode_seconds = sum(turn["decode_ms"] for turn in timed) / 1000.0
    ttfts = [turn["ttft_s"] for turn in answered if turn.get("ttft_s") is not None]
    server_ttfts = [
        turn["ttft_s"]
        for turn in answered
        if turn.get("ttft_source") == "server" and turn.get("ttft_s") is not None
    ]
    task_walls = [record["wall_s"] for record in records if record["end"] != "skipped"]
    turns_per_task = [len(record["turns"]) for record in records if record["end"] != "skipped"]

    def total(key: str) -> int | None:
        values = [turn[key] for turn in answered if turn.get(key) is not None]
        return sum(values) if values else None

    successes = sum(bool(record.get("success")) for record in records)
    return {
        "tasks": len(records),
        "successes": successes,
        "success_rate": successes / len(records) if records else None,
        "calls": len(calls),
        "valid_calls": sum(call["verdict"] == "valid" for call in calls),
        **malformed,
        "malformed_calls": sum(malformed.values()),
        "bad_finish": sum(
            not turn["finish_ok"]
            for turn in answered
            if turn["status"] == 200 and turn["error"] is None
        ),
        "leaked_tags": sum(turn["leaked"] for turn in answered),
        "protocol_defects": sum(len(turn["defects"]) for turn in answered),
        "http_errors": sum(turn["status"] != 200 or turn["error"] is not None for turn in answered),
        "transport_errors": len(turns) - len(answered),
        "skipped": sum(record["end"] == "skipped" for record in records),
        "turns": len(turns),
        "turns_per_task_mean": mean(turns_per_task),
        "turns_per_task_median": median(turns_per_task),
        "ttft_p50_s": median(ttfts),
        "ttft_p95_s": nearest_rank(ttfts, 0.95),
        "server_ttft_p50_s": median(server_ttfts),
        "server_ttft_p95_s": nearest_rank(server_ttfts, 0.95),
        "ttft_server_turns": sum(turn.get("ttft_source") == "server" for turn in answered),
        "ttft_client_turns": sum(turn.get("ttft_source") == "client" for turn in answered),
        "decode_tok_s_weighted": sum(turn["decode_tokens"] for turn in timed) / decode_seconds
        if decode_seconds
        else None,
        "decode_tok_s_turn_p50": median(
            [turn["decode_tok_s"] for turn in answered if turn.get("decode_tok_s")]
        ),
        "task_wall_p50_s": median(task_walls),
        "task_wall_p95_s": nearest_rank(task_walls, 0.95),
        "task_wall_mean_s": mean(task_walls),
        "level_wall_s": wall_s,
        "prompt_tokens": total("prompt_tokens"),
        "cached_prompt_tokens": total("cached_prompt_tokens"),
        "completion_tokens": total("completion_tokens"),
        "reasoning_tokens": total("reasoning_tokens"),
        "ends": sorted_counts(record["end"] for record in records),
    }


def sorted_counts(values) -> str:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return ", ".join(f"{key} {counts[key]}" for key in sorted(counts))


def per_task(records: list[dict]) -> dict[str, dict]:
    tasks: dict[str, dict] = {}
    for record in records:
        entry = tasks.setdefault(
            record["task"], {"runs": 0, "successes": 0, "turns": [], "wall": []}
        )
        entry["runs"] += 1
        entry["successes"] += bool(record.get("success"))
        if record["end"] != "skipped":
            entry["turns"].append(len(record["turns"]))
            entry["wall"].append(record["wall_s"])
    return tasks


def fmt(value, digits: int = 2) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def ratio(a, b) -> str:
    """B relative to A, as a factor."""
    if not isinstance(a, int | float) or not isinstance(b, int | float) or not a:
        return ""
    return f"{b / a:.2f}x"


ROWS = (
    ("Task success", lambda m: f"{m['successes']}/{m['tasks']} ({fmt(m['success_rate'])})", None),
    ("Tool calls (valid/all)", lambda m: f"{m['valid_calls']}/{m['calls']}", None),
    ("Malformed calls", lambda m: str(m["malformed_calls"]), None),
    ("- unknown tool", lambda m: str(m["unknown_tool"]), None),
    ("- unparsable arguments", lambda m: str(m["unparsable"]), None),
    ("- schema-invalid arguments", lambda m: str(m["schema_invalid"]), None),
    ("Bad finishes", lambda m: str(m["bad_finish"]), None),
    ("Leaked markup turns", lambda m: str(m["leaked_tags"]), None),
    ("Stream protocol defects", lambda m: str(m["protocol_defects"]), None),
    ("HTTP / transport errors", lambda m: f"{m['http_errors']} / {m['transport_errors']}", None),
    ("Task ends", lambda m: m["ends"], None),
    (
        "Turns per task (mean / median)",
        lambda m: f"{fmt(m['turns_per_task_mean'])} / {fmt(m['turns_per_task_median'], 1)}",
        "turns_per_task_mean",
    ),
    (
        "TTFT per turn p50 (s), server-timed turns",
        lambda m: fmt(m["server_ttft_p50_s"], 3),
        "server_ttft_p50_s",
    ),
    (
        "TTFT per turn p95 (s), server-timed turns",
        lambda m: fmt(m["server_ttft_p95_s"], 3),
        "server_ttft_p95_s",
    ),
    ("TTFT per turn p50 (s), all turns", lambda m: fmt(m["ttft_p50_s"], 3), "ttft_p50_s"),
    ("TTFT per turn p95 (s), all turns", lambda m: fmt(m["ttft_p95_s"], 3), "ttft_p95_s"),
    (
        "TTFT source (server / client turns)",
        lambda m: f"{m['ttft_server_turns']} / {m['ttft_client_turns']}",
        None,
    ),
    (
        "Decode tok/s (token-weighted, server-timed)",
        lambda m: fmt(m["decode_tok_s_weighted"], 1),
        "decode_tok_s_weighted",
    ),
    (
        "Decode tok/s (per-turn p50)",
        lambda m: fmt(m["decode_tok_s_turn_p50"], 1),
        "decode_tok_s_turn_p50",
    ),
    ("Task wall p50 (s)", lambda m: fmt(m["task_wall_p50_s"], 1), "task_wall_p50_s"),
    ("Task wall p95 (s)", lambda m: fmt(m["task_wall_p95_s"], 1), "task_wall_p95_s"),
    ("Task wall mean (s)", lambda m: fmt(m["task_wall_mean_s"], 1), "task_wall_mean_s"),
    ("Level wall (s)", lambda m: fmt(m["level_wall_s"], 1), "level_wall_s"),
    ("Prompt tokens (sum)", lambda m: fmt(m["prompt_tokens"]), "prompt_tokens"),
    ("Cached prompt tokens (sum, OpenAI turns)", lambda m: fmt(m["cached_prompt_tokens"]), None),
    ("Completion tokens (sum)", lambda m: fmt(m["completion_tokens"]), "completion_tokens"),
    (
        "Reasoning tokens (sum, OpenAI turns)",
        lambda m: fmt(m["reasoning_tokens"]),
        "reasoning_tokens",
    ),
)


def server_line(run: Run, level: int) -> str:
    snapshot = run.server.get(f"before-c{level}") or {}
    metrics = snapshot.get("metrics") or {}
    scheduler = metrics.get("scheduler") or {}
    if not scheduler:
        return "-"
    return f"running {scheduler.get('running', '-')}, waiting {scheduler.get('waiting', '-')}"


def engine_summary(run: Run) -> str:
    snapshot = next(iter(run.server.values()), {}) if run.server else {}
    models = snapshot.get("models") or {}
    ids = ", ".join(item.get("id", "?") for item in models.get("data") or []) or "-"
    engine = (snapshot.get("metrics") or {}).get("engine") or {}
    keys = ("target", "weights_id", "p_less", "greedy", "spec", "kv_dtype", "prefix_reuse")
    parts = [f"{key} {engine[key]}" for key in keys if key in engine]
    return f"models: {ids}" + (f"; {', '.join(parts)}" if parts else "")


def task_lists(run: Run, level: int) -> list[str]:
    return [record["task"] for record in sorted(run.records[level], key=lambda r: r["index"])]


def compare(a: Run, b: Run, title: str) -> tuple[str, list[str]]:
    """The Markdown report and its fairness warnings."""
    warnings = [
        f"setting `{key}` differs: {a.settings.get(key)!r} vs {b.settings.get(key)!r}"
        for key in FAIRNESS_SETTINGS
        if a.settings.get(key) != b.settings.get(key)
    ]
    warnings += [
        f"{run.label}: setting `{key}` differs between its levels"
        for run in (a, b)
        for key in run.inconsistent
    ]
    levels = sorted(set(a.records) | set(b.records))
    for level in levels:
        if (
            level in a.records
            and level in b.records
            and task_lists(a, level) != task_lists(b, level)
        ):
            warnings.append(f"C{level}: the task lists differ")
        for run in (a, b):
            if level not in run.records:
                warnings.append(f"C{level}: {run.label} has no records")
            elif level in run.partial:
                warnings.append(
                    f"C{level}: {run.label} is partial (the level was interrupted before its report)"
                )
            else:
                # A task cut by its time budget or the level deadline fails on speed, not on its
                # work; flag it so the success rates are read with that in mind.
                cut = sum(record["end"] in ("timeout", "skipped") for record in run.records[level])
                if cut:
                    warnings.append(
                        f"C{level}: {run.label} has {cut} task(s) cut by time (timeout or skipped)"
                    )

    lines = [f"# {title}", ""]
    lines += [f"A = **{a.label}** (`{a.path}`), B = **{b.label}** (`{b.path}`).", ""]
    lines += ["## Fairness", ""]
    lines += [f"- {warning}" for warning in warnings] or ["- every compared setting matches"]
    lines += ["", "## Settings", "", f"| setting | {a.label} | {b.label} |", "|---|---|---|"]
    for key in FAIRNESS_SETTINGS + REFERENCE_SETTINGS:
        mark = (
            " (differs)"
            if key in FAIRNESS_SETTINGS and a.settings.get(key) != b.settings.get(key)
            else ""
        )
        lines.append(f"| {key}{mark} | {a.settings.get(key, '-')} | {b.settings.get(key, '-')} |")
    lines.append(f"| server | {engine_summary(a)} | {engine_summary(b)} |")

    for level in levels:
        metrics = {
            run.label: level_metrics(run.records[level], run.level_wall_s.get(level))
            for run in (a, b)
            if level in run.records
        }
        lines += ["", f"## C{level}", ""]
        lines.append(
            f"Server load before the level: {a.label} {server_line(a, level)}; "
            f"{b.label} {server_line(b, level)}."
        )
        lines += ["", f"| metric | {a.label} | {b.label} | B/A |", "|---|---|---|---|"]
        ma, mb = metrics.get(a.label), metrics.get(b.label)
        for name, render, key in ROWS:
            ratio_text = ratio(ma[key], mb[key]) if key and ma and mb else ""
            lines.append(
                f"| {name} | {render(ma) if ma else '-'} | {render(mb) if mb else '-'} | {ratio_text} |"
            )
        tasks_a = per_task(a.records.get(level, []))
        tasks_b = per_task(b.records.get(level, []))
        lines += [
            "",
            (
                f"| task | {a.label} success | {b.label} success | {a.label} turns | "
                f"{b.label} turns | {a.label} wall p50 (s) | {b.label} wall p50 (s) |"
            ),
            "|---|---|---|---|---|---|---|",
        ]
        for task in sorted(set(tasks_a) | set(tasks_b)):
            cells = []
            for tasks in (tasks_a, tasks_b):
                entry = tasks.get(task)
                cells.append(f"{entry['successes']}/{entry['runs']}" if entry else "-")
            for tasks in (tasks_a, tasks_b):
                entry = tasks.get(task)
                cells.append(fmt(mean(entry["turns"]), 1) if entry else "-")
            for tasks in (tasks_a, tasks_b):
                entry = tasks.get(task)
                cells.append(fmt(median(entry["wall"]), 1) if entry else "-")
            lines.append(f"| {task} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n", warnings


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--run",
        nargs=2,
        action="append",
        metavar=("LABEL", "PATH"),
        required=True,
        help="a run's label and its report file or directory; give exactly two",
    )
    parser.add_argument("--title", default="Coding-agent comparison")
    parser.add_argument("--output", type=Path, help="Markdown output (default: stdout)")
    args = parser.parse_args()
    if len(args.run) != 2 or args.run[0][0] == args.run[1][0]:
        parser.error("give --run twice with distinct labels")
    runs = [Run(label, Path(path)) for label, path in args.run]
    text, warnings = compare(runs[0], runs[1], args.title)
    if args.output is None:
        sys.stdout.write(text)
    else:
        args.output.write_text(text, encoding="utf-8")
    for warning in warnings:
        print(f"fairness: {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
