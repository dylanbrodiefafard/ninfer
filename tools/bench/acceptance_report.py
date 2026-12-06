#!/usr/bin/env python3
"""Markdown summary of one served acceptance-suite run.

Reads the JSON reports the suite's steps write into one results directory and a baseline file of
previously recorded numbers, and prints one summary table (pass/fail per item, key speeds,
comparison to the baseline) followed by per-level detail tables:

    steps*.jsonl       one {"name", "rc", "seconds", "timeout_s"} line per suite step
    smoke.json         run_p8_smoke.py
    agent-c*.json      run_agent_loop.py, one file per concurrency level (levels are merged)
    constrained-c*.json run_constrained_output.py, one file per level (wave records are merged)
    long_context.json  run_long_context.py
    mask.json          analyze_mask_overlap.py --concurrency ... over the traced captures

The baseline file maps item keys to {"source": text, ...numbers}; see the suite's baseline.json.
An item whose report is missing is "not run"; a step that exited 2 or timed out is a hard
failure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_json(path: Path):
    """A report's JSON, or None when it is missing or truncated (a client killed mid-write)."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load(directory: Path, name: str):
    return read_json(directory / name)


def load_levels(directory: Path, prefix: str) -> list[Path]:
    """Per-level report files `<prefix>-c<C>.json`, ordered by C."""
    paths = directory.glob(f"{prefix}-c*.json")
    return sorted(paths, key=lambda path: int(path.stem.rsplit("-c", 1)[1]))


def load_agent(directory: Path) -> dict | None:
    paths = load_levels(directory, "agent")
    if not paths:
        return None
    merged: dict = {"levels": []}
    for path in paths:
        report = read_json(path) or {"levels": []}
        merged["levels"] += report["levels"]
        if "unreachable" in report:
            merged["unreachable"] = report["unreachable"]
    return merged


def load_constrained(directory: Path) -> list[dict] | None:
    paths = load_levels(directory, "constrained")
    if not paths:
        return None
    return [record for path in paths for record in read_json(path) or []]


def load_steps(directory: Path) -> list[dict]:
    steps = []
    for path in sorted(directory.glob("steps*.jsonl")):
        steps += [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line
        ]
    return steps


def missing_levels(steps: list[dict], prefix: str, present: set[int]) -> list[str]:
    """Levels whose step ran (`<prefix>-c<C>` in the steps log) without a complete report."""
    missing = []
    for step in steps:
        name = step["name"]
        if name.startswith(f"{prefix}-c") and int(name.rsplit("-c", 1)[1]) not in present:
            missing.append(f"{name} (exit {step['rc']}, no complete report)")
    return missing


def flag_missing(row: list[str], missing: list[str]) -> None:
    """A level that ran without a report fails its item, whatever the other levels show."""
    if missing:
        row[1] = "FAIL"
        row[2] = (row[2] + "; " if row[2] else "") + "; ".join(missing)


def verdict(passed: bool | None) -> str:
    return "not run" if passed is None else "PASS" if passed else "FAIL"


def fmt(value, digits: int = 1) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def smoke_row(report, baseline) -> list[str]:
    if report is None:
        return [
            "P8 smoke (OpenAI + Anthropic, stream + plain)",
            "not run",
            "",
            baseline.get("source", ""),
        ]
    checks = ", ".join(f"{name} {verdict(ok)}" for name, ok in report["checks"].items())
    failed = "; failed: " + ", ".join(report["failures"]) if report["failures"] else ""
    return [
        "P8 smoke (OpenAI + Anthropic, stream + plain)",
        verdict(report["pass"]),
        checks + failed,
        baseline.get("source", ""),
    ]


def agent_rows(report, baseline) -> tuple[list[str], list[list[str]]]:
    if report is None:
        return ["Multi-turn agent loop", "not run", "", baseline.get("source", "")], []
    levels = report["levels"]
    passed = bool(levels) and all(level["pass"] for level in levels) and "unreachable" not in report
    key = "; ".join(
        f"C{level['C']}: {level['successes']}/{level['tasks']} solved, "
        f"{level['invalid_calls']} invalid of {level['calls']} calls, "
        f"decode {fmt(level['decode_tok_s_token_weighted'])} tok/s/stream"
        for level in levels
    )
    per_stream = baseline.get("decode_tok_s_per_stream", {})
    compare = baseline.get("source", "") + (
        " (per-stream decode " + ", ".join(f"C{c} {v}" for c, v in per_stream.items()) + ")"
        if per_stream
        else ""
    )
    detail = [
        [
            f"C{level['C']}",
            f"{level['successes']}/{level['tasks']}",
            f"{level['protocols']['openai']}/{level['protocols']['anthropic']}",
            str(level["turns"]),
            f"{level['invalid_calls']} ({level['unparsable']} unparsable, {level['unknown_tool']} unknown, {level['schema_invalid']} schema)",
            f"{level['bad_finish']}/{level['leaked_tags']}/{level['protocol_defects']}/{level['http_errors'] + level['transport_errors']}",
            f"{fmt(level['ttft_s'].get('p50'), 2)} / {fmt(level['ttft_s'].get('p90'), 2)}",
            fmt(level["decode_tok_s_token_weighted"]),
            fmt(level["aggregate_output_tok_s"]),
            fmt(level["prompt_tokens"].get("max"), 0),
            fmt(level["wall_s"], 0),
            verdict(level["pass"]),
        ]
        for level in levels
    ]
    return ["Multi-turn agent loop", verdict(passed), key, compare], detail


def constrained_rows(
    report, mask, baseline, min_ratio: float
) -> tuple[list[list[str]], list[list[str]]]:
    rows: list[list[str]] = []
    detail: list[list[str]] = []
    if report is None:
        rows.append(
            [
                "Constrained output (news schemas + DSML tool)",
                "not run",
                "",
                baseline.get("source", ""),
            ]
        )
    else:
        # A level's measured waves of one kind pool into one rate: tokens over seconds, so a
        # counterbalanced A B B A sequence weighs each wave by its decode time.
        by_level: dict[int, dict[str, dict]] = {}
        for record in report:
            if record["warmup"]:
                continue
            kind = "constrained" if record["constrained"] else "plain"
            pooled = by_level.setdefault(record["C"], {}).setdefault(
                kind,
                {
                    "waves": 0,
                    "tokens": 0,
                    "seconds": 0.0,
                    "decode_tokens": 0,
                    "decode_seconds": 0.0,
                },
            )
            pooled["waves"] += 1
            for key in ("tokens", "seconds", "decode_tokens", "decode_seconds"):
                pooled[key] += record[key]
        # Every constrained wave counts toward validity, warmup waves included.
        invalid_by_level: dict[int, int] = {}
        for record in report:
            if record["constrained"]:
                invalid_by_level[record["C"]] = invalid_by_level.get(record["C"], 0) + len(
                    record["invalid"]
                )
        invalid = sum(invalid_by_level.values())

        def rate(pooled: dict | None, tokens: str, seconds: str) -> float | None:
            if not pooled or not pooled[seconds]:
                return None
            return pooled[tokens] / pooled[seconds]

        ratios = []
        for level, pair in sorted(by_level.items()):
            constrained, plain = pair.get("constrained"), pair.get("plain")
            decode = (
                rate(constrained, "decode_tokens", "decode_seconds"),
                rate(plain, "decode_tokens", "decode_seconds"),
            )
            ratio = decode[0] / decode[1] if decode[0] and decode[1] else None
            ratios.append(ratio)
            recorded = baseline.get("aggregate_constrained_plain", {}).get(str(level), "-")
            detail.append(
                [
                    f"C{level}",
                    f"{(constrained or {}).get('waves', 0)} / {(plain or {}).get('waves', 0)}",
                    f"{fmt(decode[0])} / {fmt(decode[1])}",
                    fmt(ratio, 3),
                    f"{fmt(rate(constrained, 'tokens', 'seconds'))} / {fmt(rate(plain, 'tokens', 'seconds'))}",
                    str(recorded),
                    str(invalid_by_level.get(level, 0)),
                ]
            )
        # Every level needs both kinds measured: a level without a ratio fails the criterion.
        known = [ratio for ratio in ratios if ratio is not None]
        passed = (
            invalid == 0 and bool(ratios) and len(known) == len(ratios) and min(known) >= min_ratio
        )
        rows.append(
            [
                "Constrained output (news schemas + DSML tool)",
                verdict(passed),
                f"{invalid} invalid; constrained/plain decode ratio min {fmt(min(known) if known else None, 3)} (criterion >= {min_ratio})",
                baseline.get("source", ""),
            ]
        )
    if mask is None:
        rows.append(
            ["Mask overlap (nsys, node-traced)", "not run", "", baseline.get("mask_source", "")]
        )
    else:
        key = "; ".join(
            f"C{m.get('C', '?')}: {m['grammar_rounds']} rounds, fill mean {fmt(m['fill_ms'].get('mean'), 2)} / p99 {fmt(m['fill_ms'].get('p99'), 2)} ms, "
            f"slack min {fmt(m['slack_ms'].get('min'), 1)} / p50 {fmt(m['slack_ms'].get('p50'), 1)} ms, {m['late_rounds']} late, {m['speculative_rounds']} speculative"
            for m in mask
        )
        passed = sum(m["grammar_rounds"] for m in mask) > 0 and all(
            m["late_rounds"] == 0 for m in mask
        )
        rows.append(
            [
                "Mask overlap (nsys, node-traced)",
                verdict(passed),
                key,
                baseline.get("mask_source", ""),
            ]
        )
    return rows, detail


def long_context_row(report, baseline) -> list[str]:
    if report is None:
        return ["Long-context needle (32K, 100K)", "not run", "", baseline.get("source", "")]
    key = "; ".join(
        f"{fmt(r.get('prompt_tokens'), 0)} tokens: TTFT {fmt(r.get('ttft_s'), 1)} s, prefill {fmt(r.get('prefill_tok_s'), 0)} tok/s, answer {'correct' if r['pass'] else 'WRONG: ' + '; '.join(r.get('problems', []))}"
        for r in report["results"]
    )
    return [
        "Long-context needle (32K, 100K)",
        verdict(report["pass"]),
        key,
        baseline.get("source", ""),
    ]


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(cell.replace("|", "\\|") for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("results", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--min-decode-ratio", type=float, default=0.9)
    parser.add_argument("--title", default="Served acceptance suite")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    steps = load_steps(args.results)
    agent = load_agent(args.results)
    constrained_records = load_constrained(args.results)
    agent_row, agent_detail = agent_rows(agent, baseline.get("agent", {}))
    flag_missing(
        agent_row,
        missing_levels(steps, "agent", {level["C"] for level in (agent or {}).get("levels", [])}),
    )
    constrained, constrained_detail = constrained_rows(
        constrained_records,
        load(args.results, "mask.json"),
        baseline.get("constrained", {}),
        args.min_decode_ratio,
    )
    flag_missing(
        constrained[0],
        missing_levels(steps, "constrained", {r["C"] for r in constrained_records or []}),
    )
    rows = [
        smoke_row(load(args.results, "smoke.json"), baseline.get("smoke", {})),
        agent_row,
        *constrained,
        long_context_row(load(args.results, "long_context.json"), baseline.get("long_context", {})),
    ]
    # Exit 2 is a client's hard failure; 124 and above are timeouts, kills and refusals.
    hard = [s for s in steps if s["rc"] == 2 or s["rc"] >= 75]
    parts = [f"# {args.title}", ""]
    if baseline.get("server"):
        parts += [f"Server: {baseline['server']}", ""]
    parts += [table(["Item", "Result", "Key numbers", "Last recorded"], rows), ""]
    if steps:
        parts += [
            table(
                ["Step", "Exit", "Minutes", "Timeout (min)"],
                [
                    [
                        s["name"],
                        str(s["rc"]),
                        f"{s['seconds'] / 60:.1f}",
                        f"{s['timeout_s'] / 60:.0f}",
                    ]
                    for s in steps
                ],
            ),
            "",
        ]
        if hard:
            parts += [
                "Hard failure: "
                + ", ".join(s["name"] for s in hard)
                + "; later steps did not run.",
                "",
            ]
    if agent_detail:
        parts += [
            "## Agent loop by concurrency",
            "",
            table(
                [
                    "C",
                    "Solved",
                    "OpenAI/Anthropic",
                    "Turns",
                    "Invalid calls",
                    "Bad finish/leaks/defects/errors",
                    "TTFT p50/p90 (s)",
                    "Decode tok/s/stream",
                    "Aggregate out tok/s",
                    "Max prompt",
                    "Wall (s)",
                    "Result",
                ],
                agent_detail,
            ),
            "",
        ]
    if constrained_detail:
        parts += [
            "## Constrained output by concurrency",
            "",
            table(
                [
                    "C",
                    "Measured waves constrained / plain",
                    "Decode tok/s constrained / plain",
                    "Ratio",
                    "Aggregate tok/s constrained / plain",
                    "Recorded aggregate (baseline)",
                    "Invalid",
                ],
                constrained_detail,
            ),
            "",
        ]
    text = "\n".join(parts)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
