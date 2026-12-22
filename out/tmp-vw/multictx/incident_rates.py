"""Failure rates over served replies: server telemetry plus saved Pi replies. Counts only.

`--arm NAME:FROM:TO:LOG` names one production period in UTC ISO time. LOG is a request.jsonl or, for
a period without one, the server's console log, which lacks stop causes and reasoning-limit
fields. Replies join a JSONL log by response ID; for a console log the period and the served model
name select them. Per-reply rows hold numbers and labels, never text, and stay in the private output.
"""

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from common import tool_call_valid
from signals import cycle, text_signals

LONG = (8192, 16384)
START = re.compile(r"\[req (\d+)\] \S+ (?:stream|non-stream) .* tools=(\d+) .* thinking=(on|off)")
DONE = re.compile(r"\[req (\d+)\] done finish=(\w+)(?: stop_cause=(\w+))? .*?\bgen=(\d+)")
RETRY = re.compile(r"\[req (\d+)\] recovery event=retry_triggered cause=(\w+)")
# Reserved template markers. A reply that quotes them on purpose also matches, so hits need a reader.
TEMPLATE = re.compile(r"</?think(?:ing)?>|<[｜|][^<>\n]{1,40}[｜|]>|</?[｜|]DSML[｜|]")
# Pi's own argument failures, in the order tested; everything else is a failed command or a policy.
ARGUMENT_ERRORS = (
    ("schema", re.compile(r"^(?:Validation failed for tool|Invalid arguments for tool)")),
    ("unknown_tool", re.compile(r"^Tool \S+ not found")),
    ("edit_no_match", re.compile(r"Could not find (?:edits\[|the exact text|the old text)")),
    ("edit_ambiguous", re.compile(r"Found \d+ occurrences of ")),
    (
        "edit_invalid",
        re.compile(
            r"No changes made to |oldText must not be empty|overlap in |Edit tool input is invalid"
        ),
    ),
    (
        "bad_path_or_range",
        re.compile(
            r"^(?:ENOENT|EISDIR|ENOTDIR|Path not found|Not a directory|Offset \d+ is beyond)"
        ),
    ),
)


def milliseconds(text):
    return datetime.fromisoformat(text).timestamp() * 1000


def server_jsonl(path):
    rows = {}
    for line in path.open():
        if not line.endswith("\n") or '"event":"throughput"' in line:
            continue
        entry = json.loads(line)
        request = entry.get("request", {})
        if entry["event"] == "recovery" and entry["kind"] == "retry_triggered":
            rows.setdefault(request["id"], Counter())[f"retry:{entry['cause']}"] += 1
        elif entry["event"] in ("request_done", "request_error", "request_rejected"):
            row = rows.setdefault(request["request_id"], Counter())
            result = entry.get("result", {})
            limit = entry.get("reasoning_limit", {})
            row.update(
                tokens=result.get("completion_tokens", 0),
                forced_close=limit.get("forced_closes", 0),
            )
            row.info = dict(
                id=request["request_id"],
                response_id=request.get("response_id"),
                thinking=request["enable_thinking"],
                tools=request["tool_count"],
                stop=result.get("stop_cause") or entry.get("error", {}).get("stop_cause"),
                failed=entry["event"] != "request_done",
                budget=request.get("thinking_token_budget"),
            )
    return [row for row in rows.values() if hasattr(row, "info")]


def server_console(path):
    rows, modes = {}, {}
    for raw in path.open(errors="replace"):
        if "[req " not in raw:
            continue
        # The client object can contain any text, so match only the part before it.
        line = raw.split(" client={", 1)[0]
        if hit := START.search(line):
            modes[hit[1]] = int(hit[2]), hit[3] == "on"
        elif hit := RETRY.search(line):
            rows.setdefault(hit[1], Counter())[f"retry:{hit[2]}"] += 1
        elif hit := DONE.search(line):
            row = rows.setdefault(hit[1], Counter())
            row["tokens"] = int(hit[4])
            tools, thinking = modes[hit[1]]
            row.info = dict(
                id=int(hit[1]),
                response_id=None,
                thinking=thinking,
                tools=tools,
                stop=hit[3],
                failed=False,
                budget=None,
            )
    # A request without a done line failed or was cancelled.
    for key, (tools, thinking) in modes.items():
        row = rows.setdefault(key, Counter())
        if not hasattr(row, "info"):
            row.info = dict(
                id=int(key),
                response_id=None,
                thinking=thinking,
                tools=tools,
                stop=None,
                failed=True,
                budget=None,
            )
    return list(rows.values())


def server_table(rows):
    table = defaultdict(Counter)
    for row in rows:
        info = row.info
        group = f"{'on' if info['thinking'] else 'off'}/{'tools' if info['tools'] else 'no-tools'}"
        cell = table[group]
        cell["requests"] += 1
        cell["failed:" + str(info["stop"])] += info["failed"]
        cell["stop:" + str(info["stop"])] += not info["failed"]
        cell["reasoning_limit_close"] += row["forced_close"] > 0
        for key in row:
            if key.startswith("retry:"):
                cell["requests_with_" + key] += 1
        for limit in LONG:
            cell[f"tokens>={limit}"] += row["tokens"] >= limit
    return {group: {k: v for k, v in cell.items() if v} for group, cell in sorted(table.items())}


def result_text(message):
    content = message.get("content")
    if isinstance(content, str):
        return content[:2000]
    return "".join(p.get("text", "") for p in content or () if p.get("type") == "text")[:2000]


def argument_error(message):
    text = result_text(message)
    return next((label for label, pattern in ARGUMENT_ERRORS if pattern.search(text)), None)


def saved_replies(paths):
    """Yield (path, message, tools, results). Accepts Pi v3 sessions and Pi JSON event logs."""
    for path in paths:
        replies, results, tools = [], {}, {}
        for line in path.open(errors="replace"):
            if not line.startswith(('{"type":"message"', '{"type":"message_end"')):
                continue
            try:
                message = json.loads(line)["message"]
            except ValueError:
                continue
            role = message.get("role")
            if role == "system":
                tools.update((tool["name"], tool) for tool in message.get("toolsAdded") or ())
            elif role == "assistant":
                replies.append((message, list(tools.values())))
            elif role == "toolResult":
                results[message["toolCallId"]] = message
        for message, declared in replies:
            yield path, message, declared, results


def reply_row(message, tools, results):
    blocks = message.get("content") or []
    content = "".join(b["text"] for b in blocks if b["type"] == "text")
    reasoning = "".join(b["thinking"] for b in blocks if b["type"] == "thinking")
    calls = [b for b in blocks if b["type"] == "toolCall"]
    stop = message.get("stopReason")
    finish = {"toolUse": "tool_calls", "length": "length"}.get(stop, "stop")
    flags = text_signals(content, reasoning, finish, None)
    declared = [dict(function=tool) for tool in tools]
    invalid = [
        call
        for call in calls
        if declared
        and not tool_call_valid(
            dict(name=call["name"], arguments=json.dumps(call["arguments"])), declared
        )
    ]
    errors = [results[c["id"]] for c in calls if results.get(c["id"], {}).get("isError")]
    kinds = Counter(argument_error(error) or "other" for error in errors)
    usage = message.get("usage") or {}
    arguments = "\n".join(str(v) for c in calls for v in c["arguments"].values())
    row = dict(
        cycle_reasoning=cycle(reasoning),
        cycle_content=cycle(content),
        cycle_arguments=cycle(arguments),
        response_id=message.get("responseId"),
        timestamp=message["timestamp"],
        stop=stop,
        prompt=sum(usage.get(k) or 0 for k in ("input", "cacheRead", "cacheWrite")),
        output=usage.get("output") or 0,
        reasoning=usage.get("reasoning") or 0,
        content_chars=len(content),
        calls=len(calls),
        calls_answered=sum(c["id"] in results for c in calls),
        calls_schema_invalid=len(invalid),
        tool_errors=len(errors),
        error_kinds=dict(kinds),
        argument_errors=len(errors) - kinds["other"],
        deliberation=flags["deliberation"],
        repetition=flags["s37_repetition"],
        template_text=bool(TEMPLATE.search(content)),
        template_in_arguments=any(
            "DSML" in json.dumps(c["arguments"], ensure_ascii=False) for c in calls
        ),
        empty_stop=stop == "stop" and not content.strip(),
        thinking=message.get("thinkingLevel") not in (None, "off"),
    )
    return row


def reply_table(rows):
    flags = (
        "deliberation",
        "repetition",
        "template_text",
        "template_in_arguments",
        "empty_stop",
        "calls_schema_invalid",
        "argument_errors",
        "tool_errors",
        "cycle_reasoning",
        "cycle_content",
        "cycle_arguments",
    )
    table = {}
    for thinking in (True, False):
        chosen = [row for row in rows if row["thinking"] == thinking]
        if not chosen:
            continue
        cell = dict(replies=len(chosen), stops=Counter(row["stop"] for row in chosen))
        cell |= {f"replies_with_{flag}": sum(bool(row[flag]) for row in chosen) for flag in flags}
        cell["prose_over_200_chars_beside_calls"] = sum(
            row["content_chars"] > 200 and row["calls"] > 0 for row in chosen
        )
        cell["sessions"] = len({row["file"] for row in chosen})
        cell["sessions_with_reasoning_cycle"] = len(
            {row["file"] for row in chosen if row["cycle_reasoning"]}
        )
        cell |= {
            k: sum(row[k] for row in chosen)
            for k in (
                "calls",
                "calls_answered",
                "calls_schema_invalid",
                "tool_errors",
                "argument_errors",
            )
        }
        cell["error_kinds"] = sum((Counter(row["error_kinds"]) for row in chosen), Counter())
        cell |= {f"output>={n}": sum(row["output"] >= n for row in chosen) for n in LONG}
        cell["reasoning>=8192"] = sum(row["reasoning"] >= 8192 for row in chosen)
        ordered = sorted(row["output"] for row in chosen)
        cell["output_median_p99"] = ordered[len(ordered) // 2], ordered[len(ordered) * 99 // 100]
        prompts = sorted(row["prompt"] for row in chosen)
        cell["prompt_median"] = prompts[len(prompts) // 2]
        table["on" if thinking else "off"] = cell
    return table


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", action="append", required=True, metavar="NAME|FROM|TO|LOG")
    parser.add_argument("--model", action="append", required=True, help="Served model names in Pi")
    parser.add_argument("--sessions", nargs="+", type=Path, required=True, help="NAME=DIR groups")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(os.environ["PI_WORKER_ROOT"]).resolve(strict=True)
    if root.name != "private" or not args.output.resolve().is_relative_to(root):
        parser.exit(1, "output must stay under PI_WORKER_ROOT\n")
    arms = []
    for spec in args.arm:
        name, start, end, log = spec.split("|")
        rows = []
        if log:
            rows = (server_jsonl if log.endswith(".jsonl") else server_console)(Path(log))
        known = {row.info["response_id"]: row.info for row in rows if row.info["response_id"]}
        arms.append((name, milliseconds(start), milliseconds(end), rows, known))
    report = {name: dict(server=server_table(rows), replies={}) for name, _, _, rows, _ in arms}
    per_reply = {name: [] for name, *_ in arms}
    seen = set()
    for spec in args.sessions:
        source, _, directory = str(spec).partition("=")
        chosen = {name: [] for name, *_ in arms}
        for path, message, tools, results in saved_replies(
            sorted(Path(directory).rglob("*.jsonl"))
        ):
            if message.get("model") not in args.model:
                continue
            identity = message.get("responseId") or (str(path), message["timestamp"])
            for name, start, end, _, known in arms:
                info = known.get(message.get("responseId"))
                if identity in seen or not start <= message["timestamp"] < end:
                    continue
                if known and info is None and message.get("stopReason") not in ("error", "aborted"):
                    continue
                seen.add(identity)
                row = reply_row(message, tools, results)
                row |= dict(source=source, file=str(path), request_id=info and info["id"])
                if info:
                    row["thinking"] = info["thinking"]
                chosen[name].append(row)
        for name, rows in chosen.items():
            per_reply[name] += rows
            if rows:
                report[name]["replies"][source] = reply_table(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "rates.json").write_text(json.dumps(report, indent=1) + "\n")
    (args.output / "replies.json").write_text(json.dumps(per_reply) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
