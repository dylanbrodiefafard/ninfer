#!/usr/bin/env python3
"""Synthetic multi-turn coding-agent benchmark against a running OpenAI/Anthropic-compatible server.

Each task is a small fix-the-bug or add-a-function exercise over the bundled fixture project
(`fixtures/agent_project`, tasks in `fixtures/agent_tasks.json`). Every task runs in its own
temporary sandbox (see agent_sandbox.py) where the model's read_file, list_dir, write_file,
grep and run_tests calls execute for real, so the model sees genuine tool results. A task ends
when the model answers without a tool call, at the turn cap, at its time limit or on an HTTP
error; it succeeds when the task's score modules pass against the pristine test files.

At each concurrency level C, C workers run that level's tasks from a shared queue. Tasks use
the OpenAI Chat Completions tool format, except every `--anthropic-every`-th task, which uses
Anthropic Messages tools. Assistant reasoning is returned in history, as DeepSeek's tool loop
expects (the server keeps reasoning when tools are declared). `--model` names the served model id;
`--temperature` and `--reasoning-effort`, when given, are sent with every request (OpenAI
`reasoning_effort`, Anthropic `output_config.effort`), so two servers can be compared under the
same request settings (compare_agent_runs.py). The report records the server's /v1/models and, for
ninfer-serve, its /metrics.json engine settings and scheduler load before and after each level.

Per turn it records validity (every call names a declared tool with JSON-object arguments valid
against its schema; the finish reason matches the presence of calls; no DSML, think or special
token markup leaks into answer text or arguments; no stream protocol defect), the server TTFT
and decode rate when the response carries `prompt_tokens_details.ninfer` (OpenAI), and the
client-side TTFT and decode rate otherwise (Anthropic). Invalid calls get an error tool result,
as a real agent would return. Writes one JSON report; exits 0 when every level passes, 1 when a
level fails its criteria, 2 when the server cannot be reached.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.bench.agent_sandbox import TOOL_SCHEMAS, TOOL_SPECS, Sandbox, load_tasks
from tools.bench.run_constrained_output import check_schema
from tools.bench.serve_client import ChatResult, Endpoint

SYSTEM_PROMPT = (
    "You are a coding agent working in a small Python repository called minikit. Use the tools to "
    "inspect files, change them with write_file (always the complete new file content) and run "
    "the tests. Keep changes minimal and do not edit the tests. When the task is complete and the "
    "tests pass, reply with a short summary and no tool call."
)
# Markup that must never appear in answer text or tool arguments: think tags, DeepSeek's DSML call
# framing and special-token spellings, and the Qwen3.6-family tool-call tags and turn tokens. One
# set serves every model, so a comparison applies the same check to both.
LEAK_MARKERS = (
    "｜DSML｜",
    "<think>",
    "</think>",
    "<｜",
    "<tool_call>",
    "</tool_call>",
    "<|im_start|>",
    "<|im_end|>",
)
OPENAI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": spec["name"],
            "description": spec["description"],
            "parameters": spec["parameters"],
        },
    }
    for spec in TOOL_SPECS
]
ANTHROPIC_TOOLS = [
    {"name": spec["name"], "description": spec["description"], "input_schema": spec["parameters"]}
    for spec in TOOL_SPECS
]
CALL_FINISH = {"openai": "tool_calls", "anthropic": "tool_use"}
STOP_FINISH = {"openai": "stop", "anthropic": "end_turn"}


class ServerUnreachable(Exception):
    """The server refused or dropped the connection: no further level can run."""


def classify_call(name: str, arguments: str) -> tuple[str, dict | None]:
    """('valid' | 'unknown_tool' | 'unparsable' | 'schema_invalid', parsed arguments or None)."""
    if name not in TOOL_SCHEMAS:
        return "unknown_tool", None
    try:
        parsed = json.loads(arguments)
    except ValueError:
        return "unparsable", None
    if not isinstance(parsed, dict):
        return "unparsable", None
    if check_schema(parsed, TOOL_SCHEMAS[name]):
        return "schema_invalid", parsed
    return "valid", parsed


def leaked(result: ChatResult) -> bool:
    texts = [result.content, *(call.arguments for call in result.tool_calls)]
    return any(marker in text for text in texts for marker in LEAK_MARKERS)


class Conversation:
    """Request bodies and history for one task in one protocol."""

    def __init__(self, protocol: str, prompt: str, args, seed: int) -> None:
        self.protocol = protocol
        self.args = args
        self.seed = seed
        if protocol == "openai":
            self.messages: list[dict] = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]
        else:
            self.messages = [{"role": "user", "content": prompt}]

    def body(self, turn: int) -> dict:
        body: dict = {
            "model": self.args.model,
            "messages": self.messages,
            "max_tokens": self.args.max_tokens,
            "seed": self.seed + turn,
            "stream": self.args.stream,
        }
        if self.args.temperature is not None:
            body["temperature"] = self.args.temperature
        if self.protocol == "openai":
            body["tools"] = OPENAI_TOOLS
            body["thinking_token_budget"] = self.args.thinking_budget
            if self.args.reasoning_effort is not None:
                body["reasoning_effort"] = self.args.reasoning_effort
            if self.args.stream:
                body["stream_options"] = {"include_usage": True}
        else:
            body["system"] = SYSTEM_PROMPT
            body["tools"] = ANTHROPIC_TOOLS
            body["thinking"] = {"type": "enabled", "budget_tokens": self.args.thinking_budget}
            if self.args.reasoning_effort is not None:
                body["output_config"] = {"effort": self.args.reasoning_effort}
        return body

    def append(self, result: ChatResult, tool_results: list[tuple[str, str, bool]]) -> None:
        """Add the assistant turn and its (call id, text, is_error) tool results."""
        if self.protocol == "openai":
            message: dict = {"role": "assistant", "content": result.content or None}
            if result.reasoning:
                message["reasoning_content"] = result.reasoning
            if result.tool_calls:
                message["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": call.arguments},
                    }
                    for call in result.tool_calls
                ]
            self.messages.append(message)
            self.messages.extend(
                {"role": "tool", "tool_call_id": call_id, "content": text}
                for call_id, text, _ in tool_results
            )
            return
        blocks: list[dict] = []
        if result.reasoning:
            blocks.append(
                {
                    "type": "thinking",
                    "thinking": result.reasoning,
                    "signature": result.reasoning_signature or "unsigned",
                }
            )
        if result.content:
            blocks.append({"type": "text", "text": result.content})
        for call in result.tool_calls:
            try:
                arguments = json.loads(call.arguments)
            except ValueError:
                arguments = {}
            blocks.append(
                {
                    "type": "tool_use",
                    "id": call.id,
                    "name": call.name,
                    "input": arguments if isinstance(arguments, dict) else {},
                }
            )
        self.messages.append({"role": "assistant", "content": blocks})
        if tool_results:
            self.messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": call_id,
                            "content": text,
                            "is_error": is_error,
                        }
                        for call_id, text, is_error in tool_results
                    ],
                }
            )


def run_task(
    endpoint: Endpoint, project: Path, task: dict, index: int, args, deadline: float
) -> dict:
    """Run one task until it ends, its time budget or the level deadline (perf_counter time).

    The budget bounds each request's socket timeout too, and no tool runs past it, so after the
    deadline a task needs at most its score run (TEST_TIMEOUT_S) and sandbox cleanup. A harness
    failure inside the task (an unexpected exception from sandbox setup, tool execution,
    scoring or cleanup) ends only that task, recorded as `harness_error`; an unreachable server
    propagates.
    """
    protocol = (
        "anthropic"
        if args.anthropic_every and index % args.anthropic_every == args.anthropic_every - 1
        else "openai"
    )
    conversation = Conversation(protocol, task["prompt"], args, args.seed + 1000 * index)
    record: dict = {"task": task["id"], "index": index, "protocol": protocol, "turns": []}
    started = time.perf_counter()
    stop_at = min(started + args.task_timeout, deadline)
    end = "turn_cap"
    sandbox = None
    try:
        sandbox = Sandbox(project, task, args.sandbox_dir)
        for turn in range(args.max_turns):
            remaining = stop_at - time.perf_counter()
            if remaining <= 0:
                end = "timeout"
                break
            body = conversation.body(turn)
            send = endpoint.chat if protocol == "openai" else endpoint.messages
            try:
                result = send(body, min(args.request_timeout, remaining))
            except ConnectionError as error:
                raise ServerUnreachable(str(error)) from error
            except TimeoutError as error:
                if time.perf_counter() >= stop_at:
                    end = "timeout"  # the task's budget ran out inside this request
                    break
                record["turns"].append({"turn": turn, "transport_error": str(error)})
                end = "transport_error"
                break
            except OSError as error:
                record["turns"].append({"turn": turn, "transport_error": str(error)})
                end = "transport_error"
                break
            entry = turn_record(turn, protocol, result)
            record["turns"].append(entry)
            if result.status != 200 or result.error is not None:
                end = "http_error"
                break
            if not result.tool_calls:
                end = "answered" if result.finish_reason == STOP_FINISH[protocol] else "bad_finish"
                break
            if time.perf_counter() >= stop_at:
                end = "timeout"
                break
            tool_results = []
            for call, verdict in zip(result.tool_calls, entry["calls"], strict=True):
                if verdict["verdict"] == "valid":
                    text = sandbox.call(call.name, json.loads(call.arguments))
                    tool_results.append((call.id, text, text.startswith("error: ")))
                else:
                    tool_results.append(
                        (call.id, f"error: invalid tool call ({verdict['verdict']})", True)
                    )
            conversation.append(result, tool_results)
        score = sandbox.score()
        record["success"] = score.passed
        record["score_output"] = score.output[-2000:]
    except ServerUnreachable:
        raise
    except Exception as error:  # recorded per task; the level's other tasks continue
        end = "harness_error"
        record["success"] = False
        record["harness_error"] = f"{type(error).__name__}: {error}"
    if sandbox is not None and not args.keep_sandboxes:
        try:
            sandbox.remove()
        except OSError as error:
            end = "harness_error"
            record["harness_error"] = f"sandbox removal: {error}"
    record["end"] = end
    record["wall_s"] = round(time.perf_counter() - started, 3)
    return record


def turn_record(turn: int, protocol: str, result: ChatResult) -> dict:
    calls = []
    for call in result.tool_calls:
        verdict, _ = classify_call(call.name, call.arguments)
        calls.append(
            {"name": call.name, "verdict": verdict, "arguments_bytes": len(call.arguments)}
        )
    finish_ok = result.finish_reason == (
        CALL_FINISH[protocol] if result.tool_calls else STOP_FINISH[protocol]
    )
    timing = result.server_timing
    return {
        "turn": turn,
        "status": result.status,
        "error": result.error,
        "finish": result.finish_reason,
        "finish_ok": finish_ok,
        "calls": calls,
        "leaked": leaked(result),
        "defects": result.defects,
        "prompt_tokens": result.usage.get("prompt_tokens", result.usage.get("input_tokens")),
        "cached_prompt_tokens": (result.usage.get("prompt_tokens_details") or {}).get(
            "cached_tokens"
        ),
        "completion_tokens": result.completion_tokens,
        "reasoning_tokens": (result.usage.get("completion_tokens_details") or {}).get(
            "reasoning_tokens"
        ),
        "ttft_s": result.server_ttft_s if timing else result.ttft_s,
        "ttft_source": "server" if timing else "client",
        "client_ttft_s": result.ttft_s,
        "decode_tok_s": result.decode_tok_s,
        "decode_tokens": timing["decode"]["tokens"]
        if timing
        else max(result.completion_tokens - 1, 0),
        "decode_ms": timing["decode"]["ms"] if timing else None,
        "wall_s": round(result.wall_s, 3),
    }


def server_snapshot(endpoint: Endpoint) -> dict:
    """The server's /v1/models list and, from ninfer-serve's /metrics.json, its engine settings
    (sampler, model, speculation) and scheduler load; a missing or failing route is recorded as
    its error, since other OpenAI-compatible servers need not provide it."""
    snapshot: dict = {"unix_s": round(time.time(), 3)}
    for key, path in (("models", "/v1/models"), ("metrics", "/metrics.json")):
        try:
            status, data = endpoint.get(path)
        except OSError as error:
            snapshot[key] = {"error": f"{type(error).__name__}: {error}"}
            continue
        try:
            payload = json.loads(data) if status == 200 else None
        except ValueError:
            payload = None
        if payload is None:
            snapshot[key] = {"error": f"HTTP {status}" if status != 200 else "not JSON"}
        elif key == "metrics":
            snapshot[key] = {
                part: payload.get(part) for part in ("engine", "scheduler") if part in payload
            }
        else:
            snapshot[key] = payload
    return snapshot


def quantiles(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    ordered = sorted(values)

    def pick(q: float) -> float:
        return round(ordered[min(len(ordered) - 1, int(q * len(ordered)))], 3)

    return {
        "n": len(ordered),
        "mean": round(statistics.fmean(ordered), 3),
        "p50": pick(0.5),
        "p90": pick(0.9),
        "max": round(ordered[-1], 3),
    }


def summarize(level: int, records: list[dict], wall_s: float, min_success: float) -> dict:
    turns = [turn for record in records for turn in record["turns"]]
    answered = [turn for turn in turns if "transport_error" not in turn]
    calls = [call for turn in answered for call in turn["calls"]]
    verdicts = {
        kind: sum(call["verdict"] == kind for call in calls)
        for kind in ("unknown_tool", "unparsable", "schema_invalid")
    }
    counts = {
        "tasks": len(records),
        "successes": sum(record.get("success", False) for record in records),
        "turns": len(turns),
        "calls": len(calls),
        "invalid_calls": sum(verdicts.values()),
        **verdicts,
        "bad_finish": sum(
            not turn["finish_ok"]
            for turn in answered
            if turn["status"] == 200 and turn["error"] is None
        ),
        "leaked_tags": sum(turn["leaked"] for turn in answered),
        "protocol_defects": sum(len(turn["defects"]) for turn in answered),
        # Non-200 responses and errors delivered inside a 200 event stream.
        "http_errors": sum(turn["status"] != 200 or turn["error"] is not None for turn in answered),
        "harness_errors": sum(record["end"] == "harness_error" for record in records),
        "skipped": sum(record["end"] == "skipped" for record in records),
        "transport_errors": len(turns) - len(answered),
        "unfinished": sum(record["end"] in ("turn_cap", "timeout") for record in records),
    }
    weighted = [turn for turn in answered if turn["decode_ms"]]
    decode_tokens = sum(turn["decode_tokens"] for turn in weighted)
    decode_seconds = sum(turn["decode_ms"] for turn in weighted) / 1000.0
    completion_tokens = sum(turn["completion_tokens"] for turn in answered)
    success_rate = counts["successes"] / len(records) if records else 0.0
    failures = [
        f"{key}={counts[key]}"
        for key in (
            "invalid_calls",
            "bad_finish",
            "leaked_tags",
            "protocol_defects",
            "http_errors",
            "transport_errors",
            "harness_errors",
            "skipped",
        )
        if counts[key]
    ]
    if success_rate < min_success:
        failures.append(f"success_rate={success_rate:.2f}<{min_success}")
    return {
        "C": level,
        **counts,
        "success_rate": round(success_rate, 3),
        "protocols": {
            protocol: sum(record["protocol"] == protocol for record in records)
            for protocol in ("openai", "anthropic")
        },
        "ttft_s": quantiles([turn["ttft_s"] for turn in answered if turn["ttft_s"] is not None]),
        "server_ttft_s": quantiles(
            [
                turn["ttft_s"]
                for turn in answered
                if turn["ttft_source"] == "server" and turn["ttft_s"] is not None
            ]
        ),
        "decode_tok_s_per_turn": quantiles(
            [turn["decode_tok_s"] for turn in answered if turn["decode_tok_s"]]
        ),
        "decode_tok_s_token_weighted": round(decode_tokens / decode_seconds, 2)
        if decode_seconds
        else None,
        "prompt_tokens": quantiles(
            [turn["prompt_tokens"] for turn in answered if turn["prompt_tokens"]]
        ),
        "completion_tokens": completion_tokens,
        "aggregate_output_tok_s": round(completion_tokens / wall_s, 2) if wall_s else None,
        "task_wall_s": quantiles([record["wall_s"] for record in records]),
        "wall_s": round(wall_s, 2),
        "pass": not failures,
        "failures": failures,
    }


def run_level(
    endpoint: Endpoint,
    project: Path,
    tasks: list[dict],
    level: int,
    count: int,
    args,
    deadline: float,
    save,
) -> tuple[dict, list[dict]]:
    """Run one level; `save(records)` is called after every finished task (partial report).

    Tasks not started by the deadline are recorded as skipped, which fails the level.
    """
    work = [(index, tasks[index % len(tasks)]) for index in range(count)]
    lock = threading.Lock()
    records: list[dict] = []

    def worker(item: tuple[int, dict]) -> None:
        index, task = item
        if time.perf_counter() >= deadline:
            record = {
                "task": task["id"],
                "index": index,
                "protocol": "-",
                "turns": [],
                "success": False,
                "end": "skipped",
                "wall_s": 0.0,
            }
        else:
            record = run_task(endpoint, project, task, index, args, deadline)
        with lock:
            records.append(record)
            save(records)
        print(
            json.dumps(
                {
                    "C": level,
                    "task": record["task"],
                    "protocol": record["protocol"],
                    "success": record.get("success"),
                    "end": record["end"],
                    "turns": len(record["turns"]),
                    "wall_s": record["wall_s"],
                }
            ),
            flush=True,
        )

    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=level) as pool:
        for future in [pool.submit(worker, item) for item in work]:
            future.result()
    wall = time.perf_counter() - started
    records.sort(key=lambda record: record["index"])
    return summarize(level, records, wall, args.min_success), records


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True, help="the model id sent in every request")
    parser.add_argument(
        "--temperature", type=float, help="sent with every request; omitted: the server default"
    )
    parser.add_argument(
        "--reasoning-effort",
        help="sent with every request (OpenAI reasoning_effort, Anthropic output_config.effort); "
        "omitted: the server's default effort",
    )
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 4, 12])
    parser.add_argument(
        "--tasks",
        type=int,
        nargs="+",
        help="tasks per level (default: max(4, 2 x C) for C < 12, otherwise C)",
    )
    parser.add_argument("--anthropic-every", type=int, default=4, help="0 disables Anthropic tasks")
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=6144)
    parser.add_argument("--thinking-budget", type=int, default=2048)
    parser.add_argument("--task-timeout", type=float, default=600.0, help="seconds per task")
    parser.add_argument(
        "--deadline",
        type=float,
        help="seconds from start after which no task starts and running tasks stop at their "
        "next turn; keep it a few minutes below any outer timeout",
    )
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--seed", type=int, default=2200)
    parser.add_argument("--min-success", type=float, default=0.75)
    parser.add_argument("--no-stream", dest="stream", action="store_false")
    parser.add_argument(
        "--sandbox-dir", type=Path, required=True, help="parent of the per-task sandboxes"
    )
    parser.add_argument("--keep-sandboxes", action="store_true")
    parser.add_argument("--task-file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    counts = args.tasks or [max(4, 2 * level) if level < 12 else level for level in args.levels]
    if len(counts) != len(args.levels) or min(counts) < 1 or min(args.levels) < 1:
        parser.error("--tasks needs one positive count per level")
    project, tasks = load_tasks(args.task_file)
    endpoint = Endpoint(args.host, args.port, args.request_timeout)
    report: dict = {
        "levels": [],
        "records": {},
        "settings": {k: str(v) for k, v in vars(args).items()},
        "server": {},
    }
    code = 0
    deadline = time.perf_counter() + (args.deadline if args.deadline is not None else float("inf"))

    def write(document: dict) -> None:
        # Atomic, so a client killed mid-write leaves the previous complete report.
        staging = args.output.with_name(args.output.name + ".tmp")
        staging.write_text(json.dumps(document, indent=1))
        os.replace(staging, args.output)

    def save_partial(level: int, records: list[dict]) -> None:
        report["partial"] = {"C": level, "records": sorted(records, key=lambda r: r["index"])}
        write(report)

    try:
        for level, count in zip(args.levels, counts, strict=True):
            report["server"][f"before-c{level}"] = server_snapshot(endpoint)
            summary, records = run_level(
                endpoint,
                project,
                tasks,
                level,
                count,
                args,
                deadline,
                lambda records, level=level: save_partial(level, records),
            )
            report.pop("partial", None)
            report["server"][f"after-c{level}"] = server_snapshot(endpoint)
            report["levels"].append(summary)
            report["records"][str(level)] = records
            print(json.dumps(summary), flush=True)
            if not summary["pass"]:
                code = 1
    except ServerUnreachable as error:
        report["unreachable"] = str(error)  # the interrupted level stays under "partial"
        code = 2
    write(report)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
