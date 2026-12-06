#!/usr/bin/env python3
"""Long-context sanity for a running ninfer-serve: a needle question over a synthetic agent context.

For each target length (default 32,768 and 102,400 prompt tokens) it builds an OpenAI-format
coding-agent conversation: a system prompt, a task, then assistant turns of read_file calls whose
tool results are deterministic synthetic Python modules (seeded; no external text). One module,
placed at `--depth` of the context, defines the needle constant `RETRY_BUDGET_MS`; others define
look-alike constants. The final user message asks which file defines the needle and its value,
with tools still declared and `tool_choice: "none"`. The answer passes when it names the
needle's file and value. The tool calibrates the module count once with
`/v1/messages/count_tokens` and falls back to 3.2 characters per token when that endpoint is
unavailable; the report gives the measured prompt tokens.

Reported per length: prompt tokens, server TTFT and prefill rate
(`usage.prompt_tokens_details.ninfer`), answer, pass. Exits 0 when every length passes, 1 when
an answer is wrong or a request fails, 2 when the server is unreachable.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.bench.run_agent_loop import LEAK_MARKERS, OPENAI_TOOLS
from tools.bench.serve_client import Endpoint

NEEDLE = "RETRY_BUDGET_MS"
DECOYS = (
    "RETRY_BACKOFF_MS",
    "RETRY_LIMIT",
    "BUDGET_WINDOW_MS",
    "REQUEST_BUDGET_MS",
    "RETRY_JITTER_MS",
)
AREAS = ("billing", "catalog", "gateway", "ingest", "ledger", "notify", "scheduler", "search")
WORDS = (
    "record",
    "batch",
    "window",
    "token",
    "cursor",
    "lease",
    "shard",
    "event",
    "quota",
    "route",
)
CALLS_PER_TURN = 4
SYSTEM_PROMPT = (
    "You are a coding agent investigating a Python service repository. Use the tools to read "
    "files. Answer the user's questions precisely."
)
TASK = (
    "Requests in the gateway sometimes stall for a long time after upstream failures. Read the "
    "service modules to understand the retry and budget configuration before proposing a fix."
)
QUESTION = (
    f"Before you continue: in which file is the constant {NEEDLE} defined, and what is its "
    "integer value? Answer from the files you have already read, without calling tools, in "
    "the form `path: value`."
)


def module_text(rng: random.Random, path: str, needle_value: int | None) -> str:
    """One synthetic module: constants, a dataclass and a few functions."""
    lines = [f'"""{path}: synthetic service module."""', "", "import dataclasses", ""]
    names = rng.sample(DECOYS, 2)
    for name in names:
        lines.append(f"{name} = {rng.randrange(100, 9000)}")
    if needle_value is not None:
        lines.append(f"{NEEDLE} = {needle_value}")
    lines.append("")
    for _ in range(rng.randrange(3, 6)):
        noun, other = rng.sample(WORDS, 2)
        lines += [
            "",
            f"def compute_{noun}_{other}(items, limit={rng.randrange(2, 64)}):",
            f'    """Return the {noun}s whose {other} fits within limit."""',
            "    selected = []",
            "    for item in items:",
            f"        if item.{other} <= limit and item.{noun} is not None:",
            "            selected.append(item)",
            f"    return sorted(selected, key=lambda item: item.{other})[: {rng.randrange(4, 40)}]",
        ]
    noun = rng.choice(WORDS)
    lines += [
        "",
        "",
        "@dataclasses.dataclass",
        f"class {noun.capitalize()}State:",
        "    identifier: str",
        f"    {noun}_count: int = {rng.randrange(0, 9)}",
        f"    retries: int = {rng.randrange(0, 5)}",
    ]
    return "\n".join(lines) + "\n"


def numbered(text: str) -> str:
    return "\n".join(f"{index:4d}  {line}" for index, line in enumerate(text.splitlines(), 1))


def corpus(seed: int, count: int, depth: float) -> tuple[list[tuple[str, str]], str, int]:
    """(path, numbered text) modules plus the needle's path and value."""
    rng = random.Random(seed)
    needle_index = min(count - 1, int(depth * count))
    needle_value = rng.randrange(1000, 9999)
    modules, needle_path = [], ""
    for index in range(count):
        path = f"service/{AREAS[index % len(AREAS)]}/{rng.choice(WORDS)}_{index:03d}.py"
        value = needle_value if index == needle_index else None
        if value is not None:
            needle_path = path
        modules.append((path, numbered(module_text(rng, path, value))))
    return modules, needle_path, needle_value


def conversation(modules: list[tuple[str, str]]) -> list[dict]:
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": TASK},
    ]
    for start in range(0, len(modules), CALLS_PER_TURN):
        batch = modules[start : start + CALLS_PER_TURN]
        ids = [f"call_{start + offset:04d}" for offset in range(len(batch))]
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": path})},
                    }
                    for call_id, (path, _) in zip(ids, batch, strict=True)
                ],
            }
        )
        messages.extend(
            {"role": "tool", "tool_call_id": call_id, "content": text}
            for call_id, (_, text) in zip(ids, batch, strict=True)
        )
    messages.append({"role": "user", "content": QUESTION})
    return messages


def tokens_per_module(endpoint: Endpoint, seed: int) -> float:
    """Average prompt tokens per module, measured on a 64-module sample when possible."""
    modules, _, _ = corpus(seed, 64, 0.5)
    text = "\n".join(text for _, text in modules)
    try:
        status, body = endpoint.post_json(
            "/v1/messages/count_tokens",
            {"model": "deepseek", "messages": [{"role": "user", "content": text}]},
        )
    except OSError:
        status, body = 0, {}
    if status == 200 and isinstance(body.get("input_tokens"), int) and body["input_tokens"] > 0:
        # Each module also carries its tool-call framing and result wrapper, about 40 tokens.
        return body["input_tokens"] / 64 + 40
    return len(text) / 3.2 / 64 + 40


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[32768, 102400])
    parser.add_argument("--depth", type=float, default=0.45)
    parser.add_argument("--seed", type=int, default=3200)
    parser.add_argument("--thinking-budget", type=int, default=1024)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    endpoint = Endpoint(args.host, args.port, 1800.0)
    try:
        per_module = tokens_per_module(endpoint, args.seed)
    except ConnectionError as error:
        args.output.write_text(json.dumps({"pass": False, "unreachable": str(error)}))
        return 2
    results = []
    for length in args.lengths:
        count = max(8, int((length - 300) / per_module))
        modules, needle_path, needle_value = corpus(args.seed + length, count, args.depth)
        body = {
            "model": "deepseek",
            "messages": conversation(modules),
            "tools": OPENAI_TOOLS,
            "tool_choice": "none",
            "max_tokens": args.max_tokens,
            "thinking_token_budget": args.thinking_budget,
            "seed": args.seed,
        }
        try:
            result = endpoint.chat(body)
        except ConnectionError as error:
            results.append({"target_tokens": length, "unreachable": str(error), "pass": False})
            break
        timing = result.server_timing or {}
        answer = result.content.strip()
        problems = []
        if result.status != 200:
            problems.append(f"HTTP {result.status}: {json.dumps(result.error)[:300]}")
        else:
            if Path(needle_path).name not in answer:
                problems.append("answer does not name the needle's file")
            if str(needle_value) not in answer:
                problems.append("answer does not give the needle's value")
            if result.tool_calls or any(marker in answer for marker in LEAK_MARKERS):
                problems.append("tool call or markup in the answer")
            problems += [f"defect: {defect}" for defect in result.defects]
        prefill = timing.get("prefill") or {}
        results.append(
            {
                "target_tokens": length,
                "modules": count,
                "needle": f"{needle_path}: {needle_value}",
                "prompt_tokens": result.usage.get("prompt_tokens"),
                "ttft_s": result.server_ttft_s,
                "prefill_tok_s": prefill.get("tok_s"),
                "prefill_s": (prefill.get("ms") or 0) / 1000.0,
                "decode_tok_s": result.decode_tok_s,
                "answer": answer[:300],
                "problems": problems,
                "pass": not problems,
                "wall_s": round(result.wall_s, 2),
            }
        )
        print(json.dumps(results[-1]), flush=True)
    report = {
        "pass": all(r["pass"] for r in results) and len(results) == len(args.lengths),
        "results": results,
    }
    args.output.write_text(json.dumps(report, indent=1))
    if any("unreachable" in r for r in results):
        return 2
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
