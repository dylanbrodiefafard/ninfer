#!/usr/bin/env python3
"""Qualify constrained output of a running ninfer-serve at C concurrent requests per level.

Each level submits C requests at once, cycling through four schema-constrained modes: a JSON
schema with thinking and a reasoning-token budget, the same without thinking, a JSON object
without thinking, and a forced tool call. The schemas are shaped like a news app's: bounded
strings at 120, 500 and 4096 characters, nullable strings with minLength, an enum. Every output
is checked against its schema; the matching unconstrained wave (the same prompts, without
response_format or tools) gives the decode-rate reference. Sampling is the server default
unless --temperature is given. Writes one JSON record per level and wave.

Order: a server with adaptive expert residency moves records toward the traffic it serves, so a
wave's speed depends on what ran before it; switching from other content (a coding-agent loop)
to these news prompts sends a falling share of expert lookups to the host tail over the next
several hundred rounds. Each level therefore first runs `--warmup-rounds` rounds of the same
prompts whose rates are not compared, then `--rounds` measured rounds in counterbalanced order:
constrained first in even rounds, plain first in odd ones (the default two rounds are A B B A).
Warmup waves are still validated and are kept with `"warmup": true`.

Rates: `aggregate_tok_s` is completion tokens over the wave's wall time (prefill and queueing
included); `decode_tok_s` is the server's token-weighted decode rate over the wave's requests
(`usage.prompt_tokens_details.ninfer.decode`: decode tokens over decode time, excluding prefill
and queueing), the figure to compare constrained against unconstrained decode. Each record also
carries the raw `decode_tokens` and `decode_seconds`, so a comparison pools a level's measured
waves of one kind (tokens over seconds) rather than averaging rates. `--kinds constrained` runs
only the constrained waves (for a traced capture).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import threading
import time
from pathlib import Path

STORY = {
    "type": "object",
    "properties": {
        "headline": {"type": "string", "minLength": 1, "maxLength": 120},
        "summary": {"type": "string", "minLength": 1, "maxLength": 500},
        "body": {"type": "string", "minLength": 200, "maxLength": 4096},
        "angle": {"type": ["string", "null"], "minLength": 30},
        "kind": {"enum": ["news_report", "opinion_labeled", "review_or_advice", "other"]},
    },
    "required": ["headline", "summary", "body", "angle", "kind"],
    "additionalProperties": False,
}

TOOL = {
    "type": "function",
    "function": {
        "name": "save_story",
        "description": "Store a news story.",
        "parameters": {
            "type": "object",
            "properties": {
                "headline": {"type": "string"},
                "words": {"type": "integer", "minimum": 1},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["headline", "words"],
        },
    },
}

TOPICS = [
    "a city opening a new public library",
    "a regional train line reopening after floods",
    "a school robotics team winning a national prize",
    "a museum returning artifacts to their country of origin",
    "a coastal town banning single-use plastics",
    "a hospital piloting four-day work weeks for nurses",
]


def check_schema(value, schema, path="$"):
    """Validate the subset of JSON Schema the waves use; returns a list of violations."""
    errors = []
    if "enum" in schema:
        return [] if value in schema["enum"] else [f"{path}: not in enum"]
    types = schema.get("type")
    types = [types] if isinstance(types, str) else types
    kinds = {"string": str, "integer": int, "array": list, "object": dict, "null": type(None)}
    if types and not any(
        isinstance(value, kinds[t]) and not (t == "integer" and isinstance(value, bool))
        for t in types
    ):
        return [f"{path}: type {type(value).__name__} not in {types}"]
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            errors.append(f"{path}: shorter than minLength")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: longer than maxLength")
    if isinstance(value, int) and "minimum" in schema and value < schema["minimum"]:
        errors.append(f"{path}: below minimum")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}: missing {key}")
        properties = schema.get("properties", {})
        for key, item in value.items():
            if key in properties:
                errors.extend(check_schema(item, properties[key], f"{path}.{key}"))
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}: unexpected {key}")
    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            errors.extend(check_schema(item, schema["items"], f"{path}[{index}]"))
    return errors


def request_body(mode: str, index: int, constrained: bool, args) -> dict:
    topic = TOPICS[index % len(TOPICS)]
    body: dict = {"model": "deepseek", "seed": 7000 + index, "max_tokens": args.max_tokens}
    if args.temperature is not None:
        body["temperature"] = args.temperature
    if mode == "tool":
        body["messages"] = [
            {
                "role": "user",
                "content": f"Draft a one-paragraph news story about {topic} and save it with the save_story tool.",
            }
        ]
        if constrained:
            body["tools"] = [TOOL]
        return body
    body["messages"] = [
        {
            "role": "user",
            "content": f"Write a news story about {topic}. Reply only with a JSON object with the fields headline, summary, body, angle (null or at least 30 characters) and kind.",
        }
    ]
    body["enable_thinking"] = mode == "json_thinking"
    if mode == "json_thinking":
        body["thinking_token_budget"] = args.thinking_budget
    if constrained:
        body["response_format"] = (
            {"type": "json_object"}
            if mode == "json_object"
            else {
                "type": "json_schema",
                "json_schema": {"name": "story", "strict": True, "schema": STORY},
            }
        )
    return body


def validate(mode: str, response: dict) -> list[str]:
    choice = response["choices"][0]
    message = choice["message"]
    if mode == "tool":
        calls = message.get("tool_calls") or []
        problems = (
            []
            if choice["finish_reason"] in ("tool_calls", "stop")
            else [f"finish {choice['finish_reason']}"]
        )
        for call in calls:
            try:
                arguments = json.loads(call["function"]["arguments"])
            except ValueError:
                problems.append("tool arguments are not JSON")
                continue
            if call["function"]["name"] != "save_story":
                problems.append("undeclared tool")
            problems.extend(check_schema(arguments, TOOL["function"]["parameters"]))
        return problems
    if choice["finish_reason"] != "stop":
        return [f"finish {choice['finish_reason']}"]
    try:
        document = json.loads(message["content"])
    except ValueError:
        return ["content is not JSON"]
    if mode == "json_object":
        return [] if isinstance(document, dict) else ["not an object"]
    return check_schema(document, STORY)


def wave(args, level: int, constrained: bool) -> dict:
    modes = ["json_thinking", "json", "json_object", "tool"]
    barrier = threading.Barrier(level)

    def one(index: int) -> dict:
        mode = modes[index % len(modes)]
        connection = http.client.HTTPConnection(args.host, args.port, timeout=3600)
        payload = json.dumps(request_body(mode, index, constrained, args))
        barrier.wait(timeout=60)
        started = time.perf_counter()
        connection.request(
            "POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"}
        )
        response = json.loads(connection.getresponse().read())
        seconds = time.perf_counter() - started
        connection.close()
        if "choices" not in response:
            return {
                "mode": mode,
                "problems": [f"error {response}"],
                "tokens": 0,
                "seconds": seconds,
            }
        problems = validate(mode, response) if constrained else []
        calls = response["choices"][0]["message"].get("tool_calls") or []
        content = response["choices"][0]["message"].get("content") or ""
        timing = (response["usage"].get("prompt_tokens_details") or {}).get("ninfer") or {}
        decode = timing.get("decode") or {}
        return {
            # Line feeds the answer begins with: the framing the grammar admits after reasoning.
            "leading_line_feeds": len(content) - len(content.lstrip("\n")),
            "mode": mode,
            "problems": problems,
            "tool_calls": len(calls),
            "tokens": response["usage"]["completion_tokens"],
            "seconds": seconds,
            "decode_tokens": decode.get("tokens", 0),
            "decode_ms": decode.get("ms", 0.0),
            "ttft_ms": timing.get("ttft_ms"),
        }

    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=level) as pool:
        results = list(pool.map(one, range(level)))
    wall = time.perf_counter() - started
    tokens = sum(r["tokens"] for r in results)
    decode_tokens = sum(r.get("decode_tokens", 0) for r in results)
    decode_seconds = sum(r.get("decode_ms", 0.0) for r in results) / 1000.0
    ttfts = [r["ttft_ms"] / 1000.0 for r in results if r.get("ttft_ms") is not None]
    return {
        "C": level,
        "constrained": constrained,
        "requests": len(results),
        "invalid": [r for r in results if r["problems"]],
        "tool_calls": sum(r.get("tool_calls", 0) for r in results),
        "thinking_leading_line_feeds": sorted(
            r.get("leading_line_feeds", 0) for r in results if r["mode"] == "json_thinking"
        ),
        "tokens": tokens,
        "seconds": round(wall, 2),
        "aggregate_tok_s": round(tokens / wall, 2),
        "per_request_tok_s": round(
            sum(r["tokens"] / r["seconds"] for r in results) / len(results), 2
        ),
        "decode_tokens": decode_tokens,
        "decode_seconds": round(decode_seconds, 4),
        "decode_tok_s": round(decode_tokens / decode_seconds, 2) if decode_seconds else None,
        "ttft_s_mean": round(sum(ttfts) / len(ttfts), 3) if ttfts else None,
        "ttft_s_max": round(max(ttfts), 3) if ttfts else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8012)
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 4, 8, 12])
    parser.add_argument(
        "--rounds",
        type=int,
        default=2,
        help="measured rounds per level, each one wave per kind in alternating order",
    )
    parser.add_argument(
        "--warmup-rounds",
        type=int,
        default=1,
        help="rounds per level before the measured ones, settling adaptive expert residency",
    )
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--thinking-budget", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument(
        "--kinds",
        choices=("both", "constrained", "plain"),
        default="both",
        help="which waves to run at each level",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1 or args.warmup_rounds < 0:
        parser.error("--rounds must be at least 1 and --warmup-rounds at least 0")
    kinds = {"both": (True, False), "constrained": (True,), "plain": (False,)}[args.kinds]
    records = []
    for level in args.levels:
        for index in range(args.warmup_rounds + args.rounds):
            warmup = index < args.warmup_rounds
            measured = index - args.warmup_rounds
            order = kinds if warmup or measured % 2 == 0 else kinds[::-1]
            for constrained in order:
                record = wave(args, level, constrained) | {
                    "warmup": warmup,
                    "round": index if warmup else measured,
                }
                records.append(record)
                print(
                    json.dumps(
                        {k: v for k, v in record.items() if k != "invalid"}
                        | {"invalid": len(record["invalid"])}
                    ),
                    flush=True,
                )
    args.output.write_text(json.dumps(records, indent=1))
    invalid = sum(len(r["invalid"]) for r in records if r["constrained"])
    print(f"invalid constrained outputs: {invalid}")
    raise SystemExit(1 if invalid else 0)


if __name__ == "__main__":
    main()
