#!/usr/bin/env python3
"""P8 smoke prompts against a running DeepSeek-V4.1-Flash ninfer-serve.

Four checks, each on OpenAI Chat Completions and Anthropic Messages, streaming and not (16
requests, run concurrently):

- codegen: a code-generation task at the default effort (50). The answer's single Python code
  block is written into a sandbox copy of `fixtures/p8_codegen` and must pass its unittest
  module (run as agent_sandbox runs tests: confined, no network, time-limited).
- budget: a reasoning-budget cap of 64 tokens. The final usage must report
  `ninfer.reasoning_limit` with that budget, at most that many used reasoning tokens and a
  forced close whenever the limit was reached, followed by a non-empty answer.
- none: thinking disabled (`reasoning_effort: "none"`, Anthropic `thinking.type: "disabled"`).
  No reasoning may be returned and the answer must be non-empty.
- xhigh: an effort the model does not expose. HTTP 400 before generation, with code
  `reasoning_effort_not_supported` (OpenAI) or an `invalid_request_error` naming the effort
  (Anthropic).

Every generating check also requires HTTP 200, the protocol's natural stop reason, no stream
protocol defects and no DSML, think or special-token markup in the answer. Multi-turn DSML tool
exchanges are covered by run_agent_loop.py. Writes one JSON report; exits 0 when every check
passes, 1 when a check fails, 2 when the server is unreachable or answers with HTTP 5xx.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.bench.agent_sandbox import FIXTURES, Sandbox
from tools.bench.run_agent_loop import LEAK_MARKERS
from tools.bench.serve_client import ChatResult, Endpoint

BUDGET_TOKENS = 64
BUDGET_PROMPT = "How many prime numbers are smaller than 200? Think it through, then answer with the number only."
NONE_PROMPT = "Reply with one short sentence confirming that you are ready."
STOP = {"openai": "stop", "anthropic": "end_turn"}
CODE_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)


def request(protocol: str, stream: bool, check: str, codegen: dict, seed: int) -> dict:
    prompt = {"codegen": codegen["prompt"], "budget": BUDGET_PROMPT}.get(check, NONE_PROMPT)
    body: dict = {
        "model": "deepseek",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 12288 if check == "codegen" else 1024,
        "seed": seed,
        "stream": stream,
    }
    if protocol == "openai":
        if stream:
            body["stream_options"] = {"include_usage": True}
        if check == "budget":
            body["thinking_token_budget"] = BUDGET_TOKENS
        elif check == "none":
            body["reasoning_effort"] = "none"
        elif check == "xhigh":
            body["reasoning_effort"] = "xhigh"
    elif check == "budget":
        body["thinking"] = {"type": "enabled", "budget_tokens": BUDGET_TOKENS}
    elif check == "none":
        body["thinking"] = {"type": "disabled"}
    elif check == "xhigh":
        body["output_config"] = {"effort": "xhigh"}
    return body


def common_problems(protocol: str, result: ChatResult) -> list[str]:
    if result.status != 200 or result.error is not None:
        return [f"HTTP {result.status}: {json.dumps(result.error)[:300]}"]
    problems = [f"defect: {defect}" for defect in result.defects]
    if result.finish_reason != STOP[protocol]:
        problems.append(f"finish {result.finish_reason!r}")
    if result.tool_calls:
        problems.append("unexpected tool call")
    if not result.content.strip():
        problems.append("empty answer")
    if any(marker in result.content for marker in LEAK_MARKERS):
        problems.append("markup leaked into the answer")
    return problems


def reasoning_limit(result: ChatResult) -> dict | None:
    return (result.usage.get("ninfer") or {}).get("reasoning_limit")


def evaluate(
    check: str, protocol: str, result: ChatResult, codegen: dict, sandbox_dir: Path
) -> list[str]:
    if check == "xhigh":
        if result.status != 400:
            return [f"expected HTTP 400, got {result.status}"]
        error = (result.error or {}).get("error") or {}
        if protocol == "openai" and error.get("code") != "reasoning_effort_not_supported":
            return [f"error code {error.get('code')!r}"]
        if protocol == "anthropic" and (
            error.get("type") != "invalid_request_error" or "xhigh" not in error.get("message", "")
        ):
            return [f"error {error!r}"]
        return []
    problems = common_problems(protocol, result)
    if problems and result.status != 200:
        return problems
    if check == "none" and result.reasoning:
        problems.append("reasoning returned with thinking disabled")
    if check == "budget":
        limit = reasoning_limit(result)
        if limit is None:
            problems.append("usage lacks ninfer.reasoning_limit")
        else:
            if limit.get("budget_tokens") != BUDGET_TOKENS:
                problems.append(f"budget_tokens {limit.get('budget_tokens')}")
            if not 0 < limit.get("used_tokens", 0) <= BUDGET_TOKENS:
                problems.append(f"used_tokens {limit.get('used_tokens')}")
            if limit.get("limit_reached") and limit.get("forced_closes", 0) < 1:
                problems.append("limit reached without a forced close")
    if check == "codegen":
        if not result.reasoning:
            problems.append("no reasoning at the default effort")
        blocks = CODE_BLOCK.findall(result.content)
        if len(blocks) != 1:
            problems.append(f"expected one python code block, got {len(blocks)}")
        else:
            sandbox = Sandbox(
                FIXTURES / codegen["project"],
                {"id": "p8-codegen", "edits": [], "score": codegen["score"]},
                sandbox_dir,
            )
            try:
                sandbox.write_file("solution.py", blocks[0])
                run = sandbox.score()
            finally:
                sandbox.remove()
            if not run.passed:
                problems.append("generated code fails its tests: " + run.output[-600:])
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--seed", type=int, default=8800)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--sandbox-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    codegen = json.loads((FIXTURES / "p8_codegen.json").read_text(encoding="utf-8"))
    endpoint = Endpoint(args.host, args.port, 1200.0)
    cases = [
        (check, protocol, stream)
        for check in ("codegen", "budget", "none", "xhigh")
        for protocol in ("openai", "anthropic")
        for stream in (False, True)
    ]

    def run(case: tuple[str, str, bool]) -> dict:
        check, protocol, stream = case
        body = request(protocol, stream, check, codegen, args.seed + cases.index(case))
        try:
            result = (endpoint.chat if protocol == "openai" else endpoint.messages)(body)
        except OSError as error:
            return {
                "check": check,
                "protocol": protocol,
                "stream": stream,
                "unreachable": str(error),
                "problems": [str(error)],
            }
        try:
            problems = evaluate(check, protocol, result, codegen, args.sandbox_dir)
        except Exception as error:  # a harness failure fails this check only
            problems = [f"harness error: {type(error).__name__}: {error}"]
        return {
            "check": check,
            "protocol": protocol,
            "stream": stream,
            "status": result.status,
            "problems": problems,
            "pass": not problems,
            "finish": result.finish_reason,
            "completion_tokens": result.completion_tokens,
            "reasoning_chars": len(result.reasoning),
            "reasoning_limit": reasoning_limit(result),
            "ttft_s": result.server_ttft_s or result.ttft_s,
            "decode_tok_s": result.decode_tok_s,
            "wall_s": round(result.wall_s, 2),
            "content_head": result.content[:400],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(run, cases))
    for result in results:
        print(
            json.dumps(
                {k: result.get(k) for k in ("check", "protocol", "stream", "pass", "problems")}
            ),
            flush=True,
        )
    passed = all(result.get("pass") for result in results)
    hard = any("unreachable" in result or result.get("status", 0) >= 500 for result in results)
    summary = {
        "pass": passed,
        "checks": {
            check: all(r.get("pass") for r in results if r["check"] == check)
            for check in ("codegen", "budget", "none", "xhigh")
        },
        "failures": [
            f"{r['check']}/{r['protocol']}/{'stream' if r['stream'] else 'plain'}"
            for r in results
            if not r.get("pass")
        ],
        "results": results,
    }
    args.output.write_text(json.dumps(summary, indent=1))
    return 2 if hard else 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
