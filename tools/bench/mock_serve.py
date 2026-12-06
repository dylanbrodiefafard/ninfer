#!/usr/bin/env python3
"""Mock ninfer-serve for CPU dry runs of the served benchmark clients.

It answers OpenAI Chat Completions and Anthropic Messages, streaming and not, plus /health,
/v1/models (one model, `--model-id`), /metrics.json and /v1/messages/count_tokens, rendering canned replies in each protocol's wire
format with ninfer's usage fields. The default responder replays scripted behavior for the
suite's clients:

- agent-loop tasks (requests declaring read_file and friends): a solver that lists the root,
  reads the task's edited file, writes back the fixture's pristine content, runs the score
  module and answers, so a dry run exercises real tool execution and scoring;
- `--inject TASK_ID:KIND` replaces that task's first reply with a malformed one (`unparsable`,
  `unknown_tool`, `schema_invalid`, `leak`, `length`, `no_done`, `bad_chunk`, `http_500`);
- the P8 smoke prompts (the reference solution, budget usage, thinking off, xhigh effort);
- run_constrained_output.py (schema-valid documents and tool calls generated from the schemas);
- run_long_context.py (the needle answer found in the supplied tool results).

The mock never runs model code; every reply is derived from the request and the fixtures.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.bench.agent_sandbox import FIXTURES, load_tasks

MALFORMED = (
    "unparsable",
    "unknown_tool",
    "schema_invalid",
    "leak",
    "length",
    "no_done",
    "bad_chunk",
    "http_500",
)
CHUNK_CHARS = 24


@dataclass
class Reply:
    status: int = 200
    error_code: str = ""
    error_message: str = ""
    content: str = ""
    reasoning: str = ""
    tool_calls: list[tuple[str, str]] = field(default_factory=list)
    finish: str | None = None
    defect: str = ""
    reasoning_limit: dict | None = None


def example(schema: dict):
    """A value valid against the JSON Schema subset the benchmark schemas use."""
    if "enum" in schema:
        return schema["enum"][0]
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), "null")
    if kind == "object":
        return {key: example(value) for key, value in schema.get("properties", {}).items()}
    if kind == "array":
        return [example(schema.get("items", {"type": "string"}))]
    if kind == "integer":
        return max(1, int(schema.get("minimum", 1)))
    if kind == "boolean":
        return True
    if kind == "null":
        return None
    length = max(schema.get("minLength", 0), min(schema.get("maxLength", 40), 40))
    return "x" * length


def budget(body: dict) -> int | None:
    value = body.get("thinking_token_budget")
    if value is None and isinstance(body.get("thinking"), dict):
        value = body["thinking"].get("budget_tokens")
    return value


def thinking_disabled(body: dict) -> bool:
    return (
        body.get("reasoning_effort") == "none"
        or (body.get("thinking") or {}).get("type") == "disabled"
    )


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif block.get("type") == "tool_result":
                parts.append(text_of(block.get("content", "")))
        return "\n".join(parts)
    return ""


class Responder:
    """The default scripted behavior described in the module docstring."""

    def __init__(self, inject: dict[str, str] | None = None) -> None:
        self.project, self.tasks = load_tasks()
        self.inject = inject or {}
        self.codegen = json.loads((FIXTURES / "p8_codegen.json").read_text(encoding="utf-8"))

    def __call__(self, _path: str, body: dict) -> Reply:
        messages = body.get("messages") or []
        first_user = next(
            (text_of(m.get("content")) for m in messages if m.get("role") == "user"), ""
        )
        tool_names = {
            (tool.get("function") or tool).get("name") for tool in body.get("tools") or []
        }
        reasoning = "" if thinking_disabled(body) else "Let me think about this step by step."
        if "read_file" in tool_names and body.get("tool_choice") != "none":
            return self.agent(messages, first_user, reasoning)
        if body.get("tool_choice") == "none" and "RETRY_BUDGET_MS" in text_of(
            messages[-1].get("content")
        ):
            return Reply(content=self.needle(messages), reasoning=reasoning)
        if "save_story" in tool_names:
            schema = next(t["function"]["parameters"] for t in body["tools"])
            return Reply(
                reasoning=reasoning, tool_calls=[("save_story", json.dumps(example(schema)))]
            )
        response_format = body.get("response_format") or {}
        if response_format.get("type") == "json_schema":
            return Reply(
                content=json.dumps(example(response_format["json_schema"]["schema"])),
                reasoning=reasoning,
            )
        if response_format.get("type") == "json_object":
            return Reply(content=json.dumps({"title": "t", "summary": "s"}), reasoning=reasoning)
        reply = Reply(content="Ready.", reasoning=reasoning)
        if "parse_duration" in first_user:
            reply.content = "```python\n" + self.codegen["reference_solution"] + "```\n"
        limit = budget(body)
        if limit is not None and reasoning:
            used = min(limit, 100)
            reply.reasoning_limit = {
                "budget_tokens": limit,
                "used_tokens": used,
                "forced_closes": int(used == limit),
                "budget_retries": 0,
                "limit_reached": used == limit,
            }
        return reply

    def agent(self, messages: list[dict], prompt: str, reasoning: str) -> Reply:
        task = next((t for t in self.tasks if t["prompt"] == prompt), None)
        if task is None:
            return Reply(content="Unknown task.", reasoning=reasoning)
        turn = sum(m.get("role") == "assistant" for m in messages)
        path = task["edits"][0]["path"]
        if turn == 0 and task["id"] in self.inject:
            return self.malformed(self.inject[task["id"]], reasoning)
        if turn == 0:
            return Reply(reasoning=reasoning, tool_calls=[("list_dir", json.dumps({"path": "."}))])
        if turn == 1:
            return Reply(
                reasoning=reasoning, tool_calls=[("read_file", json.dumps({"path": path}))]
            )
        if turn == 2:
            pristine = (self.project / path).read_text(encoding="utf-8")
            return Reply(
                reasoning=reasoning,
                content="I will fix the file.",
                tool_calls=[
                    ("write_file", json.dumps({"path": path, "content": pristine})),
                    ("grep", json.dumps({"pattern": "def ", "glob": "*.py"})),
                ],
            )
        if turn == 3:
            return Reply(
                reasoning=reasoning,
                tool_calls=[("run_tests", json.dumps({"module": task["score"][0]}))],
            )
        return Reply(reasoning=reasoning, content="Fixed the bug; the tests pass.")

    @staticmethod
    def malformed(kind: str, reasoning: str) -> Reply:
        if kind == "unparsable":
            return Reply(reasoning=reasoning, tool_calls=[("read_file", '{"path": "README.md"')])
        if kind == "unknown_tool":
            return Reply(reasoning=reasoning, tool_calls=[("delete_repo", "{}")])
        if kind == "schema_invalid":
            return Reply(reasoning=reasoning, tool_calls=[("read_file", json.dumps({"path": 7}))])
        if kind == "leak":
            return Reply(
                reasoning=reasoning,
                content="<｜DSML｜calls>",
                tool_calls=[("list_dir", json.dumps({"path": "."}))],
            )
        if kind == "length":
            return Reply(reasoning=reasoning, content="I will start by", finish="length")
        if kind == "http_500":
            return Reply(status=500, error_code="internal_error", error_message="mock failure")
        return Reply(
            reasoning=reasoning, tool_calls=[("list_dir", json.dumps({"path": "."}))], defect=kind
        )

    @staticmethod
    def needle(messages: list[dict]) -> str:
        paths = {}
        for message in messages:
            for call in message.get("tool_calls") or []:
                paths[call["id"]] = json.loads(call["function"]["arguments"])["path"]
        for message in messages:
            if message.get("role") == "tool":
                match = re.search(r"RETRY_BUDGET_MS = (\d+)", message["content"])
                if match:
                    return f"{paths[message['tool_call_id']]}: {match.group(1)}"
        return "not found"


def tokens(text: str) -> int:
    return max(1, len(text) // 4)


def openai_usage(body: dict, reply: Reply) -> dict:
    prompt = tokens(json.dumps(body.get("messages")))
    completion = (
        tokens(reply.content + reply.reasoning + "".join(a for _, a in reply.tool_calls)) + 1
    )
    usage = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {
            "cached_tokens": 0,
            "ninfer": {
                "ttft_ms": 100.0,
                "prefill": {"tokens": prompt, "ms": 80.0, "tok_s": prompt / 0.08},
                "decode": {"tokens": completion - 1, "ms": 20.0 * (completion - 1), "tok_s": 50.0},
            },
        },
    }
    if reply.reasoning_limit:
        usage["ninfer"] = {"reasoning_limit": reply.reasoning_limit}
    return usage


def pieces(text: str) -> list[str]:
    return [text[i : i + CHUNK_CHARS] for i in range(0, len(text), CHUNK_CHARS)]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    responder: Responder
    model_id: str

    def log_message(self, _format, *_args) -> None:
        return

    def send_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/health":
            self.send_json(200, {"status": "ok"})
        elif self.path == "/v1/models":
            self.send_json(
                200,
                {"object": "list", "data": [{"id": self.model_id, "object": "model"}]},
            )
        elif self.path == "/metrics.json":
            self.send_json(
                200,
                {
                    "engine": {"model_id": self.model_id, "p_less": "true", "target": "mock"},
                    "scheduler": {"decode_rounds": 0, "running": 0, "waiting": 0},
                    "speculative": {},
                },
            )
        else:
            self.send_json(404, {"error": {"message": "not found"}})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/messages/count_tokens":
            self.send_json(200, {"input_tokens": tokens(json.dumps(body.get("messages")))})
            return
        anthropic = self.path == "/v1/messages"
        if not anthropic and self.path != "/v1/chat/completions":
            self.send_json(404, {"error": {"message": "not found"}})
            return
        reply = self.responder(self.path, body)
        if reply.status != 200:
            if anthropic:
                kind = "invalid_request_error" if reply.status == 400 else "api_error"
                self.send_json(
                    reply.status,
                    {"type": "error", "error": {"type": kind, "message": reply.error_message}},
                )
            else:
                self.send_json(
                    reply.status,
                    {
                        "error": {
                            "message": reply.error_message,
                            "type": "invalid_request_error",
                            "code": reply.error_code,
                        }
                    },
                )
            return
        if anthropic:
            self.anthropic(body, reply)
        else:
            self.openai(body, reply)

    def openai(self, body: dict, reply: Reply) -> None:
        finish = reply.finish or ("tool_calls" if reply.tool_calls else "stop")
        usage = openai_usage(body, reply)
        calls = [
            {
                "id": f"call_{i}",
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
            for i, (name, arguments) in enumerate(reply.tool_calls)
        ]
        if not body.get("stream"):
            message: dict = {"role": "assistant", "content": reply.content or None}
            if reply.reasoning:
                message["reasoning_content"] = reply.reasoning
            if calls:
                message["tool_calls"] = calls
            self.send_json(
                200,
                {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                    "usage": usage,
                },
            )
            return
        events = [{"choices": [{"index": 0, "delta": {"role": "assistant"}}]}]
        events += [
            {"choices": [{"index": 0, "delta": {"reasoning_content": p}}]}
            for p in pieces(reply.reasoning)
        ]
        events += [
            {"choices": [{"index": 0, "delta": {"content": p}}]} for p in pieces(reply.content)
        ]
        for index, call in enumerate(calls):
            start = {
                "index": index,
                "id": call["id"],
                "type": "function",
                "function": {"name": call["function"]["name"], "arguments": ""},
            }
            events.append({"choices": [{"index": 0, "delta": {"tool_calls": [start]}}]})
            events += [
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [{"index": index, "function": {"arguments": p}}]
                            },
                        }
                    ]
                }
                for p in pieces(call["function"]["arguments"])
            ]
        events.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
        if (body.get("stream_options") or {}).get("include_usage"):
            events.append({"choices": [], "usage": usage})
        lines = [f"data: {json.dumps(event)}\n\n" for event in events]
        if reply.defect == "bad_chunk":
            lines.insert(1, "data: {not json\n\n")
        if reply.defect != "no_done":
            lines.append("data: [DONE]\n\n")
        self.stream(lines)

    def anthropic(self, body: dict, reply: Reply) -> None:
        stop = {"length": "max_tokens"}.get(
            reply.finish or "", "tool_use" if reply.tool_calls else "end_turn"
        )
        input_tokens = tokens(json.dumps(body.get("messages")))
        output_tokens = (
            tokens(reply.content + reply.reasoning + "".join(a for _, a in reply.tool_calls)) + 1
        )
        usage: dict = {"input_tokens": input_tokens, "output_tokens": output_tokens}
        if reply.reasoning_limit:
            usage["ninfer"] = {"reasoning_limit": reply.reasoning_limit}
        blocks: list[dict] = []
        if reply.reasoning:
            blocks.append(
                {"type": "thinking", "thinking": reply.reasoning, "signature": "msg_mock"}
            )
        if reply.content:
            blocks.append({"type": "text", "text": reply.content})
        blocks += [
            {
                "type": "tool_use",
                "id": f"toolu_{i}",
                "name": name,
                "input": json.loads(arguments) if _is_json(arguments) else arguments,
            }
            for i, (name, arguments) in enumerate(reply.tool_calls)
        ]
        if not body.get("stream"):
            self.send_json(
                200,
                {
                    "id": "msg_mock",
                    "type": "message",
                    "role": "assistant",
                    "content": blocks,
                    "stop_reason": stop,
                    "usage": usage,
                },
            )
            return
        events = [
            (
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_mock",
                        "role": "assistant",
                        "content": [],
                        "usage": {"input_tokens": input_tokens, "output_tokens": 0},
                    },
                },
            )
        ]
        for index, block in enumerate(blocks):
            kind = block["type"]
            if kind == "thinking":
                events.append(
                    (
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": index,
                            "content_block": {"type": "thinking", "thinking": ""},
                        },
                    )
                )
                events += [
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": index,
                            "delta": {"type": "thinking_delta", "thinking": p},
                        },
                    )
                    for p in pieces(block["thinking"])
                ]
                events.append(
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": index,
                            "delta": {"type": "signature_delta", "signature": "msg_mock"},
                        },
                    )
                )
            elif kind == "text":
                events.append(
                    (
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": index,
                            "content_block": {"type": "text", "text": ""},
                        },
                    )
                )
                events += [
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": index,
                            "delta": {"type": "text_delta", "text": p},
                        },
                    )
                    for p in pieces(block["text"])
                ]
            else:
                arguments = reply.tool_calls[index - (len(blocks) - len(reply.tool_calls))][1]
                events.append(
                    (
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": index,
                            "content_block": {
                                "type": "tool_use",
                                "id": block["id"],
                                "name": block["name"],
                                "input": {},
                            },
                        },
                    )
                )
                events += [
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": index,
                            "delta": {"type": "input_json_delta", "partial_json": p},
                        },
                    )
                    for p in pieces(arguments)
                ]
            events.append(("content_block_stop", {"type": "content_block_stop", "index": index}))
        events.append(
            (
                "message_delta",
                {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": usage},
            )
        )
        if reply.defect != "no_done":
            events.append(("message_stop", {"type": "message_stop"}))
        lines = [f"event: {name}\ndata: {json.dumps(payload)}\n\n" for name, payload in events]
        if reply.defect == "bad_chunk":
            lines.insert(1, "event: ping\ndata: {not json\n\n")
        self.stream(lines)

    def stream(self, lines: list[str]) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for line in lines:
            self.wfile.write(line.encode())
            self.wfile.flush()
        self.close_connection = True


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


class MockServe:
    """A mock server on 127.0.0.1 in a background thread (port 0 picks a free port)."""

    def __init__(
        self, responder: Responder | None = None, port: int = 0, model_id: str = "mock"
    ) -> None:
        handler = type(
            "BoundHandler",
            (Handler,),
            {"responder": responder or Responder(), "model_id": model_id},
        )
        self.server = ThreadingHTTPServer(("127.0.0.1", port), handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> MockServe:
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model-id", default="mock", help="the id /v1/models advertises")
    parser.add_argument(
        "--inject",
        action="append",
        default=[],
        help="TASK_ID:KIND, KIND one of " + ", ".join(MALFORMED),
    )
    args = parser.parse_args()
    inject = {}
    for item in args.inject:
        task, _, kind = item.partition(":")
        if kind not in MALFORMED:
            parser.error(f"unknown malformation {kind!r}")
        inject[task] = kind
    with MockServe(Responder(inject), args.port, args.model_id) as mock:
        print(f"mock ninfer-serve on 127.0.0.1:{mock.port}", flush=True)
        mock.thread.join()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
