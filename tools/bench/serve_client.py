"""Minimal OpenAI Chat Completions and Anthropic Messages client for ninfer-serve benchmarks.

Both protocols, streaming and non-streaming, normalize into one ChatResult: answer text,
reasoning text, tool calls (name plus the raw JSON argument text), the finish or stop reason,
usage, client-side timings and any protocol defects seen while parsing. Protocol defects (a
non-JSON SSE payload, a missing terminal event, a tool-call delta without its start) are
recorded, not raised, so a scorer can count them; transport failures (connection refused, a
timeout) raise.

Client timings: `ttft_s` is the time from sending the request to the first generated delta
(reasoning, answer or tool-call text) of a stream, or the whole response time when not
streaming; `last_token_s` is the time of the last such delta. `decode_tok_s` uses the server's
`usage.prompt_tokens_details.ninfer.decode.tok_s` when present (OpenAI) and otherwise the
client stream span: (completion tokens - 1) / (last_token_s - ttft_s).
"""

from __future__ import annotations

import http.client
import json
import time
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class ChatResult:
    status: int
    error: dict | None = None
    content: str = ""
    reasoning: str = ""
    # The Anthropic thinking block's opaque signature, echoed back with the block in history.
    reasoning_signature: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict = field(default_factory=dict)
    defects: list[str] = field(default_factory=list)
    ttft_s: float | None = None
    last_token_s: float | None = None
    wall_s: float = 0.0

    @property
    def completion_tokens(self) -> int:
        usage = self.usage
        return int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)

    @property
    def server_timing(self) -> dict | None:
        details = self.usage.get("prompt_tokens_details") or {}
        return details.get("ninfer")

    @property
    def server_ttft_s(self) -> float | None:
        timing = self.server_timing
        return None if timing is None else float(timing["ttft_ms"]) / 1000.0

    @property
    def decode_tok_s(self) -> float | None:
        timing = self.server_timing
        if timing is not None and timing.get("decode", {}).get("tokens", 0) > 0:
            return float(timing["decode"]["tok_s"])
        if self.ttft_s is None or self.last_token_s is None or self.completion_tokens < 2:
            return None
        span = self.last_token_s - self.ttft_s
        return (self.completion_tokens - 1) / span if span > 0 else None


class Endpoint:
    """One ninfer-serve address; a fresh HTTP connection per request."""

    def __init__(self, host: str, port: int, timeout_s: float = 1800.0) -> None:
        self.host = host
        self.port = port
        self.timeout_s = timeout_s

    def get(self, path: str) -> tuple[int, bytes]:
        connection = http.client.HTTPConnection(self.host, self.port, timeout=30)
        try:
            connection.request("GET", path)
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    def post_json(self, path: str, body: dict) -> tuple[int, dict]:
        """Non-streaming POST; returns (status, decoded JSON body or {'raw': text})."""
        connection = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
        try:
            connection.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            response = connection.getresponse()
            data = response.read()
        finally:
            connection.close()
        try:
            return response.status, json.loads(data)
        except ValueError:
            return response.status, {"raw": data[:2000].decode("utf-8", errors="replace")}

    def chat(self, body: dict, timeout_s: float | None = None) -> ChatResult:
        """OpenAI Chat Completions (streams when body['stream'] is true).

        timeout_s, when given, replaces the endpoint's socket timeout for this request.
        """
        return self._request(
            "/v1/chat/completions", body, _OpenAIStream, _openai_message, timeout_s
        )

    def messages(self, body: dict, timeout_s: float | None = None) -> ChatResult:
        """Anthropic Messages (streams when body['stream'] is true); timeout_s as for chat."""
        return self._request("/v1/messages", body, _AnthropicStream, _anthropic_message, timeout_s)

    def _request(
        self, path, body, stream_parser, message_parser, timeout_s: float | None = None
    ) -> ChatResult:
        connection = http.client.HTTPConnection(
            self.host, self.port, timeout=timeout_s or self.timeout_s
        )
        started = time.perf_counter()
        try:
            connection.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            response = connection.getresponse()
            if response.status != 200 or not body.get("stream"):
                data = response.read()
                result = ChatResult(status=response.status)
                try:
                    payload = json.loads(data)
                except ValueError:
                    payload = None
                    result.defects.append("response body is not JSON")
                if response.status != 200:
                    result.error = payload if isinstance(payload, dict) else {"raw": str(data)}
                elif payload is not None:
                    message_parser(payload, result)
                result.wall_s = time.perf_counter() - started
                result.ttft_s = result.last_token_s = result.wall_s
                return result
            parser = stream_parser(started)
            while True:
                line = response.readline()
                if not line:
                    break
                parser.line(line.decode("utf-8", errors="replace").rstrip("\r\n"))
            result = parser.finish()
            result.wall_s = time.perf_counter() - started
            return result
        finally:
            connection.close()


def _openai_message(payload: dict, result: ChatResult) -> None:
    choices = payload.get("choices") or []
    if len(choices) != 1:
        result.defects.append(f"expected one choice, got {len(choices)}")
        return
    choice = choices[0]
    message = choice.get("message") or {}
    result.content = message.get("content") or ""
    result.reasoning = message.get("reasoning_content") or ""
    result.finish_reason = choice.get("finish_reason")
    result.usage = payload.get("usage") or {}
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        result.tool_calls.append(
            ToolCall(call.get("id", ""), function.get("name", ""), function.get("arguments", ""))
        )


def _anthropic_message(payload: dict, result: ChatResult) -> None:
    result.finish_reason = payload.get("stop_reason")
    result.usage = payload.get("usage") or {}
    for block in payload.get("content") or []:
        kind = block.get("type")
        if kind == "text":
            result.content += block.get("text", "")
        elif kind == "thinking":
            result.reasoning += block.get("thinking", "")
            result.reasoning_signature = block.get("signature", "")
        elif kind == "tool_use":
            result.tool_calls.append(
                ToolCall(block.get("id", ""), block.get("name", ""), json.dumps(block.get("input")))
            )
        else:
            result.defects.append(f"unexpected content block {kind!r}")


class _Stream:
    def __init__(self, started: float) -> None:
        self.started = started
        self.result = ChatResult(status=200)

    def token(self) -> None:
        now = time.perf_counter() - self.started
        if self.result.ttft_s is None:
            self.result.ttft_s = now
        self.result.last_token_s = now

    def decode(self, data: str) -> dict | None:
        try:
            value = json.loads(data)
        except ValueError:
            self.result.defects.append(f"SSE payload is not JSON: {data[:120]!r}")
            return None
        if not isinstance(value, dict):
            self.result.defects.append("SSE payload is not an object")
            return None
        return value


class _OpenAIStream(_Stream):
    def __init__(self, started: float) -> None:
        super().__init__(started)
        self.done = False
        self.calls: dict[int, dict] = {}

    def line(self, text: str) -> None:
        if not text.startswith("data:"):
            return
        data = text[5:].strip()
        if data == "[DONE]":
            self.done = True
            return
        chunk = self.decode(data)
        if chunk is None:
            return
        if "error" in chunk:
            self.result.error = chunk
            return
        if chunk.get("usage"):
            self.result.usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content"):
                self.result.content += delta["content"]
                self.token()
            if delta.get("reasoning_content"):
                self.result.reasoning += delta["reasoning_content"]
                self.token()
            for part in delta.get("tool_calls") or []:
                index = part.get("index")
                if not isinstance(index, int):
                    self.result.defects.append("tool-call delta without an index")
                    continue
                function = part.get("function") or {}
                if index not in self.calls:
                    if "id" not in part or "name" not in function:
                        self.result.defects.append("tool-call delta before its id and name")
                    self.calls[index] = {"id": "", "name": "", "arguments": ""}
                call = self.calls[index]
                call["id"] = part.get("id", call["id"])
                call["name"] = function.get("name", call["name"])
                call["arguments"] += function.get("arguments") or ""
                self.token()
            if choice.get("finish_reason"):
                self.result.finish_reason = choice["finish_reason"]

    def finish(self) -> ChatResult:
        if not self.done and self.result.error is None:
            self.result.defects.append("stream ended without [DONE]")
        self.result.tool_calls = [
            ToolCall(call["id"], call["name"], call["arguments"])
            for _, call in sorted(self.calls.items())
        ]
        return self.result


class _AnthropicStream(_Stream):
    def __init__(self, started: float) -> None:
        super().__init__(started)
        self.event = ""
        self.stopped = False
        self.blocks: dict[int, dict] = {}

    def line(self, text: str) -> None:
        if text.startswith("event:"):
            self.event = text[6:].strip()
            return
        if not text.startswith("data:"):
            return
        payload = self.decode(text[5:].strip())
        if payload is None:
            return
        kind = payload.get("type")
        if kind != self.event:
            self.result.defects.append(f"event {self.event!r} carries data type {kind!r}")
        if kind == "error":
            self.result.error = payload
        elif kind == "message_start":
            self.result.usage = dict((payload.get("message") or {}).get("usage") or {})
        elif kind == "content_block_start":
            block = dict(payload.get("content_block") or {})
            block.setdefault("partial", "")
            self.blocks[payload.get("index")] = block
        elif kind == "content_block_delta":
            block = self.blocks.get(payload.get("index"))
            delta = payload.get("delta") or {}
            if block is None:
                self.result.defects.append("content_block_delta before content_block_start")
                return
            kind = delta.get("type")
            if kind == "text_delta":
                self.result.content += delta.get("text", "")
            elif kind == "thinking_delta":
                self.result.reasoning += delta.get("thinking", "")
            elif kind == "input_json_delta":
                block["partial"] += delta.get("partial_json", "")
            elif kind == "signature_delta":
                self.result.reasoning_signature += delta.get("signature", "")
                return
            else:
                self.result.defects.append(f"unexpected delta {kind!r}")
                return
            self.token()
        elif kind == "content_block_stop":
            block = self.blocks.get(payload.get("index"))
            if block is None:
                self.result.defects.append("content_block_stop before content_block_start")
            elif block.get("type") == "tool_use":
                self.result.tool_calls.append(
                    ToolCall(block.get("id", ""), block.get("name", ""), block["partial"])
                )
        elif kind == "message_delta":
            delta = payload.get("delta") or {}
            self.result.finish_reason = delta.get("stop_reason", self.result.finish_reason)
            self.result.usage.update(payload.get("usage") or {})
        elif kind == "message_stop":
            self.stopped = True

    def finish(self) -> ChatResult:
        if not self.stopped and self.result.error is None:
            self.result.defects.append("stream ended without message_stop")
        return self.result
