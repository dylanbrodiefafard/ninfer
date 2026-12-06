"""A local OpenAI-compatible stand-in for the ladder tests.

It answers the `mult` family, whose reference answer is computable from the prompt alone, and
solves each item with a probability that falls with the level and depends on the request
temperature. That gives the tests a known ladder position and a known best temperature to
recover. It also serves a `/metrics.json` with NInfer's counter names. With `llama_cpp` it
reports its statistics the way llama-server does: no `/metrics.json`, and a `timings` block
beside a plain usage block.
"""

from __future__ import annotations

import json
import math
import random
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_PRODUCT = re.compile(r"exact product (\d+) × (\d+)")


class FakeModel:
    """Success probability `sigmoid(slope * (level_50 - level) - penalty * ln(T / best)^2)`.

    A temperature below 0.25, including greedy decoding at zero, is scored as 0.25.
    """

    def __init__(
        self,
        level_50: float = 5.0,
        slope: float = 1.2,
        best_temperature: float = 1.2,
        penalty: float = 3.0,
        latency_seconds: float = 0.0,
        max_concurrency: int = 12,
        reject: bool = False,
        fail_requests: int = 0,
        llama_cpp: bool = False,
    ):
        self.level_50 = level_50
        self.slope = slope
        self.best_temperature = best_temperature
        self.penalty = penalty
        self.latency_seconds = latency_seconds
        self.max_concurrency = max_concurrency
        self.reject = reject
        # The first `fail_requests` completions answer HTTP 500, a failure a resume retries.
        self.fail_requests = fail_requests
        self.llama_cpp = llama_cpp
        self.lock = threading.Lock()
        self.requests: list[dict] = []
        self.in_flight = 0
        self.peak_in_flight = 0
        self.decode_tokens = 0
        # Set when the server shuts down, so a handler still simulating latency returns.
        self.stopped = threading.Event()

    def probability(self, level: int, temperature: float) -> float:
        z = (
            self.slope * (self.level_50 - level)
            - self.penalty * math.log(max(temperature, 0.25) / self.best_temperature) ** 2
        )
        return 1.0 / (1.0 + math.exp(-z))

    def answer(self, body: dict) -> str:
        prompt = body["messages"][-1]["content"]
        match = _PRODUCT.search(prompt)
        if match is None:
            return "ANSWER: 0"
        left, right = int(match.group(1)), int(match.group(2))
        # The long operand of a `mult` item has `level + 1` three-digit groups.
        level = len(match.group(1)) // 3 - 1
        solved = random.Random(body["seed"]).random() < self.probability(
            level, body.get("temperature", 1.0)
        )
        return f"Working.\nANSWER: {left * right if solved else left * right + 1}"


def _handler(model: FakeModel) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            del args

        def _send(self, status: int, payload: dict) -> None:
            raw = json.dumps(payload).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except OSError:
                # A cancelled client closed the connection before reading its response.
                self.close_connection = True

        def do_GET(self) -> None:
            if self.path != "/metrics.json" or model.llama_cpp:
                self._send(404, {"error": "not found"})
                return
            with model.lock:
                tokens = model.decode_tokens
            self._send(
                200,
                {
                    "engine": {"p_less": "yes", "model_id": "fake"},
                    "build": {},
                    "scheduler": {
                        "max_concurrency": model.max_concurrency,
                        "committed_decode_tokens": tokens,
                        "computed_prefill_tokens": 0,
                        "decode_rounds": tokens // 4,
                        "decode_row_rounds": tokens // 2,
                    },
                    "speculative": {"draft_tokens": tokens, "accepted_tokens": tokens // 2},
                },
            )

        def do_POST(self) -> None:
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            except ValueError:
                # A cancelled client closed the connection before its body arrived.
                return
            if model.reject:
                self._send(400, {"error": {"message": "unknown_parameter"}})
                return
            with model.lock:
                failing = model.fail_requests > 0
                model.fail_requests -= int(failing)
            if failing:
                self._send(500, {"error": {"message": "injected failure"}})
                return
            with model.lock:
                model.requests.append(body)
                model.in_flight += 1
                model.peak_in_flight = max(model.peak_in_flight, model.in_flight)
            try:
                if model.latency_seconds and model.stopped.wait(model.latency_seconds):
                    return
                content = model.answer(body)
            finally:
                with model.lock:
                    model.in_flight -= 1
                    model.decode_tokens += 100
            response = {
                "choices": [
                    {
                        "message": {"content": content, "reasoning_content": "thinking"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 40,
                    "completion_tokens": 100,
                    "completion_tokens_details": {
                        "reasoning_tokens": 80,
                        "accepted_prediction_tokens": 60,
                        "rejected_prediction_tokens": 20,
                    },
                    "prompt_tokens_details": {
                        "ninfer": {"ttft_ms": 5.0, "decode": {"tok_s": 150.0}}
                    },
                },
            }
            if model.llama_cpp:
                response["usage"] = {
                    "prompt_tokens": 40,
                    "completion_tokens": 100,
                    "prompt_tokens_details": {"cached_tokens": 0},
                }
                response["timings"] = {
                    "predicted_n": 100,
                    "predicted_per_second": 60.0,
                    "draft_n": 90,
                    "draft_n_accepted": 60,
                }
            self._send(200, response)

    return Handler


class FakeServer:
    """Context manager that serves a FakeModel on an ephemeral local port."""

    def __init__(self, model: FakeModel):
        self.model = model
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(model))
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def __enter__(self) -> FakeServer:
        self._thread.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.model.stopped.set()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()
