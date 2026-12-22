"""CPU checks of the incident replay client against a loopback stub. No GPU and no real server."""

import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import incident_replay as replay
from signals import cycle

TOOL = {
    "type": "function",
    "function": {"name": "run", "parameters": {"type": "object", "required": ["command"]}},
}


def case(name, thinking=True, **extra):
    body = {"model": "m", "stream": True, "messages": [{"role": "user", "content": name}]}
    return {
        "name": name,
        "kind": "reasoning-loop",
        "thinking": thinking,
        "prompt_tokens": 7,
        "seed": 5,
        "cap": 64,
        "draws": 2,
        "body": body | {"tools": [TOOL]},
    } | extra


class Stub:
    """Streams one scripted reply per prompt and writes the matching request log."""

    def __init__(self, log, replies, silent=()):
        self.log, self.replies, self.silent, self.order = log, replies, silent, []
        self.lock, self.stop = threading.Lock(), threading.Event()
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.serve(self, body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def serve(self, handler, body):
        name = body["messages"][0]["content"]
        with self.lock:
            number = len(self.order)
            self.order.append((name, body["seed"], body["ninfer"]["cache_write"]))
        handler.send_response(200)
        handler.end_headers()
        if name in self.silent and body["seed"] != 0:
            self.stop.wait(20)
            return
        delta, finish, grammar = self.replies[name]
        record = {
            "event": "request_done",
            "request": {
                "request_id": number,
                "response_id": f"r{number}",
                "enable_thinking": True,
                "sampling": {"seed": body["seed"]},
            },
            "result": {"prompt_tokens": 7, "completion_tokens": 9, "stop_cause": "eos"},
            "recovery": {"attempts": 0},
            "reasoning_limit": {"forced_closes": 0, "total_used_tokens": 3},
        }
        rows = [dict(row, event="tool_grammar", request={"id": number}) for row in grammar]
        with self.lock, self.log.open("a") as stream:
            for row in (*rows, record):
                stream.write(json.dumps(row) + "\n")
        for event in (
            {"id": f"r{number}", "choices": [{"delta": {"role": "assistant"}}]},
            {"id": f"r{number}", "choices": [{"delta": delta, "finish_reason": finish}]},
        ):
            handler.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
        handler.wfile.write(b"data: [DONE]\n\n")

    def close(self):
        self.stop.set()
        self.server.shutdown()
        self.server.server_close()


def call(arguments, name="run"):
    function = {"name": name, "arguments": arguments}
    return {"tool_calls": [{"index": 0, "function": function}]}


class ReplayTest(unittest.TestCase):
    def play(self, replies, cases, silent=(), seconds=10):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        output = root / "attempt-1/prod"
        output.mkdir(parents=True)
        stub = Stub(output / "requests.jsonl", replies, silent)
        self.addCleanup(stub.close)
        todo = [(c["name"], i) for c in cases for i in range(c["draws"])]
        replay.run(stub.port, output, "prod", cases, todo, time.monotonic() + seconds)
        rows = [json.loads(p.read_text()) for p in sorted((root / "draws/prod").glob("*.json"))]
        return rows, stub

    def test_labels_and_prompt_order(self):
        looped = [{"cause": "truncated", "token_ids": [1, 2] * 16}]
        replies = {
            "a": ({"reasoning_content": "so " + "word " * 90}, "stop", []),
            "b": ({}, "length", looped),
            "c": (call('{"command": "x <\\uff5cDSML\\uff5c y"}'), "tool_calls", []),
            "d": (call('{"command": "ls"}'), "tool_calls", []),
        }
        rows, stub = self.play(replies, [case(name) for name in replies])
        failures = {row["case"]: row["failures"] for row in rows}
        self.assertEqual(len(rows), 8)
        self.assertEqual(failures["a"], ["reasoning-loop"])
        self.assertEqual(failures["b"], ["argument-loop", "token-cap"])
        self.assertEqual(failures["c"], ["call-inside-argument"])
        self.assertEqual(failures["d"], [])
        # Each prompt is warmed once, with cache writes, before its own draws and after the last.
        names = [name for name, _, _ in stub.order]
        self.assertEqual(names, sorted(names))
        for name in replies:
            writes = [write for n, _, write in stub.order if n == name]
            self.assertEqual(writes, [True, False, False])
        self.assertEqual(rows[0]["seed"], 5)

    def test_missing_argument_and_unknown_tool_are_broken_calls(self):
        replies = {"a": (call("{}"), "tool_calls", []), "b": (call("{}", "no"), "tool_calls", [])}
        rows, _ = self.play(replies, [case("a"), case("b")])
        self.assertTrue(all(row["failures"] == ["call-inside-argument"] for row in rows))

    def test_wrong_prompt_count_stops_the_run(self):
        with self.assertRaisesRegex(RuntimeError, "another request"):
            self.play({"a": ({"content": "x"}, "stop", [])}, [case("a", prompt_tokens=8)])

    def test_deadline_wakes_silent_draws(self):
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            self.play({"a": ({"content": "x"}, "stop", [])}, [case("a")], silent=("a",), seconds=2)
        self.assertLess(time.monotonic() - started, 6)

    def test_cycle(self):
        self.assertEqual(cycle("a b " + "x " * 70), (1, 70, 2))
        self.assertEqual(cycle("one two three four " * 20)[:2], (4, 20))
        self.assertIsNone(cycle("x " * 50))
        self.assertIsNone(cycle(" ".join(map(str, range(500)))))


if __name__ == "__main__":
    unittest.main()
