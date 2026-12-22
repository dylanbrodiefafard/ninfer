"""CPU contract checks for the close-continue gate."""

import contextlib
import hashlib
import io
import itertools
import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import deepseek_close_continue_gate as close

CALL = ("read_file", {"path": "src/parser.c"})


def events(protocol, reply_id, pieces, calls=(), finish="stop"):
    """The data events of one reply whose text and calls are as given."""
    if protocol == "chat":
        deltas = [{"content": piece} for piece in pieces]
        deltas += [
            {"tool_calls": [{"index": i, "function": {"name": n, "arguments": json.dumps(a)}}]}
            for i, (n, a) in enumerate(calls)
        ]
        scores = [[{"bytes": list(piece.encode())}] for piece in pieces] + [None] * len(calls)
        choices = [
            {"delta": delta, "logprobs": {"content": score}, "finish_reason": None}
            for delta, score in zip(deltas, scores, strict=True)
        ]
        choices.append({"delta": {}, "finish_reason": "tool_calls" if calls else finish})
        return [{"id": reply_id, "choices": [choice]} for choice in choices]
    if protocol == "responses":
        response = {"id": reply_id, "status": "completed", "error": None}
        return [
            {"type": "response.created", "response": response | {"status": "in_progress"}},
            *({"type": "response.output_text.delta", "delta": piece} for piece in pieces),
            *(
                {
                    "type": "response.output_item.done",
                    "output_index": i + 1,
                    "item": {"type": "function_call", "name": n, "arguments": json.dumps(a)},
                }
                for i, (n, a) in enumerate(calls)
            ),
            {"type": "response.completed", "response": response},
        ]
    out = [
        {"type": "message_start", "message": {"id": reply_id}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text"}},
        *(
            {"type": "content_block_delta", "index": 0, "delta": {"text": piece}}
            for piece in pieces
        ),
        {"type": "ping"},
    ]
    for i, (name, arguments) in enumerate(calls, 1):
        block = {"type": "tool_use", "name": name}
        delta = {"partial_json": json.dumps(arguments)}
        out += [
            {"type": "content_block_start", "index": i, "content_block": block},
            {"type": "content_block_delta", "index": i, "delta": delta},
        ]
    stop = "tool_use" if calls else "end_turn"
    return [*out, {"type": "message_delta", "delta": {"stop_reason": stop}}]


def log_lines(request, reply_id, outcome=None, cause="stop", prompt=100, cached=0, stop="eos"):
    evidence = {"position": 9, "following_tokens": 20}
    kinds = [("close_hidden", "content_close"), (outcome, cause)] if outcome else []
    records = [
        {
            "event": "recovery",
            "request": {"id": request},
            "kind": kind,
            "cause": why,
            "hidden_close": evidence,
        }
        for kind, why in kinds
    ]
    result = {
        "stop_cause": stop,
        "prompt_tokens": prompt,
        "prefix_cache_hit_tokens": cached,
        "completion_tokens": 30,
    }
    records.append(
        {
            "event": "request_done",
            "request": {"id": request, "response_id": reply_id},
            "result": result,
        }
    )
    return "".join(json.dumps(record) + "\n" for record in records)


class FakeServer:
    """Answers every request as a build that follows the rule would, and logs it."""

    def __init__(self, **overrides):
        self.ids, self.output, self.overrides, self.forced = itertools.count(1), None, overrides, []

    @contextmanager
    def server(self, output, _config, force, _deadline):
        output.mkdir()
        self.output = output
        self.forced.append(force)
        (output / "requests.jsonl").touch()
        yield

    def exchange(self, protocol, request, path, _deadline):
        request_id, name = next(self.ids), path.stem
        reply_id = f"reply-{request_id}"
        kind = "next" if name.endswith("-next") else name.split("-")[0]
        text, calls, logged = ["I will read it."], [], {"stop": "content_close"}
        if kind not in ("done", "no", "thinking"):
            text, calls = [*text, " Reading now."], [CALL]
            logged = {"outcome": "close_released", "cause": "tool_calls"}
        elif kind == "done":
            logged |= {"outcome": "close_dropped"}
        if kind == "next":
            logged["cached"] = 99
        logged |= self.overrides.get(kind, {})
        calls = logged.pop("calls", calls)
        if kind == "work" and not calls:
            text = text[:1]
        with (self.output / "requests.jsonl").open("a") as stream:
            stream.write(log_lines(request_id, reply_id, **logged))
        json.dumps(request)
        return close.read_reply(protocol, events(protocol, reply_id, text, calls))

    def run(self, part, function, *args):
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(close, "server", self.server),
            mock.patch.object(close, "exchange", self.exchange),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            config = {"argv": ["server", "--max-concurrency", "4"]}
            return function(Path(directory) / part, config, close.time.monotonic() + 900, *args)


class CloseContinueGateTest(unittest.TestCase):
    def test_requests(self):
        self.assertEqual(len({case.name for case in close.CASES}), len(close.CASES))
        self.assertLessEqual(len(close.CASES), 16)
        for case in close.CASES:
            path, body = case.request()
            self.assertEqual(path, close.PATHS[case.protocol])
            self.assertEqual("tools" in body, case.kind != "no-tools")
            thinking = {
                "chat": lambda b: b["enable_thinking"],
                "responses": lambda b: b["reasoning"]["effort"] != "none",
                "messages": lambda b: b["thinking"]["type"] == "enabled",
            }[case.protocol](body)
            self.assertEqual(thinking, case.kind == "thinking")

    def test_the_next_turn_repeats_only_what_the_client_saw(self):
        reply = {"text": "I will read it.", "calls": [CALL]}
        for protocol in close.PROTOCOLS:
            case = next(c for c in close.CASES if c.kind == "work" and c.protocol == protocol)
            _, body = close.next_turn(case, reply)
            items = body["input" if protocol == "responses" else "messages"]
            self.assertEqual(items[0]["role"], "user")
            text = json.dumps(items)
            self.assertIn("I will read it.", text)
            self.assertIn("src/parser.c", text)
            self.assertNotIn("</think>", text)

    def test_replies_read_alike_on_every_protocol(self):
        for protocol in close.PROTOCOLS:
            reply = close.read_reply(protocol, events(protocol, "r", ["One.", " Two."], [CALL]))
            self.assertEqual((reply["id"], reply["text"]), ("r", "One. Two."))
            self.assertEqual(reply["calls"], [CALL])
            self.assertTrue(reply["scores_match_text"])
            self.assertFalse(reply["text_after_call"])
            self.assertIsNone(reply["error"])
        late = events("chat", "r", ["One."], [CALL]) + events("chat", "r", ["Late."])
        self.assertTrue(close.read_reply("chat", late)["text_after_call"])

    def test_close_part_passes_a_correct_build(self):
        result, failed = FakeServer().run("close", close.close_part)
        self.assertEqual(failed, [])
        self.assertEqual({case["problem"] for case in result["cases"].values()}, {None})
        self.assertEqual(result["not_exercised"], [])
        finished = result["finished_tasks"]
        self.assertEqual(len(finished), len(close.DONE) * len(close.PROTOCOLS))
        self.assertFalse(any(task["went_on_to_call"] for task in finished.values()))
        self.assertEqual(result["cases"]["work-chat-read"]["next_cached"], 99)

    def test_close_part_finds_each_fault(self):
        faults = {
            "not 99": {"next": {"cached": 60}},
            "does not apply": {"no": {"outcome": "close_dropped"}},
            "without a valid call": {"done": {"outcome": "close_released"}},
            "did not end like a content close": {
                "done": {"outcome": "close_dropped", "stop": "eos"}
            },
            "did not end the turn": {"thinking": {"stop": "eos"}},
        }
        for message, override in faults.items():
            _, failed = FakeServer(**override).run("close", close.close_part)
            self.assertTrue(any(message in item for item in failed), (message, failed))
        self.assertIn("no next turn", " ".join(close.missing_evidence({})))

    def test_a_model_choice_is_reported_and_does_not_fail(self):
        quiet = {"work": {"outcome": "close_dropped", "stop": "content_close", "calls": []}}
        result, failed = FakeServer(**quiet).run("close", close.close_part)
        self.assertEqual(failed, [])
        self.assertEqual(len(result["not_exercised"]), 4)
        eager = {"done": {"outcome": "close_released", "stop": "tool_calls", "calls": [CALL]}}
        result, failed = FakeServer(**eager).run("close", close.close_part)
        self.assertEqual(failed, [])
        task = result["finished_tasks"]["done-messages-host"]
        self.assertTrue(task["went_on_to_call"])
        self.assertEqual(task["calls"], [{"tool": CALL[0], "arguments": CALL[1]}])

    def test_a_reply_without_a_forced_close_is_not_exercised(self):
        unforced = {"outcome": None, "stop": "tool_calls"}
        result, failed = FakeServer(work=unforced, done=unforced | {"stop": "eos"}).run(
            "close", close.close_part
        )
        self.assertEqual(failed, [])
        self.assertEqual(len([m for m in result["not_exercised"] if "no call followed" in m]), 3)
        self.assertIn("no close was forced in a finished task", result["not_exercised"])
        self.assertEqual(result["finished_tasks"]["done-chat-port"]["outcome"], "no close")

    def test_a_repeated_run_draws_with_another_seed(self):
        case = next(case for case in close.CASES if case.protocol == "chat")
        first, second = (case.request(attempt=attempt)[1] for attempt in (0, 1))
        self.assertNotEqual(first.pop("seed"), second.pop("seed"))
        self.assertEqual(first, second)

    def test_leaked_text_fails(self):
        done = next(case for case in close.CASES if case.kind == "done")
        log = {"stop_cause": "content_close", "closes": [{"kind": "close_hidden"}]}
        reply = close.read_reply("chat", events("chat", "r", ["Port 8450. And"]))
        dropped = log | {"closes": [*log["closes"], {"kind": "close_dropped"}]}
        self.assertIn("reached the client", close.problem(done, reply, dropped))
        reply = close.read_reply("chat", events("chat", "r", ["Port 8450."], [CALL]))
        released = log | {"closes": [*log["closes"], {"kind": "close_released"}]}
        self.assertIsNone(close.problem(done, reply, released))
        self.assertIn("single outcome", close.problem(done, reply, log))

    def test_private_parts_report_only_counts(self):
        body = {
            "messages": [{"role": "user", "content": "SECRET"}],
            "tools": [
                {"type": "function", "function": {"name": "read_file", "parameters": close.SCHEMA}}
            ],
        }
        raw = json.dumps(body).encode()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for folder in ("cases", "runs"):
                (root / folder).mkdir()
            (root / "cases/a.request.json").write_bytes(raw)
            case = {"seed": 2**63 - 1, "sha256": hashlib.sha256(raw).hexdigest()}
            (root / "cases" / close.PRIVATE_CASES).write_text(json.dumps({"a": case}))

            def path(first, *rest):
                mounts = {"/private-cases": root / "cases", "/private-runs": root / "runs"}
                return Path(mounts.get(first, first), *rest)

            for force in (False, True):
                fake = FakeServer()
                with (
                    mock.patch.object(close, "Path", path),
                    mock.patch.object(close, "PRIVATE_DRAW_SECONDS", 0.01),
                ):
                    result, failed = fake.run(f"private-{force}", close.private_part, force)
                self.assertEqual((failed, fake.forced), ([], [force]))
                self.assertGreaterEqual(result["totals"]["close_released (tool_calls)"], 1)
                self.assertNotIn("SECRET", json.dumps(result))
                self.assertNotIn("Reading", json.dumps(result))

    def test_launch_mounts_private_files_only_for_private_parts(self):
        config = {"argv": ["server", "/models/a"], "engram": "/ai/e", "image": "image"}
        public = close.launch_argv(config, ["close"])
        private = close.launch_argv(config, ["private"])
        self.assertFalse(any("private" in item for item in public))
        self.assertTrue(any(str(close.CASES_DIR) in item for item in private))
        self.assertEqual(public[-2:], [str(60 * close.PARTS["close"][1]), "--only=close"])
        self.assertIn("deepseek_close_continue_gate.py", public[-4])
        self.assertIn(close.loops.NAME, public)


if __name__ == "__main__":
    unittest.main()
