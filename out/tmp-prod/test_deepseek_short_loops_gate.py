"""CPU contract checks for the short-loop gate."""

import contextlib
import io
import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import deepseek_short_loops_gate as loops


def sse(events):
    return b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)


def chat(reasoning="", calls=(), finish="stop", recovery=None):
    delta = {
        "reasoning_content": reasoning,
        "tool_calls": [
            {"index": i, "function": {"name": name, "arguments": arguments}}
            for i, (name, arguments) in enumerate(calls)
        ],
    }
    usage = {
        "completion_tokens": 9,
        "prompt_tokens_details": {"ninfer": {"recovery": recovery} if recovery else {}},
    }
    return sse([{"choices": [{"delta": delta, "finish_reason": finish}], "usage": usage}])


def messages(reasoning="", rows=None, finish="end_turn", recovery=None):
    events = [
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking"}},
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": reasoning},
        },
    ]
    if rows is not None:
        block = {"type": "tool_use", "name": "write_rows"}
        delta = {"type": "input_json_delta", "partial_json": json.dumps({"rows": rows})}
        events += [
            {"type": "content_block_start", "index": 1, "content_block": block},
            {"type": "content_block_delta", "index": 1, "delta": delta},
        ]
    usage = {"output_tokens": 9, "ninfer": {"recovery": recovery} if recovery else {}}
    events.append({"type": "message_delta", "delta": {"stop_reason": finish}, "usage": usage})
    return sse(events)


def reply(case):
    """A passing reply of one case."""
    cut = {"loops": {"reasoning_cuts": 3, "reasoning_closes": 1, "tool_redraws": 0}}
    redrawn = {"loops": {"reasoning_cuts": 0, "reasoning_closes": 0, "tool_redraws": 1}}
    recovery = cut if case.kind == "loop" and case.thinking else None
    recovery = redrawn if case.kind == "data" else recovery
    rows = ("0, " * 700 if case.kind == "data" else "fig,blue") if case.tool else None
    if case.protocol == "messages":
        finish = "tool_use" if case.tool else "end_turn"
        return messages("One lens bends light.", rows, finish, recovery)
    calls = [("write_rows", json.dumps({"rows": rows}))] if case.tool else []
    return chat("One lens bends light.", calls, "tool_calls" if calls else "stop", recovery)


class ShortLoopGateTest(unittest.TestCase):
    def test_requests_force_loops_only_where_intended(self):
        for phase, cases in loops.PHASES.items():
            self.assertEqual(len({case.name for case in cases}), len(cases))
            self.assertLessEqual(len(cases), 16)
            for case in cases:
                path, body = case.request()
                self.assertEqual(path == "/v1/messages", case.protocol == "messages")
                self.assertEqual(
                    body.get("frequency_penalty"),
                    -2 if phase == "forced" and case.protocol == "chat" else None,
                )
                self.assertTrue(body["stream"])

    def test_copies_of_a_visible_loop(self):
        self.assertEqual(loops.most_copies(b"a plain sentence without a loop"), 1)
        self.assertEqual(loops.most_copies(b"start" + b" again" * 40 + b" end"), 40)
        self.assertEqual(loops.most_copies(b"=" * 500), 1)

    def test_verdicts(self):
        case = {case.name: case for cases in loops.PHASES.values() for case in cases}
        story = case["loop-chat-think-0"]
        recovery = {"loops": {"reasoning_cuts": 1}}
        good = loops.summarize(story, chat("lens" + " again" * 17, recovery=recovery))
        self.assertIsNone(loops.problem(story, good))
        leaked = loops.summarize(story, chat("lens" + " again" * 128, recovery=recovery))
        self.assertIn("reached the client", loops.problem(story, leaked))
        control = case["control-messages-count"]
        cut = loops.summarize(control, messages("1, 2", recovery=recovery))
        self.assertIn("cut as a loop", loops.problem(control, cut))
        for name, table in case.items():
            if table.kind == "data" and table.thinking:
                drafted = loops.summarize(table, reply(table)) | {"reasoning_cuts": 1}
                self.assertIsNone(loops.problem(table, drafted), name)
        note = case["control-messages-note"]
        self.assertIn("not delivered", loops.problem(note, loops.summarize(note, messages())))
        failed = good | {"error": "server_error"}
        self.assertIn("server error", loops.problem(story, failed))
        exhausted = good | {"error": "generation_recovery_exhausted"}
        self.assertIsNone(loops.problem(story, exhausted))
        self.assertIn("server error", loops.problem(control, exhausted))

    def test_the_run_needs_a_cut_on_both_protocols_and_a_delivered_redraw(self):
        results = {
            case.name: loops.summarize(case, reply(case))
            for cases in loops.PHASES.values()
            for case in cases
        }
        self.assertEqual(loops.missing_evidence(results), [])
        for name, result in results.items():
            if name.startswith("loop-messages") or result["kind"] == "data":
                results[name] = result | {"reasoning_cuts": 0, "tool_redraws": 0}
        self.assertEqual(len(loops.missing_evidence(results)), 2)

    def test_phases_run_against_stubbed_servers(self):
        started = []

        @contextmanager
        def server(output, _config, phase, _deadline):
            output.mkdir()
            started.append(phase)
            event = {"kind": "loop_cut", "cause": "reasoning_loop", "loop": {"position": 9}}
            (output / "requests.jsonl").write_text(json.dumps(event) + "\n{}\n")
            yield

        def exchange(case, _output, start, _deadline):
            start.wait(timeout=5)
            return loops.summarize(case, reply(case))

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(loops, "server", server),
            mock.patch.object(loops, "exchange", exchange),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            results, log = loops.run_phases(Path(directory), {}, loops.time.monotonic() + 600)
        self.assertEqual(started, ["forced", "plain"])
        self.assertEqual({r["problem"] for r in results.values()}, {None})
        self.assertEqual(log["forced"][0]["loop"], {"position": 9})


if __name__ == "__main__":
    unittest.main()
