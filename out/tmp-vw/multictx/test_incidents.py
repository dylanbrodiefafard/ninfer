"""Synthetic request-log, Pi session, and attribution boundary checks (no GPU)."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from incidents import CHAT, ReplayTokenizer, analyze, pair, read_capture
from signals import text_signals

HERE = Path(__file__).resolve().parent
INSTRUCTION = "hello"
HASH = "a430d84680aabd0b"  # FNV-1a of the UTF-8 instruction.
ANSWER = "The answer is complete. We should reply to the user. The instructions say to stop."
TOOL = {"name": "lookup", "description": "Look up a string", "parameters": {"type": "object"}}
TURN = {"timestamp": 1000, "count": 2, "system_hash": HASH, "tool_names": ["lookup"]}


def event(event_name, request_id, **payload):
    request = {"request_id": request_id, "protocol": CHAT}
    request.update(payload.pop("request", {}))
    return dict(
        event=event_name,
        server_instance_id="synthetic",
        timestamp_unix_ms=1000,
        request=request,
        **payload,
    )


def write_lines(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def submission(request_id, response_id):
    return event(
        "request_start",
        request_id,
        request=dict(
            response_id=response_id,
            message_count=2,
            tool_count=1,
            enable_thinking=False,
            client=dict(system_instruction=dict(hash64=HASH), tool_names=["lookup"]),
        ),
    )


class IncidentsTest(unittest.TestCase):
    def test_pair_does_not_break_ties_or_override_conflicting_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            capture = Path(directory)
            write_lines(capture / "request.jsonl", [submission(1, "r1"), submission(2, "r2")])
            requests, _ = read_capture(capture)
            matches, status = pair(requests, [TURN, dict(TURN, response_id="unknown")], 100)
            self.assertFalse(matches)
            self.assertEqual(set(status.values()), {"ambiguous_metadata"})
            matches, status = pair(requests, [TURN, dict(TURN, response_id="r1", count=9)], 100)
            self.assertEqual(
                matches,
                {("synthetic", 1): (1, "response_id"), ("synthetic", 2): (0, "time_and_metadata")},
            )
            self.assertFalse(status)
            for change in (
                dict(system_hash="wrong"),
                dict(tool_names=["other"]),
                dict(count=3),
                dict(timestamp=1200),
            ):
                self.assertFalse(pair(requests, [TURN | change], 100)[0])

    def test_server_only_cut_and_recovery_are_not_text_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            capture = root / "capture"
            capture.mkdir()
            start = submission(1, "r1")
            write_lines(
                capture / "request.jsonl",
                [
                    start,
                    event(
                        "request_done",
                        1,
                        result=dict(stop_cause="length"),
                        recovery=dict(attempts=1),
                    ),
                    event("recovery", 1, kind="retry", cause="repeated_reasoning", attempts=1),
                ],
            )
            with (capture / "request.jsonl").open("a") as stream:
                stream.write('{"trailing":')
            (capture / "console.log").write_text(
                "[req 1] recovery event=retry cause=repeated_reasoning attempts=1\n"
                "[req 1] recovery event=retry cause=repeated_reasoning attempts=1\n"
            )
            args = SimpleNamespace(
                capture="capture",
                transcripts=[],
                checkpoint=None,
                output="out",
                window_ms=100,
                mid_conversation_system=False,
                developer_role=False,
                only=None,
                system_suffixes=[],
                wire_options=None,
                no_strict_tools=False,
            )
            analyze(args, root)
            (row,) = json.loads((root / "out/report.json").read_text())["rows"]
            self.assertEqual(row["incident_reasons"], ["leak", "length_cut", "recovery_event"])
            self.assertIsNone(row["loop"])
            self.assertEqual([e["source"] for e in row["recovery"]], ["jsonl", "console"])
            self.assertEqual(row["replay"], "no_matched_transcript")

    def test_shared_loop_and_deliberation(self):
        self.assertTrue(text_signals(ANSWER, "", "stop", None)["deliberation"])
        self.assertTrue(text_signals("", "again\n" * 20, "stop", None)["loop"])
        self.assertIsNone(text_signals("", "again\n" * 19 + "again", "length", None)["loop"])
        self.assertTrue(text_signals("abc", "", "stop", [b"abc"] * 200)["loop"])
        self.assertFalse(text_signals("abc", "", "stop", [b"abc"] * 199)["loop"])

    @unittest.skipUnless(
        os.getenv("INCIDENT_TEST_PI") and os.getenv("INCIDENT_TEST_CHECKPOINT"),
        "requires the Pi install and 1214 checkpoint",
    )
    def test_session_branch_to_attribution_panel(self):
        import sys

        sys.path.insert(0, str(HERE.parent / "attr"))
        import seqs

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            capture = root / "capture"
            capture.mkdir()
            path = root / "session.jsonl"
            history = [
                dict(role="system", content=INSTRUCTION, toolsAdded=[TOOL]),
                dict(role="user", content="The wrong branch"),
                dict(role="user", content="The right branch"),
                dict(
                    role="assistant",
                    timestamp=1000,
                    api="openai-completions",
                    provider="local",
                    model="synthetic",
                    stopReason="stop",
                    content=[dict(type="text", text=ANSWER)],
                ),
            ]
            write_lines(
                path,
                [
                    dict(type="session", version=3, id="synthetic"),
                    *(
                        dict(type="message", id=str(i), parentId=parent, message=message)
                        for i, (parent, message) in enumerate(
                            zip([None, "0", "0", "2"], history, strict=True)
                        )
                    ),
                ],
            )
            checkpoint = Path(os.environ["INCIDENT_TEST_CHECKPOINT"])
            tokenizer = ReplayTokenizer(checkpoint)
            expected = tokenizer.prompt_ids(
                [
                    dict(
                        role="system",
                        content=INSTRUCTION,
                        tools=[dict(type="function", function=TOOL | {"strict": False})],
                    ),
                    dict(role="user", content="The right branch"),
                ],
                False,
                False,
                50,
            )
            write_lines(
                capture / "request.jsonl",
                [
                    event("server_start", 0, argv=["--prefill-mode", "replay"]),
                    submission(1, "r1"),
                    event(
                        "request_done",
                        1,
                        result=dict(
                            stop_cause="eos",
                            finish_reason="stop_token",
                            tool_call_count=0,
                            prompt_tokens=len(expected),
                        ),
                    ),
                ],
            )
            args = SimpleNamespace(
                capture="capture",
                transcripts=[path],
                checkpoint=checkpoint,
                output="out",
                window_ms=100,
                mid_conversation_system=False,
                developer_role=False,
                only=None,
                system_suffixes=[],
                wire_options=None,
                no_strict_tools=False,
                effort_mode="default",
                pi_packages=Path(os.environ["INCIDENT_TEST_PI"]),
            )
            analyze(args, root)
            out = root / "out"
            (row,) = json.loads((out / "report.json").read_text())["rows"]
            self.assertEqual(row["pair"], "time_and_metadata")
            self.assertEqual(row["incident_reasons"], ["leak"])
            self.assertEqual(row["replay"], "approximate_attribution_panel")
            (sequence,) = seqs.load([f"{row['name']}-observed"], out / "panel.json")
            ids = sequence.ids().tolist()
            self.assertEqual(ids, expected + tokenizer.literal_ids(ANSWER))
            self.assertTrue(all(ids[p["pos"] + 1] == p["target"] for p in sequence.probes))


if __name__ == "__main__":
    unittest.main()
