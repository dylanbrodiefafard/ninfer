import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

READER = Path(__file__).resolve().parents[1] / "out/tmp-vw/multictx/stop_causes.py"


def completion(response_id="chatcmpl-test", finish="stop_token", cause="eos", tools=0, version=25):
    return {
        "artifact_type": "ninfer_serve_request_log",
        "schema_version": version,
        "event": "request_done",
        "request": {"protocol": "openai_chat_completions", "response_id": response_id},
        "result": {"finish_reason": finish, "stop_cause": cause, "tool_call_count": tools},
    }


def sealed(wire_finish="stop", response_id="chatcmpl-test"):
    def chunk(choices, **extra):
        return "data: " + json.dumps(
            {"object": "chat.completion.chunk", "id": response_id, "choices": choices, **extra}
        )

    return [
        chunk([{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]),
        chunk([{"index": 0, "delta": {}, "finish_reason": wire_finish}]),
        chunk([], usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}),
        "data: [DONE]",
    ]


def run_reader(root, records, streams):
    log = root / "server.jsonl"
    log.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    ctx = root / "arm" / "ctx"
    ctx.mkdir(parents=True)
    for k, stream in enumerate(streams):
        (ctx / f"seed-{k}.sse").write_text("\n\n".join(stream) + "\n\n", encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(READER), str(ctx.parent), str(log)],
        capture_output=True,
        text=True,
        check=False,
    )


BAD_JOINS = [
    ([completion(), completion(None)], [sealed()], "missing request_done response ID"),
    ([completion(), completion()], [sealed()], "duplicate completion"),
    ([completion()], [sealed(), sealed()], "duplicate measurement"),
    ([completion("warmup")], [sealed()], "no attributable request_done"),
    ([completion(version=24)], [sealed()], "no attributable request_done"),
    ([completion(version=26)], [sealed()], "unsupported log schema_version"),
    ([completion(finish="stop")], [sealed()], "invalid finish reason or stop cause"),
    ([completion(finish="output_limit")], [sealed()], "invalid finish reason or stop cause"),
    ([completion()], [sealed(response_id="")], "missing SSE response ID"),
    ([completion()], [sealed()[:1]], "unsealed Chat SSE row"),
    ([completion()], [sealed()[:-1]], "unsealed Chat SSE row"),
    ([completion()], [sealed()[:1] + sealed()[2:]], "unexpected Chat usage trailer"),
    ([completion()], [[*sealed(), "data: [DONE]"]], "unexpected SSE event"),
    (
        [completion()],
        [sealed()[:1] + sealed(response_id="other")[1:]],
        "multiple SSE response IDs",
    ),
    ([completion()], [sealed("length")], "wire finish disagrees"),
]


class StopCauseReaderTest(unittest.TestCase):
    def test_tool_wire_finish_preserves_eos_with_other_log_traffic(self):
        with TemporaryDirectory() as root:
            run = run_reader(
                Path(root),
                [completion(version=24), completion("warmup"), completion(tools=1)],
                [sealed("tool_calls")],
            )
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(
            json.loads(run.stdout),
            {
                "row": "ctx/seed-0.sse",
                "response_id": "chatcmpl-test",
                "finish_reason": "stop_token",
                "stop_cause": "eos",
            },
        )

    def test_reader_rejects_bad_joins(self):
        for records, streams, error in BAD_JOINS:
            with self.subTest(error=error), TemporaryDirectory() as root:
                run = run_reader(Path(root), records, streams)
                self.assertNotEqual(run.returncode, 0)
                self.assertFalse(run.stdout)
                self.assertIn(error, run.stderr)


if __name__ == "__main__":
    unittest.main()
