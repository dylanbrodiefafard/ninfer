"""CPU-only tests using synthetic Chat completion streams."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import analyze
import common as c

VOCAB = {b"Reason": 1, b"More": 2, b"Answer.": 3, b"\n\n": 4}


def stream(*, discarded=None, orphans=0, response_id="test", logged_separator=False):
    def event(delta, *, finish=None, usage=None, channel=None):
        choice = dict(index=0, delta=delta, finish_reason=finish)
        if channel is not None:
            entry = dict(bytes=list(delta[channel].encode()), logprob=-1.0)
            choice["logprobs"] = {channel: [dict(entry, top_logprobs=[entry] * c.ALTERNATIVES)]}
        return chunk([choice], usage)

    def chunk(choices, usage):
        return dict(id=response_id, object="chat.completion.chunk", choices=choices, usage=usage)

    usage = dict(
        prompt_tokens=100,
        completion_tokens=4 + (discarded or 0),
        completion_tokens_details=dict(reasoning_tokens=2 + (discarded or 0)),
    )
    if discarded is not None:
        usage["prompt_tokens_details"] = dict(
            ninfer=dict(
                recovery=dict(
                    outcome="retried",
                    cause="repeated_reasoning",
                    attempts=1,
                    discarded_reasoning_tokens=discarded,
                )
            )
        )
    events = [
        event(dict(role="assistant", content="")),
        event(dict(reasoning_content="Reason"), channel="reasoning_content"),
        *[event(dict(reasoning_content="\n\n")) for _ in range(orphans)],
    ]
    if logged_separator:
        events.append(event(dict(reasoning_content="\n\n"), channel="reasoning_content"))
    events += [
        event(dict(reasoning_content="More"), channel="reasoning_content"),
        event(dict(content="Answer."), channel="content"),
        event({}, finish="stop", usage=usage),
        chunk([], usage),
    ]
    return (
        b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events) + b"data: [DONE]\n\n"
    )


class RecoveryTest(unittest.TestCase):
    def test_retry_allows_one_orphan_but_keeps_logged_separator(self):
        raw = stream(discarded=25, orphans=1, logged_separator=True)
        row = c.parse_local(raw.splitlines(), [], VOCAB)
        self.assertEqual(row["reasoning_published"], 3)
        self.assertEqual(row["recovery_retried"], 1)
        self.assertEqual(row["discarded_reasoning_tokens"], 25)
        self.assertEqual(row["s37_repetition"], 0)
        self.assertEqual(row["loop"], 1)

    def test_orphan_without_retry_fails(self):
        with self.assertRaisesRegex(c.RowError, "^reasoning_byte_mismatch$"):
            c.parse_local(stream(orphans=1).splitlines(), [], VOCAB)

    def test_two_orphans_fail_even_with_retry(self):
        with self.assertRaisesRegex(c.RowError, "^reasoning_byte_mismatch$"):
            c.parse_local(stream(discarded=25, orphans=2).splitlines(), [], VOCAB)

    def test_analysis_scores_first_draw_and_binds_judge_to_it(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(c, "PRIVATE", Path(tmp)):
            root = Path(tmp)
            arm = root / "arms/decomp"
            directory = arm / "ctx"
            directory.mkdir(parents=True)
            (root / "contexts").mkdir()
            context = b'{"tools": []}'
            (root / "contexts/ctx.json").write_bytes(context)
            manifest = dict(
                contexts=[
                    dict(
                        key="ctx",
                        index=0,
                        seeds=[7],
                        expected_prompt_tokens=100,
                        sha256=hashlib.sha256(context).hexdigest(),
                    )
                ]
            )
            (arm / "config.json").write_text(
                json.dumps(dict(manifest_sha256="test", stop_cause="log"))
            )
            (directory / "seed-7.json").write_text(
                json.dumps(dict(context="ctx", seed=7, warmup=False, t_send=0.020))
            )
            clean = stream(response_id="clean")
            (directory / "seed-7.sse").write_bytes(clean)
            for stamp in (10, 9):
                (directory / f"seed-7.failed-{stamp}.json").write_text(
                    '{"reason": "reasoning_byte_mismatch"}'
                )
                (directory / f"seed-7.failed-{stamp}.sse").write_bytes(
                    stream(discarded=stamp, orphans=1, response_id=f"retry-{stamp}")
                )
            records = [
                dict(
                    artifact_type="ninfer_serve_request_log",
                    schema_version=25,
                    event="request_done",
                    request=dict(protocol="openai_chat_completions", response_id=response_id),
                    result=dict(finish_reason="stop_token", stop_cause=cause, tool_call_count=0),
                )
                for response_id, cause in (("retry-9", "content_close"), ("clean", "eos"))
            ]
            (arm / "server-requests-test.jsonl").write_text("\n".join(map(json.dumps, records)))
            rows, info = analyze.score_arm(root, "decomp", manifest, "test", VOCAB)
            row = rows["ctx", 0]
            self.assertEqual(row["discarded_reasoning_tokens"], 9)
            self.assertEqual(row["stop_cause"], "content_close")
            self.assertEqual(row["capture_file"], "ctx/seed-7.failed-9.sse")
            self.assertEqual((directory / "seed-7.sse").read_bytes(), clean)
            out = c.private_dir(root / "analysis", create=True)
            analyze.judge(out, "decomp", rows, info)
            summary = analyze.summarize(rows, info, manifest, {})
            self.assertEqual(
                (summary["loops"], summary["recovery_retried"], summary["reclassified"]), (1, 1, 1)
            )
            [item] = json.loads((out / "decomp-worklist.json").read_bytes())["rows"]
            self.assertEqual(item["file"], row["capture_file"])
            self.assertEqual(
                item["capture_sha256"],
                hashlib.sha256((arm / item["file"]).read_bytes()).hexdigest(),
            )


if __name__ == "__main__":
    unittest.main()
