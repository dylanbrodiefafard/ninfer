"""CPU-only tests using synthetic Chat completion streams and stop logs."""

import hashlib
import http.client
import io
import json
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import analyze
import common as c

REASON = ("reasoning_content", "Reason", True)
MORE = ("reasoning_content", "More", True)
ORPHAN = ("reasoning_content", "\n\n", False)
SEPARATOR_LOGPROBS = {"content": None, "refusal": None, "reasoning_content": []}
ABSENT = object()
ANSWER = ("content", "Answer.", True)
REPEAT = ("reasoning_content", "Again.\n", True)
HELD_OPENER = ("content", "", c.DSML_BLOCK_OPENER[:6])
VOCAB = {s.encode(): i for i, (_, s, _) in enumerate((REASON, MORE, ORPHAN, ANSWER, REPEAT))}
VOCAB[HELD_OPENER[2]] = len(VOCAB)


def stream(
    segments=(REASON, MORE, ANSWER),
    *,
    cause=None,
    outcome="retried",
    attempts=1,
    tool_free=False,
    discarded=0,
    separator_logprobs=SEPARATOR_LOGPROBS,
    response_id="test",
    hosted=False,
    server_error=False,
):
    def event(delta, *, finish=None, usage=None, channel=None, token=None):
        choice = dict(index=0, delta=delta, finish_reason=finish)
        if channel is not None:
            entry = dict(bytes=list(token or delta[channel].encode()), logprob=-1.0)
            choice["logprobs"] = {
                "content": None,
                "refusal": None,
                channel: [dict(entry, top_logprobs=[entry] * c.ALTERNATIVES)],
            }
        elif delta == {"reasoning_content": "\n\n"} and separator_logprobs is not ABSENT:
            choice["logprobs"] = separator_logprobs
        return chunk([choice], usage)

    def chunk(choices, usage):
        return dict(
            id=response_id,
            object="chat.completion.chunk",
            created=0,
            model="synthetic",
            choices=choices,
            usage=usage,
        )

    usage = dict(
        prompt_tokens=100,
        completion_tokens=sum(bool(token) for _, _, token in segments) + discarded,
        completion_tokens_details=dict(
            reasoning_tokens=sum(ch == "reasoning_content" and bool(t) for ch, _, t in segments)
            + discarded
        ),
    )
    if cause is not None:
        recovery = dict(
            outcome=outcome, cause=cause, attempts=attempts, discarded_reasoning_tokens=discarded
        )
        if tool_free is not ABSENT:
            recovery["tool_free_retry"] = tool_free
        usage["prompt_tokens_details"] = dict(ninfer=dict(recovery=recovery))
    events = [
        event(dict(role="assistant", content="")),
        *(
            event(
                {ch: text},
                channel=ch if token else None,
                token=token if token is not True else None,
            )
            for ch, text, token in segments
        ),
    ]
    if server_error:
        events.append({"error": {"message": "synthetic server error"}})
        return b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
    events.append(event({}, finish="stop", usage=usage))
    if not hosted:
        events.append(chunk([], usage))
    return (
        b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events) + b"data: [DONE]\n\n"
    )


class RecoveryTest(unittest.TestCase):
    def test_orphan_at_retry_boundary_and_logged_separator(self):
        logged_separator = (*ORPHAN[:2], True)
        for segments, published in (
            ((REASON, ORPHAN, ANSWER), 1),
            ((REASON, ANSWER, ORPHAN, ANSWER), 1),
            ((REASON, ORPHAN, logged_separator, MORE, ANSWER), 3),
            ((REASON, logged_separator, ANSWER), 2),
        ):
            with self.subTest(published=published):
                row = c.parse_local(
                    stream(segments, cause="repeated_reasoning", discarded=25).splitlines(),
                    [],
                    VOCAB,
                )
                self.assertEqual(row["reasoning_published"], published)
                self.assertEqual(row["discarded_reasoning_tokens"], 25)
                self.assertEqual(row["loop"], 0)
        logged = c.parse_local(stream((REASON, logged_separator, ANSWER)).splitlines(), [], VOCAB)
        self.assertEqual(logged["reasoning_published"], 2)

    def test_tool_nudge_and_duplicate_call_retry_boundaries(self):
        for outcome, cause, attempts in (
            ("nudged", "tool_loop_nudge", 1),
            ("affirmed_repeat", "tool_loop_nudge", 1),
            ("tool_free_answer", "tool_loop_escalation", 2),
        ):
            with self.subTest(outcome=outcome):
                raw = stream(
                    (REASON, ORPHAN, ANSWER),
                    cause=cause,
                    outcome=outcome,
                    attempts=attempts,
                    tool_free=outcome == "tool_free_answer",
                )
                row = c.parse_local(raw.splitlines(), [], VOCAB)
                self.assertEqual((row["recovery_retried"], row["recovery_cause"]), (1, cause))
                self.assertEqual(row["reasoning_published"], 1)
        raw = stream((REASON, HELD_OPENER, ORPHAN, MORE, ANSWER), cause="duplicate_tool_call")
        row = c.parse_local(raw.splitlines(), [], VOCAB)
        self.assertEqual(row["recovery_cause"], "duplicate_tool_call")
        self.assertEqual(row["reasoning_published"], 2)
        self.assertIsNone(row["broken_call"])
        self.assertEqual(row["action"], "answer")
        with self.assertRaisesRegex(c.RowError, "^content_byte_mismatch$"):
            raw = stream((REASON, HELD_OPENER, MORE, ANSWER), cause="duplicate_tool_call")
            c.parse_local(raw.splitlines(), [], VOCAB)

    def test_multiple_separators_need_multiple_started_attempts(self):
        segments = (REASON, ORPHAN, MORE, ORPHAN, ANSWER)
        raw = stream(segments, cause="repeated_reasoning", attempts=2)
        self.assertEqual(c.parse_local(raw.splitlines(), [], VOCAB)["reasoning_published"], 2)
        with self.assertRaisesRegex(c.RowError, "^reasoning_byte_mismatch$"):
            raw = stream(segments, cause="repeated_reasoning", attempts=1)
            c.parse_local(raw.splitlines(), [], VOCAB)

    def test_separator_needs_exact_logprobs_enabled_wire_shape(self):
        for logprobs in (
            ABSENT,
            None,
            {},
            {"reasoning_content": []},
            dict(SEPARATOR_LOGPROBS, reasoning_content=None),
            dict(SEPARATOR_LOGPROBS, content=[]),
            dict(SEPARATOR_LOGPROBS, refusal=[]),
            dict(SEPARATOR_LOGPROBS, unknown=None),
        ):
            with (
                self.subTest(logprobs=logprobs),
                self.assertRaisesRegex(c.RowError, "^reasoning_byte_mismatch$"),
            ):
                raw = stream(
                    (REASON, ORPHAN, ANSWER),
                    cause="repeated_reasoning",
                    separator_logprobs=logprobs,
                )
                c.parse_local(raw.splitlines(), [], VOCAB)
        for channel, text, reason in (
            ("reasoning_content", "\n", "reasoning_byte_mismatch"),
            ("reasoning_content", "\n\n\n", "reasoning_byte_mismatch"),
            ("content", "\n\n", "content_byte_mismatch"),
        ):
            with (
                self.subTest(channel=channel, text=text),
                self.assertRaisesRegex(c.RowError, f"^{reason}$"),
            ):
                raw = stream((REASON, (channel, text, False), ANSWER), cause="repeated_reasoning")
                c.parse_local(raw.splitlines(), [], VOCAB)

    def test_terminal_retry_does_not_fund_a_separator(self):
        cases = (
            (1, (REASON, ORPHAN, ANSWER)),
            (2, (REASON, ORPHAN, MORE, ORPHAN, ANSWER)),
            (4, (REASON, ORPHAN, MORE, ORPHAN, REASON, ORPHAN, ANSWER)),
        )
        for attempts, segments in cases:
            with self.subTest(attempts=attempts):
                options = dict(
                    cause="tool_loop_escalation",
                    outcome="tool_free_answer",
                    attempts=attempts,
                    tool_free=True,
                )
                raw = stream(segments, **options)
                with self.assertRaisesRegex(c.RowError, "^reasoning_byte_mismatch$"):
                    c.parse_local(raw.splitlines(), [], VOCAB)
                valid = stream((*segments[:-2], ANSWER), **options)
                self.assertEqual(
                    c.parse_local(valid.splitlines(), [], VOCAB)["recovery_retried"], 1
                )

    def test_invalid_orphans_fail_even_if_final_text_would_match(self):
        for segments in (
            (ORPHAN, REASON, ANSWER),
            (REASON, ORPHAN, ORPHAN, ANSWER),
            # Prior text is not evidence of a prior token: its logprob arrives too late.
            ((*REASON[:2], False), ORPHAN, ("reasoning_content", "", b"Reason"), ANSWER),
        ):
            with (
                self.subTest(segments=segments),
                self.assertRaisesRegex(c.RowError, "^reasoning_byte_mismatch$"),
            ):
                c.parse_local(stream(segments, cause="repeated_reasoning").splitlines(), [], VOCAB)
        for options in ({}, {"cause": "repeated_reasoning", "tool_free": ABSENT}):
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(c.RowError, "^reasoning_byte_mismatch$"),
            ):
                c.parse_local(stream((REASON, ORPHAN, ANSWER), **options).splitlines(), [], VOCAB)

    def test_visible_loops_and_local_recovery_are_independent(self):
        segments = (REPEAT,) * 20 + (ANSWER,)
        visible = stream(segments)
        local_rows = [
            c.parse_local(raw.splitlines(), [], VOCAB)
            for raw in (
                visible,
                stream(segments, cause="repeated_reasoning"),
                stream(cause="repeated_reasoning"),
                stream(cause="tool_schema_invalid"),
                stream(cause="not_a_wire_cause"),
            )
        ]
        hosted = c.parse_hosted(
            stream(segments, hosted=True).splitlines(), [], dict(client_tokens=21, client_cap=False)
        )
        self.assertEqual([r["loop"] for r in local_rows], [1, 1, 0, 0, 0])

        def summarize(rows, *, hosted):
            for row in rows:
                row.update(key="ctx", judged=None, reclassified=0)
            return analyze.summarize(
                dict(enumerate(rows)),
                dict(
                    hosted=hosted,
                    missing=0,
                    invalid={},
                    failed_attempts={},
                    stop_cause=None if hosted else "log",
                    worklist_rows=0,
                    judged=False,
                ),
                dict(contexts=[dict(key="ctx", index=0, expected_prompt_tokens=100)]),
                {},
            )

        local = summarize(local_rows, hosted=False)
        self.assertEqual(local["loops"], 2)
        self.assertEqual(local["repeated_reasoning_retries"], 2)
        self.assertEqual(local["other_recovery_retries"], {"tool_schema_invalid": 1, "unknown": 1})
        reference = summarize([hosted], hosted=True)
        self.assertEqual(reference["loops"], 1)
        self.assertNotIn("repeated_reasoning_retries", reference)
        self.assertNotIn("other_recovery_retries", reference)


class DrawSelectionTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(c, "PRIVATE", self.root))
        self.arm = self.root / "arms/cal1"
        self.directory = self.arm / "ctx"
        self.directory.mkdir(parents=True)
        (self.root / "contexts").mkdir()
        context = b'{"tools": []}'
        (self.root / "contexts/ctx.json").write_bytes(context)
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
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        self.manifest, self.manifest_sha = c.load_manifest(self.root)
        c.bind_config(
            self.arm,
            dict(
                arm="cal1",
                profile="cal1",
                manifest_sha256=self.manifest_sha,
                cap=c.CAP,
                width=c.WIDTH,
                alternatives=c.ALTERNATIVES,
                first_seed=c.FIRST_SEED,
                stop_cause="log",
                labels_sha256=None,
                server_sha256="fake",
            ),
        )

    def archive(self, stamp, *, cause="repeated_reasoning", outcome="retried"):
        (self.directory / f"seed-7.failed-{stamp}.json").write_text(
            '{"reason": "reasoning_byte_mismatch"}'
        )
        (self.directory / f"seed-7.failed-{stamp}.sse").write_bytes(
            stream(
                (REASON, ORPHAN, ANSWER),
                cause=cause,
                outcome=outcome,
                discarded=stamp,
                response_id=f"retry-{stamp}",
            )
        )

    def seal(self, t_send):
        (self.directory / "seed-7.json").write_text(
            json.dumps(dict(context="ctx", seed=7, warmup=False, t_send=t_send))
        )
        (self.directory / "seed-7.sse").write_bytes(stream(response_id="clean"))

    def log(self, *stops):
        records = [
            dict(
                artifact_type="ninfer_serve_request_log",
                schema_version=25,
                event="request_done",
                request=dict(protocol="openai_chat_completions", response_id=response_id),
                result=dict(finish_reason="stop_token", stop_cause=cause, tool_call_count=0),
            )
            for response_id, cause in stops
        ]
        (self.arm / "server-requests-test.jsonl").write_text("\n".join(map(json.dumps, records)))

    def resume(self):
        worker = Path(__file__).with_name("worker.py")
        argv = [str(worker), str(self.root), "cal1", "cal1", "unused", "unused", "--fake-port", "1"]
        with (
            patch.object(sys, "argv", argv),
            patch.object(sys, "path", sys.path.copy()),
            patch.object(c.os, "umask"),
            patch.object(analyze.capture, "token_ids", return_value=VOCAB),
            patch.object(
                http.client, "HTTPConnection", side_effect=AssertionError("unexpected fetch")
            ),
            redirect_stdout(io.StringIO()) as output,
        ):
            runpy.run_path(str(worker), run_name="__main__")
        return output.getvalue()

    def score(self):
        return analyze.score_arm(self.root, "cal1", self.manifest, self.manifest_sha, VOCAB)

    def test_archive_only_resume_does_not_fetch_and_joins_archive(self):
        self.archive(9, cause="tool_loop_nudge", outcome="nudged")
        self.log(("retry-9", "eos"))
        self.assertIn('stop causes {"eos": 1}', self.resume())
        self.assertFalse((self.directory / "seed-7.sse").exists())
        rows, _ = self.score()
        self.assertEqual(rows["ctx", 0]["capture_file"], "ctx/seed-7.failed-9.sse")
        self.assertEqual(rows["ctx", 0]["stop_cause"], "eos")

    def test_earliest_prior_archive_is_deterministic_and_binds_judging(self):
        self.seal(0.020)
        self.archive(10)
        self.archive(9)
        self.log(("retry-9", "content_close"), ("clean", "eos"))
        self.assertIn('stop causes {"content_close": 1}', self.resume())
        rows, info = self.score()
        self.assertEqual((rows, info), self.score())
        row = rows["ctx", 0]
        self.assertEqual(row["discarded_reasoning_tokens"], 9)
        self.assertEqual(row["stop_cause"], "content_close")
        self.assertEqual(row["capture_file"], "ctx/seed-7.failed-9.sse")
        self.assertEqual((self.directory / "seed-7.sse").read_bytes(), stream(response_id="clean"))
        out = c.private_dir(self.root / "analysis", create=True)
        analyze.judge(out, "cal1", rows, info)
        summary = analyze.summarize(rows, info, self.manifest, {})
        self.assertEqual(
            (summary["loops"], summary["repeated_reasoning_retries"], summary["reclassified"]),
            (0, 1, 1),
        )
        [item] = json.loads((out / "cal1-worklist.json").read_bytes())["rows"]
        self.assertEqual(item["file"], row["capture_file"])
        self.assertEqual(
            item["capture_sha256"],
            hashlib.sha256((self.arm / item["file"]).read_bytes()).hexdigest(),
        )

    def test_server_error_after_retry_separator_stays_on_worklist(self):
        self.seal(0.020)
        self.log(("clean", "eos"))
        raw = stream((REASON, ORPHAN), response_id="clean", server_error=True)
        (self.directory / "seed-7.sse").write_bytes(raw)
        baseline = stream((REASON,), server_error=True)
        row = c.parse_local(raw.splitlines(), [], VOCAB)
        self.assertEqual(row, c.parse_local(baseline.splitlines(), [], VOCAB))
        self.assertEqual(
            (row["recovery_retried"], row["recovery_cause"], row["discarded_reasoning_tokens"]),
            (0, None, 0),
        )

        rows, info = self.score()
        self.assertEqual(rows, {})
        self.assertEqual(info["invalid"], {"stop_cause_unattributed": 1})
        self.assertEqual(info["gpu_refill_rows"], 1)
        out = c.private_dir(self.root / "analysis", create=True)
        analyze.judge(out, "cal1", rows, info)
        [item] = json.loads((out / "cal1-worklist.json").read_bytes())["rows"]
        self.assertEqual(item["sets"], ["stream_error"])
        self.assertEqual(item["file"], "ctx/seed-7.sse")
        self.assertEqual(item["capture_sha256"], hashlib.sha256(raw).hexdigest())

    def test_archive_after_sealed_start_does_not_replace_seal(self):
        self.seal(0.008)
        self.archive(9)
        self.log(("clean", "eos"))
        self.assertIn('stop causes {"eos": 1}', self.resume())
        rows, _ = self.score()
        self.assertEqual(rows["ctx", 0]["capture_file"], "ctx/seed-7.sse")

    def test_invalid_seal_time_does_not_authorize_redraw_over_archive(self):
        self.seal(None)
        self.archive(9)
        with self.assertRaisesRegex(SystemExit, "^refused: archive_seal_identity$"):
            self.resume()
        rows, info = self.score()
        self.assertEqual(rows, {})
        self.assertEqual(info["invalid"], {"archive_seal_identity": 1})

    def test_failed_archive_join_never_falls_back_to_redraw(self):
        self.seal(0.020)
        self.archive(9)
        self.archive(10)
        self.log(("clean", "eos"), ("retry-10", "eos"))
        with self.assertRaisesRegex(SystemExit, "^stop-cause join failed$"):
            self.resume()
        rows, info = self.score()
        self.assertEqual(rows, {})
        self.assertEqual(info["invalid"], {"stop_cause_unattributed": 1})
        self.assertEqual(info["gpu_refill_rows"], 0)


if __name__ == "__main__":
    unittest.main()
