"""The served acceptance-suite clients against the mock server, the sandbox and the analyzers.

Everything runs on the CPU: the mock replays canned OpenAI and Anthropic replies (streaming and
not), including malformed tool calls and broken streams, so the parsing and scoring are proven
before any GPU time.
"""

from __future__ import annotations

import contextlib
import io
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.bench import (
    acceptance_report,
    agent_sandbox,
    analyze_mask_overlap,
    compare_agent_runs,
    run_agent_loop,
    run_constrained_output,
    run_long_context,
    run_p8_smoke,
)
from tools.bench.mock_serve import MockServe, Reply, Responder

# Malformed first replies by task index (tasks with index % 4 == 3 use Anthropic).
INJECT = {
    "intervals-touching": "unparsable",
    "roman-subtractive": "unknown_tool",
    "slugify-runs": "schema_invalid",
    "lru-get-refresh": "unparsable",
    "semver-numeric": "leak",
    "csv-doubled-quote": "length",
    "stats-mode": "no_done",
    "textutils-wrap": "leak",
    "matrix-transpose": "bad_chunk",
    "intervals-total-length": "http_500",
    "roman-parse": "no_done",
}


def run_main(module, argv: list[str]) -> int:
    with (
        patch.object(sys, "argv", [module.__name__, *argv]),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        try:
            return module.main()
        except SystemExit as exit_:
            return exit_.code


class TemporaryDirectoryTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp = Path(directory.name)


class SandboxTest(TemporaryDirectoryTest):
    def setUp(self) -> None:
        super().setUp()
        self.project, self.tasks = agent_sandbox.load_tasks()

    def sandbox(self, task: dict | None = None) -> agent_sandbox.Sandbox:
        sandbox = agent_sandbox.Sandbox(
            self.project, task or {**self.tasks[0], "edits": []}, self.tmp
        )
        self.addCleanup(sandbox.remove)
        return sandbox

    def test_tasks_fail_before_and_pass_after_the_fix(self) -> None:
        self.assertTrue(self.sandbox().run_tests().passed)
        for task in self.tasks:
            with self.subTest(task=task["id"]):
                self.assertFalse(self.sandbox(task).score().passed)
                self.assertTrue(self.sandbox({**task, "edits": []}).score().passed)

    def test_paths_stay_inside_the_repository(self) -> None:
        sandbox = self.sandbox()
        outside = self.tmp / "outside.txt"
        outside.write_text("secret")
        (sandbox.repo / "link").symlink_to(outside)
        for path in (
            "../outside.txt",
            "/etc/passwd",
            "minikit/../../outside.txt",
            "link",
            "~/x",
            "",
        ):
            with self.subTest(path=path):
                self.assertTrue(sandbox.call("read_file", {"path": path}).startswith("error: "))
                self.assertTrue(
                    sandbox.call("write_file", {"path": path, "content": "x"}).startswith("error: ")
                )
        self.assertEqual(outside.read_text(), "secret")
        self.assertIn("minikit/", sandbox.call("list_dir", {"path": "."}))
        self.assertIn(
            "def merge_intervals", sandbox.call("grep", {"pattern": "def merge", "glob": "*.py"})
        )
        # Operating-system and encoding errors become tool errors, not harness crashes.
        for name, arguments in (
            ("write_file", {"path": "minikit/lru.py/x.py", "content": "x"}),
            ("write_file", {"path": "lone.py", "content": "\ud800"}),
            ("grep", {"pattern": "a\x00b"}),
        ):
            with self.subTest(name=name, arguments=arguments):
                self.assertTrue(sandbox.call(name, arguments).startswith("error: "))
        too_big = "x" * (agent_sandbox.WRITE_LIMIT_BYTES + 1)
        self.assertTrue(
            sandbox.call("write_file", {"path": "big.txt", "content": too_big}).startswith(
                "error: "
            )
        )

    def test_test_code_cannot_escape_the_sandbox(self) -> None:
        sandbox = self.sandbox()
        target = self.tmp / "escaped.txt"
        sandbox.write_file(
            "tests/test_escape.py",
            "import os, socket, subprocess, unittest\n"
            "class Escape(unittest.TestCase):\n"
            "    def test_socket(self):\n"
            "        socket.socket()\n"
            "    def test_subprocess(self):\n"
            "        subprocess.run(['true'])\n"
            "    def test_fork(self):\n"
            "        os.fork()\n"
            f"    def test_write(self):\n"
            f"        open({str(target)!r}, 'w')\n"
            "    def test_raise_limits(self):\n"
            "        import resource\n"
            "        resource.setrlimit(resource.RLIMIT_CPU, (-1, -1))\n"
            "    def test_write_inside(self):\n"
            "        open('inside.txt', 'w').write('ok')\n",
        )
        run = sandbox.run_tests("tests.test_escape")
        self.assertFalse(run.passed)
        self.assertIn("errors=5", run.output)
        self.assertEqual(run.output.count("PermissionError: sandbox:"), 5)
        self.assertFalse(target.exists())
        self.assertTrue((sandbox.repo / "inside.txt").exists())

    def test_runaway_tests_are_killed(self) -> None:
        sandbox = self.sandbox()
        sandbox.write_file(
            "tests/test_spin.py",
            "import unittest\nclass Spin(unittest.TestCase):\n    def test(self):\n        while True: pass\n",
        )
        with patch.object(agent_sandbox, "TEST_TIMEOUT_S", 2):
            run = sandbox.run_tests("tests.test_spin")
        self.assertTrue(run.timed_out)
        self.assertFalse(run.passed)

    def test_shadowing_the_runner_does_not_pass_scoring(self) -> None:
        sandbox = self.sandbox(self.tasks[0])
        sandbox.write_file("unittest.py", "import sys\nsys.exit(0)\n")
        self.assertFalse(sandbox.score().passed)

    def test_scoring_restores_the_pristine_tests(self) -> None:
        task = self.tasks[0]
        sandbox = self.sandbox(task)
        sandbox.write_file(
            "tests/test_intervals.py",
            "import unittest\nclass Trivial(unittest.TestCase):\n    def test(self):\n        pass\n",
        )
        self.assertTrue(sandbox.run_tests("tests.test_intervals").passed)
        self.assertFalse(sandbox.score().passed)


class ClassifyCallTest(unittest.TestCase):
    def test_verdicts(self) -> None:
        cases = {
            ("read_file", '{"path": "a.py"}'): "valid",
            ("read_file", '{"path": "a.py", "start_line": 2}'): "valid",
            ("run_tests", "{}"): "valid",
            ("delete_repo", "{}"): "unknown_tool",
            ("read_file", '{"path": "a.py"'): "unparsable",
            ("read_file", '["a.py"]'): "unparsable",
            ("read_file", '{"path": 7}'): "schema_invalid",
            ("read_file", '{"path": "a", "start_line": 0}'): "schema_invalid",
            ("read_file", '{"path": "a", "start_line": true}'): "schema_invalid",
            ("read_file", '{"path": "a", "mode": "r"}'): "schema_invalid",
            ("write_file", '{"path": "a"}'): "schema_invalid",
        }
        for (name, arguments), verdict in cases.items():
            with self.subTest(name=name, arguments=arguments):
                self.assertEqual(run_agent_loop.classify_call(name, arguments)[0], verdict)


class AgentLoopTest(TemporaryDirectoryTest):
    def run_loop(self, stream: bool) -> dict:
        output = self.tmp / "agent.json"
        argv = [
            "--model",
            "mock",
            "--levels",
            "4",
            "--tasks",
            "12",
            "--sandbox-dir",
            str(self.tmp / "sb"),
            "--output",
            str(output),
        ]
        with MockServe(Responder(INJECT)) as mock:
            code = run_main(
                run_agent_loop,
                ["--port", str(mock.port), *argv, *([] if stream else ["--no-stream"])],
            )
        self.assertEqual(code, 1)
        return json.loads(output.read_text())

    def test_scoring_counts_every_malformation(self) -> None:
        for stream in (True, False):
            with self.subTest(stream=stream):
                report = self.run_loop(stream)
                level = report["levels"][0]
                self.assertEqual(level["protocols"], {"openai": 9, "anthropic": 3})
                self.assertEqual(level["unparsable"], 2)
                self.assertEqual(level["unknown_tool"], 1)
                self.assertEqual(level["schema_invalid"], 1)
                self.assertEqual(level["invalid_calls"], 4)
                self.assertEqual(level["leaked_tags"], 2)
                self.assertEqual(level["bad_finish"], 1)
                self.assertEqual(level["http_errors"], 1)
                # no_done (OpenAI and Anthropic) and bad_chunk only exist on streams.
                self.assertEqual(level["protocol_defects"], 3 if stream else 0)
                self.assertEqual(level["successes"], 10)
                self.assertFalse(level["pass"])
                ends = {record["task"]: record["end"] for record in report["records"]["4"]}
                self.assertEqual(ends["csv-doubled-quote"], "bad_finish")
                self.assertEqual(ends["intervals-total-length"], "http_error")
        self.assertEqual(list((self.tmp / "sb").iterdir()), [])

    def test_clean_run_passes(self) -> None:
        output = self.tmp / "agent.json"
        with MockServe() as mock:
            code = run_main(
                run_agent_loop,
                [
                    "--port",
                    str(mock.port),
                    "--model",
                    "mock",
                    "--levels",
                    "1",
                    "2",
                    "--sandbox-dir",
                    str(self.tmp),
                    "--output",
                    str(output),
                ],
            )
        self.assertEqual(code, 0)
        levels = json.loads(output.read_text())["levels"]
        self.assertTrue(all(level["pass"] and level["success_rate"] == 1.0 for level in levels))
        self.assertEqual([level["tasks"] for level in levels], [4, 4])

    def test_tasks_after_the_deadline_are_skipped(self) -> None:
        output = self.tmp / "agent.json"
        with MockServe() as mock:
            code = run_main(
                run_agent_loop,
                [
                    "--port",
                    str(mock.port),
                    "--model",
                    "mock",
                    "--levels",
                    "2",
                    "--deadline",
                    "0",
                    "--sandbox-dir",
                    str(self.tmp),
                    "--output",
                    str(output),
                ],
            )
        self.assertEqual(code, 1)
        level = json.loads(output.read_text())["levels"][0]
        self.assertEqual((level["skipped"], level["successes"]), (4, 0))

    def test_unreachable_server_is_hard(self) -> None:
        output = self.tmp / "agent.json"
        with MockServe() as mock:
            port = mock.port
        code = run_main(
            run_agent_loop,
            [
                "--port",
                str(port),
                "--model",
                "mock",
                "--levels",
                "1",
                "--sandbox-dir",
                str(self.tmp),
                "--output",
                str(output),
            ],
        )
        self.assertEqual(code, 2)


class SuiteClientsTest(TemporaryDirectoryTest):
    def test_smoke_long_context_and_constrained_pass_on_the_mock(self) -> None:
        with MockServe() as mock:
            port = ["--port", str(mock.port)]
            self.assertEqual(
                run_main(
                    run_p8_smoke,
                    [
                        *port,
                        "--sandbox-dir",
                        str(self.tmp),
                        "--output",
                        str(self.tmp / "smoke.json"),
                    ],
                ),
                0,
            )
            self.assertEqual(
                run_main(
                    run_long_context, [*port, "--output", str(self.tmp / "long_context.json")]
                ),
                0,
            )
            self.assertEqual(
                run_main(
                    run_constrained_output,
                    [
                        *port,
                        "--levels",
                        "1",
                        "4",
                        "--output",
                        str(self.tmp / "constrained-c1.json"),
                    ],
                ),
                0,
            )
        smoke = json.loads((self.tmp / "smoke.json").read_text())
        self.assertEqual(len(smoke["results"]), 16)
        self.assertTrue(all(smoke["checks"].values()))
        # One warmup round, then the measured rounds in A B B A order at each level; the report
        # pools the two measured waves of each kind.
        waves = json.loads((self.tmp / "constrained-c1.json").read_text())
        self.assertEqual(
            [(w["C"], w["warmup"], w["round"], w["constrained"]) for w in waves],
            [
                (level, warmup, index, constrained)
                for level in (1, 4)
                for warmup, index, constrained in (
                    (True, 0, True),
                    (True, 0, False),
                    (False, 0, True),
                    (False, 0, False),
                    (False, 1, False),
                    (False, 1, True),
                )
            ],
        )
        _, detail = acceptance_report.constrained_rows(waves, None, {}, 0.9)
        self.assertEqual([row[:2] for row in detail], [["C1", "2 / 2"], ["C4", "2 / 2"]])

    def test_smoke_rejects_a_wrong_answer_and_a_rejected_xhigh(self) -> None:
        class Wrong(Responder):
            def __call__(self, path, body):
                if (
                    body.get("reasoning_effort") or (body.get("output_config") or {}).get("effort")
                ) == "xhigh":
                    return Reply(
                        status=400,
                        error_code="reasoning_effort_not_supported",
                        error_message="reasoning effort 'xhigh' is not supported",
                    )
                reply = super().__call__(path, body)
                reply.content = reply.content.replace(
                    "int(match.group(1))", "int(match.group(1)) + 1"
                )
                return reply

        with MockServe(Wrong()) as mock:
            code = run_main(
                run_p8_smoke,
                [
                    "--port",
                    str(mock.port),
                    "--sandbox-dir",
                    str(self.tmp),
                    "--output",
                    str(self.tmp / "smoke.json"),
                ],
            )
        self.assertEqual(code, 1)
        checks = json.loads((self.tmp / "smoke.json").read_text())["checks"]
        self.assertEqual(checks, {"codegen": False, "budget": True, "none": True, "xhigh": False})

    def test_long_context_needle_lies_at_its_depth(self) -> None:
        modules, path, value = run_long_context.corpus(5, 100, 0.45)
        holders = [p for p, text in modules if f"RETRY_BUDGET_MS = {value}" in text]
        self.assertEqual(holders, [path])
        self.assertEqual([p for p, _ in modules].index(path), 45)


class MaskOverlapTest(TemporaryDirectoryTest):
    def test_slack_and_late_rounds(self) -> None:
        database = self.tmp / "trace.sqlite"
        db = sqlite3.connect(database)
        db.executescript(
            "CREATE TABLE StringIds (id INTEGER, value TEXT);"
            "CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, textId INTEGER);"
            "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, streamId INTEGER, shortName INTEGER);"
            "CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER, copyKind INTEGER, bytes INTEGER);"
        )
        db.executemany(
            "INSERT INTO StringIds VALUES (?, ?)",
            [
                (1, "token_grammar.masks"),
                (2, "forward_kernel"),
                (3, "sampling_p_less_mass_sample_kernel"),
                (4, "speculative_accept_greedy_drafts_kernel"),
            ],
        )
        ms = 1_000_000
        row = analyze_mask_overlap.DEEPSEEK_MASK_ROW_BYTES
        # Round 1: fill 0-1 ms, upload ends 1.2 ms, forward ends 20 ms, sampler 20.01 ms: slack 18.8.
        # Round 2: fill 30-55 ms, upload ends 55.5 ms, forward ends 50 ms, sampler 55.6 ms: late.
        db.executemany(
            "INSERT INTO NVTX_EVENTS VALUES (?, ?, NULL, ?)",
            [(0, 1 * ms, 1), (30 * ms, 55 * ms, 1)],
        )
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?)",
            [
                (0, 20 * ms, 7, 2),
                (20 * ms + 10_000, 21 * ms, 7, 3),
                (30 * ms, 50 * ms, 7, 2),
                (55_600_000, 56 * ms, 7, 3),
                (60 * ms, 61 * ms, 7, 4),
            ],
        )
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?, ?)",
            # Mask uploads of two rows, plus a sampling-config upload after round 1's forward
            # (as the last prefill step issues it), which is not a mask upload.
            [
                (1_100_000, 1_200_000, 1, 2 * row),
                (20_002_000, 20_004_000, 1, 96),
                (55_100_000, 55_500_000, 1, 2 * row),
            ],
        )
        db.commit()
        db.close()
        report = analyze_mask_overlap.analyze(database, analyze_mask_overlap.DEFAULT_SAMPLER, row)
        self.assertEqual(report["grammar_rounds"], 2)
        self.assertEqual(report["late_rounds"], 1)
        self.assertEqual(report["speculative_rounds"], 1)
        self.assertEqual(report["slack_ms"]["max"], 18.8)
        self.assertEqual(report["slack_ms"]["min"], -5.5)
        self.assertEqual(report["fill_ms"]["max"], 25.0)


class ReportTest(TemporaryDirectoryTest):
    def test_report_marks_hard_failures_and_missing_items(self) -> None:
        (self.tmp / "steps-main.jsonl").write_text(
            '{"name": "smoke", "rc": 0, "seconds": 60, "timeout_s": 600}\n'
            '{"name": "agent-c1", "rc": 124, "seconds": 600, "timeout_s": 600}\n'
        )
        baseline = self.tmp / "baseline.json"
        baseline.write_text("{}")
        output = self.tmp / "report.md"
        run_main(
            acceptance_report, [str(self.tmp), "--baseline", str(baseline), "--output", str(output)]
        )
        text = output.read_text()
        self.assertIn("Hard failure: agent-c1", text)
        self.assertIn(
            "| Multi-turn agent loop | FAIL | agent-c1 (exit 124, no complete report) |", text
        )
        self.assertIn("| Long-context needle (32K, 100K) | not run |", text)

    def test_constrained_rates_pool_measured_waves_only(self) -> None:
        def wave(constrained, warmup, decode_tokens, decode_seconds):
            return {
                "C": 4,
                "constrained": constrained,
                "warmup": warmup,
                "invalid": [],
                "tokens": decode_tokens,
                "seconds": decode_seconds,
                "decode_tokens": decode_tokens,
                "decode_seconds": decode_seconds,
            }

        # The warmup waves' rates (1 and 100 tok/s) must not enter the pooled rates:
        # constrained (100 + 300) / (2 + 6) = 50 tok/s, plain (200 + 200) / (4 + 4) = 50 tok/s.
        records = [
            wave(True, True, 10, 10.0),
            wave(False, True, 100, 1.0),
            wave(True, False, 100, 2.0),
            wave(False, False, 200, 4.0),
            wave(False, False, 200, 4.0),
            wave(True, False, 300, 6.0),
        ]
        rows, detail = acceptance_report.constrained_rows(records, None, {}, 0.9)
        self.assertEqual(detail[0][1:4], ["2 / 2", "50.0 / 50.0", "1.000"])
        self.assertEqual(rows[0][1], acceptance_report.verdict(True))
        # A level that measured only one kind has no ratio and fails the criterion.
        rows, _ = acceptance_report.constrained_rows(records[:3], None, {}, 0.9)
        self.assertEqual(rows[0][1], acceptance_report.verdict(False))


class Recording(Responder):
    """The default responder, keeping every request body."""

    def __init__(self, inject: dict[str, str]) -> None:
        super().__init__(inject)
        self.bodies: list[dict] = []

    def __call__(self, path, body):
        self.bodies.append(body)
        return super().__call__(path, body)


class CompareTest(TemporaryDirectoryTest):
    def run_loop(self, name: str, inject: dict[str, str], *extra: str) -> Path:
        output = self.tmp / name
        output.mkdir()
        self.responder = Recording(inject)
        with MockServe(self.responder, model_id=name) as mock:
            for level in ("1", "4"):
                run_main(
                    run_agent_loop,
                    [
                        "--port",
                        str(mock.port),
                        "--model",
                        name,
                        "--levels",
                        level,
                        "--temperature",
                        "1.5",
                        "--reasoning-effort",
                        "xhigh",
                        "--sandbox-dir",
                        str(self.tmp / "sb"),
                        "--output",
                        str(output / f"agent-c{level}.json"),
                        *extra,
                    ],
                )
        return output

    def test_two_runs_side_by_side(self) -> None:
        clean = self.run_loop("first", {})
        faulty = self.run_loop(
            "second", {"intervals-touching": "unparsable", "roman-subtractive": "schema_invalid"}
        )
        report = self.tmp / "compare.md"
        code = run_main(
            compare_agent_runs,
            ["--run", "A", str(clean), "--run", "B", str(faulty), "--output", str(report)],
        )
        self.assertEqual(code, 0)
        text = report.read_text()
        self.assertIn("- every compared setting matches", text)
        self.assertIn("| model | first | second |", text)
        self.assertIn("| server | models: first; target mock, p_less true |", text)
        self.assertIn("| Task success | 4/4 (1.00) | 4/4 (1.00) |", text)
        # C4 runs eight tasks: the two injected first replies are the only malformed calls.
        self.assertIn("| Malformed calls | 0 | 2 |", text)
        self.assertIn("| - unparsable arguments | 0 | 1 |", text)
        self.assertIn("| - schema-invalid arguments | 0 | 1 |", text)
        self.assertIn("| intervals-touching | 1/1 | 1/1 |", text)
        self.assertIn("## C1", text)
        self.assertIn("## C4", text)
        # Both protocols carry the model, temperature and effort the comparison fixes.
        bodies = self.responder.bodies
        self.assertTrue(all(b["model"] == "second" and b["temperature"] == 1.5 for b in bodies))
        self.assertTrue(
            all(
                b.get("reasoning_effort", (b.get("output_config") or {}).get("effort")) == "xhigh"
                for b in bodies
            )
        )
        self.assertEqual({"output_config" in b for b in bodies}, {True, False})

    def test_tasks_cut_by_time_are_flagged(self) -> None:
        first = self.run_loop("first", {})
        late = self.run_loop("second", {}, "--deadline", "0")
        warnings = compare_agent_runs.compare(
            compare_agent_runs.Run("A", first), compare_agent_runs.Run("B", late), "t"
        )[1]
        self.assertEqual(
            warnings,
            [
                "C1: B has 4 task(s) cut by time (timeout or skipped)",
                "C4: B has 8 task(s) cut by time (timeout or skipped)",
            ],
        )

    def test_differing_request_settings_are_flagged(self) -> None:
        first = self.run_loop("first", {})
        second = self.run_loop("second", {}, "--max-tokens", "4096")
        code = run_main(compare_agent_runs, ["--run", "A", str(first), "--run", "B", str(second)])
        self.assertEqual(code, 0)
        warnings = compare_agent_runs.compare(
            compare_agent_runs.Run("A", first), compare_agent_runs.Run("B", second), "t"
        )[1]
        self.assertEqual(warnings, ["setting `max_tokens` differs: '6144' vs '4096'"])

    def test_percentiles_are_nearest_rank(self) -> None:
        values = [float(v) for v in range(1, 21)]
        self.assertEqual(compare_agent_runs.nearest_rank(values, 0.95), 19.0)
        self.assertEqual(compare_agent_runs.nearest_rank(values[:3], 0.95), 3.0)
        self.assertIsNone(compare_agent_runs.nearest_rank([], 0.95))


if __name__ == "__main__":
    unittest.main()
