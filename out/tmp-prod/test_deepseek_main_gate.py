"""CPU contract checks for the DeepSeek main gate and production readiness history."""

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import deepseek_main_gate as gate
from deepseek_main_gate import (
    PAIRS,
    WINDOW_FIRST,
    ab_report,
    client_metrics,
    graph_witness,
    pair_cells,
    pair_order,
    require_placement,
    require_replay,
    round_metrics,
)
from deepseek_main_lineage import LEGACY_INCIDENT, LEGACY_REVISION, LEGACY_SHA, last_revision

WINDOW_LAST = 192


def timing(k, captures=0):
    return {"type": "timing", "c": 16, "k": k, "graph_preparations": captures}


class GateTest(unittest.TestCase):
    def test_same_client_work_and_forward_window_for_both_formats(self):
        results = [
            {"tokens": WINDOW_LAST + 1, "arrivals": list(range(WINDOW_LAST)), "finish": "length"},
            {
                "tokens": WINDOW_LAST + 1,
                "arrivals": list(range(1, WINDOW_LAST + 1)),
                "finish": "length",
            },
        ]
        client = client_metrics([results], WINDOW_LAST)
        self.assertEqual(client["matched_tokens"], 2 * (WINDOW_LAST - WINDOW_FIRST))
        self.assertEqual(client["client_decode_s"], WINDOW_LAST - WINDOW_FIRST + 1)
        self.assertEqual(client["p95_itg_ms"], 1000)
        self.assertEqual(client["full_width_tok_s"], 2)
        old = []
        for batch in range(WINDOW_LAST // 2):
            old.extend(
                [
                    {
                        "type": "round",
                        "batch": batch,
                        "id": i,
                        "k": 1,
                        "published": 2,
                        "accepted": 1,
                        "extent": 1,
                    }
                    for i in (1, 2)
                ]
            )
            # A different cost outside the window must not bleed into the matched secondary metric.
            ms = 10 if 1 + 2 * batch >= WINDOW_FIRST and 3 + 2 * batch <= WINDOW_LAST else 1000
            old.append(
                {"type": "timing", "batch": batch, "c": 2, "k": 1, "valid": True, "replay_ms": ms}
            )
        old.extend({"type": "request", "id": i, "output_tokens": WINDOW_LAST + 1} for i in (1, 2))
        main = [
            r | {"replay_ms": r["replay_ms"] + 3, "settlement_ms": 3}
            if r["type"] == "timing"
            else r
            for r in old
        ]
        baseline = round_metrics([(old, results)], 2, WINDOW_LAST, "production")
        self.assertEqual(baseline["round_forward_ms"], 10)
        self.assertEqual(baseline["tokens_per_round"], 4)
        self.assertEqual(
            round_metrics([(main, results)], 2, WINDOW_LAST, "main"),
            baseline | {"graph_preparations": 0},
        )
        with self.assertRaisesRegex(RuntimeError, "timing format"):
            round_metrics([(old, results)], 2, WINDOW_LAST, "main")
        with self.assertRaisesRegex(RuntimeError, "ended before"):
            client_metrics([[results[0], results[1] | {"arrivals": [0]}]], WINDOW_LAST)
        self.assertEqual(require_replay(old, results, 2, "production"), WINDOW_LAST // 2)
        capturing = [r | {"graph_preparations": 1} if r["type"] == "timing" else r for r in main]
        with self.assertRaisesRegex(RuntimeError, "0 full-width replay"):
            require_replay(capturing, results, 2, "main")

    def test_c16_witness_covers_startup_capture_and_the_warm_up(self):
        plain = [timing(0)] * 160
        self.assertEqual(graph_witness("k0", [plain, plain, plain])["first_use_captures"], {})
        with self.assertRaisesRegex(RuntimeError, "recaptured K0"):
            graph_witness("k0", [plain, [timing(0, 1), *plain]])
        fixed = [timing(5)] * 20
        result = graph_witness("k5", [[timing(5, 2), *fixed], fixed, fixed])
        self.assertEqual((result["first_use_captures"], result["recaptures"]), ({5: 2}, {}))
        # Each ramp may evict the arm; the capture in the warm-up counts as its first use.
        again = [timing(5, 2), *fixed]
        self.assertEqual(graph_witness("k5", [again, again, again])["recaptures"], {5: 2})
        with self.assertRaisesRegex(RuntimeError, "recaptured K5 in wave 1"):
            graph_witness("k5", [again, [*fixed, timing(5, 1)]])
        with self.assertRaisesRegex(RuntimeError, "did not witness"):
            graph_witness("k5", [fixed, fixed])
        with self.assertRaisesRegex(RuntimeError, "required arms"):
            graph_witness("adaptive", [plain, plain])
        mixed = [timing(2, 2), *plain, timing(2)]
        self.assertEqual(graph_witness("adaptive", [mixed, plain])["first_use_captures"], {2: 2})
        with self.assertRaisesRegex(RuntimeError, "placement differs"):
            require_placement("123", "456", "C16")

    def test_graph_turnover_counts_shape_switches(self):
        def row(c, k, evictions=0, recaptures=0):
            return timing(k) | {
                "c": c,
                "graph_evictions": evictions,
                "graph_recaptures": recaptures,
            }

        rows = [row(1, 5), {"type": "round"}, row(1, 5), row(1, 0), row(1, 5), row(2, 5, 1, 1)]
        self.assertEqual(
            gate.graph_turnover(rows), {"evictions": 1, "recaptures": 1, "shape_switches": 2}
        )

    def test_legacy_server_is_found_in_docker_top_output(self):
        # Output of `docker top ninfer-builder-dual-gpu -eo pid,comm`, idle and with a server.
        idle = "PID                 COMMAND\n23288               sleep"
        self.assertFalse(gate.lists_server(idle))
        self.assertTrue(gate.lists_server(f"{idle}\n2752111             ninfer-serve"))
        self.assertFalse(gate.lists_server(f"{idle}\n2752111             ninfer-serve-log"))
        calls = []

        def docker(*args, **_kwargs):
            calls.append(args)
            if args[1] == "top":
                return idle
            return "" if gate.PROD in args[-1] else "f1d2d2f924e9"

        with mock.patch.object(gate, "run", docker):
            gate.check_production()
        self.assertEqual(calls[-1], ("docker", "top", gate.LEGACY, "-eo", "pid,comm"))

    def test_code_prompts_forbid_tool_calls(self):
        code = gate.request_body("code", 4, 0, 64, "x")
        self.assertEqual((code["tool_choice"], len(code["tools"])), ("none", 1))
        self.assertNotIn("tool_choice", gate.request_body("prose", 4, 0, 64, "x"))

    def test_speed_verdict_uses_full_width_lower_bounds(self):
        def report(**low):
            return [
                {
                    "c": c,
                    "full_width_tok_s": {
                        "delta_pct": 5.0,
                        "ci95_pct": [low.get(f"c{c}", 1.0), 9.0],
                    },
                    "cohort_tok_s": {"delta_pct": -20.0, "ci95_pct": [-30.0, -10.0]},
                }
                for c in gate.LOWER_BOUND_PCT
            ]

        self.assertEqual(gate.speed_verdict(report(c1=-9.9, c16=-9.9))["result"], "pass")
        for low, unmet in (({"c4": 0.0}, ["C4"]), ({"c6": -1.0, "c12": -10.0}, ["C6", "C12"])):
            verdict = gate.speed_verdict(report(**low))
            self.assertEqual((verdict["result"], verdict["unmet"]), ("inconclusive", unmet))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            gate.print_report(
                report(c4=-1.0),
                gate.speed_verdict(report(c4=-1.0)) | {"placement_differs": True},
                {"production": "a", "main": "b"},
            )
        self.assertIn(
            "C4  full width +5.0% [-1.0, +9.0] (needs lower bound > +0%); secondary: cohort -20.0%",
            out.getvalue(),
        )
        self.assertIn("Speed verdict: inconclusive (C4)", out.getvalue())
        self.assertIn("FLAG", out.getvalue())

    def test_placement_may_differ_between_arms_but_not_within_one(self):
        def ab(digests):
            def visited(_root, _output, _config, arm, pair, _deadline, expected):
                actual = digests(arm, pair)
                if expected is not None:
                    require_placement(expected, actual, arm)
                cells = {
                    cell.name: dict.fromkeys(
                        ("cohort_tok_s", "full_width_tok_s", "round_forward_ms"), 100.0
                    )
                    for cell in pair_cells(pair)
                }
                return {"placement_digest": actual, "cells": cells}

            with (
                tempfile.TemporaryDirectory() as tmp,
                mock.patch.object(gate, "visit", visited),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                (Path(tmp) / "ab").mkdir()
                return gate.ab_gate(Path(tmp), Path(tmp), {}, float("inf"))

        same = ab(lambda _arm, _pair: "d")
        self.assertFalse(same["verdict"]["placement_differs"])
        differ = ab(lambda arm, _pair: arm)
        self.assertTrue(differ["verdict"]["placement_differs"])
        self.assertEqual(differ["placement_digests"], {arm: arm for arm in gate.ARMS})
        with self.assertRaisesRegex(RuntimeError, "placement differs"):
            ab(lambda _arm, pair: str(pair // 3))

    def test_pairs_are_balanced_and_the_interval_uses_restart_pairs(self):
        orders = [pair_order(pair) for pair in range(PAIRS)]
        self.assertEqual(orders.count(gate.ARMS), PAIRS // 2)
        pairs = []
        for pair in range(PAIRS):
            cells = {
                arm: {
                    cell.name: dict.fromkeys(
                        ("cohort_tok_s", "full_width_tok_s", "round_forward_ms"),
                        100.0
                        * (1 + 0.1 * pair)
                        * (1.2 + 0.01 * (-1) ** pair if arm == "main" else 1),
                    )
                    for cell in pair_cells(pair)
                }
                for arm in gate.ARMS
            }
            pairs.append({arm: {"cells": cells[arm]} for arm in gate.ARMS})
        report = {entry["c"]: entry for entry in ab_report(pairs)}
        self.assertEqual(set(report), {1, 2, 4, 6, 12, 16})
        primary = report[4]["cohort_tok_s"]
        # Drift shared by both visits of a pair cancels; only the +/-1 point pair noise remains.
        self.assertAlmostEqual(primary["delta_pct"], 20, delta=0.01)
        self.assertAlmostEqual(primary["half_width_pct"], 2.571 * 1.0954 / 6**0.5, delta=0.01)
        self.assertEqual(len(primary["pair_deltas_pct"]), PAIRS)
        self.assertEqual(len(report[12]["cohort_tok_s"]["pair_deltas_pct"]), gate.SCREEN_PAIRS)
        self.assertGreater(
            report[4]["panels"]["code"]["visit_spread_pct"]["main"]["cohort_tok_s"], 5
        )

    def test_a_failed_visit_leaves_no_receipt(self):
        @contextmanager
        def failing_server(output, *_args):
            yield output / "speculation.jsonl", 0, "digest", 1.0
            raise RuntimeError("server exited during its visit")

        def measured(_cell, _pair, _arm, _log, offset, _deadline):
            return offset, {}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                mock.patch.object(gate, "panel_server", failing_server),
                mock.patch.object(gate, "measure_cell", measured),
                self.assertRaisesRegex(RuntimeError, "exited during"),
            ):
                gate.ab_gate(root, root / "attempt", {}, float("inf"))
            self.assertFalse(list(root.rglob("*.json")))

    def test_private_copies_must_match_the_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, main, verified = (root / name for name in ("base", "main", "verified"))
            verified.mkdir()
            for path, data in (
                (base / gate.SERVER, b"old"),
                (main / gate.SERVER, b"new"),
                (main / gate.ENGINE_TEST, b"engine"),
                (main / gate.SAMPLER_TEST, b"sampler"),
                (root / gate.RECOVERY_CASES, b"[]"),
                (root / "artifact", b"weights"),
                (root / "engram", b"rows"),
            ):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)

            def sha(data):
                return hashlib.sha256(data).hexdigest()

            (main / "source-revision").write_text(f"rev {sha(b'new')}\n")
            config = {
                "gate_sha256": gate.gate_sources(),
                "source_revision": "rev",
                "production_sha256": sha(b"old"),
                "release_sha256": sha(b"new"),
                "engine_test_sha256": sha(b"engine"),
                "sampler_test_sha256": sha(b"sampler"),
                "recovery_cases_sha256": sha(b"[]"),
                "artifact_sha256": sha(b"weights"),
                "engram_sha256": sha(b"rows"),
                "argv": ["server", str(root / "artifact")],
                "engram": str(root / "engram"),
            }
            with (
                mock.patch.multiple(gate, BASE=base, MAIN=main, VERIFIED=verified, PRIVATE=root),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                gate.verify_inputs(config)
                # A rebuild after verification does not reach the copy that runs.
                (main / gate.SERVER).write_bytes(b"rebuilt")
                self.assertEqual((verified / "main-ninfer-serve").read_bytes(), b"new")
                verified.chmod(0o755)
                for copy in verified.iterdir():
                    copy.chmod(0o755)
                with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                    gate.verify_inputs(config)
                verified.chmod(0o755)

    def test_campaign_fits_the_window_and_is_separate_from_deepseek_main(self):
        self.assertLessEqual(gate.cap_seconds(gate.PARTS), 100 * 60)
        self.assertLessEqual(gate.PARTS["recovery"][1], 10)
        self.assertEqual(gate.ROOT.name, "deepseek-main-next-gate")
        self.assertEqual(gate.MAIN.name, "deepseek-main-next")

    def test_recovery_requests_keep_thinking_off_and_fit_one_wave(self):
        def case(name, kind):
            return {"name": name, "kind": kind, "messages": [], "tools": []}

        cases = [case("a", "loop"), case("b", "control")]
        self.assertEqual(
            gate.recovery_plan(cases),
            {"chat": "probe", "messages": "probe", "a": "loop", "b": "control"},
        )
        with self.assertRaisesRegex(RuntimeError, "fit one"):
            gate.recovery_plan([case(str(i), "loop") for i in range(14)] + cases[1:])
        for entry in ("chat", "messages"):
            self.assertEqual(gate.recovery_request(entry)[1]["thinking"], {"type": "disabled"})
        self.assertIs(gate.recovery_request(cases[0])[1]["enable_thinking"], False)

    def test_recovery_verdict_covers_forced_calls_and_controls(self):
        def chunk(delta, scores=b"", finish=None):
            logs = {"content": [{"bytes": list(scores)}]} if scores else None
            return {"choices": [{"delta": delta, "logprobs": logs, "finish_reason": finish}]}

        def usage(**recovery):
            details = {"ninfer": {"recovery": recovery}} if recovery else {}
            return {
                "choices": [],
                "usage": {"completion_tokens": 300, "prompt_tokens_details": details},
            }

        def call(arguments):
            function = {"name": gate.PROBE_TOOL, "arguments": arguments}
            return chunk({"tool_calls": [{"index": 0, "function": function}]})

        text = chunk({"content": "Fine."}, b"Fine.")
        tool = call('{"pipe": "copper"}')
        done = chunk({}, finish="tool_calls")
        forced = usage(forced_tool_call=True, outcome="forced_tool_call", cause="repeated_content")

        def problem(kind, *events):
            return gate.recovery_problem(kind, gate.chat_reply(events))

        self.assertIsNone(problem("probe", text, tool, done, forced))
        for events, reason in (
            ((text, call('{"pipe": "lead"}'), done, forced), "one valid call"),
            ((text, tool, chunk({}, finish="length"), forced), "one valid call"),
            ((text, call('{"pipe": '), done, forced), "one valid call"),
            ((tool, text, done, forced), "followed the tool call"),
            ((text, chunk({}, b"<"), tool, done, forced), "logprobs"),
        ):
            self.assertIn(reason, problem("probe", *events))
        # Not repeating the lines is not a failure by itself, but one probe must be forced.
        self.assertIsNone(problem("probe", text, tool, done, usage()))
        self.assertIsNone(problem("probe", text, chunk({}, finish="stop"), forced))
        for chat, messages, passes in ((1, 0, True), (0, 1, True), (0, 0, False)):
            results = {
                "chat": {"forced_tool_call": bool(chat)},
                "messages": {"forced_tool_call": bool(messages)},
                "loop": {"forced_tool_call": True},
            }
            self.assertEqual(gate.probes_problem(results) is None, passes)
        self.assertIsNone(problem("control", text, tool, done, usage()))
        self.assertIn("answer loop", problem("control", text, tool, done, forced))
        exhausted = {
            "error": {
                "code": "generation_recovery_exhausted",
                "ninfer": {"recovery": {"cause": "repeated_content", "outcome": "exhausted"}},
            }
        }
        self.assertIsNone(problem("loop", text, exhausted))
        exhausted["error"]["ninfer"]["recovery"]["forced_tool_call"] = True
        self.assertIsNone(problem("probe", text, exhausted))
        self.assertIn("answer loop", problem("control", text, exhausted))
        self.assertIn("server error", problem("loop", text, {"error": {"code": "internal"}}))
        self.assertIn("without a finish", problem("loop", text))

        def block(index, content, delta):
            return [
                {"type": "content_block_start", "index": index, "content_block": content},
                {"type": "content_block_delta", "index": index, "delta": delta},
            ]

        prose = block(0, {"type": "text"}, {"type": "text_delta", "text": "Fine."})
        use = {"type": "tool_use", "name": gate.PROBE_TOOL}
        final = {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use"},
            "usage": {
                "output_tokens": 300,
                "ninfer": {
                    "recovery": {"forced_tool_call": True, "outcome": "forced_tool_call"},
                },
            },
        }
        arguments = {"type": "input_json_delta", "partial_json": '{"pipe": "copper"}'}
        ordered = [*prose, *block(1, use, arguments), final]
        self.assertIsNone(gate.recovery_problem("probe", gate.messages_reply(ordered)))
        for event in prose:
            event["index"] = 1
        reordered = [*block(0, use, arguments), *prose, final]
        self.assertIn(
            "followed the tool call",
            gate.recovery_problem("probe", gate.messages_reply(reordered)),
        )

    def test_only_ready_production_advances_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / LEGACY_INCIDENT
            old.parent.mkdir(parents=True)
            old.write_text(
                json.dumps({"start_time_utc": "2026-12-21T14:55:27Z", "server_sha256": LEGACY_SHA})
            )
            start = root / "pack" / "new"
            start.mkdir(parents=True)
            candidate = {"start_time_utc": "2026-12-22T00:00:00Z", "source_revision": "a" * 40}
            (start / "attempt.json").write_text(json.dumps(candidate))
            # Older launchers also published unconfirmed manifests; do not admit those either.
            (start / "manifest.json").write_text(json.dumps(candidate))
            self.assertEqual(last_revision(root), (LEGACY_REVISION, True))
            (start / "manifest.json").write_text(
                json.dumps(candidate | {"ready_time_utc": "2026-12-22T00:02:00Z"})
            )
            self.assertEqual(last_revision(root), (candidate["source_revision"], False))


if __name__ == "__main__":
    unittest.main()
