"""CPU contract checks for the combined candidate gate."""

import contextlib
import io
import json
import math
import subprocess
import tempfile
import unittest
from array import array
from datetime import datetime
from pathlib import Path
from unittest import mock

import deepseek_candidate_gate as candidate

BATCHED = {"batched": {"12": {"rows": 100, "top1": 0.92, "kl_mean": 0.008}}}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class CandidateGateTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def comparison(self, result):
        for part in ("parity", "timing"):
            write(self.root / f"{part}.json", {"status": "pass"})
        digests = {"ranked": "r", "layer-balanced": "b"}
        write(
            self.root / "ab.json",
            {"verdict": {"result": result}, "snapshot_digests": digests, "pairs": []},
        )

    def qualify(self, split, digest):
        write(self.root / split / "engine.json", {"status": "pass"})
        for part in candidate.LATER_DIGESTS:
            write(self.root / split / f"{part}.json", {"placement_digest": digest})

    def finish(self):
        with contextlib.redirect_stdout(io.StringIO()):
            candidate.finish(self.root, {"release_sha256": "x"})
        path = self.root / "complete.json"
        return json.loads(path.read_text()) if path.exists() else None

    def test_only_a_passed_comparison_selects_the_balanced_split(self):
        self.assertIsNone(candidate.selected_split(self.root))
        self.comparison("pass")
        self.assertEqual(candidate.selected_split(self.root), "layer-balanced")
        self.comparison("inconclusive")
        self.assertEqual(candidate.selected_split(self.root), "ranked")
        self.comparison("pass")
        # The timing report explains the result but does not decide it.
        (self.root / "timing.json").unlink()
        self.assertEqual(candidate.selected_split(self.root), "layer-balanced")
        (self.root / "parity.json").unlink()
        self.assertIsNone(candidate.selected_split(self.root))
        write(self.root / "keep-ranked.json", {})
        self.assertEqual(candidate.selected_split(self.root), "ranked")

    def test_completion_needs_every_part_with_the_selected_split(self):
        self.comparison("pass")
        self.qualify("ranked", "r")
        self.assertIsNone(self.finish())
        self.qualify("layer-balanced", "b")
        (self.root / "timing.json").unlink()
        done = self.finish()
        self.assertEqual(
            (done["status"], done["expert_pair_split"]), ("complete", "layer-balanced")
        )
        self.qualify("layer-balanced", "other")
        with self.assertRaisesRegex(RuntimeError, "placement differs"):
            self.finish()
        # Overruling the comparison takes the ranked receipts instead.
        write(self.root / "keep-ranked.json", {})
        self.assertEqual(self.finish()["expert_pair_split"], "ranked")

    def test_split_parts_run_first_and_order_is_enforced(self):
        parts = list(candidate.PARTS)
        self.assertEqual(candidate.unfinished(self.root, parts), parts)
        candidate.require_order(self.root, parts)
        candidate.require_order(self.root, ["ab"])
        with self.assertRaisesRegex(RuntimeError, "run parity, ab first"):
            candidate.require_order(self.root, ["engine"])
        with self.assertRaisesRegex(RuntimeError, "run parity first"):
            candidate.require_order(self.root, ["ab", "engine"])
        write(self.root / "keep-ranked.json", {})
        candidate.require_order(self.root, ["engine"])
        self.assertEqual(candidate.unfinished(self.root, parts), parts[3:])

    def test_timed_run_marker_is_moved_away_even_after_a_failure(self):
        marker, lock = self.root / "TIMED-RUN", self.root / "build.lock"

        def lock_is_free():
            return not subprocess.run(["flock", "-n", lock, "true"], check=False).returncode

        with (
            mock.patch.multiple(candidate, TIMED_RUN=marker, ROOT=self.root, BUILD_LOCK=lock),
            contextlib.redirect_stdout(io.StringIO()),
            mock.patch.object(candidate, "builds_running", side_effect=[True, False]),
            mock.patch.object(candidate.time, "sleep"),
        ):
            with candidate.timed_run(["engine", "c16"]):
                self.assertFalse(marker.exists())
            with self.assertRaises(SystemExit), candidate.timed_run(["ab"]):
                self.assertTrue(marker.exists())
                self.assertFalse(lock_is_free())
                raise SystemExit(143)
            self.assertFalse(marker.exists())
            self.assertEqual(len(list(self.root.glob("timed-run-*.json"))), 1)
            self.assertTrue(lock_is_free())
            # A builder that waits for the marker holds the lock. Creating the marker first would
            # leave both waiting, so without the lock there must be no marker.
            with (
                lock.open("a") as builder,
                mock.patch.object(candidate, "BUILD_WAIT_S", 1),
                self.assertRaisesRegex(RuntimeError, "build lock"),
            ):
                candidate.fcntl.flock(builder, candidate.fcntl.LOCK_EX)
                with candidate.timed_run(["timing"]):
                    self.fail("a timed run started beside a locked build")
            self.assertFalse(marker.exists())
            # Another timed run owns the marker, so this one neither starts nor removes it.
            marker.touch()
            with self.assertRaises(FileExistsError), candidate.timed_run(["ab"]):
                self.fail("a second timed run started")
            self.assertTrue(marker.exists())

    def test_logit_comparison_is_kl_and_top_one(self):
        paths = (self.root / "a", self.root / "b")
        rows = ([[0.0, 1.0, 2.0], [0.0, 0.0, 1.0]], [[0.0, 1.0, 2.0], [0.0, 2.0, 1.0]])
        for path, values in zip(paths, rows, strict=True):
            path.write_bytes(b"".join(array("f", row).tobytes() for row in values))
        with mock.patch.object(candidate, "P5_VOCAB", 3):
            self.assertEqual(candidate.row_distance((paths, 0)), (True, 0.0, True))
            identical, kl, same = candidate.row_distance((paths, 1))
        p = [math.exp(x) / (2 + math.e) for x in rows[0][1]]
        total = sum(math.exp(x) for x in rows[1][1])
        q = [math.exp(y) / total for y in rows[1][1]]
        expected = sum(w * math.log(w / v) for w, v in zip(p, q, strict=True))
        self.assertAlmostEqual(kl, expected)
        self.assertEqual((identical, same), (False, False))

    def test_parity_limits_follow_the_packs_own_batching_noise(self):
        def verdict(kl, agree):
            rows = [(False, kl, index < agree) for index in range(100)]
            return candidate.parity_verdict(rows, {"ranked": BATCHED, "layer-balanced": bad})

        # A faulty balanced split must not lower the limit through its own batching noise.
        bad = {"batched": {"12": {"rows": 100, "top1": 0.5, "kl_mean": 1.0}}}

        self.assertTrue(verdict(0.01, 90)["ok"])
        self.assertFalse(verdict(0.01, 85)["ok"])
        self.assertFalse(verdict(0.03, 99)["ok"])
        self.assertEqual(verdict(0.01, 90)["inspect"], [])
        # A narrow miss fails but asks for a look; so does a high KL that still passes.
        self.assertIn("just below the limit", verdict(0.01, 88)["inspect"][0])
        self.assertEqual(verdict(0.01, 80)["inspect"], [])
        self.assertTrue(verdict(0.02, 95)["ok"])
        self.assertIn("mean KL", verdict(0.02, 95)["inspect"][0])
        # Rejected verify columns are written to the file but carry distractor tokens.
        self.assertEqual((len(candidate.p5_rows()), sum(candidate.p5_rows())), (492, 436))

    def test_p5_needs_exact_graphs_and_the_production_profile(self):
        cell = {"rows": 8, "identical": 8}
        good = {
            "expert_profile": "decomp",
            "eager": {"1": cell},
            "verify_eager": {"4": cell},
            "sampling_mismatches": 0,
        }
        self.assertIsNone(candidate.p5_problem(good))
        bad = good | {"eager": {"1": cell | {"identical": 7}}}
        self.assertIn("graph and eager", candidate.p5_problem(bad))
        self.assertIn("profile", candidate.p5_problem(good | {"expert_profile": "cal1"}))

    def test_split_dependent_parts_get_the_flag_and_their_own_directory(self):
        seen = {}

        def part(name):
            def run(place, output, config, _limit):
                seen[name] = (place, output.parent, config["argv"])
                return {"verdict": {"result": "pass"}} if name == "ab" else {"status": "pass"}

            return run

        write(self.root / "plan.json", {"argv": ["server", "pack"]})
        with (
            mock.patch.object(candidate, "RUN", {name: part(name) for name in candidate.PARTS}),
            mock.patch.object(candidate, "verify_inputs"),
            mock.patch.object(candidate.gate, "check_memory"),
            mock.patch.object(candidate, "require_locks"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            candidate.worker(list(candidate.PARTS), None, self.root)
        self.assertEqual(seen["ab"], (self.root, self.root, ["server", "pack"]))
        place = self.root / "layer-balanced"
        flags = ["server", "pack", "--expert-pair-split", "layer-balanced"]
        for name in ("engine", *candidate.LATER_DIGESTS):
            self.assertEqual(seen[name], (place, place, flags))
            self.assertTrue((place / f"{name}.json").exists())

    def test_gate_owns_its_build_and_covers_every_script_it_runs(self):
        config = {"argv": ["server", "/models/x"], "engram": "/ai/y", "image": "image"}
        argv = candidate.launch_argv(config, ["ab"])
        volumes = [item for item in argv if item.startswith("type=volume")]
        self.assertEqual(len(volumes), 1)
        self.assertIn("volume-subpath=deepseek-main-cand1222-loop,", volumes[0])
        self.assertIn(f"type=bind,src={candidate.ROOT},dst=/ab", argv)
        self.assertIn(f"type=bind,src={candidate.gate.RECOVERY},dst=/private", argv)
        self.assertEqual(argv[argv.index("--name") + 1], candidate.NAME)
        self.assertIn("deepseek_candidate_gate.py --worker", argv[argv.index("-ec") + 1])
        cap = 60 * (candidate.PARTS["ab"][1] + candidate.EXTRA_MIN[1])
        self.assertEqual(argv[-2:], [str(cap), "--only=ab"])
        with mock.patch.object(candidate.time, "time", return_value=1000.0):
            argv = candidate.launch_argv(config, ["engine"], 1600.0)
        self.assertEqual(argv[-3:], ["600", "--only=engine", "--stop-at=1600"])
        self.assertLessEqual(
            {
                "deepseek_candidate_gate.py",
                "deepseek_main_gate.py",
                "deepseek_balance_gate.py",
                "deepseek_short_loops_gate.py",
                "deepseek_close_continue_gate.py",
                "deepseek_main_lineage.py",
                "engram_ab_worker.py",
            },
            set(candidate.gate_sources()),
        )

    def test_until_is_the_nearest_such_time_and_never_a_day_away(self):
        def parse(text, now):
            return candidate.parse_until(text, datetime.fromisoformat(now).astimezone())

        morning = datetime.fromisoformat("2026-12-22 08:40").timestamp()
        self.assertEqual(parse("08:40", "2026-12-21 22:50"), morning)
        self.assertEqual(parse("8:40", "2026-12-22 08:39"), morning)
        self.assertEqual(parse("2026-12-22 08:40", "2026-12-21 10:00"), morning)
        with self.assertRaisesRegex(ValueError, "already passed"):
            parse("08:40", "2026-12-22 08:41")

    def test_no_part_starts_that_cannot_finish_before_the_stop_time(self):
        with mock.patch.object(candidate.time, "time", return_value=0.0):
            candidate.require_time(self.root, "engine", None)
            candidate.require_time(self.root, "engine", 60 * 16)
            with self.assertRaisesRegex(TimeoutError, "engine needs about 16 min and only 15"):
                candidate.require_time(self.root, "engine", 60 * 15)
            with self.assertRaises(TimeoutError):
                candidate.require_time(self.root, "ab", 60 * 20)
            # Finished pairs are not repeated.
            for pair in range(4):
                write(self.root / "ab" / f"pair-{pair}.json", {})
            candidate.require_time(self.root, "ab", 60 * 20)

    def test_worker_gives_no_part_time_beyond_the_stop_time(self):
        limits = []

        def engine(_place, _output, _config, limit):
            limits.append(limit)
            return {}

        write(self.root / "plan.json", {"argv": ["server", "pack"]})
        write(self.root / "keep-ranked.json", {})
        with (
            mock.patch.object(candidate, "RUN", {"engine": engine}),
            mock.patch.object(candidate, "verify_inputs"),
            mock.patch.object(candidate.gate, "check_memory"),
            mock.patch.object(candidate, "require_locks"),
            mock.patch.object(candidate.time, "time", return_value=0.0),
            mock.patch.object(candidate.time, "monotonic", return_value=500.0),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            candidate.worker(["engine"], 60 * 17.0, self.root)
        self.assertEqual(limits, [500 + 60 * 17 - 30])

    def test_extra_pairs_follow_only_a_promising_c4_result_with_time_left(self):
        def report(c1=0.0, c4=3.0, unmet=("C4",)):
            widths = {
                name: {
                    "full_width_tok_s": {"delta_pct": delta},
                    "lower_bound_must_exceed_pct": bound,
                }
                for name, delta, bound in (("C1", c1, -1), ("C4", c4, 0))
            }
            result = "inconclusive" if unmet else "pass"
            return {"verdict": {"result": result, "unmet": list(unmet)}, "widths": widths}

        self.assertTrue(candidate.wants_extra_pairs(report()))
        self.assertTrue(candidate.wants_extra_pairs(report(unmet=("C1", "C4"))))
        self.assertFalse(candidate.wants_extra_pairs(report(unmet=())))
        self.assertFalse(candidate.wants_extra_pairs(report(c4=-1.0)))
        self.assertFalse(candidate.wants_extra_pairs(report(c1=-3.0, unmet=("C1", "C4"))))
        self.assertFalse(candidate.wants_extra_pairs(report(unmet=("C1",))))

        def compare(second, stop_at):
            """Run the comparison; the second call sees the extra pairs."""
            counts = []

            def ab_part(*_args):
                counts.append(candidate.balance.PAIRS)
                if len(counts) == 1:
                    return report()
                if isinstance(second, Exception):
                    raise second
                return second

            with (
                mock.patch.object(candidate.balance, "ab_part", ab_part),
                mock.patch.object(candidate.time, "time", return_value=0.0),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                value = candidate.compared_pairs(self.root, self.root, {}, 0, stop_at)
            self.assertEqual(candidate.balance.PAIRS, 6)
            return counts, value["extra_pairs"], value["verdict"]["result"]

        won = report(unmet=())
        self.assertEqual(compare(won, None), ([6, 10], "run", "pass"))
        # 36 minutes for the pairs, then 77 for the six required parts that need the split.
        self.assertEqual(compare(won, 60 * 113), ([6, 10], "run", "pass"))
        self.assertEqual(compare(won, 60 * 112), ([6], "no time", "inconclusive"))
        late = compare(TimeoutError("late"), None)
        self.assertEqual(late, ([6, 10], "unfinished", "inconclusive"))

    def test_extra_pairs_stay_balanced_and_have_an_interval(self):
        extra = range(6, 6 + candidate.EXTRA_PAIRS)
        firsts = [candidate.balance.pair_order(pair)[0] for pair in extra]
        cells = [candidate.balance.pair_cells(pair)[0].name for pair in extra]
        self.assertEqual(firsts.count("ranked"), 2)
        self.assertEqual(len(set(zip(firsts, cells, strict=True))), 4)
        interval = candidate.gate.paired_interval([0.05, 0.03] * 5, 4)
        self.assertGreater(interval["ci95_pct"][0], 0)

    def test_close_part_draws_again_until_every_protocol_made_a_call(self):
        def run(*outcomes):
            """Run the part; each outcome is one run's (not exercised, failures)."""
            left = list(outcomes)
            attempts = []

            def close_part(directory, _config, _deadline, attempt):
                directory.mkdir()
                attempts.append(attempt)
                missing, failed = left.pop(0)
                return {"not_exercised": list(missing)}, list(failed)

            with (
                tempfile.TemporaryDirectory() as directory,
                mock.patch.object(candidate.close, "close_part", close_part),
                mock.patch.object(candidate, "snapshot_digest", return_value="d"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                deadline = candidate.time.monotonic() + 600
                value = candidate.close_part(None, Path(directory), {}, deadline)
            return attempts, value["status"], value["not_exercised"]

        self.assertEqual(run(((), ())), ([0], "pass", []))
        # Each protocol needs one released call in either run.
        self.assertEqual(run((("chat",), ()), (("messages",), ())), ([0, 1], "pass", []))
        self.assertEqual(run((("chat",), ()), (("chat",), ())), ([0, 1], "pass", ["chat"]))
        with self.assertRaisesRegex(RuntimeError, "leaked"):
            run(((), ("leaked",)))

    def test_private_part_is_optional_and_mounted_only_when_named(self):
        self.assertNotIn("private", candidate.DEFAULT_PARTS)
        self.comparison("pass")
        self.qualify("layer-balanced", "b")
        self.assertEqual(self.finish()["status"], "complete")
        config = {"argv": ["server", "/models/x"], "engram": "/ai/y", "image": "image"}
        self.assertNotIn("nothink-close", " ".join(candidate.launch_argv(config, ["close"])))
        argv = candidate.launch_argv(config, ["private"])
        self.assertIn(f"type=bind,src={candidate.close.RUNS_DIR},dst=/private-runs", argv)
        self.assertIn(
            f"type=bind,src={candidate.close.CASES_DIR},dst=/private-cases,readonly", argv
        )

    def test_gate_and_start_script_use_one_context_limit(self):
        script = (Path(candidate.__file__).parent / "start-deepseek-1214.sh").read_text()
        limit = candidate.MAX_CONTEXT
        self.assertIn(
            f"deepseek-main-cand1222-loop|deepseek-main-cand1222) max_context={limit} gate_context={limit} ;;",
            script,
        )
        # The fallback's receipt keeps the limit that its gate ran with.
        self.assertIn(f"deepseek-main-next) max_context={limit} gate_context=262144 ;;", script)
        self.assertIn("*) max_context=262144 gate_context=262144 ;;", script)
        self.assertEqual(script.count("--max-context "), 1)

    def test_long_prompt_holds_each_needle_once_in_its_place(self):
        text = candidate.long_messages("t", 1000)[0]["content"]
        for _, phrase, place in candidate.NEEDLES:
            self.assertEqual(text.count(phrase), 1)
            self.assertAlmostEqual(text.index(phrase) / len(text), place, delta=0.02)
        self.assertEqual(text, candidate.long_messages("t", 1000)[0]["content"])

    def test_long_context_verdict(self):
        phrases = " ".join(phrase for _, phrase, _ in candidate.NEEDLES)
        long = {"prompt_tokens": 390_000, "text": phrases}
        message = "prepared prompt has 411000 tokens, exceeding Engine max_context 409600"
        error = {"code": "context_length_exceeded", "message": message}
        over = {"status": 400, "error": error}
        follow = {"cached_tokens": 389_999, "text": candidate.NEEDLES[1][1]}
        shorts = [{"finish": "stop", "during_prefill": True}]

        def problems(**changed):
            values = {"long": long, "over": over, "follow": follow, "shorts": shorts} | changed
            return " ".join(candidate.longctx_problems(**values))

        self.assertEqual(problems(), "")
        self.assertIn("Norrland", problems(long=long | {"text": phrases[20:]}))
        self.assertIn("got 200", problems(over={"status": 200}))
        old = error | {"message": message.replace("409600", "262144")}
        self.assertIn("another limit", problems(over={"status": 400, "error": old}))
        self.assertIn("reused only 0", problems(follow=follow | {"cached_tokens": 0}))
        self.assertIn("no short request", problems(shorts=[]))

    def test_running_builds_are_recognized_by_their_paths_or_targets(self):
        def build(*words):
            return candidate.is_build(b"\0".join(word.encode() for word in words) + b"\0")

        self.assertTrue(build("cmake", "--build", "/build/deepseek-1214-iq3", "-j", "16"))
        self.assertTrue(build("ninja", "-j", "16", "ninfer_iq_expert_partition_test"))
        self.assertTrue(build("/usr/local/cuda/bin/nvcc", "-I/build/x/source/include", "-c"))
        self.assertTrue(build("/usr/libexec/gcc/13/cc1plus", "-quiet", "-I", "/build/x/source"))
        # Another project's build, a client that only names a build, and an ended process.
        self.assertFalse(build("/usr/bin/ninja", "-j", "8", "all_source", "build/AFLE/code.bin"))
        self.assertFalse(build("docker", "exec", "x", "cat", "/build/x/source-revision"))
        self.assertFalse(candidate.is_build(b""))

    def test_drift_compares_matching_prompts_only(self):
        def cells(speed, widths):
            return {
                f"{panel}-c{c}": {"full_width_tok_s": speed}
                for panel in ("code", "prose")
                for c in widths
            }

        old = [
            {"main": {"cells": cells(100 + i, (1, 4, 6) if i < 4 else (4, 6))}} for i in range(6)
        ]
        new = [{"ranked": {"cells": cells(110 + i, candidate.balance.WIDTHS)}} for i in range(6)]
        write(self.root / "ab.json", {"pairs": old})
        with mock.patch.object(candidate, "MAIN_NEXT", self.root / "ab.json"):
            report = candidate.main_next_drift(new)
        self.assertEqual(set(report), {"C1", "C4", "C6"})
        self.assertEqual(len(report["C1"]["pair_deltas_pct"]), 4)
        self.assertAlmostEqual(report["C4"]["delta_pct"], 9.76, places=1)


if __name__ == "__main__":
    unittest.main()
