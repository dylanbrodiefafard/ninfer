"""CPU contract checks for the combined candidate gate."""

import contextlib
import io
import json
import math
import tempfile
import unittest
from array import array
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
        for part in ("recovery", "loops", "c16"):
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
        (self.root / "parity.json").unlink()
        self.assertIsNone(candidate.selected_split(self.root))
        write(self.root / "keep-ranked.json", {})
        self.assertEqual(candidate.selected_split(self.root), "ranked")

    def test_completion_needs_every_part_with_the_selected_split(self):
        self.comparison("pass")
        self.qualify("ranked", "r")
        self.assertIsNone(self.finish())
        self.qualify("layer-balanced", "b")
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
        with self.assertRaisesRegex(RuntimeError, "run parity, timing, ab first"):
            candidate.require_order(self.root, ["engine"])
        with self.assertRaisesRegex(RuntimeError, "run parity first"):
            candidate.require_order(self.root, ["timing", "ab", "engine"])
        write(self.root / "keep-ranked.json", {})
        candidate.require_order(self.root, ["engine"])
        self.assertEqual(candidate.unfinished(self.root, parts), parts[3:])

    def test_timed_run_marker_is_moved_away_even_after_a_failure(self):
        marker = self.root / "TIMED-RUN"
        with (
            mock.patch.multiple(candidate, TIMED_RUN=marker, ROOT=self.root),
            mock.patch.object(candidate, "builds_running", side_effect=[True, False]),
            mock.patch.object(candidate.time, "sleep"),
        ):
            with candidate.timed_run(["engine", "c16"]):
                self.assertFalse(marker.exists())
            with self.assertRaises(SystemExit), candidate.timed_run(["ab"]):
                self.assertTrue(marker.exists())
                raise SystemExit(143)
            self.assertFalse(marker.exists())
            self.assertEqual(len(list(self.root.glob("timed-run-*.json"))), 1)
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
            return candidate.parity_verdict(rows, {"ranked": BATCHED})

        self.assertTrue(verdict(0.01, 90)["ok"])
        self.assertFalse(verdict(0.01, 85)["ok"])
        self.assertFalse(verdict(0.03, 99)["ok"])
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
            candidate.worker(list(candidate.PARTS), self.root)
        self.assertEqual(seen["ab"], (self.root, self.root, ["server", "pack"]))
        place = self.root / "layer-balanced"
        flags = ["server", "pack", "--expert-pair-split", "layer-balanced"]
        for name in ("engine", "recovery", "loops", "c16"):
            self.assertEqual(seen[name], (place, place, flags))
            self.assertTrue((place / f"{name}.json").exists())

    def test_gate_owns_its_build_and_covers_every_script_it_runs(self):
        config = {"argv": ["server", "/models/x"], "engram": "/ai/y", "image": "image"}
        argv = candidate.launch_argv(config, ["ab"])
        volumes = [item for item in argv if item.startswith("type=volume")]
        self.assertEqual(len(volumes), 1)
        self.assertIn("volume-subpath=deepseek-main-cand1222,", volumes[0])
        self.assertIn(f"type=bind,src={candidate.ROOT},dst=/ab", argv)
        self.assertIn(f"type=bind,src={candidate.gate.RECOVERY},dst=/private", argv)
        self.assertEqual(argv[argv.index("--name") + 1], candidate.NAME)
        self.assertIn("deepseek_candidate_gate.py --worker", argv[argv.index("-ec") + 1])
        self.assertEqual(argv[-2:], [str(60 * candidate.PARTS["ab"][1]), "--only=ab"])
        self.assertLessEqual(
            {
                "deepseek_candidate_gate.py",
                "deepseek_main_gate.py",
                "deepseek_balance_gate.py",
                "deepseek_short_loops_gate.py",
                "deepseek_main_lineage.py",
                "engram_ab_worker.py",
            },
            set(candidate.gate_sources()),
        )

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
