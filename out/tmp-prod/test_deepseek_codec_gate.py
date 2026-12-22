"""CPU contract checks for the per-plane codec gate."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import deepseek_codec_gate as codec
import deepseek_main_gate as gate

CONFIG = {
    "image": "sha256:0",
    "argv": ["ninfer-serve", "/models/pack.ninfer", "--port", "8000"],
    "engram": "/ai/engram.ninfer",
    "files": {
        name: {"path": f"/host/{name}", "sha256": "0", "stamp": [1, 2, 3]}
        for name in ("artifact", "engram", "mixed", "receipt")
    },
}


def visit(arm, ms, digests=("a", "b", "c")):
    cells = {cell.name: {"round_forward_ms": ms} for cell in codec.SPEED_CELLS}
    return {"arm": arm, "placement": {"digests": list(digests)}, "cells": cells}


class CodecGateTest(unittest.TestCase):
    def test_each_part_takes_only_its_own_cards_and_locks(self):
        argv = {part: codec.launch_argv(CONFIG, part) for part in codec.PARTS}
        expected = {
            "primary": (True, False),
            "racecheck": (True, False),
            "helper": (False, True),
            "program": (True, True),
            "served": (True, True),
        }
        for part, (nvidia, amd) in expected.items():
            text = " ".join(argv[part])
            self.assertEqual((gate.GPU in text, "/dev/kfd" in text), (nvidia, amd))
            self.assertEqual([str(lock) in text for lock in gate.LOCKS], [nvidia, amd])
        self.assertEqual(len({value[value.index("--name") + 1] for value in argv.values()}), 5)

    def test_uniform_pack_must_keep_its_placement_and_speed(self):
        order = codec.ARM_ORDER
        change = codec.compare([visit(arm, 10.1 if arm == "codec" else 10) for arm in order])
        self.assertAlmostEqual(change["code-c1"]["round_time_change_pct"], 1.0)
        with self.assertRaisesRegex(RuntimeError, "slower than the base"):
            codec.compare([visit(arm, 11 if arm == "codec" else 10) for arm in order])
        moved = [visit(arm, 10, ("x" if arm == "codec" else "a", "b", "c")) for arm in order]
        with self.assertRaisesRegex(RuntimeError, "placed differently"):
            codec.compare(moved)

    def test_steps_run_once_and_a_failure_keeps_the_others(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            good, bad = mock.Mock(return_value=7), mock.Mock(side_effect=RuntimeError("no"))
            for attempt in range(2):
                output = root / f"attempt-{attempt}"
                output.mkdir()
                steps = codec.Steps("program", root, output)
                self.assertIsNone(steps.run("mixed-auto", bad))
                self.assertIsNone(steps.run("mixed-swapped", good, None))
                self.assertEqual(steps.run("replay", good), 7)
                with self.assertRaisesRegex(RuntimeError, "mixed-auto: no; mixed-swapped: not run"):
                    steps.finish()
            good.assert_called_once()
            self.assertEqual(bad.call_count, 2)

    def run_command(self, script, stall, cap):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(gate, "check_memory"):
            limit = codec.Limit(0, stall / 60, cap / 60)
            real = codec.limited
            with (
                mock.patch.object(gate, "FDS", ()),
                mock.patch.object(codec, "limited", lambda *a: real(*a, poll_seconds=0.05)),
            ):
                return codec.command([sys.executable, "-uc", script], Path(directory), limit)

    def test_only_silence_or_the_backstop_ends_a_step(self):
        talk = "import time\nfor i in range({}): print(i); time.sleep(0.1)"
        self.assertEqual(len(self.run_command(talk.format(15), 0.7, 30).split()), 15)
        with self.assertRaisesRegex(RuntimeError, "no output"):
            self.run_command("import time; time.sleep(60)", 0.5, 30)
        with self.assertRaisesRegex(RuntimeError, "backstop"):
            self.run_command(talk.format(600), 5, 1)
        with self.assertRaisesRegex(RuntimeError, "exit code 3"):
            self.run_command("raise SystemExit(3)", 5, 30)

    def test_added_codecs_must_be_on_the_required_cards(self):
        line = "deepseek decomp codec {} records=3/30B primary=1 hot={} cold={}\n"
        console = line.format("mxfp4-iq2_xs", 1, 1) + line.format("iq1_m-mxb3", 2, 0)
        with mock.patch.object(codec.balance, "owner_map", return_value={}):
            values = codec.placement(console)
        self.assertEqual(codec.added_codec_records(values), {"mxfp4": [1, 1, 1], "mxb3": [1, 2, 0]})
        with self.assertRaisesRegex(RuntimeError, "mxb3"):
            codec.require_added_codecs(values, on_primary=None, on_helpers=True)

    def test_swapped_map_moves_every_primary_record(self):
        layers = [
            {"records": {str(source): {"new": ["iq1_m", "iq2_xs"]} for source in range(60)}}
            for _ in range(4)
        ]
        size = 16 * (5760 * 56 + 2880 * 74)
        owners = [0 if row % 5 == 0 else 1 + row % 2 for row in range(240)]
        assignment = {"source_ids": list(range(60)) * 4, "owners": owners, "mirrors": [[], []]}
        target = codec.swapped_map(
            assignment, {"layers": layers}, [60 * size, 98 * size, 98 * size]
        )
        moved = target["owners"]
        self.assertTrue(all(new != 0 for old, new in zip(owners, moved, strict=True) if old == 0))
        self.assertLessEqual(max(moved.count(1), moved.count(2)), 98)
        with self.assertRaisesRegex(RuntimeError, "swapped placement needs"):
            codec.swapped_map(assignment, {"layers": layers}, [10 * size, 98 * size, 98 * size])

    def test_logit_distance(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is not installed")
        with tempfile.TemporaryDirectory() as directory:
            one, two = Path(directory) / "one", Path(directory) / "two"
            rows = np.random.default_rng(1).normal(size=(70, 11)).astype("<f4")
            rows.tofile(one)
            (rows + 3).astype("<f4").tofile(two)
            same = codec.logit_distance(one, two, 11)
            self.assertEqual((same["rows"], same["top1"]), (70, 1.0))
            self.assertLess(abs(same["kl_max"]), 1e-6)
            rows[:7] = -rows[:7]
            rows.tofile(two)
            other = codec.logit_distance(one, two, 11)
            self.assertGreater(other["kl_mean"], 0.01)
            self.assertAlmostEqual(other["top1"], 0.9)

    def test_op_report_needs_passing_cases(self):
        self.assertEqual(codec.op_cases("  PASS x\n24 cases, 0 failed\n"), 24)
        for text in ("24 cases, 1 failed\n", "0 cases, 0 failed\n", "SKIP\n"):
            with self.assertRaises(RuntimeError):
                codec.op_cases(text)

    def test_a_changed_pack_stops_the_pair_part(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pack"
            path.write_bytes(b"1")
            before = codec.stamp(path)
            self.assertEqual(json.loads(json.dumps(before)), codec.stamp(path))
            path.write_bytes(b"22")
            self.assertNotEqual(before, codec.stamp(path))


if __name__ == "__main__":
    unittest.main()
