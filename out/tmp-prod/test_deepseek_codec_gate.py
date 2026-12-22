"""CPU contract checks for the per-plane codec gate."""

import json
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
        for name in ("artifact", "engram", "mixed")
    },
}


def visit(arm, ms, digests=("a", "b", "c")):
    cells = {cell.name: {"round_forward_ms": ms} for cell in codec.SPEED_CELLS}
    return {"arm": arm, "placement": {"digests": list(digests)}, "cells": cells}


class CodecGateTest(unittest.TestCase):
    def test_each_part_takes_only_its_own_cards_and_locks(self):
        argv = {part: codec.launch_argv(CONFIG, part) for part in codec.PARTS}
        text = {part: " ".join(value) for part, value in argv.items()}
        self.assertNotIn("/dev/kfd", text["primary"])
        self.assertNotIn(gate.GPU, text["helper"])
        self.assertIn("/dev/kfd", text["pair"])
        self.assertIn(gate.GPU, text["pair"])
        locks = {part: [str(lock) in value for lock in gate.LOCKS] for part, value in text.items()}
        self.assertEqual(
            locks, {"primary": [True, False], "helper": [False, True], "pair": [True, True]}
        )
        self.assertEqual(len({value[value.index("--name") + 1] for value in argv.values()}), 3)
        self.assertLessEqual(sum(estimate for estimate, _ in codec.PARTS.values()), 25)

    def test_uniform_pack_must_keep_its_placement_and_speed(self):
        order = codec.ARM_ORDER
        change = codec.compare([visit(arm, 10.1 if arm == "codec" else 10) for arm in order])
        self.assertAlmostEqual(change["code-c1"]["round_time_change_pct"], 1.0)
        with self.assertRaisesRegex(RuntimeError, "slower than the base"):
            codec.compare([visit(arm, 11 if arm == "codec" else 10) for arm in order])
        moved = [visit(arm, 10, ("x" if arm == "codec" else "a", "b", "c")) for arm in order]
        with self.assertRaisesRegex(RuntimeError, "placed differently"):
            codec.compare(moved)

    def test_a_finished_step_is_not_repeated(self):
        with tempfile.TemporaryDirectory() as directory:
            action = mock.Mock(return_value=7)
            for _ in range(2):
                self.assertEqual(codec.step(Path(directory), "one", action)["result"], 7)
            action.assert_called_once()
            failing = mock.Mock(side_effect=RuntimeError("no"))
            with self.assertRaises(RuntimeError):
                codec.step(Path(directory), "two", failing)
            self.assertFalse((Path(directory) / "step-two.json").exists())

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
