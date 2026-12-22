"""Served and calibration counts through the CLI that compiles placement priors."""

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parents[3] / "tools/convert/deepseek_v4_1_flash/route_counts.py"


class RouteCountsTest(unittest.TestCase):
    def snapshot(self, start, sequence, timestamp, first, second):
        directory = self.root / start
        directory.mkdir(exist_ok=True)
        path = directory / f"routes-{sequence:06d}-{timestamp}.json"
        counts = [[0] * 192 for _ in range(40)]
        counts[0][:2] = [first, second]
        counts[-1][-1] = first
        path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "identity": {"model_id": "deepseek-v4.1-flash", "weights_id": "gsq-rco-coder"},
                    "decode_lookups": counts,
                    "rounds": 100,
                }
            )
        )
        return path

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.root / "counts.h"

    def compile(self, *profiles):
        args = [sys.executable, "-I", str(TOOL), "--output", str(self.output)]
        for path in profiles:
            args += ["--profile", str(path)]
        return subprocess.run(args, check=False, capture_output=True, text=True, timeout=10)

    def test_latest_snapshot_and_recency(self):
        newest = self.snapshot("new", 0, 200_000, 1, 10)
        older = self.snapshot("old", 0, 100_000, 8, 1)
        latest_of_old = self.snapshot("old", 1, 113_600, 10, 4)
        completed = self.compile(newest, older.parent)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        header = self.output.read_text()
        self.assertNotIn(str(older), header)
        self.assertIn(f"{latest_of_old}\n//   100 served rounds, weight=0.500000, SHA256=", header)
        counts = list(map(int, re.findall(r"(\d+)ULL,", header)))
        self.assertEqual(counts, [6, 12] + [0] * (40 * 192 - 3) + [6])

    def test_calibration_uses_source_ids_in_packed_order(self):
        calibration = self.root / "calibration"
        calibration.mkdir()
        keep = self.root / "keep.json"
        ids = list(range(0, 384, 2))
        keep.write_text(json.dumps({"kept_experts": {str(layer): ids for layer in range(40)}}))
        expected = []
        for layer in range(40):
            pruned = [0] * 384
            pruned[2 * layer : 2 * (layer + 6) : 2] = [1] * 6
            expected.extend([0] * layer + [1] * 6 + [0] * (192 - layer - 6))
            (calibration / f"layer-{layer:02d}.json").write_text(
                json.dumps({"layer": layer, "coverage": {"pruned_counts_by_source_expert": pruned}})
            )
        args = [
            sys.executable,
            "-I",
            str(TOOL),
            "--output",
            str(self.output),
            "--calibration",
            str(calibration),
            "--kept-experts",
            str(keep),
        ]
        completed = subprocess.run(args, check=False, capture_output=True, text=True, timeout=10)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        header = self.output.read_text()
        self.assertEqual(list(map(int, re.findall(r"(\d+)ULL,", header))), expected)
        kept = header.split("kExpertKeep1214 = {", 1)[1]
        self.assertEqual(list(map(int, re.findall(r"(\d+),", kept))), ids * 40)

        # A positive count on a dropped expert must not silently enter or vanish from the prior.
        path = calibration / "layer-39.json"
        data = json.loads(path.read_text())
        data["coverage"]["pruned_counts_by_source_expert"][78:80] = [0, 1]
        path.write_text(json.dumps(data))
        invalid = subprocess.run(args, check=False, capture_output=True, text=True, timeout=10)
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn("expected six kept routes", invalid.stderr)

    def test_generated_prior_pools_assistant_roles_in_packed_order(self):
        ids = list(range(1, 384, 2))

        def role(start):
            row = [0] * 384
            row[2 * start + 1 : 2 * (start + 6) + 1 : 2] = [1] * 6
            return {"positions": 1, "counts_by_source_expert": [row.copy() for _ in range(40)]}

        sweep = {
            "non_generated": role(50),
            "assistant_reasoning": role(0),
            "assistant_text": role(1),
            "assistant_tool_call": role(6),
        }
        data = {
            "status": "complete",
            "tokens": 8,
            "routing": {"version": 1, "kept_experts": [ids] * 40, "passes": [sweep] * 2},
        }
        path = self.root / "summary.json"
        path.write_text(json.dumps(data))
        args = [
            sys.executable,
            "-I",
            str(TOOL),
            "--output",
            str(self.output),
            "--generated-routing",
            str(path),
        ]
        completed = subprocess.run(args, check=False, capture_output=True, text=True, timeout=10)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        header = self.output.read_text()
        self.assertIn("6 assistant-generated positions", header)
        expected = [2] + [4] * 6 + [2] * 5 + [0] * (192 - 12)
        self.assertEqual(list(map(int, re.findall(r"(\d+)ULL,", header))), expected * 40)
        kept = header.split("kExpertKeep1214 = {", 1)[1]
        self.assertEqual(list(map(int, re.findall(r"(\d+),", kept))), ids * 40)

        row = sweep["assistant_text"]["counts_by_source_expert"][-1]
        row[2], row[3] = row[3], 0
        path.write_text(json.dumps(data))
        invalid = subprocess.run(args, check=False, capture_output=True, text=True, timeout=10)
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn("expected six kept routes", invalid.stderr)

    def test_rejects_duplicate_and_invalid_counts(self):
        older = self.snapshot("one", 0, 100_000, 1, 0)
        newer = self.snapshot("one", 1, 100_010, 10, 0)
        self.assertIn("one cumulative snapshot", self.compile(older, newer).stderr)
        invalid = self.snapshot("two", 0, 100_020, -1, 0)
        self.assertIn("not a version-1", self.compile(invalid).stderr)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
