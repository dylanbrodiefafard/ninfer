"""CPU contract tests for the DeepSeek pair owner-map generator."""

import csv
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = (
    Path(__file__).resolve().parents[3] / "tools/convert/deepseek_v4_1_flash/static_pair_owners.py"
)


class StaticPairOwnersTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "owners.csv"
        self.output = Path(tmp.name) / "owners.h"
        self.rows = [
            ("same_layer", layer, expert, (expert + layer) % 3, 7741440 + 256 * layer)
            for layer in range(40)
            for expert in range(192)
        ]

    def generate(self, rows):
        with self.source.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("plan", "layer", "expert", "owner_0primary_1hot_2cold", "bytes"))
            writer.writerows(rows)
        return self.run_generator()

    def run_generator(self):
        return subprocess.run(
            [sys.executable, "-I", str(TOOL), str(self.source), "--output", str(self.output)],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_layer_major_bits_and_strides(self):
        result = self.generate([("other", 0, 0, 2, 0), *reversed(self.rows)])
        self.assertEqual(result.returncode, 0, result.stderr)
        header = self.output.read_text(encoding="utf-8")
        words = [int(word, 16) for word in re.findall(r"0x([\da-f]{16})ULL", header)]
        self.assertEqual(len(words), 40 * 3 * 3)
        self.assertEqual(
            [int(stride) for stride in re.findall(r"^    \{(\d+),$", header, re.MULTILINE)],
            [7741440 + 256 * layer for layer in range(40)],
        )
        for _, layer, expert, owner, _ in self.rows:
            sides = [
                side
                for side in range(3)
                if words[layer * 9 + side * 3 + expert // 64] & (1 << (expert % 64))
            ]
            self.assertEqual(sides, [owner])

    def test_rejects_duplicate_and_missing_experts(self):
        for rows, error in (
            ([*self.rows, ("same_layer", 0, 0, 1, 7741440)], "duplicate"),
            (self.rows[1:], "missing records"),
            ([("same_layer", 0, 0, 0, 7741696), *self.rows[1:]], "inconsistent strides"),
        ):
            with self.subTest(error=error):
                result = self.generate(rows)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr)
                self.assertFalse(self.output.exists())

    def test_rejects_malformed_csv(self):
        header = "plan,layer,expert,owner_0primary_1hot_2cold,bytes"
        for csv_text, error in (
            (header + ",bytes\nsame_layer,0,0,1,7741440,7741440\n", "duplicate CSV header"),
            (header + "\nsame_layer,0,0,1,7741440,extra\n", "got 6"),
            (header + "\nother,0,0,1\n", "got 4"),
            (header + '\n"same_layer"oops,0,0,1,7741440\n', "expected after"),
        ):
            with self.subTest(error=error):
                self.source.write_text(csv_text, encoding="utf-8")
                result = self.run_generator()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr)
                self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
