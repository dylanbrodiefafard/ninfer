"""CPU regression fixtures for served speed qualification and fixed-arm replay."""

import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from compare import CELLS, GENRES, panel_requests, speed, timing

from serve import partition


def panel(c=2, batches=20, *, waves=1, populated=None, k=3, ms=2.0, drain=False):
    if populated is None:
        populated = waves
    data = [
        {
            "type": "request",
            "id": i,
            "outcome": 0,
            "wave": i // c,
            "output_tokens": 1 + 2 * batches + drain,
        }
        for i in range(waves * c)
    ]
    for wave in range(populated):
        arms = [k] * batches + ([0] if drain else [])
        for i, arm in enumerate(arms):
            batch = wave * len(arms) + i
            accepted = min(1, arm)
            data.extend(
                {
                    "type": "round",
                    "batch": batch,
                    "id": row,
                    "c": c,
                    "k": arm,
                    "extent": arm,
                    "full_walk": True,
                    "accepted": accepted,
                    "published": 1 + accepted,
                }
                for row in range(wave * c, (wave + 1) * c)
            )
            data.append(
                {
                    "type": "timing",
                    "batch": batch,
                    "c": c,
                    "k": arm,
                    "valid": True,
                    "replay_ms": ms if arm else 1000,
                    "tail_misses": 12,
                }
            )
    return data


def save(path, data):
    path.write_text("".join(json.dumps(r) + "\n" for r in data))


class CompareTest(unittest.TestCase):
    def test_duplicate_timing_is_invalid_even_if_one_sample_is_invalid(self):
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "c2-prose.spec.jsonl"
            data = panel()
            save(log, [*data, dict(data[-1], valid=False)])
            with self.assertRaisesRegex(ValueError, "duplicate timing"):
                timing(log, 2, "prose")

    def test_only_complete_distinct_finite_batches_are_scored(self):
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "c2-prose.spec.jsonl"
            data = panel()
            data[-2]["id"] = data[-3]["id"]
            data[-2]["published"] = 1000
            save(log, data)
            result = timing(log, 2, "prose")
            self.assertTrue(result["comparable"])
            self.assertEqual(result["valid_full_batch_times"], 19)
            self.assertEqual(result["published_per_device_ms"], 2)
            extra = dict(data[-1], batch=20)
            save(log, [*data, extra])
            result = timing(log, 2, "prose")
            self.assertFalse(result["comparable"])
            self.assertEqual(result["excluded_full_batches"], 2)
            save(log, data[:-4] + data[-3:] + [dict(extra, replay_ms=float("inf"))])
            result = timing(log, 2, "prose")
            self.assertFalse(result["comparable"])
            self.assertEqual(result["excluded_full_batches"], 3)

    def test_helper_abba_requires_full_exposure_and_stable_pairs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "fixture-on"
            for arm in ("A1", "B1", "B2", "A2"):
                (root / arm).mkdir(parents=True)
                for c in CELLS["on"]:
                    for genre in GENRES:
                        stem = root / arm / f"c{c}-{genre}"
                        save(
                            stem.with_suffix(".spec.jsonl"),
                            panel(c, 40, waves=panel_requests(c) // c),
                        )
                        save(stem.with_name(stem.name + "-w00").with_suffix(".spec.jsonl"), [])

            def result():
                stdout = io.StringIO()
                with redirect_stdout(stdout):
                    rc = speed(root)
                cells = {r["cell"]: r for r in map(json.loads, stdout.getvalue().splitlines())}
                self.assertEqual(len(cells), 6)
                return rc, cells["c2-code.spec.jsonl"]

            self.assertEqual(result()[0], 0)
            self.assertEqual(result()[1]["status"], "comparable")
            b1, b2 = (root / arm / "c2-code.spec.jsonl" for arm in ("B1", "B2"))
            # All completion records and no missing full-batch timings, but seven waves
            # have no full-C exposure at all.
            save(b2, panel(2, 40, waves=8, populated=1))
            rc, cell = result()
            self.assertNotEqual(rc, 0)
            self.assertEqual(cell["status"], "inconclusive")
            self.assertEqual(cell["sessions"]["B2"]["excluded_full_batches"], 0)
            self.assertEqual(cell["sessions"]["B2"]["wave_exposure"][1]["min_full_c_tokens"], 0)

            for rate1, rate2, expected_reason in (
                (0.75, 0.95, "excessive repeat spread"),
                (0.96, 0.99, "both pairs lose but not beyond repeat spread"),
                (0.90, 0.90, "both paired losses exceed repeat spread"),
            ):
                save(b1, panel(2, 40, waves=8, ms=2 / rate1))
                save(b2, panel(2, 40, waves=8, ms=2 / rate2))
                rc, cell = result()
                self.assertNotEqual(rc, 0)
                self.assertEqual(cell["reason"], expected_reason)

    def test_partition_keeps_wave_identity_in_aggregate(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = panel(2, 40, waves=2)
            for r in raw:
                r.pop("wave", None)
            save(root / "server.jsonl", raw)
            # Each genre's wave IDs start at zero; here represent two waves of one genre.
            stems = [root / f"c2-code-w{i:02}" for i in range(2)]
            partition(root / "server.jsonl", [(p, 2, i) for i, p in enumerate(stems)])
            agg = root / "c2-code.spec.jsonl"
            agg.write_text("".join(p.with_suffix(".spec.jsonl").read_text() for p in stems))
            result = timing(agg, 2, "code", planned_waves=2)
            self.assertTrue(result["comparable"])
            self.assertEqual([w["min_full_c_tokens"] for w in result["wave_exposure"]], [80, 80])

    def test_fixed_arm_replay_excludes_root_drain_without_hiding_its_served_cost(self):
        with TemporaryDirectory() as tmp:
            args = [sys.executable, str(Path(__file__).with_name("replay-picker.py")), "-c", "1"]
            for k in (7, 5):
                log = Path(tmp) / f"K{k}.jsonl"
                save(log, panel(1, 4, k=k, ms=k, drain=True))
                stats = timing(log, 1, "code")
                self.assertAlmostEqual(stats["all_published_per_device_ms"], 9 / (4 * k + 1000))
                args.extend(("--arm", str(k), str(log)))
            output = json.loads(subprocess.check_output(args))
            self.assertEqual(output["rounds"], 4)
            self.assertEqual(output["timing_observations"], {"5": 4, "7": 4})
            self.assertEqual(output["raw_ms"], {"5": 5, "7": 7})


if __name__ == "__main__":
    unittest.main()
