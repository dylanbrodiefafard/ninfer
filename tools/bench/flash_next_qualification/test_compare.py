"""CPU regression fixtures for served speed qualification."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from compare import GENRES, speed, timing


def panel(c=2, batches=20):
    data = [{"type": "request", "id": i, "outcome": 0} for i in range(16)]
    for batch in range(batches):
        data.extend(
            {
                "type": "round",
                "batch": batch,
                "id": i,
                "c": c,
                "k": 3,
                "extent": 3,
                "full_walk": True,
                "accepted": 1,
                "published": 2,
            }
            for i in range(c)
        )
        data.append(
            {
                "type": "timing",
                "batch": batch,
                "c": c,
                "k": 3,
                "valid": True,
                "replay_ms": 2.0,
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
            # One duplicate row at the 5% boundary. The reported rate excludes that batch.
            data[-2]["id"] = data[-3]["id"]
            data[-2]["published"] = 1000
            save(log, data)
            result = timing(log, 2, "prose")
            self.assertTrue(result["comparable"])
            self.assertEqual(result["valid_full_batch_times"], 19)
            self.assertEqual(result["published_per_device_ms"], 2)
            # A full timing row with no round records must still count as an exclusion.
            extra = dict(data[-1], batch=20)
            save(log, [*data, extra])
            result = timing(log, 2, "prose")
            self.assertFalse(result["comparable"])
            self.assertEqual(result["excluded_full_batches"], 2)
            # A missing timing (rounds present) or nonfinite timing also counts as excluded.
            save(log, data[:-4] + data[-3:] + [dict(extra, replay_ms=float("inf"))])
            result = timing(log, 2, "prose")
            self.assertFalse(result["comparable"])
            self.assertEqual(result["excluded_full_batches"], 3)

    def test_aggregate_only_helper_abba_includes_c2_and_fails_closed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "fixture-on"
            for arm in ("A1", "B1", "B2", "A2"):
                (root / arm).mkdir(parents=True)
                for c in (1, 2, 4):
                    for genre in GENRES:
                        stem = root / arm / f"c{c}-{genre}"
                        save(stem.with_suffix(".spec.jsonl"), panel(c))
                        save(stem.with_name(stem.name + "-w00").with_suffix(".spec.jsonl"), [])

            def run():
                stdout = io.StringIO()
                with redirect_stdout(stdout):
                    rc = speed(root)
                return rc, {r["cell"]: r for r in map(json.loads, stdout.getvalue().splitlines())}

            rc, cells = run()
            self.assertEqual(rc, 0)
            self.assertEqual(len(cells), 6)
            self.assertEqual(cells["c2-code.spec.jsonl"]["status"], "comparable")
            save(root / "B2" / "c2-code.spec.jsonl", panel(2, 2)[:-1])
            rc, cells = run()
            self.assertNotEqual(rc, 0)
            self.assertEqual(cells["c2-code.spec.jsonl"]["status"], "inconclusive")
            self.assertNotIn("pair_rate_delta_pct", cells["c2-code.spec.jsonl"])


if __name__ == "__main__":
    unittest.main()
