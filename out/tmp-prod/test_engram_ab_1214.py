"""CPU-only checks of A/B telemetry, acceptance adjustment and uncertainty."""

import math
import tempfile
import time
import unittest
from pathlib import Path

import engram_ab_worker as ab


def scrape(batches, rows):
    lines = [f"{ab.BYTES} {batches * 4096}"]
    for outcome in ab.OUTCOMES:
        lines.append(f'{ab.ROWS}{{outcome="{outcome}"}} {rows}')
    for family in ab.HISTOGRAMS:
        lines.extend(f'{family}_bucket{{le="{ns / 1e9:g}"}} 0' for ns in ab.BUCKETS_NS)
        lines.extend(
            (
                f'{family}_bucket{{le="+Inf"}} {batches}',
                f"{family}_count {batches}",
                f"{family}_sum {2 * batches}",
            )
        )
    return "\n".join(lines)


class DecodeABTest(unittest.TestCase):
    def test_scrapes_reject_inconsistent_counters_and_histograms(self):
        before = ab.read_metrics(scrape(0, 0), True)
        after = ab.read_metrics(scrape(10, 20), True)
        ab.check_idle(before, after, 10)
        with self.assertRaisesRegex(ValueError, "disk batches"):
            ab.check_idle(before, ab.read_metrics(scrape(10, 4), True), 10)
        with self.assertRaisesRegex(ValueError, "did not advance"):
            ab.check_idle(before, after, 11)
        with self.assertRaisesRegex(ValueError, "inconsistent histogram"):
            ab.read_metrics(
                scrape(10, 20).replace(f"{ab.GATHER}_count 10", f"{ab.GATHER}_count 9"), True
            )
        with self.assertRaisesRegex(ValueError, "base server"):
            ab.read_metrics(scrape(10, 20), False)
        self.assertEqual(ab.read_metrics("ninfer_generation_requests_total 10\n", False), {})

    def test_wave_log_rejects_missing_rounds(self):
        records = b'{"type":"timing","batch":3}\n{"type":"request","id":1,"output_tokens":1280,"outcome":0}\n'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "speculation.jsonl"
            path.write_bytes(records)
            deadline = time.monotonic() + 1
            self.assertEqual(ab.log_wave(path, 0, 2, 1, ab.TOKENS, deadline)[:2], (len(records), 3))
            with self.assertRaisesRegex(ValueError, "missing or out-of-order"):
                ab.log_wave(path, 0, 1, 1, ab.TOKENS, deadline)

    def test_take_only_full_concurrency_interior_rounds(self):
        records = [{"type": "request", "id": i} for i in range(4)]
        for batch in range(1, 601):
            width = 4 if 2 <= batch < 599 else 3
            records.extend(
                {
                    "type": "round",
                    "batch": batch,
                    "id": i,
                    "c": width,
                    "k": 3,
                    "extent": 3,
                    "accepted": 1,
                    "published": 2,
                    "helper": True,
                    "full_walk": True,
                }
                for i in range(width)
            )
            records.append(
                {
                    "type": "timing",
                    "batch": batch,
                    "c": width,
                    "k": 3,
                    "helper": True,
                    "valid": True,
                    "replay_ms": 21 if width == 4 else 10,
                }
            )
        rounds, count = ab.timings(records, 4)
        self.assertEqual(count, 600)
        self.assertEqual(len(rounds), 582)
        self.assertTrue(all(row[1:] == [21, 4, 12, 8] for row in rounds))

    def test_common_mix_removes_acceptance_distribution_difference(self):
        low = [[0, 3, 3, 1], 10, 2, 12, 6]
        high = [[0, 3, 3, 4], 20, 8, 12, 12]
        cells = [
            {"rounds": [low] * lo + [high] * (100 - lo)} for lo in (60, 40, 40, 60, 60, 40, 40, 60)
        ]
        means, support = ab.standardize(cells)
        self.assertAlmostEqual(support, 0.8)
        self.assertEqual(means, [15.0] * 8)
        with self.assertRaisesRegex(ValueError, "common acceptance"):
            ab.standardize([*cells[:-1], {"rounds": [low] * 100}])

    def test_restart_confidence_interval_and_detection_limit(self):
        # Balanced ABBA removes independent intercept/linear drift in each block.
        # The alternating first-block residuals are orthogonal to treatment and drift.
        residual = [0.001, -0.003, 0.003, -0.001, 0, 0, 0, 0]
        means = [
            20 * math.exp(0.01 * (arm == "B") + 0.005 * (i % 4) + 0.03 * (i // 4) + residual[i])
            for i, arm in enumerate(ab.PASSES)
        ]
        estimate, lo, hi, mde = ab.contrast(means)
        expected_se = math.sqrt(0.000020 / 6)
        self.assertAlmostEqual(estimate, 100 * math.expm1(0.01))
        self.assertAlmostEqual(lo, 100 * math.expm1(0.01 - 3.182446 * expected_se))
        self.assertAlmostEqual(hi, 100 * math.expm1(0.01 + 3.182446 * expected_se))
        self.assertAlmostEqual(mde, 100 * math.expm1(4.2559 * expected_se))


if __name__ == "__main__":
    unittest.main()
