"""CPU-only checks of A/B telemetry, acceptance adjustment and uncertainty."""

import hashlib
import importlib
import math
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

import engram_ab_worker as ab

launch = importlib.import_module("engram-ab-1214")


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

    def test_counterbalance_and_interval_reflect_block_disagreement(self):
        means = []
        for order, shift in (("ABBA", 0.0), ("BAAB", 0.03)):
            means.extend(
                20 * math.exp(0.01 * (arm == "B") + shift + 0.005 * t + 0.001 * t**2)
                for arm, t in zip(order, (-1.5, -0.5, 0.5, 1.5), strict=True)
            )
        effects = ab.block_effects(means)
        self.assertAlmostEqual(effects[0], 0.008)
        self.assertAlmostEqual(effects[1], 0.012)
        estimate, lo, hi, margin = ab.contrast(effects)
        half = 12.706205 * 0.002
        self.assertAlmostEqual(estimate, 0.01)
        self.assertAlmostEqual(lo, 0.01 - half)
        self.assertAlmostEqual(hi, 0.01 + half)
        self.assertAlmostEqual(margin, half)

    def test_resume_restarts_whole_block_and_excludes_partial_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "server"
            binary.write_bytes(b"stand-in")
            binary.chmod(0o700)
            pinned = [str(binary), hashlib.sha256(binary.read_bytes()).hexdigest()]
            plan = {
                "deadline": time.time() + 60,
                "argv": [],
                "inputs": {},
                "servers": {"A": pinned, "B": pinned},
            }
            first = root / "attempt-first"
            second = root / "attempt-second"
            for session in (first, second):
                ab.atomic_json(session / "plan.json", plan)
            starts = []

            def stand_in(directory, name, arm, order, *_args):
                starts.append((directory.parent.name, name, arm, tuple(order)))
                partial = first in directory.parents and directory.parent.name == "block-2-BAAB"
                for c in order[:1] if partial else order:
                    ab.atomic_json(
                        directory / f"c{c}.json",
                        {
                            "rounds": [[[0, 0, 0, 0], 500 if partial else 20, 0, 0, 1]],
                            "prompts": [16] * c,
                            "tokens": c * ab.TOKENS,
                        },
                    )
                if partial:
                    raise ab.DeadlineReached("interrupted block")

            with (
                patch.object(ab.os.path, "samefile", return_value=True),
                patch.object(ab, "run_pass", side_effect=stand_in),
            ):
                with self.assertRaises(ab.DeadlineReached):
                    ab.run_worker(first)
                self.assertEqual(list(ab.completed_blocks(root)), [0])
                with self.assertRaisesRegex(launch.LaunchError, "missing completed blocks"):
                    launch.worker_finished(root, "false 0 false", "console")
                with self.assertRaises(launch.Cancelled):
                    launch.worker_finished(root, "false 130 false", "console")
                self.assertIn("Run status: **cancelled**", ab.report(root, "cancelled"))
                starts.clear()
                ab.run_worker(second)
            self.assertEqual("".join(start[2] for start in starts), "BAAB")
            self.assertTrue(all(start[3] == (12, 8, 4, 1) for start in starts))
            self.assertTrue(launch.worker_finished(root, "false 0 false", "console"))
            self.assertTrue((first / "block-2-BAAB/01-B/c12.json").exists())
            self.assertIn("20.0000 / 20.0000", ab.report(root, "completed"))
            (second / "block-2-BAAB/01-B/c12.json").unlink()
            with self.assertRaisesRegex(ValueError, "missing expected receipt"):
                launch.worker_finished(root, "false 0 false", "console")

    def test_request_times_out_while_receiving_an_incomplete_line(self):
        received = threading.Event()
        stop = threading.Event()

        class Trickle(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                received.set()
                self.send_response(200)
                self.end_headers()
                try:
                    while not stop.wait(0.01):
                        self.wfile.write(b"x")
                except (BrokenPipeError, ConnectionResetError):
                    # The client has enforced its deadline.
                    return

            def log_message(self, *_args):
                return

        with HTTPServer(("127.0.0.1", 0), Trickle) as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                with (
                    patch.object(ab, "PORT", server.server_port),
                    self.assertRaisesRegex(TimeoutError, "I/O deadline expired"),
                ):
                    ab.request(
                        1,
                        0,
                        ab.TOKENS,
                        threading.Barrier(1),
                        time.monotonic() + 0.5,
                        warm=False,
                    )
                self.assertTrue(received.is_set())
            finally:
                stop.set()
                server.shutdown()
                worker.join()


if __name__ == "__main__":
    unittest.main()
