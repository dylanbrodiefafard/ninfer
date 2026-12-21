"""CPU contract checks for the matched decode gate and production readiness history."""

import json
import tempfile
import unittest
from pathlib import Path

from deepseek_main_gate import (
    CELLS,
    WINDOW_FIRST,
    WINDOW_LAST,
    client_metrics,
    graph_witness,
    require_placement,
    round_metrics,
)
from deepseek_main_lineage import LEGACY_INCIDENT, LEGACY_REVISION, LEGACY_SHA, last_revision


class GateTest(unittest.TestCase):
    def test_same_client_work_and_forward_window_for_both_formats(self):
        results = [
            {"tokens": WINDOW_LAST + 1, "arrivals": list(range(WINDOW_LAST)), "finish": "length"},
            {
                "tokens": WINDOW_LAST + 1,
                "arrivals": list(range(1, WINDOW_LAST + 1)),
                "finish": "length",
            },
        ]
        client = client_metrics(results)
        self.assertEqual(client["matched_tokens"], 2 * (WINDOW_LAST - WINDOW_FIRST))
        self.assertEqual(client["client_decode_s"], WINDOW_LAST - WINDOW_FIRST + 1)
        self.assertEqual(client["p95_itg_ms"], 1000)
        old = []
        for batch in range(WINDOW_LAST // 2):
            old.extend(
                [
                    {
                        "type": "round",
                        "batch": batch,
                        "id": i,
                        "k": 1,
                        "published": 2,
                        "accepted": 1,
                        "extent": 1,
                    }
                    for i in (1, 2)
                ]
            )
            # A different cost outside the window must not bleed into the matched secondary metric.
            ms = 10 if 1 + 2 * batch >= WINDOW_FIRST and 3 + 2 * batch <= WINDOW_LAST else 1000
            old.append(
                {"type": "timing", "batch": batch, "c": 2, "k": 1, "valid": True, "replay_ms": ms}
            )
        old.extend({"type": "request", "id": i, "output_tokens": WINDOW_LAST + 1} for i in (1, 2))
        main = [
            r | {"replay_ms": r["replay_ms"] + 3, "settlement_ms": 3}
            if r["type"] == "timing"
            else r
            for r in old
        ]
        baseline = round_metrics(old, results, 2, "production")
        self.assertEqual(baseline["round_forward_ms"], 10)
        self.assertEqual(baseline["tokens_per_round"], 4)
        self.assertEqual(round_metrics(main, results, 2, "main"), baseline)
        with self.assertRaisesRegex(RuntimeError, "timing format"):
            round_metrics(old, results, 2, "main")
        with self.assertRaisesRegex(RuntimeError, "ended before"):
            client_metrics([results[0], results[1] | {"arrivals": [0]}])

    def test_c16_witness_rejects_recapture_and_placement_drift(self):
        def timing(k, captures=0):
            return {"type": "timing", "c": 16, "k": k, "graph_preparations": captures}

        first = [timing(2, 2), *[timing(2)] * 13]
        second = [timing(5, 2), *[timing(5)] * 13]
        result = graph_witness("adaptive", [], [first, second])
        self.assertEqual(result["first_use_captures"], {2: 2, 5: 2})
        with self.assertRaisesRegex(RuntimeError, "recaptured"):
            graph_witness("adaptive", [], [first, [*second, timing(2, 1)]])
        with self.assertRaisesRegex(RuntimeError, "placement differs"):
            require_placement("123", "456", "C16")
        self.assertEqual({c for _, c, _ in CELLS}, {1, 2, 4, 6, 12, 16})

    def test_only_ready_production_advances_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / LEGACY_INCIDENT
            old.parent.mkdir(parents=True)
            old.write_text(
                json.dumps({"start_time_utc": "2026-12-21T14:55:27Z", "server_sha256": LEGACY_SHA})
            )
            start = root / "pack" / "new"
            start.mkdir(parents=True)
            candidate = {"start_time_utc": "2026-12-22T00:00:00Z", "source_revision": "a" * 40}
            (start / "attempt.json").write_text(json.dumps(candidate))
            # Older launchers also published unconfirmed manifests; do not admit those either.
            (start / "manifest.json").write_text(json.dumps(candidate))
            self.assertEqual(last_revision(root), (LEGACY_REVISION, True))
            (start / "manifest.json").write_text(
                json.dumps(candidate | {"ready_time_utc": "2026-12-22T00:02:00Z"})
            )
            self.assertEqual(last_revision(root), (candidate["source_revision"], False))


if __name__ == "__main__":
    unittest.main()
