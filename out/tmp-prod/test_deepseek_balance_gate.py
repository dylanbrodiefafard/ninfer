"""CPU contract checks for the pair-split gate."""

import unittest
from unittest import mock

import deepseek_balance_gate as balance

REPORT = """\
deepseek expert usable bytes primary=10 hot=20 cold=20
deepseek decomp durable bytes primary=9 hot=18 cold=19 mirrors hot=1 cold=0
deepseek decomp owner map={name} layers without records hot=0 cold={empty}
deepseek expert placement owner=a1 hot=b2 cold=c3
"""


def visit(speed, prefill):
    metrics = {"full_width_tok_s": speed, "cohort_tok_s": speed}
    return {
        "cells": {cell.name: metrics for cell in balance.CELLS},
        "long": dict.fromkeys(balance.LONG_METRICS, prefill),
    }


def timing_lines(rounds):
    lines = []
    for bank, wait, busy in (("hot", 50, 200), ("cold", 9, 180)):
        lines += [
            f"round-timing-bank {bank}",
            (
                f"round-timing rows=4 width=3 split=0 helper=1 rounds={rounds} invalid=0 "
                "replay-ms=9.000 5090-wait-ms=3.000 (33.3%)"
            ),
        ]
        lines += [
            f"round-timing-layer rows=4 width=3 split=0 layer={layer} ring=0 "
            f"5090-local-us=100.00 5090-wait-us={wait}.00 R9700-wait-us=5.00 "
            f"R9700-busy-us={busy + 30 * (layer if bank == 'cold' else 0)}.00"
            for layer in range(2)
        ]
    lines.append(
        "round-timing-pair rows=4 width=3 valid=99 invalid=0 primary-local-p50-us=4000 "
        "hot-wait-p50-us=3000 cold-wait-p50-us=900"
    )
    return "\n".join(lines)


class BalanceGateTest(unittest.TestCase):
    def test_placement_report_names_the_split_that_ran(self):
        ranked = balance.owner_map(REPORT.format(name="served-ranked-mirrors", empty=11))
        balance.require_owner_map(ranked, "ranked")
        self.assertEqual(ranked["layers_without_records"], {"hot": 0, "cold": 11})
        self.assertEqual(ranked["digests"], ["a1", "b2", "c3"])
        with self.assertRaisesRegex(RuntimeError, "unexpected layer-balanced placement"):
            balance.require_owner_map(ranked, "layer-balanced")
        idle = balance.owner_map(REPORT.format(name="layer-balanced", empty=1))
        with self.assertRaisesRegex(RuntimeError, "unexpected layer-balanced placement"):
            balance.require_owner_map(idle, "layer-balanced")
        with self.assertRaisesRegex(RuntimeError, "lacks the startup placement"):
            balance.owner_map("")

    def test_timing_attributes_each_layer_to_the_busier_card(self):
        report = balance.timing_report(timing_lines(balance.MIN_TIMED_ROUNDS), 4)
        self.assertEqual(report["later_layers"], {"hot": [0], "cold": [1]})
        self.assertAlmostEqual(report["total_ms"]["hot_wait"], 0.1)
        self.assertAlmostEqual(report["total_ms"]["cold_extra_wait"], 0.018)
        # Without the R9700 stamps, the CUDA-only percentiles are still reported.
        partial = balance.timing_report(timing_lines(1), 4)
        self.assertIsNone(partial["per_layer"])
        self.assertEqual(partial["p50_us"]["hot-wait"], 3000)
        with self.assertRaisesRegex(RuntimeError, "no C8 rounds"):
            balance.timing_report(timing_lines(99), 8)

    def test_verdict_is_decode_only_and_reports_prefill_beside_it(self):
        def pairs(gain):
            return [
                {"ranked": visit(100, 4000), "layer-balanced": visit(gain + noise, 3800)}
                for noise in (-0.5, 0, 0.5, -0.5, 0, 0.5)
            ]

        report = balance.ab_report(pairs(106))
        self.assertEqual(report["verdict"]["result"], "pass")
        self.assertAlmostEqual(report["long"]["prefill_tok_s"]["delta_pct"], -5)
        # A flat result satisfies only the C1 bound.
        self.assertEqual(balance.ab_report(pairs(100))["verdict"]["unmet"], ["C4", "C6", "C8"])
        self.assertIn("C1", balance.ab_report(pairs(97))["verdict"]["unmet"])

    def test_orders_are_balanced_and_the_campaign_fits(self):
        orders = [balance.pair_order(pair)[0] for pair in range(balance.PAIRS)]
        self.assertEqual(orders.count("ranked"), balance.PAIRS / 2)
        self.assertLessEqual(balance.cap_seconds(balance.PARTS), 90 * 60)

    def test_long_prompts_are_distinct_and_reproducible(self):
        first = balance.long_prompt("a", balance.PREFILL_CHARS)
        self.assertEqual(first, balance.long_prompt("a", balance.PREFILL_CHARS))
        self.assertNotEqual(first[:40], balance.long_prompt("b", balance.PREFILL_CHARS)[:40])

    def test_gate_owns_its_files_and_mounts_only_its_build(self):
        config = {"argv": ["server", "/models/x"], "engram": "/ai/y", "image": "image"}
        argv = balance.launch_argv(config, ["ab"])
        volumes = [item for item in argv if item.startswith("type=volume")]
        self.assertEqual(len(volumes), 1)
        self.assertIn("volume-subpath=deepseek-1214-balance,", volumes[0])
        self.assertIn(f"type=bind,src={balance.ROOT},dst=/ab", argv)
        self.assertNotIn("loop-recovery", " ".join(argv))
        self.assertNotEqual(balance.ROOT, balance.gate.ROOT)
        self.assertNotEqual(balance.NAME, balance.gate.NAME)
        self.assertIn("deepseek_balance_gate.py --worker", balance.ENTRY)

    def test_mixed_wave_rejects_lanes_that_finished_before_the_injection(self):
        def stream(_body, _deadline, arrivals):
            arrivals.extend(range(1000, 1000 + 800))
            return {}

        long = {"tokens": 9, "ttft_s": 2.0, "first": 5.0}
        with (
            mock.patch.object(balance, "stream", stream),
            mock.patch.object(balance, "long_request", return_value=long),
            mock.patch.object(balance.time, "monotonic", return_value=1000.0),
        ):
            # Every lane had finished before the injection, so no lane can do its share.
            self.assertIsNone(balance.mixed_wave("t", 2000.0))


if __name__ == "__main__":
    unittest.main()
