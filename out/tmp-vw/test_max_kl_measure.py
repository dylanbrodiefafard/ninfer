"""CPU checks for sparse-head scoring and resumable measurement files."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import max_kl_measure as measure
import numpy as np
import torch
from max_leak import write_seal
from tools.reference.deepseek_v4_1_flash.measure_math import mm
from tools.reference.deepseek_v4_1_flash.measure_stats import compare, distribution


class MeasurementTest(unittest.TestCase):
    def test_live_and_cached_head_match_forward_kl_oracle(self):
        full = torch.tensor([[3, 1, 0], [1, 0, -1], [0, 2, 1], [1, 2, 3]])
        packed = torch.tensor([[0, 1, 2], [1, 0, -1], [0, 2, 1], [0, 2, 1]])
        ref = SimpleNamespace(
            head_input=lambda state, row, count, _norm: state[row : row + count],
            mm=mm,
            compare=compare,
            distribution=distribution,
        )
        source = SimpleNamespace(weight=lambda *_args: torch.eye(3))
        quant = SimpleNamespace(dense=lambda *_args: torch.eye(3))
        sweep = SimpleNamespace(
            offset=10,
            sessions=[SimpleNamespace(offset=0, length=2), SimpleNamespace(offset=2, length=2)],
        )
        rows = np.array([10, 12, 13])
        selected = rows - sweep.offset
        scores = np.full((len(rows), 2), np.nan, dtype=np.float32)
        with tempfile.TemporaryDirectory() as temp:
            cache = Path(temp) / "full.npy"
            with measure.write_logits(cache, (len(rows), 3)) as logits:
                head = measure.score_head(ref, logits, scores, lambda: None)
                head(
                    dict(full=full, promoted=packed),
                    sweep,
                    source,
                    quant,
                    None,
                    "cpu",
                    [],
                    None,
                    None,
                    score_rows=rows,
                )
            logits = measure.read_logits(cache, (len(rows), 3))
            np.testing.assert_array_equal(logits, full[selected].numpy())
            warm_scores = np.full_like(scores, np.nan)
            head = measure.score_head(ref, logits, warm_scores, lambda: None)
            head(
                dict(promoted=packed),
                sweep,
                None,
                quant,
                None,
                "cpu",
                [],
                None,
                None,
                score_rows=rows,
            )
            np.testing.assert_array_equal(warm_scores, scores)
        p, q = (np.exp(arm[selected].numpy().astype(np.float64)) for arm in (full, packed))
        p /= p.sum(axis=1, keepdims=True)
        q /= q.sum(axis=1, keepdims=True)
        kl = (p * np.log(p / q)).sum(axis=1)
        np.testing.assert_allclose(scores[:, 0], kl, atol=1e-6)
        np.testing.assert_array_equal(scores[:, 1], [0, 1, 0])
        result = measure.summarize(scores, np.array([0, 1, 1]))
        self.assertAlmostEqual(result["mean_kl_nats"], (kl[0] + kl[1:].mean()) / 2)
        self.assertAlmostEqual(result["token_mean_kl_nats"], kl.mean())
        self.assertAlmostEqual(result["mean_top1_agreement"], 1 / 3)

    def test_interrupted_cache_and_panel_resume(self):
        campaign = measure.CAMPAIGNS[0]
        with tempfile.TemporaryDirectory() as temp, patch.object(measure, "STORE", Path(temp)):
            cache = measure.cache_path("work", "key")
            with (
                self.assertRaisesRegex(RuntimeError, "interrupted"),
                measure.write_logits(cache, (2, 3)) as logits,
            ):
                logits[0] = 0
                raise RuntimeError("interrupted")
            self.assertFalse(cache.exists())
            path = measure.report_path(campaign, "work")
            path.parent.mkdir()
            binding = dict(pack_seal="pack", profile="decomp")
            write_seal(path, dict(measurement=dict(**binding, full_cache_key="key", format=1)))
            panels = dict(work=("key",), decomp=("other",))
            self.assertEqual(list(measure.pending(campaign, binding, panels)), ["decomp"])
            self.assertEqual(
                list(measure.pending(campaign, dict(pack_seal="new"), panels)), ["work", "decomp"]
            )


if __name__ == "__main__":
    unittest.main()
