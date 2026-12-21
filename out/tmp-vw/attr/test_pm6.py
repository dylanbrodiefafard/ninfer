"""CPU checks for prompt sharing, onset/next-token alignment, and paired reporting."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pm6
import seqs
import torch
from pm6_panel import loop_onset, probes
from pm6_report import contrast

import core

PANEL = Path(sys.argv.pop()) if len(sys.argv) == 2 and sys.argv[1].endswith(".json") else None


class PanelTest(unittest.TestCase):
    def test_loop_onset(self):
        prefix = "Nonrepeating résumé.\n"
        lines = "".join(f"Repeat this line {i}\n" for i in range(20))
        self.assertEqual(
            loop_onset((prefix + lines).encode()),
            (len((prefix + "Repeat this line 0\n").encode()), "line"),
        )
        paragraphs = "".join(f"Common paragraph.\n\nA unique {chr(65 + i)}.\n\n" for i in range(10))
        self.assertEqual(
            loop_onset(paragraphs.encode()),
            (len("Common paragraph.\n\nA unique A.\n\n"), "paragraph"),
        )
        self.assertIsNone(loop_onset((prefix + lines.rstrip("\n")).encode()))

    def test_next_token_alignment(self):
        ids = [0, 128821, 45, 46, 47]
        self.assertEqual(
            [(p["pos"], p["target"]) for p in probes(ids, 2, 2, 2)], [(2, 46), (3, 47)]
        )

    @unittest.skipIf(PANEL is None, "no private tiny panel supplied")
    def test_private_slice(self):
        for sequence in seqs.load(["loop", "control"], manifest=PANEL):
            self.assertEqual(sequence.length, 5)
            ids = sequence.ids()
            self.assertEqual(list(ids[:2]), [0, 128821])
            self.assertEqual(len(sequence.probes), 2)
            for p in sequence.probes:
                self.assertEqual(ids[p["pos"] + 1], p["target"])


class ForwardTest(unittest.TestCase):
    def test_shared_prefix_has_same_outputs_and_discrete_state(self):
        layer = core.ref.CANDIDATE_SOURCE
        bank = SimpleNamespace(layer=layer, device=torch.device("cpu"), freqs=torch.empty(0))

        def phase1(_w, _l, _f, x, _p, _en, geo, _chunk, *, want_main):
            self.assertTrue(want_main)
            return x[geo.dec :], x[::2], x[::2].clone()

        def phase2(_bank, _w, _policy, _l, x, pre, _e, kv, _m, _k, pos, start, *_args, **_kwargs):
            causal = kv.cumsum(0)[pos - start]
            return dict(
                X=x + causal, pre=pre + causal, ids=x.long(), weights=x, sel=causal, pool=x - causal
            )

        x = torch.arange(16, dtype=torch.float32).reshape(-1, 1)
        y = torch.cat((x[:12], 100 + x[12:]))
        common = 12
        policy = core.Policy()
        # Causal outputs branch after a chunk-aligned prefix at the decoder entrance.
        with (
            patch.object(core, "phase1", side_effect=phase1),
            patch.object(core, "phase2", side_effect=phase2) as calls,
        ):

            def run(rows, donor=None):
                return core.layer(
                    bank,
                    policy,
                    rows,
                    rows,
                    core.State(),
                    replay_start=4,
                    chunk=4,
                    fields=pm6.FIELDS,
                    out_device="cpu",
                    shared_prefix=donor,
                )

            first = run(x)
            independent = run(y)
            calls.reset_mock()
            reused = run(y, (common, first))
            self.assertEqual(calls.call_count, 1)
        for k in pm6.FIELDS:
            torch.testing.assert_close(getattr(independent, k), getattr(reused, k), rtol=0, atol=0)
        for k in ("main", "keys", "selected", "pool"):
            torch.testing.assert_close(
                getattr(independent.state, k), getattr(reused.state, k), rtol=0, atol=0
            )

    def test_route_mass_matches_by_expert_not_slot(self):
        full = torch.tensor([[3, 4], [4, 5]]), torch.tensor([[0.6, 0.4], [0.5, 0.5]])
        other = torch.tensor([[4, 3], [4, 3]]), torch.tensor([[0.7, 0.3], [0.8, 0.2]])
        stats = pm6.route_stats(full, other)
        self.assertNotIn("miss", stats[3])
        self.assertNotIn("miss", stats[4])
        self.assertEqual(stats[5]["miss"], 0.25)

    def test_report_keeps_absolute_gap_and_signed_change_distinct(self):
        def rows(w0, raises, b):
            return {
                "terms": {
                    arm: [[v] * 3]
                    for arm, v in {
                        "full": -2,
                        "w0": w0,
                        "raises": raises,
                        "b": b,
                        "cal1": -1,
                    }.items()
                }
            }

        effects = contrast({"loop": rows(-4, -2, -1), "control": rows(-3, -3, -3)})
        self.assertEqual(
            effects["raises_on_w0"]["loop_minus_control"]["absolute_gap_reduction"], [2] * 3
        )
        self.assertEqual(effects["drops_after_raises"]["loop"]["signed_shift"], [1] * 3)
        self.assertEqual(effects["drops_after_raises"]["loop"]["absolute_gap_reduction"], [-1] * 3)


if __name__ == "__main__":
    unittest.main()
