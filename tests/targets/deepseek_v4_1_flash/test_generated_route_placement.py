"""CPU regression for reporting disjoint generated-position placement passes."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tools.reference.deepseek_v4_1_flash.expert_pair_placement import Oracle
from tools.reference.deepseek_v4_1_flash.generated_route_placement import compare


class GeneratedRoutePlacementTest(unittest.TestCase):
    def test_disjoint_shares_and_overlap_at_each_width(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        ids = list(range(192))
        first = [2] * 6 + [1] * 6 + [0] * 372
        second = [0] * 6 + [2] * 12 + [0] * 366
        empty = [0] * 384

        def sweep(positions, row):
            return {
                role: {
                    "positions": positions if role == "assistant_reasoning" else 0,
                    "counts_by_source_expert": [row if role == "assistant_reasoning" else empty]
                    * 40,
                }
                for role in (
                    "assistant_reasoning",
                    "assistant_text",
                    "assistant_tool_call",
                    "non_generated",
                )
            }

        keep = root / "keep.json"
        keep.write_text(json.dumps({str(layer): ids for layer in range(40)}))
        for layer in range(40):
            (root / f"layer-{layer:02d}.json").write_text(
                json.dumps({"layer": layer, "coverage": {"pruned_counts_by_source_expert": first}})
            )
        generated = root / "summary.json"
        generated.write_text(
            json.dumps(
                {
                    "status": "complete",
                    "tokens": 7,
                    "routing": {
                        "version": 1,
                        "kept_experts": [ids] * 40,
                        "passes": [sweep(3, first), sweep(4, second), sweep(0, empty)],
                    },
                }
            )
        )
        archive = {
            "placement": {
                "packed_to_source_id": [ids] * 40,
                "owners": "P" * (40 * 192),
                "record_bytes_by_layer": [4_000_000] * 40,
            },
            "cells": {"C2K0": {"columns": 2, "rounds": 1, "counts": first[:192] * 40}},
        }
        # Fix the nominal map independently of either sample; the serving archive's map differs.
        owners = np.tile([0] * 6 + [1] * 6 + [2] * 180, 40)
        with patch.object(Oracle, "solve", return_value=SimpleNamespace(selected=owners)):
            report = compare(archive, root, keep, generated)
        first_pass, second_pass, empty_pass = report["assistant_generated"]["passes"]

        def assert_shares(actual, expected):
            self.assertEqual(set(actual), set("PHCR"))
            for side, fraction in zip("PHCR", (*expected, 0), strict=True):
                self.assertAlmostEqual(actual[side], fraction)

        for cell, first_share, cosine, overlap in (
            ("C1K0", (2 / 3, 1 / 3, 0), 2 / math.sqrt(40), 1 / 3),
            ("C2K0", (8 / 13, 5 / 13, 0), 5 / math.sqrt(178), 5 / 13),
        ):
            with self.subTest(cell=cell):
                a = first_pass["disjoint_by_cell"][cell]
                b = second_pass["disjoint_by_cell"][cell]
                assert_shares(a["share_on_final_map"], first_share)
                assert_shares(b["share_on_final_map"], (0, 1 / 2, 1 / 2))
                self.assertAlmostEqual(b["vs_first_pass"]["cosine"], cosine)
                self.assertAlmostEqual(b["vs_first_pass"]["mass_overlap"], overlap)
                self.assertIsNone(empty_pass["disjoint_by_cell"][cell])
        assert_shares(second_pass["prefix_c1k0_share_on_final_map"], (2 / 7, 3 / 7, 2 / 7))
