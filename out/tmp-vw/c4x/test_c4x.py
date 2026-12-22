"""CPU tests of the candidate-4 arms and collector. Run with the measurement venv's Python after
sourcing ../news-score/c3env.sh; the donor test reads one layer of the pack's IQ2_XS overlay."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import arms
import forward
import gguf
import merge
import numpy as np
import readout
import torch
from tools.reference.deepseek_v4_1_flash.measure_math import ExpertDecode

from tools.reference.deepseek_v4_1_flash import codecs


class Selection(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        kept = np.zeros((arms.LAYERS, arms.N), bool)
        kept[:, :200] = True
        size = np.where(np.arange(arms.LAYERS) % 2, 7_741_440.0, 9_123_840.0)
        self.pack = SimpleNamespace(kept=kept, bytes=size)
        self.value = rng.random(kept.shape)

    def test_swap_holds_the_byte_total_and_only_gains(self):
        free = self.pack.kept.copy()
        free[:, :100] = False
        out = arms.swap(self.pack, self.value, self.value, free, 0)
        self.assertGreater((out & ~self.pack.kept).sum(), 0)
        spent = ((out.sum(1) - self.pack.kept.sum(1)) * self.pack.bytes).sum()
        self.assertLessEqual(spent, 0)
        self.assertTrue(out[:, :100].all())
        self.assertGreater(self.value[out].sum(), self.value[self.pack.kept].sum())

    def test_swap_needs_both_halves(self):
        weak = np.zeros_like(self.value)
        out = arms.swap(self.pack, weak, self.value, self.pack.kept, 0)
        self.assertTrue((out == self.pack.kept).all())

    def test_decoder_layers_use_reply_rows_only(self):
        context, reply = np.zeros_like(self.value), np.zeros_like(self.value)
        context[:, 0], reply[:, 1] = 4, 1
        share = arms.served(context, reply)
        self.assertEqual((share[0, 0], share[0, 1]), (0.5, 0.5))
        self.assertEqual((share[39, 0], share[39, 1]), (0, 1))
        self.assertTrue(np.isnan(arms.served(context, np.zeros_like(reply))[39]).all())


class Donor(unittest.TestCase):
    def donors(self, variant):
        spec = arms.demotions(arms.Pack())
        donors = forward.Donors(spec["donors"], {"arm": {"donor": {"0:0": variant}}})
        return donors, donors.ids["xs"][0][-1]

    def test_overlay_record_decodes_like_the_independent_codec(self):
        donors, expert = self.donors("xs")
        planes = donors.layer(0, [(expert, 0)], torch.device("cpu"))[forward.donor_key(expert, 0)]
        path = donors.dirs["xs"] / "layer-00.gguf"
        tensors = {t.name: t for t in gguf.GGUFReader(path).tensors}
        decode = ExpertDecode(torch.device("cpu"))
        for projection, part in enumerate(forward.EXPERTS):
            raw, info = planes[projection]
            tensor = tensors[f"blk.0.{part}"]
            cols, rows, count = map(int, tensor.shape[:3])
            blocks = tensor.data.reshape(count, rows, -1)[donors.ids["xs"][0].index(expert)]
            expected = codecs.decode("IQ2_XS", blocks).reshape(rows, cols)
            actual = decode.gguf(raw, info)
            self.assertEqual(tuple(actual.shape), (1, rows, cols))
            np.testing.assert_array_equal(actual[0].float().numpy(), expected.astype(np.float32))

    def test_books_match_the_product_encoder(self):
        codec = forward.BookCodec(torch.device("cpu"))
        rng = np.random.default_rng(5)
        data = rng.integers(0, 256, (64, 256), np.uint8)
        data[:, 16:32] = 0  # A group of zeros with an arbitrary exponent word.
        scales = (120 - rng.integers(0, 4, (64, 16))).astype(np.uint8)
        scales[:, 1] = 7
        scales[:20, 2] = 113  # Groups below the range that their segment stores.
        scales[20:40, 3] = 90
        importance = rng.random(512).astype(np.float32) ** 4
        importance[64:96] = 1  # Equal weights, where ties are likely.
        packed = codec.product.encode(data, scales, importance)
        bits = np.unpackbits(packed[..., 9:], axis=-1, bitorder="little").reshape(-1, 32, 3)
        head = packed[..., 1:9].astype(int)
        code, book, exponent = codec.encode(
            torch.from_numpy(data), torch.from_numpy(scales), importance
        )
        np.testing.assert_array_equal(codec.words(code).numpy(), bits @ np.array([1, 2, 4]))
        np.testing.assert_array_equal(book.numpy(), (head & 63).ravel())
        stored = packed[..., :1].astype(int) - (head >> 6)
        np.testing.assert_array_equal(exponent.numpy().ravel(), stored.ravel())
        books = np.array(codec.format.BOOKS, float)
        expected = books[(head & 63).reshape(-1, 1), bits @ np.array([1, 2, 4])]
        expected = expected * 2.0 ** (stored.reshape(-1, 1) - 131)
        actual = codec.decode(code, book, exponent).float().numpy()
        np.testing.assert_array_equal(actual, expected.reshape(64, 512))

    def test_importance_matches_the_packer(self):
        found = {t.name: t.data for t in gguf.GGUFReader(forward.IMPORTANCE).tensors}
        importance = forward.ExpertImportance(3)
        keep = json.loads(forward.IMPORTANCE_KEEP.read_text())["kept_experts"]["3"]
        for projection, part in enumerate(forward.EXPERTS):
            sums, counts = (found[f"blk.3.{part}.{x}"] for x in ("in_sum2", "counts"))
            prior = 128 * sums.astype(float).sum(0) / counts.astype(float).sum()
            np.testing.assert_allclose(
                importance.columns(projection, keep[7]), sums[7] + prior, rtol=1e-6
            )
            absent = next(e for e in range(384) if e not in keep)
            np.testing.assert_allclose(importance.columns(projection, absent), prior, rtol=1e-6)

    def test_variants_select_planes(self):
        cpu = torch.device("cpu")
        for variant, planes in (("xs:down", {2}), ("xs:gate_up", {0, 1}), ("source:down", {2})):
            donors, expert = self.donors(variant)
            found = donors.layer(0, [(expert, 0)], cpu)[forward.donor_key(expert, 0)]
            self.assertEqual(set(found), planes)
        self.assertEqual(found[2], "source")
        with self.assertRaises(ValueError):
            self.donors("missing")

    def test_keys_are_negative_and_unique(self):
        keys = {forward.donor_key(e, d) for e in range(forward.N) for d in range(3)}
        self.assertEqual(len(keys), 3 * forward.N)
        self.assertLess(max(keys), 0)


class Collect(unittest.TestCase):
    def test_routes_split_by_row_class(self):
        with tempfile.TemporaryDirectory() as root:
            groups = [
                {"name": "g", "workload": "w", "prompt_length": 3, "replay": True},
            ]
            collector = forward.Collector(Path(root) / "c", groups)
            label = collector.generated("g", 0, 0, 3)
            self.assertEqual(label.tolist(), [False, False, True])
            ids = torch.arange(3 * forward.TOP_K) % forward.N
            flat, order = ids.sort(stable=True)
            offsets = torch.searchsorted(flat, torch.arange(forward.N + 1))
            routes = SimpleNamespace(
                x=ids, order=order, offsets=offsets, weights=torch.ones(len(ids))
            )
            collector.routes(5, "g", routes, label)
            counts = collector.counts[0, :, 5]
            self.assertEqual(counts.sum(1).tolist(), [2 * forward.TOP_K, forward.TOP_K])
            self.assertTrue(counts[1, 2 * forward.TOP_K : 3 * forward.TOP_K].all())
            collector.finish()
            saved = np.load(Path(root) / "c/routes.npz")
            self.assertEqual(json.loads(json.dumps(saved["workloads"].tolist())), ["w"])


class Merge(unittest.TestCase):
    def test_workloads_and_control_get_their_weight(self):
        def cell(expert, routes, square):
            counts = np.zeros(384)
            counts[expert] = routes
            sums = np.zeros((384, 2))
            sums[expert] = square
            return {"counts": counts, "gate_up": sums, "down": sums}

        total = {
            ("code", "context"): cell(0, 60_000, 60_000),
            ("code", "text"): cell(1, 15_000, 15_000),
            ("code", "control"): cell(2, 60, 600),
            ("news", "text"): cell(3, 6_000, 6_000),
            ("news", "first"): cell(4, 6, 1e9),
        }
        weights = {"code": 0.75, "news": 0.25}
        values, rows = merge.pool(total, 5, weights)
        share = values["counts"] / values["counts"].sum()
        np.testing.assert_allclose(share[:5], [0.35625, 0.35625, 0.0375, 0.25, 0])
        # The mean square of an expert does not depend on its weight.
        np.testing.assert_allclose(values["down"][2, 0] / values["counts"][2], 10)
        self.assertEqual(rows.sum(), 81_060)
        decoder, _ = merge.pool(total, 25, weights)
        self.assertEqual(decoder["counts"][0], 0)


class Verdict(unittest.TestCase):
    def run_rule(self, scores):
        """`scores`: arm -> (KL, prose probability)."""

        def row(arm):
            kl, visible = scores[arm]
            return {"kl_full": kl, "target": float(np.log1p(-visible)), "tc": -1.0, "eos": -2.0}

        rows = {w: {"g": [{a: row(a) for a in scores}]} for w in ("code", "start", "turn")}
        with contextlib.redirect_stdout(io.StringIO()) as out:
            readout.verdict(rows, list(scores), {"code": 1.0})
        return out.getvalue().split()[-1]

    def test_fewer_raises_win_within_the_margin(self):
        full, packed = {"full": (0, 0.1)}, {"packed": (0.05, 0.9)}
        close = {"book-1000": (0.031, 0.5), "book-2000": (0.030, 0.4)}
        self.assertEqual(self.run_rule(full | packed | close), "book-1000")
        clear = {"book-1000": (0.040, 0.5), "book-2000": (0.030, 0.4)}
        self.assertEqual(self.run_rule(full | packed | clear), "book-2000")
        prose = {"book-1000": (0.040, 0.5), "book-2000": (0.030, 0.95)}
        self.assertEqual(self.run_rule(full | packed | prose), "book-1000")


if __name__ == "__main__":
    unittest.main()
