"""CPU tests of the candidate-4 arms and collector. Run with the measurement venv's Python after
sourcing ../news-score/c3env.sh; the donor test reads one layer of the pack's IQ2_XS overlay."""

import contextlib
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import arms
import forward
import gguf
import merge
import numpy as np
import readout
import torch
import vq4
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


class Price(unittest.TestCase):
    def test_recovers_the_price_of_a_removal(self):
        pack = arms.Pack()
        shares = arms.v4_shares()
        spec = {"arms": {
            f"book-{n}": {"donor": dict.fromkeys(arms.names(r | low), "mxb3"), "drop": arms.names(d)}
            for n in (1000, 2000, 4000)
            for r, low, d in [arms.mix(pack, shares, {"code": 1.0}, n)]
        }}  # fmt: skip
        costs = arms.arm_costs(pack, shares["code"], spec)
        kl = {a: 0.4 * e + 0.32 * m for a, (e, m) in costs.items()}
        self.assertAlmostEqual(arms.removal_price(costs, kl)[0], 0.8, places=6)
        rng = np.random.default_rng(1)
        rows = {"code": {
            str(g): [{a: {"kl_full": v + rng.normal(0, 0.004)} for a, v in kl.items()} for _ in range(9)]
            for g in range(5)
        }}  # fmt: skip
        out = io.StringIO()
        scores = mock.patch.object(readout, "load", return_value=(rows, []))
        with scores, contextlib.redirect_stdout(out):
            arms.price(pack, shares, spec, [])
        low, high = map(float, re.search(r"range (\S+) to (\S+) over", out.getvalue()).groups())
        self.assertLess(low, high)


class Reencode(unittest.TestCase):
    def test_a_listed_pack_becomes_one_arm(self):
        pack, shares = arms.Pack(), arms.v4_shares()
        with contextlib.redirect_stdout(io.StringIO()):
            plan = arms.final(pack, shares, {"code": 1.0}, 0.8, 1.0)
        self.assertEqual(json.loads(arms.list_text(plan)), plan)
        with tempfile.TemporaryDirectory() as name:
            entries = []
            for codec in ("iq1_m", "iq2_xxs", "iq2_xs"):
                ids = [[] for _ in range(40)]
                for record, (gate, _) in plan["codecs"].items():
                    if gate == codec:
                        layer, expert = map(int, record.split(":"))
                        ids[layer].append(expert)
                (Path(name) / codec).mkdir()
                (Path(name) / codec / "ids.json").write_text(json.dumps(ids))
                entries.append(f"{codec}={name}/{codec}")
            arm = arms.listed(pack, plan, entries)["arms"]["final"]
            with self.assertRaises(ValueError):
                arms.listed(pack, plan, entries[:2])
        kept = (set(arms.names(pack.kept)) | set(arm["add"])) - set(arm["drop"])
        self.assertEqual(kept, set(plan["codecs"]) | set(plan["mxfp4"]))
        self.assertEqual(set(arm["donor"]), set(plan["codecs"]))

    def test_a_listed_pack_may_mix_codecs(self):
        pack, plan = (
            arms.Pack(),
            {"mxfp4": [], "codecs": {"5:3": ["iq2_xs", "mxb3"], "5:4": ["iq1_m", "iq2_xs"]}},
        )
        with tempfile.TemporaryDirectory() as name:
            entries = []
            for codec, experts in {"iq1_m": [4], "iq2_xs": [3, 4]}.items():
                (Path(name) / codec).mkdir()
                ids = [experts if layer == 5 else [] for layer in range(40)]
                (Path(name) / codec / "ids.json").write_text(json.dumps(ids))
                entries.append(f"{codec}={name}/{codec}")
            spec = arms.listed(pack, plan, entries)
            donors = forward.Donors(spec["donors"], spec["arms"])
        self.assertEqual(
            spec["arms"]["final"]["donor"], {"5:3": "iq2_xs+mxb3", "5:4": "iq1_m+iq2_xs"}
        )
        self.assertEqual(donors.variants, ["iq1_m+iq2_xs", "iq2_xs+mxb3"])

    def test_a_mixed_donor_takes_each_plane_from_its_own_encoding(self):
        rows = {0: 2304, 1: 2304, 2: 5120}
        with tempfile.TemporaryDirectory() as name:
            entries = {}
            for codec, value in {"IQ1_M": 1, "IQ2_XS": 2}.items():
                path = Path(name) / codec
                path.mkdir()
                (path / "ids.json").write_text(json.dumps([[7]]))
                writer, kind = (
                    gguf.GGUFWriter(path / "layer-00.gguf", "test"),
                    gguf.GGMLQuantizationType[codec],
                )
                for projection, part in enumerate(forward.EXPERTS):
                    columns = 2304 if projection == 2 else 5120
                    size = columns // 256 * gguf.GGML_QUANT_SIZES[kind][1]
                    data = np.full((1, rows[projection], size), value, np.uint8)
                    writer.add_tensor(f"blk.0.{part}", data, raw_dtype=kind)
                writer.write_header_to_file()
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
                writer.close()
                entries[codec] = {"dir": str(path), "ids": str(path / "ids.json")}
            donors = forward.Donors(
                entries, {"a": {"donor": {"0:7": "IQ1_M+IQ2_XS", "0:8": "source+mxb3"}}}
            )
            found = donors.layer(0, [(7, 0), (8, 1)], torch.device("cpu"))
        planes = found[forward.donor_key(7, 0)]
        self.assertEqual([(int(raw[0, 0]), info.type_name) for raw, info in planes.values()],
                         [(1, "IQ1_M"), (1, "IQ1_M"), (2, "IQ2_XS")])  # fmt: skip
        self.assertEqual(found[forward.donor_key(8, 1)], {0: "source", 1: "source", 2: "mxb3"})

    def test_a_vq4b6_donor_keeps_the_planes_that_it_lacks(self):
        rng, books = np.random.default_rng(3), vq4.encoder().BOOKS
        segments = {"gate": (2304, 20), "up": (2304, 20), "down": (5120, 9)}
        data = {m: rng.integers(0, 256, (*n, 57), np.uint8) for m, n in segments.items()}
        with tempfile.TemporaryDirectory() as name:
            np.savez(Path(name) / vq4.name(0, 7), **data, books=books)
            np.savez(Path(name) / vq4.name(0, 8), down=data["down"], books=books)
            arm = {"donor": {"0:7": "vq", "0:8": "vq:down"}}
            donors = forward.Donors({"vq": {"dir": name}}, {"a": arm})
            wanted = [(e, donors.variants.index(v)) for e, v in ((7, "vq"), (8, "vq:down"))]
            found = donors.layer(0, wanted, torch.device("cpu"))
            both, down = (found[forward.donor_key(*key)] for key in wanted)
            bad = forward.Donors({"vq": {"dir": name}}, {"a": {"donor": {"0:8": "vq"}}})
            with self.assertRaises(ValueError):
                bad.layer(0, [(8, 0)], torch.device("cpu"))
        self.assertEqual((sorted(both), sorted(down)), ([0, 1, 2], [2]))
        row, column = 11, 2 * 256 + 3 * 32 + 5 * 4 + 2  # A weight that a twin complements.
        segment = data["up"][row, 2].tolist()
        code = int.from_bytes(segment[9 + 18 : 9 + 24], "little") >> 30 & 63
        descriptor = segment[4]
        value = int(books[descriptor & 31, code & 31, 2])
        if (code >> 5) ^ (descriptor >> 5 & 1):
            value = -1 - value
        expected = (
            value
            * (5 + (descriptor >> 6))
            * (1 + segment[0] % 8 / 8)
            * 2.0 ** (segment[0] // 8 - 32)
        )
        plane = both[1]
        self.assertEqual(float(vq4.decode(plane.segments, plane.books)[row, column]), expected)
        self.assertEqual(tuple(both[2].weights().shape), (5120, 2304))

    def test_a_factor_changes_only_the_down_weights_of_its_arm(self):
        spec = {
            "one": {"donor": {}, "down_scale": {"0:3": 1.0, "0:4": 1.0}},
            "longer": {"donor": {"0:4": "vq"}, "down_scale": {"0:3": 1.1, "0:4": 1.1}},
            "donor": {"donor": {"0:4": "vq"}},
        }
        other = {
            p: torch.full((6, 5) if p < 2 else (5, 6), 3.0 + p, dtype=torch.bfloat16)
            for p in range(3)
        }
        donors = SimpleNamespace(
            variants=["vq"],
            layer=lambda _layer, wanted, _device: {
                forward.donor_key(*key): {p: (x, None) for p, x in other.items()} for key in wanted
            },
        )
        rng = torch.Generator().manual_seed(1)
        stored = [
            torch.randn((8, 6, 5) if p < 2 else (8, 5, 6), generator=rng).to(torch.bfloat16)
            for p in range(3)
        ]

        class Bank:
            def __init__(self, *_):
                self.seals, self.device = SimpleNamespace(add=lambda *_: None), torch.device("cpu")
                self.added = torch.empty(0, dtype=torch.long)

            def promoted_expert(self, projection, slots):
                return stored[projection][slots].transpose(1, 2)

        slots = torch.tensor([4, 2, 3])
        c3fwd = forward.c3fwd
        names = (
            "LW",
            "ArmBlock",
            "Recorder",
            "PackedWeights",
            "parse_arm",
            "added_at",
            "window",
            "local_ffn",
        )
        with contextlib.ExitStack() as stack:
            for name in names:
                stack.enter_context(mock.patch.object(c3fwd, name, getattr(c3fwd, name)))
            c3fwd.LW = Bank
            forward.install(spec, donors, None)
            bank, seen = c3fwd.LW(None, None, 0, torch.device("cpu"), None), {}
            for name in spec:
                bank.added = torch.tensor(
                    c3fwd.added_at(c3fwd.parse_arm(name), 0), dtype=torch.long
                )
                seen[name] = [bank.promoted_expert(p, slots) for p in range(3)]
        plain = [x[slots].transpose(1, 2) for x in stored]
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(seen["one"], plain, strict=True)))
        for p in range(3):
            self.assertTrue(
                torch.equal(seen["longer"][p][1], plain[p][1])
            )  # Expert 2 has no factor.
            self.assertTrue(torch.equal(seen["donor"][p][0], other[p].T))
        for p in (0, 1):
            self.assertTrue(torch.equal(seen["longer"][p][2], plain[p][2]))
            self.assertTrue(torch.equal(seen["longer"][p][0], other[p].T))
        exact = lambda x: (x.double() * 1.1).float().to(torch.bfloat16)  # noqa: E731
        self.assertTrue(torch.equal(seen["longer"][2][2], exact(plain[2][2])))
        self.assertTrue(torch.equal(seen["longer"][2][0], exact(other[2].T)))

    def test_arms_share_expert_weights_only_with_equal_factors(self):
        spec = {
            "a": {"donor": {"3:5": "y"}},
            "b": {"donor": {"3:5": "y"}, "down_scale": {"3:5": 1.1}},
            "c": {"donor": {"3:5": "y"}, "down_scale": {"3:5": 1.2}},
            "d": {"down_scale": {"3:5": 1.1}},
            "e": {"down_scale": {"3:5": 1.0}},
            "f": {"down_scale": {"3:5": 1.1}},
        }
        table, chosen = forward.overrides(spec, ["x", "y"])
        self.assertEqual(chosen["a"], ((3, 5, 1),))
        self.assertEqual(chosen["d"], chosen["f"])
        self.assertEqual(len(set(chosen.values())), 5)
        for name, rows in chosen.items():
            entry = table[rows[0][2]]
            self.assertEqual(entry.variant, 1 if name in "abc" else None)
            self.assertEqual(entry.down_scale, spec[name].get("down_scale", {}).get("3:5"))
        many = {f"{y}:{e}": 1 + (y + e) / 1000 for y in range(6) for e in range(20)}
        table, _ = forward.overrides({"g": {"down_scale": many}}, [])
        first = dict.fromkeys(many[record] for record in sorted(many))
        self.assertEqual([entry.down_scale for entry in table], list(first))
        for expert, index in ((0, 0), (383, 0), (0, 1), (383, 5000)):
            self.assertEqual(forward.key_parts(forward.donor_key(expert, index)), (expert, index))
        for bad in ({"0:1": 2.5}, {"0:1": float("nan")}):
            with self.assertRaises(ValueError):
                forward.overrides({"a": {"down_scale": bad}}, [])
        with self.assertRaises(ValueError):
            forward.overrides({"a": {"down_scale": {"0:1": 1.1}, "drop": ["0:1"]}}, [])
        kept = [{1, 2}]
        forward.check_scaled({"a": {"down_scale": {"0:1": 1.1, "0:7": 1.1}, "add": ["0:7"]}}, kept)
        with self.assertRaises(ValueError):
            forward.check_scaled({"a": {"down_scale": {"0:7": 1.1}}}, kept)

    def test_an_earlier_list_changes_only_for_a_gain(self):
        pack = arms.Pack()
        before = {"mxfp4": [], "codecs": {"0:1": ["iq1_m", "mxb3"], "0:2": ["iq2_xs", "iq2_xs"]}}
        after = {"mxfp4": [], "codecs": {"0:1": ["iq1_m", "iq2_xs"], "0:3": ["mxb3", "mxb3"]}}
        self.assertEqual(arms.changed_planes(pack, before, after), (3, 4))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(arms.common_planes(pack, before, after), {"0:1": ["iq1_m", None]})

    def test_whole_layers_only(self):
        pack = arms.Pack()
        shares = arms.v4_shares()
        ids = [[] for _ in range(40)]
        compressed = pack.kept & ~pack.native
        ids[5] = np.flatnonzero(compressed[5]).tolist()
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "ids.json"
            path.write_text(json.dumps(ids))
            with contextlib.redirect_stdout(io.StringIO()):
                spec = arms.reencode(pack, shares, {"code": 1.0}, f"new={name}", True)
            self.assertEqual(set(spec["arms"]["reencoded"]["donor"]), {f"5:{e}" for e in ids[5]})
            mixed = spec["arms"]["book-1000-reencoded"]
            self.assertFalse(set(mixed["donor"]) & set(mixed["drop"]))
            self.assertEqual(set(mixed["donor"].values()), {"new", "mxb3"})
            forward.Donors(spec["donors"], spec["arms"])
            path.write_text(
                json.dumps([[], *[[] for _ in range(4)], ids[5][1:], *[[] for _ in range(34)]])
            )
            with self.assertRaises(ValueError):
                arms.reencode(pack, shares, {"code": 1.0}, f"new={name}", True)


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
        apart = total | {("code", "start"): cell(5, 6, 60)}
        share = merge.pool(apart, 5, weights)[0]["counts"]
        np.testing.assert_allclose((share / share.sum())[[2, 5]], [0.0225, 0.015])
        decoder, _ = merge.pool(total, 25, weights)
        self.assertEqual(decoder["counts"][0], 0)


class Core(unittest.TestCase):
    def test_rules_for_the_experts_of_cal1(self):
        pack, shares = arms.Pack(), arms.v4_shares()
        core = set(arms.names(pack.core))
        self.assertEqual(pack.core.sum(1).tolist(), [192] * 40)
        for rule in ("free", "kept", "default", "frozen"):
            with contextlib.redirect_stdout(io.StringIO()):
                plan = arms.final(pack, shares, {"code": 1.0}, 0.8, 1.0, rule)
            if rule != "free":
                self.assertLessEqual(core, set(plan["codecs"]) | set(plan["mxfp4"]))
            protected = set(arms.names(pack.native)) - set(plan["mxfp4"])
            self.assertEqual({tuple(plan["codecs"][r]) for r in protected}, {("mxb3", "mxb3")})
            self.assertEqual(len(protected), 171)
            changed = [pair for r, pair in plan["codecs"].items()
                       if r in core - protected and tuple(pair) != pack.pairs[int(r.split(":")[0])]]  # fmt: skip
            if rule == "default":
                self.assertTrue(all("mxb3" in pair for pair in changed))
            self.assertEqual(bool(changed), rule != "frozen")


class Ladder(unittest.TestCase):
    def test_a_dearer_removal_keeps_more_experts(self):
        pack, shares = arms.Pack(), arms.v4_shares()
        with tempfile.TemporaryDirectory() as name, contextlib.redirect_stdout(io.StringIO()):
            with mock.patch.object(arms, "PRICES", (0.8, 1.6)):
                arms.ladder(pack, shares, {"code": 1.0}, 1.0, "free", Path(name), shares["code"][0])
            few, many = (
                json.loads((Path(name) / f"price-{x}.json").read_text()) for x in ("0.80", "1.60")
            )
        self.assertLess(len(few["codecs"]), len(many["codecs"]))


class Inputs(unittest.TestCase):
    def collection(self, root, reply_rows):
        """A collection of one sweep, with one planned task of coding and the given rows of it done."""
        kinds, planned = ("reasoning", "context"), {"reasoning": 2000, "context": 100}
        (root / "panel/corpus").mkdir(parents=True)
        classes = [f"code/{k}/{h}" for k in kinds for h in "AB"]
        labels = [np.full(planned[k], i) for i, k in enumerate(k for k in kinds for _ in "AB")]
        np.concatenate([*labels, [255] * 5]).astype(np.uint8).tofile(root / "panel/corpus/labels")
        plan = {"classes": classes, "sessions": [{"labels": "labels"}]}
        (root / "panel/corpus/manifest.json").write_text(json.dumps(plan))
        sweep = root / "collection/sweep-00"
        sweep.mkdir(parents=True)
        counts = np.zeros((4, 384), np.int64)
        counts[:, :6] = [[reply_rows], [reply_rows], [100], [100]]
        for layer in range(40):
            np.savez(
                sweep / f"layer-{layer:02d}.npz", classes=classes, mass=counts / 2, counts=counts
            )
        return root / "collection"

    def test_only_a_complete_collection_replaces_the_v4_routes(self):
        for rows, replaced in ((1999, False), (2000, True)):
            with tempfile.TemporaryDirectory() as name:
                shares = arms.all_shares([self.collection(Path(name), rows)], 0)
            same = np.array_equal(shares["code"], arms.v4_shares()["code"])
            self.assertEqual(same, not replaced)

    def test_a_missing_workload_must_be_named_and_a_list_makes_itself_again(self):
        def run(*words):
            quiet = contextlib.redirect_stdout(io.StringIO())
            with quiet, mock.patch("sys.argv", ["arms.py", *map(str, words)]):
                arms.main()

        with tempfile.TemporaryDirectory() as name:
            first, again = Path(name) / "a.json", Path(name) / "b.json"
            words = ["final", first, "--drop-error", 1.6, "--weights", '{"code": 0.6, "news": 0.15}',
                     "--speed-loss", 0.08, "--no-worse", "30-39"]  # fmt: skip
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run(*words)
            run(*words, "--without", "news")
            run("final", again, "--as", first)
            self.assertEqual(first.read_text(), again.read_text())
            pack, plan = arms.Pack(), json.loads(first.read_text())
        self.assertFalse(arms.worse(pack, plan)[:, 30:].any())
        self.assertTrue(arms.worse(pack, plan)[:, :30].any())

    def test_the_plane_factor_is_recovered(self):
        pack, shares, weights = arms.Pack(), arms.v4_shares(), {"code": 1.0}
        specs = [arms.mixes(pack, shares, weights), arms.planes(pack, shares, weights)]
        costs = arms.plane_costs(
            pack, shares["code"], {k: v for s in specs for k, v in s["arms"].items()}
        )
        for true, wanted in ((1.0, 1.0), (1.4, 1.4)):
            rng, folders = np.random.default_rng(1), []
            with tempfile.TemporaryDirectory() as name:
                noise = rng.normal(0, 0.004, (6, 20))
                for at, spec in enumerate(specs):
                    keys = [[f"g{g}|{i}" for i in range(20)] for g in range(6)]
                    head = {}
                    for g, group in enumerate(keys):
                        for i, key in enumerate(group):
                            head[key] = {
                                a: {"kl_full": 0.01 + true * costs[a][0] + costs[a][1] + costs[a][2] + noise[g, i]
                                    + rng.normal(0, 1e-4) * (a != "packed")}
                                for a in ("packed", *spec["arms"])
                            }  # fmt: skip
                    folders.append(Path(name) / str(at))
                    folders[-1].mkdir()
                    panel = {f"code-{g}": group for g, group in enumerate(keys)}
                    saved = {"arms": ["packed", *spec["arms"]], "head": head, "panel_probes": panel}
                    (folders[-1] / "scores.json").write_text(json.dumps(saved))
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    arms.plane_factor(pack, shares, specs, folders)
            self.assertAlmostEqual(float(out.getvalue().split("rule:")[1]), wanted, delta=0.05)
        self.assertEqual(arms.plane_rule(1.4, 0.9, 2.0, 1.5, 0.1), 1.0)
        self.assertEqual(arms.plane_rule(1.4, 1.1, 2.0, 0.9, 0.1), 1.0)
        self.assertEqual(arms.plane_rule(3.0, 1.1, 5.0, 2.0, 0.1), 2.0)

    def test_an_arm_of_worse_codecs_uses_the_finished_layers(self):
        pack = arms.Pack()
        # Layer 10 has iq2_xxs in both, layer 17 iq2_xs and iq1_m.
        experts = {
            layer: np.flatnonzero(pack.kept[layer] & ~pack.native[layer])[:2].tolist()
            for layer in (10, 17)
        }
        codecs = {r: list(pack.pairs[layer]) for layer in range(40) for r in
                  (f"{layer}:{e}" for e in np.flatnonzero(pack.kept[layer] & ~pack.native[layer]))}  # fmt: skip
        codecs |= {
            f"{layer}:{e}": ["iq1_m", "iq1_m"] for layer, ids in experts.items() for e in ids
        }
        plan = {"mxfp4": [], "codecs": codecs}
        groups = arms.worse_groups(pack, plan)
        self.assertEqual(groups["iq1_m", "iq1_m"][10], experts[10])
        self.assertEqual(groups["iq1_m", "keep"][17], experts[17])
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "iq1_m_keep"
            path.mkdir()
            (path / "ids.json").write_text(json.dumps(groups["iq1_m", "keep"]))
            with contextlib.redirect_stdout(io.StringIO()):
                spec = arms.downgrades(pack, plan, Path(name), arms.v4_shares())
            forward.Donors(spec["donors"], spec["arms"])
        wanted = {f"17:{e}": "iq1_m_keep:gate_up" for e in experts[17]}
        self.assertEqual(spec["arms"], {"worse": {"donor": wanted}})

    def test_the_share_of_worse_codecs_is_limited(self):
        pack, shares = arms.Pack(), arms.v4_shares()
        with contextlib.redirect_stdout(io.StringIO()):
            free, held = (
                arms.final(pack, shares, {"code": 1.0}, 1.6, 1.0, worse_limit=x)
                for x in (None, 0.05)
            )
        self.assertGreater(arms.worse_share(pack, free, shares["code"])[1], 0.05)
        self.assertLessEqual(arms.worse_share(pack, held, shares["code"])[1], 0.05)


class Cover(unittest.TestCase):
    def test_a_speed_limit_holds(self):
        pack, shares, weights = arms.Pack(), arms.v4_shares(), {"code": 0.6, "dec": 0.15}
        reads = arms.traffic(weights)
        with contextlib.redirect_stdout(io.StringIO()):
            free = arms.final(pack, shares, weights, 1.6, 1.0, "free", reads)
            held = arms.final(pack, shares, weights, 1.6, 1.0, "free", reads, 0.05)
        self.assertLess(min(arms.speed(pack, free, reads)), -0.05)
        self.assertGreaterEqual(min(arms.speed(pack, held, reads)), -0.05)

    def test_a_round_of_equal_experts(self):
        # Uniform routing over equal records, all on the R9700s, which share the reads evenly.
        plan = {
            "mxfp4": [],
            "codecs": {f"{x}:{e}": ("mxb3",) * 2 for x in range(40) for e in range(384)},
        }
        cost = arms.COST | {"primary_bytes": 0, "rounds": {"5": 1.0}}
        with mock.patch.dict(arms.COST, cost, clear=True):
            (found,) = arms.round_times(arms.Pack(), plan, np.full((40, 384), 1 / 384))
        reads = 384 * (1 - (1 - 6 / 384) ** 5)
        layer = reads * (17.467 + 8.733) / 2 + 30 + 5 * 1.85 + 2 * 2.5
        self.assertAlmostEqual(found, 40 * layer, places=6)

    def test_levels_of_a_list_and_an_arm(self):
        pack = arms.Pack()
        kept = arms.names(pack.kept & ~pack.native)
        level = arms.precision(pack, {"donor": {kept[0]: "mxb3"}, "drop": [kept[1]]})
        at = [level[tuple(map(int, r.split(":")))] for r in kept[:3]]
        self.assertEqual(at, [2, 0, 1])
        self.assertTrue((level[pack.native] == 2).all() and (level[~pack.kept] == 0).all())
        plan = {"mxfp4": ["0:1"], "codecs": {"0:2": ["mxb3", "mxb3"], "0:3": ["mxb3", "iq1_m"]}}
        self.assertEqual(arms.precision(pack, plan)[0, :5].tolist(), [0, 2, 2, 1, 0])


class Boost(unittest.TestCase):
    def test_control_and_starts_get_their_share(self):
        def collection(kind, expert, routes):
            mass = np.zeros(384)
            mass[expert] = routes
            return f"code/{kind}/{{}}", mass

        cells = [
            collection("text", 1, 60_000),
            collection("control", 2, 60),
            collection("start", 3, 6),
        ]
        with tempfile.TemporaryDirectory() as name:
            sweep = Path(name) / "sweep-00"
            sweep.mkdir()
            for layer in range(40):
                np.savez(
                    sweep / f"layer-{layer:02d}.npz",
                    classes=[c.format(h) for h in "AB" for c, _ in cells],
                    mass=[m for _ in "AB" for _, m in cells],
                    counts=[m.astype(np.int64) for _ in "AB" for _, m in cells],
                )
            for share in arms.new_shares([Path(name)])["code"]:
                np.testing.assert_allclose(share.sum(1), 1)
                np.testing.assert_allclose(share[[5, 25]][:, [2, 3]], [[0.03, 0.02]] * 2)
            for share in arms.new_shares([Path(name)], 0)["code"]:
                self.assertLess(share[5, 2], 0.002)


class Combine(unittest.TestCase):
    def test_workloads_without_a_weight_have_no_say(self):
        code, work = np.full((40, 384), 1 / 384), np.zeros((40, 384))
        shares = {"code": [code, code], "work": [work, work]}
        np.testing.assert_allclose(arms.combine(shares, {"code": 0.5}, np.minimum), code)


BASE = {"full": (0, 0.1, 0), "packed": (0.05, 0.9, 0)}


class Verdict(unittest.TestCase):
    """Five groups a workload; `spread` moves an arm's KL up and down between them."""

    def run_rule(self, scores, weights=None, missing=()):
        def row(arm, group):
            kl, visible, spread = scores[arm]
            kl += spread * (group - 2)
            return {"kl_full": kl, "target": float(np.log1p(-visible)), "tc": -1.0, "eos": -2.0}

        weights = weights or {"code": 0.7, "news": 0.3}
        rows = {
            w: {str(g): [{a: row(a, g) for a in scores}] for g in range(5)}
            for w in ("code", "news", "start", "turn")
            if w not in missing
        }
        with contextlib.redirect_stdout(io.StringIO()) as out:
            readout.verdict(rows, list(scores), weights)
        return out.getvalue().splitlines()[-1]

    def test_choice(self):
        for one, two, expected in (
            ((0.031, 0.5, 0), (0.030, 0.4, 0), "book-1000"),  # Within the margin.
            ((0.040, 0.5, 0), (0.030, 0.4, 0), "book-2000"),  # Clearly better.
            ((0.040, 0.5, 0.02), (0.030, 0.4, 0), "book-1000"),  # The interval contains zero.
            ((0.040, 0.5, 0), (0.030, 0.95, 0), "book-1000"),  # More prose at turn starts.
            ((0.060, 0.5, 0), (0.070, 0.4, 0), "packed"),
            ((0.049, 0.9, 0.02), (0.060, 0.9, 0), "packed"),  # Lower, but not clearly.
        ):
            with self.subTest(expected=expected, one=one, two=two):
                line = self.run_rule(BASE | {"book-1000": one, "book-2000": two})
                self.assertEqual(line, f"verdict (complete): {expected}")

    def test_coding_is_a_hard_limit(self):
        weights = {"code": 0.1, "news": 0.9}
        arms_ = BASE | {"book-1000": (0.03, 0.5, 0)}
        rows = {
            w: {str(g): [{a: {"kl_full": v[0], "target": float(np.log1p(-v[1])), "tc": 0, "eos": 0}
                          for a, v in arms_.items()}] for g in range(5)}
            for w in ("news", "start", "turn")
        }  # fmt: skip
        rows["code"] = {
            str(g): [
                {
                    "full": {"kl_full": 0},
                    "packed": {"kl_full": 0.05},
                    "book-1000": {"kl_full": 0.051},
                }
            ]
            for g in range(5)
        }
        with contextlib.redirect_stdout(io.StringIO()) as out:
            readout.verdict(rows, list(arms_), weights)
        self.assertEqual(out.getvalue().splitlines()[-1], "verdict (complete): packed")

    def test_an_arm_that_a_part_left_out_is_not_judged(self):
        def cell(kl):
            return {"kl_full": kl, "target": float(np.log1p(-0.5)), "tc": 0, "eos": 0}

        scores = {
            "full": cell(0),
            "packed": cell(0.05),
            "book-0": cell(0.01),
            "book-1000": cell(0.03),
        }
        rows = {w: {str(g): [scores] for g in range(5)} for w in ("code", "start", "turn")}
        less = {k: v for k, v in scores.items() if k != "book-0"}
        rows["news"] = {str(g): [less] for g in range(5)}
        with contextlib.redirect_stdout(io.StringIO()) as out:
            readout.verdict(rows, list(scores), {"code": 0.7, "news": 0.3})
        self.assertEqual(out.getvalue().splitlines()[-1], "verdict (complete): book-1000")

    def test_few_groups_resample_blocks(self):
        noisy = {"dec": {"a": [{"x": (i // 32) % 2} for i in range(256)]}}
        mean, sample = readout.draws(noisy, "dec", lambda r: r["x"])
        self.assertEqual(mean, 0.5)
        self.assertGreater(sample.std(), 0.1)  # Eight blocks, not 256 independent rows.

    def test_a_noisy_small_arm_does_not_hide_a_clear_one(self):
        books = {"book-0": (0.045, 0.9, 0.03), "book-2000": (0.030, 0.4, 0)}
        self.assertEqual(self.run_rule(BASE | books), "verdict (complete): book-2000")

    def test_missing_news_is_provisional(self):
        line = self.run_rule(BASE | {"book-1000": (0.03, 0.5, 0)}, missing=("news",))
        self.assertEqual(line, "verdict (provisional, without news): book-1000")


if __name__ == "__main__":
    unittest.main()
