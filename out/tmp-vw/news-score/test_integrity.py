"""CPU tests of integrity.py with injected bit flips. Source c3env.sh and run with the measurement venv's Python.

`Model` runs real source weights for a few layers over random tokens, about a minute for each run.
"""

import contextlib
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "c4x"))

import forward  # noqa: E402
import integrity  # noqa: E402
import massive  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

c3fwd = forward.c3fwd
ref = c3fwd.ref
CPU = torch.device("cpu")
LAYERS = (2, 3)  # A source of compressed rows and a reader.


def flip(tensor, index, bit):
    """Flip one bit of a tensor's bytes in place."""
    raw = tensor.contiguous().flatten().view(torch.uint8) if tensor.is_contiguous() else None
    assert raw is not None and raw.data_ptr() == tensor.data_ptr()
    raw[index] ^= 1 << bit


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


class Sums(unittest.TestCase):
    def test_every_flipped_bit_changes_the_sum(self):
        for dtype, shape in (
            (torch.bfloat16, (3, 4, 8)),
            (torch.uint8, (5, 7)),
            (torch.float32, (6, 2)),
        ):
            data = torch.randint(0, 100, shape).to(dtype)
            want = int(integrity.total(data))
            for index in range(data.nbytes):
                for bit in range(8):
                    flip(data, index, bit)
                    self.assertNotEqual(int(integrity.total(data)), want)
                    flip(data, index, bit)
            self.assertEqual(int(integrity.total(data)), want)

    def test_views_and_layouts_have_the_sum_of_their_values(self):
        data = torch.randint(0, 256, (9, 24), dtype=torch.uint8)
        for view in (data[1:, 3:], data[:, ::2], data.T, data[1, 1:20]):
            self.assertEqual(int(integrity.total(view)), int(integrity.total(view.clone())))

    def test_rows_and_the_whole_agree(self):
        rows = (torch.randn(50, 4, 16) * 1e30).bfloat16()
        sums = integrity.row_totals(rows)
        self.assertEqual(int(sums.sum()), int(integrity.total(rows)))
        # The card adds in Torch, the host in NumPy.
        self.assertTrue(torch.equal(sums, rows.flatten(1).view(torch.int64).sum(1)))


class Copies(unittest.TestCase):
    """The first copies of a run arrive with one flipped bit."""

    def setUp(self):
        self.move, self.faults = integrity.MOVE, 0
        for name, value in (("MOVE", self.bad_move), ("is_upload", lambda *_: True)):
            patch = mock.patch.object(integrity, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(setattr, torch.Tensor, "to", torch.Tensor.to)
        self.data = torch.randn(64, 4, 512).bfloat16()
        self.out = io.StringIO()

    def bad_move(self, tensor, *args, **options):
        self.assertFalse(options)
        copy = self.move(tensor, *args).clone()
        if self.faults:
            self.faults -= 1
            flip(copy, random.randrange(copy.nbytes), random.randrange(8))
        return copy

    def test_a_large_copy_is_repeated_once(self):
        integrity.check_large_copies()
        for self.faults, lines in ((0, 0), (1, 1)):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertTrue(torch.equal(self.data.to(CPU, non_blocking=True), self.data))
            self.assertEqual(out.getvalue().count("INTEGRITY copy"), lines)
        self.faults = 2
        with quiet(), self.assertRaises(integrity.IntegrityError):
            self.data.to(CPU)

    def test_rows_to_the_card(self):
        store = integrity.Store()
        store.seal("X", self.data)
        self.faults = 1
        with contextlib.redirect_stdout(self.out):
            got = store.load("X", self.data, slice(8, 40), CPU)
        self.assertTrue(torch.equal(got, self.data[8:40]))
        self.assertIn("INTEGRITY copy: 1 rows of X", self.out.getvalue())
        self.faults = 2
        with quiet(), self.assertRaisesRegex(integrity.IntegrityError, "arrived wrong twice"):
            store.load("X", self.data, slice(8, 40), CPU)

    def test_a_flip_in_host_memory(self):
        store = integrity.Store()
        store.seal("X", self.data)
        flip(self.data, 9 * 4096 + 5, 3)
        self.assertEqual(len(store.load("X", self.data, slice(0, 9), CPU)), 9)
        with contextlib.redirect_stdout(self.out), self.assertRaises(integrity.IntegrityError):
            store.load("X", self.data, [1, 9], CPU)
        self.assertIn(
            "INTEGRITY memory: in host memory, 1 rows of X, the first at 1", self.out.getvalue()
        )

    def test_rows_from_the_card(self):
        store, rows = integrity.Store(), torch.zeros_like(self.data)
        store.seal("X", rows)
        cpu, faults = torch.Tensor.cpu, [1]

        def bad(tensor):
            copy = cpu(tensor).clone()
            if copy.dtype == torch.bfloat16 and faults[0]:
                faults[0] -= 1
                flip(copy, 77, 6)
            return copy

        with mock.patch.object(torch.Tensor, "cpu", bad), contextlib.redirect_stdout(self.out):
            store.save("X", rows, slice(0, 64), self.data)
            self.assertTrue(torch.equal(rows, self.data))
            self.assertEqual(self.out.getvalue().count("INTEGRITY copy: 1 rows of X"), 1)
            faults[0] = 2
            with self.assertRaises(integrity.IntegrityError):
                store.save("X", rows, slice(0, 64), self.data)


class Range(unittest.TestCase):
    def test_limits_hold_the_recorded_peaks_with_room(self):
        self.assertEqual(len(integrity.LIMITS), ref.N_LAYERS)
        for largest, limit in zip(integrity.LARGEST, integrity.LIMITS, strict=True):
            self.assertGreaterEqual(limit, 64 * largest)

    def test_only_damaged_rows_are_reported(self):
        for layer in (0, 20, 39):
            X = torch.randn(6, ref.HC, 64).bfloat16()
            X[0, 1, 5] = integrity.LARGEST[layer]
            before = torch.rand(6, ref.HC)
            output = integrity.inspect(X, before, 0, layer)
            self.assertFalse(output.bad.any())
            self.assertAlmostEqual(
                output.peaks[0], integrity.LARGEST[layer], delta=0.01 * output.peaks[0]
            )
            self.assertLess(output.peaks[1], 10)
            X[2, 0, 7] = 0.3
            flip(X, 2 * (2 * ref.HC * 64 + 7) + 1, 6)  # The top exponent bit.
            before[4, 0], X[5, 0, 0] = torch.nan, -torch.inf
            output = integrity.inspect(X, before, 0, layer)
            self.assertEqual(output.bad.tolist(), [False, False, True, False, True, True])


def run_model(root, at=None, disturb=None, layers=LAYERS):
    """c3fwd over a few layers on the CPU, with `disturb(blocks, state)` before layer `at`.

    Returns the stored state after the last layer, the head's scores and the log.
    """
    root.mkdir()
    rng = np.random.default_rng(0)
    groups = []
    for name, prompt, rest, replay in (("a", 180, 21, True), ("b", 41, 0, False)):
        ids = rng.integers(5, 100_000, prompt + rest).astype("<u4")
        ids[0] = 0
        (root / f"{name}.u32").write_bytes(ids[:prompt].tobytes())
        (root / f"{name}-all.u32").write_bytes(ids.tobytes())
        probe = {"pos": prompt + rest - 1, "target": 7, "kind": "x"}
        streams = [{"name": f"{name}-1", "path": str(root / f"{name}-all.u32"), "length": prompt + rest,
                    "probes": [probe]}]  # fmt: skip
        groups.append({"name": name, "prompt": str(root / f"{name}.u32"), "prompt_length": prompt,
                       "replay": replay, "continuations": streams if rest else [],
                       "probes": [] if rest else [probe]})  # fmt: skip
    (root / "manifest.json").write_text(json.dumps({"groups": groups}))
    kept = json.loads((c3fwd.TMPVW / "runs" / forward.RUN / "step1/keep.json").read_text())
    three = {
        f"{layer}:{e}": "mxb3" for layer in layers for e in kept["kept_experts"][str(layer)][:3]
    }
    spec = {"arms": {"raised": {"donor": three, "add": list(three)}}}
    (root / "arms.json").write_text(json.dumps(spec))
    saved = {}

    class LW(c3fwd.LW):
        def experts(self, projection, slots, quantized):
            """The packed 1-2-bit experts as other source experts: unpacking a bank takes minutes on the CPU."""
            return super().experts(projection, slots // 2 if quantized else slots, False)

    def numbers(n, *more):
        return list(layers) if (n, more) == (ref.N_LAYERS, ()) else range(n, *more)

    base_group = c3fwd.run_group

    def run_group(layer, group, arms, blocks, state, *rest):
        if disturb and layer == at and group["name"] == "a":
            disturb(blocks, state)
        base_group(layer, group, arms, blocks, state, *rest)
        for (arm, name, stream), st in state.items():
            for part in ("X", "pre", "selected", "pool", "main", "keys"):
                if name == group["name"] and getattr(st, part) is not None:
                    saved[layer, arm, name, stream, part] = getattr(st, part).clone()

    argv = ["forward.py", "--arms-file", str(root / "arms.json"), "--device", "cpu", "--manifest",
            str(root / "manifest.json"), "--arms", "full,packed,raised", "--out", str(root / "out.json")]  # fmt: skip
    names = (
        "LW",
        "ArmBlock",
        "Recorder",
        "parse_arm",
        "added_at",
        "window",
        "local_ffn",
        "RUN",
        "run_group",
    )
    with contextlib.ExitStack() as stack:
        for name in names:
            stack.enter_context(mock.patch.object(c3fwd, name, getattr(c3fwd, name)))
        stack.enter_context(mock.patch.object(torch.Tensor, "to", torch.Tensor.to))
        stack.enter_context(mock.patch.object(c3fwd, "range", numbers, create=True))
        stack.enter_context(mock.patch.object(c3fwd.PackedWeights, "experts", lambda *_: None))
        decode = c3fwd.base.ExpertDecode
        stack.enter_context(mock.patch.object(decode, "mxfp4", massive.decode_source(decode.mxfp4)))
        stack.enter_context(mock.patch.object(sys, "argv", argv))
        out = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        c3fwd.LW, c3fwd.run_group = LW, run_group
        try:
            forward.main()
        except Exception as error:
            return saved, error, out.getvalue()
    return saved, json.loads((root / "out.json").read_text()), out.getvalue()


class Model(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        cls.clean, cls.result, cls.out = run_model(cls.root / "clean")
        if isinstance(cls.result, Exception):
            raise cls.result

    def run_disturbed(self, disturb):
        return run_model(self.root / self.id().rsplit(".", 1)[1], 3, disturb)

    def damaged_tiles(self, count):
        """Flip the top exponent bit of one FFN output of `packed` in the first `count` tiles of layer 3."""
        moe_tile, left = c3fwd.moe_tile, [count]

        def bad(routes):
            moe_tile(routes)
            for route in routes:
                if left[0] and route.block.L == 3 and route.block.arm.name == "packed":
                    left[0] -= 1
                    route.out[5, 100] = 1e35

        return mock.patch.object(c3fwd, "moe_tile", bad)

    def test_an_undisturbed_run_reports_nothing(self):
        self.assertNotIn("INTEGRITY", self.out)
        self.assertEqual(self.result["integrity"]["repeated_tiles"], 0)
        self.assertEqual(set(self.result["integrity"]["largest"]), {"full", "packed", "raised"})

    def test_a_wrong_calculation_is_repeated_and_leaves_no_trace(self):
        with self.damaged_tiles(1):
            saved, result, out = self.run_disturbed(None)
        self.assertIn("INTEGRITY calculation: layer 3 of a: packed: 1 of", out)
        self.assertIn("the repetition from the same inputs is good", out)
        self.assertEqual(result["integrity"]["repeated_tiles"], 1)
        self.assertEqual(result["head"], self.result["head"])
        self.assertEqual(saved.keys(), self.clean.keys())
        for key, value in saved.items():
            self.assertTrue(torch.equal(value, self.clean[key]), key)

    def test_a_program_error_is_told_apart(self):
        with self.damaged_tiles(2):
            _, error, _ = self.run_disturbed(None)
        self.assertIsInstance(error, FloatingPointError)
        self.assertIn("the same bits again", str(error))

    def test_a_driver_with_sums_does_not_repeat(self):
        with self.damaged_tiles(1), mock.patch.object(c3fwd, "REPEAT", False):
            _, error, _ = self.run_disturbed(None)
        self.assertIn("does not repeat", str(error))

    def check_memory(self, disturb, text):
        _, error, out = self.run_disturbed(disturb)
        self.assertIsInstance(error, integrity.IntegrityError)
        self.assertIn(text, out)

    def test_a_flip_in_stored_rows(self):
        def disturb(_, state):
            flip(state["packed", "a", 0].X, 40960 * 7 + 3, 1)

        self.check_memory(disturb, "INTEGRITY memory: in host memory, 1 rows of X, the first at 7")

    def test_a_flip_in_a_weight(self):
        def disturb(blocks, _):
            flip(blocks["packed"].bank.dense("attn_kv.weight", True), 12345, 0)

        self.check_memory(disturb, "packed attn_kv.weight changed after loading")

    def test_a_flip_in_compressed_rows(self):
        def disturb(_, state):
            flip(state["raised", "a", 1].main, 50, 2)

        self.check_memory(disturb, "compressed rows (main) of layer 2 changed")


if __name__ == "__main__":
    unittest.main()
