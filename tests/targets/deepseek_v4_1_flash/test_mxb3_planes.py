"""Expert planes the pack tool encodes to MXB3_BOOK64 from checkpoint words and collected importance."""

from types import SimpleNamespace

import numpy as np

from tools.convert.deepseek_v4_1_flash import pack_1214_delta as delta
from tools.convert.deepseek_v4_1_flash.mxb3_encode import encode
from tools.reference.deepseek_v4_1_flash.ninfer_decode import (
    decode_mxb3_book64_plane,
    decode_mxfp4_e2m1_plane,
)

KEEP, IDS = [3, 5, 9], [9, 4]  # expert 4 was never collected, so its importance is the prior


class Source:
    """Random checkpoint planes, one per tensor name."""

    def __init__(self):
        rng = np.random.default_rng(20261221)
        self.planes = {}
        for expert in IDS:
            for matrix, n, k in (("w1", 2304, 5120), ("w3", 2304, 5120), ("w2", 5120, 2304)):
                stem = f"layers.7.ffn.experts.{expert}.{matrix}."
                self.planes[stem + "weight"] = rng.integers(0, 256, (n, k // 2), dtype=np.uint8)
                self.planes[stem + "scale"] = rng.integers(117, 121, (n, k // 32), dtype=np.uint8)

    def descriptor(self, name):
        dtype = "I8" if name.endswith("weight") else "F8_E8M0"
        return SimpleNamespace(dtype=dtype, shape=self.planes[name].shape)

    def raw(self, name):
        return self.planes[name].reshape(-1)


def collection():
    rng = np.random.default_rng(1)
    counts = np.array([10, 20, 30], dtype=np.float32)
    tensors = []
    for projection, columns in (("gate", 5120), ("up", 5120), ("down", 2304)):
        name = f"blk.7.ffn_{projection}_exps.weight"
        # Few columns carry nearly all importance, so a wrong row or projection changes the books.
        square = (rng.random((3, columns)) ** 12).astype(np.float32) * counts[:, None]
        tensors += [
            SimpleNamespace(name=name + ".in_sum2", tensor_type=delta.Q.F32, data=square),
            SimpleNamespace(name=name + ".counts", tensor_type=delta.Q.F32, data=counts),
        ]
    chunk = SimpleNamespace(contents=lambda: 10)
    return SimpleNamespace(tensors=tensors, fields={"imatrix.chunk_size": chunk})


def test_planes_hold_each_matrix_encoded_with_its_own_importance():
    source, reader = Source(), collection()
    tensors = {t.name: t.data for t in reader.tensors}

    def want(expert, projection, matrix):
        name = f"blk.7.ffn_{projection}_exps.weight"
        square = tensors[name + ".in_sum2"].astype(np.float64)
        importance = delta.MAX_PRIOR_ROWS * square.sum(axis=0) / 60
        if expert in KEEP:
            importance = importance + square[KEEP.index(expert)]
        stem = f"layers.7.ffn.experts.{expert}.{matrix}."
        words = (source.planes[stem + "weight"], source.planes[stem + "scale"])
        return encode(*words, importance.astype(np.float32))

    encoded = {
        part: list(delta.encode_mxb3_planes(source, reader, 7, KEEP, IDS, part))
        for part in ("gate_up", "down")
    }
    for row, expert in enumerate(IDS):
        gate_up = np.frombuffer(encoded["gate_up"][row], np.uint8)
        down = np.frombuffer(encoded["down"][row], np.uint8)
        assert (gate_up.size, down.size) == (9_676_800, 4_838_400)
        expected = delta.gate_up_lane_plane(
            want(expert, "gate", "w1"), want(expert, "up", "w3"), "MXB3_BOOK64"
        )
        assert np.array_equal(gate_up, np.frombuffer(memoryview(expected), np.uint8).ravel())
        expected = delta.encode_iq_lane_tiles_plane(want(expert, "down", "w2"), "MXB3_BOOK64")
        assert np.array_equal(down, np.frombuffer(memoryview(expected), np.uint8).ravel())
        # The values stay near the source's in the same rows and columns.
        for part, plane, shape in (
            ("gate_up", gate_up, (4608, 5120)),
            ("down", down, (5120, 2304)),
        ):
            native = np.frombuffer(delta.native_plane(source, 7, expert, part), np.uint8)
            exact = decode_mxfp4_e2m1_plane(native, *shape)
            error = decode_mxb3_book64_plane(plane, *shape) - exact
            assert (error**2).sum() < 0.05 * (exact**2).sum()
