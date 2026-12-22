"""Expert planes the pack tool encodes to the book-coded formats from checkpoint words and collected
importance."""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from tools.convert.deepseek_v4_1_flash import pack_1214_delta as delta
from tools.convert.deepseek_v4_1_flash import vq4_encode
from tools.convert.deepseek_v4_1_flash.mxb3_encode import encode as encode_mxb3
from tools.reference.deepseek_v4_1_flash.ninfer_decode import PLANE_DECODERS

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


def encode_vq4(codes, scales, importance, format_name):
    magnitudes = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
    words = np.stack((codes & 15, codes >> 4), axis=-1).reshape(len(codes), -1)
    signs = np.where(words >> 3, -1, 1).astype(np.float32)
    power = np.exp2(scales.astype(np.float32) - 127).repeat(32, axis=1)
    values = signs * magnitudes[words & 7] * power
    return vq4_encode.encode(values, importance, format_name, threads=2)


@pytest.mark.parametrize(
    ("format_name", "encode_planes", "encode", "plane_bytes", "error_limit"),
    [
        ("MXB3_BOOK64", delta.encode_mxb3_planes, encode_mxb3, (9_676_800, 4_838_400), 0.05),
        (
            "VQ4B6_BOOK32",
            partial(delta.encode_vq4_planes, format_name="VQ4B6_BOOK32", threads=2),
            partial(encode_vq4, format_name="VQ4B6_BOOK32"),
            (5_257_216, 2_630_656),
            0.75,  # Nearly all importance is on a few columns; the others pay for it.
        ),
        (
            "VQ4B7_BOOK16",
            partial(delta.encode_vq4_planes, format_name="VQ4B7_BOOK16", threads=2),
            partial(encode_vq4, format_name="VQ4B7_BOOK16"),
            (5_994_496, 2_999_296),
            0.75,
        ),
    ],
)
def test_planes_hold_each_matrix_encoded_with_its_own_importance(
    format_name, encode_planes, encode, plane_bytes, error_limit
):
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

    producer = vq4_encode.PRODUCERS.get(format_name)
    table = None if producer is None else producer.books
    encoded = {
        part: list(encode_planes(source, reader, 7, KEEP, IDS, part))
        for part in ("gate_up", "down")
    }
    for row, expert in enumerate(IDS):
        gate_up = np.frombuffer(encoded["gate_up"][row], np.uint8)
        down = np.frombuffer(encoded["down"][row], np.uint8)
        assert (gate_up.size, down.size) == plane_bytes
        expected = delta.gate_up_lane_plane(
            want(expert, "gate", "w1"), want(expert, "up", "w3"), format_name, table
        )
        assert np.array_equal(gate_up, np.frombuffer(memoryview(expected), np.uint8).ravel())
        expected = delta.encode_iq_lane_tiles_plane(want(expert, "down", "w2"), format_name, table)
        assert np.array_equal(down, np.frombuffer(memoryview(expected), np.uint8).ravel())
        # The values stay near the source's in the same rows and columns.
        for part, plane, shape in (
            ("gate_up", gate_up, (4608, 5120)),
            ("down", down, (5120, 2304)),
        ):
            native = np.frombuffer(delta.native_plane(source, 7, expert, part), np.uint8)
            exact = PLANE_DECODERS["MXFP4_E2M1"](native, *shape)
            error = PLANE_DECODERS[format_name](plane, *shape) - exact
            assert (error**2).sum() < error_limit * (exact**2).sum()
