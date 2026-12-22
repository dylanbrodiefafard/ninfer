"""Encode one plane of a routed expert from the checkpoint. pack.py seals every layer with this file's
hash, so a change here encodes the pack again; a change to pack.py does not."""

import ctypes
from functools import cache
from types import SimpleNamespace

import gguf
import numpy as np

from tools.artifact import vq4b6
from tools.artifact.ggml_layouts import encode_iq_lane_tiles_plane, mxfp4_e2m1_segments
from tools.convert.deepseek_v4_1_flash import mxb3_encode, vq4_encode
from tools.convert.deepseek_v4_1_flash import profiles as p
from tools.convert.deepseek_v4_1_flash.convert import check_block_scales, gate_up_lane_plane
from tools.convert.deepseek_v4_1_flash.pack_1214 import LLAMA
from tools.convert.deepseek_v4_1_flash.pack_1214_delta import MAX_PRIOR_ROWS, source_mxfp4_words

GGML = LLAMA / "build-cpu/bin/libggml-base.so.1"
PROJECTIONS = {"gate_up": ("w1", "w3"), "down": ("w2",)}
IMPORTANCE = {"w1": "ffn_gate_exps", "w3": "ffn_up_exps", "w2": "ffn_down_exps"}
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def source_values(codes, scales):
    """The checkpoint's weights, exact in FP32."""
    words = np.empty((len(codes), 2 * codes.shape[1]), np.uint8)
    words[:, ::2], words[:, 1::2] = codes & 15, codes >> 4
    return np.ldexp(E2M1[words], np.repeat(scales.astype(np.int32) - 127, 32, axis=1))


class Ggml:
    """The pinned llama.cpp row quantizer, called for one matrix at a time."""

    def __init__(self):
        self.library = ctypes.CDLL(str(GGML))
        pointer, size = ctypes.c_void_p, ctypes.c_int64
        self.library.ggml_quantize_chunk.restype = ctypes.c_size_t
        self.library.ggml_quantize_chunk.argtypes = [
            ctypes.c_int, pointer, pointer, size, size, size, pointer,
        ]  # fmt: skip
        self.ready = set()

    def encode(self, codec, weight, importance):
        kind = gguf.GGMLQuantizationType[p.CODECS[codec].llama_type]
        if kind not in self.ready:
            self.library.ggml_quantize_init(int(kind))
            self.ready.add(kind)
        rows, k = weight.shape
        out = np.empty((rows, k // 256, gguf.GGML_QUANT_SIZES[kind][1]), np.uint8)
        weight = np.ascontiguousarray(weight, np.float32)
        importance = np.ascontiguousarray(importance, np.float32)
        written = self.library.ggml_quantize_chunk(
            int(kind), weight.ctypes.data, out.ctypes.data, 0, rows, k, importance.ctypes.data
        )
        if written != out.size:
            raise ValueError(f"{codec}: ggml wrote {written} bytes, expected {out.size}")
        return out


class Importance:
    """merge.py's file: weighted sums and counts for all 384 experts, plus plain row counts."""

    def __init__(self, path):
        self.tensors = {t.name: t.data for t in gguf.GGUFReader(path).tensors}

    @cache  # noqa: B019 - The object lives as long as its worker.
    def layer(self, layer, matrix):
        name = f"blk.{layer}.{IMPORTANCE[matrix]}.weight"
        sums, counts, rows = (
            self.tensors[f"{name}.{part}"] for part in ("in_sum2", "counts", "rows")
        )
        k = p.INTERMEDIATE if matrix == "w2" else p.HIDDEN
        if sums.shape != (384, k) or counts.shape != (384,) or rows.shape != (384,):
            raise ValueError(f"{name}: importance must cover all 384 experts")
        if (
            not (np.isfinite(sums).all() and np.isfinite(counts).all())
            or min(sums.min(), counts.min(), rows.min()) < 0
        ):
            raise ValueError(f"{name}: invalid importance")
        mean = sums.sum(0, dtype=np.float64) / counts.sum(dtype=np.float64)
        if not mean.any():
            raise ValueError(f"{name}: the layer has no importance")
        return sums, counts, rows, mean

    def columns(self, layer, matrix, source):
        """The record's mean squared inputs with the layer mean added as 128 rows."""
        sums, counts, _, mean = self.layer(layer, matrix)
        total = (sums[source] + MAX_PRIOR_ROWS * mean).astype(np.float32)
        return total / np.float32(counts[source] + MAX_PRIOR_ROWS)

    def rows(self, layer, source):
        return int(self.layer(layer, "w1")[2][source])


def load_plugin(path):
    """The optional encoder: a trusted file of this project, named on the command line."""
    space = {"__name__": "iq_encoder_plugin", "__file__": str(path)}
    exec(compile(path.read_text(), str(path), "exec"), space)
    return SimpleNamespace(identity=space["IDENTITY"], encode=space["encode"])


def encode(worker, layer, source, part, codec):
    """The bytes of one plane, from ``worker``'s source, importance, ggml and optional plugin."""
    segments = []
    for matrix in PROJECTIONS[part]:
        codes, scales = source_mxfp4_words(worker.source, layer, source, matrix)
        if codec == "mxfp4":
            segments.append(mxfp4_e2m1_segments(codes, scales))
            continue
        importance = worker.importance.columns(layer, matrix, source)
        if codec == "mxb3":
            segments.append(mxb3_encode.encode(codes, scales, importance))
            continue
        weight = source_values(codes, scales)
        if codec == "vq4b6":
            segments.append(vq4_encode.encode(weight, importance, threads=1))
            continue
        if worker.plugin:
            blocks = worker.plugin.encode(layer, source, matrix, codec, weight, importance)
        else:
            blocks = worker.ggml.encode(codec, weight, importance)
        check_block_scales(
            blocks.reshape(-1, blocks.shape[-1]),
            p.CODECS[codec].llama_type,
            f"{layer}:{source}:{matrix}",
        )
        segments.append(blocks)
    name = p.CODECS[codec].format
    table = vq4b6.BOOKS if codec == "vq4b6" else None  # Stored at the end of the plane.
    plane = (
        gate_up_lane_plane(*segments, name, table)
        if part == "gate_up"
        else encode_iq_lane_tiles_plane(*segments, name, table)
    )
    return plane.tobytes()
