"""How well do today's importance and a new one encode the experts that turn starts use? (CPU only)

For the most used compressed experts of some layers at turn control, each weight plane is encoded as in
03u4n (the pack's own bytes), again with the v4 importance, and with importance pooled from one half of
the collected tasks. The error of each is weighted by the squared activations that the other half has on
its rows of one kind:

  error(kind) = sum_j a_j |dw_j|^2 / sum_j a_j |w_j|^2,   a_j from the held-out half

MXB3 is encoded with the new importance for the same planes. The last line gives the errors on reply rows
as the --errors argument of arms.py, so that all codecs are measured the same way.

This keeps the columns' energies and leaves out their correlations and the gating, so it is an
approximation of the output error, not a measurement of it.

usage: codec_error.py --collection DIR... --weights JSON [--layers L...] [--experts N] [--threads N]
"""

import argparse
import ctypes
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import arms
import forward
import merge
import numpy as np
import torch
from forward import c3fwd

GGML = "/ssdpool2nvme/local_llm/ninfer-dylan/out/tmp-1214/llama.cpp/build-cpu/bin/libggml-base.so.1"
TYPES = {"IQ1_M": (29, 56), "IQ2_XXS": (16, 66), "IQ2_XS": (17, 74)}  # ggml type, bytes per 256.
KINDS = ("start", "control", "reply", "tail", "context")
PLANE = ("gate_up", "gate_up", "down")


class Ggml:
    def __init__(self):
        self.lib = ctypes.CDLL(GGML)
        self.floats = ctypes.POINTER(ctypes.c_float)
        self.lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        self.lib.ggml_quantize_chunk.argtypes = [
            ctypes.c_int, self.floats, ctypes.c_void_p, *[ctypes.c_int64] * 3, self.floats,
        ]  # fmt: skip
        for number, _ in TYPES.values():
            self.lib.ggml_quantize_init(number)

    def blocks(self, kind, weight, importance):
        """The encoded rows of `weight` [rows, columns]."""
        number, size = TYPES[kind]
        rows, columns = weight.shape
        weight = np.ascontiguousarray(weight, np.float32)
        importance = np.ascontiguousarray(importance, np.float32)
        raw = np.zeros((rows, columns // 256 * size), np.uint8)
        written = self.lib.ggml_quantize_chunk(
            number, weight.ctypes.data_as(self.floats), raw.ctypes.data, 0, rows, columns,
            importance.ctypes.data_as(self.floats),
        )  # fmt: skip
        if written != raw.size:
            raise ValueError(f"{kind}: ggml wrote {written} bytes, not {raw.size}")
        return raw

    def encode(self, kind, weight, importance):
        """The decoded result of encoding `weight` [rows, columns]."""
        rows, columns = weight.shape
        raw = self.blocks(kind, weight, importance)
        decode = getattr(self.lib, f"dequantize_row_{kind.lower()}")
        decode.argtypes = [ctypes.c_void_p, self.floats, ctypes.c_int64]
        out = np.empty(weight.shape, np.float32)
        decode(raw.ctypes.data, out.ctypes.data_as(self.floats), rows * columns)
        return out


def by_kind(total, weights):
    """Held-out activation sums and routed rows by kind, over the weighted workloads."""
    out = {}
    for (workload, kind), cell in total.items():
        group = "reply" if kind in ("reasoning", "text", "tool_call") else kind
        if workload in weights and group in KINDS:
            for part, values in cell.items():
                out[group, part] = out.get((group, part), 0) + values
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--collection", type=Path, nargs="+", required=True)
    parser.add_argument("--weights", type=json.loads, default=arms.WEIGHTS)
    parser.add_argument(
        "--layers", type=int, nargs="+", default=[2, 6, 10, 14, 18, 22, 26, 30, 34, 38]
    )
    parser.add_argument("--experts", type=int, default=4)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cpu, pack, ggml = torch.device("cpu"), arms.Pack(), Ggml()
    decode, books = c3fwd.base.ExpertDecode(cpu), forward.BookCodec(cpu)
    c3fwd.RUN = c3fwd.TMPVW / "runs" / forward.RUN
    keep = {
        int(k): v for k, v in arms.read_json(arms.PACK / "step1/keep.json")["kept_experts"].items()
    }
    table = defaultdict(list)

    def measure(job):
        layer, expert, projection, kind, source, packed, raw, old, new, held = job
        encoded = {
            "03u4n": packed,
            "v4": ggml.encode(kind, source, old),
            "new": ggml.encode(kind, source, new),
            "mxb3": books.decode(*books.encode(*raw, new.astype(np.float32))).float().numpy(),
        }
        rows = []
        for label, energy in held.items():
            scale = (source**2 * energy).sum(dtype=np.float64)
            rows.append((label, {n: float(((x - source) ** 2 * energy).sum(dtype=np.float64) / scale)
                                 for n, x in encoded.items()}))  # fmt: skip
        return layer, expert, projection, kind, rows

    with c3fwd.base.ReadFiles() as files, ExitStack() as stack, torch.inference_mode():
        source = c3fwd.base.Source(c3fwd.SOURCE, files)
        path = str(c3fwd.RUN / "step2/superset.ninfer")
        quant = c3fwd.PackedWeights(
            stack.enter_context(c3fwd.Artifact.open(path)), source, keep, c3fwd.DECOMP
        )
        for layer in args.layers:
            bank = c3fwd.LW(source, quant, layer, cpu, decode)
            old, jobs = forward.ExpertImportance(layer), []
            for fit, test in ("AB", "BA"):
                new, _ = merge.pool(
                    merge.read_layer(args.collection, layer, fit), layer, args.weights
                )
                held = by_kind(merge.read_layer(args.collection, layer, test), args.weights)
                use = held[("start" if ("start", "counts") in held else "control"), "counts"]
                use = np.where(pack.kept[layer] & ~pack.native[layer], use, 0)
                prior = {
                    p: new[p].sum(0) / new["counts"].sum() * forward.PRIOR_ROWS for p in merge.PARTS
                }
                for expert in np.argsort(-use)[: args.experts].tolist():
                    slot = torch.tensor([expert])
                    for projection, part in enumerate(PLANE):
                        exact = bank.experts(projection, slot, False)[0].float().numpy()
                        packed = bank.experts(projection, slot, True)[0].float().numpy()
                        jobs.append((
                            layer, expert, projection, bank.quant_bank[projection][1].type_name, exact, packed,
                            tuple(x[0] for x in bank.lazy[projection].get(slot)),
                            old.columns(projection, expert), new[part][expert] + prior[part],
                            {k: held[k, part][expert] for k in KINDS
                             if (k, part) in held and held[k, "counts"][expert] >= 8},
                        ))  # fmt: skip
            with ThreadPoolExecutor(args.threads) as threads:
                for row in threads.map(measure, jobs):
                    for label, errors in row[-1]:
                        table[label, row[3], PLANE[row[2]]].append((layer, errors))
            print(f"layer {layer}: {len(jobs)} planes", flush=True)
    print(
        "kind     codec    plane    planes   03u4n      v4     new    mxb3   new/03u4n (range)   layers 0-19  20-39"
    )
    for key, rows in sorted(table.items(), key=lambda x: (KINDS.index(x[0][0]), x[0][1:])):
        value = {n: np.array([r[1][n] for r in rows]) for n in ("03u4n", "v4", "new", "mxb3")}
        ratio, layer = value["new"] / value["03u4n"], np.array([r[0] for r in rows])
        halves = [f"{ratio[m].mean():.2f}" if m.any() else "-" for m in (layer < 20, layer >= 20)]
        print(f"{key[0]:8s} {key[1]:8s} {key[2]:8s} {len(rows):5d}  ",
              "  ".join(f"{v.mean():.4f}" for v in value.values()),
              f"  {ratio.mean():.2f} ({ratio.min():.2f}-{ratio.max():.2f})   {halves[0]:>8s} {halves[1]:>8s}")  # fmt: skip
    # Gate and up count twice, as in arms.py.
    reply = defaultdict(list)
    for (kind, codec, plane), rows in table.items():
        if kind == "reply":
            weight = {"gate_up": 2, "down": 1}[plane]
            reply[codec.lower()].append((weight, np.mean([r[1]["new"] for r in rows])))
            reply["mxb3"].append((weight * len(rows), np.mean([r[1]["mxb3"] for r in rows])))
    errors = {
        c: round(sum(w * x for w, x in v) / sum(w for w, _ in v), 4) for c, v in reply.items()
    }
    print("--errors", json.dumps(errors))


if __name__ == "__main__":
    main()
