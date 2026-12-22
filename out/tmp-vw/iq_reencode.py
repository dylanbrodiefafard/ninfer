"""Re-encode the kept IQ experts of an existing pack with error feedback, layer by layer.

Writes `layer-LL.gguf` (gate, up and down of every IQ expert of the layer at the pack's codecs) and
`ids.json`, the donor format of the reference forward's arms. Finished layers are kept, so the same
command resumes; `timing.jsonl` records each layer's CPU time.

usage: iq_reencode.py --records CSV --pair-column w0_pair --source DIR --expert-inputs DIR
           --imatrix GGUF --imatrix-kept JSON --out DIR [--layers N ...] [--threads N]
"""

import argparse
import csv
import json
import os
import resource
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gguf
import numpy as np

from tools.convert.deepseek_v4_1_flash.expert_inputs import LayerInputs
from tools.convert.deepseek_v4_1_flash.inventory import LAYERS
from tools.convert.deepseek_v4_1_flash.pack_1214 import PROJ, Q, Source, feedback_blocks, write
from tools.convert.deepseek_v4_1_flash.pack_1214_delta import MAX_PRIOR_ROWS, routed_importance


def pack_codecs(path, column):
    """[{expert: (gate_up codec, down codec)}] per layer, IQ records only."""
    layers = [{} for _ in range(LAYERS)]
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            pair = json.loads(row[column] or "null")
            if pair and "mxfp4" not in pair:
                layers[int(row["layer"])][int(row["expert"])] = tuple(c.upper() for c in pair)
    return layers


def publish(path, write_to):
    partial = path.with_suffix(path.suffix + ".partial")
    write_to(partial)
    partial.replace(path)


def encode_layer(args, source, tensors, keep, layer, experts):
    ids = sorted(experts)
    pairs = set(experts.values())
    if len(pairs) != 1:
        raise ValueError(f"layer {layer}: one codec pair per layer is required, not {pairs}")
    gate_up, down = pairs.pop()
    codecs = {"gate": gate_up, "up": gate_up, "down": down}
    names = {p: f"blk.{layer}.ffn_{p}_exps.weight" for p in PROJ}
    inputs = LayerInputs(args.expert_inputs, layer)
    importance = {}
    for projection, name in names.items():
        columns = 2304 if projection == "down" else 5120
        importance[projection], _ = routed_importance(
            tensors, name, columns, keep, ids, prior_rows=MAX_PRIOR_ROWS, unobserved=True
        )
    planes = {}

    def encode(slot):
        own = {projection: rows[slot] for projection, rows in importance.items()}
        for projection, blocks in feedback_blocks(
            source, layer, ids[slot], codecs, own, inputs, threads=1
        ):
            if projection not in planes:
                raise KeyError(projection)
            planes[projection][slot] = blocks.reshape(len(blocks), -1)

    spool = args.out / "planes.partial"
    offset = 0
    with spool.open("wb+") as stream:
        for projection, codec in codecs.items():
            rows, columns = (5120, 2304) if projection == "down" else (2304, 5120)
            shape = gguf.quant_shape_to_byte_shape((len(ids), rows, columns), Q[codec])
            planes[projection] = np.memmap(stream, np.uint8, "w+", offset, shape)
            offset += int(np.prod(shape))
        with ThreadPoolExecutor(args.threads) as pool:
            list(pool.map(encode, range(len(ids))))
        writer = gguf.GGUFWriter(path=None, arch="deepseek41")
        for projection, name in names.items():
            writer.add_tensor(name, planes[projection], raw_dtype=Q[codecs[projection]])
        publish(args.out / f"layer-{layer:02d}.gguf", lambda path: write(writer, path))
    return ids, codecs


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("records", "source", "expert-inputs", "imatrix", "imatrix-kept", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--pair-column", required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=range(LAYERS))
    parser.add_argument("--threads", type=int, default=8, help="experts encoded at once")
    args = parser.parse_args()
    os.umask(0o077)
    layers = pack_codecs(args.records, args.pair_column)
    keep = json.loads(args.imatrix_kept.read_text())["kept_experts"]
    tensors = {t.name: t for t in gguf.GGUFReader(args.imatrix).tensors}
    source = Source(args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    index = args.out / "ids.json"
    done = json.loads(index.read_text()) if index.exists() else [[] for _ in range(LAYERS)]
    for layer in args.layers:
        if done[layer]:
            continue
        start, cpu = time.monotonic(), sum(resource.getrusage(resource.RUSAGE_SELF)[:2])
        ids, codecs = encode_layer(args, source, tensors, keep[layer], layer, layers[layer])
        done[layer] = ids
        publish(index, lambda path: path.write_text(json.dumps(done)))
        record = {
            "layer": layer,
            "experts": len(ids),
            "codecs": codecs,
            "seconds": time.monotonic() - start,
            "cpu_seconds": sum(resource.getrusage(resource.RUSAGE_SELF)[:2]) - cpu,
            "threads": args.threads,
        }
        with (args.out / "timing.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
