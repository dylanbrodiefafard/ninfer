"""Pool the collections of collect.py into one importance file for the encoders (CPU only).

Each workload gets its weight from arms.WEIGHTS, whatever its number of rows. Inside a workload:

  layers 0-19    every prompt and reply row runs in serving; reply rows count four times
  layers 20-39   only reply rows and the last 128 prompt rows (`tail`) run; `context` is left out
  control        CONTROL_SHARE of the workload in both halves of the network, START_PART of it for
  start          turn starts where they were collected apart. These rows are enough to raise the
                 columns that turn control needs, not to stand alone
  first          left out: one row's activations would outweigh all others. The experts that carry
                 them stay at source precision
  overlong       left out: News reasoning past the app's thinking budget, which the server cuts off
  reply_pack     left out: replies that our own pack wrote, collected only to be examined

Any other kind of row is an error.

The file has the names and layout of the llama.cpp importance format, with all 384 experts in ID
order: `in_sum2` [384, columns] and `counts` [384], both in weighted rows that sum to the number of
observed routes. `rows` [384] is the plain number of observed rows, for the 32-row minimum.

usage: merge.py --collection DIR... --out FILE.gguf [--weights JSON]
"""

import argparse
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gguf
import numpy as np
from arms import (
    CONTROL_SHARE,
    DECODER,
    LAYERS,
    REPLY_KINDS,
    REPLY_WEIGHT,
    WEIGHTS,
    N,
    control_parts,
)

MIN_WORKLOAD_ROWS = 1000  # Below this a workload has no say in a layer.
LEFT_OUT = ("first", "control", "start", "overlong", "reply_pack")  # Or pooled apart from the rest.
PARTS = {
    "gate_up": ("ffn_gate_exps.weight", "ffn_up_exps.weight"),
    "down": ("ffn_down_exps.weight",),
}


def kind_weight(kind, layer):
    if kind in LEFT_OUT or (kind == "context" and layer >= DECODER):
        return 0
    if kind in REPLY_KINDS:
        return REPLY_WEIGHT
    if kind in ("context", "tail"):
        return 1
    raise ValueError(f"no weight for rows of the kind {kind}")


def read_layer(directories, layer, halves="AB"):
    """(workload, kind) -> summed arrays, over sweeps and halves."""
    total = defaultdict(dict)
    for sweep in (s for d in directories for s in sorted(d.glob("sweep-*"))):
        saved = np.load(sweep / f"layer-{layer:02d}.npz")
        arrays = {part: saved[part] for part in ("counts", *PARTS)}
        for i, name in enumerate(saved["classes"].tolist()):
            kind_weight(
                name.split("/")[1], layer
            )  # Stops at a kind without a weight, whatever its workload.
            if name.split("/")[2] not in halves:
                continue
            cell = total[tuple(name.split("/")[:2])]
            for part, values in arrays.items():
                cell[part] = cell.get(part, 0) + values[i].astype(np.float64)
    return total


def pool(total, layer, weights):
    """Weighted sums, weighted counts and plain rows of every expert in one layer."""
    parts = ("counts", *PARTS)
    out, used, plain = dict.fromkeys(parts, 0), 0, 0
    for workload, share in weights.items():
        kinds = {k: v for (w, k), v in total.items() if w == workload}
        bulk = {p: sum(kind_weight(k, layer) * v[p] for k, v in kinds.items()) for p in parts}
        seen = sum(v["counts"] for k, v in kinds.items() if kind_weight(k, layer))
        if np.sum(seen) < 6 * MIN_WORKLOAD_ROWS:
            continue
        found = [kinds.get(k) for k in ("control", "start")]
        found = [k if k is not None and k["counts"].any() else None for k in found]
        parts_of = control_parts(*(k is not None for k in found))
        split = [
            (k, CONTROL_SHARE * x) for k, x in zip(found, parts_of, strict=True) if k is not None
        ]
        split.append((bulk, 1 - sum(x for _, x in split)))
        for source, fraction in split:
            scale = share * fraction / source["counts"].sum()
            for part in parts:
                out[part] = out[part] + scale * source[part]
        plain = plain + seen + sum(k["counts"] for k in found if k is not None)
        used += share
    if not used:
        raise ValueError(f"layer {layer}: no workload was observed")
    scale = plain.sum() / used
    return {part: values * scale for part, values in out.items()}, plain


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--collection", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=json.loads, default=WEIGHTS)
    parser.add_argument("--threads", type=int, default=4, help="layers at once, up to 2 GB each")
    args = parser.parse_args()
    os.umask(0o077)
    writer = gguf.GGUFWriter(path=None, arch="imatrix")
    writer.add_array("imatrix.datasets", ["deepseek-1214-c4-balanced"])
    writer.add_uint32("imatrix.chunk_count", 1)
    scarce = 0

    def pooled(layer):
        return pool(read_layer(args.collection, layer), layer, args.weights)

    with ThreadPoolExecutor(args.threads) as threads:
        layers = list(threads.map(pooled, range(LAYERS)))
    for layer, (values, rows) in enumerate(layers):
        scarce += int((rows < 32).sum())
        for part, names in PARTS.items():
            for name in names:
                stem = f"blk.{layer}.{name}"
                writer.add_tensor(f"{stem}.in_sum2", values[part].astype(np.float32))
                writer.add_tensor(f"{stem}.counts", values["counts"].astype(np.float32))
                writer.add_tensor(f"{stem}.rows", rows.astype(np.float32))
    writer.write_header_to_file(args.out)
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"{args.out}: {LAYERS} layers, {N} experts each; {scarce} experts with under 32 rows")


if __name__ == "__main__":
    main()
