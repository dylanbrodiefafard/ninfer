"""Pool the collections of collect.py into one importance file for the encoders (CPU only).

Each workload gets its weight from arms.WEIGHTS, whatever its number of rows. Inside a workload:

  layers 0-19    every prompt and reply row runs in serving; reply rows count four times
  layers 20-39   only reply rows and the last 128 prompt rows (`tail`) run; `context` is left out
  control        CONTROL_SHARE of the workload in both halves of the network. About 6,000 rows are
                 enough to raise turn-control columns, not to stand alone
  first          left out: one row's activations would outweigh all others. The experts that carry
                 them stay at source precision
  overlong       left out: News reasoning past the app's thinking budget, which the server cuts off

The file has the names and layout of the llama.cpp importance format, with all 384 experts in ID
order: `in_sum2` [384, columns] and `counts` [384], both in weighted rows that sum to the number of
observed routes. `rows` [384] is the plain number of observed rows, for the 32-row minimum.

usage: merge.py --collection DIR... --out FILE.gguf [--weights JSON]
"""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import gguf
import numpy as np
from arms import DECODER, LAYERS, REPLY_KINDS, REPLY_WEIGHT, WEIGHTS, N

CONTROL_SHARE = 0.05
MIN_WORKLOAD_ROWS = 1000  # Below this a workload has no say in a layer.
PARTS = {
    "gate_up": ("ffn_gate_exps.weight", "ffn_up_exps.weight"),
    "down": ("ffn_down_exps.weight",),
}


def kind_weight(kind, layer):
    if kind in ("first", "control", "overlong") or (kind == "context" and layer >= DECODER):
        return 0
    return REPLY_WEIGHT if kind in REPLY_KINDS else 1


def read_layer(directories, layer):
    """(workload, kind) -> summed arrays, over sweeps and halves."""
    total = defaultdict(dict)
    for sweep in (s for d in directories for s in sorted(d.glob("sweep-*"))):
        saved = np.load(sweep / f"layer-{layer:02d}.npz")
        arrays = {part: saved[part] for part in ("counts", *PARTS)}
        for i, name in enumerate(saved["classes"].tolist()):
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
        control = kinds.get("control")
        split = (
            [(bulk, 1.0)]
            if control is None
            else [(bulk, 1 - CONTROL_SHARE), (control, CONTROL_SHARE)]
        )
        for source, fraction in split:
            scale = share * fraction / source["counts"].sum()
            for part in parts:
                out[part] = out[part] + scale * source[part]
        plain = plain + seen + (0 if control is None else control["counts"])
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
    args = parser.parse_args()
    os.umask(0o077)
    writer = gguf.GGUFWriter(path=None, arch="imatrix")
    writer.add_array("imatrix.datasets", ["deepseek-1214-c4-balanced"])
    writer.add_uint32("imatrix.chunk_count", 1)
    scarce = 0
    for layer in range(LAYERS):
        values, rows = pool(read_layer(args.collection, layer), layer, args.weights)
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
