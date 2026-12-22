"""Input statistics of the routed experts for the error-feedback encoder (`iq_encode.py`).

`build` turns a capture of the original model's routed inputs into one directory per layer:

    inputs.npy   BF16 words [rows, 5120], the inputs of gate and up, one row per token
    weight.npy   FP32 [rows], mean 1
    order.npy    int32, the rows routed to expert 0, then to expert 1, ...
    offsets.npy  int64 [385], expert e owns order[offsets[e] : offsets[e + 1]]
    gate_up.npy  FP32 [5120, 5120], the encoder's `factor` for every gate and up matrix

All experts of a layer read the same normalized hidden state, so gate and up share one correlation
over all of the layer's rows; it needs no rows of the expert itself. A down matrix reads its own
expert's 2304 hidden units. `LayerInputs.down_factor` recomputes them from the rows routed to the
expert, plus, for an expert with few of them, other rows of the layer that count as PRIOR_ROWS.

A capture (`out/tmp-vw/iq_capture.py`) holds `sessions.json`, a list of [workload, rows];
`kinds.json`, the kind of every row; and per layer `LNN.npz` with `x` (BF16 words [rows, 5120] in
session order) and, for every routed pair, its row `tok` and expert `exp` (experts ascending).

Each workload gets its `--share` of the weight. Prompt text that serving does not run through a
layer does not belong in its statistics: `context` rows get CONTEXT_SHARE of a workload's weight in
the layers below REPLAY_LAYER and none from there on, where serving runs only replies and the last
prompt rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import iq_encode
from .inventory import HIDDEN, INTERMEDIATE, LAYERS

SOURCE_EXPERTS = 384
# How far the correlations are drawn toward uncorrelated inputs, chosen on workloads that were left
# out of the statistics. A down matrix sees only its expert's rows and needs more: from
# DOWN_DAMPING with many rows to DOWN_DAMPING + SPARSE_DAMPING with none, halfway at HALF_ROWS.
GATE_UP_DAMPING = 0.2
DOWN_DAMPING = 0.4
SPARSE_DAMPING = 0.4
HALF_ROWS = 256
MAX_EXPERT_ROWS = 2048
CONTEXT_SHARE = 0.2
REPLAY_LAYER = 20
PRIOR_ROWS = 128
PRIOR_SAMPLE = 512


class LayerInputs:
    """One layer of a `build` directory; arrays stay mapped."""

    def __init__(self, directory: Path, layer: int):
        folder = directory / f"layer-{layer:02d}"
        self.rows = np.load(folder / "inputs.npy", mmap_mode="r")
        self.weight = np.load(folder / "weight.npy")
        self.order = np.load(folder / "order.npy", mmap_mode="r")
        self.offsets = np.load(folder / "offsets.npy")
        self.gate_up = np.load(folder / "gate_up.npy", mmap_mode="r")
        if (
            self.rows.dtype != np.uint16
            or self.rows.ndim != 2
            or self.rows.shape[1] != HIDDEN
            or self.weight.shape != self.rows.shape[:1]
            or self.offsets.shape != (SOURCE_EXPERTS + 1,)
            or self.gate_up.shape != (HIDDEN, HIDDEN)
        ):
            raise ValueError(f"{folder}: not a layer of expert input statistics")

    def down_factor(self, expert: int, gate: np.ndarray, up: np.ndarray) -> np.ndarray:
        """The encoder's `factor` for the down matrix of `expert`, given its source gate and up."""
        own = self.order[self.offsets[expert] : self.offsets[expert + 1]]
        own = own[_spread(len(own), MAX_EXPERT_ROWS)]
        moment = iq_encode.down_moment(self.rows[own], self.weight[own], gate, up)
        if len(own) < MAX_EXPERT_ROWS:
            other = _spread(len(self.rows), PRIOR_SAMPLE)
            prior = iq_encode.down_moment(self.rows[other], self.weight[other], gate, up)
            energy = np.trace(prior)
            # The prior rows get the mean energy of the expert's own ones.
            scale = np.trace(moment) / (len(own) * energy) if len(own) else 1 / energy
            moment += PRIOR_ROWS * scale * prior
        # A unit that is never active in any row still needs a nonzero diagonal.
        moment[np.diag_indices(INTERMEDIATE)] += 1e-9 * np.trace(moment) / INTERMEDIATE
        sparse = HALF_ROWS / (HALF_ROWS + len(own))
        return iq_encode.correlation_factor(moment, DOWN_DAMPING + SPARSE_DAMPING * sparse)


def _spread(count: int, limit: int) -> np.ndarray:
    """At most `limit` indices spread evenly over `count`."""
    return np.arange(count) if count <= limit else np.arange(limit) * count // limit


def row_weights(
    workloads: np.ndarray, kinds: np.ndarray, shares: dict[str, float], layer: int
) -> np.ndarray:
    """Weight of every captured row at `layer`; the rows of workloads without a share get none."""
    context = kinds == "context"
    prompt = CONTEXT_SHARE if layer < REPLAY_LAYER else 0.0
    weight = np.zeros(len(workloads))
    for name, share in shares.items():
        for rows, part in ((~context, 1 - prompt), (context, prompt)):
            mine = rows & (workloads == name)
            if mine.any():
                weight[mine] = share * part / mine.sum()
    return weight * np.count_nonzero(weight) / weight.sum()


def build_layer(capture: Path, output: Path, layer: int, row_weight: np.ndarray) -> dict[str, str]:
    """Write one layer from the capture and return its files' SHA-256; rows of weight 0 are left
    out entirely."""
    with np.load(capture / f"L{layer:02d}.npz") as data:
        rows, row, expert = data["x"], data["tok"], data["exp"]
    if rows.shape != (len(row_weight), HIDDEN) or rows.dtype != np.uint16:
        raise ValueError(f"layer {layer}: the inputs do not match the sessions")
    if (np.diff(expert) < 0).any():
        raise ValueError(f"layer {layer}: routes are not grouped by expert")
    kept = row_weight > 0
    routed = kept[row]
    renumbered = np.cumsum(kept) - 1
    folder = output / f"layer-{layer:02d}"
    folder.mkdir()
    np.save(folder / "inputs.npy", rows[kept])
    weight = row_weight[kept].astype(np.float32)
    np.save(folder / "weight.npy", weight)
    np.save(folder / "order.npy", renumbered[row[routed]].astype(np.int32))
    counts = np.bincount(expert[routed], minlength=SOURCE_EXPERTS)
    np.save(folder / "offsets.npy", np.concatenate(([0], np.cumsum(counts))).astype(np.int64))
    moment = iq_encode.input_moment(rows[kept], weight)
    np.save(folder / "gate_up.npy", iq_encode.correlation_factor(moment, GATE_UP_DAMPING))
    digests = {}
    for path in sorted(folder.iterdir()):
        with path.open("rb") as stream:
            name = str(path.relative_to(output))
            digests[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return digests


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="create-only directory")
    parser.add_argument(
        "--exclude-session", type=int, action="append", default=[], help="index in sessions.json"
    )
    parser.add_argument(
        "--share",
        action="append",
        required=True,
        metavar="WORKLOAD=SHARE",
        help="the workload's share of the weight, once for each workload of the kept sessions",
    )
    parser.add_argument("--layers", type=int, nargs="+", default=range(LAYERS))
    parser.add_argument("--threads", type=int, default=4, help="layers built at once")
    args = parser.parse_args()
    sessions = json.loads((args.capture / "sessions.json").read_text())
    workloads = np.repeat([name for name, _ in sessions], [rows for _, rows in sessions])
    session = np.repeat(np.arange(len(sessions)), [rows for _, rows in sessions])
    kinds = np.array(json.loads((args.capture / "kinds.json").read_text()))
    if len(kinds) != len(session):
        parser.error("kinds.json does not match sessions.json")
    kept = ~np.isin(session, args.exclude_session)
    shares = {name: float(value) for name, value in (item.split("=") for item in args.share)}
    if set(shares) != set(workloads[kept].tolist()) or min(shares.values()) < 0:
        parser.error(f"--share must name exactly {sorted(set(workloads[kept].tolist()))}")

    def build(layer):
        weight = row_weights(np.where(kept, workloads, ""), kinds, shares, layer)
        return build_layer(args.capture, args.output, layer, weight)

    os.umask(0o077)
    args.output.mkdir(parents=True)
    digests = {}
    with ThreadPoolExecutor(args.threads) as pool:
        for done, built in enumerate(pool.map(build, args.layers), start=1):
            digests |= built
            print(f"{done} of {len(args.layers)} layers", flush=True)
    # Written last: its presence marks a complete directory.
    record = {
        "sessions": [
            [index, *entry]
            for index, entry in enumerate(sessions)
            if index not in args.exclude_session
        ],
        "shares": shares,
        "context_share": CONTEXT_SHARE,
        "replay_layer": REPLAY_LAYER,
        "gate_up_damping": GATE_UP_DAMPING,
        "files": digests,
    }
    (args.output / "statistics.json").write_text(json.dumps(record))


if __name__ == "__main__":
    main()
