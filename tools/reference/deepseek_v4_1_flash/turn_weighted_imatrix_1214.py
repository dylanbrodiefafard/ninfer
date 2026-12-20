"""Reweight a sealed max-profile imatrix's turn-control anchors from recollected partitions.

The sealed collector writes O + 4T: ordinary rows O plus the 601 owned turn-control anchors T
at weight four. `calibrate_1214_max_partitions.py` recollects O and T separately under the same
frozen inputs. This tool first proves those partitions are the sealed collection's: integer
supports must satisfy O_n + 4 T_n = sealed counts exactly, and FP32(O + 4T) must match the
sealed sums to within GPU FP64 reduction-order noise. It then writes O + w T with counts
O_n + w T_n and chunk size (ordinary rows) + w * 601, under the same dataset name so the pinned
packer and llama-quantize read it unchanged. The receipt binds the sealed imatrix it reproduced.
"""

import argparse
import hashlib
import json
from pathlib import Path

import gguf
import numpy as np
from extras_audit_1214 import IMATRIX, MAX_RECIPE
from max_audit_1214 import TURN_ROWS, TURN_WEIGHT
from tools.reference.deepseek_v4_1_flash.measure_stats import write_imatrix

OUTPUT = "imatrix-turn-weighted.gguf"
RECEIPT = "turn-weighted.receipt.json"
# FP64 sums from different GPU accumulation orders agree far below one FP32 ulp; a mismatch
# above this is a different collection, not reduction noise.
RELATIVE_TOLERANCE = 1e-5


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reweight(collection, partitions_run, weight, out):
    sealed_path = collection / IMATRIX
    sealed_sha = digest(sealed_path)
    seal = json.loads((partitions_run / "partitions.seal.json").read_bytes())
    archive_path = partitions_run / "worker/partitions.npz"
    if digest(archive_path) != seal["partitions_sha256"]:
        raise ValueError("partition archive differs from its seal")
    receipt = json.loads((partitions_run / "worker/partitions.receipt.json").read_bytes())
    reader = gguf.GGUFReader(sealed_path)
    fields = reader.fields
    if (
        fields["imatrix.datasets"].contents() != [MAX_RECIPE]
        or fields["imatrix.chunk_size"].contents() != receipt["imatrix_rows"]
    ):
        raise ValueError("partitions were collected for a different max-profile recipe or fit")
    sealed = {t.name: t.data for t in reader.tensors}
    archive = {}
    worst = 0.0
    with np.load(archive_path) as parts:
        names = {key.rsplit(".", 1)[0] for key in parts.files}
        if {n + suffix for n in names for suffix in (".in_sum2", ".counts")} != set(sealed):
            raise ValueError("partition tensors differ from the sealed imatrix")
        for name in sorted(names):
            sums, counts = parts[name + ".sums"], parts[name + ".counts"]
            ordinary, turn = sums
            reproduced = (ordinary + TURN_WEIGHT * turn).astype(np.float32)
            if not np.array_equal(
                counts[0] + TURN_WEIGHT * counts[1], sealed[name + ".counts"].astype(np.int64)
            ):
                raise ValueError(f"{name}: partition supports do not reproduce the sealed counts")
            reference = sealed[name + ".in_sum2"].reshape(reproduced.shape)
            error = np.abs(reproduced - reference) / np.maximum(np.abs(reference), 1e-30)
            worst = max(worst, float(error.max()))
            if worst > RELATIVE_TOLERANCE:
                raise ValueError(f"{name}: partition sums do not reproduce the sealed imatrix")
            archive[name] = (
                (ordinary + weight * turn).astype(np.float32),
                (counts[0] + weight * counts[1]).astype(np.float32),
            )
    ordinary_rows = receipt["counted_rows"] - TURN_ROWS
    rows = ordinary_rows + weight * TURN_ROWS
    out.mkdir(mode=0o700)
    write_imatrix(out / OUTPUT, archive, rows, dataset=MAX_RECIPE)
    result = dict(
        sealed_imatrix_sha256=sealed_sha,
        partitions_sha256=seal["partitions_sha256"],
        partitions_seal_sha256=digest(partitions_run / "partitions.seal.json"),
        turn_rows=TURN_ROWS,
        sealed_turn_weight=TURN_WEIGHT,
        turn_weight=weight,
        imatrix_rows=rows,
        anchor_row_share=weight * TURN_ROWS / rows,
        reproduction_max_relative_error=worst,
        imatrix_sha256=digest(out / OUTPUT),
    )
    if digest(sealed_path) != sealed_sha:
        raise ValueError("sealed imatrix changed while reweighting")
    (out / RECEIPT).write_text(json.dumps(result, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, required=True, help="sealed collection run")
    parser.add_argument("--partitions", type=Path, required=True, help="sealed partition run")
    parser.add_argument("--turn-weight", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.turn_weight < 1:
        parser.error("the turn-control weight must be a positive integer")
    reweight(args.collection, args.partitions, args.turn_weight, args.out)


if __name__ == "__main__":
    main()
