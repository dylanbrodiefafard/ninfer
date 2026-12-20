"""Reweight a sealed max-profile imatrix's turn-control anchors from recollected partitions.

The sealed collector writes O + 4T: ordinary rows O plus the 601 owned turn-control anchors T
at weight four. `calibrate_1214_max_partitions.py` recollects O and T separately under the same
frozen inputs. This tool first proves those partitions are the sealed collection's: integer
supports must satisfy O_n + 4 T_n = sealed counts exactly, and FP32(O + 4T) must match the
sealed sums to within GPU FP64 reduction-order noise. It then writes O + w T with counts
O_n + w T_n and chunk size (ordinary rows) + w * 601, under the same dataset name so the pinned
packer and llama-quantize read it unchanged. The receipt binds the sealed imatrix it reproduced.

Before any arithmetic the partition run must be the one its seal names: a zero-exit watchdog
report, the worker receipt and the archive, each by SHA-256. The worker receipt must name the
`--collection` run, whose own watchdog seal must verify, and bind exactly that donor's sealed
inputs, receipt and imatrix. Every partition and sealed value must be finite. Reproduction of
O + 4T and of the donor's separate route counts is a consistency check, not an independent proof
of the split: a compensating change of O by -4D and T by +D preserves the sealed statistic. The
evidence for the split is the replay itself, bound to the same inputs, code and sweep plan.
Every input and output lies under the private root.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import gguf
import numpy as np
from calibrate_1214_max_partitions import private_tree
from extras_audit_1214 import IMATRIX, MAX_RECIPE, PRIVATE_ROOT, WORKER_RECEIPT, verify_collection
from max_audit_1214 import CONSUMER, TURN_ROWS, TURN_WEIGHT
from tools.reference.deepseek_v4_1_flash.measure_stats import write_imatrix

OUTPUT = "imatrix-turn-weighted.gguf"
RECEIPT = "turn-weighted.receipt.json"
# Keys the partition worker adds to the donor's bound inputs.
PARTITION_KEYS = {"donor_run", "donor_receipt_sha256", "donor_imatrix_sha256", "partitions_sha256"}
# FP64 sums from different GPU accumulation orders agree far below one FP32 ulp; a mismatch
# above this is a different collection, not reduction noise.
RELATIVE_TOLERANCE = 1e-5


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sealed_partitions(root, collection, partitions_run):
    """Return the partition receipt after checking its seal and its binding to the donor."""
    seal = json.loads((partitions_run / "partitions.seal.json").read_bytes())
    watchdog = partitions_run / "watchdog/watchdog.json"
    receipt_path = partitions_run / "worker/partitions.receipt.json"
    archive_path = partitions_run / "worker/partitions.npz"
    receipt = json.loads(receipt_path.read_bytes())
    if (
        digest(watchdog) != seal["watchdog_sha256"]
        or json.loads(watchdog.read_bytes())["exit_status"] != 0
        or digest(receipt_path) != seal["receipt_sha256"]
        or digest(archive_path) != seal["partitions_sha256"]
        or receipt["partitions_sha256"] != seal["partitions_sha256"]
    ):
        raise ValueError("partition run differs from its watchdog seal")
    donor = json.loads((collection / WORKER_RECEIPT).read_bytes())
    donor_inputs = {k: v for k, v in donor.items() if k != "imatrix_sha256"}
    # The donor's own watchdog seal must bind its receipt and imatrix.
    verify_collection(
        root,
        None,
        None,
        None,
        None,
        collection,
        collection / IMATRIX,
        inputs_for=lambda *_: donor_inputs,
        consumer=CONSUMER,
    )
    if (
        receipt["donor_run"] != str(collection)
        or receipt["donor_receipt_sha256"] != digest(collection / WORKER_RECEIPT)
        or receipt["donor_imatrix_sha256"] != donor["imatrix_sha256"]
        or {k: v for k, v in receipt.items() if k not in PARTITION_KEYS} != donor_inputs
    ):
        raise ValueError("partitions were not collected from the sealed donor's inputs")
    return receipt, archive_path


def reweight(collection, partitions_run, weight, out):
    from tools.reference.deepseek_v4_1_flash import manifest_audit_1214 as gate

    root = PRIVATE_ROOT.resolve(strict=True)
    collection, partitions_run = (private_tree(root, p) for p in (collection, partitions_run))
    out = gate.private_path(root, out)
    if os.path.realpath(out.parent) != str(out.parent):
        raise ValueError("the reweighted output must be a real path under the private root")
    sealed_path = collection / IMATRIX
    sealed_sha = digest(sealed_path)
    receipt, archive_path = sealed_partitions(root, collection, partitions_run)
    if receipt["donor_imatrix_sha256"] != sealed_sha:
        raise ValueError("sealed imatrix differs from the donor receipt")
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
            reference = sealed[name + ".in_sum2"]
            sealed_counts = sealed[name + ".counts"]
            if not all(np.isfinite(a).all() for a in (sums, reference, sealed_counts)):
                raise FloatingPointError(f"{name}: non-finite partition or sealed statistics")
            ordinary, turn = sums
            reproduced = (ordinary + TURN_WEIGHT * turn).astype(np.float32)
            if not np.array_equal(
                counts[0] + TURN_WEIGHT * counts[1], sealed_counts.astype(np.int64)
            ):
                raise ValueError(f"{name}: partition supports do not reproduce the sealed counts")
            reference = reference.reshape(reproduced.shape)
            error = float(
                (np.abs(reproduced - reference) / np.maximum(np.abs(reference), 1e-30)).max()
            )
            if not error <= RELATIVE_TOLERANCE:
                raise ValueError(f"{name}: partition sums do not reproduce the sealed imatrix")
            worst = max(worst, error)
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
        partitions_sha256=receipt["partitions_sha256"],
        partitions_receipt_sha256=digest(partitions_run / "worker/partitions.receipt.json"),
        donor_receipt_sha256=receipt["donor_receipt_sha256"],
        partitions_seal_sha256=digest(partitions_run / "partitions.seal.json"),
        turn_rows=TURN_ROWS,
        sealed_turn_weight=TURN_WEIGHT,
        turn_weight=weight,
        imatrix_rows=rows,
        anchor_row_share=weight * TURN_ROWS / rows,
        reproduction_max_relative_error=worst,
        imatrix_sha256=digest(out / OUTPUT),
    )
    if (
        digest(sealed_path) != sealed_sha
        or sealed_partitions(root, collection, partitions_run)[0] != receipt
    ):
        raise ValueError("sealed inputs changed while reweighting")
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
