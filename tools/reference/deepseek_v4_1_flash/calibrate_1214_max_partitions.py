"""Recollect a sealed max-profile imatrix with its ordinary and turn-control partitions apart.

The sealed collector (`calibrate_1214_max.py`, hash-bound by every max-profile receipt) publishes
only the combined importance O + 4T. This worker replays the same audited inputs under the same
frozen keep and overlay with the same sweep code, and writes the unweighted FP64 partitions so a
different turn-control weight can be applied on the CPU. `turn_weighted_imatrix_1214.py`
validates the partitions by reproducing the sealed combined imatrix before it reweights.

`--donor` names the sealed collection run being repeated. Before any GPU work, and again before
publication, its watchdog seal and worker receipt must verify and its bound inputs must equal
this replay's: same audited fit, source, manifest, ordered keep, freeze, overlay, collector,
turn mask and measurement revision. Each partition's routed counts must also equal the donor's
separately recorded ordinary and turn-control route counts (`support.json`).

Outputs in `--out`: `partitions.npz` (per routed tensor `<name>.sums`, FP64 `[2, slots, columns]`,
and `<name>.counts`, int64 `[2, slots]`; partition 0 is ordinary rows, 1 is owned anchors, each
anchor counted once), `partitions.receipt.json` (the bound inputs, the donor receipt and imatrix SHA-256 values and
the archive SHA-256), and
after the watchdog passes, `partitions.seal.json`.
"""

import argparse
import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from calibrate_1214_code import collect_sweep
from calibrate_1214_max import population
from extras_audit_1214 import IMATRIX, PRIVATE_ROOT, WORKER_RECEIPT, verify_collection
from max_audit_1214 import CONSUMER, TURN_ROWS, max_inputs
from tools.reference.deepseek_v4_1_flash.measure_forward import EXPERTS
from tools.reference.deepseek_v4_1_flash.measure_io import PageReads, Timing
from tools.reference.deepseek_v4_1_flash.measure_math import ExpertDecode
from tools.reference.deepseek_v4_1_flash.measure_native_routing import calibration_input
from tools.reference.deepseek_v4_1_flash.measure_reasoning_source import (
    CACHE,
    RAM,
    TILE,
    host_ram_plan,
)
from tools.reference.deepseek_v4_1_flash.measure_watchdog import HEARTBEAT_ENV
from tools.reference.deepseek_v4_1_flash.measure_weights import ReadFiles, Source, read_keep

from tools.reference.deepseek_v4_1_flash import measure_1214 as base
from tools.reference.deepseek_v4_1_flash.engram import build_compressed_token_map, derive_constants

ARCHIVE = "partitions.npz"
RECEIPT = "partitions.receipt.json"
SEAL = "partitions.seal.json"
WATCHDOG = "watchdog/watchdog.json"


def private_tree(root, path):
    """Return `path` if it and everything beneath it are real, non-symlink private entries.

    Fixed child names (seals, receipts, archives) are opened beneath a checked run directory,
    so a symlink anywhere below it could redirect a read outside the private root.
    """
    path = Path(os.path.abspath(path))
    if (
        not path.is_relative_to(root)
        or path == root
        or os.path.realpath(path) != str(path)
        or path.is_symlink()
    ):
        raise ValueError(f"{path}: private inputs must be real paths under the private root")
    for directory, names, files in os.walk(path):
        for name in (*names, *files):
            if os.path.islink(os.path.join(directory, name)):
                raise ValueError(f"{directory}/{name}: private inputs may not be symlinks")
    return path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def donor_binding(root, args, keep, inputs):
    """Verify the donor's seal and that it collected exactly this replay's bound inputs."""

    donor = private_tree(root, args.donor)
    verify_collection(
        root,
        args.audit_receipt,
        args.source,
        args.manifest,
        keep,
        donor,
        donor / IMATRIX,
        inputs_for=lambda *call: max_inputs(
            *call, freeze=args.freeze, native_keep=args.native_keep
        ),
        consumer=CONSUMER,
    )
    receipt = json.loads((donor / WORKER_RECEIPT).read_bytes())
    if {k: v for k, v in receipt.items() if k != "imatrix_sha256"} != inputs:
        raise ValueError("replay inputs differ from the donor's sealed collection receipt")
    routes = json.loads((donor / "worker/support.json").read_bytes())["ordinary_and_turn_routes"]
    return (
        dict(
            donor_run=str(donor),
            donor_receipt_sha256=digest(donor / WORKER_RECEIPT),
            donor_imatrix_sha256=receipt["imatrix_sha256"],
        ),
        routes,
    )


def publish(out, stats, keep, membership, inputs, routes):
    """Check six-route support per partition and write the unweighted partitions."""
    rows = int(np.count_nonzero(membership >= 0))
    expected = np.array([rows - TURN_ROWS, TURN_ROWS]) * base.ref.TOP_K
    arrays = {}
    for layer, ids in enumerate(keep):
        gate, up, down = (f"blk.{layer}.{part}" for part in EXPERTS)
        counts = stats[gate][1]
        if (
            counts.shape != (2, len(ids))
            or not np.array_equal(counts, stats[down][1])
            or not np.array_equal(counts.sum(axis=1), expected)
        ):
            raise ValueError(f"layer {layer}: incorrect six-route fit/turn-control support")
        if counts.tolist() != routes[layer]:
            raise ValueError(f"layer {layer}: partition routes differ from the donor's routes")
        # Gate and up read the same routed input, exactly as the sealed collector records them.
        stats[up] = stats[gate]
    for name, (sums, counts) in stats.items():
        if not np.isfinite(sums).all():
            raise FloatingPointError(f"{name}: non-finite partition sums")
        arrays[name + ".sums"] = sums.astype(np.float64)
        arrays[name + ".counts"] = counts.astype(np.int64)
    staged = out / (ARCHIVE + ".partial")
    with staged.open("xb") as stream:
        np.savez(stream, **arrays)
    staged.rename(out / ARCHIVE)
    receipt = dict(inputs, partitions_sha256=digest(out / ARCHIVE))
    (out / RECEIPT).write_text(json.dumps(receipt, sort_keys=True) + "\n")


def seal(run):
    """Bind the partitions to a zero-exit watchdog report; refuse any other outcome."""
    watchdog = run / WATCHDOG
    if json.loads(watchdog.read_bytes())["exit_status"] != 0:
        raise ValueError("partition collector did not pass the measurement watchdog")
    worker = run / "worker"
    receipt = json.loads((worker / RECEIPT).read_bytes())
    if receipt["partitions_sha256"] != digest(worker / ARCHIVE):
        raise ValueError("partition receipt does not bind its archive")
    with (run / SEAL).open("x") as stream:
        json.dump(
            dict(
                watchdog_sha256=digest(watchdog),
                receipt_sha256=digest(worker / RECEIPT),
                partitions_sha256=receipt["partitions_sha256"],
            ),
            stream,
            sort_keys=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in (
        "source",
        "keep",
        "manifest",
        "audit-receipt",
        "out",
        "freeze",
        "native-keep",
        "donor",
    ):
        parser.add_argument("--" + opt, type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--print-peak-ram-bytes", action="store_true")
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--seal-only", action="store_true")
    args = parser.parse_args()
    root = PRIVATE_ROOT.resolve(strict=True)
    if args.seal_only:
        # The launcher passes the run directory; the worker wrote into its `worker` child.
        seal(private_tree(root, args.out))
        return
    if not all(
        (
            args.source,
            args.keep,
            args.manifest,
            args.audit_receipt,
            args.out,
            args.freeze,
            args.native_keep,
            args.donor,
        )
    ):
        parser.error("partition collection requires every frozen collection input")
    if not (args.dry_run or args.print_peak_ram_bytes or os.environ.get(HEARTBEAT_ENV)):
        raise ValueError("calibration requires the off-hours GPU watchdog")
    keep = read_keep(args.keep, max_experts=320)

    def bound_inputs():
        return max_inputs(
            root,
            args.audit_receipt,
            args.source,
            args.manifest,
            keep,
            freeze=args.freeze,
            native_keep=args.native_keep,
        )

    inputs = bound_inputs()
    donor, routes = donor_binding(root, args, keep, inputs)
    calibration = calibration_input(args.manifest)
    plan = list(base.sweeps(calibration.sessions, 1, RAM, TILE))
    if any(sweep.disk for sweep in plan):
        raise ValueError("max calibration requires RAM-only sweeps")
    with ReadFiles() as files:
        source = Source(args.source, files)
        if args.print_peak_ram_bytes:
            print(sum(host_ram_plan(source, plan).values()))
            return
        membership, anchor_support = population(calibration, inputs["counted_rows"])
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "fit_rows": inputs["counted_rows"],
                        "turn_rows": TURN_ROWS,
                        "anchor_rows": anchor_support,
                        "donor_receipt_sha256": donor["donor_receipt_sha256"],
                        "ram_sweeps": [s.tokens for s in plan],
                    }
                )
            )
            return
        base.check_source(source, range(base.ref.N_LAYERS))
        device = base.gated_device()
        from tools.reference.deepseek_v4_1_flash import manifest_audit_1214 as gate

        private_tree(root, args.out.parent)
        gate.private_path(root, args.out).mkdir(mode=0o700)
        token_map, _ = build_compressed_token_map(args.source / "tokenizer.json")
        constants = derive_constants(np.asarray(token_map, dtype=np.int64))
        stats = {}
        with torch.inference_mode(), ExitStack() as stack:
            timing = Timing(device)
            pages = PageReads(stack, timing, CACHE, ())
            decode = ExpertDecode(device)
            for sweep in plan:
                collect_sweep(
                    source, sweep, membership, keep, constants, timing, pages, decode, stats
                )
        if bound_inputs() != inputs or donor_binding(root, args, keep, inputs)[0] != donor:
            raise ValueError("audited collection inputs changed during the sweep")
        publish(args.out, stats, keep, membership, {**inputs, **donor}, routes)


if __name__ == "__main__":
    main()
