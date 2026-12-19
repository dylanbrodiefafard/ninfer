"""Collect native IQ importance under the final protected S-fill router and v4 fit."""

import argparse
import importlib.util
import json
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from calibrate_1214_code import collect_sweep
from collect_1214_code import seal
from extras_audit_1214 import MAX_RECIPE, PRIVATE_ROOT, worker_receipt
from max_audit_1214 import CONSUMER, MASK, TURN_ROWS, TURN_WEIGHT, max_inputs
from tools.reference.deepseek_v4_1_flash.measure_forward import EXPERTS
from tools.reference.deepseek_v4_1_flash.measure_io import PageReads, Timing
from tools.reference.deepseek_v4_1_flash.measure_math import ExpertDecode
from tools.reference.deepseek_v4_1_flash.measure_native_routing import (
    FULL_GROUPS,
    REPLAY_ONLY,
    calibration_input,
)
from tools.reference.deepseek_v4_1_flash.measure_reasoning_source import (
    CACHE,
    RAM,
    TILE,
    host_ram_plan,
)
from tools.reference.deepseek_v4_1_flash.measure_stats import Importance, write_imatrix
from tools.reference.deepseek_v4_1_flash.measure_watchdog import HEARTBEAT_ENV
from tools.reference.deepseek_v4_1_flash.measure_weights import ReadFiles, Source, read_keep

from tools.reference.deepseek_v4_1_flash import measure_1214 as base
from tools.reference.deepseek_v4_1_flash.engram import build_compressed_token_map, derive_constants


def population(calibration, audited_rows):
    spec = importlib.util.spec_from_file_location(
        "tools.reference.deepseek_v4_1_flash.turn_control_1214", MASK
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    labels = calibration.labels
    counted = (labels != REPLAY_ONLY) & (labels % len(FULL_GROUPS) != 0)
    if counted.sum() != audited_rows:
        raise ValueError("collector row count differs from the audited v4 fit")
    # Use the two accumulator partitions for ordinary and exact turn-control input rows.
    # Capture each owned anchor once; apply its explicit weight to sums and support after replay.
    population = np.where(counted, 0, -1).astype(np.int8)
    support = dict.fromkeys(
        ("eot_after_visible", "eot_after_tool", "think_close", "dsml_start", "final_answer_start"),
        0,
    )
    for session, (row, path, bits, preceding, _ids, transitions) in zip(
        calibration.sessions, module.masks("calibration"), strict=True
    ):
        if path != session.path or row["length"] != session.length or len(bits) != session.length:
            raise ValueError("turn-control mask differs from calibration replay coordinates")
        span = population[session.offset : session.offset + session.length]
        if np.any(span[bits != 0] < 0):
            raise ValueError("turn-control anchor lies outside the audited fit population")
        span[bits != 0] = 1
        eot = (bits & 1) != 0
        support["eot_after_visible"] += int(
            np.count_nonzero(eot & (preceding == module.Role.ASSISTANT_TEXT))
        )
        support["eot_after_tool"] += int(
            np.count_nonzero(eot & (preceding == module.Role.ASSISTANT_TOOL_CALL))
        )
        support["think_close"] += int(np.count_nonzero(bits & 2))
        support["dsml_start"] += int(np.count_nonzero(bits & 8))
        support["final_answer_start"] += int(np.count_nonzero(transitions & module.FINAL_ANSWER))
    if np.count_nonzero(population == 1) != TURN_ROWS:
        raise ValueError("the audited fit must cover all exact turn-control rows")
    return population, support


def publish(out, stats, keep, population, anchor_support, inputs):
    rows = int(np.count_nonzero(population >= 0))
    expected = np.array([rows - TURN_ROWS, TURN_ROWS]) * base.ref.TOP_K
    coverage = []
    for layer, ids in enumerate(keep):
        gate, up, down = (f"blk.{layer}.{part}" for part in EXPERTS)
        counts = stats[gate][1]
        if (
            counts.shape != (2, len(ids))
            or not np.array_equal(counts, stats[down][1])
            or not np.array_equal(counts.sum(axis=1), expected)
        ):
            raise ValueError(f"layer {layer}: incorrect six-route fit/turn-control support")
        stats[up] = stats[gate]
        coverage.append(counts.tolist())
    archive = {}
    # Gate and up share the same measurements. Scale each named plane out of place.
    weighted = {
        name: tuple(np.stack((a, TURN_WEIGHT * b)) for a, b in values)
        for name, values in stats.items()
    }
    support = Importance.report(weighted, archive)
    imatrix = out / "imatrix-llama-collector.gguf"
    write_imatrix(imatrix, archive, inputs["imatrix_rows"], dataset=MAX_RECIPE)
    (out / "support.json").write_text(
        json.dumps(
            {
                "ordinary_and_turn_routes": coverage,
                "anchor_rows": anchor_support,
                "weighted_anchor_rows": {key: TURN_WEIGHT * n for key, n in anchor_support.items()},
                "support": support,
            }
        )
        + "\n"
    )
    (out / "extras.receipt.json").write_text(json.dumps(worker_receipt(inputs, imatrix)) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("source", "keep", "manifest", "audit-receipt", "out", "freeze", "native-keep"):
        parser.add_argument("--" + opt, type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--print-peak-ram-bytes", action="store_true")
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--seal-only", action="store_true")
    args = parser.parse_args()
    root = PRIVATE_ROOT.resolve(strict=True)
    if args.seal_only and args.out:
        seal(root, args.out, consumer=CONSUMER)
        return
    if not all((args.source, args.keep, args.manifest, args.audit_receipt, args.out)):
        parser.error("collection requires source, keep, manifest, audit receipt and output")
    if not (args.dry_run or args.print_peak_ram_bytes or os.environ.get(HEARTBEAT_ENV)):
        raise ValueError("calibration requires the off-hours GPU watchdog")
    keep = read_keep(args.keep, max_experts=320)
    core = read_keep(args.manifest.parents[1] / "v4-candidates/keeps/cal1.json", max_experts=192)
    if any(not set(a) <= set(b) for a, b in zip(core, keep, strict=True)):
        raise ValueError("max keep must contain the cal1 core")
    if not args.dry_run and not (args.freeze and args.native_keep):
        parser.error("collection requires the frozen inputs and native overlay")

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

    # Before step zero, dry-run the audited router/replay without claiming a final freeze.
    if args.dry_run and args.freeze is None:
        from extras_audit_1214 import validated_inputs

        inputs = validated_inputs(root, args.audit_receipt, args.source, args.manifest, keep)
        inputs["imatrix_rows"] = inputs["counted_rows"] + (TURN_WEIGHT - 1) * TURN_ROWS
    else:
        inputs = bound_inputs()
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
                        "turn_weight": TURN_WEIGHT,
                        "anchor_rows": anchor_support,
                        "imatrix_rows": inputs["imatrix_rows"],
                        "ram_sweeps": [s.tokens for s in plan],
                    }
                )
            )
            return
        base.check_source(source, range(base.ref.N_LAYERS))
        device = base.gated_device()
        args.out.mkdir(mode=0o700)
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
        if bound_inputs() != inputs:
            raise ValueError("audited collection inputs changed during the sweep")
        publish(args.out, stats, keep, membership, anchor_support, inputs)


if __name__ == "__main__":
    main()
