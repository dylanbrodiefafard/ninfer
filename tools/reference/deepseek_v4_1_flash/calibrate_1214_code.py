"""Collect the v4 code profile's native IQ importance, using the audited measurement checkout.

Run as a file with deepseek-1214-measure first on PYTHONPATH. The watchdog must own the GPU
window. The output contains only aggregate importance, support, and numeric provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tools.reference.deepseek_v4_1_flash.measure_forward import (
    EXPERTS,
    Block,
    LayerWeights,
    moe_tile,
)
from tools.reference.deepseek_v4_1_flash.measure_io import PageReads, SpoolRing, Timing
from tools.reference.deepseek_v4_1_flash.measure_math import ExpertDecode
from tools.reference.deepseek_v4_1_flash.measure_native_routing import (
    FULL_GROUPS,
    REPLAY_ONLY,
    calibration_input,
)
from tools.reference.deepseek_v4_1_flash.measure_reasoning_source import (
    CACHE,
    CHUNK,
    RAM,
    TILE,
    host_ram_plan,
)
from tools.reference.deepseek_v4_1_flash.measure_stats import Importance, merge_stats, write_imatrix
from tools.reference.deepseek_v4_1_flash.measure_watchdog import HEARTBEAT_ENV, note_progress
from tools.reference.deepseek_v4_1_flash.measure_weights import (
    ReadFiles,
    Source,
    layer_suffixes,
    read_keep,
)

from tools.reference.deepseek_v4_1_flash import forward as ref
from tools.reference.deepseek_v4_1_flash import measure_1214 as base
from tools.reference.deepseek_v4_1_flash.engram import build_compressed_token_map, derive_constants

RECIPE = "1214-v4-code-counted-llama-collector-unweighted-down-v1"
KEEP_DIGEST = "a555b610fff6ff33c4774db47aea2eeecd49eb2a8a6e5e634ad68b5ba37bf081"
INDEX = "model.safetensors.index.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class RoutedImportance(Importance):
    def record(self, *_):
        # The encoded core and dense matrices are copied from cal1.
        pass

    def grouped(self, name, x, slots, nslots, valid, half):
        super().grouped(name, x, slots, nslots, valid & (half >= 0), half == 0)


class UnusedWeightedDown:
    def grouped(self, *_):
        # The cal1 llama-collector down statistic uses the unweighted SwiGLU input.
        pass


def collect_sweep(source, sweep, half, keep, constants, timing, pages, decode, stats):
    device = timing.device
    options = SimpleNamespace(chunk=CHUNK)
    half = half[sweep.offset : sweep.offset + sweep.tokens]
    with ExitStack() as stack:
        ring = SpoolRing(stack, device, timing)
        state = base.Spool(stack, None, "pruned", ring, sweep.tokens)
        lookahead = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        base.initialize(sweep.sessions, {"pruned": state}, source, None, CHUNK, device, {})
        ring.settle()
        timing.settle()
        note_progress()
        for layer, ids in enumerate(keep):
            start = time.monotonic()
            bank = LayerWeights(source, None, layer, ids, False, device, decode)
            for suffix in layer_suffixes(layer):
                bank.dense(suffix, False)
            if layer in ref.ENGRAM_LAYERS:
                bank.dense("engram_gate.weight", False)
            importance = RoutedImportance(device)
            block = Block(
                bank,
                "pruned",
                importance=importance,
                weighted=UnusedWeightedDown(),
                timed=timing.span,
            )
            finite = torch.ones((), device=device, dtype=torch.bool)
            batches = (tile for group in sweep.groups for tile in base.tiles(group, CHUNK, TILE))

            def queue(windows, layer):
                if windows and layer in ref.ENGRAM_LAYERS:
                    return lookahead.submit(
                        base.engram_tile, windows, layer, source, None, constants, pages
                    )
                return None

            carry = None
            windows = next(batches)
            ready = queue(windows, layer)
            while windows:
                encoded = ready.result() if ready is not None else None
                following = next(batches, None)
                ready = queue(following, layer)
                carry, tile = base.layer_tile(state, block, windows, carry, encoded, options)
                tile.routes.base = torch.from_numpy(
                    np.concatenate([half[w.offset : w.offset + w.rows] for w in windows])
                ).to(device, non_blocking=True)
                moe_tile([tile.routes])
                base.publish_tile(state, windows, tile, finite)
                del tile, encoded
                windows = following
            ring.settle()
            timing.settle()
            if not finite:
                raise FloatingPointError(f"layer {layer}: non-finite residual")
            layer_stats = {}
            importance.collect(layer_stats)
            merge_stats(stats, layer_stats)
            del block, bank, importance
            note_progress()
            print(f"layer {layer:02d}: {time.monotonic() - start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("source", "keep", "manifest", "audit-receipt", "out"):
        parser.add_argument("--" + opt, required=True, type=Path)
    parser.add_argument("--print-peak-ram-bytes", action="store_true")
    args = parser.parse_args()
    source_dir = args.source.resolve(strict=True)
    manifest = args.manifest.resolve(strict=True)
    audit = json.loads(args.audit_receipt.read_text())
    index_digest = digest(source_dir / INDEX)
    if (
        audit["checkpoint_id"] != "1214"
        or not audit["summary"]["passed"]
        or audit["bindings"].get(str(manifest)) != digest(manifest)
        or audit["checkpoint"].get(INDEX) != index_digest
    ):
        raise ValueError("calibration audit does not bind the manifest and 1214 checkpoint")
    keep = read_keep(args.keep, max_experts=224)
    if hashlib.sha256(np.concatenate(keep, dtype="<i4")).hexdigest() != KEEP_DIGEST:
        raise ValueError("expected the measured v4 +1.5 GB code keep")
    if not args.print_peak_ram_bytes and not os.environ.get(HEARTBEAT_ENV):
        raise ValueError("calibration requires the off-hours GPU watchdog")
    calibration = calibration_input(manifest)
    plan = list(base.sweeps(calibration.sessions, 1, RAM, TILE))
    if any(sweep.disk for sweep in plan):
        raise ValueError("code calibration requires RAM-only sweeps")
    with ReadFiles() as files:
        source = Source(source_dir, files)
        if args.print_peak_ram_bytes:
            print(sum(host_ram_plan(source, plan).values()))
            return
        base.check_source(source, range(ref.N_LAYERS))
        device = base.gated_device()
        args.out.mkdir(mode=0o700)
        token_map, _ = build_compressed_token_map(source_dir / "tokenizer.json")
        constants = derive_constants(np.asarray(token_map, dtype=np.int64))
        counted = calibration.labels != REPLAY_ONLY
        half = np.where(counted, calibration.labels.astype(np.int16) // len(FULL_GROUPS), -1)
        stats = {}
        with torch.inference_mode(), ExitStack() as stack:
            timing = Timing(device)
            pages = PageReads(stack, timing, CACHE, ())
            decode = ExpertDecode(device)
            for sweep in plan:
                collect_sweep(source, sweep, half, keep, constants, timing, pages, decode, stats)
        for layer, ids in enumerate(keep):
            gate = f"blk.{layer}.{EXPERTS[0]}"
            down = f"blk.{layer}.{EXPERTS[2]}"
            if (
                stats[gate][1].shape != (2, len(ids))
                or not np.array_equal(stats[gate][1], stats[down][1])
                or int(stats[gate][1].sum()) != int(counted.sum()) * ref.TOP_K
            ):
                raise ValueError(f"layer {layer}: counted row support mismatch")
            stats[f"blk.{layer}.{EXPERTS[1]}"] = stats[gate]
        archive = {}
        support = Importance.report(stats, archive)
        imatrix = args.out / "imatrix-llama-collector.gguf"
        write_imatrix(imatrix, archive, int(counted.sum()), dataset=RECIPE)
        (args.out / "support.json").write_text(json.dumps(support, indent=2) + "\n")
        (args.out / "extras.receipt.json").write_text(
            json.dumps(
                {
                    "recipe": RECIPE,
                    "checkpoint": "1214",
                    "source_index_sha256": index_digest,
                    "audit_receipt_sha256": digest(args.audit_receipt),
                    "imatrix_sha256": digest(imatrix),
                    "kept_experts": keep,
                }
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
