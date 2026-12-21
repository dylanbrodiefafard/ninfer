"""Measurement-only 4a: reuse the full-law logits across packed candidates."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
from max_inputs import file_stamp, open_packed_snapshot
from max_kl import opus_rows
from max_kl_readout import VIEWS
from max_leak import sync_directory, write_seal
from stage1 import (
    GIB,
    HERE,
    KL_GROUP_FLOOR,
    MPY,
    PRIVATE,
    ROOT,
    SOURCE,
    V4,
    Supervisor,
    check_idle,
    load,
    require,
)
from stage1_kl import replay_panel

CAMPAIGNS = ("max-1214-protected-03u4n", "max-1214-protected-03n")
PROFILE = "decomp"
STORE = PRIVATE / "max-4a-measure"
SPOOL_BYTES = 32 * GIB


def replay_args(ref):
    return argparse.Namespace(
        chunk=4096,
        tile=8192,
        imatrix=False,
        coverage=False,
        pilot=None,
        stop_after_layer=ref.ref.N_LAYERS - 1,
    )


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source_snapshot():
    index = SOURCE / "model.safetensors.index.json"
    shards = set(load(index)["weight_map"].values())
    return {
        name: file_stamp(SOURCE / name)
        for name in sorted(shards | {index.name, "tokenizer.json", "config.json"})
    }


def input_panels(campaign):
    from max_profile import file_sha256, require_published_pack

    from tools.convert.deepseek_v4_1_flash.profiles import PROFILES, read_keep
    from tools.reference.deepseek_v4_1_flash import measure_1214 as ref

    pack = ROOT / "models/deepseek-1214-packs" / campaign
    raw, seal = require_published_pack(pack / "step2/verdict")
    freeze, confirmation = pack / "step1/freeze.json", pack / "step0/screen.json"
    require(file_sha256(freeze) == seal["freeze_sha256"], "packed selection changed")
    require(file_sha256(confirmation) == load(freeze)["screen_sha256"], "confirmation changed")
    profile = next(p for p in PROFILES if p.name == PROFILE)
    selected = read_keep(pack / "step1/keep.json", profile)
    require(selected == load(freeze)["ordered_keep"], "keep differs from packed selection")
    artifact = pack / "step2/superset.ninfer"
    binding = dict(pack_seal=hashlib.sha256(raw).hexdigest(), profile=PROFILE)
    reference = dict(
        source=source_snapshot(),
        # The host forward is imported from the sibling measurement checkout, not this branch.
        code={p.name: file_sha256(p) for p in Path(ref.__file__).parent.glob("*.py")},
        torch=ref.torch.__version__,
        geometry=vars(replay_args(ref)),
    )
    panels = {}
    for view in VIEWS:
        sessions, rows, families, _ = replay_panel(
            view, load(confirmation)["reserved_families"][view], opus_rows(view)
        )
        args = replay_args(ref)
        capacity = ref.tile_capacity(args, 3)
        plan = list(ref.sweeps(sessions, 3, SPOOL_BYTES, capacity))
        require(len(plan) == 1 and not plan[0].disk, f"{view}: expected one 4a RAM sweep")
        key = digest_json(
            dict(
                **reference,
                format="fp32-head-logits-1",
                view=view,
                receipt=file_sha256(V4 / f"audit/{view}.receipt.json"),
                rows=rows.tolist(),
                families=families.tolist(),
            )
        )
        panels[view] = (key, plan[0], rows, families)
    return artifact, seal["artifact"], profile, selected, binding, reference["source"], panels


def cache_path(view, key):
    return STORE / f"full-{view}-{key}.npy"


def report_path(campaign, view):
    return STORE / campaign / f"kl-absolute-{view}.json"


def pending(campaign, binding, panels):
    for view, (key, *_) in panels.items():
        path = report_path(campaign, view)
        expected = dict(**binding, full_cache_key=key, format=1)
        if not path.is_file() or load(path)["measurement"] != expected:
            yield view


@contextmanager
def write_logits(path, shape):
    """Publish a complete represented FP32 logit array; interrupted panels are never reusable."""
    staged = path.with_suffix(".partial.npy")
    staged.unlink(missing_ok=True)
    require(shutil.disk_usage(path.parent).free > np.prod(shape) * 4 + GIB, "no room for logits")
    try:
        # Keep a single owner of the mapping. Tiles write into it in score order.
        logits = np.lib.format.open_memmap(staged, mode="w+", dtype="<f4", shape=shape)
        yield logits
        logits.flush()
        with staged.open("r+b") as stream:
            os.fsync(stream.fileno())
        staged.replace(path)
        sync_directory(path.parent)
    finally:
        staged.unlink(missing_ok=True)


def read_logits(path, shape):
    # Mode 'c' gives torch a writable buffer without changing the reference file.
    logits = np.load(path, mmap_mode="c", allow_pickle=False)
    require(logits.shape == shape and logits.dtype == np.dtype("<f4"), "invalid full logit cache")
    return logits


def score_head(ref, full_logits, scores, progress):
    """Fill the full cache and score the candidate, or score against the existing cache."""
    import torch

    def output_head(
        states, sweep, source, quant, _args, device, _pairs, _metrics, _head, *, score_rows
    ):
        capture = "full" in states
        if capture:
            full_weight = source.weight("head.weight", device)
            full_norm = source.weight("norm.weight", device).float()
        packed_weight = quant.dense("output.weight", device, torch.bfloat16)
        packed_norm = quant.dense("output_norm.weight", device)
        seen = 0
        for session in sweep.sessions:
            # Match the 4a reference head's session-local 256-row tiling.
            for lo in range(0, session.length, 256):
                row = session.offset + lo
                count = min(256, session.length - lo)
                start = sweep.offset + row
                first, end = np.searchsorted(score_rows, (start, start + count))
                if first == end:
                    continue
                require(first == seen, "noncontiguous head scores")
                take = (score_rows[first:end] - start).tolist()
                if capture:
                    hidden = ref.head_input(states["full"], row, count, full_norm)[take]
                    baseline = ref.mm(hidden, full_weight.T)
                    full_logits[first:end] = baseline.cpu().numpy()
                else:
                    baseline = torch.from_numpy(full_logits[first:end]).to(device)
                hidden = ref.head_input(states["promoted"], row, count, packed_norm)[take]
                logits = ref.mm(hidden, packed_weight.T)
                values = torch.stack(
                    ref.compare(ref.distribution(baseline), ref.distribution(logits)), dim=-1
                )
                scores[first:end] = values.cpu().numpy()
                seen = end
                progress()
        require(seen == len(score_rows) and np.isfinite(scores).all(), "incomplete head scores")

    return output_head


def run_pass(
    ref, source, packed, selected, constants, sweep, rows, device, logits, scores, *, capture
):
    import torch
    from stage1_kl_weights import PackedLayerWeights
    from tools.reference.deepseek_v4_1_flash.measure_watchdog import note_progress
    from tools.reference.deepseek_v4_1_flash.measure_weights import SOURCE_EXPERTS

    args = replay_args(ref)
    variants = ("full", "promoted") if capture else ("promoted",)
    routes = {"promoted": dict(enumerate(selected))}
    keep = [list(range(SOURCE_EXPERTS))] * ref.ref.N_LAYERS
    with torch.inference_mode(), ExitStack() as stack:
        stack.callback(setattr, ref, "LayerWeights", ref.LayerWeights)
        stack.callback(setattr, ref, "output_head", ref.output_head)
        ref.LayerWeights = PackedLayerWeights
        ref.output_head = score_head(ref, logits, scores, note_progress)
        timing = ref.Timing(device)
        pages = ref.PageReads(stack, timing, 4 * GIB, ())
        ref.run_sweep(
            args,
            source,
            packed,
            None,
            constants,
            keep,
            sweep,
            variants,
            ref.tile_capacity(args, 3),
            device,
            ref.ExpertDecode(device),
            timing,
            pages,
            [ref.LayerStats() for _ in keep],
            {},
            ref.LayerStats(),
            [],
            None,
            alternate_ids=routes,
            promoted=packed,
            score_rows=rows,
        )


def summarize(scores, groups):
    from tools.reference.deepseek_v4_1_flash.measure_sensitivity import paired_reduction

    require(np.isfinite(scores).all(), "incomplete candidate scores")
    ids, families, counts = np.unique(groups, return_inverse=True, return_counts=True)
    kl, top1 = scores.astype(np.float64).T
    means = np.bincount(families, weights=kl) / counts
    mean, ci, _ = paired_reduction(means, np.zeros_like(means), np.arange(len(ids)), len(ids))
    return dict(
        rows=len(scores),
        families=len(ids),
        mean_kl_nats=mean,
        family_ci95_nats=ci.tolist(),
        token_mean_kl_nats=float(kl.mean()),
        mean_top1_agreement=float(top1.mean()),
        family_mean_kl_nats=dict(zip(map(str, ids), means.tolist(), strict=True)),
    )


def worker(campaign):
    from stage1_kl_weights import PackedWeights
    from tools.reference.deepseek_v4_1_flash.measure_weights import ReadFiles, Source

    from tools.convert.deepseek_v4_1_flash.profiles import validate_profile_directory
    from tools.reference.deepseek_v4_1_flash import measure_1214 as ref
    from tools.reference.deepseek_v4_1_flash.engram import (
        build_compressed_token_map,
        derive_constants,
    )

    class PackedSource(Source):
        def experts(self, _layer, _ids, _device):
            # No source route runs in this pass. The packed adapter uses native IDs
            # for its router and record indices without needing the source expert bank.
            return None

    path, stamp, profile, selected, binding, snapshot, panels = input_panels(campaign)
    device = ref.gated_device()
    with ReadFiles() as files, open_packed_snapshot(path, stamp) as artifact:
        source, packed_source = Source(SOURCE, files), PackedSource(SOURCE, files)
        ref.check_source(source, range(ref.ref.N_LAYERS))
        token_map, _ = build_compressed_token_map(SOURCE / "tokenizer.json")
        constants = derive_constants(np.asarray(token_map, dtype=np.int64))
        validate_profile_directory(artifact)
        packed = PackedWeights(artifact, packed_source, selected, profile)
        for view in pending(campaign, binding, panels):
            key, sweep, rows, families = panels[view]
            cache = cache_path(view, key)
            shape = (len(rows), ref.ref.VOCAB)
            scores = np.full((len(rows), 2), np.nan, dtype=np.float32)
            capture = not cache.exists()
            print(
                f"{view}: packed pass with {'live' if capture else 'cached'} full logits",
                flush=True,
            )
            with ExitStack() as panel:
                logits = (
                    panel.enter_context(write_logits(cache, shape))
                    if capture
                    else read_logits(cache, shape)
                )
                run_pass(
                    ref,
                    source if capture else packed_source,
                    packed,
                    selected,
                    constants,
                    sweep,
                    rows,
                    device,
                    logits,
                    scores,
                    capture=capture,
                )
                require(file_stamp(path) == stamp, "packed artifact changed during replay")
                require(source_snapshot() == snapshot, "full reference changed during replay")
            del logits
            report = summarize(scores, families)
            report["measurement"] = dict(**binding, full_cache_key=key, format=1)
            write_seal(report_path(campaign, view), report)


def launch(campaign, *, dry_run):
    """Plan without devices, or supervise the resumable worker under both GPU locks."""
    from max_profile import HYBRID_ENV, env

    from tools.reference.deepseek_v4_1_flash import measure_watchdog as watch

    def plan():
        *_, binding, _, panels = input_panels(campaign)
        views = list(pending(campaign, binding, panels))
        for view in views:
            key, _, rows, _ = panels[view]
            mode = "cached reference" if cache_path(view, key).exists() else "full reference needed"
            print(f"{view}: {len(rows):,} scored rows, {mode}", flush=True)
        print(f"Measurement reports: {STORE / campaign}", flush=True)
        return views

    if dry_run:
        plan()
        return
    STORE.mkdir(mode=0o700, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((STORE / "measurement.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not plan():
            return
        work = STORE / campaign
        work.mkdir(mode=0o700, exist_ok=True)
        beat = work / "heartbeat"
        guard = Supervisor(work, 4, estimate=10_800)
        fds = [lock.fileno(), *guard.locks(stack)]
        check_idle(61 * GIB, KL_GROUP_FLOOR, check=guard.check)
        worker_env = env(HYBRID_ENV, gpu=True) | {watch.HEARTBEAT_ENV: str(beat)}
        for key in ("TMPDIR", "CUDA_CACHE_PATH", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
            directory = STORE / key.lower()
            directory.mkdir(mode=0o700, exist_ok=True)
            worker_env[key] = str(directory)
        log = stack.enter_context((work / "measurement.log").open("a"))
        try:
            beat.unlink(missing_ok=True)
            guard.run(
                [MPY, HERE / "max_kl_measure.py", campaign],
                fds,
                stdout=log,
                progress=beat,
                env=worker_env,
            )
        finally:
            beat.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", choices=CAMPAIGNS)
    worker(parser.parse_args().campaign)
