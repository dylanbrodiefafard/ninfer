"""Measurement-only 4a: resume exact-input full-law logits and candidate reports."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess as sp
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from max_inputs import PACK_DIGEST, file_stamp, open_packed_snapshot, stamp
from max_kl import opus_rows
from max_kl_readout import VIEWS
from max_leak import sync_directory, write_seal
from stage1 import (
    GIB,
    HERE,
    KL_GROUP_FLOOR,
    MEASURE,
    MPY,
    PRIVATE,
    ROOT,
    SOURCE,
    V4,
    WT,
    Supervisor,
    check_idle,
    check_ram,
    load,
    require,
)
from stage1_kl import replay_panel

CAMPAIGNS = ("max-1214-protected-03u4n", "max-1214-protected-03n")
PROFILE = "decomp"
STORE = PRIVATE / "max-4a-measure"
SPOOL_BYTES = 32 * GIB
LOGITS_DTYPE = np.dtype("<f4")
CACHE_FORMAT = 3
SOURCE_INDEX = "model.safetensors.index.json"
TOKENIZER = "tokenizer.json"
# Linux fcntl ABI; the measurement interpreter does not expose the seal constants.
F_ADD_SEALS = 1033
F_SEAL_SEAL, F_SEAL_SHRINK, F_SEAL_GROW, F_SEAL_WRITE = 1, 2, 4, 8


@dataclass(frozen=True)
class Panel:
    inputs: dict | None
    sweep: object
    rows: np.ndarray
    families: np.ndarray

    @property
    def key(self):
        return None if self.inputs is None else digest_json(self.inputs)


def sealed_bytes(stack, label, raw):
    fd = os.memfd_create(label, os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    stream = stack.enter_context(os.fdopen(fd, "wb"))
    stream.write(raw)
    stream.flush()
    fcntl.fcntl(fd, F_ADD_SEALS, F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL)
    return Path(f"/proc/self/fd/{fd}")


class Tokens:
    """Snapshot the exact audited bytes consumed by every embedding and Engram read."""

    def __init__(self, stack):
        self.stack = stack
        self.digests = {}

    def __call__(self, session, expected):
        raw = session.path.read_bytes()
        require(
            len(raw) >= session.length * 4 and hashlib.sha256(raw).hexdigest() == expected,
            "stale numeric holdout tokens",
        )
        path = sealed_bytes(self.stack, "4a-tokens", memoryview(raw)[: session.length * 4])
        self.digests[path] = expected
        return path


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


@dataclass(frozen=True)
class SourceInputs:
    metadata: dict[str, bytes]
    metadata_sha256: dict[str, str]
    stamps: dict[str, list[int]]
    fds: dict[str, int]

    @classmethod
    def open(cls, files):
        from tools.reference.deepseek_v4_1_flash.manifest_audit_1214 import CHECKPOINT_FILES

        stamps, fds = {}, {}

        def pin(name):
            fd = files.fileno(SOURCE / name)
            fds[name] = fd
            info = os.fstat(fd)
            stamps[name] = stamp(info)
            return info.st_size

        metadata = {name: files.read(SOURCE / name, 0, pin(name)) for name in CHECKPOINT_FILES}
        shards = set(json.loads(metadata[SOURCE_INDEX])["weight_map"].values())
        require(shards and all(Path(name).name == name for name in shards), "invalid source index")
        for name in sorted(shards):
            require(name not in fds, "source shard overlaps checkpoint metadata")
            pin(name)
        metadata_sha256 = {name: hashlib.sha256(raw).hexdigest() for name, raw in metadata.items()}
        source = cls(metadata, metadata_sha256, stamps, fds)
        source.verify()
        return source

    def verify(self):
        for name, identity in self.stamps.items():
            require(
                stamp(os.fstat(self.fds[name])) == identity == file_stamp(SOURCE / name),
                f"full reference changed: {name}",
            )

    def digests(self, *, progress=None):
        """Hash metadata bytes directly; reuse large shard digests only for pinned instances."""
        from tools.reference.deepseek_v4_1_flash.manifest_audit_1214 import sha256

        record = STORE / "source-digests.json"
        previous = load(record) if record.is_file() else {}
        shards = {}
        for name, identity in self.stamps.items():
            if name in self.metadata:
                continue
            cached = previous.get(name, {})
            if cached.get("snapshot") != identity or not sha256(cached.get("sha256")):
                if progress is None:
                    return None
                with os.fdopen(self.fds[name], "rb", closefd=False) as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                require(stamp(os.fstat(self.fds[name])) == identity, f"source changed: {name}")
                cached = dict(sha256=digest, snapshot=identity)
                progress()
            shards[name] = cached
        self.verify()
        if progress is not None and shards != previous:
            write_seal(record, shards)
        return self.metadata_sha256 | {name: entry["sha256"] for name, entry in shards.items()}

    def replay_directory(self, stack):
        # The reference takes a directory, including for index/config and tokenizer reads.
        # Expose only sealed metadata bytes and the already-pinned shard inodes there.
        directory = Path(stack.enter_context(TemporaryDirectory(prefix="4a-source-")))
        for name, fd in self.fds.items():
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            target = (
                sealed_bytes(stack, "4a-source", self.metadata[name])
                if name in self.metadata
                else Path(f"/proc/self/fd/{fd}")
            )
            path.symlink_to(target)
        return directory


def harness_identity():
    def revision(root, paths):
        def git(*args):
            return sp.check_output(["git", "-C", root, *args])

        return dict(
            commit=git("rev-parse", "HEAD").decode().strip(),
            changes_sha256=hashlib.sha256(
                git("diff", "--binary", "HEAD", "--", *paths)
            ).hexdigest(),
        )

    return dict(
        measurement=revision(WT, ("out/tmp-vw", "tools")),
        reference=revision(MEASURE, ("tools",)),
    )


def input_panels(campaign, files, harness, *, progress=None):
    from max_profile import require_published_pack
    from tools.reference.deepseek_v4_1_flash.manifest_audit_1214 import sha256

    from tools.convert.deepseek_v4_1_flash.profiles import PROFILES, read_keep
    from tools.reference.deepseek_v4_1_flash import measure_1214 as ref

    pack = ROOT / "models/deepseek-1214-packs" / campaign
    raw, seal = require_published_pack(pack / "step2/verdict")
    freeze_raw = (pack / "step1/freeze.json").read_bytes()
    require(
        hashlib.sha256(freeze_raw).hexdigest() == seal["freeze_sha256"], "packed selection changed"
    )
    freeze = json.loads(freeze_raw)
    confirmation = (pack / "step0/screen.json").read_bytes()
    require(
        hashlib.sha256(confirmation).hexdigest() == freeze["screen_sha256"], "confirmation changed"
    )
    reserved = json.loads(confirmation)["reserved_families"]
    profile = next(p for p in PROFILES if p.name == PROFILE)
    selected = read_keep(pack / "step1/keep.json", profile)
    require(selected == freeze["ordered_keep"], "keep differs from packed selection")
    artifact = pack / "step2/superset.ninfer"
    binding = dict(pack_seal=hashlib.sha256(raw).hexdigest(), profile=PROFILE)
    pack_digest = load(artifact.with_name(PACK_DIGEST))
    require(
        pack_digest["verdict_sha256"] == binding["pack_seal"]
        and pack_digest["artifact"] == seal["artifact"]
        and sha256(pack_digest["sha256"]),
        "pack SHA-256 is not bound to the admitted instance",
    )
    source = SourceInputs.open(files)
    source_sha256 = source.digests(progress=progress)
    require(Path(ref.__file__).is_relative_to(MEASURE), "replay must use the measurement checkout")
    reference = dict(
        **binding,
        pack_sha256=pack_digest["sha256"],
        source_sha256=source_sha256,
        harness=harness,
        torch=ref.torch.__version__,
        cuda=ref.torch.version.cuda,
        geometry=vars(replay_args(ref)),
        dtype=LOGITS_DTYPE.str,
        format=CACHE_FORMAT,
    )
    panels = {}
    tokens = Tokens(files)
    for view in VIEWS:
        receipt = V4 / f"audit/{view}.receipt.json"
        receipt_stamp = file_stamp(receipt)
        receipt_sha = hashlib.sha256(receipt.read_bytes()).hexdigest()
        sessions, rows, families, _ = replay_panel(
            view,
            reserved[view],
            opus_rows(view),
            snapshot_tokens=tokens,
            checkpoint_sha256=source.metadata_sha256,
        )
        require(file_stamp(receipt) == receipt_stamp, "panel receipt changed during admission")
        args = replay_args(ref)
        capacity = ref.tile_capacity(args, 3)
        plan = list(ref.sweeps(sessions, 3, SPOOL_BYTES, capacity))
        require(len(plan) == 1 and not plan[0].disk, f"{view}: expected one 4a RAM sweep")
        inputs = dict(
            **reference,
            view=view,
            receipt_sha256=receipt_sha,
            sessions=[[tokens.digests[s.path], s.offset, s.length, s.base] for s in sessions],
            rows=rows.tolist(),
            families=families.tolist(),
        )
        panels[view] = Panel(inputs if source_sha256 is not None else None, plan[0], rows, families)
    source.verify()
    return artifact, seal["artifact"], profile, selected, binding, source, panels


def cache_path(view, key):
    return STORE / f"full-{view}-{key}.npy"


def report_path(campaign, view):
    return STORE / campaign / f"kl-absolute-{view}.json"


def pending(campaign, binding, panels):
    for view, panel in panels.items():
        path = report_path(campaign, view)
        if (
            panel.key is None
            or not path.is_file()
            or load(path)["measurement"]
            != dict(**binding, full_cache_key=panel.key, format=CACHE_FORMAT)
        ):
            yield view


@contextmanager
def write_logits(path, shape, inputs):
    """Publish a complete represented FP32 logit array; interrupted panels are never reusable."""
    staged = path.with_suffix(".partial.npy")
    staged.unlink(missing_ok=True)
    require(
        shutil.disk_usage(path.parent).free > np.prod(shape) * LOGITS_DTYPE.itemsize + GIB,
        "no room for logits",
    )
    try:
        # Keep a single owner of the mapping. Tiles write into it in score order.
        logits = np.lib.format.open_memmap(staged, mode="w+", dtype=LOGITS_DTYPE, shape=shape)
        yield logits
        logits.flush()
        with staged.open("r+b") as stream:
            os.fsync(stream.fileno())
        staged.replace(path)
        sync_directory(path.parent)
        # Publish the binding last; an interrupted replacement cannot match the old file identity.
        write_seal(path.with_suffix(".json"), dict(inputs=inputs, artifact=file_stamp(path)))
    finally:
        staged.unlink(missing_ok=True)


def cache_matches(path, inputs, identity):
    try:
        return load(path.with_suffix(".json")) == dict(inputs=inputs, artifact=identity)
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def read_logits(path, shape, inputs):
    try:
        stream = path.open("rb")
    except FileNotFoundError:
        return None
    with stream:
        fd = stream.fileno()
        identity = stamp(os.fstat(fd))
        if not cache_matches(path, inputs, identity):
            return None
        # Map the verified instance. Mode 'c' gives torch a writable buffer without modifying it.
        logits = np.load(f"/proc/self/fd/{fd}", mmap_mode="c", allow_pickle=False)
        if logits.shape != shape or logits.dtype != LOGITS_DTYPE:
            return None
        return logits, identity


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


def worker(campaign, expected_harness):
    from stage1_kl_weights import PackedWeights
    from tools.reference.deepseek_v4_1_flash.measure_watchdog import note_progress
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

    harness = harness_identity()
    require(digest_json(harness) == expected_harness, "measurement harness changed before replay")
    with ReadFiles() as files:
        path, packed_stamp, profile, selected, binding, inputs, panels = input_panels(
            campaign, files, harness, progress=note_progress
        )
        require(harness_identity() == harness, "measurement harness changed during planning")
        todo = list(pending(campaign, binding, panels))
        if not todo:
            return
        device = ref.gated_device()
        artifact = files.enter_context(open_packed_snapshot(path, packed_stamp))
        directory = inputs.replay_directory(files)
        source, packed_source = Source(directory, files), PackedSource(directory, files)
        ref.check_source(source, range(ref.ref.N_LAYERS))
        token_map, _ = build_compressed_token_map(directory / TOKENIZER)
        constants = derive_constants(np.asarray(token_map, dtype=np.int64))
        validate_profile_directory(artifact)
        packed = PackedWeights(artifact, packed_source, selected, profile)
        for view in todo:
            panel = panels[view]
            key = panel.key
            cache = cache_path(view, key)
            shape = (len(panel.rows), ref.ref.VOCAB)
            scores = np.full((len(panel.rows), 2), np.nan, dtype=np.float32)
            warm = read_logits(cache, shape, panel.inputs)
            capture = warm is None
            print(
                f"{view}: packed pass with {'live' if capture else 'cached'} full logits",
                flush=True,
            )
            with ExitStack() as publish:
                if capture:
                    logits = publish.enter_context(write_logits(cache, shape, panel.inputs))
                else:
                    logits, cached_stamp = warm
                run_pass(
                    ref,
                    source if capture else packed_source,
                    packed,
                    selected,
                    constants,
                    panel.sweep,
                    panel.rows,
                    device,
                    logits,
                    scores,
                    capture=capture,
                )
                require(file_stamp(path) == packed_stamp, "packed artifact changed during replay")
                inputs.verify()
                require(harness_identity() == harness, "measurement harness changed during replay")
                if not capture:
                    require(
                        file_stamp(cache) == cached_stamp, "full logit cache changed during replay"
                    )
            del logits, warm
            report = summarize(scores, panel.families)
            report["measurement"] = dict(**binding, full_cache_key=key, format=CACHE_FORMAT)
            write_seal(report_path(campaign, view), report)


def admit(guard, stack):
    """Acquire GPU custody and enforce the live RAM and idle requirements before replay."""
    fds = guard.locks(stack)
    check_ram(61 * GIB, KL_GROUP_FLOOR)
    check_idle(61 * GIB, KL_GROUP_FLOOR, check=guard.check)
    return fds


def launch(campaign, *, dry_run):
    """Plan without devices, or supervise the resumable worker under both GPU locks."""
    from max_kl_keeper import run
    from max_profile import HYBRID_ENV, env
    from tools.reference.deepseek_v4_1_flash.measure_weights import ReadFiles

    from tools.reference.deepseek_v4_1_flash import measure_watchdog as watch

    harness = harness_identity()

    def plan():
        with ReadFiles() as files:
            *_, binding, _, panels = input_panels(campaign, files, harness)
        views = list(pending(campaign, binding, panels))
        for view in views:
            panel = panels[view]
            key = panel.key
            mode = "full reference needed"
            if key is None:
                mode = "source SHA-256 verification needed"
            elif (cache := cache_path(view, key)).is_file() and cache_matches(
                cache, panel.inputs, file_stamp(cache)
            ):
                mode = "cached reference"
            print(f"{view}: {len(panel.rows):,} scored rows, {mode}", flush=True)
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
        fds = [lock.fileno(), *admit(guard, stack)]
        worker_env = env(HYBRID_ENV, gpu=True) | {watch.HEARTBEAT_ENV: str(beat)}
        for key in ("TMPDIR", "CUDA_CACHE_PATH", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
            directory = STORE / key.lower()
            directory.mkdir(mode=0o700, exist_ok=True)
            worker_env[key] = str(directory)
        log = stack.enter_context((work / "measurement.log").open("a"))
        try:
            beat.unlink(missing_ok=True)
            run(
                guard,
                [MPY, HERE / "max_kl_measure.py", campaign, digest_json(harness)],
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
    parser.add_argument("harness_sha256")
    args = parser.parse_args()
    worker(args.campaign, args.harness_sha256)
