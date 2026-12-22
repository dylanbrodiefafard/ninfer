"""Stage a CPU-only candidate 4 approval skeleton from a reviewed W0-relative pair map."""

import argparse
import ctypes
import errno
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import closing
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import gguf
import numpy as np
import torch
from mixcodec_inputs import binding, sealed_json
from mixcodec_pack import approval_digest, candidate_changes, code_donor, selection_audit
from mixcodec_qual import file_identity, load, require, sha, write
from mixcodec_source import AuditedSource, check_source, snapshot_source

from tools.artifact import mxb3
from tools.convert.deepseek_v4_1_flash import mixed_decomp as mix
from tools.convert.deepseek_v4_1_flash import profiles as p
from tools.convert.deepseek_v4_1_flash import vq4_encode
from tools.convert.deepseek_v4_1_flash.pack_1214 import LLAMA, PIN
from tools.convert.deepseek_v4_1_flash.pack_1214_delta import (
    IMATRIX,
    MAX_PRIOR_ROWS,
    MAX_RECIPE,
    audited_row_count,
    encode_iq_planes,
    encode_mxb3_planes,
    encode_vq4_planes,
    native_plane,
    require_cal1_quantizer,
    router_payload,
)
from tools.reference.deepseek_v4_1_flash.extras_audit_1214 import MIN_EXPERT_ROWS

PARTS = ("gate_up", "down")
BATCH_RECORDS = 8


def digest(data):
    return hashlib.sha256(data).hexdigest()


def collection_order(freeze, receipt):
    keep = freeze["ordered_keep"]
    require(receipt["kept_experts"] == keep, "collector row order differs from the donor freeze")
    return keep


def collection_inputs(args, sealed, seal_sha, work):
    """Re-audit the donor collection using the same private freeze and imatrix used for encoding."""
    root = args.collection.resolve(strict=True)
    require(root.name == f"max-profile-{sealed['campaign']}", "wrong W0 donor collection")
    freeze_path, native = work / "freeze.json", work / "native.json"
    for name, path in (("freeze", freeze_path), ("native", native)):
        data = (args.collection_step1 / path.name).read_bytes()
        require(digest(data) == sealed[name + "_sha256"], f"W0 donor {name} digest mismatch")
        path.write_bytes(data)
    freeze = load(freeze_path)
    seal_path = root / "manifest-audit-result.json"
    seal = sealed_json(seal_path, seal_sha)
    receipt = root / "worker/extras.receipt.json"
    receipt_sha = seal["bindings"][str(receipt)]
    collector = sealed_json(receipt, receipt_sha)
    keep = collection_order(freeze, collector)
    require(
        all(
            collector[k] == sealed[k] for k in ("freeze_sha256", "native_sha256", "imatrix_sha256")
        ),
        "collector receipt differs from W0 adoption",
    )
    fit_path = root.parent / "corrected-calib-1214-v4/audit/calibration.receipt.json"
    fit = sealed_json(fit_path, collector["audit_receipt_sha256"])
    canonical = Path(collector["source"])
    imatrix = work / "collector.gguf"
    shutil.copyfile(root / IMATRIX, imatrix)
    require(sha(imatrix) == sealed["imatrix_sha256"], "W0 collector imatrix digest mismatch")
    watched = (fit_path, receipt, seal_path)
    before = [file_identity(path.stat()) for path in watched]
    rows = audited_row_count(
        SimpleNamespace(
            profile=p.DECOMP.name,
            audit_receipt=fit_path,
            source=canonical,
            manifest=Path(collector["manifest"]),
            collection=root,
        ),
        keep,
        imatrix,
        freeze=freeze_path,
        native_path=native,
        hot_floor=freeze["hot_mirror_min_bytes"],
    )
    require(before == [file_identity(path.stat()) for path in watched], "collection audit changed")
    for path, expected in zip(
        watched, (collector["audit_receipt_sha256"], receipt_sha, seal_sha), strict=True
    ):
        require(sha(path) == expected, f"{path}: changed during re-audit")
    reader = gguf.GGUFReader(imatrix)
    require(
        reader.fields["general.architecture"].contents() == "imatrix"
        and reader.fields["imatrix.datasets"].contents() == [MAX_RECIPE]
        and reader.fields["imatrix.chunk_count"].contents() == 1
        and reader.fields["imatrix.chunk_size"].contents() == rows == collector["imatrix_rows"],
        "unexpected W0 collector imatrix metadata",
    )
    snapshot = work / "source"
    shards, metadata = snapshot_source(fit, canonical, snapshot)
    return SimpleNamespace(
        root=canonical,
        snapshot=snapshot,
        shards=shards,
        metadata=metadata,
        imatrix=imatrix,
        keep=keep,
        checkpoint_audit={
            "canonical": str(canonical),
            "calibration_receipt_sha256": collector["audit_receipt_sha256"],
            "metadata_sha256": fit["checkpoint"],
            "shard_identity": shards,
        },
        collection_audit={
            **sealed,
            "seal_sha256": seal_sha,
            "collector_receipt_sha256": receipt_sha,
            "rows": rows,
        },
    )


def requests(w0, changes, protected, ceiling):
    """Resolve the same selections as the packer; return only bytes it will ask us for."""
    donors = []
    encodes = defaultdict(list)
    restored = []
    total = 0
    for layer, core in enumerate(p.core_keep(w0)):
        active, old = mix._w0_records(w0, layer, core)
        delta = {source: choice for (index, source), choice in changes.items() if index == layer}
        selected = mix._resolve(
            layer, core, old, delta, {source for index, source in protected if index == layer}
        )
        total += sum(map(mix._record_size, selected.values()))
        core_slots = {source: slot for slot, source in enumerate(core)}
        inherited = p.default_pair(layer)
        for source in sorted(delta.keys() & selected.keys()):
            pair = selected[source]
            if source not in active:
                restored.append((layer, source))
            if source in core_slots and pair == inherited:
                continue  # This row references cal1 directly, without a bucket.
            previous = old.get(source)
            for projection, (part, codec) in enumerate(zip(PARTS, pair, strict=True)):
                if previous is not None and previous.pair[projection] == codec:
                    continue  # The packer copies this W0 plane directly.
                if source in core_slots and inherited[projection] == codec:
                    core_plane = mix.FileRecord(
                        inherited, p.layer_prefix(layer) + "routed_experts/", core_slots[source]
                    )
                    donors.append((layer, source, part, codec, core_plane))
                else:
                    encodes[layer, part, codec].append(source)
    require(total <= ceiling, f"mixed decomp payload {total} exceeds campaign ceiling {ceiling}")
    return donors, encodes, restored


def store(root, name, data):
    path = root / name
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return {"path": name, "sha256": hashlib.sha256(data).hexdigest()}


def worker_init(inputs, work, quantizer, needs_iq):
    global worker  # noqa: PLW0603 - The pool initializer owns this per-process state.
    require(os.sched_getscheduler(0) == os.SCHED_IDLE, "encoder worker must run under chrt --idle")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    scratch = work / f"worker-{os.getpid()}"
    scratch.mkdir(mode=0o700)
    worker = SimpleNamespace(
        args=SimpleNamespace(threads=1, quantizer=quantizer),
        source=AuditedSource(inputs.root, inputs.snapshot, inputs.shards),
        reader=gguf.GGUFReader(inputs.imatrix) if needs_iq else None,
        keep=inputs.keep,
        scratch=scratch,
    )


def encode_source(layer, part, _codec, ids, _folder):
    return (native_plane(worker.source, layer, expert, part) for expert in ids)


def encode_llama(layer, part, codec, ids, folder):
    return encode_iq_planes(
        worker.args,
        worker.source,
        worker.reader,
        layer,
        worker.keep[layer],
        ids,
        part,
        codec,
        folder,
        worker.scratch / "metadata.gguf",
    )


def encode_mxb3(layer, part, _codec, ids, _folder):
    return encode_mxb3_planes(worker.source, worker.reader, layer, worker.keep[layer], ids, part)


def encode_vq4(layer, part, codec, ids, _folder):
    return encode_vq4_planes(
        worker.source,
        worker.reader,
        layer,
        worker.keep[layer],
        ids,
        part,
        p.CODECS[codec].format,
        threads=1,
    )


class PlaneEncoder(NamedTuple):
    """How a codec's planes are made: `encode(layer, part, codec, ids, folder)` yields one encoded
    plane per ID in a worker. `kind` names the producer in a plane's donor record. A calibrated
    encoder reads the sealed importance rows, and its `recipe` describes everything else that
    determines the bytes."""

    kind: str
    calibrated: bool
    recipe: str
    encode: Callable


ENCODERS = {
    "mxfp4": PlaneEncoder("source-mxfp4", False, "mxfp4-source-lossless", encode_source),
    **{
        slug: PlaneEncoder(
            "cal1-cpu-quantizer", True, f"cal1-or-{MAX_RECIPE}+{MAX_PRIOR_ROWS}:{PIN}", encode_llama
        )
        for slug, codec in p.CODECS.items()
        if codec.llama_type is not None
    },
    "mxb3": PlaneEncoder(
        "source-mxb3",
        True,
        f"mxb3-{MAX_RECIPE}+{MAX_PRIOR_ROWS}:{hashlib.sha256(repr(mxb3.BOOKS).encode()).hexdigest()}",
        encode_mxb3,
    ),
    **{
        slug: PlaneEncoder(
            f"source-{slug}",
            True,
            f"{slug}-{MAX_RECIPE}+{MAX_PRIOR_ROWS}:{vq4_encode.recipe(p.CODECS[slug].format)}",
            encode_vq4,
        )
        for slug in ("vq4b6", "vq4b7")
    },
}
require(ENCODERS.keys() == p.CODECS.keys(), "every plane codec needs an encoder")


def calibrated(encodes):
    return any(ENCODERS[codec].calibrated for _, _, codec in encodes)


def support_below_minimum(layer, part, codec, ids):
    """Observed calibration rows of the IDs that have fewer than the reviewed minimum."""
    projection = "gate" if part == "gate_up" else "down"
    name = f"blk.{layer}.ffn_{projection}_exps.weight.counts"
    counts = next(t.data for t in worker.reader.tensors if t.name == name)
    observed = dict(zip(worker.keep[layer], counts, strict=True))
    return {
        f"{layer}:{expert}:{part}:{codec}": int(observed.get(expert, 0))
        for expert in ids
        if observed.get(expert, 0) < MIN_EXPERT_ROWS
    }


def encode_batch(job):
    layer, part, codec, ids = job
    folder = Path(tempfile.mkdtemp(dir=worker.scratch))
    encoder = ENCODERS[codec]
    low_support = support_below_minimum(layer, part, codec, ids) if encoder.calibrated else {}
    payloads = encoder.encode(layer, part, codec, ids, folder)
    for expert, data in zip(ids, payloads, strict=True):
        (folder / f"{expert}.bin").write_bytes(data)
    return folder, low_support


def record_batches(encodes, workers):
    for (layer, part, codec), ids in sorted(encodes.items()):
        batch = min(BATCH_RECORDS, (len(ids) + workers - 1) // workers)
        for start in range(0, len(ids), batch):
            yield layer, part, codec, ids[start : start + batch]


def execute_batches(args, inputs, work, encodes):
    """Keep at most one unpublished batch per worker; only the parent publishes planes."""
    jobs = record_batches(encodes, args.workers)
    if not encodes:
        return
    needs_iq = calibrated(encodes)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=mp.get_context("spawn"),
        initializer=worker_init,
        initargs=(inputs, work, args.quantizer, needs_iq),
    ) as pool:
        pending = {pool.submit(encode_batch, job): job for job in islice(jobs, args.workers)}
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                job = pending.pop(future)
                folder, low_support = future.result()
                yield job, folder, low_support
                shutil.rmtree(folder)
                if next_job := next(jobs, None):
                    pending[pool.submit(encode_batch, next_job)] = next_job


def encoder_identity(args, needs_iq):
    root = Path(__file__).resolve().parents[2]
    files = (
        Path(__file__),
        *(
            Path(__file__).with_name(name)
            for name in (
                "mixcodec_inputs.py",
                "mixcodec_pack.py",
                "mixcodec_qual.py",
                "mixcodec_source.py",
            )
        ),
        *(
            root / "tools/convert/deepseek_v4_1_flash" / (module + ".py")
            for module in (
                "pack_1214",
                "pack_1214_delta",
                "convert",
                "mixed_decomp",
                "profiles",
                "mxb3_encode",
                "vq4_encode",
            )
        ),
        root / "tools/convert/deepseek_v4_1_flash/vq4_encoder.cpp",
        root / "tools/artifact/mxb3.py",
        root / "tools/artifact/vq4b6.py",
        root / "tools/artifact/vq4b7.py",
        root / "tools/artifact/container.py",
        root / "tools/artifact/ggml_layouts.py",
        root / "tools/reference/deepseek_v4_1_flash/extras_audit_1214.py",
    )
    quantizer = None
    if needs_iq:
        require_cal1_quantizer(args.quantizer)
        subprocess.run(
            ["git", "-C", LLAMA, "diff", "--quiet", "HEAD", "--", "conversion", "gguf-py"],
            check=True,
        )
        binary = args.quantizer.resolve(strict=True)
        links = subprocess.check_output(["ldd", binary], text=True)
        libraries = {}
        for line in links.splitlines():
            soname, _, target = line.partition(" => ")
            if not soname.strip().startswith(("libllama", "libggml")):
                continue
            library = Path(target.split(" (")[0]).resolve(strict=True)
            require(library.parent == binary.parent, f"quantizer uses another build: {library}")
            libraries[library.name] = sha(library)
        require(libraries, "expected the pinned shared-library CPU quantizer build")
        quantizer = {
            "llama_revision": PIN,
            "binary_sha256": sha(binary),
            "libraries_sha256": libraries,
        }
    return {
        "code_sha256": {str(path.relative_to(root)): sha(path) for path in files},
        "quantizer": quantizer,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "torch": torch.__version__,
        "threads_per_worker": 1,
        "workers": args.workers,
        "layout": "iq-lane-tiles-v1",
        "importance": MAX_RECIPE,
        "prior_rows": MAX_PRIOR_ROWS,
        "max_batch_records": BATCH_RECORDS,
    }


def populate(args, output, w0, audited, pair_map, work, donors, encodes, restored):
    planes = {}
    recipes = {}
    router_rows = {}
    low_support = {}
    collection = audited["w0_collection"]
    with code_donor(args.code) as (code, code_sha):
        require(
            code.identity == w0.identity and p.core_keep(code) == p.core_keep(w0),
            "code donor differs from the W0 checkpoint/core",
        )
    inputs = collection_inputs(args, collection, audited["w0_collection_seal_sha256"], work)
    source = AuditedSource(inputs.root, inputs.snapshot, inputs.shards)
    needs_iq = calibrated(encodes)
    implementation = encoder_identity(args, needs_iq)

    def plane(layer, expert, part, codec, data, donor):
        key = f"{layer}:{expert}:{part}:{codec}"
        require(len(data) == mix.plane_bytes(codec, part), f"incorrect plane size: {key}")
        # The codec identity binds the sealed inputs; the donor records the actual path that
        # produced the bytes, including inherited cal1 planes that were never refit.
        recipe = recipes.setdefault(
            codec,
            f"{ENCODERS[codec].recipe}:{collection['imatrix_sha256']}:iq-lane-tiles-v1:{codec}"
            if ENCODERS[codec].calibrated
            else f"{ENCODERS[codec].recipe}:iq-lane-tiles-v1",
        )
        planes[key] = store(output, f"planes/{layer}-{expert}-{part}-{codec}.bin", data) | {
            "donor": donor,
            "recipe": recipe,
        }

    for layer, expert, part, codec, record in donors:
        data, origin = mix._read_plane(w0, record, part, mix.plane_bytes(codec, part))
        plane(
            layer,
            expert,
            part,
            codec,
            data,
            {
                "kind": "inherited-cal1",
                "seal": audited["w0_sha256"],
                **origin,
            },
        )
    with closing(execute_batches(args, inputs, work, encodes)) as batches:
        for (layer, part, codec, ids), folder, batch_support in batches:
            low_support.update(batch_support)
            for expert in ids:
                encoder = ENCODERS[codec]
                donor = {"checkpoint": str(inputs.root), "kind": encoder.kind}
                if encoder.calibrated:
                    donor["imatrix_sha256"] = collection["imatrix_sha256"]
                plane(layer, expert, part, codec, (folder / f"{expert}.bin").read_bytes(), donor)
    for layer, expert in restored:
        for part in ("gate", "bias"):
            key = f"{layer}:{expert}:{part}"
            data = router_payload(source, layer, [expert], part, 1).tobytes()
            router_rows[key] = store(output, f"router/{layer}-{expert}-{part}.bin", data)
    check_source(inputs.root, inputs.metadata | inputs.shards)
    require(implementation == encoder_identity(args, needs_iq), "encoder changed during encode")
    approval = {
        "w0": audited,
        "code_sha256": code_sha,
        "pair_map": pair_map,
        "planes": planes,
        "recipes": recipes,
        "router_rows": router_rows,
        "checkpoint_audit": store(
            output, "checkpoint-audit.json", json_bytes(inputs.checkpoint_audit)
        ),
        "collection_audit": store(
            output, "collection-audit.json", json_bytes(inputs.collection_audit)
        ),
        "encoder_audit": store(output, "encoder-audit.json", json_bytes(implementation)),
        "low_support_iq": low_support,
        "selection_review": None,
    }
    approval["selection_audit"] = store(
        output, "selection-audit.json", json_bytes(selection_audit(approval))
    )
    return approval


def json_bytes(data):
    return (json.dumps(data, sort_keys=True) + "\n").encode()


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish_bundle(stage, output):
    """Publish a synced sibling directory without replacing even an empty destination."""
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    rename_noreplace = 1  # Linux RENAME_NOREPLACE.
    fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        if rename(fd, os.fsencode(stage.name), fd, os.fsencode(output.name), rename_noreplace) != 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code), output)
        os.fsync(fd)
    finally:
        os.close(fd)


def encode(args):
    sealed_w0, protected, freeze, audited = binding(args.w0)
    if os.path.lexists(args.out):
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mixcodec-bundle-", dir=args.out.parent) as stage:
        output = Path(stage)
        with tempfile.TemporaryDirectory(prefix="mixcodec-encode-") as scratch:
            work = Path(scratch)
            pair_map = work / "pair-map.json"
            # Parse the exact bytes the manifest will name, not a second read of the caller's path.
            pair_map.write_bytes(args.pair_map.read_bytes())
            changes = candidate_changes(pair_map)
            with sealed_w0.open() as w0:
                donors, encodes, restored = requests(
                    w0, changes, protected, freeze["durable_bytes"]
                )
                (output / "planes").mkdir()
                (output / "router").mkdir()
                identity = store(output, pair_map.name, pair_map.read_bytes())
                approval = populate(
                    args, output, w0, audited, identity, work, donors, encodes, restored
                )
        sync_directory(output / "planes")
        sync_directory(output / "router")
        write(output / "approval.json", approval)  # Also syncs the bundle directory.
        publish_bundle(output, args.out)
    print(f"Staged {len(approval['planes'])} planes in {args.out / 'approval.json'} (not approved)")
    print(f"Selection review must bind approval_payload_sha256={approval_digest(approval)}")


def interrupt(signum, _frame):
    raise SystemExit(128 + signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--w0", type=Path, required=True, help="sealed 03n campaign directory")
    parser.add_argument("--collection", type=Path, required=True, help="W0's adopted 02 collection")
    parser.add_argument(
        "--collection-step1", type=Path, required=True, help="donor freeze and overlay directory"
    )
    parser.add_argument("--pair-map", type=Path, required=True)
    parser.add_argument("--code", type=Path, required=True, help="published code donor for C4")
    parser.add_argument(
        "--out", type=Path, required=True, help="create-only approval bundle directory"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="single-threaded record workers (default: 1); pause during timed GPU runs",
    )
    parser.set_defaults(quantizer=LLAMA / "build-cpu/bin/llama-quantize")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if os.sched_getscheduler(0) != os.SCHED_IDLE:
        parser.error("run this CPU encoder under chrt --idle 0")
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    encode(args)


if __name__ == "__main__":
    main()
