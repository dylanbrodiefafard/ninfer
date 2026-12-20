"""Recollect a sealed max-profile campaign's importance as separate partitions on the GPU.

Candidate 3's W1 arm reweights turn-control anchors. The sealed collection stores only O + 4T,
so this launcher reruns that campaign's collection under its own frozen keep and overlay with
`calibrate_1214_max_partitions.py`, under both GPU locks and the measurement watchdog, exactly
as step 1 runs the sealed collector. Both modes first run the worker's CPU dry run, which
verifies the donor collection's seal and that its sealed receipt binds exactly these replay
inputs; `--execute-reviewed` takes the GPU locks only after that passes. Every output (the run,
the stage log, temporary and compiler caches) lies under the private root.
"""

import argparse
import os
import subprocess as sp
import sys
from argparse import Namespace
from contextlib import ExitStack
from pathlib import Path

from stage1 import (
    GPU_OFF,
    HERE,
    LLAMA,
    MANIFEST,
    MEASURE,
    MPY,
    PRIVATE,
    REFERENCE,
    SOURCE,
    V4_RECEIPT,
    Supervisor,
    require,
)

WORKER = "calibrate_1214_max_partitions.py"
ESTIMATE = 10_800
STALL = 20 * 60


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", help="sealed campaign ID whose collection is repeated")
    parser.add_argument("--log-dir", type=Path, required=True, help="new directory, private")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute-reviewed", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    os.environ.update(
        GPU_OFF,
        HF_HUB_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    root = PRIVATE.resolve(strict=True)
    log_dir = Path(os.path.abspath(args.log_dir))
    require(
        log_dir.is_relative_to(root) and log_dir.resolve().is_relative_to(root),
        "the partition log directory must lie under the private root",
    )
    step1 = HERE / "runs" / f"max-{args.campaign}" / "step1"
    require((step1 / "verdict").read_bytes() == b"PASS\n", "campaign collection did not PASS")
    collection = Namespace(
        source=SOURCE,
        keep=step1 / "keep.json",
        manifest=MANIFEST,
        audit_receipt=V4_RECEIPT,
        out=PRIVATE / f"max-partitions-{args.campaign}",
    )
    frozen = [
        "--freeze",
        str(step1 / "freeze.json"),
        "--native-keep",
        str(step1 / "native.json"),
        "--donor",
        str(PRIVATE / f"max-profile-{args.campaign}"),
    ]
    worker = [
        MPY,
        REFERENCE / WORKER,
        "--source",
        SOURCE,
        "--keep",
        collection.keep,
        "--manifest",
        MANIFEST,
        "--audit-receipt",
        V4_RECEIPT,
        "--out",
        collection.out / "worker",
        *frozen,
    ]
    dry = [str(part) for part in (*worker, "--dry-run")]
    if args.dry_run:
        os.execv(MPY, dry)
    require(not collection.out.exists(), "partition collection directory already exists")
    log_dir.mkdir(mode=0o700, parents=True)
    with (log_dir / "stage.log").open("x", buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        for key in ("TMPDIR", "CUDA_CACHE_PATH", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
            directory = log_dir / key.lower()
            directory.mkdir()
            os.environ[key] = str(directory)
        # The donor binding is checked on the CPU before any lock or GPU time is taken.
        sp.run(dry, check=True, stdin=sp.DEVNULL)
        guard = Supervisor(log_dir, 1, estimate=ESTIMATE, stall=STALL)
        with ExitStack() as stack:
            fds = guard.locks(stack)
            guard.calibration(collection, fds, worker_name=WORKER, worker_inputs=frozen)
        print("PARTITIONS SEALED", flush=True)


if __name__ == "__main__":
    if Path(sys.executable) != MPY:
        path = f"{MEASURE}:{REFERENCE}:{LLAMA}/gguf-py"
        os.execve(
            MPY,
            [str(MPY), "-u", __file__, *sys.argv[1:]],
            os.environ | {"PYTHONPATH": path, "PYTHONDONTWRITEBYTECODE": "1"},
        )
    main()
