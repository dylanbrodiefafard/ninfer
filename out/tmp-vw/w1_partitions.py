"""Recollect a sealed max-profile campaign's importance as separate partitions on the GPU.

Candidate 3's W1 arm reweights turn-control anchors. The sealed collection stores only O + 4T,
so this launcher reruns that campaign's collection under its own frozen keep and overlay with
`calibrate_1214_max_partitions.py`, under both GPU locks and the measurement watchdog, exactly
as step 1 runs the sealed collector. `--dry-run` checks the bound inputs on the CPU only.
"""

import argparse
import os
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
    parser.add_argument("--log-dir", type=Path, required=True)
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
    step1 = HERE / "runs" / f"max-{args.campaign}" / "step1"
    require((step1 / "verdict").read_bytes() == b"PASS\n", "campaign collection did not PASS")
    collection = Namespace(
        source=SOURCE,
        keep=step1 / "keep.json",
        manifest=MANIFEST,
        audit_receipt=V4_RECEIPT,
        out=PRIVATE / f"max-partitions-{args.campaign}",
    )
    frozen = ["--freeze", str(step1 / "freeze.json"), "--native-keep", str(step1 / "native.json")]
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
    if args.dry_run:
        os.execv(MPY, [str(part) for part in (*worker, "--dry-run")])
    require(not collection.out.exists(), "partition collection directory already exists")
    args.log_dir.mkdir(mode=0o700, parents=True)
    with (args.log_dir / "stage.log").open("x", buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        guard = Supervisor(args.log_dir, 1, estimate=ESTIMATE, stall=STALL)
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
