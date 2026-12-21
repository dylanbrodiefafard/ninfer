#!/usr/bin/env python3
"""Prepare bounded 1214 target feature capture; --dry-run performs only host checks."""

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from count_routes import M0, ROOT

HERE = Path(__file__).resolve().parent
PRIVATE = Path("/home/battlefront/ai/deepseek-1214-calib/private")
TRAIN = HERE.parents[2] / "deepseek-1214-measure/out/tmp-measure/calibration-1m.json"
GGUF = ROOT / "ninfer-dylan/out/tmp-1214-cal1/text"
TARGET = GGUF / "DeepSeek-V4.1-Flash-1214-Coder-layout-IQ2_XXS-00001-of-00006.gguf"
ENGRAM = PRIVATE.parent.parent / (
    "deepseek-v4.1-flash-1214-ninfer/engram/DeepSeek-V4.1-Flash-1214-Q2_K-00005-of-00006.gguf"
)
LOCKS = (Path("/tmp/ninfer-gpu-queue.lock"), ROOT / ".ninfer-coordination/gpu.lock")
START_GIB = 64
STOP_GIB = 24
CAP_SECONDS = 1780  # Leave time to kill and reap before 30 minutes.


def memory_gib() -> float:
    with Path("/proc/meminfo").open() as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1 << 20)
    raise RuntimeError("missing MemAvailable")


def public_inputs():
    dump = M0 / "dumps/teacher"
    rows = [json.loads(line) for line in (dump / "sequences.jsonl").read_text().splitlines()]
    tokens = dump / "tokens.i32"
    if tokens.stat().st_size != 4 * sum(s["n_tokens"] for s in rows):
        raise ValueError("incomplete public token dump")
    return [(tokens, s["start"], s["n_tokens"]) for s in rows]


def private_inputs():
    receipt = json.loads(TRAIN.read_text())
    root = Path(receipt["rendered"]).resolve(strict=True)
    if not root.is_relative_to(PRIVATE.resolve(strict=True)) or receipt["split"] != "calibration":
        raise ValueError("expected the local private training receipt")
    inputs = []
    for row in receipt["sessions"]:
        if not row["base"] or row["length"] < 2048:
            continue
        path = (root / row["tokens"]).resolve(strict=True)
        if not path.is_relative_to(root) or path.stat().st_size != 4 * row["source_length"]:
            raise ValueError("invalid private token file")
        inputs.append((path, 0, 2048))
        if len(inputs) == 16:
            return inputs
    raise ValueError("expected 16 calibration sessions with 2048-token prefixes")


def assert_idle(gpu: str) -> None:
    status = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            gpu,
            "--query-gpu=name,uuid,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=4,
    ).strip()
    name, uuid, used_mib = (part.strip() for part in status.split(","))
    if "RTX 5090" not in name or uuid != gpu or int(used_mib) > 1024:
        raise RuntimeError("selected RTX 5090 is not idle")
    busy = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader"],
        text=True,
        timeout=4,
    )
    if busy.strip():
        raise RuntimeError("selected RTX 5090 has a compute client")


def capture(collector, gpu, inputs, destination) -> None:
    deadline = time.monotonic() + CAP_SECONDS
    with ExitStack() as stack:
        locks = [stack.enter_context(path.open("ab")) for path in LOCKS]
        for lock in locks:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if memory_gib() < START_GIB:
            raise RuntimeError(f"need at least {START_GIB} GiB MemAvailable")
        assert_idle(gpu)
        with tempfile.TemporaryDirectory(dir=PRIVATE, prefix="dspark-staging-") as tmp:
            stage = Path(tmp)
            for i, (path, start, size) in enumerate(inputs):
                with path.open("rb") as f:
                    f.seek(4 * start)
                    tokens = f.read(4 * size)
                if len(tokens) != 4 * size:
                    raise ValueError("truncated token input")
                (stage / f"{i}.u32").write_bytes(tokens)
            with (
                (stage / "capture.log").open("wb") as log,
                subprocess.Popen(
                    [
                        "timeout",
                        "--foreground",
                        "--kill-after=3s",
                        str(max(1, int(deadline - time.monotonic()))),
                        collector,
                        str(len(inputs)),
                        TARGET,
                        ENGRAM,
                    ],
                    cwd=stage,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                    stdout=log,
                    stderr=log,
                    start_new_session=True,
                    pass_fds=tuple(lock.fileno() for lock in locks),
                ) as child,
            ):
                try:
                    while child.poll() is None:
                        if time.monotonic() >= deadline or memory_gib() < STOP_GIB:
                            raise RuntimeError("feature capture exceeded its deadline or RAM floor")
                        time.sleep(1)
                finally:
                    if child.poll() is None:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
                if child.returncode:
                    raise RuntimeError(f"feature collector exited with status {child.returncode}")
            for i, (_, _, size) in enumerate(inputs):
                if (stage / f"{i}.bf16").stat().st_size != size * 3 * 5120 * 2:
                    raise ValueError("incomplete feature capture")
            destination.mkdir(mode=0o700)
            for path in stage.iterdir():
                path.rename(destination / path.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--corpus", required=True, choices=("public", "private"))
    parser.add_argument("--collector", type=Path, help="Host-built capture_features executable")
    args = parser.parse_args()
    if args.execute:
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not gpu.startswith("GPU-") or "," in gpu:
            parser.error(
                "execution requires one explicitly selected RTX 5090 UUID in CUDA_VISIBLE_DEVICES"
            )
        if args.collector is None or not os.access(args.collector, os.X_OK):
            parser.error("execution requires a host-built --collector")
        if any(os.environ.get(v) != "" for v in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")):
            parser.error("HIP_VISIBLE_DEVICES and ROCR_VISIBLE_DEVICES must be empty")
    try:
        for i in range(1, 6):
            path = TARGET.with_name(TARGET.name.replace("00001-of-", f"{i:05d}-of-"))
            if not path.is_file():
                raise ValueError("missing cal1 GGUF split")
        if not ENGRAM.is_file():
            raise ValueError("missing 1214 Engram GGUF")
        inputs = public_inputs() if args.corpus == "public" else private_inputs()
        tokens = sum(n for _, _, n in inputs)
        if shutil.disk_usage(PRIVATE).free < tokens * (3 * 5120 * 2 + 4) + (1 << 30):
            raise ValueError("insufficient private scratch space")
        dest = PRIVATE / f"dspark-1214-{args.corpus}-features"
        if dest.exists() or dest.is_symlink():
            raise ValueError("capture destination already exists")
        if args.dry_run:
            print(
                f"{args.corpus}: {len(inputs)} sequences, {tokens} tokens; no GPU query, locks or writes"
            )
            print(
                f"Capture cap: {CAP_SECONDS}s; MemAvailable: start {START_GIB} GiB, stop {STOP_GIB} GiB"
            )
            return
        capture(args.collector.resolve(strict=True), gpu, inputs, dest)
        print(f"Captured {len(inputs)} sequences, {tokens} tokens")
    except OSError as error:
        # Host errors may carry private session paths; do not print them.
        parser.exit(1, f"Capture failed: {type(error).__name__} (errno {error.errno})\n")
    except (ValueError, RuntimeError, subprocess.SubprocessError) as error:
        # External tools and JSON parsing can include source data in exception messages.
        message = str(error) if type(error) in (ValueError, RuntimeError) else type(error).__name__
        parser.exit(1, f"Capture failed: {message}\n")


if __name__ == "__main__":
    main()
