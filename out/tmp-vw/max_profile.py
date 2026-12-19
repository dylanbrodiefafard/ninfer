"""Reviewed 1214 max-profile campaign; dry runs never acquire GPU locks or use devices."""

import argparse
import json
import os
import re
import subprocess as sp
import sys
from contextlib import ExitStack, suppress
from pathlib import Path

from max_confirmation import selection_verdict
from max_progress import receipt_progress
from stage1 import (
    ENGRAM,
    GIB,
    GPU_OFF,
    HERE,
    IMAGE,
    KL_GROUP_FLOOR,
    LLAMA,
    MANIFEST,
    MEASURE,
    MPY,
    PPY,
    PRIVATE,
    REFERENCE,
    ROOT,
    SOURCE,
    UUID,
    V4_RECEIPT,
    WT,
    Supervisor,
    check_idle,
    docker_command,
    load,
    read_file,
    require,
)

BUILD = "/build/deepseek-1214-maxprofile"
TURNCTL = WT.with_name("deepseek-1214-turnctl")
PROD = ROOT / "models/deepseek-v4.1-flash-1214-cal1/deepseek-v4.1-flash-1214-cal1-dspark.ninfer"
ESTIMATES = (1800, 10_800, 21_600, 10_800, 21_600, 5400)
MODE = {0: "step0", 1: "step1", 2: "step2", 3: "step3", 4: "step4", 5: "step4-leak"}
PACK_ENV = f"{WT}:{LLAMA}:{LLAMA}/gguf-py"
REFERENCE_ENV = f"{MEASURE}:{REFERENCE}:{LLAMA}/gguf-py"
HYBRID_ENV = f"{WT}:{MEASURE}:{REFERENCE}:{LLAMA}/gguf-py"
COLLECTOR = "calibrate_1214_max.py"
LEAK_GATE = "tools.reference.deepseek_v4_1_flash.leak_gate_1214"


def env(path, *, gpu=False):
    result = os.environ | {"PYTHONPATH": path, "TORCHINDUCTOR_COMPILE_THREADS": "1"}
    return result | (GPU_OFF | ({"CUDA_VISIBLE_DEVICES": UUID} if gpu else {}))


def private_path(path):
    require(
        path.resolve(strict=True).is_relative_to(PRIVATE.resolve(strict=True)),
        "expected a path inside the private store",
    )
    return path.resolve(strict=True)


def collect_options(args, keep):
    return argparse.Namespace(
        source=SOURCE, keep=keep, manifest=MANIFEST, audit_receipt=args.audit, out=args.collection
    )


def pack_options(work, keep, protected):
    return [
        PPY,
        HERE / "max_pack.py",
        "--work",
        work,
        "--keep",
        keep,
        *(["--protected", protected] if protected else []),
    ]


def step_name(step, attempt):
    return MODE[step] if attempt == 1 else f"{MODE[step]}-attempt-{attempt}"


def predecessor(work, args):
    if args.step == 0:
        return False
    previous = work.parent / step_name(args.step - 1, args.previous_attempt) / "verdict"
    if previous.is_file():
        require(previous.read_text() == "PASS\n", "predecessor did not PASS")
        return True
    require(args.dry_run, "previous max-profile verdict is required")
    print("Deferred: predecessor and generated inputs do not exist yet.")
    return False


def container(args, work, live):
    mounts = ["-v", f"{WT}:/repo:ro", "-e", "PYTHONPATH=/repo"]
    if args.step == 3 and live:
        mounts += [
            "--cap-add",
            "SYS_PTRACE",
            "-v",
            f"{PROD}:/input/prod.ninfer:ro",
            "-v",
            f"{work.parent / 'step1/freeze.json'}:/input/freeze.json:ro",
        ]
    network = "none"
    if args.step == 5 and live:
        network = "host"  # Only the reviewed loopback control and local candidate are contacted.
        mounts += [
            "-v",
            f"{TURNCTL}:/turnctl:ro",
            "-e",
            f"HOME={Path.home()}",
            "-v",
            f"{MPY.parents[1]}:{MPY.parents[1]}:ro",
            "-v",
            f"{SOURCE}/tokenizer.json:/input/tokenizer.json:ro",
            "-v",
            f"{args.request}:{args.request}:ro",
            "-v",
            f"{args.leak_out}:{args.leak_out}:rw",
        ]
    command = docker_command(
        work,
        args.step,
        live,
        build=BUILD,
        worker="max_gpu.py",
        mounts=mounts,
        network=network,
        image=args.image,
        volume_subpath=Path(BUILD).name,
        speed_priority=True,
    )
    return [
        *command,
        str(args.step),
        "--engram",
        str(ENGRAM),
        "--repeats",
        str(args.repeats),
        "--prod-kv",
        str(args.prod_kv),
        "--cal1-kv",
        str(args.cal1_kv),
    ]


def preflight(args, work):
    read_file(ENGRAM)
    for entry in (args.keep, MANIFEST, SOURCE / "model.safetensors.index.json"):
        read_file(entry)
    chained = predecessor(work, args)
    if args.step <= 1 or args.dry_run:
        keep = args.keep
        options = pack_options(work, keep, None)
        sp.run(
            [*options, "--dry-run", *(["--before-fit"] if args.step <= 1 else [])],
            check=True,
            env=env(PACK_ENV),
        )
    if args.step == 0:
        if args.dry_run:
            sp.run(
                [MPY, HERE / "max_screen.py", "--dry-run", "--out", work / "screen.json"],
                env=env(REFERENCE_ENV),
                check=True,
            )
    elif args.step == 1:
        require(not args.collection.exists(), "collection directory already exists")
        if args.dry_run:
            call = collect_options(args, args.keep)
            sp.run(
                [
                    MPY,
                    REFERENCE / COLLECTOR,
                    "--source",
                    call.source,
                    "--keep",
                    call.keep,
                    "--manifest",
                    call.manifest,
                    "--audit-receipt",
                    call.audit_receipt,
                    "--out",
                    call.out,
                    "--dry-run",
                ],
                check=True,
                env=env(REFERENCE_ENV),
            )
    elif args.step == 2 and chained:
        for item in (
            "gate-passed",
            "manifest-audit-result.json",
            "worker/imatrix-llama-collector.gguf",
        ):
            read_file(args.collection / item)
    elif args.step >= 3:
        if chained:
            read_file(work.parent / "step2/superset.ninfer")
        if args.step == 3:
            read_file(PROD)
        if args.dry_run or args.step == 3:
            check_gdb = ["--require-gdb"] if not args.dry_run else []
            sp.run(
                [*container(args, work, False), "--dry-run", *check_gdb], check=True, timeout=120
            )
        if args.step == 4:
            from stage1_kl import panel_receipt

            for view in ("work", "decomp"):
                panel_receipt(view)
        if args.step == 5:
            if args.dry_run:
                sp.run(
                    [MPY, "-m", LEAK_GATE, "--dry-run", "--tokenizer", SOURCE / "tokenizer.json"],
                    env=env(str(TURNCTL)),
                    cwd=TURNCTL,
                    check=True,
                )
            else:
                require(
                    re.fullmatch(r"[a-f0-9]{64}", args.request_sha256 or ""),
                    "supply the independently approved context-875 request SHA-256",
                )
                require(
                    args.control_port
                    and 1 <= args.control_port <= 65535
                    and 1 <= args.port <= 65535
                    and args.control_port != args.port,
                    "supply distinct candidate and trusted concurrent cal1 loopback ports",
                )
                read_file(args.request)
                read_file(args.control_receipt)
                receipt = load(args.control_receipt)
                require(
                    receipt.get("profile") == "cal1"
                    and receipt.get("request_sha256") == args.request_sha256
                    and receipt.get("port") == args.control_port
                    and receipt.get("verified_matching_settings") is True,
                    "control receipt must attest to a dedicated matching cal1 arm",
                )


def freeze_inputs(args, work):
    proposal = work / "proposal.json"
    proposal.write_bytes(args.keep.read_bytes())
    protected = work / "protected.json"
    protected.write_bytes(private_path(args.keep.parent / "PROTECTED.json").read_bytes())
    sp.run(
        [
            *pack_options(work, proposal, protected),
            "--confirmation",
            work.parent / "step0/screen.json",
            "--selector-report",
            private_path(args.keep.parent / "report.json"),
            "--hot-mirror-min-bytes",
            str(args.hot_mirror_min_bytes),
            *(["--native-keep", args.native_keep] if args.native_keep else []),
        ],
        env=env(PACK_ENV),
        check=True,
    )


def execute(args, work):
    from tools.reference.deepseek_v4_1_flash import measure_watchdog as watch

    guard = Supervisor(work, args.step, estimate=ESTIMATES[args.step], stall=1200)
    beat = work / "heartbeat"
    step1 = work.parent / "step1"
    confirmation = work.parent / "step0/screen.json"
    keep = step1 / "keep.json"
    frozen_args = ("--freeze", step1 / "freeze.json", "--native-keep", step1 / "native.json")
    if args.step == 1:
        freeze_inputs(args, work)
    if args.step >= 2:
        require(
            args.keep.read_bytes() == (step1 / "proposal.json").read_bytes(),
            "proposal differs from the campaign's frozen selection",
        )
        supplied = (
            *pack_options(work, keep, step1 / "protected.json"),
            *frozen_args,
            "--confirmation",
            confirmation,
            "--audit-receipt",
            args.audit,
            "--collection",
            args.collection,
        )
        if args.step == 2:
            # No GPU devices or locks during quantization.
            guard.run(["ionice", "-c3", *supplied], [], progress=beat, env=env(PACK_ENV))
            return
        guard.run(
            [*supplied, "--check-packed", work.parent / "step2/superset.ninfer"],
            [],
            env=env(PACK_ENV),
        )
    with ExitStack() as stack:
        fds = guard.locks(stack)
        if args.step == 1:
            guard.calibration(
                collect_options(args, keep),
                fds,
                worker_name=COLLECTOR,
                worker_inputs=list(map(str, frozen_args)),
            )
            return
        check_idle(watch, (45 if args.step == 0 else 25) * GIB)
        gpu_env = {watch.HEARTBEAT_ENV: str(beat)}
        if args.step == 0:
            guard.run(
                [
                    MPY,
                    HERE / "max_screen.py",
                    "--outliers",
                    args.keep.parent / "outlier-report.json",
                    "--ablation",
                    work / "ablation.json",
                    "--out",
                    work / "screen.json",
                ],
                fds,
                progress=beat,
                env=env(REFERENCE_ENV, gpu=True) | gpu_env,
            )
            return
        command = container(args, work, True)
        if args.step == 4:
            guard.run(command, fds, progress=beat, container=True)
            require((work / "speed.pass").is_file(), "speed band not met")
            check_idle(watch, 61 * GIB, KL_GROUP_FLOOR)
            guard.run(
                [
                    MPY,
                    HERE / "max_screen.py",
                    "--keep",
                    keep,
                    "--native-keep",
                    work.parent / "step1/native.json",
                    "--artifact",
                    work.parent / "step2/superset.ninfer",
                    "--confirmation",
                    confirmation,
                    "--out",
                    work / "precision.json",
                ],
                fds,
                progress=beat,
                env=env(HYBRID_ENV, gpu=True) | gpu_env,
            )
            guard.run(
                [MPY, HERE / "max_kl.py", work, keep, confirmation],
                fds,
                progress=beat,
                env=env(HYBRID_ENV, gpu=True) | gpu_env,
            )
            return
        completed = None
        if args.step == 5:
            args.leak_out.mkdir(mode=0o700)
            (args.leak_out / "control.json").write_text(args.control_receipt.read_text())
            command += [
                "--port",
                str(args.port),
                "--control-port",
                str(args.control_port),
                "--request",
                str(args.request),
                "--request-sha256",
                args.request_sha256,
                "--leak-out",
                str(args.leak_out),
                "--client-python",
                str(MPY),
            ]
            completed = receipt_progress(args.leak_out)
        guard.run(command, fds, progress=beat, completed=completed, container=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=int, choices=MODE)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute-reviewed", action="store_true")
    parser.add_argument("--keep", type=Path, required=True)
    parser.add_argument("--native-keep", type=Path, help="step-1 approved sensitivity upgrades")
    parser.add_argument("--ablation-watchdog", type=Path)
    parser.add_argument("--ablation-output", type=Path, default=PRIVATE / "turnctl-confirmation")
    parser.add_argument("--audit", type=Path, default=V4_RECEIPT)
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--hot-mirror-min-bytes", type=int, default=0)
    parser.add_argument("--prod-kv", type=int, default=2_970_000)
    parser.add_argument("--cal1-kv", type=int, default=2_970_000)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--previous-attempt", type=int, default=1)
    parser.add_argument("--port", type=int, default=18077)
    parser.add_argument("--control-port", type=int)
    parser.add_argument("--control-receipt", type=Path)
    parser.add_argument("--request", type=Path, default=PRIVATE / "turnctl-replay/request-a.json")
    parser.add_argument("--request-sha256")
    parser.add_argument("id")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", args.id):
        parser.error("invalid campaign ID")
    if (
        args.attempt < 1
        or args.previous_attempt < 1
        or (args.attempt != 1 and args.step < 3)
        or (args.previous_attempt != 1 and args.step < 4)
    ):
        parser.error("only numerics, qualification and leak allow immutable retries")
    if args.repeats < 4 or args.repeats % 2:
        parser.error("need an even number of matched wave pairs, at least four")
    if args.execute_reviewed:
        if args.step == 0 and args.ablation_watchdog is None:
            parser.error("step 0 requires the completed --ablation-watchdog watchdog.json")
        if args.step in (0, 1) and args.keep.name != "s-fill-protected.json":
            parser.error("steps 0 and 1 require the selector's s-fill-protected.json")
        if args.step == 5 and args.control_receipt is None:
            parser.error("step 4 leak needs a trusted control receipt and concurrent endpoint")
    os.umask(0o077)
    os.environ.update(
        GPU_OFF,
        HF_HUB_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    os.environ.pop("NINFER_DEEPSEEK_ROUND_TIMING", None)
    args.keep = args.keep.resolve(strict=True)
    if args.native_keep and args.step != 1:
        parser.error("only step 1 selects additional native records")
    if not 0 <= args.hot_mirror_min_bytes < 1 << 63 or (
        args.step != 1 and args.hot_mirror_min_bytes
    ):
        parser.error("only step 1 freezes the Hot mirror floor; it must be nonnegative")
    for name in ("control_receipt", "native_keep"):
        if path := getattr(args, name):
            setattr(args, name, private_path(path))
    if args.execute_reviewed and args.step == 5:
        args.request = private_path(args.request)
    args.collection = PRIVATE / f"max-profile-{args.id}"
    campaign = HERE / "runs" / f"max-{args.id}"
    suffix = "" if args.attempt == 1 else f"-attempt-{args.attempt}"
    args.leak_out = PRIVATE / f"max-leak-{args.id}{suffix}"
    work = campaign / step_name(args.step, args.attempt)
    if args.attempt != 1:
        earlier = campaign / step_name(args.step, args.attempt - 1) / "verdict"
        require(
            earlier.is_file() and earlier.read_text() == "FAIL\n", "retry requires the prior FAIL"
        )
    if args.dry_run:
        require(not work.exists(), "step output already exists")
        # Preflight does not create a campaign directory, reserve GPUs, or open the leak request.
        preflight(args, work)
        print("CPU DRY RUN PASS")
        return 0
    ablation = None
    if args.step == 0:
        watchdog = args.ablation_watchdog
        require(
            watchdog.is_file(), "awaiting completed ablation watchdog receipt; retry this command"
        )
        watchdog = private_path(watchdog)
        require(load(watchdog)["exit_status"] == 0, "ablation watchdog did not pass")
        ablation = selection_verdict(
            private_path(args.keep.parent), private_path(args.ablation_output), watchdog
        )
    work.mkdir(mode=0o700, parents=True)
    if ablation is not None:
        with (work / "ablation.json").open("x") as stream:
            json.dump(ablation, stream, allow_nan=False)
    with (work / "stage.log").open("x", buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        status = "FAIL"
        try:
            preflight(args, work)
            for key in ("TMPDIR", "CUDA_CACHE_PATH", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
                directory = work / key.lower()
                directory.mkdir()
                os.environ[key] = str(directory)
            execute(args, work)
            status = "PASS"
        finally:
            with suppress(FileNotFoundError):
                (work / "heartbeat").unlink()
            staged = work / "verdict.tmp"
            staged.write_text(status + "\n")
            staged.rename(work / "verdict")
    return 0


if __name__ == "__main__":
    if Path(sys.executable) != MPY:
        os.execve(
            MPY,
            [str(MPY), "-u", __file__, *sys.argv[1:]],
            env(REFERENCE_ENV) | {"PYTHONDONTWRITEBYTECODE": "1"},
        )
    sys.exit(main())
