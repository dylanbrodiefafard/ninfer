"""Reviewed 1214 max-profile campaign; dry runs never acquire GPU locks or use devices."""

import argparse
import hashlib
import json
import os
import re
import subprocess as sp
import sys
from contextlib import ExitStack, suppress
from pathlib import Path

import max_leak as leak
from max_confirmation import selection_verdict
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
ESTIMATES = (1800, 10_800, 21_600, 10_800, 21_600, leak.CAMPAIGN_ESTIMATE)
MODE = {0: "step0", 1: "step1", 2: "step2", 3: "step3", 4: "step4", 5: "step4-leak"}
PACK_ENV = f"{WT}:{LLAMA}:{LLAMA}/gguf-py"
REFERENCE_ENV = f"{MEASURE}:{REFERENCE}:{LLAMA}/gguf-py"
HYBRID_ENV = f"{WT}:{MEASURE}:{REFERENCE}:{LLAMA}/gguf-py"
COLLECTOR = "calibrate_1214_max.py"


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


def step_name(step, attempt, *, speed_only=False):
    name = "step4-speed" if speed_only else MODE[step]
    return name if attempt == 1 else f"{name}-attempt-{attempt}"


def predecessor_verdict(work, args):
    step = 3 if args.step == 5 else args.step - 1
    return work.parent / step_name(step, args.previous_attempt) / "verdict"


def passed_verdict(path):
    verdict = path.read_bytes()
    require(verdict == b"PASS\n", "predecessor did not PASS")
    return hashlib.sha256(verdict).hexdigest()


def predecessor(work, args):
    if args.step == 0:
        return False
    previous = predecessor_verdict(work, args)
    if previous.is_file():
        passed_verdict(previous)
        print(f"Predecessor PASS: {previous.parent.name}")
        return True
    require(args.dry_run, "previous max-profile verdict is required")
    print("Deferred: predecessor and generated inputs do not exist yet.")
    return False


def container(args, work, live, *, image_id=None):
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
    if args.step == 5:
        packages = MPY.parents[1] / "lib/python3.11/site-packages"
        mounts += [
            "-v",
            f"{TURNCTL}:/turnctl:ro",
            "-v",
            f"{packages}:/client-packages:ro",
            "-e",
            "PYTHONPATH=/turnctl:/repo:/client-packages",
            "-v",
            f"{SOURCE}/tokenizer.json:/input/tokenizer.json:ro",
        ]
        if live:
            # Private request bytes travel only over the isolated container's loopback.
            mounts += [
                "-v",
                f"{args.request}:{args.request}:ro",
                "-v",
                f"{args.loop_panel}:{args.loop_panel}:ro",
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
        image=image_id if image_id is not None else args.image,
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
        *(["--attribute-speed"] if args.attribute_speed else []),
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
        if args.step == 3 or (args.dry_run and (args.step == 5 or args.speed_only)):
            check_gdb = ["--require-gdb"] if not args.dry_run else []
            image_id = leak_executable(args, work)["image_id"] if args.step == 5 else None
            sp.run(
                [*container(args, work, False, image_id=image_id), "--dry-run", *check_gdb],
                check=True,
                timeout=120,
            )
        if args.step == 4 and not args.speed_only:
            from max_kl import opus_exclusions

            opus_exclusions()
        if args.step == 5 and not args.dry_run:
            leak.inputs(args.request, args.request_sha256, args.loop_panel, args.loop_panel_sha256)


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


def leak_executable(args, work):
    image_id = sp.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", args.image], text=True, timeout=15
    ).strip()
    require(re.fullmatch(r"sha256:[0-9a-f]{64}", image_id), "invalid runner image ID")
    server_sha = (
        sp.check_output(
            [*container(args, work, False, image_id=image_id), "--server-sha256"],
            text=True,
            timeout=120,
        )
        .rstrip()
        .rpartition("\n")[2]
    )  # The image entrypoint may print a startup banner.
    require(re.fullmatch(r"[0-9a-f]{64}", server_sha), "invalid server binary SHA-256")
    return dict(image_id=image_id, build_dir=BUILD, server_sha256=server_sha)


def leak_campaign(args, work, guard, watch, fds):
    root = args.leak_out
    root.mkdir(mode=0o700, exist_ok=True)
    private_path(root)
    # Bind resumes to the same inputs and measurement code without rereading the full weights.
    executable = leak_executable(args, work)
    guard.check()
    numerics = predecessor_verdict(work, args)
    config = dict(
        numerics=dict(path=str(numerics.relative_to(work.parent)), sha256=passed_verdict(numerics)),
        request_sha256=args.request_sha256,
        loop_panel_sha256=args.loop_panel_sha256,
        port=args.port,
        executable=executable,
    )
    for name, path in (("artifact", work.parent / "step2/superset.ninfer"), ("engram", ENGRAM)):
        info = path.stat()
        config[name] = [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]
    for path in (
        HERE / "max_profile.py",
        HERE / "max_leak.py",
        HERE / "max_gpu.py",
        HERE / "stage1.py",
        HERE / "stage1_gpu.py",
        HERE / "stage1_container.py",
        SOURCE / "tokenizer.json",
        TURNCTL / "tools/reference/deepseek_v4_1_flash/leak_gate_1214.py",
        TURNCTL / "tools/reference/deepseek_v4_1_flash/post_answer_deliberation.py",
    ):
        with path.open("rb") as stream:
            config[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    binding = root / "inputs.json"
    if binding.exists():
        require(load(binding) == config, "sealed replay inputs or executable environment changed")
    else:
        require(not leak.read_prefix(root, executable), "sealed blocks have no input binding")
        leak.write_seal(binding, config)
    prefix = leak.read_prefix(root, executable)
    if len(prefix) < len(leak.BLOCKS):
        check_idle(watch, 25 * GIB)
    for index in range(len(prefix), len(leak.BLOCKS)):
        print(
            f"Running ABBA block {index + 1}/{len(leak.BLOCKS)} ({leak.BLOCKS[index][0]})",
            flush=True,
        )
        guard.run(
            [
                *container(args, work, True, image_id=executable["image_id"]),
                "--image-id",
                executable["image_id"],
                "--attempt",
                str(args.attempt),
                "--block",
                str(index),
                "--port",
                str(args.port),
                "--request",
                str(args.request),
                "--request-sha256",
                args.request_sha256,
                "--loop-panel",
                str(args.loop_panel),
                "--loop-panel-sha256",
                args.loop_panel_sha256,
                "--leak-out",
                str(root),
            ],
            fds,
            progress=work / "heartbeat",
            container=True,
            cap=3 * leak.BLOCK_ESTIMATES[index],
        )
        prefix = leak.read_prefix(root, executable)
        require(len(prefix) == index + 1, "block exited without a seal")
    require(passed_verdict(numerics) == config["numerics"]["sha256"], "numerics verdict changed")
    result = leak.report(prefix)
    leak.write_seal(root / "summary.json", result)
    print(json.dumps(result, sort_keys=True), flush=True)
    require(result["status"] == "pass", f"leak gate {result['status']}")


def execute(args, work):
    from tools.reference.deepseek_v4_1_flash import measure_watchdog as watch

    guard = Supervisor(work, args.step, estimate=ESTIMATES[args.step], stall=leak.STALL)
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
        if args.step == 5:
            leak_campaign(args, work, guard, watch, fds)
            return
        quality = args.step == 4 and not args.speed_only
        if quality:
            check_idle(watch, 61 * GIB, KL_GROUP_FLOOR)
        else:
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
        if quality:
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
        guard.run(container(args, work, True), fds, progress=beat, container=True)
        if args.speed_only:
            band = "met" if (work / "speed.pass").is_file() else "not met"
            print(f"Diagnostic speed band: {band}; see speed.jsonl", flush=True)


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
    parser.add_argument("--speed-only", action="store_true", help="run optional 4a speed/smoke")
    parser.add_argument(
        "--attribute-speed", action="store_true", help="add two short step-3 timing probes"
    )
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--previous-attempt", type=int, default=1)
    parser.add_argument("--port", type=int, default=18077)
    parser.add_argument("--request", type=Path, default=PRIVATE / "turnctl-replay/request-a.json")
    parser.add_argument("--request-sha256")
    parser.add_argument(
        "--loop-panel", type=Path, default=PRIVATE / "turnctl-replay/loop-panel.json"
    )
    parser.add_argument("--loop-panel-sha256")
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
    if args.speed_only and args.step != 4:
        parser.error("only step 4a supports --speed-only")
    if args.attribute_speed and args.step != 3:
        parser.error("only step 3 supports --attribute-speed")
    if args.repeats < 4 or args.repeats % 2:
        parser.error("need an even number of matched wave pairs, at least four")
    if args.execute_reviewed:
        if args.step == 0 and args.ablation_watchdog is None:
            parser.error("step 0 requires the completed --ablation-watchdog watchdog.json")
        if args.step in (0, 1) and args.keep.name != "s-fill-protected.json":
            parser.error("steps 0 and 1 require the selector's s-fill-protected.json")
        if args.step == 5 and (
            not all(
                re.fullmatch(r"[a-f0-9]{64}", digest or "")
                for digest in (args.request_sha256, args.loop_panel_sha256)
            )
            or not 1 <= args.port <= 65535
        ):
            parser.error(
                "step 4 leak needs both approved SHA-256 digests and a valid loopback port"
            )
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
    if args.native_keep:
        args.native_keep = private_path(args.native_keep)
    if args.execute_reviewed and args.step == 5:
        args.request = private_path(args.request)
        args.loop_panel = private_path(args.loop_panel)
    args.collection = PRIVATE / f"max-profile-{args.id}"
    campaign = HERE / "runs" / f"max-{args.id}"
    args.leak_out = PRIVATE / f"max-leak-{args.id}-abba"
    work = campaign / step_name(args.step, args.attempt, speed_only=args.speed_only)
    if args.attempt != 1:
        prior = campaign / step_name(args.step, args.attempt - 1, speed_only=args.speed_only)
        earlier = prior / "verdict"
        # An uncatchable stop leaves no verdict. The GPU keeper still fences removal under locks.
        retry = (
            earlier.read_text() == "FAIL\n"
            if earlier.is_file()
            else args.step == 5 and prior.is_dir()
        )
        require(retry, "retry requires a failed or interrupted prior attempt")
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
