"""Off-hours supervisor. Dry runs never acquire a lock or sample a GPU."""

import argparse
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess as sp
import sys
import time
from contextlib import ExitStack, suppress
from pathlib import Path
from uuid import uuid4

HERE = Path(__file__).resolve().parent
WT = HERE.parents[1]
ROOT = WT.parents[2]
HOME = Path.home()
PRIVATE = HOME / "ai/deepseek-1214-calib/private"
V4 = PRIVATE / "corrected-calib-1214-v4"
SOURCE = ROOT.parent / "models/deepseek_v4.1_flash_1214"
KEEP = V4 / "v4-candidates/keeps/extra-1p5.json"
MANIFEST = V4 / "calibration/manifest.json"
BASE = ROOT / "out/tmp-1214-cal1/deepseek-v4.1-flash-1214-cal1-dspark.ninfer"
ENGRAM = (
    HOME / "ai/deepseek-v4.1-flash-1214-ninfer/engram/deepseek-v4.1-flash-1214-engram-iq4nl.bin"
)
MEASURE = WT.with_name("deepseek-1214-measure")
REFERENCE = WT / "tools/reference/deepseek_v4_1_flash"
MPY = MEASURE / "out/tmp-measure/.venv/bin/python3.11"
LLAMA = ROOT / "out/tmp-1214/llama.cpp"
PPY = LLAMA.with_name("pipeline") / ".venv/bin/python3.11"
BUILD = "/build/deepseek-1214-varwidth"
INCUMBENT = "/build/deepseek-1214-prod"
IMAGE = "local/ninfer-builder:dual-gpu"
UUID = "GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810"
PCIS = ("0000:03:00.0", "0000:16:00.0")
GIB = 1 << 30
# Upper planning estimates, not performance claims. KL runs two full/quantized sweeps per view.
ESTIMATES = (7920, 4200, 5400, 15000)
STALLS = (900, 1200, 1200, 1200)
LOCKS = (Path("/tmp/ninfer-gpu-queue.lock"), ROOT.parent / ".ninfer-coordination/gpu.lock")
GPU_OFF = dict.fromkeys(("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"), "")
AUDIT_MODULE = "tools.reference.deepseek_v4_1_flash"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def load(path):
    return json.loads(path.read_text())


def read_file(path):
    require(path.is_file() and os.access(path, os.R_OK), f"unreadable input: {path}")


def calibration_privacy(audit):
    """Do not send transcript or evidence paths to check_bound, which hashes file contents."""
    receipt = load(audit)
    call = receipt["invocation"]
    require(
        receipt["summary"]["passed"] == 1
        and receipt["checkpoint_id"] == "1214"
        and call["consumer"] == "corpus-calibration"
        and call["source"] == str(SOURCE.resolve())
        and call["manifest"] == str(MANIFEST),
        "calibration receipt does not admit these inputs",
    )
    safe_dirs = {
        V4 / "calibration" / name: suffix
        for name, suffix in (("tokens", ".u32"), ("groups", ".u8"), ("roles", ".u8"))
    }

    def safe(path, binding):
        if path != path.resolve():
            return False
        if path.parent == SOURCE:
            return (path.suffix == ".safetensors" and isinstance(binding, list)) or path.name in {
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "model.safetensors.index.json",
            }
        if path.is_relative_to(MEASURE / "tools"):
            return path.suffix == ".py"
        return path == MANIFEST or safe_dirs.get(path.parent) == path.suffix

    require(
        all(safe(Path(path), binding) for path, binding in receipt["bindings"].items()),
        "privacy block: the calibration watchdog/packer would reopen transcript or other "
        "non-numeric evidence bindings; a transcript-free receipt from the audit authority is required",
    )


def ram_headroom():
    mem = next(
        line
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    free = int(mem.split()[1]) * 1024
    group = next(
        line[4:]
        for line in Path("/proc/self/cgroup").read_text().splitlines()
        if line.startswith("0::/")
    )
    root = Path("/sys/fs/cgroup")
    path = root / group
    for scope in (path, *path.parents):
        if not scope.is_relative_to(root):
            break
        current = scope / "memory.current"
        if current.is_file():
            stats = dict(line.split() for line in (scope / "memory.stat").read_text().splitlines())
            usage = max(0, int(current.read_text()) - int(stats["inactive_file"]))
            for key in ("memory.high", "memory.max"):
                ceiling = (scope / key).read_text().strip()
                if ceiling != "max":
                    free = min(free, int(ceiling) - usage)
    return free


def check_ram(floor):
    free = ram_headroom()
    require(free >= floor, f"RAM headroom {free / GIB:.1f} GiB < {floor / GIB:.1f} GiB")


def check_idle(watchdog, floor):
    # Use the watchdog's complete NVIDIA process list; AMD sysfs checks both named helpers.
    require(watchdog.select_device() == UUID, "unexpected 5090")
    start = time.monotonic()
    while True:
        sample = time.monotonic()
        used, _, pids = watchdog.gpu_sample(UUID)
        require(not pids and used < 1024, "5090 is not idle")
        util = int(
            sp.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    UUID,
                    "--query-gpu=utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                timeout=3,
            )
        )
        require(0 <= util <= 5, "5090 is not idle")
        for pci in PCIS:
            device = Path("/sys/bus/pci/devices") / pci
            require(
                0 <= int((device / "gpu_busy_percent").read_text()) <= 5
                and 0 <= int((device / "mem_info_vram_used").read_text()) < GIB,
                f"helper {pci} is not idle",
            )
        require(time.monotonic() - sample < 1.5, "GPU idle telemetry is too slow")
        check_ram(floor)
        if sample - start >= 5:
            return
        time.sleep(max(0, sample + 1 - time.monotonic()))


def docker_command(work, step, gpu, name=None):
    python = Path(sys.executable).resolve()
    cmd = [
        "docker",
        "run",
        "--pull=never",
        "--rm",
        "--init",
        "--network=none",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--ulimit",
        "core=0",
        "--ulimit",
        "memlock=-1",
        "-e",
        "HOME=/tmp",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-v",
        f"{HERE / 'stage1_gpu.py'}:/stage1_gpu.py:ro",
        "-v",
        f"{python.parents[1]}:{python.parents[1]}:ro",
        "--mount",
        f"type=volume,source=ninfer-dylan-varwidth-build,target={BUILD},volume-nocopy,readonly",
    ]
    if step == 3:
        cmd += [
            "--mount",
            (
                "type=volume,source=ninfer-dual-gpu-build-cache,"
                f"target={INCUMBENT},volume-subpath=deepseek-1214-prod,volume-nocopy,readonly"
            ),
        ]
    if gpu:
        cmd += [
            "--name",
            name,
            "--device",
            f"nvidia.com/gpu={UUID}",
            "--device",
            "/dev/kfd",
            "--device",
            "/dev/dri/renderD128",
            "--device",
            "/dev/dri/renderD129",
            "--group-add",
            "993",
            "-e",
            f"CUDA_VISIBLE_DEVICES={UUID}",
            "-e",
            "TMPDIR=/qualification/tmpdir",
            "-e",
            "ROCR_VISIBLE_DEVICES=GPU-61cf1f37e8b26ed6,GPU-c2146e1b61370523",
            "-v",
            f"{BASE}:{BASE}:ro",
            "-v",
            f"{ENGRAM}:{ENGRAM}:ro",
            "-v",
            f"{work.parent / 'step2' / 'superset.ninfer'}:/input/superset.ninfer:ro",
            "-v",
            f"{work}:/qualification:rw",
        ]
    else:
        # The build image has the CUDA link stub, but no libcuda.so.1 alias without CDI.
        cmd += ["--runtime=runc", "-e", "NVIDIA_VISIBLE_DEVICES=void"]
    cmd += [IMAGE]
    if not gpu:
        cmd += [
            "sh",
            "-ec",
            (
                "ln -s /usr/local/cuda/lib64/stubs/libcuda.so /tmp/libcuda.so.1; "
                'export LD_LIBRARY_PATH=/tmp:$LD_LIBRARY_PATH; exec "$@"'
            ),
            "preflight",
        ]
    return [*cmd, str(python), "/stage1_gpu.py"]


class Supervisor:
    def __init__(self, work, step):
        self.work, self.step = work, step
        self.cancelled = None
        self.deadline = time.monotonic() + 3 * ESTIMATES[step - 1]
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, self.cancel)

    def cancel(self, signum, _frame):
        self.cancelled = signum

    def check(self):
        require(self.cancelled is None, f"cancelled (signal {self.cancelled})")
        require(time.monotonic() < self.deadline, "3x estimate cap reached")

    def locks(self, stack):
        fds = []
        for path in LOCKS:
            fd = stack.enter_context(path.open("a")).fileno()
            while True:
                self.check()
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(1)
            fds.append(fd)
        return fds

    def run(self, args, fds, *, env=None, progress=None, container=None):
        from tools.reference.deepseek_v4_1_flash import measure_watchdog as watch

        self.check()
        last = time.monotonic()
        milestones = (progress, self.work / "stage.log") if self.step == 2 else (progress,)
        stamps = {path: path.stat().st_mtime_ns for path in milestones if path and path.is_file()}
        job = sp.Popen(args, start_new_session=True, pass_fds=fds, env=env, stdin=sp.DEVNULL)
        try:
            while True:
                self.check()
                for path in milestones:
                    if path and path.is_file():
                        stamp = path.stat().st_mtime_ns
                        if stamp != stamps.get(path):
                            stamps[path], last = stamp, time.monotonic()
                require(time.monotonic() - last < STALLS[self.step - 1], "workload stalled")
                check_ram(20 * GIB)
                if job.poll() is not None:
                    require(job.returncode == 0, f"workload exit {job.returncode}")
                    require(not watch.group_rss(job.pid), "workload left live children")
                    return
                time.sleep(1)
        finally:
            try:
                if container and job.poll() is None:
                    # The daemon, not the foreground client, owns the GPU processes.
                    sp.run(["docker", "stop", "--time", "10", container], check=False, timeout=25)
            finally:
                if job.poll() is None or watch.group_rss(job.pid):
                    watch.stop(job)
                if container and job.returncode != 0:
                    ids = sp.check_output(
                        ["docker", "ps", "-aq", "--filter", f"name=^/{container}$"],
                        text=True,
                        timeout=10,
                    )
                    if ids.strip():
                        sp.run(["docker", "rm", "-f", container], check=True, timeout=30)

    def calibration(self, args, fds):
        import collect_1214_code

        from tools.reference.deepseek_v4_1_flash import measure_watchdog as watch

        def measure(directory, worker):
            peak = watch.plan_peak_ram_bytes(worker)
            check_idle(watch, peak + 25 * GIB)
            self.check()

            class CalibrationWatchdog(watch.Watchdog):
                def sample(self, uuid, group, timeout):
                    check_ram(20 * GIB)
                    return super().sample(uuid, group, timeout)

            gate = CalibrationWatchdog()
            for sig in (signal.SIGINT, signal.SIGTERM):
                signal.signal(sig, gate.cancel)
            started = time.monotonic()
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=UUID,
                TORCHINDUCTOR_COMPILE_THREADS="1",
                **{watch.HEARTBEAT_ENV: str(directory / "heartbeat")},
            )
            job = sp.Popen(worker, env=env, start_new_session=True, pass_fds=fds, stdin=sp.DEVNULL)
            status, reason = 1, "watchdog failed"
            try:
                status, reason = gate.monitor(
                    job, UUID, self.deadline, directory / "heartbeat", STALLS[0], started
                )
            finally:
                try:
                    if job.poll() is None or watch.group_rss(job.pid):
                        watch.stop(job)
                finally:
                    for sig in (signal.SIGINT, signal.SIGTERM):
                        signal.signal(sig, self.cancel)
                    self.cancelled = gate.cancel_signal
                    with (directory / "watchdog.json").open("x") as report:
                        json.dump(dict(exit_status=status, reason=reason, **gate.peaks), report)
            require(status == 0, f"measurement watchdog: {reason}")

        collect_1214_code.collect(PRIVATE, args, measure)
        self.check()


def preflight(args, work, dry):
    for path in (BASE, ENGRAM, KEEP, MANIFEST, SOURCE / "model.safetensors.index.json"):
        read_file(path)
    if args.step <= 2:
        read_file(args.audit)
        require(
            args.audit.is_relative_to(V4 / "audit") and args.audit == args.audit.resolve(),
            "calibration receipt must be a regular path under the v4 audit directory",
        )
    if dry:
        sp.run(
            [PPY, HERE / "stage1_pack.py", "--preflight"],
            check=True,
            env=os.environ | GPU_OFF | {"PYTHONPATH": f"{WT}:{LLAMA}:{LLAMA}/gguf-py"},
        )
    if args.step == 1:
        require(not args.cal.exists(), "collection directory already exists")
        if dry:
            sp.run(
                [MPY, REFERENCE / "calibrate_1214_code.py", "--help"],
                check=True,
                stdout=sp.DEVNULL,
                env=os.environ | GPU_OFF,
            )
    if args.step == 2:
        require(
            shutil.disk_usage(HERE).free >= BASE.stat().st_size + 8 * GIB,
            "insufficient space for a copy of the base plus the delta and pack scratch",
        )
        read_file(LLAMA / "build-cpu/bin/llama-quantize")
        require(
            sp.check_output(["git", "-C", LLAMA, "rev-parse", "HEAD"], text=True).strip()
            == "e2dd959dea2a65f86019e6e99ad0c593d58eded1",
            "wrong cal1 quantizer source revision",
        )
        if dry:
            sp.run(
                [PPY, "-m", "tools.convert.deepseek_v4_1_flash.pack_1214_delta", "--help"],
                check=True,
                stdout=sp.DEVNULL,
                env=os.environ | GPU_OFF | {"PYTHONPATH": f"{WT}:{LLAMA}:{LLAMA}/gguf-py"},
            )
    if args.step >= 3 and dry:
        sp.run(
            [*docker_command(work, args.step, False), str(args.step), "--dry-run"],
            check=True,
            timeout=90,
        )
    if args.step == 4:
        from stage1_kl import panel_receipt

        for view in ("work", "decomp"):
            panel_receipt(view)
    if args.step > 1:
        previous = work.parent / f"step{args.step - 1}" / "verdict"
        if not previous.is_file() and dry:
            print("Deferred: predecessor verdict and generated inputs do not exist yet.")
        else:
            require(
                previous.is_file() and previous.read_text() == "PASS\n", "predecessor did not PASS"
            )
        if args.step == 2 and previous.is_file():
            for entry in (
                "gate-passed",
                "manifest-audit-result.json",
                "worker/imatrix-llama-collector.gguf",
            ):
                read_file(args.cal / entry)
        if args.step >= 3 and previous.is_file():
            read_file(work.parent / "step2/superset.ninfer")
    if args.step <= 2:
        calibration_privacy(args.audit)


def execute(args, work):
    from tools.reference.deepseek_v4_1_flash import measure_watchdog as watch

    guard = Supervisor(work, args.step)
    beat = work / "heartbeat"
    with ExitStack() as stack:
        fds = guard.locks(stack)
        if args.step == 1:
            guard.calibration(
                argparse.Namespace(
                    source=SOURCE,
                    keep=KEEP,
                    manifest=MANIFEST,
                    audit_receipt=args.audit,
                    out=args.cal,
                ),
                fds,
            )
            return
        check_idle(watch, (61 if args.step == 4 else 25) * GIB)
        if args.step == 2:
            guard.run(
                [PPY, HERE / "stage1_pack.py", args.audit, args.cal, work],
                fds,
                progress=beat,
                env=os.environ | {"PYTHONPATH": f"{WT}:{LLAMA}:{LLAMA}/gguf-py"},
            )
        else:
            name = f"ninfer-stage1-{uuid4().hex}"
            guard.run(
                [
                    *docker_command(work, args.step, True, name),
                    str(args.step),
                    str(args.repeats),
                    str(BASE),
                    str(ENGRAM),
                ],
                fds,
                progress=beat,
                container=name,
            )
            if args.step == 4:
                guard.check()
                check_idle(watch, 61 * GIB)
                guard.run(
                    [MPY, HERE / "stage1_kl.py", work],
                    fds,
                    progress=beat,
                    env=os.environ
                    | {
                        "CUDA_VISIBLE_DEVICES": UUID,
                        "TORCHINDUCTOR_COMPILE_THREADS": "1",
                        "PYTHONPATH": f"{WT}:{LLAMA}/gguf-py",
                    },
                )
                require(
                    (work / "speed.pass").is_file(), "speed band not met; review paired metrics"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=int, choices=range(1, 5))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute-reviewed", action="store_true")
    parser.add_argument("run_id", help="Fresh campaign ID, shared by all four steps")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--audit", type=Path, default=V4 / "audit/calibration.receipt.json")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", args.run_id) or args.repeats < 3:
        parser.error("invalid run ID or fewer than three paired samples")
    os.umask(0o077)
    os.environ.update(GPU_OFF, HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    os.environ.pop("NINFER_DEEPSEEK_ROUND_TIMING", None)
    args.cal = PRIVATE / f"stage1-code-{args.run_id}"
    work = HERE / "runs" / args.run_id / f"step{args.step}"
    if args.dry_run:
        try:
            require(not work.exists(), "step output already exists")
            preflight(args, work, True)
        except (RuntimeError, OSError, ValueError, sp.SubprocessError) as exc:
            print(f"DRY RUN BLOCKED: {exc}", file=sys.stderr)
            return 1
        print("DRY RUN PASS (no GPU or locks)")
        return 0
    work.mkdir(mode=0o700, parents=True)
    with (work / "stage.log").open("x", buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        status = "FAIL"
        try:
            require(
                time.localtime()[:5] >= (2026, 12, 18, 17, 0), "production window has not ended"
            )
            preflight(args, work, False)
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
    # Import the measurement authority, not the similarly named reference tree in this checkout.
    if Path(sys.executable) != MPY:
        os.execve(
            MPY,
            [str(MPY), "-u", __file__, *sys.argv[1:]],
            os.environ | GPU_OFF | {"PYTHONPATH": f"{MEASURE}:{REFERENCE}:{LLAMA}/gguf-py"},
        )
    sys.exit(main())
