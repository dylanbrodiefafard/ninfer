"""Off-hours supervisor. Dry runs never acquire a lock or sample a GPU."""

import argparse
import errno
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

from stage1_container import remove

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
# Minimum room kept below the cgroup memory ceiling at all times.
GROUP_MARGIN = 4 * GIB
# Cgroup room the step-4 host KL replay needs before it starts (see REVIEW-RAMFIX).
KL_GROUP_FLOOR = 40 * GIB
# Upper planning estimates, not performance claims.
ESTIMATES = (7920, 4200, 5400, 15000)
STALLS = (900, 1200, 1200, 1200)
LOCKS = (Path("/tmp/ninfer-gpu-queue.lock"), ROOT.parent / ".ninfer-coordination/gpu.lock")
GPU_OFF = dict.fromkeys(("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"), "")
V4_RECEIPT = V4 / "audit/calibration.receipt.json"
IDLE_TIMEOUT = 120
IDLE_SAMPLE_LIMIT = 1.5


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def load(path):
    with path.open() as stream:
        return json.load(stream)


def read_file(path):
    require(path.is_file() and os.access(path, os.R_OK), f"unreadable input: {path}")


def verify_calibration(audit):
    """Use the same in-place input verification as the collector and delta packer."""
    from extras_audit_1214 import require_code_keep, validated_inputs
    from tools.reference.deepseek_v4_1_flash.measure_weights import read_keep

    try:
        keep = read_keep(KEEP, max_experts=224)
        require_code_keep(keep)
        inputs = validated_inputs(PRIVATE.resolve(strict=True), audit, SOURCE, MANIFEST, keep)
    except (KeyError, OSError, TypeError, ValueError):
        # Do not expose private input values in diagnostics, even on malformed evidence.
        raise RuntimeError("v4 calibration receipt verification FAIL") from None
    print(
        f"v4 calibration receipt verification PASS: {inputs['counted_rows']} rows, "
        f"SHA-256 {inputs['audit_receipt_sha256']}"
    )


def ram_headroom():
    """Return (host MemAvailable, headroom under this process's cgroup memory.high/max) in bytes.

    Host-run workers (the step-1 collector) inherit this cgroup, so its ceiling bounds their RSS;
    container workloads run in Docker's cgroup and are bounded by the host figure only.
    """
    mem = next(
        line
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    host = int(mem.split()[1]) * 1024
    group_free = host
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
                    group_free = min(group_free, int(ceiling) - usage)
    return host, group_free


def check_ram(host_floor, group_floor=GROUP_MARGIN):
    """Require host-wide reserve and, separately, room below the cgroup ceiling.

    The host reserve protects the shared machine; the cgroup ceiling (64 GiB memory.high on
    user.slice) is smaller than the host reserve plus a host-run worker's peak, so it gets its
    own floor: the worker's remaining planned growth plus GROUP_MARGIN.
    """
    require_ram(ram_headroom(), host_floor, group_floor)


def require_ram(headroom, host_floor, group_floor):
    host, group = headroom
    require(host >= host_floor, f"host RAM {host / GIB:.1f} GiB < {host_floor / GIB:.1f} GiB")
    require(
        group >= group_floor,
        f"cgroup RAM headroom {group / GIB:.1f} GiB < {group_floor / GIB:.1f} GiB",
    )


def idle_telemetry(select_device):
    """Run in a separate process so stalled device or cgroup reads cannot block admission."""
    from tools.reference.deepseek_v4_1_flash import measure_watchdog as watch

    if select_device:
        return watch.select_device()
    # The watchdog includes graphics processes; check both AMD helpers even when the primary is busy.
    used, _, pids = watch.gpu_sample(UUID)
    util = int(
        sp.check_output(
            [
                "nvidia-smi",
                "-i",
                UUID,
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
            ]
        )
    )
    helpers = []
    for pci in PCIS:
        device = Path("/sys/bus/pci/devices") / pci
        busy = int((device / "gpu_busy_percent").read_text())
        vram = int((device / "mem_info_vram_used").read_text())
        helpers.append((pci, busy, vram))
    idle = (
        not pids
        and used < 1024
        and 0 <= util <= 5
        and all(0 <= busy <= 5 and 0 <= vram < GIB for _, busy, vram in helpers)
    )
    return used, util, len(pids), helpers, ram_headroom() if idle else None


def idle_probe(deadline, check, *, select_device=False):
    """Return a completed readback or None at the deadline; unwind promptly on cancellation."""
    check()
    if time.monotonic() >= deadline:
        return None
    job = sp.Popen(
        [
            sys.executable,
            "-c",
            f"import json, stage1; print(json.dumps(stage1.idle_telemetry({select_device})))",
        ],
        cwd=HERE,
        start_new_session=True,
        stdin=sp.DEVNULL,
        stdout=sp.PIPE,
        stderr=sp.DEVNULL,
    )
    finished = False
    try:
        while (remaining := deadline - time.monotonic()) > 0:
            check()
            try:
                output, _ = job.communicate(timeout=min(0.1, remaining))
            except sp.TimeoutExpired:
                continue
            finished = True
            check()
            if time.monotonic() >= deadline:
                return None
            require(job.returncode == 0, f"idle telemetry exit {job.returncode}")
            return json.loads(output)
        return None
    finally:
        if not finished:
            # Kill the whole probe, including nvidia-smi. A kernel-blocked process may
            # not reap immediately; never join it beyond the probe's wall deadline.
            with suppress(ProcessLookupError):
                os.killpg(job.pid, signal.SIGKILL)
            with suppress(sp.TimeoutExpired):
                job.wait(timeout=max(0, min(0.1, deadline - time.monotonic())))
            job.stdout.close()


def check_idle(floor, group_floor=GROUP_MARGIN, *, check):
    check()
    deadline = time.monotonic() + IDLE_TIMEOUT
    uuid = idle_probe(min(deadline, time.monotonic() + 5), check, select_device=True)
    check()
    require(uuid is not None, "5090 selection telemetry timed out")
    require(uuid == UUID, "unexpected 5090")
    start = previous = None
    rejected = "no sample"
    while (sample := time.monotonic()) < deadline:
        reading = idle_probe(min(deadline, sample + IDLE_SAMPLE_LIMIT), check)
        check()
        now = time.monotonic()
        elapsed = now - sample
        gap = 0 if previous is None else sample - previous
        headroom = None
        if reading is None:
            observed = f"telemetry timed out after {elapsed:.2f}s"
        else:
            used, util, processes, helpers, headroom = reading
            observed = (
                f"primary (MiB={used}, busy%={util}, processes={processes}), "
                f"helpers (PCI, busy%, bytes)={helpers}, sample={elapsed:.2f}s, gap={gap:.2f}s"
            )
        if headroom is not None and elapsed < IDLE_SAMPLE_LIMIT:
            require_ram(headroom, floor, group_floor)
            if start is None or gap >= IDLE_SAMPLE_LIMIT:
                start = sample
                rejected = observed
            check()
            if sample - start >= 5 and time.monotonic() < deadline:
                return
        else:
            start = None
            rejected = observed
        previous = sample
        time.sleep(max(0, min(deadline, sample + 1) - time.monotonic()))
    check()
    raise RuntimeError(f"no uninterrupted 5s GPU idle window within {IDLE_TIMEOUT}s: {rejected}")


def docker_command(
    work,
    step,
    gpu,
    *,
    build=BUILD,
    worker="stage1_gpu.py",
    mounts=(),
    network="none",
    image=IMAGE,
    volume_subpath=None,
):
    python = Path(sys.executable).resolve()
    subpath = f",volume-subpath={volume_subpath}" if volume_subpath else ""
    cmd = [
        "docker",
        "create" if gpu else "run",
        "--pull=never",
        *([] if gpu else ["--rm"]),
        "--init",
        f"--network={network}",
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
        f"{HERE / worker}:/{worker}:ro",
        "-v",
        f"{python.parents[1]}:{python.parents[1]}:ro",
        "--mount",
        f"type=volume,source=ninfer-dylan-varwidth-build,target={build}{subpath},volume-nocopy,readonly",
    ]
    if gpu:
        # RLIMIT_NICE uses 20 minus the lowest permitted nice value.
        cmd += ["--ulimit", "nice=25:25"]
    cmd += ["-v", f"{HERE / 'stage1_priority.py'}:/stage1_priority.py:ro"]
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
            "-e",
            "HIP_VISIBLE_DEVICES=0,1",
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
        for key in GPU_OFF:
            cmd += ["-e", f"{key}="]
    cmd += [*mounts, image]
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
    return [*cmd, "chrt", "--idle", "0", str(python), f"/{worker}"]


def inherited_gpu_locks():
    # `flock LOCK COMMAND` leaves the locked file description open in COMMAND. Pass both
    # descriptions to the container keeper so it still fences teardown if the launcher dies.
    identities = {}
    for path in LOCKS:
        with suppress(FileNotFoundError):
            info = path.stat()
            identities[info.st_dev, info.st_ino] = path
    inherited = {}
    for entry in Path("/proc/self/fdinfo").iterdir():
        fd = int(entry.name)
        try:
            info = os.fstat(fd)
            path = identities.get((info.st_dev, info.st_ino))
            if path is not None and re.search(
                r"^lock:\s+\d+: FLOCK +ADVISORY +WRITE ", entry.read_text(), re.MULTILINE
            ):
                inherited[path] = fd
        except FileNotFoundError:
            continue
        except OSError as error:
            # Procfs can list the enumeration's own, already closed descriptor.
            if error.errno != errno.EBADF:
                raise
    if not inherited:
        return []
    require(inherited.keys() == set(LOCKS), "inherit both GPU locks or neither")
    return [inherited[path] for path in LOCKS]


class Supervisor:
    POLL_SECONDS = 1

    def __init__(self, work, step, *, estimate=None, stall=None):
        self.work, self.step = work, step
        self.cancelled = None
        self.measurement = None
        self.deadline = time.monotonic() + 3 * (estimate or ESTIMATES[step - 1])
        self.stall = stall or STALLS[step - 1]
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, self.cancel)

    def cancel(self, signum, frame):
        self.cancelled = signum
        if self.measurement is not None:
            self.measurement.cancel(signum, frame)

    def check(self):
        require(self.cancelled is None, f"cancelled (signal {self.cancelled})")
        require(time.monotonic() < self.deadline, "3x estimate cap reached")

    def locks(self, stack):
        # A blocking `flock` wrapper queues FIFO with every other GPU job; a launcher started
        # under one holds both locks already and must not poll for them again.
        if inherited := inherited_gpu_locks():
            self.check()
            return inherited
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

    def run(
        self,
        args,
        fds,
        *,
        env=None,
        progress=None,
        stdout=None,
        container=False,
        cap=None,
        gpu=False,
    ):
        from stage1_priority import gpu_command
        from stage1_progress import Progress

        from tools.reference.deepseek_v4_1_flash import measure_watchdog as watch

        self.check()
        last = time.monotonic()
        deadline = None if cap is None else last + cap
        identity = self.work / "container-id"
        if container:
            identity.unlink(missing_ok=True)
            args = [MPY, HERE / "stage1_container.py", identity, *args]
        elif gpu:
            args = gpu_command(args)
        tracker = Progress(
            self.work,
            progress,
            identity if container else None,
            UUID if gpu or container else None,
            PCIS,
        )
        job = sp.Popen(
            args,
            start_new_session=True,
            pass_fds=fds,
            env=env,
            stdin=sp.PIPE if container else sp.DEVNULL,
            stdout=stdout,
        )
        try:
            while True:
                self.check()
                require(deadline is None or time.monotonic() < deadline, "block time cap reached")
                if job.poll() is not None:
                    require(job.returncode == 0, f"workload exit {job.returncode}")
                    require(not watch.group_rss(job.pid), "workload left live children")
                    return
                if tracker.advanced(job.pid):
                    last = time.monotonic()
                require(time.monotonic() - last < self.stall, "workload stalled")
                check_ram(20 * GIB)
                next_poll = min(
                    time.monotonic() + self.POLL_SECONDS, self.deadline, last + self.stall
                )
                if deadline is not None:
                    next_poll = min(next_poll, deadline)
                time.sleep(max(0, next_poll - time.monotonic()))
        finally:
            if container:
                # EOF asks the lock-owning keeper to remove the container, not merely its client.
                job.stdin.close()
                job.wait()
                # The keeper cannot start without publishing the ID. Reaping alone does not
                # confirm removal if it died unexpectedly, so fence the ID before unlocking.
                with suppress(FileNotFoundError):
                    remove(identity.read_text())
            elif job.poll() is None or watch.group_rss(job.pid):
                watch.stop(job)

    def calibration(self, args, fds, *, worker_name="calibrate_1214_code.py", worker_inputs=()):
        import collect_1214_code

        from tools.reference.deepseek_v4_1_flash import measure_watchdog as watch

        directory, worker = collect_1214_code.prepare(
            PRIVATE, args, worker_name=worker_name, worker_inputs=worker_inputs
        )
        with (self.work / "peak-ram-bytes").open("x+") as plan:
            self.run(
                [*worker, "--print-peak-ram-bytes"],
                fds,
                env=os.environ | GPU_OFF | {watch.HEARTBEAT_ENV: ""},
                stdout=plan,
            )
            plan.seek(0)
            peak = int(plan.read())
        require(peak >= 0, "negative sweep backing")
        check_idle(peak + 25 * GIB, peak + GROUP_MARGIN, check=self.check)
        self.check()

        from stage1_priority import gpu_command
        from stage1_progress import PROBE_TIMEOUT, Probe, Progress

        class CalibrationWatchdog(watch.Watchdog):
            def __init__(self, started):
                super().__init__()
                self.safety_probe = Probe(interval=watch.POLL_SECONDS, advisory=False)
                self.measurement = watch.Watchdog()
                # Allow one probe to time out and a replacement to complete, including
                # one monitor poll per attempt. A blocked probe cannot extend this budget.
                self.safety_gap = 2 * (PROBE_TIMEOUT + watch.POLL_SECONDS)
                self.safety_deadline = started + self.safety_gap
                self.timeouts_at_valid_sample = None

            def read_safety_sample(self, uuid, group, timeout):
                reason = self.measurement.sample(uuid, group, min(timeout, PROBE_TIMEOUT))
                return time.monotonic(), reason, self.measurement.peaks.copy()

            def check_safety(self, reading, *, exiting=False):
                if reading is not None:
                    finished, reason, self.peaks = reading
                    if reason:
                        return reason
                    if finished < self.safety_deadline:
                        self.safety_deadline = finished + self.safety_gap
                        self.timeouts_at_valid_sample = self.safety_probe.timeouts
                if time.monotonic() >= self.safety_deadline:
                    return "calibration safety sampling deadline exceeded"
                if exiting:
                    if self.timeouts_at_valid_sample is None:
                        return "no valid calibration safety sample"
                    if self.safety_probe.timeouts != self.timeouts_at_valid_sample:
                        return "calibration safety sample timed out without recovery"
                return None

            def sample(self, uuid, group, timeout):
                check_ram(20 * GIB)
                reading = self.safety_probe.poll(self.read_safety_sample, uuid, group, timeout)
                return self.check_safety(reading)

        started = time.monotonic()
        gate = CalibrationWatchdog(started)
        self.measurement = gate
        self.check()
        heartbeat = directory / "heartbeat"
        env = os.environ | {
            "CUDA_VISIBLE_DEVICES": UUID,
            "TORCHINDUCTOR_COMPILE_THREADS": "1",
            watch.HEARTBEAT_ENV: str(heartbeat),
        }
        tracker = Progress(self.work, heartbeat, None, UUID, PCIS)
        job = sp.Popen(
            gpu_command(worker), env=env, start_new_session=True, pass_fds=fds, stdin=sp.DEVNULL
        )

        class ProgressClock:
            # The measurement watchdog consumes a monotonic milestone from a readable object.
            # Supply the combined clock without writing into the worker's heartbeat file.
            last = started

            def read_text(self):
                if tracker.advanced(job.pid):
                    self.last = time.monotonic()
                return str(self.last)

        status, reason = 1, "watchdog failed"
        try:
            result = gate.monitor(job, UUID, self.deadline, ProgressClock(), self.stall, started)
            # The monitor checks exit and stall before sampling. Collect already available
            # safety evidence for the receipt without waiting or starting another probe.
            safety_failure = gate.check_safety(gate.safety_probe.take(), exiting=True)
            status, reason = (1, safety_failure) if result[0] == 0 and safety_failure else result
        finally:
            try:
                if job.poll() is None or watch.group_rss(job.pid):
                    watch.stop(job)
            finally:
                self.measurement = None
                with (directory / "watchdog.json").open("x") as report:
                    json.dump(
                        dict(
                            exit_status=status,
                            reason=reason,
                            probe_timeouts=gate.safety_probe.timeouts,
                            **gate.peaks,
                        ),
                        report,
                    )
        require(status == 0, f"measurement watchdog: {reason}")
        sealer = "collect_1214_code.py" if worker_name == "calibrate_1214_code.py" else worker_name
        self.run([MPY, REFERENCE / sealer, "--seal-only", "--out", args.out], fds)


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
        verify_calibration(args.audit)


def execute(args, work):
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
        check_idle((61 if args.step == 4 else 25) * GIB, check=guard.check)
        if args.step == 2:
            guard.run(
                [PPY, HERE / "stage1_pack.py", args.audit, args.cal, work],
                fds,
                progress=beat,
                env=os.environ | {"PYTHONPATH": f"{WT}:{LLAMA}:{LLAMA}/gguf-py"},
            )
        else:
            guard.run(
                [
                    *docker_command(work, args.step, True),
                    str(args.step),
                    str(args.repeats),
                    str(BASE),
                    str(ENGRAM),
                ],
                fds,
                progress=beat,
                container=True,
            )
            if args.step == 4:
                guard.check()
                # The KL replay is a host child in this cgroup: its largest panel spool is
                # 31.3 GiB plus the 4 GiB Engram cache, staging and runtime.
                check_idle(61 * GIB, KL_GROUP_FLOOR, check=guard.check)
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
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--audit", type=Path, default=V4_RECEIPT)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", args.run_id):
        parser.error("invalid run ID")
    if args.repeats < 4 or args.repeats % 2:
        parser.error("--repeats must be even and at least four for ABBA blocks")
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
