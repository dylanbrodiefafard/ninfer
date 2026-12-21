"""Native PM6 launcher: absolute deadlines and private per-step systemd cgroups."""

import fcntl
import math
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from pm6_plan import (
    BASE,
    GIB,
    ORDER,
    checkpoint_info,
    completed,
    discard_checkpoints,
    host_budget,
    load,
    panel_input,
    publish,
    weights_binding,
)

HERE = Path(__file__).resolve().parent
GPU = "GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810"
LOCKS = (
    Path("/tmp/ninfer-gpu-queue.lock"),
    Path("/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock"),
)
ENV = (
    "CUDA_VISIBLE_DEVICES",
    "CUDA_CACHE_PATH",
    "HIP_VISIBLE_DEVICES",
    "OMP_NUM_THREADS",
    "PYTHONPATH",
    "PYTHONDONTWRITEBYTECODE",
    "PYTORCH_ALLOC_CONF",
    "ROCR_VISIBLE_DEVICES",
    "TMPDIR",
    "TORCHINDUCTOR_CACHE_DIR",
    "TORCHINDUCTOR_COMPILE_THREADS",
    "TRITON_CACHE_DIR",
    "XDG_CACHE_HOME",
)


def at(hour, minute, second=0):
    return datetime(
        2026, 12, 21, hour, minute, second, tzinfo=ZoneInfo("America/Chicago")
    ).timestamp()


START, FIT_END, TERM, KILL, HANDOFF = at(5, 15), at(5, 20), at(9, 15), at(9, 17), at(9, 18)
# Relative costs: the long encoder carries the full pair, index sources scan that prefix,
# and the first decoder layer compresses it once. Later decoder layers see only replay rows.
LAYER_COSTS = (3, 5, 7, 3, 3, 3, 3, 3, 7, 3, 3, 3, 3, 3, 8, 3, 3, 3, 3, 5, 4, *((0.5,) * 19))


@dataclass(frozen=True)
class Span:
    first: int
    end: int
    seconds: int


def choose_span(context, first, total_seconds, now, term):
    """Pick the largest funded span up to the context's chunk size, including checkpoint I/O."""
    cap = (12 if context in ("c7", "c6-extra") else 25) * 60
    best = None
    for end in range(first + 1, len(LAYER_COSTS) + 1):
        forward = total_seconds * sum(LAYER_COSTS[first:end]) / sum(LAYER_COSTS)
        setup = 45 if first <= 20 else 20
        # Up through layer 19 an image still contains the full-length residual pair.
        publish_seconds = 90 if end <= 20 else 30
        seconds = math.ceil(forward + setup + publish_seconds + 5)
        if seconds <= cap and admits(now, seconds, term):
            best = Span(first, end, seconds)
    return best


class StopRun(Exception):
    pass


def mem_available():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise StopRun("cannot read host MemAvailable")


def admits(now, seconds, term):
    return now < term and now + seconds <= term


@contextmanager
def locks(paths, limit, *, clock=time.time, sleep=time.sleep):
    # Only the driver owns the lock fds. Python fds are non-inheritable and no child gets pass_fds.
    with ExitStack() as stack:
        for path in paths:
            fd = stack.enter_context(path.open("r+"))
            deadline = min(limit, clock() + 120)
            while clock() < deadline:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    sleep(min(0.25, max(0, deadline - clock())))
            else:
                raise StopRun(f"timed out acquiring {path.name}")
        yield


def wait_worker(poll, send, term, kill, *, clock=time.time, sleep=time.sleep):
    """Poll the whole unit, not the exit of the worker leader. Return no success after TERM."""
    ending = False
    while True:
        status = poll()
        if status is not None:
            return 124 if ending or (status == 0 and clock() >= term) else status
        now = clock()
        if now >= kill:
            send("KILL")
            return 124
        if not ending and now >= term:
            ending = True
            send("TERM")
        sleep(min(0.25, max(0, (kill if ending else term) - clock())))


def control(unit, args, deadline, log, *, capture=False):
    remaining = deadline - time.time()
    if remaining <= 0:
        return None
    try:
        return subprocess.run(
            ["systemctl", "--user", *args, "--", unit],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE if capture else log,
            stderr=log,
            text=True,
            timeout=min(2, remaining),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None


def unit_signal(unit, sig, deadline, log):
    control(unit, ["kill", "--kill-whom=all", f"--signal={sig}"], deadline, log)


def own_cgroup():
    membership = Path("/proc/self/cgroup").read_text().strip()
    if not membership.startswith("0::/") or "\n" in membership:
        raise StopRun("PM6 requires cgroup v2")
    return Path("/sys/fs/cgroup") / membership[4:]


def guard_worker(unit, launch_by, term, kill, args):
    # The whole-unit watchdog lives inside the service, independent of the driver and its
    # locks. TERM reaches every descendant, including detached sessions, without killing
    # this watchdog. A caught (not ignored) disposition resets to default on child exec.
    signal.signal(signal.SIGTERM, lambda _sig, _frame: None)
    cgroup = own_cgroup()
    if cgroup.name != unit:
        raise StopRun("PM6 worker is outside its owned cgroup")
    if time.time() >= launch_by:
        return 125
    child = subprocess.Popen(args, stdin=subprocess.DEVNULL)
    own_pid = str(os.getpid())

    def poll():
        status = child.poll()
        if status is not None and set((cgroup / "cgroup.procs").read_text().split()) <= {own_pid}:
            return status
        return None

    return wait_worker(
        poll,
        lambda sig: unit_signal(unit, sig, kill if sig == "TERM" else kill + 2, None),
        term,
        kill,
    )


def unit_empty(unit, deadline, log):
    status = control(
        unit, ["show", "-p", "ActiveState", "-p", "ControlGroup"], deadline, log, capture=True
    )
    if status is None or status.returncode:
        return False
    properties = dict(line.split("=", 1) for line in status.stdout.splitlines())
    if properties.get("ActiveState") not in ("inactive", "failed"):
        return False
    group = properties.get("ControlGroup")
    if group:
        try:
            events = (Path("/sys/fs/cgroup") / group.lstrip("/") / "cgroup.events").read_text()
        except FileNotFoundError:
            return True
        return "populated 0" in events.splitlines()
    return True


def finish(unit, client, deadline, log):
    """Verify the owned native unit is empty, even if the systemd-run client failed."""
    if client.poll() is None:
        client.kill()
    if not unit_empty(unit, deadline, log):
        unit_signal(unit, "KILL", deadline, log)
        control(unit, ["stop", "--no-block"], deadline, log)
        while not unit_empty(unit, deadline, log):
            if time.time() >= deadline:
                raise StopRun(f"cannot confirm cleanup of {unit}")
            time.sleep(min(0.1, max(0, deadline - time.time())))
    try:
        client.wait(timeout=max(0, deadline - time.time()))
    except subprocess.TimeoutExpired as exc:
        raise StopRun(f"cannot reap launcher for {unit}") from exc


def step(name, args, log, *, estimate, term, kill, clean_by, cpu_idle=False):
    """A separately identified cgroup contains the process group and any reparented children."""
    unit = f"ninfer-pm6-{name}-{uuid.uuid4().hex}.service"
    # The child also enforces admission after the manager has actually started it. Reserve at
    # most five seconds for startup, clipped by the latest start that can fund its estimate.
    start_grace = min(5, (kill - term) / 4)
    launch_by = min(time.time() + start_grace, term - estimate)
    runtime = kill - launch_by - 1
    if launch_by <= time.time() or runtime <= 0:
        return 125
    # RuntimeMaxSec is a separate manager-side fallback if the driver dies. The startup gate
    # ensures that its relative timer cannot push KILL beyond the absolute deadline.
    command = [
        "systemd-run",
        "--user",
        "--quiet",
        "--wait",
        "--pipe",
        "--collect",
        f"--unit={unit}",
        f"--working-directory={HERE}",
        "--property=Type=exec",
        "--property=ExitType=cgroup",
        "--property=KillMode=control-group",
        "--property=UMask=0077",
        "--property=TimeoutStartSec=5s",
        "--property=TimeoutStopSec=1s",
        f"--property=RuntimeMaxSec={runtime:.6f}s",
        "--property=CPUSchedulingPolicy=idle" if cpu_idle else "--property=Nice=-5",
        *(f"--setenv={key}={os.environ[key]}" for key in ENV if key in os.environ),
        sys.executable,
        __file__,
        "--guard-worker",
        unit,
        str(launch_by),
        str(term),
        str(kill),
        *args,
    ]
    mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT})
    client = None
    try:
        client = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        signal.pthread_sigmask(signal.SIG_SETMASK, mask)
        return wait_worker(
            client.poll,
            lambda sig: unit_signal(unit, sig, kill if sig == "TERM" else clean_by, log),
            term,
            kill,
        )
    finally:
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT})
        try:
            if client is not None:
                finish(unit, client, min(clean_by, time.time() + 8), log)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, mask)


def gpu_idle(repeat):
    for i in range(repeat):
        if i:
            time.sleep(1)
        active = subprocess.check_output(
            ["nvidia-smi", "--id", GPU, "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
        )
        if active.strip():
            raise StopRun("RTX 5090 still has compute clients")


def worker(script, *args):
    return [sys.executable, str(HERE / script), *map(str, args)]


def run_step(
    name, args, path, *, estimate=0, term=TERM, kill=KILL, clean_by=KILL + 8, cpu_idle=False
):
    with path.open("a") as log:
        log.write(
            f"\n--- {name}: {datetime.now().astimezone().isoformat(timespec='seconds')} ---\n"
        )
        log.flush()
        return step(
            name,
            args,
            log,
            estimate=estimate,
            term=term,
            kill=kill,
            clean_by=clean_by,
            cpu_idle=cpu_idle,
        )


def ram_allows(name, rows):
    need, available = host_budget(rows), mem_available()
    if available < need:
        print(
            f"{name} dropped: host RAM {available / GIB:.1f} GiB available, {need / GIB:.1f} GiB required",
            flush=True,
        )
        return False
    return True


def run_context(context, budget, directory, rows, binding):
    while ram_allows(directory.name, rows):
        saved = checkpoint_info(directory, binding)
        first = saved["next_layer"] if saved else 0
        span = choose_span(context, first, budget, time.time(), TERM)
        if span is None:
            print(
                f"{directory.name} layer {first} not started: estimate crosses 09:15 CST",
                flush=True,
            )
            return
        discard_checkpoints(directory, keep=first or None)
        if span.end < 40 and shutil.disk_usage(directory).free < host_budget(rows):
            raise StopRun(f"{directory.name} has insufficient free space for its next checkpoint")
        print(
            f"Starting {directory.name} layers {span.first}-{span.end - 1} (estimate {span.seconds}s)",
            flush=True,
        )
        status = run_step(
            "chunk",
            worker("pm6.py", context, "--layers", span.first, span.end),
            directory / "run.log",
            estimate=span.seconds,
        )
        if status == 125:
            print(
                f"{directory.name} span not started: admission expired before execution", flush=True
            )
            return
        if status:
            raise StopRun(f"{directory.name} span failed or reached its deadline; see run.log")
        if span.end == 40:
            if completed(directory, binding) is None:
                raise StopRun(f"{directory.name} did not publish a valid bound result")
            return
        saved = checkpoint_info(directory, binding)
        if saved is None or saved["next_layer"] != span.end:
            raise StopRun(f"{directory.name} did not publish its layer checkpoint")


def fit_receipt(path, weights):
    try:
        receipt = load(path)
        if receipt["window"] == START and receipt["gpu"] == GPU and receipt["weights"] == weights:
            rows = receipt["rows"]
            if type(rows) is int and rows > 0:
                return rows
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        pass
    return 0


def check_resume_idle():
    now = time.time()
    status = run_step(
        "resume-idle",
        worker("pm6_schedule.py", "--check-idle"),
        BASE / "fit.log",
        term=min(now + 8, TERM - 5),
        kill=min(now + 10, TERM - 2),
        clean_by=min(now + 14, TERM),
    )
    if status:
        raise StopRun("resume idle check failed or ran out of time; see fit.log")


def execute():
    if not START <= time.time() < TERM:
        raise StopRun("outside the Dec 21 05:15-09:15 CST PM6 window")
    # Last resort: terminate the lock-owning driver without running Python handlers. Each
    # GPU worker also has its own unit deadline and does not inherit either lock.
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGALRM})
    signal.setitimer(signal.ITIMER_REAL, max(0.000001, HANDOFF - time.time()))
    gpu_touched = False
    with locks(LOCKS, TERM):
        try:
            weights = weights_binding()
            pending = []
            dropped = False
            for name, minutes in ORDER:
                directory = BASE / name
                panel, rows = panel_input(directory)
                binding = {"panel": panel, "weights": weights}
                if completed(directory, binding) is not None:
                    print(f"{directory.name} already complete", flush=True)
                elif ram_allows(directory.name, rows):
                    pending.append((name, minutes * 60, directory, rows, binding))
                else:
                    dropped = True
            if dropped and not pending:
                raise StopRun("no pending PM6 chunk fits the host RAM gate")
            receipt = BASE / "fit.json"
            funded_rows = fit_receipt(receipt, weights)
            longest = max((rows for _, _, _, rows, _ in pending), default=0)
            if longest > funded_rows and time.time() < FIT_END - 15:
                receipt.unlink(missing_ok=True)
                gpu_touched = True
                if run_step(
                    "fit",
                    worker("pm6_schedule.py", "--fit-worker", longest),
                    BASE / "fit.log",
                    term=FIT_END - 15,
                    kill=FIT_END - 5,
                    clean_by=FIT_END,
                ):
                    raise StopRun(
                        "5090 fit preflight failed or exceeded 05:20 CST; no long chunks started (fit.log)"
                    )
                if weights_binding() != weights:
                    raise StopRun("weights changed during preflight")
                publish(receipt, {"window": START, "gpu": GPU, "rows": longest, "weights": weights})
                print("5090 representative fit passed for all five arms", flush=True)
            elif pending:
                if not funded_rows:
                    raise StopRun("no valid 05:15 fit receipt; refreshing summary only")
                uncovered = [name for name, _, _, rows, _ in pending if rows > funded_rows]
                for name in uncovered:
                    print(f"{name} dropped: prior fit did not cover its context length", flush=True)
                pending = [chunk for chunk in pending if chunk[0] not in uncovered]
                if pending:
                    gpu_touched = True
                    check_resume_idle()
            for chunk in pending:
                run_context(*chunk)
        finally:
            # Check GPU clients before releasing either lock, including on fit/worker failure.
            # Always reconstruct the summary, even on a skip-only rerun or interrupted chunk.
            cleanup_error = False
            try:
                if gpu_touched:
                    cleanup_error = bool(
                        run_step(
                            "idle",
                            worker("pm6_schedule.py", "--check-idle"),
                            BASE / "handoff.log",
                            term=min(time.time() + 7, HANDOFF - 30),
                            kill=min(time.time() + 10, HANDOFF - 25),
                            clean_by=HANDOFF - 23,
                        )
                    )
            finally:
                if run_step(
                    "report",
                    worker("pm6_report.py"),
                    BASE / "summary.log",
                    term=min(time.time() + 15, HANDOFF - 9),
                    kill=min(time.time() + 20, HANDOFF - 5),
                    clean_by=HANDOFF - 2,
                    cpu_idle=True,
                ):
                    print("PM6 could not refresh summary.json; see summary.log", file=sys.stderr)
                    cleanup_error = True
            if cleanup_error:
                raise StopRun("PM6 handoff verification failed; see handoff.log and summary.log")


def main():
    os.umask(0o077)
    args = sys.argv[1:]
    try:
        if args[:1] == ["--guard-worker"]:
            return guard_worker(args[1], *map(float, args[2:5]), args[5:])
        if args[:1] == ["--fit-worker"]:
            gpu_idle(5)
            command = worker("pm6.py", "--fit", args[1])
            os.execv(command[0], command)
        if args == ["--check-idle"]:
            gpu_idle(1)
            return 0
        if args:
            raise StopRun("usage: pm6-run.sh [--dry-run]")

        def interrupt(_sig, _frame):
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            raise StopRun("PM6 interrupted")

        signal.signal(signal.SIGTERM, interrupt)
        signal.signal(signal.SIGINT, interrupt)
        execute()
        return 0
    except StopRun as exc:
        print(exc, file=sys.stderr)
        return 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    sys.exit(main())
