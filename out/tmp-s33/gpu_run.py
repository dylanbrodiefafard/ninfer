"""Hold both host GPU locks through an S33 qualification and all descendant cleanup."""

import argparse
import ctypes
import http.client
import json
import os
import runpy
import select
import signal
import socket
import subprocess
import sys
import time
import uuid
from contextlib import suppress
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHECKOUT = Path("/src/out/worktrees/deepseek-s33")
WORK = CHECKOUT / "out/tmp-s33"
UUID = "GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810"
HELPERS = ("0000:03:00.0", "0000:16:00.0")
PORT = 18082
CHECKS_SECONDS = 32 * 60
PERFORMANCE_SECONDS = 30 * 60
PERFORMANCE_AND_LADDER_SECONDS = 90 * 60


def sample_time_left(sample_by):
    remaining = sample_by - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("telemetry sample expired")
    return remaining


def nvidia(query, sample_by, lock_fds):
    return subprocess.check_output(
        ["nvidia-smi", "-i", UUID, query, "--format=csv,noheader,nounits"],
        text=True,
        timeout=sample_time_left(sample_by),
        pass_fds=lock_fds,
    ).strip()


def busy_devices(sample_by, lock_fds):
    def counter(path):
        sample_time_left(sample_by)
        return int(path.read_text())

    util = int(nvidia("--query-gpu=utilization.gpu", sample_by, lock_fds))
    apps = nvidia("--query-compute-apps=pid", sample_by, lock_fds)
    busy = []
    if not 0 <= util <= 5 or apps:
        busy.append(f"{UUID}: utilization={util}%, compute PIDs={apps!r}")
    for pci in HELPERS:
        device = Path("/sys/bus/pci/devices") / pci
        util = counter(device / "gpu_busy_percent")
        vram_bytes = counter(device / "mem_info_vram_used")
        if not 0 <= util <= 5 or not 0 <= vram_bytes < (1 << 30):
            busy.append(f"{pci}: utilization={util}%, VRAM={vram_bytes} bytes")
    return busy


def check_host_idle(stop_by, lock_fds):
    idle_since = None
    previous_start = 0.0
    detail = "idle interval incomplete"
    while (started := time.monotonic()) < stop_by:
        sample_by = min(started + 0.5, stop_by)
        try:
            busy = busy_devices(sample_by, lock_fds)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            detail = f"incomplete telemetry: {error}"
            idle_since = None
        else:
            now = time.monotonic()
            if now >= sample_by or busy:
                detail = "late telemetry sample" if now >= sample_by else "; ".join(busy)
                idle_since = None
            else:
                # Readings can fall anywhere between start and finish. Use the widest possible
                # gap for cadence and the narrowest possible span for the five-second streak.
                if idle_since is None or now - previous_start > 1.5:
                    idle_since = now
                elif started - idle_since >= 5:
                    print(f"Host idle: {UUID} and AMD {', '.join(HELPERS)}", flush=True)
                    return
                previous_start = started
                detail = "idle interval incomplete"
        next_sample = started + 1
        if next_sample >= stop_by:
            break
        time.sleep(max(0, next_sample - time.monotonic()))
    raise SystemExit(f"GPUs did not stay idle for five seconds: {detail}")


def host_preflight(deadline, lock_fds):
    stop_by = min(deadline, time.monotonic() + 30)
    expired = "Host idle preflight timed out; no GPU lock handoff"
    if time.monotonic() >= stop_by:
        raise SystemExit(expired)
    # Keep the locked file descriptions in the worker (and any outstanding NVIDIA query).
    # The launcher can leave at the deadline even if a driver read is uninterruptible.
    worker = subprocess.Popen(
        [
            sys.executable,
            "-I",
            str(HERE / Path(__file__).name),
            "--host-idle",
            str(stop_by),
            *map(str, lock_fds),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        pass_fds=lock_fds,
        start_new_session=True,
    )
    with worker.stdout:
        try:
            output, _ = worker.communicate(timeout=max(0, stop_by - time.monotonic()))
        except subprocess.TimeoutExpired:
            raise SystemExit(expired) from None
    if time.monotonic() >= stop_by:
        raise SystemExit(expired)
    if worker.returncode != 0:
        raise SystemExit(
            output.strip() or f"Host idle probe exited with status {worker.returncode}"
        )
    print(output.strip(), flush=True)


def check_port(port=PORT):
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", port))
        listener.listen(1)


def exited(child):
    # Keep the session leader unreaped until after the last group signal, pinning its PGID.
    return os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)


def cleanup(child, deadline, control):
    def stop_group(sig):
        with suppress(ProcessLookupError):
            os.killpg(child.pid, sig)  # Equivalent to kill -- -PGID.

    stop_group(signal.SIGTERM)
    term_by = min(deadline - 8, time.monotonic() + 8)
    children = Path(f"/proc/self/task/{os.getpid()}/children")
    while time.monotonic() < term_by:
        # This is only a grace-period shortcut. Even if the snapshot races, KILL still runs.
        if exited(child) is not None and children.read_text().split() == [str(child.pid)]:
            break
        time.sleep(0.1)
    stop_group(signal.SIGKILL)

    # The subreaper adopts any orphans. Keep the inherited locks until all have exited, even
    # if the host-side Docker wait has already expired. No more signals after reaping the leader.
    kill_by = min(deadline - 1, time.monotonic() + 7)
    overdue = adopted = False
    while True:
        try:
            pid, status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return overdue, adopted
        if pid == child.pid:
            child.returncode = os.waitstatus_to_exitcode(status)
        elif pid:
            adopted = True
        else:
            if not overdue and time.monotonic() >= kill_by:
                overdue = True
                # Fail the host immediately, but only release the locks after all children exit.
                # A disconnected host has already left; the notification must never block cleanup.
                with suppress(OSError):
                    control.sendall(b"F")
            time.sleep(1 if overdue else 0.1)


def supervise(deadline, control):
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # Linux PR_SET_CHILD_SUBREAPER
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))
    interrupted = None

    def stop(signum, _frame):
        nonlocal interrupted
        interrupted = signum

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stop)
    watch = select.poll()
    control.setblocking(False)
    watch.register(control, select.POLLIN)

    def stage(label, stage_by, *args):
        # Reserve 8 seconds for TERM, 7 for KILL and 1 for reporting in each stage.
        stop_by = stage_by - 16

        def check_run():
            if interrupted is not None:
                raise RuntimeError(f"GPU run interrupted by signal {interrupted}")
            if time.monotonic() >= stop_by:
                raise TimeoutError(f"S33 {label} deadline exceeded; unfinished gates are pending")
            if watch.poll(0):
                raise RuntimeError("GPU launcher's lock handoff connection closed")

        check_port()
        check_run()
        print(f"S33 {label}: {(stage_by - time.monotonic()) / 60:.1f} min available", flush=True)
        child = subprocess.Popen(
            ["bash", str(WORK / "gpu_gates.sh"), *args],
            cwd=CHECKOUT,
            start_new_session=True,  # setsid: each stage inherits a private PGID.
            env={**os.environ, "S33_GPU_SUPERVISED": "1", "S33_STAGE_STOP_BY": str(stop_by)},
        )
        try:
            while exited(child) is None:
                check_run()
                watch.poll(100)
            check_run()
        finally:
            overdue, adopted = cleanup(child, stage_by, control)
        if overdue or adopted or child.returncode != 0:
            raise RuntimeError(f"S33 {label} or cleanup failed (exit {child.returncode})")

    # Both locks and the host watch stay live across the stage boundaries.
    checks_by = deadline - PERFORMANCE_AND_LADDER_SECONDS
    stage("gates 1-3", checks_by, "checks")
    started = time.monotonic()
    finish_by = min(deadline, started + PERFORMANCE_AND_LADDER_SECONDS)
    stage("gates 4-5", started + PERFORMANCE_SECONDS, "performance")
    ladder_start = time.monotonic()
    stage("ladder full", (ladder_start + finish_by) / 2, "ladder", "full")
    stage("ladder replay", finish_by, "ladder", "replay")
    print("S33 GPU collection complete; analyze the ladder on CPU", flush=True)


def ready(server, model, port):
    deadline = time.monotonic() + 240
    while server.poll() is None and (remaining := deadline - time.monotonic()) > 0:
        # Connect directly, without environment proxies or redirects. Both the baseline and S33
        # report the unique public model ID configured on this child in /v1/models.
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=min(2, remaining))
        try:
            conn.request("GET", "/v1/models")
            response = conn.getresponse()
            if response.status == 200:
                ids = [entry["id"] for entry in json.load(response)["data"]]
                if ids != [model]:
                    raise RuntimeError("loopback readiness answered by another server")
                if server.poll() is None:
                    return
        except (OSError, http.client.HTTPException):
            pass  # The listening socket may not exist yet.
        finally:
            conn.close()
        time.sleep(min(0.25, max(0, deadline - time.monotonic())))
    raise RuntimeError("launched server exited or did not become ready; see server.log")


def serve(directory, binary, server_args, driver, *, port=PORT):
    check_port(port)
    directory.mkdir()
    model = f"deepseek-v4.1-flash-s33-{uuid.uuid4().hex}"
    with (directory / "server.log").open("wb") as log:
        server = subprocess.Popen(
            [binary, *server_args, "--host", "127.0.0.1", "--port", str(port), "--model-id", model],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    # Popen has not reaped the child, so even an immediate exit cannot redirect pidfd_open.
    pidfd = os.pidfd_open(server.pid)

    def stop_server(sig):
        # ESRCH means this exact child has already exited.
        with suppress(ProcessLookupError):
            signal.pidfd_send_signal(pidfd, sig)

    try:
        ready(server, model, port)
        subprocess.run(driver, check=True, env={**os.environ, "S33_MODEL_ID": model})
    finally:
        try:
            stop_server(signal.SIGTERM)
            try:
                status = server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                stop_server(signal.SIGKILL)
                raise RuntimeError(f"server exceeded its shutdown deadline: {directory}") from None
            if status != 0:
                raise RuntimeError(f"server exited with status {status}: {directory}")
        finally:
            os.close(pidfd)


def launch(*, dry_run):
    deadline = time.monotonic() + CHECKS_SECONDS + PERFORMANCE_AND_LADDER_SECONDS
    lock_dir = HERE.parent / "tmp-placement-ab"
    lock = runpy.run_path(str(lock_dir / "locked_exec.py"))
    runner = str(WORK / Path(__file__).name)
    if dry_run:
        return subprocess.run(
            [
                "docker",
                "exec",
                "-w",
                str(CHECKOUT),
                "-e",
                "CUDA_VISIBLE_DEVICES=",
                "-e",
                "HIP_VISIBLE_DEVICES=",
                "-e",
                "ROCR_VISIBLE_DEVICES=",
                lock["CONTAINER"],
                "nice",
                "-n",
                "19",
                "python3",
                "-I",
                runner,
                "--check-inputs",
            ],
            check=False,
            timeout=30,
        ).returncode
    return lock["locked_exec"](
        [
            "python3",
            "-I",
            runner,
            "--supervise",
            str(deadline),
        ],
        container_here=CHECKOUT / "out/tmp-placement-ab",
        preflight=lambda lock_fds: host_preflight(deadline, lock_fds),
        deadline=deadline,
        attach_stdin=True,
    )


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--check-inputs"]:
        check_port()
        command = ["bash", str(WORK / "gpu_gates.sh"), "--dry-run"]
        raise SystemExit(subprocess.run(command, check=False, timeout=20).returncode)
    elif len(args) == 4 and args[0] == "--host-idle":
        check_host_idle(float(args[1]), tuple(map(int, args[2:])))
    elif len(args) == 2 and args[0] == "--supervise":
        with socket.socket(fileno=int(os.environ.pop("NINFER_LOCK_WATCH_FD"))) as control:
            supervise(float(args[1]), control)
    elif len(args) > 3 and args[0] == "--serve" and os.environ.get("S33_GPU_SUPERVISED") == "1":
        separator = args.index("--", 3)
        serve(Path(args[1]), args[2], args[3:separator], args[separator + 1 :])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--dry-run", action="store_true", help="check inputs with GPUs hidden")
        raise SystemExit(launch(dry_run=parser.parse_args(args).dry_run))
