"""Hold both host GPU locks through an S33 qualification and all descendant cleanup."""

import ctypes
import os
import runpy
import signal
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHECKOUT = Path("/src/out/worktrees/deepseek-s33")
WORK = CHECKOUT / "out/tmp-s33"
UUID = "GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810"
HELPERS = ("0000:03:00.0", "0000:16:00.0")
PORT = 18082


def nvidia(*args):
    return subprocess.check_output(["nvidia-smi", "-i", UUID, *args], text=True, timeout=5).strip()


def check_host_idle():
    # Host root sees other users and containers, unlike the builder's private PID namespace.
    if os.geteuid() != 0:
        raise RuntimeError("host idle check needs root for /proc device ownership")
    bus, minor, util = nvidia(
        "--query-gpu=pci.bus_id,minor_number,utilization.gpu", "--format=csv,noheader,nounits"
    ).split(", ")
    if int(util) or nvidia("--query-compute-apps=pid", "--format=csv,noheader,nounits"):
        raise RuntimeError(f"NVIDIA GPU {UUID} is busy")
    nodes = [Path(f"/dev/nvidia{int(minor)}"), Path("/dev/kfd")]
    for pci in HELPERS:
        device = Path("/sys/bus/pci/devices") / pci
        if int((device / "gpu_busy_percent").read_text()) != 0:
            raise RuntimeError(f"AMD GPU {pci} is busy")
        nodes.extend(Path(f"/dev/dri/by-path/pci-{pci}-{kind}") for kind in ("card", "render"))
    devices = {node.stat().st_rdev: node for node in nodes}
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            for fd in (proc / "fd").iterdir():
                try:
                    info = fd.stat()
                except (FileNotFoundError, ProcessLookupError):
                    continue
                if stat.S_ISCHR(info.st_mode) and info.st_rdev in devices:
                    raise RuntimeError(f"host PID {proc.name} has {devices[info.st_rdev]} open")
        except (FileNotFoundError, ProcessLookupError):
            continue
    print(f"Host idle: {UUID} at {bus} and AMD {', '.join(HELPERS)} (including KFD)", flush=True)


def check_port():
    with socket.socket() as port:
        port.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        port.bind(("127.0.0.1", PORT))
        port.listen(1)


def descendants(pid):
    # Discover descendants even if a command such as CTest starts a separate process group.
    try:
        for task in (Path("/proc") / str(pid) / "task").iterdir():
            try:
                children = (task / "children").read_text().split()
            except (FileNotFoundError, ProcessLookupError):
                continue
            for child in children:
                child_pid = int(child)
                yield child_pid
                yield from descendants(child_pid)
    except (FileNotFoundError, ProcessLookupError):
        return


def reap_children():
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return True
        if not pid:
            return False


def cleanup():
    # The subreaper adopts orphans, keeping them enumerable even when the shell dies first.
    for sig, seconds in ((signal.SIGTERM, 8), (signal.SIGKILL, 7)):
        until = time.monotonic() + seconds
        while not reap_children():
            for pid in set(descendants(os.getpid())):
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    continue
            if time.monotonic() >= until:
                break
            time.sleep(0.1)
        else:
            return
    print(
        "ERROR: a child survived SIGKILL; quarantining the GPU locks until it exits",
        file=sys.stderr,
        flush=True,
    )
    while not reap_children():
        time.sleep(1)
    raise RuntimeError("GPU cleanup did not settle by the deadline")


def supervise(command):
    deadline = time.monotonic() + 59 * 60 + 15  # Leave room for preflight, handoff and cleanup.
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
    check_port()
    child = subprocess.Popen(
        command,
        cwd=CHECKOUT,
        close_fds=False,
        start_new_session=True,
        env={**os.environ, "S33_GPU_SUPERVISED": "1"},
    )
    try:
        while True:
            if interrupted is not None:
                raise RuntimeError(f"GPU run interrupted by signal {interrupted}")
            if time.monotonic() >= deadline:
                raise TimeoutError("S33 GPU deadline exceeded; unfinished gates are pending")
            status = child.poll()
            if status is not None:
                break
            time.sleep(0.1)
        if status:
            raise RuntimeError(f"GPU qualification failed (exit {status})")
        if not reap_children():
            raise RuntimeError("GPU gate exited with live descendants")
    except BaseException:
        cleanup()
        child.poll()
        raise


def launch():
    lock_dir = HERE.parent / "tmp-placement-ab"
    lock = runpy.run_path(str(lock_dir / "locked_exec.py"))["locked_exec"]

    def idle():
        subprocess.run(
            ["sudo", "-n", sys.executable, "-I", str(HERE / Path(__file__).name), "--host-idle"],
            check=True,
            timeout=15,
        )

    return lock(
        [
            "python3",
            "-I",
            str(WORK / Path(__file__).name),
            "--supervise",
            "bash",
            str(WORK / "gpu_gates.sh"),
        ],
        container_here=CHECKOUT / "out/tmp-placement-ab",
        preflight=idle,
    )


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--host-idle"]:
        check_host_idle()
    elif args == ["--check-port"]:
        check_port()
    elif len(args) > 1 and args[0] == "--supervise":
        supervise(args[1:])
    elif not args:
        raise SystemExit(launch())
    else:
        raise SystemExit(f"unknown GPU runner arguments: {args}")
