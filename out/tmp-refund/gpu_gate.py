#!/usr/bin/env python3
"""Supervise the deferred retry-refund check without borrowing a production endpoint."""

import argparse
import ctypes
import http.client
import json
import os
import re
import runpy
import select
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
import xml.etree.ElementTree as ET
from contextlib import closing, contextmanager, suppress
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = Path("/src/out/worktrees/deepseek-retry-refund/out/tmp-refund")
BUILD = Path("/build/deepseek-retry-refund")
CONTAINER = "ninfer-builder-dual-gpu"
ART = Path("/ai/deepseek-v4.1-flash-ninfer")
BASE_WEIGHTS = ART / "deepseek-v4.1-flash-gsq-rco-coder.ninfer"
WEIGHTS = ART / "deepseek-v4.1-flash-gsq-rco-coder-dspark.ninfer"
ENGRAM = ART / "deepseek-v4.1-engram-iq4nl.bin"
SERVER = BUILD / "apps/ninfer-serve"
HOST = "127.0.0.1"
PORT = 18024
CHAT_PATH = "/v1/chat/completions"
DEVICES = {
    "CUDA_VISIBLE_DEVICES": "GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810",
    "HIP_VISIBLE_DEVICES": "0,1",
    "ROCR_VISIBLE_DEVICES": "GPU-61cf1f37e8b26ed6,GPU-c2146e1b61370523",
}
CASES = (
    "ninfer_qwen3_6_27b_recovery_kv_real_test",
    "ninfer_deepseek_v4_1_flash_engine_real_test",
)
REGEX = "^(" + "|".join(CASES) + ")$"
GIB = 1 << 30
TOTAL_SECONDS = 75 * 60
# DeepSeek primary-only uses about 46 GB of pinned tail, embeddings and Engram (§4.5).
# The pair has no tail; its 10 GiB of configured RAM tiers leave room here for staging and overhead.
STAGES = (("engine", 37 * 60, 56), ("replay", 37 * 60, 24))
LOCK_NAMES = {"ninfer-gpu-queue.lock", "gpu.lock"}


def shared():
    return runpy.run_path(str(HERE.parent / "tmp-s33/gpu_run.py"))


def inherited_locks():
    locks = {}
    for entry in Path("/proc/self/fd").iterdir():
        fd = int(entry.name)
        if fd < 3:
            continue
        with suppress(FileNotFoundError):
            name = entry.readlink().name
            if name in LOCK_NAMES and os.get_inheritable(fd):
                locks[name] = fd
    if locks.keys() != LOCK_NAMES:
        raise RuntimeError("GPU stage requires both inherited host locks")
    return tuple(locks.values())


def memory_preflight(stage, gib):
    # This native Linux builder shares the host's /proc/meminfo and uses cgroup v2.
    match = re.search(
        r"^MemAvailable:\s+(\d+) kB$", Path("/proc/meminfo").read_text(), re.MULTILINE
    )
    if match is None:
        raise RuntimeError("cannot read host MemAvailable")
    available = int(match[1]) * 1024
    minimum = max(20, gib) * GIB
    if available < minimum:
        raise RuntimeError(f"{stage}: host MemAvailable {available / GIB:.1f} GiB < {gib} GiB")

    cgroup = next(
        line[3:]
        for line in Path("/proc/self/cgroup").read_text().splitlines()
        if line.startswith("0::/")
    )
    root = Path("/sys/fs/cgroup")
    group = root / cgroup.lstrip("/")
    for scope in (group, *group.parents):
        current = int((scope / "memory.current").read_text())
        for ceiling in ("memory.max", "memory.high"):
            cap = (scope / ceiling).read_text().strip()
            if cap != "max" and (headroom := int(cap) - current) < minimum:
                raise RuntimeError(
                    f"{stage}: {scope}/{ceiling} headroom {headroom / GIB:.1f} GiB < {gib} GiB"
                )
        if scope == root:
            break
    print(
        f"{stage}: host MemAvailable {available / GIB:.1f} GiB; "
        f"host and container pass the {gib} GiB floor",
        flush=True,
    )


def engine_stage(directory, locks):
    report = directory / "ctest.xml"
    with (directory / "ctest.log").open("wb") as log:
        subprocess.run(
            [
                "bash",
                "-c",
                """
                set -euo pipefail
                set -a; source /models/weights.env; set +a
                unset NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI \
                      NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI \
                      NINFER_DEEPSEEK_V4_1_FLASH_ADAPTIVE
                export CUDA_VISIBLE_DEVICES=$1 HIP_VISIBLE_DEVICES=$2 ROCR_VISIBLE_DEVICES=$3
                export NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM=$4
                export NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS=$5
                exec ctest --test-dir "$6" --output-on-failure -j 1 -R "$7" --output-junit "$8"
            """,
                "engine",
                *DEVICES.values(),
                str(ENGRAM),
                str(WEIGHTS),
                str(BUILD),
                REGEX,
                str(report),
            ],
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            pass_fds=locks,
        )
    cases = ET.parse(report).findall(".//testcase")
    if sorted(case.attrib["name"] for case in cases) != sorted(CASES) or any(
        case.attrib.get("status") != "run"
        or any(case.find(tag) is not None for tag in ("failure", "error", "skipped"))
        for case in cases
    ):
        raise RuntimeError(f"expected two actual Engine passes; see {report}")


def owns_listener(pid):
    process = Path(f"/proc/{pid}")
    own_fds = set()
    for fd in (process / "fd").iterdir():
        with suppress(FileNotFoundError):
            own_fds.add(str(fd.readlink()))
    local = f"0100007F:{PORT:04X}"
    for line in (process / "net/tcp").read_text().splitlines()[1:]:
        fields = line.split()
        if fields[1] == local and fields[3] == "0A" and f"socket:[{fields[9]}]" in own_fds:
            return True
    return False


def require_alive(pid, pid_watch):
    if pid_watch.poll(0):
        raise RuntimeError(f"owned server PID {pid} exited; see server.log")


def require_owner(pid, pid_watch):
    require_alive(pid, pid_watch)
    if not owns_listener(pid):
        raise RuntimeError(f"owned server PID {pid} does not own the replay listener")
    require_alive(pid, pid_watch)


@contextmanager
def attested_connection(pid, pid_watch, model, timeout):
    """Lend the verified socket to the caller without allowing implicit reconnection."""
    require_owner(pid, pid_watch)
    with closing(http.client.HTTPConnection(HOST, PORT, timeout=timeout)) as conn:
        conn.auto_open = False
        conn.connect()
        sock = conn.sock
        conn.request("GET", "/v1/models")
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError("owned server did not report models")
            ids = [entry["id"] for entry in json.load(response)["data"]]
        if ids != [model] or conn.sock is not sock:
            raise RuntimeError("model attestation failed or its connection closed")
        require_owner(pid, pid_watch)
        yield conn


def ready(pid, pid_watch, model, seconds):
    until = time.monotonic() + seconds
    while (remaining := until - time.monotonic()) > 0:
        require_alive(pid, pid_watch)
        if owns_listener(pid):
            # The server binds before the model finishes loading and answers /v1/models only
            # once it is ready, so a timed-out or refused probe means "not yet", not failure.
            try:
                with attested_connection(pid, pid_watch, model, min(remaining, 5)):
                    return
            except (TimeoutError, ConnectionError):
                require_alive(pid, pid_watch)
        pid_watch.poll(min(100, max(1, int(remaining * 1000))))
    raise TimeoutError("owned server did not bind before the readiness deadline; see server.log")


@contextmanager
def replay_response(pid, pid_watch, model, payload, timeout):
    with attested_connection(pid, pid_watch, model, min(timeout, 5)) as conn:
        conn.sock.settimeout(timeout)
        conn.request(
            "POST",
            CHAT_PATH,
            payload,
            {
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Connection": "close",
            },
        )
        with conn.getresponse() as response:
            yield response


def replay_stage(directory, locks):
    model = f"deepseek-refund-{uuid.uuid4().hex}"
    args = [
        SERVER,
        WEIGHTS,
        "--ngram-table",
        ENGRAM,
        "--ngram-ram-capacity",
        "4096",
        "--expert-helper-pci",
        "0000:03:00.0",
        "--expert-helper-pci",
        "0000:16:00.0",
        "--expert-residency",
        "static",
        "--spec",
        "dspark",
        "--adaptive-draft",
        "--no-p-less-sampling",
        "--host",
        HOST,
        "--port",
        str(PORT),
        "--model-id",
        model,
        "--max-concurrency",
        "16",
        "--max-context",
        "262144",
        "--kv-capacity",
        "3000000",
        "--kv-ram-capacity",
        "6144",
        "--kv-ram-system-prompts",
        "16",
        "--default-thinking-token-budget",
        "8192",
        "--request-log-jsonl",
        directory / "requests.jsonl",
    ]
    replay = runpy.run_path(str(HERE / "replay_refund.py"))["replay"]
    shared()["check_port"](PORT)
    with (directory / "server.log").open("wb") as log:
        server = subprocess.Popen(
            args,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, **DEVICES},
            pass_fds=locks,
        )
    pidfd = os.pidfd_open(server.pid)
    try:
        pid_watch = select.poll()
        pid_watch.register(pidfd, select.POLLIN)
        ready(server.pid, pid_watch, model, 600)
        replay(
            directory / "replay.jsonl",
            model,
            partial(replay_response, server.pid, pid_watch, model),
        )
    finally:
        try:
            with suppress(ProcessLookupError):
                signal.pidfd_send_signal(pidfd, signal.SIGTERM)
            try:
                status = server.wait(timeout=8)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    signal.pidfd_send_signal(pidfd, signal.SIGKILL)
                raise  # The outer subreaper must confirm exit before releasing either lock.
            if status:
                raise RuntimeError(f"owned server exited with status {status}; see server.log")
        finally:
            os.close(pidfd)


def supervise(deadline, control):
    locks = inherited_locks()
    helpers = shared()
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "cannot become child subreaper")
    interrupted = False

    def interrupt(_sig, _frame):
        nonlocal interrupted
        interrupted = True

    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupt)
    control.setblocking(False)
    watch = select.poll()
    watch.register(control, select.POLLIN)
    os.umask(0o077)
    directory = Path(tempfile.mkdtemp(dir=HERE, prefix="gpu."))
    print(f"Private logs: {directory}", flush=True)

    def check_run(name, stop_by):
        if interrupted or watch.poll(0) or time.monotonic() >= stop_by:
            raise RuntimeError(f"{name} interrupted or past deadline")

    for name, seconds, gib in STAGES:
        stage_by = min(deadline, time.monotonic() + seconds)
        stop_by = stage_by - 16  # Leave time for TERM, KILL, and reporting.
        check_run(name, stop_by)
        memory_preflight(name, gib)
        check_run(name, stop_by)
        child = subprocess.Popen(
            [sys.executable, "-I", __file__, "--stage", name, str(directory)],
            pass_fds=locks,
            start_new_session=True,
        )
        try:
            while helpers["exited"](child) is None:
                check_run(name, stop_by)
                watch.poll(100)
            check_run(name, stop_by)
        finally:
            try:
                overdue, adopted = helpers["cleanup"](child, stage_by, control)
            except BaseException as error:
                # An ambiguous cleanup must not release the locks or start another stage.
                with suppress(OSError):
                    control.send(b"F")
                print(
                    f"Cleanup is ambiguous ({error}); locks quarantined at supervisor "
                    f"PID {os.getpid()}",
                    file=sys.stderr,
                    flush=True,
                )
                while True:
                    signal.pause()
        if overdue or adopted or child.returncode:
            raise RuntimeError(f"{name} did not pass and exit cleanly ({child.returncode})")


def dry_run():
    for file in (
        SERVER,
        BASE_WEIGHTS,
        WEIGHTS,
        ENGRAM,
        *(BUILD / "tests" / case for case in CASES),
    ):
        if not file.is_file() or not os.access(file, os.R_OK):
            raise RuntimeError(f"missing or unreadable check input: {file}")
    listed = subprocess.check_output(
        ["ctest", "--test-dir", BUILD, "-R", REGEX, "--show-only=json-v1"]
    )
    if sorted(test["name"] for test in json.loads(listed)["tests"]) != sorted(CASES):
        raise RuntimeError("unexpected CTest inventory")
    print(f"Replay endpoint: http://{HOST}:{PORT}{CHAT_PATH}")
    runpy.run_path(str(HERE / "replay_refund.py"))["dry_run"]()


def launch(run):
    runner = ["python3", "-I", str(WORK / Path(__file__).name)]
    subprocess.run(
        [
            "docker",
            "exec",
            *[arg for key in DEVICES for arg in ("-e", f"{key}=-1")],
            CONTAINER,
            *runner,
            "--check-inputs",
        ],
        check=True,
        timeout=30,
    )
    if not run:
        return 0
    deadline = time.monotonic() + TOTAL_SECONDS
    lock_dir = HERE.parent / "tmp-placement-ab"
    locked = runpy.run_path(str(lock_dir / "locked_exec.py"))["locked_exec"]
    return locked(
        [*runner, "--supervise", str(deadline)],
        container_here=WORK.parent / lock_dir.name,
        preflight=lambda fds: shared()["host_preflight"](deadline, fds),
        deadline=deadline,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true", help="operator-approved GPU window only")
    mode.add_argument("--check-inputs", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--supervise", type=float, help=argparse.SUPPRESS)
    mode.add_argument("--stage", nargs=2, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.check_inputs:
        dry_run()
    elif options.supervise:
        with socket.socket(fileno=int(os.environ.pop("NINFER_LOCK_WATCH_FD"))) as watch_socket:
            supervise(options.supervise, watch_socket)
    elif options.stage:
        stage, path = options.stage
        {"engine": engine_stage, "replay": replay_stage}[stage](Path(path), inherited_locks())
    else:
        raise SystemExit(launch(options.run))
