#!/usr/bin/env python3.11
"""Run the pinned DeepSeek 1214 Engram decode A/B after production cutover."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import select
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from itertools import pairwise
from pathlib import Path

from engram_ab_worker import BLOCKS, CELL_SECONDS, READY_SECONDS, TOKENS, completed_blocks, report

CHECKOUT = Path("/ssdpool2nvme/local_llm/ninfer-dylan")
WORKER = Path(__file__).with_name("engram_ab_worker.py").resolve()
PROD = "ninfer-serve-1214-prod"
BUILDER = "ninfer-builder-dylan"
LEGACY = "ninfer-builder-dual-gpu"
PACK = "max-1214-protected-03u4n"
BASE = "5bda55aba93f0ae1134a6a2dfb6a8e5cb7c51301"
METRICS_BASE = "b339b0149dfb8f04c81e11352e72481fc6a9deb8"
METRICS_HELP_BLOB = "51d17a27cf8ff3ea97f7e78e17179c6bd7815383"
BUILD_VOLUME = "ninfer-dylan-varwidth-build"
SUBPATHS = ("deepseek-1214-max-c2", "engram-metrics-recheck.mRl5nq")
SERVERS = {
    "A": [
        f"/build/{SUBPATHS[0]}/apps/ninfer-serve",
        "50f515b7624b66af6febc906827fb9f0c7bc7e9801ccd29096261ad7469df097",
    ],
    "B": [
        f"/build/{SUBPATHS[1]}/apps/ninfer-serve",
        "aca82185f7e5cf8b33471e8a2666c96e973fcb73637acb42581a09d2dc3136bc",
    ],
}
IMAGE = "sha256:deda9bffb853fab9fb70f3d9d7c2cb2054b1c0b1e81dbfbec43cb315a4ab6b62"
ARTIFACT = f"/models/deepseek-1214-packs/{PACK}/step2/superset.ninfer"
ENGRAM = "/ai/deepseek-v4.1-flash-1214-ninfer/engram/deepseek-v4.1-flash-1214-engram-iq4nl.bin"
INPUT_PINS = {
    ARTIFACT: "9ed34711781c907ba691bcd1f314f1a0b5e271c8ae27f716f361077d16688819",
    ENGRAM: "321a822ed5c54a3ad7907d3234187ff614ea698599111d772d50db14ce881757",
}
INPUT_HOSTS = {ARTIFACT: CHECKOUT / ARTIFACT[1:], ENGRAM: Path("/home/battlefront" + ENGRAM)}
MANIFEST = (
    Path("/home/battlefront/ai/deepseek-1214-calib/private/prod-incidents")
    / PACK
    / ("2026-12-21T145527.358993574Z-9ed34711781c/manifest.json")
)
GPU = "GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810"
HELPERS = ("0000:03:00.0", "0000:16:00.0")
LOCKS = (Path("/tmp/ninfer-gpu-queue.lock"), CHECKOUT.parent / ".ninfer-coordination/gpu.lock")
LOCK_MOUNTS = ("/locks/gpu-queue", "/locks/gpu")
SHA = r"[0-9a-f]{64}"
MIN_AVAILABLE_KIB = 30 * 1024 * 1024
CAPTURE_CAP_SECONDS = 55 * 60
CLEANUP_SECONDS = 4 * 60
FIRST_CELL_RESERVE = 180 + READY_SECONDS + CELL_SECONDS
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)

# Custody from deepseek-1214-nsight (c6bd165da): PID 1, its worker, and the
# server inherit the same locked open descriptions. A dying client never unlocks them.
ENTRYPOINT = r"""
exec >>"$1" 2>&1
exec 8<"$2" 9<"$3"
shift 3
flock -n --verbose 8
flock -n --verbose 9
exec python3 -B -c "$@"
"""
WATCHDOG = r"""
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

deadline, run, worker = sys.argv[1:]
deadline = time.monotonic() + (float(deadline) - time.time())
session = Path(run) / 'session.json'
heartbeat = Path(run) / 'heartbeat'
started = time.time()
stopping = False


def record_session(**end):
    temp = session.with_suffix('.tmp')
    temp.write_text(json.dumps({'started_at': started, **end}) + '\n')
    temp.replace(session)

def request_stop(_signum, _frame):
    global stopping
    stopping = True

signal.signal(signal.SIGTERM, request_stop)
child = None


def supervise():
    while not stopping:
        if time.monotonic() >= deadline:
            print('Cancelled: container deadline reached', flush=True)
            return 124
        if time.time() - heartbeat.stat().st_mtime >= 60:
            print('Cancelled: host heartbeat expired', flush=True)
            return 130
        if (status := child.poll()) is not None:
            return status
        time.sleep(1)
    return 130


record_session()
try:
    child = subprocess.Popen([sys.executable, '-B', worker, run], pass_fds=(8, 9))
    status = supervise()
finally:
    if child is not None:
        # Signal the private namespace, including any server left behind by its worker.
        # Keep both descriptors until all adopted processes have exited.
        with suppress(ProcessLookupError):
            os.kill(-1, signal.SIGTERM)
        grace = time.monotonic() + 5
        with suppress(ChildProcessError):
            while time.monotonic() < grace:
                if os.waitpid(-1, os.WNOHANG)[0] == 0:
                    time.sleep(0.05)
            with suppress(ProcessLookupError):
                os.kill(-1, signal.SIGKILL)
            while True:
                os.waitpid(-1, 0)
if stopping:
    print('Cancelled: container stop requested', flush=True)
    status = 130
record_session(finished_at=time.time(), exit_code=status)
sys.exit(status)
"""


class LaunchError(Exception):
    pass


class Cancelled(LaunchError):
    pass


ERRORS = (LaunchError, OSError, ValueError, KeyError, subprocess.TimeoutExpired)


def command(*argv, timeout=15):
    result = subprocess.run(argv, text=True, capture_output=True, timeout=timeout, check=False)
    if result.returncode:
        raise LaunchError(f"{shlex.join(argv)}: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout.strip()


def docker(*args, timeout=15):
    return command("docker", *args, timeout=timeout)


def running(name):
    return docker("ps", "--no-trunc", "-q", "--filter", f"name=^/{name}$")


def check_legacy():
    if running(LEGACY) and any(
        line.split()[-1:] == ["ninfer-serve"]
        for line in docker("top", LEGACY, "-eo", "pid,comm").splitlines()
    ):
        raise LaunchError(f"ninfer-serve is running in {LEGACY}; nothing was stopped")


def check_memory():
    available = re.search(
        r"^MemAvailable:\s+(\d+) kB$", Path("/proc/meminfo").read_text(), re.MULTILINE
    )
    if not available or int(available[1]) < MIN_AVAILABLE_KIB:
        raise LaunchError("host MemAvailable is below 30 GiB")


def check_pins():
    manifest = json.loads(MANIFEST.read_text())
    wanted = {
        "pack": PACK,
        "artifact_path": ARTIFACT,
        "artifact_sha256": INPUT_PINS[ARTIFACT],
        "engram_path": ENGRAM,
        "engram_sha256": INPUT_PINS[ENGRAM],
        "image_id": IMAGE,
        "server_sha256": SERVERS["A"][1],
        "build_volume": BUILD_VOLUME,
        "build_subpath": SUBPATHS[0],
        "launch_container": PROD,
    }
    if any(manifest.get(key) != value for key, value in wanted.items()):
        raise LaunchError("production manifest does not match the pinned pack/image/executable")
    argv = manifest["server_argv"]
    if argv[:2] != [SERVERS["A"][0], ARTIFACT]:
        raise LaunchError("unexpected production executable or pack argv")
    for key, values in {
        "--port": ["8002"],
        "--host": ["0.0.0.0"],
        "--model-id": ["deepseek"],
        "--ngram-table": [ENGRAM],
        "--spec": ["dspark"],
        "--expert-helper-pci": list(HELPERS),
        "--request-log-jsonl": ["/dev/fd/3"],
        "--speculation-log": [
            str(
                Path(argv[argv.index("--expert-route-profile") + 1]).parent
                / "deepseek-speculation.jsonl"
            )
        ],
    }.items():
        if [value for flag, value in pairwise(argv) if flag == key] != values:
            raise LaunchError(f"unexpected production argv: {key}")
    if argv.count("--expert-route-profile") != 1:
        raise LaunchError("expected one production route-profile path")
    for path in INPUT_HOSTS.values():
        if not path.is_file() or not path.stat().st_size or not os.access(path, os.R_OK):
            raise LaunchError(f"missing or unreadable input: {path}")
    if docker("image", "inspect", "--format", "{{.Id}}", IMAGE) != IMAGE:
        raise LaunchError("pinned Docker image unavailable")
    mounts = json.loads(docker("inspect", "--format", "{{json .Mounts}}", BUILDER))
    if not any(
        m["Type"] == "volume" and m["Name"] == BUILD_VOLUME and m["Destination"] == "/build"
        for m in mounts
    ):
        raise LaunchError(f"{BUILDER} does not mount the pinned build volume")
    for binary, pin in SERVERS.values():
        actual = docker(
            "exec", BUILDER, "sh", "-ec", 'test -x "$1"; sha256sum -- "$1"', "sh", binary
        )
        if actual.split()[0] != pin:
            raise LaunchError(f"unexpected server binary: {binary}")
    return argv


def cutover(cid, argv, *, preview):
    # Never stop a replacement by container name, or a production invocation with different pins.
    ident, live, image, args = map(
        json.loads,
        docker(
            "container",
            "inspect",
            "--format",
            "{{json .Id}}\n{{json .State.Running}}\n{{json .Image}}\n{{json .Args}}",
            PROD,
        ).splitlines(),
    )
    if (
        not re.fullmatch(SHA, cid)
        or ident != cid
        or not live
        or image != IMAGE
        or args[5:9] != [INPUT_PINS[ARTIFACT], INPUT_PINS[ENGRAM], SERVERS["A"][1], ENGRAM]
        or args[9:] != argv
        or running(PROD) != cid
    ):
        raise LaunchError("production container or invocation changed; nothing was stopped")
    print(f"{'Would stop' if preview else 'Stopping'} only {PROD} ({cid}).", flush=True)
    print(
        f"Restart manually: {CHECKOUT}/out/tmp-prod/start-deepseek-1214.sh --pack {PACK} --execute",
        flush=True,
    )
    if not preview:
        docker("stop", "--time", "60", cid, timeout=65)


def mount(src, dest, *, readonly=True):
    return ["--mount", f"type=bind,src={src},dst={dest}" + (",readonly" if readonly else "")]


def create_argv(root, attempt, deadline):
    inside = f"/ab/{attempt.name}"
    worker = "/engram_ab_worker.py"
    volumes = [
        f"type=volume,src={BUILD_VOLUME},dst=/build/{subpath},volume-subpath={subpath},"
        "volume-nocopy,readonly"
        for subpath in SUBPATHS
    ]
    return [
        "create",
        "--cidfile",
        str(attempt / "container-id"),
        "--init=false",
        "--pull=never",
        "--name",
        f"ninfer-engram-ab-1214-{attempt.name}",
        "--network",
        "none",
        "--stop-signal",
        "SIGTERM",
        "--log-driver",
        "none",
        "--entrypoint",
        "/bin/sh",
        "--device",
        f"nvidia.com/gpu={GPU}",
        "--device",
        "/dev/kfd",
        "--device",
        "/dev/dri/renderD128",
        "--device",
        "/dev/dri/renderD129",
        "--group-add",
        "993",
        "--cap-add",
        "SYS_NICE",
        "--ulimit",
        "core=0:0",
        "--ulimit",
        "memlock=-1:-1",
        "--ulimit",
        "nice=30:30",
        "-e",
        f"CUDA_VISIBLE_DEVICES={GPU}",
        "-e",
        "ROCR_VISIBLE_DEVICES=GPU-61cf1f37e8b26ed6,GPU-c2146e1b61370523",
        "-e",
        "HIP_VISIBLE_DEVICES=0,1",
        "--mount",
        volumes[0],
        "--mount",
        volumes[1],
        *mount(INPUT_HOSTS[ARTIFACT], ARTIFACT),
        *mount(INPUT_HOSTS[ENGRAM], ENGRAM),
        *mount(LOCKS[0], LOCK_MOUNTS[0]),
        *mount(LOCKS[1], LOCK_MOUNTS[1]),
        *mount(WORKER, worker),
        *mount(root, "/ab", readonly=False),
        IMAGE,
        "-ec",
        ENTRYPOINT,
        "sh",
        f"{inside}/console.log",
        *LOCK_MOUNTS,
        WATCHDOG,
        str(deadline),
        inside,
        worker,
    ]


def verify_gpu_idle(run):
    if run(
        "nvidia-smi", f"--id={GPU}", "--query-compute-apps=pid", "--format=csv,noheader,nounits"
    ):
        raise LaunchError("NVIDIA primary still has compute processes")
    helpers = json.loads(run("amd-smi", "process", "-g", *HELPERS, "--json"))
    if (
        not isinstance(helpers, list)
        or len(helpers) != 2
        or any(not isinstance(row, dict) or type(row.get("gpu")) is not int for row in helpers)
        or len({row["gpu"] for row in helpers}) != 2
    ):
        raise LaunchError("AMD process query did not identify both helpers")
    if any(
        row.get("process_list") not in ([], [{"process_info": "No running processes detected"}])
        for row in helpers
    ):
        raise LaunchError("AMD helpers still have GPU processes or their state is unknown")


def remove_and_verify(cid, capture_deadline):
    deadline = time.monotonic() + min(
        CLEANUP_SECONDS, capture_deadline + CLEANUP_SECONDS - time.time()
    )

    def run(*argv, limit=15):
        left = deadline - time.monotonic()
        if left <= 0:
            raise LaunchError("cleanup deadline reached")
        return command(*argv, timeout=min(left, limit))

    removed = False
    while True:
        try:
            if not removed:
                try:
                    run("docker", "stop", "--time", "60", cid, limit=65)
                    run("docker", "rm", cid)
                except ERRORS:
                    try:
                        run("docker", "rm", "-f", cid)
                    except ERRORS:
                        if run("docker", "ps", "-a", "-q", "--no-trunc", "--filter", f"id={cid}"):
                            raise
                removed = True
            verify_gpu_idle(run)
        except ERRORS as exc:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise LaunchError(
                    f"cleanup not verified: {exc}; inspect/remove container {cid}"
                ) from exc
            time.sleep(min(1, remaining))
        else:
            return


def container_id(attempt):
    try:
        cid = (attempt / "container-id").read_text().strip()
    except FileNotFoundError:
        return None
    return cid if re.fullmatch(SHA, cid) else None


def send_status(**status):
    with suppress(OSError):
        os.write(sys.stdout.fileno(), (json.dumps(status) + "\n").encode())


def cleanup_guard(attempt, deadline):
    """Detached parent owns create/start/removal. EOF also triggers cleanup after client SIGKILL."""
    for sig in STOP_SIGNALS:
        signal.signal(sig, signal.SIG_IGN)

    def client_closed(wait):
        return bool(select.select([sys.stdin], [], [], wait)[0])

    def startup_timeout():
        left = deadline - time.time()
        if client_closed(0) or left <= 0:
            raise LaunchError("client exited or deadline reached during startup")
        return min(35, left)

    cid = None
    try:
        if running(PROD):
            raise LaunchError(f"{PROD} is running; nothing was started")
        check_legacy()
        check_memory()
        docker(*json.loads((attempt / "create.json").read_text()), timeout=startup_timeout())
        cid = container_id(attempt)
        if cid is None:
            raise LaunchError("Docker did not record the full container ID; no start was attempted")
        if running(PROD):
            raise LaunchError("production restarted during startup; no start was attempted")
        docker("start", cid, timeout=startup_timeout())
        send_status(cid=cid)
        client_closed(max(0, deadline - time.time()))
    except ERRORS as exc:
        send_status(startup_error=str(exc), expired=time.time() >= deadline)
    finally:
        try:
            if target := cid or container_id(attempt):
                remove_and_verify(target, deadline)
        except ERRORS as exc:
            print(exc, file=sys.stderr, flush=True)
            send_status(cleanup_error=str(exc))
        else:
            send_status(cleanup_error=None)


def require_completion(root):
    finished = completed_blocks(root)
    if len(finished) != len(BLOCKS):
        raise LaunchError(f"missing completed blocks ({len(finished)}/{len(BLOCKS)})")


def worker_finished(root, state, console):
    live, code, oom = state.split()
    if live == "true":
        return False
    if oom == "true":
        raise LaunchError(f"worker ran out of memory; see {console}")
    if code == "0":
        require_completion(root)
        return True
    if code in {"124", "130", "137", "143"}:
        raise Cancelled(f"worker stopped (exit {code}); see {console}")
    raise LaunchError(f"worker exited ({code}); see {console}")


def finish_guard(guard, attempt, deadline):
    guard.stdin.close()
    status = None
    with guard.stdout:
        for line in guard.stdout:
            status = json.loads(line)
    if guard.wait() or status is None or "cleanup_error" not in status:
        if target := container_id(attempt):
            remove_and_verify(target, deadline)
        raise LaunchError(f"cleanup guard failed; see {attempt / 'guard.log'}")
    if status["cleanup_error"]:
        raise LaunchError(status["cleanup_error"])


def run(root, plan, deadline):
    for lock in LOCKS:
        # Do not truncate or replace either lock inode. Only the container acquires them.
        with lock.open("a"):
            pass
    attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=root))
    (attempt / "plan.json").write_text(json.dumps({**plan, "deadline": deadline}))
    (attempt / "create.json").write_text(json.dumps(create_argv(root, attempt, deadline)))
    heartbeat = attempt / "heartbeat"
    heartbeat.touch()
    print(f"Campaign console: {attempt / 'console.log'}", flush=True)
    with (attempt / "guard.log").open("w") as log:
        guard = subprocess.Popen(
            [sys.executable, "-B", __file__, "--cleanup-guard", str(attempt), str(deadline)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            start_new_session=True,
        )
    try:
        line = guard.stdout.readline()
        if not line:
            raise LaunchError("cleanup guard exited before startup")
        status = json.loads(line)
        if "startup_error" in status:
            error_type = Cancelled if status["expired"] else LaunchError
            raise error_type(status["startup_error"])
        while time.time() < deadline:
            check_memory()
            heartbeat.touch()
            cid = status["cid"]
            state = docker(
                "inspect",
                "--format",
                "{{.State.Running}} {{.State.ExitCode}} {{.State.OOMKilled}}",
                cid,
            )
            if worker_finished(root, state, attempt / "console.log"):
                return
            time.sleep(min(5, max(0, deadline - time.time())))
        raise Cancelled("capture deadline reached; retry restarts any incomplete block")
    finally:
        # Let the detached guard finish even after a stop signal, but never report success
        # if a signal arrived during cleanup.
        previous_error = sys.exception()
        deferred = None

        def defer_stop(signum, _frame):
            nonlocal deferred
            deferred = signum

        for sig in STOP_SIGNALS:
            signal.signal(sig, defer_stop)
        try:
            finish_guard(guard, attempt, deadline)
        except ERRORS as exc:
            if isinstance(previous_error, Cancelled) or deferred is not None:
                print(f"ERROR: {exc}", file=sys.stderr)
            else:
                raise
        finally:
            for sig in STOP_SIGNALS:
                signal.signal(sig, interrupted)
        if deferred is not None:
            interrupted(deferred, None)


def interrupted(signum, _frame):
    raise Cancelled(f"interrupted by {signal.Signals(signum).name}; incomplete blocks restart")


def parse_until(value):
    if not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", value):
        raise argparse.ArgumentTypeError("expected local HH:MM in 24-hour time")
    hour, minute = map(int, value.split(":"))
    today = time.localtime()
    until = time.mktime((*today[:3], hour, minute, 0, -1, -1, -1))
    if time.localtime(until)[3:5] != (hour, minute) or until <= time.time():
        raise argparse.ArgumentTypeError("time must be later today in the host timezone")
    return until


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run", action="store_true", help="validate pins and show the plan without GPU access"
    )
    mode.add_argument("--execute", action="store_true", help="run on the three pinned GPUs")
    parser.add_argument(
        "--stop-prod",
        action="store_true",
        help="authorize stopping only the pinned production container",
    )
    parser.add_argument(
        "--until",
        type=parse_until,
        metavar="HH:MM",
        help="optional local deadline including cleanup",
    )
    options = parser.parse_args()
    for sig in STOP_SIGNALS:
        signal.signal(sig, interrupted)
    deadline = min(
        time.time() + CAPTURE_CAP_SECONDS,
        options.until - CLEANUP_SECONDS if options.until else float("inf"),
    )
    prod = running(PROD)
    if prod and not options.stop_prod:
        raise LaunchError(f"{PROD} is running; refusing without --stop-prod")
    check_legacy()
    check_memory()
    argv = check_pins()
    plan = {
        "argv": argv,
        "inputs": INPUT_PINS,
        "servers": SERVERS,
        "source": {
            "A": {"commit": BASE},
            "B": {"base_commit": METRICS_BASE, "metrics_cpp_blob": METRICS_HELP_BLOB},
        },
    }
    identity = hashlib.sha256(json.dumps(plan, sort_keys=True).encode())
    for path in (Path(__file__), WORKER):
        identity.update(path.read_bytes())
    root = CHECKOUT / f"profiles/bench/engram-ab-1214/{identity.hexdigest()[:16]}"

    def pending_blocks():
        finished = completed_blocks(root)
        return [
            f"{block + 1} ({order})" for block, order in enumerate(BLOCKS) if block not in finished
        ]

    pending = pending_blocks()
    print(f"A {BASE[:10]}, B {METRICS_BASE[:10]} + HELP fix, pack {PACK}; output: {root}")
    print(f"Pending blocks: {', '.join(pending) or 'none'}", flush=True)
    if pending and deadline - time.time() <= FIRST_CELL_RESERVE + (65 if prod else 0):
        raise LaunchError("not enough time for input verification, startup and the first cell")
    if options.dry_run:
        if pending and prod:
            cutover(prod, argv, preview=True)
        print(f"ABBA then BAAB; {TOKENS} completion tokens/lane/cell; /metrics every 15 s.")
        print("Fresh run: estimate 30-40 min; hard budget 55 min + up to 4 min cleanup.")
        print(
            "Same submitted load; report sensitivity from the observed block spread (~1% target)."
        )
        print(
            "Docker:", shlex.join(["docker", *create_argv(root, root / "attempt-PLAN", deadline)])
        )
        print("Dry run: no GPU queries, model reads, requests, locks or container changes.")
        return

    os.umask(0o077)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "campaign.lock").open("a") as campaign:
        try:
            fcntl.flock(campaign, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise LaunchError(f"campaign already active: {root}") from exc
        status = "failed"
        try:
            if pending_blocks():
                for probe in ("nvidia-smi", "amd-smi"):
                    if shutil.which(probe) is None:
                        raise LaunchError(f"missing {probe}; cannot verify GPU cleanup")
                if live := running(PROD):
                    if not options.stop_prod or live != prod:
                        raise LaunchError(
                            "production started or changed during preflight; nothing was stopped"
                        )
                    if deadline - time.time() <= FIRST_CELL_RESERVE + 65:
                        raise LaunchError("too late for authorized production cutover")
                    cutover(live, argv, preview=False)
                run(root, plan, deadline)
            require_completion(root)
            status = "completed"
        except Cancelled:
            status = "cancelled"
            raise
        finally:
            text = report(root, status)
            temp = root / "report.tmp"
            temp.write_text(text)
            temp.replace(root / "report.md")
            print(text, end="", flush=True)


if __name__ == "__main__":
    try:
        if len(sys.argv) == 4 and sys.argv[1] == "--cleanup-guard":
            cleanup_guard(Path(sys.argv[2]), float(sys.argv[3]))
        else:
            main()
    except Cancelled as exc:
        print(f"CANCELLED: {exc}", file=sys.stderr)
        raise SystemExit(130) from None
    except ERRORS as exc:
        raise SystemExit(f"ERROR: {exc}") from None
