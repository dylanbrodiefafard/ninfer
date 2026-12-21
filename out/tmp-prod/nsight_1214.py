"""Host launcher for the local production DeepSeek 1214 Nsight campaign."""

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import select
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, suppress
from itertools import pairwise
from pathlib import Path

from nsight_capture_1214 import CONCURRENCIES, PORT, SESSION, analyze

CHECKOUT = Path("/ssdpool2nvme/local_llm/ninfer-dylan")
PROD = "ninfer-serve-1214-prod"
LEGACY = "ninfer-builder-dual-gpu"
START = CHECKOUT / "out/tmp-prod/start-deepseek-1214.sh"
BUILD_VOLUME = "ninfer-dylan-varwidth-build"
BUILD_SUBPATH = "deepseek-1214-max-c2"
BUILD = f"/build/{BUILD_SUBPATH}"
SERVER = f"{BUILD}/apps/ninfer-serve"
ENGRAM = "/ai/deepseek-v4.1-flash-1214-ninfer/engram/deepseek-v4.1-flash-1214-engram-iq4nl.bin"
ENGRAM_HOST = Path("/home/battlefront" + ENGRAM)
ENGRAM_SHA = "321a822ed5c54a3ad7907d3234187ff614ea698599111d772d50db14ce881757"
GPU = "GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810"
HELPERS = ("0000:03:00.0", "0000:16:00.0")
LOCKS = (Path("/tmp/ninfer-gpu-queue.lock"), CHECKOUT.parent / ".ninfer-coordination/gpu.lock")
LIBS = CHECKOUT / "out/nsyslibs"
WORKER = Path(__file__).with_name("nsight_capture_1214.py").resolve()
INSIDE_WORKER = "/src/nsight_capture_1214.py"
PACK_PATTERN = r"[a-z0-9][a-z0-9-]*"
ARTIFACT_PATTERN = rf"/models/deepseek-1214-packs/({PACK_PATTERN})/step2/superset\.ninfer"
SHA = r"[0-9a-f]{64}"
INCIDENTS = Path("/home/battlefront/ai/deepseek-1214-calib/private/prod-incidents")
STAMP = r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{6}\.[0-9]{9}Z-[0-9a-f]{12}"
CLEANUP_GRACE = 4 * 60
CAPTURE_TIMEOUT = 270  # Includes startup of the worker, streaming, drain, and export.
PRODUCTION_STOP_TIMEOUT = 65
IDENTITY = "identity.json"

# For scheduled runs, the container enforces the cutoff independently of the host client,
# starting before model hashing. An ordinary run needs no container-wide timer.
WATCHDOG = r"""
end=$1; shift
[ -n "$end" ] || exec /bin/sh -ec "$@"
left=$((end - $(date +%s%N)))
[ "$left" -gt 0 ] || exit 124
seconds=$(printf '%d.%09d' "$((left / 1000000000))" "$((left % 1000000000))")
exec timeout --signal=KILL "$seconds" /bin/sh -ec "$@"
"""

# Match the production read-only input checks and keep the verified executable open.
# Nsight may close inherited descriptors; the boot shell owns fd 7 until Nsight exits,
# and the app wrapper opens its own request-log fd after Nsight launches it.
BOOT = r"""
exec >>/incident/console.log 2>&1
pack_sha=$1; engram_sha=$2; server_sha=$3; engram=$4; session=$5; shift 5
verify() {
  format='%s:%d:%i:%y:%z'
  before=$(stat -Lc "$format" -- "$1") || return 1
  actual=$(openssl dgst -sha256 -r < "$1") || return 1
  [ "${actual%% *}" = "$2" ] && [ "$(stat -Lc "$format" -- "$1")" = "$before" ] || {
    printf 'SHA-256 mismatch or input changed: %s\n' "$1" >&2; return 1;
  }
  printf 'SHA-256 PASS: %s\n' "$1"
}
exec 7<"$1"
server_fd=/proc/$$/fd/7
printf 'Rehashing mounted pack, Engram and server before startup.\n'
verify "$engram" "$engram_sha" &
engram_pid=$!
verify "$2" "$pack_sha" &
pack_pid=$!
test -x "$server_fd"
verify "$server_fd" "$server_sha"
wait "$engram_pid"
wait "$pack_pid"
LD_LIBRARY_PATH="/src/out/nsyslibs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  nsys launch --session="$session" --trace=cuda,nvtx --cuda-graph-trace=node \
    nice -n -10 /bin/bash -ec 'exec 3>>/incident/request.jsonl; fd=$1; shift; exec -a "$1" "$fd" "${@:2}"' \
    bash "$server_fd" "$@"
"""


class LaunchError(Exception):
    pass


def command(*argv, timeout=15):
    result = subprocess.run(argv, text=True, capture_output=True, timeout=timeout, check=False)
    if result.returncode:
        raise LaunchError(f"{shlex.join(argv)}: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout.strip()


def docker(*args, timeout=15):
    return command("docker", *args, timeout=timeout)


def running(name):
    return bool(docker("ps", "-q", "--filter", f"name=^/{name}$"))


def check_legacy():
    if running(LEGACY) and any(
        line.split()[-1:] == ["ninfer-serve"]
        for line in docker("top", LEGACY, "-eo", "pid,comm").splitlines()
    ):
        raise LaunchError(f"ninfer-serve is running in {LEGACY}; nothing was stopped")


def production_cutover(argv, *, preview):
    # Inspect the full ID and argv together; never stop a replacement by name.
    cid, live, args = map(
        json.loads,
        docker(
            "container",
            "inspect",
            "--format",
            "{{json .Id}}\n{{json .State.Running}}\n{{json .Args}}",
            PROD,
        ).splitlines(),
    )
    if not re.fullmatch(SHA, cid) or not live:
        raise LaunchError(f"{PROD} changed; nothing was stopped")
    # Production's /bin/sh entrypoint receives nine wrapper arguments before server argv.
    if not isinstance(args, list) or args[9:] != argv:
        raise LaunchError("production argv differs from the supplied manifest; nothing was stopped")
    pack = re.fullmatch(ARTIFACT_PATTERN, argv[1])[1]
    restart = shlex.join([str(START), "--pack", pack, "--execute"])
    print(f"{'Would stop' if preview else 'Authorized to stop'}: docker stop --time 60 {cid}")
    print(
        f"Restart production manually: {restart}\nReview gate status if prompted by the production launcher.",
        flush=True,
    )
    if not preview:
        if docker("ps", "--no-trunc", "-q", "--filter", f"name=^/{PROD}$") != cid:
            raise LaunchError(f"{PROD} changed; nothing was stopped")
        docker("stop", "--time", "60", cid, timeout=PRODUCTION_STOP_TIMEOUT)


def pins_for(pack, artifact_host):
    """Follow production's published step-3 pin selection, not its cutover/gate policy."""
    run = CHECKOUT / f"out/worktrees/{BUILD_SUBPATH}/out/tmp-vw/runs/max-{pack}"
    info = artifact_host.stat()
    snapshot = [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]
    candidates = []
    for path in run.iterdir():
        match = re.fullmatch(r"step3(?:-attempt-([1-9][0-9]*))?", path.name)
        if match and path.is_dir():
            candidates.append((int(match[1] or 1), path))
    fallback = None
    for _, path in sorted(candidates, reverse=True):
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            verdict = path / "verdict"
            if not verdict.samefile(path / "verdict.record"):
                continue
            record = json.loads(verdict.read_bytes())
            art, executable = record["artifact"], record["executable"]
            image, server_sha, pack_sha = (
                executable["image_id"],
                executable["server_sha256"],
                art["sha256"],
            )
            if (
                record["status"] not in ("PASS", "FAIL")
                or executable["build_dir"] != BUILD
                or not re.fullmatch("sha256:" + SHA, image)
                or not re.fullmatch(SHA, server_sha)
                or not re.fullmatch(SHA, pack_sha)
            ):
                continue
            identity = (image, server_sha, pack_sha)
            if art.get("snapshot") == snapshot:
                return identity
            if fallback is None:
                fallback = identity
        except (FileNotFoundError, BlockingIOError, KeyError, ValueError, TypeError):
            continue
        finally:
            os.close(fd)
    if fallback is None:
        raise LaunchError(f"no published step-3 production pins for {pack}")
    return fallback


def latest_manifest(incidents):
    candidates = []
    for pack in incidents.iterdir():
        if not re.fullmatch(PACK_PATTERN, pack.name) or not pack.is_dir():
            continue
        for incident in pack.iterdir():
            manifest = incident / "manifest.json"
            if re.fullmatch(STAMP, incident.name) and manifest.is_file():
                candidates.append((incident.name.split("Z-")[0], manifest))
    if not candidates:
        raise LaunchError(f"no production manifest under {incidents}")
    latest = max(stamp for stamp, _ in candidates)
    manifests = [path for stamp, path in candidates if stamp == latest]
    if len(manifests) != 1:
        raise LaunchError(f"ambiguous latest production manifest under {incidents}")
    return manifests[0]


def production_invocation(manifest):
    """Read production's actual argv and validate the paths used as bind destinations."""
    record = json.loads(manifest.read_text())
    argv = record.get("server_argv") if isinstance(record, dict) else None
    if not isinstance(argv, list) or len(argv) < 2 or not all(isinstance(x, str) for x in argv):
        raise LaunchError(f"invalid server_argv in {manifest}")
    pack = re.fullmatch(ARTIFACT_PATTERN, argv[1])
    if (
        argv[0] != SERVER
        or not pack
        or pack[1] != record.get("pack")
        or argv[1] != record.get("artifact_path")
    ):
        raise LaunchError(f"unexpected executable or inconsistent pack in {manifest}")

    def value(flag):
        if argv.count(flag) != 1 or argv[-1] == flag:
            raise LaunchError(f"expected exactly one {flag} value in {manifest}")
        return argv[argv.index(flag) + 1]

    telemetry = Path(value("--expert-route-profile")).parent.as_posix()
    helpers = tuple(value for flag, value in pairwise(argv) if flag == "--expert-helper-pci")
    if (
        not re.fullmatch(rf"/src/out/serve/deepseek-1214/{pack[1]}/{STAMP}", telemetry)
        or value("--expert-route-profile") != f"{telemetry}/deepseek-expert-route-profile.json"
        or value("--speculation-log") != f"{telemetry}/deepseek-speculation.jsonl"
        or helpers != HELPERS
        or value("--ngram-table") != ENGRAM
        or value("--port") != str(PORT)
        or value("--request-log-jsonl") != "/dev/fd/3"
    ):
        raise LaunchError(f"unexpected production paths or worker port in {manifest}")
    pins = tuple(record.get(key) for key in ("image_id", "server_sha256", "artifact_sha256"))
    if (
        not all(isinstance(pin, str) for pin in pins)
        or not re.fullmatch("sha256:" + SHA, pins[0])
        or any(not re.fullmatch(SHA, pin) for pin in pins[1:])
        or record.get("engram_sha256") != ENGRAM_SHA
        or record.get("build_volume") != BUILD_VOLUME
        or record.get("build_subpath") != BUILD_SUBPATH
    ):
        raise LaunchError(f"invalid production pins or build in {manifest}")
    return argv, telemetry, pins


def profile_artifact(manifest_artifact, pack, override):
    manifest_pack = re.fullmatch(ARTIFACT_PATTERN, manifest_artifact)[1]
    if pack != manifest_pack and override != pack:
        raise LaunchError(
            f"--pack must match the latest manifest ({manifest_pack}); "
            f"to replace only the artifact bind source, pass --pack-override {pack}"
        )
    path = CHECKOUT / f"models/deepseek-1214-packs/{pack}/step2/superset.ninfer"
    return path, pack != manifest_pack


def resume_identity(pins, argv):
    # BOOT is the actual launcher script: hash every nsys launch switch, not a second list.
    return hashlib.sha256(
        json.dumps(
            [pins, ENGRAM_SHA, argv, BOOT, SESSION, hashlib.sha256(WORKER.read_bytes()).hexdigest()]
        ).encode()
    ).hexdigest()[:20]


def mount(src, dest, *, readonly=True):
    return ["--mount", f"type=bind,src={src},dst={dest}" + (",readonly" if readonly else "")]


def create_argv(argv, telemetry, artifact_host, pins, attempt, until):
    image, server_sha, pack_sha = pins
    return [
        "create",
        "--cidfile",
        str(attempt / "container-id"),
        "--init",
        "--log-driver",
        "none",
        "--pull=never",
        "--name",
        f"ninfer-nsight-1214-{attempt.name}",
        "--network",
        "none",
        "--entrypoint",
        "/bin/sh",
        "--workdir",
        "/src",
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
        f"type=volume,src={BUILD_VOLUME},dst={BUILD},volume-subpath={BUILD_SUBPATH},volume-nocopy,readonly",
        *mount(artifact_host, argv[1]),
        *mount(ENGRAM_HOST, ENGRAM),
        *mount(LIBS, "/src/out/nsyslibs"),
        *mount(WORKER, INSIDE_WORKER),
        *mount(attempt, "/incident", readonly=False),
        *mount(attempt / "telemetry", telemetry, readonly=False),
        image,
        "-ec",
        WATCHDOG,
        "sh",
        "" if until is None else str(int(until * 1_000_000_000)),
        BOOT,
        "sh",
        pack_sha,
        ENGRAM_SHA,
        server_sha,
        ENGRAM,
        SESSION,
        *argv,
    ]


def summary(root):
    lines = [
        "# DeepSeek 1214 production Nsight",
        "",
        "Short-context synthetic SSE workload, 3.5 s CUDA graph-node captures.",
        "Complete full-width decode rounds only; time is between settled stream sync returns.",
        "Shares are summed CUDA kernel duration divided by round wall time; kernels may overlap.",
        "Helper acquire/join includes the primary GPU's wait; this is not an AMD kernel trace.",
        "",
        "| C | Prefix reuse (cached tokens) | Rounds | Round ms (mean / p50 / p95) | Helper acquire/join | Top CUDA kernels (% of round) |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for c in CONCURRENCIES:
        receipt = root / f"c{c}/metrics.json"
        if not receipt.is_file():
            lines.append(f"| {c} | pending | — | — | — | — |")
            continue
        row = json.loads(receipt.read_text())
        times = " / ".join(f"{row[key]:.2f}" for key in ("mean_ms", "median_ms", "p95_ms"))
        top = "; ".join(f"`{name}` {share:.2f}%" for name, share in row["top_kernels"])
        lines.append(
            f"| {c} | {row['cached_tokens']} | {row['rounds']} | {times} | "
            f"{row['helper_share']:.2f}% | {top} |"
        )
    text = "\n".join(lines) + "\n"
    tmp = root / "summary.md.tmp"
    tmp.write_text(text)
    tmp.replace(root / "summary.md")
    return text


def publish_capture(root, stage, concurrency):
    receipt = stage / "flushed"
    if not receipt.is_file():
        raise LaunchError(f"C{concurrency} did not flush a complete report: {stage}")
    try:
        cached_tokens = json.loads(receipt.read_text())
        if (
            not isinstance(cached_tokens, list)
            or len(cached_tokens) != concurrency
            or any(type(count) is not int or count != 0 for count in cached_tokens)
        ):
            raise ValueError("expected zero cached tokens from every stream")
        metrics = analyze(stage / "capture.sqlite", concurrency)
        metrics["cached_tokens"] = sum(cached_tokens)
    except (ValueError, sqlite3.DatabaseError) as exc:
        # Keep the trace for diagnosis without retrying analysis on the next invocation.
        receipt.rename(stage / "rejected")
        raise LaunchError(f"C{concurrency} trace rejected: {exc}") from exc
    (stage / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    final = root / f"c{concurrency}"
    stage.rename(final)
    summary(root)
    print(f"Saved C{concurrency}: {final}", flush=True)


def resume_captures(root):
    for c in CONCURRENCIES:
        if (root / f"c{c}").is_dir():
            continue
        for marker in sorted(root.glob(f"attempt-*/c{c}/flushed")):
            publish_capture(root, marker.parent, c)
            break


def wait_ready(cid):
    limit = time.monotonic() + 12 * 60
    while time.monotonic() < limit:
        if docker("container", "inspect", "--format", "{{.State.Running}}", cid) != "true":
            raise LaunchError("profiler exited during startup; see console.log")
        result = subprocess.run(
            ["docker", "exec", cid, "python3", "-B", INSIDE_WORKER, "ready"],
            capture_output=True,
            timeout=10,
            check=False,
        )
        if result.returncode == 0:
            return
        time.sleep(2)
    raise LaunchError("server did not become ready within 12 minutes; see console.log")


def acquire_locks(stack, paths):
    for path in paths:
        # Keep the inode and take the queue lock before the exclusive device lock.
        fd = stack.enter_context(path.open("a"))
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise LaunchError(f"GPU coordination lock is busy: {path}") from exc


def stop_at_deadline(_signum, _frame):
    raise LaunchError("--until reached")


def interrupted(signum, _frame):
    raise LaunchError(f"interrupted by {signal.Signals(signum).name}")


def verify_cleanup(cid):
    # A failed query is not evidence of absence. A stopped container cannot hold a GPU
    # context, but still require positive idleness from all cards before handing off.
    state = docker(
        "container",
        "ls",
        "--all",
        "--no-trunc",
        "--filter",
        f"id={cid}",
        "--format",
        "{{.ID}}\t{{.State}}",
    )
    if state not in ("", f"{cid}\texited", f"{cid}\tdead"):
        raise LaunchError(f"container {cid} is live or its state is unverified")
    if command(
        "nvidia-smi", f"--id={GPU}", "--query-compute-apps=pid", "--format=csv,noheader,nounits"
    ):
        raise LaunchError("NVIDIA primary still has compute processes")
    helpers = json.loads(command("amd-smi", "process", "-g", *HELPERS, "--json"))
    if (
        not isinstance(helpers, list)
        or len(helpers) != len(HELPERS)
        or any(not isinstance(row, dict) or type(row.get("gpu")) is not int for row in helpers)
        or len({row["gpu"] for row in helpers}) != len(HELPERS)
    ):
        raise LaunchError("AMD process query did not identify both helpers")
    if any(
        row.get("process_list") not in ([], [{"process_info": "No running processes detected"}])
        for row in helpers
    ):
        raise LaunchError("AMD helpers still have GPU processes or their state is unknown")


OPERATION_ERRORS = (LaunchError, OSError, ValueError, subprocess.TimeoutExpired)


def guard_report(**status):
    if error := status.get("cleanup_error"):
        # A failed log write must not release the locks or prevent the client report.
        with suppress(OSError):
            print(error, file=sys.stderr, flush=True)
    # A killed client cannot receive status; its absence must not end cleanup.
    with suppress(OSError):
        os.write(sys.stdout.fileno(), (json.dumps(status) + "\n").encode())


def cleanup_command(cid):
    return shlex.join(["docker", "rm", "-f", cid])


def remove_and_verify(cid):
    # A transient daemon failure must not require manual removal. Give the drivers time
    # to retire contexts before reporting failure to the client, then keep retrying.
    settle = time.monotonic() + 10
    reported = False
    while True:
        with suppress(*OPERATION_ERRORS):
            docker("rm", "-f", cid)
        try:
            verify_cleanup(cid)
        except OPERATION_ERRORS as exc:
            if not reported and time.monotonic() >= settle:
                guard_report(
                    cleanup_error=f"cleanup not verified: {exc}\n"
                    f"Cleanup command: {cleanup_command(cid)}"
                )
                reported = True
            time.sleep(1)
        else:
            return reported


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def start_ticks(pid):
    return int(Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[19])


def container_id(attempt):
    try:
        cid = (attempt / "container-id").read_text().strip()
    except FileNotFoundError:
        return None
    return cid if re.fullmatch(SHA, cid) else None


def recover(identity):
    record = json.loads(identity.read_text())
    if not isinstance(record, dict):
        raise LaunchError(f"invalid guard identity: {identity}")
    pid, ticks, boot, cid, deadline = (
        record.get(key)
        for key in ("guard_pid", "guard_start_ticks", "boot_id", "container_id", "lease_until")
    )
    if (
        type(pid) is not int
        or pid <= 0
        or type(ticks) is not int
        or ticks <= 0
        or not isinstance(boot, str)
        or (deadline is not None and type(deadline) not in (int, float))
        or not (cid is None or (isinstance(cid, str) and re.fullmatch(SHA, cid)))
    ):
        raise LaunchError(f"invalid guard identity: {identity}")
    if deadline is not None and not time.time() >= deadline:
        raise LaunchError("recovery is only allowed after the hard lease cutoff")
    with ExitStack() as handles:
        live_guard = None
        if boot == boot_id():
            # The pidfd binds any signal to this process even if its numeric PID is reused.
            with suppress(FileNotFoundError, ProcessLookupError):
                fd = os.pidfd_open(pid)
                handles.callback(os.close, fd)
                if start_ticks(pid) == ticks and not select.select([fd], [], [], 0)[0]:
                    live_guard = fd
        if deadline is None and live_guard is not None:
            raise LaunchError("guard is active and no cleanup lease has started")
        # A create can write its cidfile before the guard publishes both IDs.
        if cid is None:
            cid = container_id(identity.parent)
        if cid is not None:
            with suppress(*OPERATION_ERRORS):
                docker("rm", "-f", cid)
            verify_cleanup(cid)
        if live_guard is not None:
            with suppress(ProcessLookupError):
                signal.pidfd_send_signal(live_guard, signal.SIGKILL)


def cleanup_guard(attempt, until, cleanup_grace, paths):
    """Hold the two production flocks independently of the client and Docker commands."""
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)

    def client_closed(wait):
        # The client never writes; readability means its end closed, even on SIGKILL.
        return bool(select.select([sys.stdin], [], [], wait)[0])

    def startup_timeout():
        left = 45 if until is None else until - time.time()
        if left <= 0 or client_closed(0):
            raise LaunchError("profiling client exited or --until reached during startup")
        return min(left, 45)

    identity = attempt / IDENTITY
    cid = None
    locks = ExitStack()

    def hard_cutoff(_signum, _frame):
        # No Docker call, client exit, or log write is required to release custody.
        locks.close()
        try:
            recovery = shlex.join(
                [str(Path(__file__).with_name("nsight-1214.sh")), "--recover", str(identity)]
            )
            message = (
                "CRITICAL: Nsight hard lease cutoff: locks released, GPU IDLENESS UNVERIFIED\n"
            )
            if cid is not None:
                message += f"Cleanup command: {cleanup_command(cid)}\n"
            os.write(sys.stderr.fileno(), (message + f"Recovery command: {recovery}\n").encode())
        finally:
            os._exit(1)  # Do not unwind into a subprocess wait after the lease expires.

    def arm_lease(deadline):
        signal.setitimer(signal.ITIMER_REAL, max(1e-6, deadline - time.time()))

    signal.signal(signal.SIGALRM, hard_cutoff)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGALRM})
    lease_until = None if until is None else until + cleanup_grace
    if lease_until is not None:
        arm_lease(lease_until)
    reported = False
    with locks:
        record = {
            "guard_pid": os.getpid(),
            "guard_start_ticks": start_ticks(os.getpid()),
            "boot_id": boot_id(),
            "container_id": None,
            "lease_until": lease_until,
        }

        def publish_identity():
            tmp = identity.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, indent=2) + "\n")
            tmp.replace(identity)

        try:
            startup_timeout()
            acquire_locks(locks, paths)
            if running(PROD):
                raise LaunchError(f"{PROD} is running; no profile was started")
            check_legacy()
            publish_identity()
            launch = json.loads((attempt / "launch.json").read_text())
            manifest = Path(launch["production_manifest"])
            docker(*launch["create"], timeout=startup_timeout())
            cid = container_id(attempt)
            if cid is None:
                raise LaunchError(
                    "Docker did not record a full container ID; no start was attempted"
                )
            record["container_id"] = cid
            publish_identity()  # No path starts a GPU workload before publishing both IDs.
            if latest_manifest(manifest.parents[2]) != manifest:
                raise LaunchError("latest production manifest changed before profiling; rerun")
            docker("start", cid, timeout=startup_timeout())
        except OPERATION_ERRORS as exc:
            guard_report(startup_error=str(exc))
        else:
            guard_report(cid=cid)
            if until is None:
                client_closed(None)
            else:
                while (remaining := until - time.time()) > 0 and not client_closed(
                    min(1, remaining)
                ):
                    pass
        finally:
            # A create without a recorded ID cannot start. Docker's separate cidfile
            # can still identify a private container created just before a client error.
            if cid is None:
                with suppress(OSError, ValueError):
                    cid = container_id(attempt)
            if cid is not None:
                if lease_until is None:
                    # Bound even the first cleanup operation; a stuck Docker probe cannot
                    # defer the start of the lease in an ordinary run.
                    lease_until = time.time() + cleanup_grace
                    arm_lease(lease_until)
                    record.update(container_id=cid, lease_until=lease_until)
                    try:
                        publish_identity()
                    except OSError as exc:
                        with suppress(OSError):
                            print(
                                f"Cannot record cleanup lease: {exc}", file=sys.stderr, flush=True
                            )
                reported = remove_and_verify(cid)
    signal.setitimer(signal.ITIMER_REAL, 0)
    if not reported:
        guard_report(cleanup_error=None)


def guard_status(pipe, attempt):
    line = pipe.readline()
    if not line:
        raise LaunchError(f"cleanup guard exited unexpectedly; see {attempt / 'guard.log'}")
    return json.loads(line)


def require_capture_window(until, *, reserve=0):
    if until is not None and until - time.time() <= CAPTURE_TIMEOUT + reserve:
        raise LaunchError("not enough time before --until to finish another capture")


def run_attempt(root, argv, telemetry, artifact_host, pins, until, manifest):
    require_capture_window(until)
    attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=root))
    print(f"Profiling logs: {attempt}", flush=True)
    (attempt / "telemetry").mkdir()
    create = create_argv(argv, telemetry, artifact_host, pins, attempt, until)
    launch = {"create": create, "production_manifest": str(manifest)}
    (attempt / "launch.json").write_text(json.dumps(launch, indent=2) + "\n")
    # Only the detached guard holds the GPU locks. A hung client cannot extend the lease.
    with (attempt / "guard.log").open("w") as log:
        guard = subprocess.Popen(
            [
                sys.executable,
                "-B",
                __file__,
                "--cleanup-guard",
                str(attempt),
                "" if until is None else str(until),
                str(CLEANUP_GRACE),
                *map(str, LOCKS),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            start_new_session=True,
        )
    try:
        status = guard_status(guard.stdout, attempt)
        if "startup_error" in status:
            raise LaunchError(status["startup_error"])
        cid = status["cid"]
        wait_ready(cid)
        for c in CONCURRENCIES:
            if (root / f"c{c}").is_dir():
                continue
            stage = attempt / f"c{c}"
            stage.mkdir()
            log = stage / "capture.log"
            with log.open("w") as output:
                require_capture_window(until)
                print(f"Capturing C{c}", flush=True)
                result = subprocess.run(
                    [
                        "docker",
                        "exec",
                        cid,
                        "python3",
                        "-B",
                        INSIDE_WORKER,
                        "capture",
                        str(c),
                        f"/incident/c{c}/capture",
                    ],
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    timeout=CAPTURE_TIMEOUT,
                    check=False,
                )
            if result.returncode != 0:
                raise LaunchError(f"C{c} capture failed ({result.returncode}); see {log}")
            publish_capture(root, stage, c)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, signal.SIG_IGN)
        guard.stdin.close()
        with guard.stdout:
            status = guard_status(guard.stdout, attempt)
            if "cleanup_error" not in status:
                # The deadline may have interrupted the initial status read.
                status = guard_status(guard.stdout, attempt)
        if status["cleanup_error"] is not None:
            raise LaunchError(f"{status['cleanup_error']}\nGuard identity: {attempt / IDENTITY}")
        if guard.wait() != 0:
            raise LaunchError(f"cleanup guard failed; see {attempt / 'guard.log'}")


def main():
    parser = argparse.ArgumentParser(
        prog="nsight-1214.sh",
        description="Profile the pinned production build in an isolated container. Resume completed C1/C8/C12/C16 captures automatically.",
        epilog="Without --until, captures run to completion without a campaign deadline. The GPU locks expire four minutes after cleanup begins, or four minutes after --until for a scheduled run. Use --recover ATTEMPT/identity.json for targeted cleanup after expiry.",
    )
    parser.add_argument(
        "--pack", required=True, help="production campaign ID (e.g. max-1214-protected-03u4n)"
    )
    parser.add_argument(
        "--production-manifest", type=Path, help="assert this is the latest production manifest"
    )
    parser.add_argument(
        "--pack-override",
        metavar="PACK",
        help="authorize this replacement artifact only; must equal --pack",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run", action="store_true", help="read-only plan; no locks or container changes"
    )
    mode.add_argument(
        "--execute", action="store_true", help="take both GPU locks or fail immediately"
    )
    parser.add_argument(
        "--until",
        metavar="HH:MM",
        help="optional capture cutoff today in host local time; do not start a capture without enough time to finish it",
    )
    parser.add_argument(
        "--stop-prod",
        action="store_true",
        help="allow stopping only the named production server; never auto-restart it",
    )
    options = parser.parse_args()
    if not re.fullmatch(PACK_PATTERN, options.pack):
        parser.error("invalid pack ID")
    if options.pack_override is not None and options.pack_override != options.pack:
        parser.error("--pack-override must equal --pack")
    until = None
    if options.until is not None:
        if not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", options.until):
            parser.error("--until requires HH:MM in 24-hour time")
        hour, minute = map(int, options.until.split(":"))
        today = dt.datetime.now().astimezone().date()
        # mktime uses today's timezone rules for the requested hour, not the current offset.
        until = time.mktime((today.year, today.month, today.day, hour, minute, 0, -1, -1, -1))
        if time.localtime(until)[3:5] != (hour, minute) or until <= time.time():
            parser.error("--until must be a future local time today")
    if options.execute:
        signal.signal(signal.SIGINT, interrupted)
        signal.signal(signal.SIGTERM, interrupted)
        if until is not None:
            signal.signal(signal.SIGALRM, stop_at_deadline)
            signal.setitimer(signal.ITIMER_REAL, max(1e-6, until - time.time()))

    production = running(PROD)
    if production and not options.stop_prod:
        raise LaunchError(f"{PROD} is running; refusing without --stop-prod")
    check_legacy()
    manifest = latest_manifest(INCIDENTS)
    if (
        options.production_manifest is not None
        and options.production_manifest.resolve() != manifest.resolve()
    ):
        raise LaunchError(
            f"--production-manifest is not the latest production manifest: {manifest}"
        )
    argv, telemetry, pins = production_invocation(manifest)
    artifact_host, overridden = profile_artifact(argv[1], options.pack, options.pack_override)
    for path in (artifact_host, ENGRAM_HOST, LIBS / "libdw.so.1", LIBS / "libelf.so.1"):
        if not path.is_file() or not path.stat().st_size or not os.access(path, os.R_OK):
            raise LaunchError(f"missing or unreadable input: {path}")
    if overridden:
        print(f"Pack override: binding {artifact_host} to {argv[1]}; server argv is unchanged")
        _, _, pack_sha = pins_for(options.pack, artifact_host)
        pins = (*pins[:2], pack_sha)
    docker("image", "inspect", "--format", "{{.Id}}", pins[0])
    docker("volume", "inspect", "--format", "{{.Name}}", BUILD_VOLUME)
    identity = resume_identity(pins, argv)
    root = CHECKOUT / f"profiles/nsys/deepseek-1214-prod/{options.pack}/{identity}"
    pending = [c for c in CONCURRENCIES if not (root / f"c{c}").is_dir()]
    print(
        f"Production manifest: {manifest}\nOutput: {root}\n"
        f"Pending: {', '.join(f'C{c}' for c in pending) or 'none'}",
        flush=True,
    )
    if options.dry_run:
        if pending:
            require_capture_window(until, reserve=PRODUCTION_STOP_TIMEOUT if production else 0)
            if production:
                production_cutover(argv, preview=True)
        if until is None:
            print("Capture cutoff: none (GPU lock lease begins at cleanup)")
        else:
            print(f"Capture cutoff: {time.strftime('%Y-%m-%d %H:%M %Z', time.localtime(until))}")
            print(
                f"Lock cutoff: {time.strftime('%Y-%m-%d %H:%M %Z', time.localtime(until + CLEANUP_GRACE))}"
            )
        print("Locks (in order):", *LOCKS)
        print(
            "Docker:",
            shlex.join(
                [
                    "docker",
                    *create_argv(
                        argv, telemetry, artifact_host, pins, root / "attempt-PLAN", until
                    ),
                ]
            ),
        )
        print("Dry run: no container changes, GPU locks, hashing of model files, or output writes.")
        return

    os.umask(0o077)
    root.mkdir(parents=True, exist_ok=True)
    # Serialize resume/summary and authorized cutovers even when a caller is not using the GPUs.
    with (root / "campaign.lock").open("a") as campaign:
        try:
            fcntl.flock(campaign, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise LaunchError(f"profile already active: {root}") from exc
        resume_captures(root)
        if any(not (root / f"c{c}").is_dir() for c in CONCURRENCIES):
            for probe in ("nvidia-smi", "amd-smi"):
                if shutil.which(probe) is None:
                    raise LaunchError(f"missing {probe}; cannot verify GPU cleanup")
            if latest_manifest(INCIDENTS) != manifest:
                raise LaunchError("latest production manifest changed during preflight; rerun")
            # Production itself owns both locks, so any authorized stop precedes lock acquisition.
            if running(PROD):
                if not production or not options.stop_prod:
                    raise LaunchError(f"{PROD} started during preflight; nothing was stopped")
                require_capture_window(until, reserve=PRODUCTION_STOP_TIMEOUT)
                production_cutover(argv, preview=False)
            run_attempt(root, argv, telemetry, artifact_host, pins, until, manifest)
        print(summary(root), end="")


if __name__ == "__main__":
    try:
        if len(sys.argv) == 7 and sys.argv[1] == "--cleanup-guard":
            cleanup_guard(
                Path(sys.argv[2]),
                float(sys.argv[3]) if sys.argv[3] else None,
                float(sys.argv[4]),
                tuple(map(Path, sys.argv[5:])),
            )
        elif len(sys.argv) == 3 and sys.argv[1] == "--recover":
            recover(Path(sys.argv[2]))
        else:
            main()
    except OPERATION_ERRORS as exc:
        raise SystemExit(f"ERROR: {exc}") from None
