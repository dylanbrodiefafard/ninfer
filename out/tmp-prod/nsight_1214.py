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

# Bound the container lifetime as well as the Docker client. This starts before hashing,
# so a stalled startup cannot consume time past the deadline either.
WATCHDOG = r"""
end=$1; shift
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
    if args[-len(argv) :] != argv:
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
        docker("stop", "--time", "60", cid, timeout=65)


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


def production_invocation(manifest):
    """Read production's actual argv and validate the paths used as bind destinations."""
    record = json.loads(manifest.read_text())
    argv = record.get("server_argv") if isinstance(record, dict) else None
    if not isinstance(argv, list) or len(argv) < 2 or not all(isinstance(x, str) for x in argv):
        raise LaunchError(f"invalid server_argv in {manifest}")
    pack = re.fullmatch(ARTIFACT_PATTERN, argv[1])
    if argv[0] != SERVER or not pack:
        raise LaunchError(f"unexpected executable or pack path in {manifest}")

    def value(flag):
        if argv.count(flag) != 1 or argv[-1] == flag:
            raise LaunchError(f"expected exactly one {flag} value in {manifest}")
        return argv[argv.index(flag) + 1]

    telemetry = Path(value("--expert-route-profile")).parent.as_posix()
    stamp = r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{6}\.[0-9]{9}Z-[0-9a-f]{12}"
    helpers = tuple(value for flag, value in pairwise(argv) if flag == "--expert-helper-pci")
    if (
        not re.fullmatch(rf"/src/out/serve/deepseek-1214/{pack[1]}/{stamp}", telemetry)
        or value("--expert-route-profile") != f"{telemetry}/deepseek-expert-route-profile.json"
        or value("--speculation-log") != f"{telemetry}/deepseek-speculation.jsonl"
        or helpers != HELPERS
        or value("--ngram-table") != ENGRAM
        or value("--port") != str(PORT)
        or value("--request-log-jsonl") != "/dev/fd/3"
    ):
        raise LaunchError(f"unexpected production paths or worker port in {manifest}")
    return argv, telemetry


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
        str(int(until * 1_000_000_000)),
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


def acquire_locks(stack):
    descriptors = []
    for path in LOCKS:
        # Keep the inode and take the queue lock before the exclusive device lock.
        fd = stack.enter_context(path.open("a"))
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise LaunchError(f"GPU coordination lock is busy: {path}") from exc
        descriptors.append(fd.fileno())
    return tuple(descriptors)


def stop_at_deadline(_signum, _frame):
    raise LaunchError("--until reached")


def interrupted(signum, _frame):
    raise LaunchError(f"interrupted by {signal.Signals(signum).name}")


def verify_cleanup(cid):
    # A failed inspect is not evidence of absence: require a successful all-state listing.
    if docker("container", "ls", "--all", "--quiet", "--no-trunc", "--filter", f"id={cid}"):
        raise LaunchError(f"container {cid} is still present")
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
    with suppress(BrokenPipeError):
        os.write(sys.stdout.fileno(), (json.dumps(status) + "\n").encode())


def remove_and_verify(cid):
    cleanup = shlex.join(["docker", "rm", "-f", cid])
    try:
        docker("rm", "-f", cid, timeout=30)
    except OPERATION_ERRORS as exc:
        guard_report(cleanup_error=f"removal failed: {exc}\nCleanup command: {cleanup}")
        reported = True
    else:
        reported = False
    # Give drivers time to retire contexts on ordinary shutdown. On failure, the
    # client can exit while this process keeps polling with both locks still held.
    settle = time.monotonic() + 10
    while True:
        try:
            verify_cleanup(cid)
        except OPERATION_ERRORS as exc:
            if not reported and time.monotonic() >= settle:
                guard_report(
                    cleanup_error=f"cleanup not verified: {exc}\nCleanup command: {cleanup}"
                )
                reported = True
            time.sleep(2)
        else:
            if not reported:
                guard_report(cleanup_error=None)
            return


def cleanup_guard(attempt, until):
    """Own the inherited flocks until cleanup verifies the full ID and all GPUs."""
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)

    def client_closed(wait):
        # The client never writes; readability means its end closed, even on SIGKILL.
        return bool(select.select([sys.stdin], [], [], wait)[0])

    def startup_timeout():
        left = until - time.time()
        if left <= 0 or client_closed(0):
            raise LaunchError("profiling client exited or --until reached during startup")
        return min(left, 45)

    cid_file = attempt / "container-id"
    cid = None
    try:
        try:
            create = json.loads((attempt / "launch.json").read_text())
            docker(*create, timeout=startup_timeout())
            recorded = cid_file.read_text().strip()
            if not re.fullmatch(SHA, recorded):
                raise LaunchError(
                    "Docker did not record a full container ID; no start was attempted"
                )
            cid = recorded
            docker("start", cid, timeout=startup_timeout())
        except OPERATION_ERRORS as exc:
            guard_report(startup_error=str(exc))
        else:
            guard_report(cid=cid)
            client_closed(max(0, until - time.time()))
    finally:
        if cid is None and cid_file.is_file():
            recorded = cid_file.read_text().strip()
            if re.fullmatch(SHA, recorded):
                cid = recorded
        if cid is not None:
            remove_and_verify(cid)
        else:
            # An interrupted create can leave a stopped container with no published ID.
            # Only this guard may start the container, and it never starts without that ID.
            guard_report(cleanup_error=None)


def guard_status(pipe, attempt):
    line = pipe.readline()
    if not line:
        raise LaunchError(f"cleanup guard exited unexpectedly; see {attempt / 'guard.log'}")
    return json.loads(line)


def run_attempt(root, argv, telemetry, artifact_host, pins, until, lock_fds):
    attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=root))
    print(f"Profiling logs: {attempt}", flush=True)
    (attempt / "telemetry").mkdir()
    create = create_argv(argv, telemetry, artifact_host, pins, attempt, until)
    (attempt / "launch.json").write_text(json.dumps(create, indent=2) + "\n")
    # The guard, not the client, starts the container. Inherited open file
    # descriptions keep the locks even if the client dies immediately after start.
    with (attempt / "guard.log").open("w") as log:
        guard = subprocess.Popen(
            [sys.executable, "-B", __file__, "--cleanup-guard", str(attempt), str(until)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            start_new_session=True,
            pass_fds=lock_fds,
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
            print(f"Capturing C{c}", flush=True)
            log = stage / "capture.log"
            with log.open("w") as output:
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
                    timeout=270,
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
            raise LaunchError(f"{status['cleanup_error']}\nGPU lock guard PID: {guard.pid}")
        if guard.wait() != 0:
            raise LaunchError(f"cleanup guard failed; see {attempt / 'guard.log'}")


def main():
    parser = argparse.ArgumentParser(
        prog="nsight-1214.sh",
        description="Profile the pinned production build in an isolated container. Resume completed C1/C8/C12/C16 captures automatically.",
    )
    parser.add_argument(
        "--pack", required=True, help="production campaign ID (e.g. max-1214-protected-03u4n)"
    )
    parser.add_argument(
        "--production-manifest",
        required=True,
        type=Path,
        help="incident manifest.json from production",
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
        required=True,
        metavar="HH:MM",
        help="hard cutoff today, in host local time; past times are rejected",
    )
    parser.add_argument(
        "--stop-prod",
        action="store_true",
        help="allow stopping only the named production server; never auto-restart it",
    )
    options = parser.parse_args()
    if not re.fullmatch(PACK_PATTERN, options.pack):
        parser.error("invalid pack ID")
    if not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", options.until):
        parser.error("--until requires HH:MM in 24-hour time")
    hour, minute = map(int, options.until.split(":"))
    today = dt.datetime.now().astimezone().date()
    # mktime uses the host's timezone rules for the requested hour, not the current UTC offset.
    until = time.mktime((today.year, today.month, today.day, hour, minute, 0, -1, -1, -1))
    if time.localtime(until)[3:5] != (hour, minute) or until <= time.time():
        parser.error("--until must be a future local time today")
    if options.execute:
        signal.signal(signal.SIGALRM, stop_at_deadline)
        signal.signal(signal.SIGINT, interrupted)
        signal.signal(signal.SIGTERM, interrupted)
        signal.setitimer(signal.ITIMER_REAL, max(1e-6, until - time.time()))

    production = running(PROD)
    if production and not options.stop_prod:
        raise LaunchError(f"{PROD} is running; refusing without --stop-prod")
    check_legacy()
    artifact = f"/models/deepseek-1214-packs/{options.pack}/step2/superset.ninfer"
    artifact_host = CHECKOUT / artifact.lstrip("/")
    for path in (artifact_host, ENGRAM_HOST, LIBS / "libdw.so.1", LIBS / "libelf.so.1"):
        if not path.is_file() or not path.stat().st_size or not os.access(path, os.R_OK):
            raise LaunchError(f"missing or unreadable input: {path}")
    production_argv, telemetry = production_invocation(options.production_manifest)
    argv = [production_argv[0], artifact, *production_argv[2:]]
    if argv != production_argv:
        print(f"Profiling a different pack; only the artifact argument changes to {artifact}")
    pins = pins_for(options.pack, artifact_host)
    docker("image", "inspect", "--format", "{{.Id}}", pins[0])
    docker("volume", "inspect", "--format", "{{.Name}}", BUILD_VOLUME)
    # Profiles from another image, server, artifact, Engram, or workload revision cannot resume here.
    identity = hashlib.sha256(
        "\n".join(
            [
                *pins,
                ENGRAM_SHA,
                hashlib.sha256(WORKER.read_bytes()).hexdigest(),
                *argv,
            ]
        ).encode()
    ).hexdigest()[:20]
    root = CHECKOUT / f"profiles/nsys/deepseek-1214-prod/{options.pack}/{identity}"
    pending = [c for c in CONCURRENCIES if not (root / f"c{c}").is_dir()]
    print(f"Output: {root}\nPending: {', '.join(f'C{c}' for c in pending) or 'none'}", flush=True)
    if options.dry_run:
        if production and pending:
            production_cutover(production_argv, preview=True)
        print(f"Cutoff: {time.strftime('%Y-%m-%d %H:%M %Z', time.localtime(until))}")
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
            # Production itself owns both locks, so any authorized stop precedes lock acquisition.
            if running(PROD):
                if not production or not options.stop_prod:
                    raise LaunchError(f"{PROD} started during preflight; nothing was stopped")
                if until - time.time() <= 65:
                    raise LaunchError("less than 65 seconds remain; leaving production running")
                production_cutover(production_argv, preview=False)
            with ExitStack() as stack:
                lock_fds = acquire_locks(stack)
                if running(PROD):
                    raise LaunchError(f"{PROD} is running; no profile was started")
                check_legacy()
                run_attempt(root, argv, telemetry, artifact_host, pins, until, lock_fds)
        print(summary(root), end="")


if __name__ == "__main__":
    try:
        if len(sys.argv) == 4 and sys.argv[1] == "--cleanup-guard":
            cleanup_guard(Path(sys.argv[2]), float(sys.argv[3]))
        else:
            main()
    except OPERATION_ERRORS as exc:
        raise SystemExit(f"ERROR: {exc}") from None
