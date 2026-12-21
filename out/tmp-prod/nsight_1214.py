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
import threading
import time
from contextlib import suppress
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

from nsight_capture_1214 import (
    CAPTURE_SECONDS,
    CELLS,
    METRICS_AFTER,
    METRICS_BEFORE,
    OVERRIDE_CELLS,
    PORT,
    SESSION,
    START_TRACE_FLAGS,
    analyze,
    server_metrics_delta,
    validate_usage,
)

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
CAMPAIGN_CAP = 90 * 60
READY_TIMEOUT = 12 * 60
HEARTBEAT_INTERVAL = 10
HEARTBEAT_MAX_AGE = 60
DOCKER_STOP_TIMEOUT = 65
LOCK_MOUNTS = ("/locks/gpu-queue", "/locks/gpu")
TELEMETRY_FLAGS = ("--expert-route-profile", "--speculation-log")
LAUNCH_TRACE_FLAGS = ("--trace=cuda,nvtx", "--cuda-graph-trace=node")

# Match production's queue-then-device order on the same bind-mounted inodes.
# The FD form of flock locks the open descriptions shared by PID 1 and its workload.
ENTRYPOINT = r"""
exec >>"$1" 2>&1
exec 8<"$2" 9<"$3"
shift 3
flock -n --verbose 8
flock -n --verbose 9
exec python3 -B -c "$@"
"""
WATCHDOG = r"""
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

until, budget, heartbeat, max_age, *boot = sys.argv[1:]
deadline = time.monotonic() + (float(until) - time.time() if until else int(budget))
heartbeat = Path(heartbeat)
max_age = int(max_age)
namespace_init = os.getpid() == 1
stopping = False

def request_stop(_signum, _frame):
    global stopping
    stopping = True

signal.signal(signal.SIGTERM, request_stop)

child = None
try:
    while not stopping:
        left = deadline - time.monotonic()
        if left <= 0:
            sys.exit('Container deadline reached')
        try:
            freshness = max_age - (time.time() - heartbeat.stat().st_mtime)
        except FileNotFoundError:
            freshness = 0
        if freshness <= 0:
            sys.exit('Host heartbeat expired')
        if child is None:
            child = subprocess.Popen(['/bin/sh', '-ec', *boot], pass_fds=(8, 9),
                                     start_new_session=not namespace_init)
        if (status := child.poll()) is not None:
            sys.exit(status)
        time.sleep(min(1, left, freshness))
finally:
    if child is not None:
        if namespace_init:
            # Nsight can detach descendants. Signal the whole private namespace
            # and reap its adopted processes before closing PID 1's descriptors.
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
        else:
            # The CPU harness runs without a separate PID namespace.
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait()
"""

# Match the production read-only input checks and keep the verified executable open.
# The boot shell owns the verified executable on fd 7 until Nsight exits.
# The app wrapper verifies the lock descriptors survived Nsight before starting the server.
BOOT = r"""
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
  nsys launch --session="$session" @TRACE_FLAGS@ \
    nice -n -10 /bin/bash -ec '
      if ! [[ /proc/$$/fd/8 -ef /locks/gpu-queue && /proc/$$/fd/9 -ef /locks/gpu ]]; then
        echo "Nsight did not preserve both GPU lock descriptors" >&2
        exit 1
      fi
      exec 3>>/incident/request.jsonl; fd=$1; shift; exec -a "$1" "$fd" "${@:2}"
    ' \
    bash "$server_fd" "$@"
"""


class LaunchError(Exception):
    pass


class ServerBuild(NamedTuple):
    """A replacement server from the production build volume."""

    subpath: str
    revision: str
    sha256: str

    @property
    def server(self):
        return f"/build/{self.subpath}/apps/ninfer-serve"

    def boot_check(self):
        """Require the build's published revision receipt; BOOT then hashes the server itself."""
        receipt = shlex.quote(f"/build/{self.subpath}/source-revision")
        expected = shlex.quote(f"{self.revision} {self.sha256}")
        return (
            f'\nif [ "$(cat -- {receipt})" != {expected} ]; then\n'
            "  echo 'Server build override: source revision mismatch' >&2\n"
            "  exit 1\n"
            "fi"
        )


class Campaign(NamedTuple):
    root: Path
    cells: dict = CELLS
    override: ServerBuild | None = None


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
        docker("stop", "--time", "60", cid, timeout=DOCKER_STOP_TIMEOUT)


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

    route_profile, speculation_log = map(value, TELEMETRY_FLAGS)
    telemetry = Path(route_profile).parent.as_posix()
    helpers = tuple(value for flag, value in pairwise(argv) if flag == "--expert-helper-pci")
    if (
        not re.fullmatch(rf"/src/out/serve/deepseek-1214/{pack[1]}/{STAMP}", telemetry)
        or route_profile != f"{telemetry}/deepseek-expert-route-profile.json"
        or speculation_log != f"{telemetry}/deepseek-speculation.jsonl"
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


def resume_identity(pins, argv, cells, override=None):
    stable_argv = list(argv)
    for flag in TELEMETRY_FLAGS:
        i = stable_argv.index(flag) + 1
        stable_argv[i] = Path(stable_argv[i]).name
    worker = hashlib.sha256(WORKER.read_bytes()).hexdigest()
    key = [
        pins,
        ENGRAM_SHA,
        stable_argv,
        LAUNCH_TRACE_FLAGS,
        worker,
        (PORT, SESSION, cells, CAPTURE_SECONDS, START_TRACE_FLAGS),
    ]
    if override is not None:
        key.append(override)
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20]


def mount(src, dest, *, readonly=True):
    return ["--mount", f"type=bind,src={src},dst={dest}" + (",readonly" if readonly else "")]


def pending_cells(campaign):
    return {
        name: cell for name, cell in campaign.cells.items() if not (campaign.root / name).is_dir()
    }


def campaign_estimate(pending):
    return READY_TIMEOUT + sum(cell.timeout for cell in pending.values())


def campaign_timeout(pending):
    return min(CAMPAIGN_CAP, (3 * campaign_estimate(pending) + 1) // 2)


def create_argv(argv, telemetry, artifact_host, pins, attempt, until, pending, override=None):
    image, server_sha, pack_sha = pins
    build, subpath = BUILD, BUILD_SUBPATH
    boot = BOOT
    if override is not None:
        subpath = override.subpath
        build = f"/build/{subpath}"
        boot = override.boot_check() + boot
        argv = [override.server, *argv[1:]]
    boot = boot.replace("@TRACE_FLAGS@", shlex.join(LAUNCH_TRACE_FLAGS))
    return [
        "create",
        "--cidfile",
        str(attempt / "container-id"),
        "--init=false",
        "--stop-signal=SIGTERM",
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
        f"type=volume,src={BUILD_VOLUME},dst={build},volume-subpath={subpath},volume-nocopy,readonly",
        *mount(artifact_host, argv[1]),
        *mount(ENGRAM_HOST, ENGRAM),
        *mount(LOCKS[0], LOCK_MOUNTS[0]),
        *mount(LOCKS[1], LOCK_MOUNTS[1]),
        *mount(LIBS, "/src/out/nsyslibs"),
        *mount(WORKER, INSIDE_WORKER),
        *mount(attempt, "/incident", readonly=False),
        *mount(attempt / "telemetry", telemetry, readonly=False),
        image,
        "-ec",
        ENTRYPOINT,
        "sh",
        "/incident/console.log",
        *LOCK_MOUNTS,
        WATCHDOG,
        "" if until is None else str(until),
        str(campaign_timeout(pending)),
        "/incident/heartbeat",
        str(HEARTBEAT_MAX_AGE),
        boot,
        "sh",
        pack_sha,
        ENGRAM_SHA,
        server_sha,
        ENGRAM,
        SESSION,
        *argv,
    ]


def draft_length_summary(rows, fields, min_confident_rounds):
    """Report every cell by draft length, over rounds that replay existing graphs."""
    times = []
    shares = []
    for name, row in rows.items():
        for group in row["draft_lengths"]:
            label = f"| {name} | K{group['draft_length']} |"
            replayed = group["replayed_rounds"]
            count = f"{replayed} (low-confidence)" if replayed < min_confident_rounds else replayed
            prefix = f"{label} {count} | {group['graph_build_rounds']} |"
            if not replayed:
                times.append(f"{prefix} — | — | — |")
                continue
            total = " / ".join(f"{group[key]:.2f}" for key in ("mean_ms", "median_ms", "p95_ms"))
            times.append(
                f"{prefix} {total} | {group['median_before_target_ms']:.2f} | "
                f"{group['median_target_ms']:.2f} |"
            )
            values = [group["median_round_share_pct"].get(key) for key in fields]
            shares.append(
                f"{label} "
                + " | ".join("—" if value is None else f"{value:.2f}%" for value in values)
                + " |"
            )
    lines = [
        "",
        "## By draft length",
        "",
        "K is the number of drafted tokens per lane; K0 is plain decode. Rounds that build a CUDA",
        "graph (first use, or recapture after an eviction) are counted here but excluded from the",
        "times and shares below; the pooled tables above include them.",
        "",
        "| Cell | Draft | Replayed rounds | Graph-build rounds | Round ms (mean / p50 / p95) | Before target launch ms (p50) | Target launch to settled ms (p50) |",
        "|---|---|---:|---:|---:|---:|---:|",
        *times,
        "",
        "| Cell | Draft | " + " | ".join(fields.values()) + " |",
        "|---|---|" + "---:|" * len(fields),
        *shares,
    ]
    for name, row in rows.items():
        if count := row["ungraphed_forwards"]:
            lines.extend(
                ["", f"{name}: {count} forwards ran without a CUDA graph and are not reported."]
            )
    return lines


def server_metrics_summary(rows):
    """Report host-side Engram and helper times from the server's own counters."""

    def number(value):
        return "—" if value is None else f"{value:.3f}"

    def times(histogram, *keys):
        return " / ".join(number(histogram and histogram[key]) for key in keys)

    lines = [
        "",
        "## Host timings from the server's /metrics",
        "",
        "Counter changes from just before `nsys start` to just after `nsys stop`, divided by the",
        "decode rounds the server counted between them. The window is wider than the trace: decoding",
        "continues while Nsight starts, stops and exports. It includes rounds of every draft length",
        "and batch size, and graph builds. Gather time is host time, not proven GPU stall: the GPU can",
        "work during a gather. Compare it with the GPU idle in the pre-H2D window above. p95 is the",
        "upper bound of its histogram bucket.",
        "",
        "| Cell | Window s | Rounds | Rows per round (RAM hot / row cache / disk) | Disk KiB per round | Disk batches per round | Disk batch ms (mean / p95 ≤) | Gather ms per round (mean / p95 ≤) | Helper host join ms per round (mean / p95 ≤) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in rows.items():
        host = row["server_metrics"]
        if host["status"] != "measured":
            lines.append(f"| {name} | {host['status']} |" + " — |" * 7)
            continue
        rounds = host["decode_rounds"]
        sources = " / ".join(number(value) for value in host["rows_per_round"].values())
        disk_bytes, batch = host["disk_bytes_per_round"], host["disk_batch"]
        cells = (
            number(host["window_seconds"]),
            f"{rounds:.0f}",
            sources,
            number(None if disk_bytes is None else disk_bytes / 1024),
            number(batch and batch["observations"] / rounds),
            times(batch, "mean_ms", "p95_at_most_ms"),
            times(host["gather"], "ms_per_round", "p95_at_most_ms"),
            times(host["helper_host_join"], "ms_per_round", "p95_at_most_ms"),
        )
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def summary(campaign):
    root, cells, override = campaign
    min_confident_rounds = 30
    lines = [
        "# DeepSeek 1214 production Nsight",
        "",
        "Short and long synthetic SSE workload, 3.5 s CUDA graph-node captures.",
        "Complete full-batch decode rounds only; time is between settled stream sync returns.",
        *(
            []
            if override is None
            else [
                "",
                (
                    f"**Server build override:** `{override.server}`, source revision "
                    f"`{override.revision}`, SHA-256 `{override.sha256}`. It replaces the server in "
                    "the production manifest; every other server argument is from the manifest."
                ),
            ]
        ),
        "",
        "| Cell | Prompt tokens (min-max) | Prefix reuse (cached tokens, total) | Rounds | Round ms (mean / p50 / p95) |",
        "|---|---:|---:|---:|---:|",
    ]
    rows = {}
    for name in cells:
        receipt = root / name / "metrics.json"
        if not receipt.is_file():
            lines.append(f"| {name} | pending | — | — | — |")
            continue
        row = rows[name] = json.loads(receipt.read_text())
        times = " / ".join(f"{row[key]:.2f}" for key in ("mean_ms", "median_ms", "p95_ms"))
        prompts = row["prompt_tokens"]
        tokens = f"{min(prompts)}-{max(prompts)}"
        lines.append(f"| {name} | {tokens} | {row['cached_tokens']} | {row['rounds']} | {times} |")

    fields = {
        "engram_h2d": "Engram H2D",
        "engram_pre_h2d_window": "Pre-H2D window (host gather upper bound)",
        "engram_pre_h2d_gpu_idle": "GPU idle in pre-H2D window",
        "engram_compute": "Engram CUDA kernels",
        "helper_join": "R9700 acquire/join",
        "attention": "Attention/KV kernels",
        "moe_expert": "MoE/expert kernels",
        "sampling_dspark": "Sampling/DSpark",
        "gpu_idle": "GPU idle",
        "gpu_idle_before_target": "GPU idle before target launch",
        "grammar_masks_nvtx": "Grammar masks (NVTX)",
        "other_cuda": "Other CUDA kernels",
    }
    lines.extend(
        [
            "",
            "Median per-round wall-time shares. Each kernel is assigned to one category;",
            "different kernels can overlap in time. GPU idle excludes traced kernels, memcpy and memset.",
            "Pre-H2D idle is a subset of total idle, not proof of a disk stall.",
            f"Cells with fewer than {min_confident_rounds} settled decode rounds are low-confidence.",
            "Acquire/join is a primary CUDA kernel, not an AMD execution-time measurement.",
            "Host gather time and row sources are not in the trace; see the server /metrics section.",
            "",
            "| Phase | " + " | ".join(cells) + " |",
            "|---|" + "---:|" * len(cells),
        ]
    )
    counts = []
    for name in cells:
        if name not in rows:
            counts.append("—")
            continue
        count = rows[name]["rounds"]
        counts.append(f"{count} (low-confidence)" if count < min_confident_rounds else str(count))
    lines.append("| Settled decode rounds | " + " | ".join(counts) + " |")
    for key, label in fields.items():
        values = []
        for name in cells:
            row = rows.get(name)
            value = row["median_round_share_pct"].get(key) if row else None
            text = "—" if value is None else f"{value:.2f}%"
            if value is not None and row["attribution_rounds"][key] != row["rounds"]:
                text += f" ({row['attribution_rounds'][key]}/{row['rounds']})"
            values.append(text)
        lines.append(f"| {label} | " + " | ".join(values) + " |")
    lines.extend(draft_length_summary(rows, fields, min_confident_rounds))
    lines.extend(server_metrics_summary(rows))
    text = "\n".join(lines) + "\n"
    tmp = root / "summary.md.tmp"
    tmp.write_text(text)
    tmp.replace(root / "summary.md")
    return text


def publish_capture(campaign, stage, name):
    receipt = stage / "flushed"
    if not receipt.is_file():
        raise LaunchError(f"{name} did not flush a complete report: {stage}")
    cell = campaign.cells[name]
    try:
        usages = json.loads(receipt.read_text())
        if (
            not isinstance(usages, list)
            or len(usages) != cell.concurrency
            or any(not isinstance(usage, list) or len(usage) != 2 for usage in usages)
        ):
            raise ValueError("expected prompt and cached token counts from every stream")
        for usage in usages:
            validate_usage(cell, *usage)
        metrics = analyze(stage / "capture.sqlite", cell.concurrency)
        metrics["prompt_tokens"] = [prompt for prompt, _ in usages]
        metrics["cached_tokens"] = sum(cached for _, cached in usages)
        host = server_metrics_delta(stage / METRICS_BEFORE, stage / METRICS_AFTER)
        metrics["server_metrics"] = host
        if host["status"] == "measured":
            metrics["engram_disk_rows_per_round"] = host["rows_per_round"]["disk_read"]
        if campaign.override is not None:
            metrics["server_build_override"] = campaign.override._asdict()
    except (ValueError, sqlite3.DatabaseError) as exc:
        # Keep the trace for diagnosis without retrying analysis on the next invocation.
        receipt.rename(stage / "rejected")
        raise LaunchError(f"{name} trace rejected: {exc}") from exc
    (stage / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    final = campaign.root / name
    stage.rename(final)
    summary(campaign)
    print(f"Saved {name}: {final}", flush=True)


def resume_captures(campaign):
    for name in pending_cells(campaign):
        for marker in sorted(campaign.root.glob(f"attempt-*/{name}/flushed")):
            publish_capture(campaign, marker.parent, name)
            break


def wait_ready(cid):
    limit = time.monotonic() + READY_TIMEOUT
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


def stop_at_deadline(_signum, _frame):
    raise LaunchError("--until reached")


def interrupted(signum, _frame):
    raise LaunchError(f"interrupted by {signal.Signals(signum).name}")


def verify_gpu_idle(run):
    if run(
        "nvidia-smi", f"--id={GPU}", "--query-compute-apps=pid", "--format=csv,noheader,nounits"
    ):
        raise LaunchError("NVIDIA primary still has compute processes")
    helpers = json.loads(run("amd-smi", "process", "-g", *HELPERS, "--json"))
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
        # A failed log write must not prevent the client report.
        with suppress(OSError):
            print(error, file=sys.stderr, flush=True)
    # A killed client cannot receive status; its absence must not end cleanup.
    with suppress(OSError):
        os.write(sys.stdout.fileno(), (json.dumps(status) + "\n").encode())


def remove_and_verify(cid, deadline):
    def run(*argv, limit=15):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise LaunchError("cleanup deadline reached")
        return command(*argv, timeout=min(limit, remaining))

    removed = False
    while True:
        try:
            if not removed:
                try:
                    run("docker", "stop", "--time", "60", cid, limit=DOCKER_STOP_TIMEOUT)
                    run("docker", "rm", cid)
                except OPERATION_ERRORS:
                    # Force removal bypasses PID 1; the server still owns its lock FDs.
                    try:
                        run("docker", "rm", "-f", cid)
                    except OPERATION_ERRORS:
                        # A previous attempt may have removed the container. A failed
                        # query is not evidence of absence.
                        if run(
                            "docker",
                            "container",
                            "ls",
                            "--all",
                            "--no-trunc",
                            "--filter",
                            f"id={cid}",
                            "--format",
                            "{{.ID}}",
                        ):
                            raise
                removed = True
            verify_gpu_idle(run)
        except OPERATION_ERRORS as exc:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise LaunchError(
                    f"cleanup not verified: {exc}\n"
                    f"Cleanup: docker stop --time 60 {cid} && docker rm {cid}\n"
                    f"Last resort: docker rm -f {cid}"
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


def cleanup_guard(attempt, until, cleanup_grace):
    """Remove the recorded container even if the profiling client exits abruptly."""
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

    cid = None
    try:
        if running(PROD):
            raise LaunchError(f"{PROD} is running; no profile was started")
        check_legacy()
        launch = json.loads((attempt / "launch.json").read_text())
        manifest = Path(launch["production_manifest"])
        docker(*launch["create"], timeout=startup_timeout())
        cid = container_id(attempt)
        if cid is None:
            raise LaunchError("Docker did not record a full container ID; no start was attempted")
        if latest_manifest(manifest.parents[2]) != manifest:
            raise LaunchError("latest production manifest changed before profiling; rerun")
        docker("start", cid, timeout=startup_timeout())
    except OPERATION_ERRORS as exc:
        guard_report(startup_error=str(exc))
    else:
        guard_report(cid=cid)
        client_closed(None if until is None else max(0, until - time.time()))
    finally:
        # A create without a recorded ID cannot start a workload.
        try:
            if target := cid or container_id(attempt):
                remove_and_verify(target, time.monotonic() + cleanup_grace)
        except OPERATION_ERRORS as exc:
            guard_report(cleanup_error=str(exc))
        else:
            guard_report(cleanup_error=None)


def guard_failure(attempt):
    return LaunchError(f"cleanup guard exited unexpectedly; see {attempt / 'guard.log'}")


def refresh_heartbeat(path, guard, stop):
    while not stop.wait(HEARTBEAT_INTERVAL) and guard.poll() is None:
        path.touch()


def require_capture_window(until, name, cell, *, reserve=0):
    if until is not None and until - time.time() <= cell.timeout + reserve:
        raise LaunchError(f"not enough time before --until to finish {name}")


def run_attempt(campaign, argv, telemetry, artifact_host, pins, until, manifest):
    pending = pending_cells(campaign)
    require_capture_window(until, *next(iter(pending.items())))
    attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=campaign.root))
    print(f"Profiling logs: {attempt}", flush=True)
    (attempt / "telemetry").mkdir()
    create = create_argv(
        argv, telemetry, artifact_host, pins, attempt, until, pending, campaign.override
    )
    launch = {"create": create, "production_manifest": str(manifest)}
    if campaign.override is not None:
        launch["server_build_override"] = campaign.override._asdict()
    (attempt / "launch.json").write_text(json.dumps(launch, indent=2) + "\n")
    # /tmp may be empty after a reboot. Create missing files without replacing the
    # inodes other launchers bind. Only the container acquires these flocks.
    for path in LOCKS:
        with path.open("a"):
            pass
    heartbeat = attempt / "heartbeat"
    heartbeat.touch()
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
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            start_new_session=True,
        )
    stop = threading.Event()
    refresher = threading.Thread(
        target=refresh_heartbeat, args=(heartbeat, guard, stop), daemon=True
    )
    refresher.start()
    try:
        line = guard.stdout.readline()
        if not line:
            raise guard_failure(attempt)
        status = json.loads(line)
        if "startup_error" in status:
            raise LaunchError(status["startup_error"])
        cid = status["cid"]
        wait_ready(cid)
        for name, cell in pending.items():
            if guard.poll() is not None:
                raise guard_failure(attempt)
            require_capture_window(until, name, cell)
            stage = attempt / name
            stage.mkdir()
            log = stage / "capture.log"
            with log.open("w") as output:
                print(f"Capturing {name}", flush=True)
                result = subprocess.run(
                    [
                        "docker",
                        "exec",
                        cid,
                        "python3",
                        "-B",
                        INSIDE_WORKER,
                        "capture",
                        name,
                        f"/incident/{name}/capture",
                        *([] if campaign.override is None else ["override"]),
                    ],
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    timeout=cell.timeout,
                    check=False,
                )
            if result.returncode != 0:
                raise LaunchError(f"{name} capture failed ({result.returncode}); see {log}")
            publish_capture(campaign, stage, name)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, signal.SIG_IGN)
        stop.set()
        refresher.join()
        guard.stdin.close()
        result = None
        with guard.stdout:
            for line in guard.stdout:
                result = json.loads(line)
        if guard.wait() != 0 or result is None or "cleanup_error" not in result:
            failure = guard_failure(attempt)
            if target := container_id(attempt):
                try:
                    remove_and_verify(target, time.monotonic() + CLEANUP_GRACE)
                except OPERATION_ERRORS as exc:
                    raise LaunchError(f"{failure}\n{exc}") from exc
            raise failure
        if result["cleanup_error"] is not None:
            raise LaunchError(result["cleanup_error"])


def main():
    parser = argparse.ArgumentParser(
        prog="nsight-1214.sh",
        description="Profile the pinned production build in an isolated container. Resume completed short and long cells automatically.",
        epilog="The container holds both GPU locks for the profiled workload. Host cleanup retries by recorded container ID for up to four minutes.",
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
    parser.add_argument(
        "--server-build-override",
        nargs=3,
        metavar=("BUILD", "REVISION", "SHA256"),
        help=f"profile /build/BUILD/apps/ninfer-serve from the production build volume instead of the manifest's server, with every other server argument unchanged; also selects the drafting cells ({', '.join(OVERRIDE_CELLS)})",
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
    override = None
    if options.server_build_override is not None:
        override = ServerBuild(*options.server_build_override)
        if (
            not re.fullmatch(PACK_PATTERN, override.subpath)
            or override.subpath == BUILD_SUBPATH
            or not re.fullmatch(r"[0-9a-f]{40}", override.revision)
            or not re.fullmatch(SHA, override.sha256)
        ):
            parser.error(
                "--server-build-override requires another build's directory name, "
                "full source revision and server SHA-256"
            )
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
    if override is not None:
        pins = (pins[0], override.sha256, pins[2])
        print(
            f"Server build override: {override.server} (revision {override.revision}, "
            f"SHA-256 {override.sha256}) replaces {argv[0]}; other server arguments are unchanged"
        )
    docker("image", "inspect", "--format", "{{.Id}}", pins[0])
    docker("volume", "inspect", "--format", "{{.Name}}", BUILD_VOLUME)
    cells = CELLS if override is None else OVERRIDE_CELLS
    identity = resume_identity(pins, argv, cells, override)
    root = CHECKOUT / f"profiles/nsys/deepseek-1214-prod/{options.pack}/{identity}"
    campaign = Campaign(root, cells, override)
    pending = pending_cells(campaign)
    print(
        f"Production manifest: {manifest}\nOutput: {root}\nPending: {', '.join(pending) or 'none'}",
        flush=True,
    )
    if options.dry_run:
        if pending:
            require_capture_window(
                until,
                *next(iter(pending.items())),
                reserve=DOCKER_STOP_TIMEOUT if production else 0,
            )
            if production:
                production_cutover(argv, preview=True)
        if until is None:
            print(f"Campaign estimate: {campaign_estimate(pending)} seconds before margin")
            print(f"Container timeout: {campaign_timeout(pending)} seconds from startup")
        else:
            print(f"Capture cutoff: {time.strftime('%Y-%m-%d %H:%M %Z', time.localtime(until))}")
        print("Locks (in order):", *LOCKS)
        print(
            "Docker:",
            shlex.join(
                [
                    "docker",
                    *create_argv(
                        argv,
                        telemetry,
                        artifact_host,
                        pins,
                        root / "attempt-PLAN",
                        until,
                        pending,
                        override,
                    ),
                ]
            ),
        )
        print("Dry run: no container changes, GPU locks, hashing of model files, or output writes.")
        return

    os.umask(0o077)
    root.mkdir(parents=True, exist_ok=True)
    # Serialize resume/summary and authorized cutovers even when a caller is not using the GPUs.
    with (root / "campaign.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise LaunchError(f"profile already active: {root}") from exc
        resume_captures(campaign)
        if pending := pending_cells(campaign):
            for probe in ("nvidia-smi", "amd-smi"):
                if shutil.which(probe) is None:
                    raise LaunchError(f"missing {probe}; cannot verify GPU cleanup")
            if latest_manifest(INCIDENTS) != manifest:
                raise LaunchError("latest production manifest changed during preflight; rerun")
            # Production itself owns both locks, so any authorized stop precedes lock acquisition.
            if running(PROD):
                if not production or not options.stop_prod:
                    raise LaunchError(f"{PROD} started during preflight; nothing was stopped")
                require_capture_window(
                    until, *next(iter(pending.items())), reserve=DOCKER_STOP_TIMEOUT
                )
                production_cutover(argv, preview=False)
            run_attempt(campaign, argv, telemetry, artifact_host, pins, until, manifest)
        print(summary(campaign), end="")


if __name__ == "__main__":
    try:
        if len(sys.argv) == 5 and sys.argv[1] == "--cleanup-guard":
            cleanup_guard(
                Path(sys.argv[2]),
                float(sys.argv[3]) if sys.argv[3] else None,
                float(sys.argv[4]),
            )
        else:
            main()
    except OPERATION_ERRORS as exc:
        raise SystemExit(f"ERROR: {exc}") from None
