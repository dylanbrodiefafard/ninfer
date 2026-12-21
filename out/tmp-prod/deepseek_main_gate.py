#!/usr/bin/env python3
"""Run the bounded, isolated DeepSeek main qualification campaign on 03u4n."""

import argparse
import fcntl
import hashlib
import http.client
import json
import math
import os
import signal
import subprocess
import tempfile
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import groupby, pairwise
from pathlib import Path

from deepseek_main_lineage import LEGACY_INCIDENT, LEGACY_SHA
from deepseek_main_lineage import verify as verify_lineage
from engram_ab_worker import atomic_json, connection, get

CHECKOUT = Path("/ssdpool2nvme/local_llm/ninfer-dylan")
ROOT = CHECKOUT / "out/tmp-prod/deepseek-main-gate"
INCIDENTS = Path("/home/battlefront/ai/deepseek-1214-calib/private/prod-incidents")
PACK = "max-1214-protected-03u4n"
MANIFEST = INCIDENTS / LEGACY_INCIDENT
BUILDER = "ninfer-builder-dylan"
VOLUME = "ninfer-dylan-varwidth-build"
BASE, MAIN = map(Path, ("/build/deepseek-1214-max-c2", "/build/deepseek-main"))
SERVER = "apps/ninfer-serve"
PROD = "ninfer-serve-1214-prod"
LEGACY = "ninfer-builder-dual-gpu"
NAME = "ninfer-deepseek-main-gate"
GPU = "GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810"
HELPERS = ("0000:03:00.0", "0000:16:00.0")
LOCKS = (Path("/tmp/ninfer-gpu-queue.lock"), CHECKOUT.parent / ".ninfer-coordination/gpu.lock")
FDS = (8, 9)
CAP_SECONDS = 72 * 60
ENGINE_SECONDS = 36 * 60
MIN_AVAILABLE_KIB = 30 * 1024 * 1024
WIDTHS = (1, 2, 4, 6, 12, 16)
WINDOW_FIRST = 32
WINDOW_LAST = 192
C16_CAPACITY = "2970000"
PANELS = ("code", "prose")
ARMS = ("production", "main")
CELLS = [
    (panel, c, ARMS[:: 1 if slot == 0 else -1])
    for index, c in enumerate(WIDTHS)
    for slot, panel in enumerate(PANELS[:: 1 if index % 2 == 0 else -1])
]
C16_MODES = ("k0", "k5", "adaptive")
ENGINE_CASES = {
    "profile-tiers": ["--expert-profiles", "--prefill-mode", "replay"],
    "engine-replay": ["--prefill-mode", "replay"],
}
READ_TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a workspace source file without modifying it.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}
# The gate's host client does not own the GPU locks. The workload inherits both locked FDs, so
# detaching or losing the Docker client cannot expose an in-flight GPU round to another job.
ENTRY = """
exec 8</locks/queue 9</locks/gpu
flock -n -E 75 8
flock -n -E 75 9
exec timeout --foreground --kill-after=20s "$1" python3 -B /gate/deepseek_main_gate.py --worker
"""


def run(*args, timeout=30):
    return subprocess.check_output(args, text=True, timeout=timeout).strip()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_memory():
    line = next(
        s for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemAvailable:")
    )
    if int(line.split()[1]) < MIN_AVAILABLE_KIB:
        raise RuntimeError("host MemAvailable is below 30 GiB")


def running(name):
    return bool(run("docker", "ps", "-q", "--filter", f"name=^/{name}$"))


def check_production():
    if running(PROD) or (
        running(LEGACY)
        and "ninfer-serve" in run("docker", "top", LEGACY, "-eo", "comm").splitlines()
    ):
        raise RuntimeError("production is up; stop it manually before starting this gate")


def plan():
    checks = json.loads(MANIFEST.read_text())
    if (checks["pack"], checks["server_sha256"], checks["build_volume"]) != (
        PACK,
        LEGACY_SHA,
        VOLUME,
    ):
        raise RuntimeError("unexpected production manifest")
    argv = checks["server_argv"]
    if argv[:2] != [str(BASE / SERVER), checks["artifact_path"]]:
        raise RuntimeError("unexpected production command")
    for flag, value in {
        "--kv-capacity": C16_CAPACITY,
        "--max-concurrency": "16",
        "--max-context": "262144",
    }.items():
        if argv[argv.index(flag) + 1] != value:
            raise RuntimeError(f"unexpected production {flag}; C16 requires the production budget")
    revision, release_sha = run(
        "docker", "exec", BUILDER, "cat", str(MAIN / "source-revision")
    ).split()
    revision = verify_lineage(str(CHECKOUT), INCIDENTS, revision, False)
    if release_sha != run("docker", "exec", BUILDER, "sha256sum", str(MAIN / SERVER)).split()[0]:
        raise RuntimeError("main server SHA-256 differs from its build identity")
    if run("docker", "image", "inspect", "-f", "{{.Id}}", checks["image_id"]) != checks["image_id"]:
        raise RuntimeError("production image unavailable")
    return {
        "version": 1,
        "source_revision": revision,
        "production_sha256": LEGACY_SHA,
        "release_sha256": release_sha,
        "artifact_sha256": checks["artifact_sha256"],
        "engram_sha256": checks["engram_sha256"],
        "image": checks["image_id"],
        "argv": argv,
        "engram": checks["engram_path"],
        "launcher_sha256": digest(__file__),
    }


def launch_argv(config):
    def bind(host, inside, mode=",readonly"):
        return ["--mount", f"type=bind,src={host},dst={inside}{mode}"]

    artifact = config["argv"][1]
    engram = config["engram"]
    argv = [
        "docker",
        "run",
        "--rm",
        "--init",
        "--name",
        NAME,
        "--network",
        "none",
        "--pull=never",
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
    ]
    for path in (BASE, MAIN):
        argv += [
            "--mount",
            f"type=volume,src={VOLUME},dst={path},volume-subpath={path.name},volume-nocopy,readonly",
        ]
    return [
        *argv,
        *bind(CHECKOUT / artifact[1:], artifact),
        *bind("/home/battlefront" + engram, engram),
        *bind(LOCKS[0], "/locks/queue"),
        *bind(LOCKS[1], "/locks/gpu"),
        *bind(Path(__file__).resolve().parent, "/gate"),
        *bind(ROOT, "/ab", ""),
        config["image"],
        "-ec",
        ENTRY,
        "sh",
        str(CAP_SECONDS),
    ]


def locks_free():
    # The probe is advisory; the container must acquire both locks again. Never replace lock files.
    with LOCKS[0].open("rb") as queue, LOCKS[1].open("rb") as gpu:
        try:
            for stream in (queue, gpu):
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True


def host(dry_run):
    if not dry_run:
        check_production()
    check_memory()
    config = plan()
    argv = launch_argv(config)
    if dry_run:
        print(
            json.dumps(
                {
                    "plan": config,
                    "engine": ENGINE_CASES,
                    "c16_graph_gate": C16_MODES,
                    "cells": CELLS,
                    "docker": argv,
                },
                indent=2,
            )
        )
        return
    os.umask(0o077)
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "campaign.lock").open("a") as campaign:
        fcntl.flock(campaign, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = ROOT / "plan.json"
        if path.exists() and json.loads(path.read_text()) != config:
            raise RuntimeError(
                "saved campaign has different inputs; archive it before starting another"
            )
        if not path.exists():
            atomic_json(path, config)
        if (ROOT / "complete.json").exists():
            print(ROOT / "complete.json")
            return
        while True:
            check_production()
            check_memory()
            if not locks_free():
                time.sleep(5)
                continue
            check_production()
            code = subprocess.run(argv, check=False).returncode
            if code == 75:
                time.sleep(5)
                continue
            if code != 0 or not (ROOT / "complete.json").is_file():
                raise RuntimeError(
                    f"gate stopped ({code}); see {ROOT}. Rerun to resume unfinished cells"
                )
            print(ROOT / "complete.json")
            return


def request_body(panel, c, row, *, warm=False):
    seed = 3511 + 113 * c + 17 * row + (13 if warm else 0) + (1 if panel == "code" else 2)
    if panel == "smoke":
        return {
            "model": "deepseek",
            "messages": [{"role": "user", "content": "Reply with one short sentence about rain."}],
            "thinking": {"type": "disabled"},
            "seed": seed,
            "max_tokens": 48,
            "stream": False,
        }
    if panel == "code":
        messages = [
            {
                "role": "system",
                "content": "You are a coding agent. Think through data ownership and realistic regression tests before any edit.",
            },
            {
                "role": "user",
                "content": "Investigate flaky incremental rebuilds after moving a source file. Start by reading graph.py.",
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_graph",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path":"graph.py"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_graph",
                "content": (
                    "def dirty(node, seen):\n    if node.path in seen: return False\n"
                    "    seen.add(node.path)\n    return node.changed or any(dirty(d, seen) for d in node.inputs)\n"
                    "\ndef move(graph, old, new):\n    graph[new] = graph.pop(old)\n"
                ),
            },
            {
                "role": "user",
                "content": f"Case {seed}: produce a thorough code review, patch plan, pseudocode and a full regression matrix. Walk through stale edges, rename aliases, and warm vs cold builds with examples; use the supplied file before asking for anything else.",
            },
        ]
    else:
        messages = [
            {
                "role": "user",
                "content": f"Case {seed}: Write a long textbook chapter on how municipal water systems balance reliability, conservation and growth. Include separate detailed worked examples for each subsystem and at least 2,500 words.",
            }
        ]
    body = {
        "model": "deepseek",
        "messages": messages,
        "seed": seed,
        "max_tokens": 64 if warm else 512,
        "stream": True,
        "stream_options": {"include_usage": True},
        "logprobs": True,
        "ninfer": {"cache_write": False},
    }
    if panel == "code":
        body["tools"] = [READ_TOOL]
    return body


def request(body, gate, deadline):
    with connection("/v1/chat/completions", deadline) as conn:
        gate.wait(timeout=max(0, min(10, deadline - time.monotonic())))
        conn.request(
            "POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"}
        )
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {response.read(2048)!r}")
            if not body["stream"]:
                message = json.load(response)["choices"][0]["message"]
                if message.get("reasoning_content") or not message.get("content", "").strip():
                    raise RuntimeError("thinking-off smoke emitted reasoning or no answer")
                return message["content"]
            arrivals = []
            usage = finish = None
            while line := response.readline():
                if line.rstrip() == b"data: [DONE]":
                    break
                if not line.startswith(b"data: "):
                    continue
                now = time.monotonic()
                event = json.loads(line[6:])
                if "error" in event:
                    raise RuntimeError(f"stream error: {event['error']}")
                usage = event.get("usage") or usage
                for choice in event["choices"]:
                    finish = choice.get("finish_reason") or finish
                    logs = choice.get("logprobs") or {}
                    n = len(logs.get("content") or []) + len(logs.get("reasoning_content") or [])
                    arrivals.extend([now] * min(n, WINDOW_LAST - len(arrivals)))
            else:
                raise RuntimeError("missing [DONE]")
            if not usage or finish not in ("length", "stop", "tool_calls"):
                raise RuntimeError(f"unusable completion: {finish}, {usage}")
            return {"tokens": usage["completion_tokens"], "finish": finish, "arrivals": arrivals}


def wave(panel, c, deadline, *, warm=False):
    gate = threading.Barrier(c)
    with ThreadPoolExecutor(c) as pool:
        tasks = [
            pool.submit(request, request_body(panel, c, row, warm=warm), gate, deadline)
            for row in range(c)
        ]
        return [task.result() for task in tasks]


def records(path, offset, c, deadline):
    while time.monotonic() < deadline:
        with path.open("rb") as stream:
            stream.seek(offset)
            data = stream.read()
        end = data.rfind(b"\n") + 1
        result = [json.loads(line) for line in data[:end].splitlines()]
        if any(row["type"] == "drops" and row["count"] for row in result):
            raise RuntimeError("speculation telemetry dropped records")
        done = [row for row in result if row["type"] == "request"]
        if len(done) == c and all(row["outcome"] == 0 for row in done):
            return offset + end, result
        if len(done) >= c:
            raise RuntimeError("unexpected completion in telemetry")
        time.sleep(0.05)
    raise RuntimeError("speculation telemetry did not finish flushing")


def client_metrics(results):
    # Use the same number of emitted tokens per lane and the same client-clock rule in both
    # arms. Co-emitted tokens share one arrival time. Neither timestamps nor token counts come
    # from the speculation log; first and last are one-based output token ranks.
    windows = [result["arrivals"][WINDOW_FIRST - 1 : WINDOW_LAST] for result in results]
    if not windows or any(len(times) != WINDOW_LAST - WINDOW_FIRST + 1 for times in windows):
        raise RuntimeError("a stream ended before the matched decode window")
    seconds = max(times[-1] for times in windows) - min(times[0] for times in windows)
    if seconds <= 0:
        raise RuntimeError("empty client decode interval")
    gaps = sorted(1000 * (b - a) for times in windows for a, b in pairwise(times))
    return {
        "decode_tok_s": len(gaps) / seconds,
        "client_decode_s": seconds,
        "matched_tokens": len(gaps),
        "p95_itg_ms": gaps[math.ceil(0.95 * len(gaps)) - 1],
        "completion_tokens": [result["tokens"] for result in results],
        "finishes": dict(Counter(result["finish"] for result in results)),
    }


def forward_ms(row, arm):
    # max-c2 logs before settlement. Main logs the forward and settlement together.
    if ("settlement_ms" in row) != (arm == "main"):
        raise RuntimeError(f"unexpected {arm} timing format")
    settlement = row.get("settlement_ms", 0)
    milliseconds = row["replay_ms"] - settlement
    if not math.isfinite(milliseconds) or milliseconds <= 0 or settlement < 0:
        raise RuntimeError("nonpositive or nonfinite forward interval")
    return milliseconds


def interior_rounds(rows, results, c):
    done = {r["id"]: r["output_tokens"] for r in rows if r["type"] == "request"}
    if len(done) != c or sorted(done.values()) != sorted(r["tokens"] for r in results):
        raise RuntimeError("stream token totals disagree with speculation telemetry")
    lanes = defaultdict(list)
    for row in rows:
        if row["type"] == "round":
            lanes[row["batch"]].append(row)
    # Prefill emits the first token. Compare full compact rounds entirely inside the same
    # logical progress window. Check the terminal totals rather than assuming no lost records.
    progress = dict.fromkeys(done, 1)
    for row in rows:
        if row["type"] != "timing":
            continue
        batch = lanes.pop(row["batch"])
        if (
            len(batch) != row["c"]
            or len({r["id"] for r in batch}) != row["c"]
            or any(r["id"] not in done or r["k"] != row["k"] for r in batch)
        ):
            raise RuntimeError("inconsistent speculation batch")
        inside = all(
            WINDOW_FIRST <= progress[r["id"]] < progress[r["id"]] + r["published"] <= WINDOW_LAST
            for r in batch
        )
        for r in batch:
            progress[r["id"]] += r["published"]
        if row["c"] == c and inside:
            yield row, batch
    if lanes or progress != done:
        raise RuntimeError(f"incomplete C{c} round telemetry")


def round_metrics(rows, results, c, arm):
    measured, mix = [], Counter()
    accepted = drafted = 0
    for row, batch in interior_rounds(rows, results, c):
        mix[row["k"]] += 1
        if row["valid"]:
            measured.append((forward_ms(row, arm), sum(r["published"] for r in batch)))
            accepted += sum(r["accepted"] for r in batch)
            drafted += sum(r["extent"] for r in batch)
    if len(measured) < 8:
        raise RuntimeError(f"insufficient matched-window C{c} timing rounds")
    ms, tokens = map(sum, zip(*measured, strict=True))
    return {
        "round_forward_ms": ms / len(measured),
        "tokens_per_round": tokens / len(measured),
        "rounds": len(measured),
        "arm_rounds": dict(mix),
        "draft_accepted": accepted,
        "drafted": drafted,
    }


def remaining(deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("gate deadline reached")
    return left


@contextmanager
def workload(argv, log, **kwargs):
    with log.open("w") as stream:
        process = subprocess.Popen(
            argv,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            pass_fds=FDS,
            **kwargs,
        )
        try:
            yield process
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
                    raise RuntimeError(f"workload required forced cleanup: {log}") from None


def engine_tests(root, output, config, deadline):
    env = os.environ | {
        "NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS": config["argv"][1],
        "NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM": config["engram"],
        "NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI": HELPERS[0],
        "NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI": HELPERS[1],
    }
    for name, options in ENGINE_CASES.items():
        receipt = root / f"engine-{name}.json"
        if receipt.exists():
            continue
        check_memory()
        log = output / f"engine-{name}.log"
        print(f"Engine test {name}: {log}", flush=True)
        with workload(
            [str(MAIN / "tests/ninfer_deepseek_v4_1_flash_engine_real_test"), *options],
            log,
            env=env,
        ) as test:
            if test.wait(timeout=remaining(deadline)) != 0:
                raise RuntimeError(f"Engine test failed ({test.returncode}): {log}")
        atomic_json(receipt, {"status": "pass", "log": str(log.relative_to(root))})


def ready(server, deadline):
    while remaining(deadline) > 0:
        if server.poll() is not None:
            raise RuntimeError(f"server exited at startup: {server.returncode}")
        try:
            get("/health", min(deadline, time.monotonic() + 2))
        except (OSError, RuntimeError, http.client.HTTPException):
            time.sleep(0.5)
        else:
            return


@contextmanager
def panel_server(output, config, arm, deadline, mode="adaptive"):
    check_memory()
    output.mkdir()
    log = output / "speculation.jsonl"
    argv = list(config["argv"])
    if arm == "main":
        argv[0] = str(MAIN / SERVER)
    env = os.environ.copy()
    env.pop("NINFER_DEEPSEEK_FIXED_K0", None)
    if mode != "adaptive":
        argv.remove("--adaptive-draft")
        if mode == "k0":
            env["NINFER_DEEPSEEK_FIXED_K0"] = "1"
        else:
            argv.extend(("--draft-tokens", "5"))
    for key, value in {
        "--host": "127.0.0.1",
        "--speculation-log": str(log),
        "--expert-route-profile": str(output / "routes.json"),
        "--request-log-jsonl": str(output / "requests.jsonl"),
    }.items():
        argv[argv.index(key) + 1] = value
    print(f"Starting {arm} ({mode}): {output}", flush=True)
    started = time.monotonic()
    with workload(["nice", "-n", "-10", *argv], output / "server.log", env=env) as server:
        ready(server, min(deadline, started + 5 * 60))
        startup_s = time.monotonic() - started
        # The startup route snapshot witnesses the actual placement, not just the prior.
        (snapshot,) = output.glob("routes.json.*/routes-000000-*.json")
        placement = json.loads(snapshot.read_text())
        if (
            placement["rounds"] != 0
            or placement["checkpoint"] != "1214"
            or placement["expert_profile"] != "decomp"
        ):
            raise RuntimeError(f"unexpected startup route snapshot: {snapshot}")
        # Wait for the built-in warmup completion to reach the asynchronous log writer.
        offset, _ = records(log, 0, 1, min(deadline, time.monotonic() + 10))
        yield log, offset, placement["static_placement_digest"], startup_s
        if server.poll() is not None:
            raise RuntimeError(f"{arm} server exited during its visit: {server.returncode}")
    console = (output / "server.log").read_text().lower()
    if any(
        text in console
        for text in ("out of memory", "allocation failed", "memory allocation error")
    ):
        raise RuntimeError(f"allocation failure in {arm} ({mode}): {output / 'server.log'}")


def require_placement(expected, actual, context):
    if not isinstance(expected, str) or not expected or expected != actual:
        raise RuntimeError(
            f"{context}: owner/mirror placement differs ({expected!r} vs {actual!r})"
        )


def run_panel(root, output, config, arm, cells, deadline, *, smoke_due):
    todo = [(panel, c) for panel, c in cells if not cell_path(root, panel, c, arm).exists()]
    smoke = root / "thinking-off.json"
    smoke_due = smoke_due and not smoke.is_file()
    if not todo and not smoke_due:
        return
    with panel_server(output, config, arm, deadline) as (log, initial_offset, placement, startup_s):
        offset = initial_offset
        for panel, c in todo:
            counterpart = cell_path(root, panel, c, "production" if arm == "main" else "main")
            if counterpart.is_file():
                require_placement(
                    json.loads(counterpart.read_text())["placement_digest"],
                    placement,
                    f"{panel} C{c}",
                )
            check_memory()
            print(f"{arm} {panel} C{c}", flush=True)
            warm_deadline = min(deadline, time.monotonic() + 60)
            wave(panel, c, warm_deadline, warm=True)
            offset, _ = records(log, offset, c, warm_deadline)
            cell_deadline = min(deadline, time.monotonic() + 120)
            results = wave(panel, c, cell_deadline)
            values = client_metrics(results)
            offset, rows = records(log, offset, c, cell_deadline)
            values.update(round_metrics(rows, results, c, arm))
            atomic_json(
                cell_path(root, panel, c, arm),
                values
                | {
                    "log": str(log.relative_to(root)),
                    "placement_digest": placement,
                    "startup_s": startup_s,
                },
            )
        if smoke_due:
            content = wave("smoke", 1, min(deadline, time.monotonic() + 30))[0]
            atomic_json(smoke, {"status": "pass", "content": content})


def graph_witness(mode, warmup, waves):
    expected = {"k0": {0}, "k5": {5}}.get(mode)
    cold_captures = sum(
        row["graph_preparations"]
        for row in warmup
        if row["type"] == "timing" and row["c"] == 16 and (expected is None or row["k"] in expected)
    )
    seen, preparations = set(), Counter()
    summaries = []
    for rows in waves:
        hits, mix = 0, Counter()
        for row in rows:
            if row["type"] != "timing" or row["c"] != 16:
                continue
            arm = row["k"]
            captures = row["graph_preparations"]
            mix[arm] += 1
            if captures:
                preparations[arm] += captures
                if arm in seen:
                    raise RuntimeError(f"C16 {mode} recaptured the K{arm} graph during warm decode")
            else:
                hits += 1
            seen.add(arm)
        if hits < 12:
            raise RuntimeError(f"C16 {mode} did not sustain warm full-width replay")
        summaries.append({"arm_rounds": dict(mix), "replayed_rounds": hits})
    if (expected is not None and seen != expected) or (
        mode == "adaptive" and (len(seen) < 2 or max(seen) == 0)
    ):
        raise RuntimeError(f"C16 {mode} did not exercise the required arms: {sorted(seen)}")
    if cold_captures + sum(preparations.values()) == 0:
        raise RuntimeError(f"C16 {mode} did not witness a full-width graph capture")
    return {
        "waves": summaries,
        "warmup_captures": cold_captures,
        "first_use_captures": dict(preparations),
    }


def c16_gate(root, output, config, deadline):
    previous = None
    for mode in C16_MODES:
        receipt = root / f"c16-{mode}.json"
        if not receipt.is_file():
            waves = []
            with panel_server(output / f"c16-{mode}", config, "main", deadline, mode) as (
                log,
                initial_offset,
                placement,
                startup_s,
            ):
                offset = initial_offset
                if previous is not None:
                    require_placement(previous, placement, f"C16 {mode}")
                warm_deadline = min(deadline, time.monotonic() + 90)
                wave("prose", 16, warm_deadline, warm=True)
                offset, warmup = records(log, offset, 16, warm_deadline)
                for _ in range(2 if mode == "adaptive" else 1):
                    cell_deadline = min(deadline, time.monotonic() + 180)
                    results = wave("prose", 16, cell_deadline)
                    client_metrics(results)
                    offset, rows = records(log, offset, 16, cell_deadline)
                    waves.append([row for row, _ in interior_rounds(rows, results, 16)])
                witness = graph_witness(mode, warmup, waves)
            atomic_json(
                receipt,
                witness
                | {
                    "placement_digest": placement,
                    "startup_s": startup_s,
                    "log": str(log.relative_to(root)),
                },
            )
        value = json.loads(receipt.read_text())["placement_digest"]
        if previous is not None:
            require_placement(previous, value, f"C16 {mode}")
        previous = value
    return previous


def cell_path(root, panel, c, arm):
    return root / "cells" / f"{panel}-c{c}-{arm}.json"


def worker():
    started = time.monotonic()
    deadline = started + CAP_SECONDS - 30
    root = Path("/ab")
    os.umask(0o022)
    for fd, lock in zip(FDS, ("queue", "gpu"), strict=True):
        if not os.path.samestat(os.fstat(fd), Path(f"/locks/{lock}").stat()):
            raise RuntimeError(f"GPU lock FD {fd} not inherited")
    check_memory()
    config = json.loads((root / "plan.json").read_text())
    if config["launcher_sha256"] != digest(__file__):
        raise RuntimeError("campaign launcher changed")
    if (MAIN / "source-revision").read_text().split() != [
        config["source_revision"],
        config["release_sha256"],
    ]:
        raise RuntimeError("main build identity changed")
    for path, key in (
        (BASE / SERVER, "production_sha256"),
        (MAIN / SERVER, "release_sha256"),
        (config["argv"][1], "artifact_sha256"),
        (config["engram"], "engram_sha256"),
    ):
        print(f"Verifying {path}", flush=True)
        if digest(path) != config[key]:
            raise RuntimeError(f"SHA-256 mismatch: {path}")
    output = Path(tempfile.mkdtemp(prefix="attempt-", dir=root))
    output.chmod(0o755)
    engine_tests(root, output, config, min(deadline, time.monotonic() + ENGINE_SECONDS))
    c16_placement = c16_gate(root, output, config, deadline)
    # Execute each pair AB or BA before the next one; adjacent visits to the same arm
    # share one server startup. The last main visit also runs the thinking-off smoke.
    visits = [(arm, panel, c) for panel, c, order in CELLS for arm in order]
    sessions = [
        (arm, [(p, c) for _, p, c in group]) for arm, group in groupby(visits, key=lambda v: v[0])
    ]
    last_main = max(i for i, (arm, _) in enumerate(sessions) if arm == "main")
    for i, (arm, cells) in enumerate(sessions):
        run_panel(
            root,
            output / f"visit-{i}-{arm}",
            config,
            arm,
            cells,
            deadline,
            smoke_due=i == last_main,
        )
    report = []
    for panel, c, order in CELLS:
        values = {arm: json.loads(cell_path(root, panel, c, arm).read_text()) for arm in order}
        gain = 100 * (values["main"]["decode_tok_s"] / values["production"]["decode_tok_s"] - 1)
        require_placement(
            values["production"]["placement_digest"],
            values["main"]["placement_digest"],
            f"{panel} C{c}",
        )
        if c == 16:
            require_placement(
                c16_placement, values["main"]["placement_digest"], f"{panel} C16 against graph gate"
            )
        report.append(
            {
                "panel": panel,
                "c": c,
                "order": order,
                "decode_delta_pct": gain,
                "same_placement": True,
                **values,
            }
        )
        print(f"{panel:5} C{c:2} {gain:+.1f}% decode; {values}", flush=True)
    atomic_json(
        root / "complete.json",
        config | {"status": "complete", "cells": report, "c16_placement_digest": c16_placement},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:

        def stop(signum, _frame):
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, stop)
        worker()
    else:
        try:
            host(args.dry_run)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            parser.exit(1, f"DeepSeek gate: {error}\n")


if __name__ == "__main__":
    main()
