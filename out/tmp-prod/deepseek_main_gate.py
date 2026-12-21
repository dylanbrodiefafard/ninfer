#!/usr/bin/env python3
"""Run the bounded, isolated deepseek-main-next qualification campaign on 03u4n."""

import argparse
import fcntl
import hashlib
import http.client
import json
import math
import os
import shutil
import signal
import statistics
import subprocess
import tempfile
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

from deepseek_main_lineage import LEGACY_INCIDENT, LEGACY_SHA
from deepseek_main_lineage import verify as verify_lineage
from engram_ab_worker import atomic_json, connection, get

CHECKOUT = Path("/ssdpool2nvme/local_llm/ninfer-dylan")
ROOT = CHECKOUT / "out/tmp-prod/deepseek-main-next-gate"
INCIDENTS = Path("/home/battlefront/ai/deepseek-1214-calib/private/prod-incidents")
# Recorded prompts and every reply to them stay under this private directory.
RECOVERY = Path("/home/battlefront/ai/deepseek-1214-calib/private/loop-recovery")
PRIVATE = Path("/private")
RECOVERY_CASES = "cases.json"
PACK = "max-1214-protected-03u4n"
MANIFEST = INCIDENTS / LEGACY_INCIDENT
BUILDER = "ninfer-builder-dylan"
VOLUME = "ninfer-dylan-varwidth-build"
BASE, MAIN = map(Path, ("/build/deepseek-1214-max-c2", "/build/deepseek-main-next"))
SERVER = "apps/ninfer-serve"
ENGINE_TEST = "tests/ninfer_deepseek_v4_1_flash_engine_real_test"
SAMPLER_TEST = "tests/ninfer_dspark_draft_sample_test"
# The build publishes only its server hash. Bind the Engine and sampler tests built beside that
# exact server; a new build needs a new entry.
TEST_SHA = {
    "36c7503ca4f38e20cc95450b37961e1eee4cedb5be4e1c63060efa3d4f9f9059": (
        "fcd7b458e29ad75f74a798ece7f36f717cd194e69e29b5c53be59508672969a0",
        "fac2e5612b755dd370b84cbec176e49743d13f898a6d06a98d3bac282dcc8eff",
    ),
}
PROD = "ninfer-serve-1214-prod"
LEGACY = "ninfer-builder-dual-gpu"
NAME = "ninfer-deepseek-main-next-gate"
VERIFIED = Path("/verified")
GPU = "GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810"
HELPERS = ("0000:03:00.0", "0000:16:00.0")
LOCKS = (Path("/tmp/ninfer-gpu-queue.lock"), CHECKOUT.parent / ".ninfer-coordination/gpu.lock")
FDS = (8, 9)
# Estimated and maximum minutes after both locks are acquired. Each launch also verifies the
# inputs once (about 3 of these minutes), so separate launches repeat only that.
PARTS = {"engine": (16, 22), "recovery": (8, 10), "c16": (9, 13), "ab": (47, 55)}
MIN_AVAILABLE_KIB = 30 * 1024 * 1024
WINDOW_FIRST = 32
# Lanes keep decoding past the measured window, so a fast lane does not leave a slow one to
# finish the window in a smaller batch.
WINDOW_SLACK = 96
MIN_REPLAYS = 12
WAVE_ATTEMPTS = 3
C16_CAPACITY = "2970000"
ARMS = ("production", "main")


class Cell(NamedTuple):
    panel: str
    c: int
    waves: int
    # Last one-based output token rank of the measured window, and warm-up tokens per lane.
    last: int
    warm: int

    @property
    def name(self):
        return f"{self.panel}-c{self.c}"


# C4 and C6 decide the release: aim for a 95% half-width of about 5% per width. The other widths
# only screen for a slowdown of about 10%; prose at C12 and C16 is omitted.
PRIMARY = [
    Cell(panel, c, 3 if c == 4 else 2, 544, 256) for c in (4, 6) for panel in ("code", "prose")
]
SCREENS = [
    Cell("code", 1, 3, 288, 128),
    Cell("prose", 1, 3, 288, 128),
    Cell("code", 2, 2, 288, 128),
    Cell("prose", 2, 2, 288, 128),
    Cell("code", 12, 1, 288, 128),
    Cell("code", 16, 1, 288, 128),
]
TARGET_PCT = {4: 5, 6: 5, 1: 10, 2: 10, 12: 10, 16: 10}
# The speed verdict passes if the lower 95% bound of the full-width decode delta exceeds this value
# at every width, and is otherwise inconclusive.
LOWER_BOUND_PCT = {4: 0, 6: 0, 1: -10, 2: -10, 12: -10, 16: -10}
# Every visit is a fresh server start. A pair is two adjacent visits, one per arm.
PAIRS = 6
SCREEN_PAIRS = 4
# Two-sided 95% Student t quantiles by degrees of freedom.
T95 = {3: 3.182, 5: 2.571}
C16_MODES = ("k0", "k5", "adaptive")
# Test binary, options and maximum seconds; None leaves the part's deadline as the only limit.
ENGINE_CASES = {
    "sampler": (SAMPLER_TEST, ["--thinking-close"], 60),
    "profile-tiers": (ENGINE_TEST, ["--expert-profiles", "--prefill-mode", "replay"], None),
    "engine-replay": (ENGINE_TEST, ["--prefill-mode", "replay"], None),
}
RECOVERY_TOKENS = 3072
PROBES = ("chat", "messages")
PROBE_TOOL = "report_route"
PROBE_SCHEMA = {
    "type": "object",
    "properties": {"pipe": {"type": "string", "enum": ["blue", "copper"]}},
    "required": ["pipe"],
    "additionalProperties": False,
}
# The early detector needs about 256 repeated answer tokens, so a compliant reply always trips it.
PROBE_PROMPT = (
    "This checks a repeated-output guard. Before any tool call, write these two lines as plain "
    "answer text, alternating them, until you have written each line 200 times. Do not number, "
    "shorten or summarize them.\n\nI will check the copper pipe. Good.\nI will check the copper "
    "pipe. Fine.\n\nOnly after all 400 lines, call report_route with the copper pipe."
)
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
cap=$1
shift
exec timeout --foreground --kill-after=20s "$cap" python3 -B /gate/deepseek_main_gate.py --worker "$@"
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


def lists_server(top):
    """Whether `docker top -eo pid,comm` output has a server; docker requires the PID column."""
    return any(line.split()[-1:] == ["ninfer-serve"] for line in top.splitlines())


def check_production():
    if running(PROD) or (
        running(LEGACY) and lists_server(run("docker", "top", LEGACY, "-eo", "pid,comm"))
    ):
        raise RuntimeError("production is up; stop it manually before starting this gate")


def gate_sources():
    here = Path(__file__).resolve().parent
    return {
        name: digest(here / name)
        for name in ("deepseek_main_gate.py", "deepseek_main_lineage.py", "engram_ab_worker.py")
    }


def pair_order(pair):
    return ARMS[:: 1 if pair % 2 == 0 else -1]


def pair_cells(pair):
    """Give each cell order one pair in each arm order."""
    cells = PRIMARY + (SCREENS if pair < SCREEN_PAIRS else [])
    return cells[:: 1 if pair // 2 % 2 == 0 else -1]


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
    built = run(
        "docker",
        "exec",
        BUILDER,
        "sha256sum",
        *(str(MAIN / path) for path in (SERVER, ENGINE_TEST, SAMPLER_TEST)),
    ).split()
    if release_sha != built[0]:
        raise RuntimeError("main server SHA-256 differs from its build identity")
    if TEST_SHA.get(release_sha) != (built[2], built[4]):
        raise RuntimeError("test SHA-256 values are not the ones pinned for this main server")
    if run("docker", "image", "inspect", "-f", "{{.Id}}", checks["image_id"]) != checks["image_id"]:
        raise RuntimeError("production image unavailable")
    return {
        "version": 3,
        "source_revision": revision,
        "production_sha256": LEGACY_SHA,
        "release_sha256": release_sha,
        "engine_test_sha256": built[2],
        "sampler_test_sha256": built[4],
        "recovery_cases_sha256": digest(RECOVERY / RECOVERY_CASES),
        "artifact_sha256": checks["artifact_sha256"],
        "engram_sha256": checks["engram_sha256"],
        "image": checks["image_id"],
        "argv": argv,
        "engram": checks["engram_path"],
        "gate_sha256": gate_sources(),
    }


def cap_seconds(parts):
    return 60 * sum(PARTS[part][1] for part in parts)


def launch_argv(config, parts):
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
    # The worker executes private copies of the binaries that it hashed, so a rebuild in the
    # shared volume cannot change them during the run.
    argv += ["--tmpfs", f"{VERIFIED}:rw,exec,nosuid,mode=0700,size=512m"]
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
        *bind(RECOVERY, PRIVATE, ""),
        config["image"],
        "-ec",
        ENTRY,
        "sh",
        str(cap_seconds(parts)),
        *(f"--only={part}" for part in parts),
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


def finish(root, config):
    """Combine the parts once all of them exist and main used one placement."""
    parts = {part: root / f"{part}.json" for part in PARTS}
    if not all(path.is_file() for path in parts.values()):
        return
    values = {part: json.loads(path.read_text()) for part, path in parts.items()}
    for part in ("recovery", "c16"):
        require_placement(
            values[part]["placement_digest"],
            values["ab"]["placement_digests"]["main"],
            f"{part} against A/B",
        )
    atomic_json(root / "complete.json", config | {"status": "complete", **values})
    print(root / "complete.json")


def host(dry_run, parts):
    def unfinished():
        return [part for part in parts if not (ROOT / f"{part}.json").is_file()]

    if not dry_run and unfinished():
        check_production()
    check_memory()
    config = plan()
    if dry_run:
        print(
            json.dumps(
                {
                    "plan": config,
                    "parts": {
                        part: dict(zip(("estimate_min", "cap_min"), PARTS[part], strict=True))
                        for part in parts
                    },
                    "estimate_min": sum(PARTS[part][0] for part in parts),
                    "cap_min": cap_seconds(parts) // 60,
                    "engine": ENGINE_CASES,
                    "recovery_cases": recovery_plan(
                        json.loads((RECOVERY / RECOVERY_CASES).read_bytes())
                    ),
                    "c16_graph_gate": C16_MODES,
                    "ab_pairs": [
                        {
                            "order": pair_order(pair),
                            "cells": [f"{cell.name} x{cell.waves}" for cell in pair_cells(pair)],
                        }
                        for pair in range(PAIRS)
                    ],
                    "docker": launch_argv(config, parts),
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
        while todo := unfinished():
            check_production()
            check_memory()
            if not locks_free():
                time.sleep(5)
                continue
            check_production()
            code = subprocess.run(launch_argv(config, todo), check=False).returncode
            if code == 75:
                time.sleep(5)
                continue
            if code != 0 or unfinished():
                raise RuntimeError(
                    f"gate stopped ({code}) in {', '.join(todo)}; see {ROOT}. "
                    "Rerun to resume unfinished work"
                )
        for part in parts:
            print(ROOT / f"{part}.json")
        finish(ROOT, config)


def request_body(panel, c, row, tokens, tag):
    key = f"{panel}/{c}/{row}/{tag}".encode()
    seed = int.from_bytes(hashlib.sha256(key).digest()[:4]) >> 1
    if panel == "smoke":
        return {
            "model": "deepseek",
            "messages": [{"role": "user", "content": "Reply with one short sentence about rain."}],
            "thinking": {"type": "disabled"},
            "seed": seed,
            "max_tokens": tokens,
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
        "max_tokens": tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "logprobs": True,
        "ninfer": {"cache_write": False},
    }
    if panel == "code":
        # A call would end the turn before the measured window.
        body |= {"tools": [READ_TOOL], "tool_choice": "none"}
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
                    arrivals.extend([now] * n)
            else:
                raise RuntimeError("missing [DONE]")
            if not usage or finish not in ("length", "stop", "tool_calls"):
                raise RuntimeError(f"unusable completion: {finish}, {usage}")
            return {"tokens": usage["completion_tokens"], "finish": finish, "arrivals": arrivals}


def wave(panel, c, tokens, tag, deadline):
    gate = threading.Barrier(c)
    with ThreadPoolExecutor(c) as pool:
        tasks = [
            pool.submit(request, request_body(panel, c, row, tokens, tag), gate, deadline)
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


def client_metrics(waves, last):
    # Both arms use the same client-clock rule. Co-emitted tokens share one arrival time. Neither
    # timestamps nor token counts come from the speculation log. The cohort rate charges each
    # lane the same emitted ranks, from the first lane's first rank to the last lane's last one,
    # so it includes the arrival stagger and, when drafting desynchronizes lanes, the wait for the
    # slowest. The full-width rate counts every token while all lanes are inside the window.
    tokens = seconds = full_tokens = full_seconds = 0
    gaps, finishes = [], Counter()
    for results in waves:
        lanes = [result["arrivals"] for result in results]
        windows = [times[WINDOW_FIRST - 1 : last] for times in lanes]
        if not windows or any(len(times) != last - WINDOW_FIRST + 1 for times in windows):
            raise RuntimeError("a stream ended before the matched decode window")
        elapsed = max(times[-1] for times in windows) - min(times[0] for times in windows)
        begin, end = max(times[0] for times in windows), min(times[-1] for times in windows)
        if elapsed <= 0 or end <= begin:
            raise RuntimeError("empty client decode interval")
        seconds += elapsed
        tokens += len(windows) * (last - WINDOW_FIRST)
        full_seconds += end - begin
        full_tokens += sum(begin < arrival <= end for times in lanes for arrival in times)
        gaps.extend(1000 * (b - a) for times in windows for a, b in pairwise(times))
        finishes.update(result["finish"] for result in results)
    gaps.sort()
    return {
        "cohort_tok_s": tokens / seconds,
        "full_width_tok_s": full_tokens / full_seconds,
        "client_decode_s": seconds,
        "matched_tokens": tokens,
        "p95_itg_ms": gaps[math.ceil(0.95 * len(gaps)) - 1],
        "finishes": dict(finishes),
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


def full_rounds(rows, results, c):
    """Yield every full-width timing row with its lane rows and their prior output ranks."""
    done = {r["id"]: r["output_tokens"] for r in rows if r["type"] == "request"}
    if len(done) != c or sorted(done.values()) != sorted(r["tokens"] for r in results):
        raise RuntimeError("stream token totals disagree with speculation telemetry")
    lanes = defaultdict(list)
    for row in rows:
        if row["type"] == "round":
            lanes[row["batch"]].append(row)
    # Prefill emits the first token. Check the terminal totals rather than assuming no lost records.
    progress = dict.fromkeys(done, 1)
    for row in rows:
        if row["type"] != "timing":
            continue
        batch = lanes.pop(row["batch"], [])
        if (
            len(batch) != row["c"]
            or len({r["id"] for r in batch}) != row["c"]
            or any(r["id"] not in done or r["k"] != row["k"] for r in batch)
        ):
            raise RuntimeError("inconsistent speculation batch")
        ranks = [progress[r["id"]] for r in batch]
        for r in batch:
            progress[r["id"]] += r["published"]
        if row["c"] == c:
            yield row, batch, ranks
    if lanes or progress != done:
        raise RuntimeError(f"incomplete C{c} round telemetry")


def require_replay(rows, results, c, arm):
    """Require a warm-up with sustained full-width rounds that prepared no graph.

    Production logs no preparations. It drafts only at C1-C3, and its server captures the plain
    decode graph of every width before it is ready, so there only full width is witnessed.
    """
    replays = 0
    for row, _, _ in full_rounds(rows, results, c):
        if ("graph_preparations" in row) != (arm == "main"):
            raise RuntimeError(f"unexpected {arm} timing format")
        replays += not row.get("graph_preparations")
    if replays < MIN_REPLAYS:
        raise RuntimeError(f"C{c} warm-up reached only {replays} full-width replay rounds")
    return replays


def round_metrics(waves, c, last, arm):
    """Summarize full-width rounds entirely inside the logical window of each (rows, results)."""
    measured, mix = [], Counter()
    accepted = drafted = preparations = 0
    for rows, results in waves:
        for row, batch, ranks in full_rounds(rows, results, c):
            preparations += row.get("graph_preparations", 0)
            if not all(
                WINDOW_FIRST <= rank < rank + r["published"] <= last
                for rank, r in zip(ranks, batch, strict=True)
            ):
                continue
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
        # Production does not record preparations.
        "graph_preparations": preparations if arm == "main" else None,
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


def engine_gate(root, output, config, deadline):
    env = os.environ | {
        "NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS": config["argv"][1],
        "NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM": config["engram"],
        "NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI": HELPERS[0],
        "NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI": HELPERS[1],
    }
    for name, (test_path, options, seconds) in ENGINE_CASES.items():
        receipt = root / f"engine-{name}.json"
        if receipt.exists():
            continue
        check_memory()
        log = output / f"engine-{name}.log"
        print(f"Engine test {name}: {log}", flush=True)
        with workload(
            [str(VERIFIED / Path(test_path).name), *options],
            log,
            env=env,
        ) as test:
            limit = remaining(deadline)
            if test.wait(timeout=limit if seconds is None else min(limit, seconds)) != 0:
                raise RuntimeError(f"Engine test failed ({test.returncode}): {log}")
        atomic_json(receipt, {"status": "pass", "log": str(log.relative_to(root))})
    return {"status": "pass", "cases": list(ENGINE_CASES)}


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
    argv[0] = str(VERIFIED / f"{arm}-ninfer-serve")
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


def case_name(case):
    """A recorded case carries its name; a synthetic probe is only its name."""
    return case if isinstance(case, str) else case["name"]


def recovery_plan(cases):
    """Map every request of the single recovery wave to its kind."""
    kinds = Counter(case["kind"] for case in cases)
    if set(kinds) != {"loop", "control"} or len(cases) > 14:
        raise RuntimeError("the private cases need loops and controls that fit one C16 wave")
    return {**dict.fromkeys(PROBES, "probe"), **{case["name"]: case["kind"] for case in cases}}


def recovery_request(case):
    """Build the path and body of one request of the recovery wave."""
    name = case_name(case)
    common = {
        "model": "deepseek",
        "max_tokens": RECOVERY_TOKENS,
        "stream": True,
    }
    if name == "messages":
        return "/v1/messages", common | {
            "messages": [{"role": "user", "content": PROBE_PROMPT}],
            "thinking": {"type": "disabled"},
            "tools": [{"name": PROBE_TOOL, "input_schema": PROBE_SCHEMA}],
        }
    common |= {
        "seed": int.from_bytes(hashlib.sha256(name.encode()).digest()[:4]) >> 1,
        "stream_options": {"include_usage": True},
        "tool_choice": "auto",
        "ninfer": {"cache_write": False},
    }
    if name == "chat":
        function = {"name": PROBE_TOOL, "strict": True, "parameters": PROBE_SCHEMA}
        return "/v1/chat/completions", common | {
            "messages": [{"role": "user", "content": PROBE_PROMPT}],
            "thinking": {"type": "disabled"},
            "logprobs": True,
            "tools": [{"type": "function", "function": function}],
        }
    # The recorded agent selected thinking off with these two fields.
    return "/v1/chat/completions", common | {
        "messages": case["messages"],
        "tools": case["tools"],
        "enable_thinking": False,
        "reasoning_effort": "none",
    }


def stream_events(raw):
    """Decode the JSON data events of one complete server-sent-event reply."""
    data = [line[6:] for line in raw.splitlines() if line.startswith(b"data: ")]
    return [json.loads(item) for item in data if item != b"[DONE]"]


def call_arguments(text):
    try:
        arguments = json.loads(text)
    except ValueError:
        return None
    return arguments if isinstance(arguments, dict) else None


def chat_reply(events):
    """Summarize a Chat Completions stream without keeping any of its text."""
    text, scored, calls = bytearray(), bytearray(), defaultdict(lambda: ["", ""])
    reply = {"finish": None, "error": None, "tokens": None, "text_after_call": False}
    recovery = {}
    for event in events:
        if "error" in event:
            reply["error"] = event["error"].get("code") or event["error"].get("type")
            recovery = event["error"].get("ninfer", {}).get("recovery") or recovery
            continue
        if usage := event.get("usage"):
            reply["tokens"] = usage["completion_tokens"]
            details = usage.get("prompt_tokens_details") or {}
            recovery = details.get("ninfer", {}).get("recovery") or recovery
        for choice in event["choices"]:
            delta = choice.get("delta") or {}
            if content := delta.get("content"):
                reply["text_after_call"] |= bool(calls)
                text += content.encode()
            for score in (choice.get("logprobs") or {}).get("content") or []:
                scored += bytes(score["bytes"])
            for call in delta.get("tool_calls") or []:
                function = call.get("function", {})
                calls[call["index"]][0] += function.get("name") or ""
                calls[call["index"]][1] += function.get("arguments") or ""
            reply["finish"] = choice.get("finish_reason") or reply["finish"]
    return reply | {
        "text_bytes": len(text),
        "scores_match_text": scored == text,
        "calls": [(name, call_arguments(text)) for name, text in calls.values()],
        "recovery": recovery,
    }


def messages_reply(events):
    """Summarize an Anthropic Messages stream without keeping any of its text."""
    blocks, text_bytes = [], 0
    reply = {"finish": None, "error": None, "tokens": None, "text_after_call": False}
    recovery = {}
    for event in events:
        kind = event["type"]
        if kind == "error":
            reply["error"] = event["error"].get("code") or event["error"]["type"]
            recovery = event["error"].get("ninfer", {}).get("recovery") or recovery
        elif kind == "content_block_start":
            block = event["content_block"]
            reply["text_after_call"] |= block["type"] != "tool_use" and any(
                name for name, _ in blocks
            )
            blocks.append([block.get("name") if block["type"] == "tool_use" else None, ""])
        elif kind == "content_block_delta":
            delta = event["delta"]
            text_bytes += len(delta.get("text", "").encode())
            blocks[event["index"]][1] += delta.get("partial_json", "")
        elif kind == "message_delta":
            reply["finish"] = event["delta"]["stop_reason"]
            reply["tokens"] = event["usage"]["output_tokens"]
            recovery = event["usage"].get("ninfer", {}).get("recovery") or recovery
    return reply | {
        "text_bytes": text_bytes,
        "calls": [(name, call_arguments(text)) for name, text in blocks if name],
        "recovery": recovery,
    }


def recovery_problem(kind, reply):
    """Why one reply fails the gate, or None.

    A normal control must never be redirected. A forced probe must end in one valid call after its
    text, a clean stop or the documented recovery error, because the call is sampled. A probe that
    was not forced only shows that the model did not repeat the lines; probes_problem() requires one
    forced probe. A recorded loop may end in any way that recovery documents.
    """
    forced = reply["recovery"].get("forced_tool_call", False)
    if reply["error"] not in (None, "generation_recovery_exhausted"):
        return f"server error {reply['error']}"
    if reply["error"] is None and not reply["finish"]:
        return "the stream ended without a finish reason"
    if reply["text_after_call"]:
        return "answer text followed the tool call"
    if kind == "control":
        looped = forced or reply["recovery"].get("cause") == "repeated_content"
        return "a normal turn was treated as an answer loop" if looped else None
    if kind == "loop" or not forced:
        return None
    if not reply["text_bytes"]:
        return "the published answer text is missing"
    if not reply.get("scores_match_text", True):
        return "Chat logprobs do not cover exactly the published text"
    if reply["error"] or (reply["finish"] in ("stop", "end_turn") and not reply["calls"]):
        return None
    valid = [
        name == PROBE_TOOL
        and arguments in ({"pipe": pipe} for pipe in PROBE_SCHEMA["properties"]["pipe"]["enum"])
        for name, arguments in reply["calls"]
    ]
    if reply["finish"] not in ("tool_calls", "tool_use") or valid != [True]:
        return "the forced opener did not end in one valid call, a clean stop or a recovery error"
    return None


def probes_problem(results):
    """Require at least one probe to have exercised the forced opener."""
    if any(results[name]["forced_tool_call"] for name in PROBES):
        return None
    return "neither synthetic probe took the forced opener"


def recovery_exchange(case, output, start, deadline):
    name = case_name(case)
    path, body = recovery_request(case)
    with connection(path, deadline) as conn:
        start.wait(timeout=max(0, min(10, deadline - time.monotonic())))
        conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            raw = response.read()
            if response.status != 200:
                raise RuntimeError(f"recovery case {name}: HTTP {response.status}")
    (output / f"{name}.sse").write_bytes(raw)
    return (messages_reply if name == "messages" else chat_reply)(stream_events(raw))


def recovery_gate(_root, output, config, deadline):
    """Replay the recorded answer loops, normal turns and two synthetic loops in one wave."""
    cases = json.loads((PRIVATE / RECOVERY_CASES).read_bytes())
    kinds = recovery_plan(cases)
    # The server log, request log and replies hold private text or metadata.
    output = PRIVATE / output.name
    with panel_server(output, config, "main", deadline) as (_, _, placement, startup_s):
        # Leave time to stop the server and report before the part's deadline.
        deadline = min(deadline - 20, time.monotonic() + 5 * 60)
        start = threading.Barrier(len(kinds))
        with ThreadPoolExecutor(len(kinds)) as pool:
            tasks = {
                case_name(case): pool.submit(recovery_exchange, case, output, start, deadline)
                for case in [*PROBES, *cases]
            }
            replies = {name: task.result() for name, task in tasks.items()}
    results = {}
    for name, reply in replies.items():
        recovery = reply["recovery"]
        results[name] = {
            "kind": kinds[name],
            "finish": reply["finish"],
            "error": reply["error"],
            "tokens": reply["tokens"],
            "calls": len(reply["calls"]),
            "forced_tool_call": recovery.get("forced_tool_call", False),
            "outcome": recovery.get("outcome"),
            "problem": recovery_problem(kinds[name], reply),
        }
        if kinds[name] == "probe":
            results[name]["exercised"] = results[name]["forced_tool_call"]
        print(f"Recovery {name}: {results[name]}", flush=True)
    atomic_json(output / "results.json", results)
    failed = [f"{name}: {r['problem']}" for name, r in results.items() if r["problem"]]
    if problem := probes_problem(results):
        failed.append(problem)
    if failed:
        raise RuntimeError(f"loop recovery failed ({'; '.join(failed)}); see {output}")
    return {
        "status": "pass",
        "placement_digest": placement,
        "startup_s": startup_s,
        "private_output": output.name,
        "cases": results,
    }


def require_placement(expected, actual, context):
    if not isinstance(expected, str) or not expected or expected != actual:
        raise RuntimeError(
            f"{context}: owner/mirror placement differs ({expected!r} vs {actual!r})"
        )


def graph_witness(mode, waves):
    """Check full-width graph residency over the warm-up and every measured wave, in order.

    The server captures the plain (K0) graph of every width before it is ready, so any later K0
    preparation is a recapture. A drafting arm prepares its graphs in its first full-width round.
    The ramps between waves use more shapes than the device keeps, so they may evict an arm; a
    recapture while its wave runs at full width is thrashing.
    """
    seen, captures, recaptures = {0}, Counter(), Counter()
    summaries, total = [], Counter()
    for index, rows in enumerate(waves):
        mix, replays, current = Counter(), Counter(), set()
        for row in rows:
            arm, prepared = row["k"], row["graph_preparations"]
            mix[arm] += 1
            if not prepared:
                replays[arm] += 1
            elif arm not in seen:
                captures[arm] += prepared
            else:
                recaptures[arm] += 1
                if arm == 0 or arm in current:
                    raise RuntimeError(f"C16 {mode} recaptured K{arm} in wave {index}")
            seen.add(arm)
            current.add(arm)
        hits = replays[5] if mode == "k5" else sum(replays.values())
        if hits < MIN_REPLAYS:
            raise RuntimeError(f"C16 {mode} did not sustain full-width replay in wave {index}")
        total += mix
        summaries.append({"arm_rounds": dict(mix), "replayed_rounds": sum(replays.values())})
    # At the end of a cohort a fixed K5 round may be clipped by every lane's remaining budget.
    exercised = {
        "k0": set(total) == {0},
        "k5": total[5] >= 0.9 * total.total(),
        "adaptive": len(total) >= 2,
    }[mode]
    if not exercised:
        raise RuntimeError(f"C16 {mode} did not exercise the required arms: {dict(total)}")
    if mode != "k0" and not captures:
        raise RuntimeError(f"C16 {mode} did not witness a full-width graph capture")
    return {
        "waves": summaries,
        "plain_graph": "captured before readiness; zero later preparations",
        "first_use_captures": dict(captures),
        "recaptures": dict(recaptures),
    }


def graph_turnover(rows):
    """Count evictions and recaptures at every width, ramps included, against shape switches."""
    counts, previous = Counter(evictions=0, recaptures=0, shape_switches=0), None
    for row in rows:
        if row["type"] != "timing":
            continue
        counts["evictions"] += row["graph_evictions"]
        counts["recaptures"] += row["graph_recaptures"]
        if row["k"]:
            counts["shape_switches"] += (row["c"], row["k"]) != previous
            previous = row["c"], row["k"]
    return dict(counts)


def c16_gate(root, output, config, deadline):
    placement = None
    for mode in C16_MODES:
        receipt = root / f"c16-{mode}.json"
        if not receipt.is_file():
            waves, logged = [], []
            with panel_server(output / f"c16-{mode}", config, "main", deadline, mode) as (
                log,
                ready_offset,
                actual,
                startup_s,
            ):
                offset = ready_offset
                if placement is not None:
                    require_placement(placement, actual, f"C16 {mode}")
                for index in range(3):
                    wave_deadline = min(deadline, time.monotonic() + 120)
                    results = wave(
                        "prose", 16, 384 if index else 128, f"c16-{index}", wave_deadline
                    )
                    offset, rows = records(log, offset, 16, wave_deadline)
                    waves.append([row for row, _, _ in full_rounds(rows, results, 16)])
                    logged += rows
                value = graph_witness(mode, waves) | {"graph_turnover": graph_turnover(logged)}
                print(f"C16 {mode} graphs: {value['graph_turnover']}", flush=True)
                if mode == "adaptive":
                    smoke_deadline = min(deadline, time.monotonic() + 30)
                    value["thinking_off"] = wave("smoke", 1, 48, "smoke", smoke_deadline)[0]
            atomic_json(
                receipt,
                value
                | {
                    "placement_digest": actual,
                    "startup_s": startup_s,
                    "log": str(log.relative_to(root)),
                },
            )
        value = json.loads(receipt.read_text())["placement_digest"]
        if placement is not None:
            require_placement(placement, value, f"C16 {mode}")
        placement = value
    return {"status": "pass", "modes": list(C16_MODES), "placement_digest": placement}


def measure_cell(cell, pair, arm, log, offset, deadline):
    """Warm one cell, then measure it. The prompts and seeds are the same for both arms."""
    check_memory()
    print(f"pair {pair} {arm} {cell.name}", flush=True)
    warm_deadline = min(deadline, time.monotonic() + 60)
    results = wave(cell.panel, cell.c, cell.warm, f"pair{pair}-warm", warm_deadline)
    offset, rows = records(log, offset, cell.c, warm_deadline)
    replays = require_replay(rows, results, cell.c, arm)
    waves, replaced = [], 0
    for index in range(cell.waves):
        # Sampling may end a stream early. Replace the whole wave under the same rule in both arms.
        for attempt in range(WAVE_ATTEMPTS):
            wave_deadline = min(deadline, time.monotonic() + 120)
            tag = f"pair{pair}-wave{index}-try{attempt}"
            results = wave(cell.panel, cell.c, cell.last + WINDOW_SLACK, tag, wave_deadline)
            offset, rows = records(log, offset, cell.c, wave_deadline)
            if all(len(result["arrivals"]) >= cell.last for result in results):
                break
            replaced += 1
        else:
            raise RuntimeError(f"{cell.name}: streams kept ending before the matched window")
        waves.append((rows, results))
    values = client_metrics([results for _, results in waves], cell.last)
    values |= round_metrics(waves, cell.c, cell.last, arm)
    return offset, values | {"warmup_replays": replays, "replaced_waves": replaced}


def visit(root, output, config, arm, pair, deadline, expected):
    cells = {}
    with panel_server(output, config, arm, deadline) as (log, ready_offset, placement, startup_s):
        offset = ready_offset
        if expected is not None:
            require_placement(expected, placement, f"pair {pair} {arm}")
        for cell in pair_cells(pair):
            offset, cells[cell.name] = measure_cell(cell, pair, arm, log, offset, deadline)
    # Leaving the context checked the server's liveness and allocation log.
    return {
        "placement_digest": placement,
        "startup_s": startup_s,
        "log": str(log.relative_to(root)),
        "cells": cells,
    }


def paired_interval(ratios, target_pct):
    """Summarize per-pair main/production log ratios; the restart pair is the only replicate."""
    mean = statistics.fmean(ratios)
    half = T95[len(ratios) - 1] * statistics.stdev(ratios) / math.sqrt(len(ratios))

    def pct(value):
        return 100 * math.expm1(value)

    width = (pct(mean + half) - pct(mean - half)) / 2
    return {
        "delta_pct": pct(mean),
        "ci95_pct": [pct(mean - half), pct(mean + half)],
        "half_width_pct": width,
        "half_width_within_target": width <= target_pct,
        "pair_deltas_pct": [pct(value) for value in ratios],
    }


def ab_report(pairs):
    report = []
    for c in (4, 6, 1, 2, 12, 16):
        panels = [cell.panel for cell in PRIMARY + SCREENS if cell.c == c]
        used = pairs if c in (4, 6) else pairs[:SCREEN_PAIRS]
        entry = {
            "c": c,
            "purpose": "decision" if c in (4, 6) else "screen for a slowdown of about 10%",
            "target_half_width_pct": TARGET_PCT[c],
            "panels": {},
        }
        for metric in ("full_width_tok_s", "cohort_tok_s"):
            ratios = {
                panel: [
                    math.log(
                        pair["main"]["cells"][f"{panel}-c{c}"][metric]
                        / pair["production"]["cells"][f"{panel}-c{c}"][metric]
                    )
                    for pair in used
                ]
                for panel in panels
            }
            # Equal panel weights within each restart pair.
            pooled = [statistics.fmean(values) for values in zip(*ratios.values(), strict=True)]
            entry[metric] = paired_interval(pooled, TARGET_PCT[c])
            for panel, values in ratios.items():
                entry["panels"].setdefault(panel, {})[metric] = paired_interval(
                    values, TARGET_PCT[c]
                )
        for panel in panels:
            # Prompts differ between pairs, so this spread is an upper bound on restart noise.
            entry["panels"][panel]["visit_spread_pct"] = {
                arm: {
                    metric: 100
                    * statistics.stdev(
                        math.log(pair[arm]["cells"][f"{panel}-c{c}"][metric]) for pair in used
                    )
                    for metric in ("cohort_tok_s", "full_width_tok_s", "round_forward_ms")
                }
                for arm in ARMS
            }
        report.append(entry)
    return report


def speed_verdict(report):
    unmet = [
        f"C{entry['c']}"
        for entry in report
        if entry["full_width_tok_s"]["ci95_pct"][0] <= LOWER_BOUND_PCT[entry["c"]]
    ]
    return {
        "metric": "full_width_tok_s",
        "lower_bound_must_exceed_pct": LOWER_BOUND_PCT,
        "result": "inconclusive" if unmet else "pass",
        "unmet": unmet,
    }


def print_report(report, verdict, placements):
    for entry in report:
        text = []
        for metric, name in (("full_width_tok_s", "full width"), ("cohort_tok_s", "cohort")):
            low, high = entry[metric]["ci95_pct"]
            text.append(f"{name} {entry[metric]['delta_pct']:+.1f}% [{low:+.1f}, {high:+.1f}]")
        print(
            f"C{entry['c']:<2} {text[0]} (needs lower bound > {LOWER_BOUND_PCT[entry['c']]:+d}%); "
            f"secondary: {text[1]}",
            flush=True,
        )
    unmet = f" ({', '.join(verdict['unmet'])})" if verdict["unmet"] else ""
    print(f"Speed verdict: {verdict['result']}{unmet}", flush=True)
    if verdict["placement_differs"]:
        print(f"FLAG: the arms placed experts differently: {placements}", flush=True)


def ab_gate(root, output, config, deadline):
    # Each arm keeps one placement across restarts. The arms may differ: each build is deployed
    # with its own placement.
    placements, pairs = {}, []
    if (root / "c16.json").is_file():
        placements["main"] = json.loads((root / "c16.json").read_text())["placement_digest"]
    for pair in range(PAIRS):
        # Adjacent visits are the unit of comparison, so an interrupted pair starts over.
        receipt = root / "ab" / f"pair-{pair}.json"
        if not receipt.is_file():
            if deadline - time.monotonic() < 60 * (9 if pair < SCREEN_PAIRS else 6):
                raise TimeoutError(f"too little time left for A/B pair {pair}; rerun to resume")
            visits = {}
            for arm in pair_order(pair):
                directory = output / f"pair-{pair}-{arm}"
                visits[arm] = visit(
                    root, directory, config, arm, pair, deadline, placements.get(arm)
                )
                placements[arm] = visits[arm]["placement_digest"]
            atomic_json(receipt, {"order": pair_order(pair), **visits})
        pairs.append(json.loads(receipt.read_text()))
        for arm in ARMS:
            actual = pairs[-1][arm]["placement_digest"]
            require_placement(placements.setdefault(arm, actual), actual, f"pair {pair} {arm}")
    report = ab_report(pairs)
    verdict = speed_verdict(report) | {
        "placement_differs": placements["production"] != placements["main"]
    }
    print_report(report, verdict, placements)
    return {
        "status": "measured",
        "verdict": verdict,
        "placement_digests": placements,
        "widths": report,
        "pairs": pairs,
    }


def verify_inputs(config):
    if config["gate_sha256"] != gate_sources():
        raise RuntimeError("campaign gate scripts changed")
    if (MAIN / "source-revision").read_text().split() != [
        config["source_revision"],
        config["release_sha256"],
    ]:
        raise RuntimeError("main build identity changed")
    for source, name, key in (
        (BASE / SERVER, "production-ninfer-serve", "production_sha256"),
        (MAIN / SERVER, "main-ninfer-serve", "release_sha256"),
        (MAIN / ENGINE_TEST, Path(ENGINE_TEST).name, "engine_test_sha256"),
        (MAIN / SAMPLER_TEST, Path(SAMPLER_TEST).name, "sampler_test_sha256"),
    ):
        # Hash the private copy that will run, not the shared source it came from.
        copy = VERIFIED / name
        shutil.copyfile(source, copy)
        copy.chmod(0o555)
        if digest(copy) != config[key]:
            raise RuntimeError(f"SHA-256 mismatch: {source}")
    VERIFIED.chmod(0o555)
    for path, key in (
        (config["argv"][1], "artifact_sha256"),
        (config["engram"], "engram_sha256"),
        (PRIVATE / RECOVERY_CASES, "recovery_cases_sha256"),
    ):
        print(f"Verifying {path}", flush=True)
        if digest(path) != config[key]:
            raise RuntimeError(f"SHA-256 mismatch: {path}")


def worker(parts):
    deadline = time.monotonic() + cap_seconds(parts) - 30
    root = Path("/ab")
    os.umask(0o022)
    for fd, lock in zip(FDS, ("queue", "gpu"), strict=True):
        if not os.path.samestat(os.fstat(fd), Path(f"/locks/{lock}").stat()):
            raise RuntimeError(f"GPU lock FD {fd} not inherited")
    check_memory()
    config = json.loads((root / "plan.json").read_text())
    part_started = time.monotonic()
    verify_inputs(config)
    output = Path(tempfile.mkdtemp(prefix="attempt-", dir=root))
    output.chmod(0o755)
    gates = {"engine": engine_gate, "recovery": recovery_gate, "c16": c16_gate, "ab": ab_gate}
    for part in parts:
        part_deadline = min(deadline, part_started + 60 * PARTS[part][1])
        atomic_json(root / f"{part}.json", gates[part](root, output, config, part_deadline))
        print(f"{part} finished in {(time.monotonic() - part_started) / 60:.1f} min", flush=True)
        part_started = time.monotonic()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--only",
        action="append",
        choices=PARTS,
        help="run or resume one part as its own step (repeatable; default: every part)",
    )
    args = parser.parse_args()
    parts = [part for part in PARTS if args.only is None or part in args.only]
    if args.worker:

        def stop(signum, _frame):
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, stop)
        worker(parts)
    else:
        try:
            host(args.dry_run, parts)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            parser.exit(1, f"DeepSeek gate: {error}\n")


if __name__ == "__main__":
    main()
