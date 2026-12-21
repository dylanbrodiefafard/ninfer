"""Offline preflight or one operator-approved DeepSeek 1214 GPU comparison."""

import argparse
import ctypes
import hashlib
import http.client
import json
import math
import os
import re
import runpy
import select
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import uuid
import xml.etree.ElementTree as ET
from collections import Counter
from contextlib import closing, suppress
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKTREES = HERE.parents[2]
MOUNT = Path("/src/out/worktrees")
CHECKOUT = MOUNT / "deepseek-1214-prod"
RUNNER = CHECKOUT / "out/tmp-1214w/gpu_gate.py"
REFERENCE = "deepseek-prod-1217/out"
CONTAINER = "ninfer-builder-dual-gpu"
BUILD = Path("/build/deepseek-1214-prod")
CONTROL_BUILD = Path("/build/deepseek-prod-1217")
CLANG = "/opt/rocm/core-10.0/lib/llvm/bin/clang++"
SERVERS = {
    "A": CONTROL_BUILD / "apps/ninfer-serve",
    "B": BUILD / "apps/ninfer-serve",
}
ART = Path("/ai/deepseek-v4.1-flash-ninfer")
CAL1 = Path("/models/deepseek-v4.1-flash-1214-cal1")
ENGRAM_1214 = Path(
    "/ai/deepseek-v4.1-flash-1214-ninfer/engram/deepseek-v4.1-flash-1214-engram-iq4nl.bin"
)
# Arm B is the calibrated 1214 set (1214 keep list and 1214 imatrix; out/tmp-1214c/RUN.md).
ASSETS = {
    "A": (
        ART / "deepseek-v4.1-flash-gsq-rco-coder-dspark.ninfer",
        ART / "deepseek-v4.1-engram-iq4nl.bin",
    ),
    "B": (
        CAL1 / "deepseek-v4.1-flash-1214-cal1-dspark.ninfer",
        ENGRAM_1214,
    ),
}
ASSET_BYTES = (76_478_166_016, 129_530_646_528)
# These are the loader's tensor-sha256-v1 norm identities and Engram source digests.
CHECKPOINT_DIGESTS = {
    "1017": (
        "106d923ec10eacd33ab35b4c7cc49feca6b3393ec2d1915ae1008ee999c813cf",
        "3dac4c54893ad7aa89103c0028500eadc78e74112cef3a2930a97e67dc9fb4f3",
    ),
    "1214": (
        "c4fee5b978b28fc40f4ab0011a6e65beb293bff966838c32dcf9728575888cd6",
        "3cdd2f60798e829eb1c826ed78ce6b93b8406de0c12e3ac6b3649706b673bbe8",
    ),
}
# The cal1 keep list encoded as the artifact's layer-major little-endian I32 tensor.
CAL1_KEEP_SHA256 = "a489b87c3403f9ab0b625b04d74f2ead7f661cd85ec1dd317c9f8ae8a5ec5393"
ENGINE_CASE = "ninfer_deepseek_v4_1_flash_engine_real_test"
HELPERS = ("0000:03:00.0", "0000:16:00.0")
VISIBILITY = {
    "CUDA_VISIBLE_DEVICES": "GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810",
    "HIP_VISIBLE_DEVICES": "0,1",
    "ROCR_VISIBLE_DEVICES": "GPU-61cf1f37e8b26ed6,GPU-c2146e1b61370523",
}
LOCK_NAMES = {"ninfer-gpu-queue.lock", "gpu.lock"}
HOST, PORT = "127.0.0.1", 18087
CHAT = "/v1/chat/completions"
MAX_CONTEXT, CAP = 1_048_576, 65_536
TOTAL_SECONDS = 100 * 60
STAGES = {"engine": 9 * 60, "smoke": 11 * 60, "loops": 2 * 39 * 60}
PREFLIGHT_SECONDS = 30
CLEANUP_SECONDS = 16
READY_SECONDS = 600
EXTRA_SEEDS = (2026121901, 2026121902)


def shared():
    # Keep the approved idle probe and subreaper cleanup semantics identical to the production gate.
    return runpy.run_path(str(WORKTREES / REFERENCE / "tmp-s33/gpu_run.py"))


def s37():
    return runpy.run_path(str(WORKTREES / "deepseek-engram-fp8/out/tmp-engram/replay.py"))


def trials(replay):
    originals = list(replay["trials"]())
    for extra in (None, *EXTRA_SEEDS):
        for fixture, original, body in originals:
            seed = original if extra is None else extra
            yield fixture, seed, {**body, "seed": seed}, 320 if extra is None else 115


def server_args(arm, work, model):
    weights, engram = ASSETS[arm]
    return [
        SERVERS[arm],
        weights,
        "--ngram-table",
        engram,
        "--ngram-ram-capacity",
        "4096",
        "--expert-helper-pci",
        HELPERS[0],
        "--expert-helper-pci",
        HELPERS[1],
        "--expert-residency",
        "static",
        "--spec",
        "dspark",
        "--adaptive-draft",
        "--no-p-less-sampling",
        "--prefill-mode",
        "replay",
        "--kv-capacity",
        "2970000",
        "--max-context",
        str(MAX_CONTEXT),
        "--max-concurrency",
        "16",
        "--kv-ram-capacity",
        "6144",
        "--kv-ram-system-prompts",
        "16",
        "--default-thinking-token-budget",
        "8192",
        "--default-max-tokens",
        str(CAP),
        "--pending-timeout-ms",
        "900000",
        "--expert-route-profile",
        work / "routes.json",
        "--speculation-log",
        work / "speculation.jsonl",
        "--host",
        HOST,
        "--port",
        str(PORT),
        "--model-id",
        model,
    ]


def ctest():
    return ["ctest", "--test-dir", BUILD, "--parallel", "1", "-R", f"^{ENGINE_CASE}$"]


def check_asset_pair(weights, engram, checkpoint):
    for path, size in zip((weights, engram), ASSET_BYTES, strict=True):
        if not path.is_file() or not os.access(path, os.R_OK) or path.stat().st_size != size:
            raise RuntimeError(f"wrong size or unreadable artifact: {path}")

    norm_digest, engram_digest = CHECKPOINT_DIGESTS[checkpoint]
    # Read only the v2 directory and the small identity tensors, not the matrix payloads.
    with weights.open("rb") as stream:
        magic, size = struct.unpack("<8sQ", stream.read(16))
        if magic != b"NINFER\0\x02" or not 0 < size <= 16 * (1 << 20):
            raise RuntimeError(f"{weights}: unexpected NInfer directory")
        directory = json.loads(stream.read(size))
        if directory["identity"] != {
            "model_id": "deepseek-v4.1-flash",
            "weights_id": "gsq-rco-coder",
        }:
            raise RuntimeError(f"{weights}: wrong model identity")
        payload_start = (16 + size + 4095) // 4096 * 4096

        def tensor(name, shape, fmt, size_bytes):
            (obj,) = (obj for obj in directory["objects"] if obj["name"] == name)
            if (obj["kind"], obj["shape"], obj["format"], obj["bytes"]) != (
                "tensor",
                shape,
                fmt,
                size_bytes,
            ):
                raise RuntimeError(f"{weights}: unexpected {name} tensor")
            stream.seek(payload_start + obj["offset"])
            payload = stream.read(size_bytes)
            if len(payload) != size_bytes:
                raise RuntimeError(f"{weights}: truncated {name} tensor")
            return obj, payload

        obj, norm = tensor("text/output_norm", [5120], "FP32", 5120 * 4)
        descriptor = [obj["name"], obj["shape"], obj["format"], obj["layout"], [[0, obj["bytes"]]]]
        digest = hashlib.sha256(json.dumps(descriptor, separators=(",", ":")).encode() + norm)
        if digest.hexdigest() != norm_digest:
            raise RuntimeError(
                f"{weights}: text/output_norm does not identify checkpoint {checkpoint}"
            )
        if checkpoint == "1214":
            _, keep = tensor("text/routed_experts/kept_experts", [40, 192], "I32", 40 * 192 * 4)
            if hashlib.sha256(keep).hexdigest() != CAL1_KEEP_SHA256:
                raise RuntimeError(f"{weights}: kept-experts SHA-256 does not match cal1")

    with engram.open("rb") as stream:
        header = json.loads(stream.read(4096).split(b"\0", 1)[0])
    if header["format"] != "deepseek-v4.1-engram-iq4nl" or header["row_codec"] != "IQ4_NL":
        raise RuntimeError(f"{engram}: not an IQ4_NL Engram table")
    if header["source"]["sha256"] != engram_digest:
        raise RuntimeError(
            f"{engram}: Engram source SHA-256 does not match checkpoint {checkpoint}"
        )


def check_inputs():
    if any(os.environ.get(key) != "" for key in VISIBILITY):
        raise RuntimeError("offline preflight requires empty GPU visibility variables")
    shared()["check_port"](PORT)
    cache = dict(
        re.findall(r"^(\w+):\w+=(.*)$", (BUILD / "CMakeCache.txt").read_text(), re.MULTILINE)
    )
    expected = {
        "CMAKE_HOME_DIRECTORY": str(CHECKOUT),
        "CMAKE_GENERATOR": "Ninja",
        "CMAKE_BUILD_TYPE": "Release",
        "CMAKE_CUDA_ARCHITECTURES": "120a",
        "CMAKE_HIP_ARCHITECTURES": "gfx1201",
        "CMAKE_HIP_COMPILER": CLANG,
        "NINFER_ROCM_CLANGXX": CLANG,
        "NINFER_ENABLE_HIP_EXPERT_HELPER": "ON",
        "NINFER_BUILD_BENCHMARKS": "ON",
        "BUILD_TESTING": "ON",
    }
    for key, value in expected.items():
        if cache.get(key) != value:
            raise RuntimeError(f"{BUILD}: {key} must be {value}; see RUN.md")
    control_cache = (CONTROL_BUILD / "CMakeCache.txt").read_text().splitlines()
    if f"CMAKE_HOME_DIRECTORY:INTERNAL={MOUNT / 'deepseek-prod-1217'}" not in control_cache:
        raise RuntimeError(f"{CONTROL_BUILD}: wrong source worktree")
    for arm, checkpoint in (("A", "1017"), ("B", "1214")):
        pair = ASSETS[arm]
        check_asset_pair(*pair, checkpoint)
        help_text = subprocess.check_output([SERVERS[arm], "--help"], text=True, timeout=5)
        flags = set(re.findall(r"--[\w-]+", help_text))
        for arg in server_args(arm, HERE, "offline"):
            if isinstance(arg, str) and arg.startswith("--") and arg not in flags:
                raise RuntimeError(f"{arm} lacks {arg}")
        print(f"{arm}: {SERVERS[arm]} ({pair[0]}, {pair[1]})")
    inventory = json.loads(subprocess.check_output([*ctest(), "--show-only=json-v1"], timeout=5))
    (test,) = inventory["tests"]
    exe = BUILD / "tests" / ENGINE_CASE
    if (
        test["name"] != ENGINE_CASE
        or test.get("command") != [str(exe)]
        or not os.access(exe, os.X_OK)
    ):
        raise RuntimeError(f"CTest does not point to the built {exe}")
    replay = s37()
    replay["dry_run"]()
    schedule = list(trials(replay))
    keys = {(fixture, seed) for fixture, seed, _, _ in schedule}
    if len(schedule) != 9 or len(keys) != 9 or len({fixture for fixture, _ in keys}) != 3:
        raise RuntimeError("expected nine distinct S37 trials per arm")
    trial_seconds = sum(seconds for _, _, _, seconds in schedule)
    if (
        READY_SECONDS + trial_seconds + 9 * 5 + 15 + CLEANUP_SECONDS >= STAGES["loops"] // 2
        or sum(STAGES.values()) + PREFLIGHT_SECONDS + 40 >= TOTAL_SECONDS
    ):
        raise RuntimeError("stage budgets leave insufficient time for startup and cleanup")
    print(
        f"Offline preflight passed: two servers, one real CTest, {len(keys)} matched trials, port {PORT}"
    )


def inherited_locks():
    locks = {}
    for entry in Path("/proc/self/fd").iterdir():
        with suppress(FileNotFoundError):
            name, fd = entry.readlink().name, int(entry.name)
            if fd >= 3 and name in LOCK_NAMES and os.get_inheritable(fd):
                locks[name] = fd
    if locks.keys() != LOCK_NAMES:
        raise RuntimeError("GPU stage requires both inherited host locks")
    return tuple(locks.values())


def check_ram():
    # All device stages use the pair, so use the production gate's helper-on floor.
    floor_gib = 20
    meminfo = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    available = int(meminfo["MemAvailable"].split()[0]) * 1024
    group = next(
        line[3:]
        for line in Path("/proc/self/cgroup").read_text().splitlines()
        if line.startswith("0::/")
    )
    root = Path("/sys/fs/cgroup")
    scope = root / group.lstrip("/")
    for path in (scope, *scope.parents):
        if path == root.parent:
            break
        if not (path / "memory.current").exists():
            continue
        usage = int((path / "memory.current").read_text())
        stat = dict(line.split() for line in (path / "memory.stat").read_text().splitlines())
        for cap in ("memory.max", "memory.high"):
            ceiling = (path / cap).read_text().strip()
            if ceiling != "max":
                available = min(
                    available, int(ceiling) - max(0, usage - int(stat["inactive_file"]))
                )
    headroom = available / (1 << 30)
    if headroom < floor_gib:
        raise RuntimeError(f"RAM headroom {headroom:.1f} GiB < {floor_gib} GiB")
    print(f"RAM headroom {headroom:.1f} GiB (floor {floor_gib} GiB)", flush=True)


def run_engine(work, locks):
    report = work / "ctest.xml"
    with (work / "ctest.log").open("xb") as log:
        subprocess.run(
            [*ctest(), "--output-on-failure", "--no-tests=error", "--output-junit", report],
            stdout=log,
            stderr=subprocess.STDOUT,
            pass_fds=locks,
            check=True,
        )
    (case,) = ET.parse(report).findall(".//testcase")
    if (
        case.get("name") != ENGINE_CASE
        or case.get("status") != "run"
        or any(case.find(tag) is not None for tag in ("skipped", "failure", "error"))
    ):
        raise RuntimeError(f"missing, skipped or failed Engine test: {report}")


def ready(watch, model, stop_by):
    # Binding happens before loading; only the owned child's model ID proves readiness.
    until = min(stop_by, time.monotonic() + READY_SECONDS)
    while (remaining := until - time.monotonic()) > 0 and not watch.poll(0):
        try:
            with closing(http.client.HTTPConnection(HOST, PORT, timeout=min(5, remaining))) as conn:
                conn.request("GET", "/v1/models")
                with conn.getresponse() as reply:
                    if reply.status == 200:
                        if [entry["id"] for entry in json.load(reply)["data"]] != [model]:
                            raise RuntimeError("readiness answered by a different server")
                        if not watch.poll(0) and time.monotonic() < until:
                            return
        except (TimeoutError, ConnectionError):
            pass
        watch.poll(min(250, max(0, int((until - time.monotonic()) * 1000))))
    raise RuntimeError("owned server exited or did not become ready; see server.log")


def read_smoke_stream(reply, model):
    if not reply.getheader("Content-Type", "").startswith("text/event-stream"):
        raise RuntimeError("expected an SSE response")
    content, finish, usage, done = [], None, None, False
    for line in reply:
        if not line.startswith(b"data: "):
            continue
        data = line[6:].strip()
        if done:
            raise RuntimeError("SSE data after [DONE]")
        if data == b"[DONE]":
            # Drain the HTTP response: the server records generation metrics before closing it.
            done = True
            continue
        chunk = json.loads(data)
        if chunk.get("model") != model:
            raise RuntimeError("unexpected SSE model or error event")
        if not chunk["choices"]:
            # The usage trailer has no choice, even without include_usage in the request.
            usage = chunk.get("usage")
            if not isinstance(usage, dict):
                raise RuntimeError("empty-choices SSE chunk without usage")
            continue
        (choice,) = chunk["choices"]
        content.append(choice["delta"].get("content") or "")
        finish = choice["finish_reason"] or finish
    if (
        done
        and finish == "stop"
        and "".join(content).strip()
        and usage
        and usage["completion_tokens"] > 0
    ):
        return {"finish_reason": finish, "completion_tokens": usage["completion_tokens"]}
    raise RuntimeError("stream did not deliver content, stop, usage and [DONE]")


def request(path, model, body=None, *, tag="metrics", timeout=90):
    headers = {"Content-Type": "application/json", "User-Agent": f"ninfer-1214-gate/{tag}"}
    payload = None if body is None else json.dumps({**body, "model": model})
    with closing(http.client.HTTPConnection(HOST, PORT, timeout=timeout)) as conn:
        conn.request("GET" if body is None else "POST", path, payload, headers)
        with conn.getresponse() as reply:
            if reply.status != 200:
                raise RuntimeError(f"{tag}: HTTP {reply.status}: {reply.read(512)!r}")
            if body is not None and body.get("stream"):
                return read_smoke_stream(reply, model)
            result = json.load(reply)
            if body is not None and result["model"] != model:
                raise RuntimeError(f"{tag}: wrong model")
            return result


def settings(metrics, model):
    expected = {
        "model_id": model,
        "spec": "dspark",
        "adaptive_draft": "true",
        "p_less": "false",
        "generation_recovery": "true",
        "prefix_reuse": "true",
        "max_context_tokens": MAX_CONTEXT,
        "default_max_tokens": CAP,
    }
    engine = metrics["engine"]
    if any(engine.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"unexpected engine settings: {engine}")


def dump(path, data):
    with path.open("x") as output:
        json.dump(data, output, indent=2, allow_nan=False)
        output.write("\n")


def smoke_metrics(metrics):
    spec = metrics["speculative"]
    draft, accepted = spec["draft_tokens"], spec["accepted_tokens"]
    rate = metrics["generation"]["output_tokens_per_second"]
    if not (spec["rounds"] > 0 and draft > 0 and 0 <= accepted <= draft):
        raise RuntimeError(f"no usable DSpark telemetry: {spec}")
    if not (rate["count"] > 0 and math.isfinite(rate["sum"]) and rate["sum"] > 0):
        raise RuntimeError(f"no usable decode throughput telemetry: {rate}")
    return {
        "dspark_rounds": spec["rounds"],
        "draft_tokens": draft,
        "accepted_tokens": accepted,
        "acceptance": accepted / draft,
        "mean_request_decode_tok_s": rate["sum"] / rate["count"],
        "decode_samples": rate["count"],
    }


def smoke(work, model):
    def chat(tag, text, **fields):
        return request(
            CHAT, model, {**fields, "messages": [{"role": "user", "content": text}]}, tag=tag
        )

    def check_text(response):
        (choice,) = response["choices"]
        if (
            choice["finish_reason"] != "stop"
            or not (choice["message"].get("content") or "").strip()
        ):
            raise RuntimeError("chat did not return a complete answer")
        return choice["message"]

    check_text(chat("chat", "Reply with a one-word greeting.", enable_thinking=False, seed=81))
    thinking = chat(
        "thinking",
        "If a box has 17 blue and 28 red balls, how many balls are in it? Explain briefly.",
        enable_thinking=True,
        reasoning_effort="high",
        thinking_token_budget=192,
        max_tokens=384,
        seed=83,
    )
    reasoning_tokens = thinking["usage"]["completion_tokens_details"]["reasoning_tokens"]
    if not (check_text(thinking).get("reasoning_content") or "").strip() or reasoning_tokens <= 0:
        raise RuntimeError("thinking chat did not publish reasoning")
    tool = {
        "type": "function",
        "function": {
            "name": "check_code",
            "description": "Check a synthetic code.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
                "additionalProperties": False,
            },
        },
    }
    response = chat(
        "tool",
        'Call check_code with the string code "73".',
        enable_thinking=False,
        max_tokens=128,
        seed=82,
        tools=[tool],
        tool_choice={"type": "function", "function": {"name": "check_code"}},
    )
    (choice,) = response["choices"]
    if len(choice["message"].get("tool_calls") or []) != 1:
        raise RuntimeError(
            "forced tool call did not publish exactly one call: "
            + json.dumps(
                {"finish_reason": choice.get("finish_reason"), "message": choice["message"]}
            )[:1500]
        )
    (call,) = choice["message"]["tool_calls"]
    if (
        choice["finish_reason"] != "tool_calls"
        or not call["id"]
        or call["type"] != "function"
        or call["function"]["name"] != "check_code"
        or json.loads(call["function"]["arguments"]) != {"code": "73"}
    ):
        raise RuntimeError("missing or malformed check_code call")
    streamed = chat(
        "stream", "Name three colors.", enable_thinking=False, seed=84, max_tokens=128, stream=True
    )
    if not any(
        '"ninfer-1214-gate/chat"' in line and f"max_tokens={CAP} (server default)" in line
        for line in (work / "server.log").read_text().splitlines()
    ):
        raise RuntimeError("chat did not use the 65,536-token server default")
    metrics = request("/metrics.json", model)
    dump(work / "metrics.json", metrics)
    result = {
        "chat": "stop",
        "reasoning_tokens": reasoning_tokens,
        "tool": "check_code",
        "stream": streamed,
        **smoke_metrics(metrics),
    }
    dump(work / "smoke.json", result)
    print(json.dumps(result), flush=True)


def drive(work, model, stop_by):
    replay = s37()
    replay["progress"].URL = f"http://{HOST}:{PORT}{CHAT}"
    with (work / "requests.jsonl").open("x", buffering=1) as output:
        for fixture, seed, body, seconds in trials(replay):
            # Do not borrow time from the other arm or shorten a matched request's deadline.
            if time.monotonic() + seconds + 5 >= stop_by:
                raise TimeoutError(f"insufficient time for {fixture}/{seed}; see partial capture")
            row = replay["replay_request"]({**body, "model": model}, seconds)
            output.write(json.dumps({"fixture": fixture, "seed": seed, **row}) + "\n")
            # A killed client can leave a cancelled request draining on the server.
            idle_by = min(stop_by, time.monotonic() + 5)
            while (left := idle_by - time.monotonic()) > 0:
                scheduler = request("/metrics.json", model, timeout=left)["scheduler"]
                if scheduler["running"] == scheduler["waiting"] == 0:
                    break
                time.sleep(0.1)
            else:
                raise TimeoutError(f"server did not settle after {fixture}/{seed}")


def outcome(row):
    # S37 preserves positive repetition evidence even on a censored stream.
    if row is None:
        return "missing"
    if row["repeated"] or row["cap_hit"]:
        return "loop"
    if row["deadline"]:
        return "censored"
    return "error" if row["error"] else "no_loop"


def comparison(keys, captures):
    arms = {}
    for arm, rows in captures.items():
        complete = [row for row in rows.values() if row["error"] is None]
        timed = [row for row in complete if row["decode_ms"] and row["decode_tokens"] is not None]
        decode_ms = sum(row["decode_ms"] for row in timed)
        arms[arm] = {
            "attempts": len(rows),
            "outcomes": Counter(outcome(rows.get(key)) for key in keys),
            "repetition_hits": sum(row["repeated"] for row in rows.values()),
            "cap_hits": sum(row["cap_hit"] for row in rows.values()),
            "deadlines": sum(row["deadline"] for row in rows.values()),
            "errors_excluding_deadlines": sum(
                row["error"] is not None and not row["deadline"] for row in rows.values()
            ),
            "finish_reasons": Counter(row["finish_reason"] for row in complete),
            "completed_tokens": sum(
                row["completion_tokens"] for row in complete if row["completion_tokens"] is not None
            ),
            "decode_tok_s": 1000 * sum(row["decode_tokens"] for row in timed) / decode_ms
            if decode_ms
            else None,
        }
    fields = (
        "repeated",
        "cap_hit",
        "first_repetition_scored_token",
        "finish_reason",
        "completion_tokens",
        "decode_tok_s",
        "deadline",
        "error",
        "wall_seconds",
    )
    pairs = []
    counts = Counter()
    for fixture, seed in keys:
        entry = {"fixture": fixture, "seed": seed}
        for arm in ("A", "B"):
            row = captures[arm].get((fixture, seed))
            entry[arm] = {"outcome": outcome(row), **({f: row[f] for f in fields} if row else {})}
        counts[entry["A"]["outcome"], entry["B"]["outcome"]] += 1
        pairs.append(entry)
    both = counts["loop", "loop"]
    a_only, b_only = counts["loop", "no_loop"], counts["no_loop", "loop"]
    common = both + a_only + b_only + counts["no_loop", "no_loop"]
    return {
        "arms": arms,
        "pairs": pairs,
        "paired_outcomes": {f"{a}->{b}": n for (a, b), n in counts.items()},
        "common_observed_pairs": common,
        "unresolved_pairs": len(keys) - common,
        "loop_incidence_common_pairs": {
            "A": (both + a_only) / common,
            "B": (both + b_only) / common,
            "B_minus_A": (b_only - a_only) / common,
        }
        if common
        else None,
    }


def summarize(directory):
    keys = [(name, seed) for name, seed, _, _ in trials(s37())]
    captures = {"A": {}, "B": {}}
    for arm, rows in captures.items():
        path = directory / arm / "requests.jsonl"
        if not path.is_file():
            continue
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break  # A stage killed at its deadline may leave an unfinished capture row.
                row = json.loads(line)
                key = row["fixture"], row["seed"]
                if key not in keys or key in rows:
                    raise RuntimeError(f"unexpected or duplicate trial {key} in {path}")
                rows[key] = row
    result = comparison(keys, captures)
    dump(directory / "comparison.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "pairs"}), flush=True)
    return all(
        arm["attempts"] == len(keys) and not arm["errors_excluding_deadlines"]
        for arm in result["arms"].values()
    )


def wait_for_port(port, seconds=90):
    """Wait for the previous arm's listener to close; its server can still be unwinding."""
    until = time.monotonic() + seconds
    while True:
        try:
            shared()["check_port"](port)
            return
        except OSError:
            if time.monotonic() >= until:
                raise
            time.sleep(1)


def serve(work, stage, locks, stop_by):
    wait_for_port(PORT)
    arm = "B" if stage == "smoke" else stage
    model = f"deepseek-1214-gate-{uuid.uuid4().hex}"
    args = server_args(arm, work, model)
    dump(work / "argv.json", list(map(str, args)))
    with (work / "server.log").open("xb") as log:
        child = subprocess.Popen(
            ["nice", "-n", "-10", *args],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            pass_fds=locks,
        )
    pidfd = os.pidfd_open(child.pid)
    try:
        watch = select.poll()
        watch.register(pidfd, select.POLLIN)
        ready(watch, model, stop_by)
        metrics = request("/metrics.json", model, timeout=5)
        settings(metrics, model)
        dump(work / "ready.json", metrics)
        if stage == "smoke":
            smoke(work, model)
        else:
            drive(work, model, stop_by - 15)
    finally:
        try:
            with suppress(ProcessLookupError):
                signal.pidfd_send_signal(pidfd, signal.SIGTERM)
            try:
                status = child.wait(timeout=12)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    signal.pidfd_send_signal(pidfd, signal.SIGKILL)
                raise  # The subreaper drains the stage before releasing either lock.
        finally:
            os.close(pidfd)
    if status != 0:
        raise RuntimeError(f"server exited with status {status}; see {work / 'server.log'}")


def run_stage(name, directory, stop_by):
    locks = inherited_locks()
    check_ram()
    work = directory / name
    work.mkdir()
    if name == "engine":
        run_engine(work, locks)
    else:
        serve(work, name, locks, stop_by)


def supervise(deadline, control, skipped):
    locks, common = inherited_locks(), shared()
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # Linux PR_SET_CHILD_SUBREAPER.
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))
    interrupted = False

    def stop(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    control.setblocking(False)
    watch = select.poll()
    watch.register(control, select.POLLIN)
    os.umask(0o077)
    directory = Path(tempfile.mkdtemp(prefix="gpu.", dir=HERE))
    print(f"Private gate logs: {directory}", flush=True)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("NINFER_") and k != "GPU_DEVICE_ORDINAL"
    }
    env.update(VISIBILITY)
    weights, engram = ASSETS["B"]
    engine_env = {
        "NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS": str(weights),
        "NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM": str(engram),
        "NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI": HELPERS[0],
        "NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI": HELPERS[1],
    }

    def run(name, end):
        stop_by = end - CLEANUP_SECONDS

        def check():
            if interrupted or watch.poll(0):
                raise InterruptedError("GPU window interrupted or launcher disconnected")
            if time.monotonic() >= stop_by:
                raise TimeoutError(f"{name}: stage deadline exceeded")

        check()
        print(f"Stage {name}", flush=True)
        child = subprocess.Popen(
            [sys.executable, "-I", str(RUNNER), "--stage", name, str(directory), str(stop_by)],
            env={**env, **engine_env} if name == "engine" else env,
            pass_fds=locks,
            start_new_session=True,
        )
        expired = False
        try:
            while common["exited"](child) is None:
                check()
                watch.poll(100)
            check()
        except TimeoutError as error:
            expired = True
            print(error, file=sys.stderr, flush=True)
        finally:
            try:
                overdue, adopted = common["cleanup"](child, end, control)
            except Exception as error:
                with suppress(OSError):
                    control.send(b"F")
                print(
                    f"Ambiguous cleanup ({error}); locks quarantined at PID {os.getpid()}",
                    file=sys.stderr,
                    flush=True,
                )
                while True:
                    signal.pause()
        if overdue or adopted:
            raise RuntimeError(f"{name}: cleanup was not clean; no further GPU work")
        return not expired and child.returncode == 0

    for name in STAGES:
        if name in skipped:
            print(f"Stage {name} skipped by operator", flush=True)
            continue
        started = time.monotonic()
        end = min(deadline, started + STAGES[name])
        if name != "loops":
            if not run(name, end):
                raise RuntimeError(f"{name} failed; see {directory / name}")
            continue
        try:
            a_ok = run("A", min(end, started + STAGES[name] / 2))
            b_ok = run("B", min(end, time.monotonic() + STAGES[name] / 2))
        finally:
            complete = summarize(directory)
        if not (a_ok and b_ok and complete):
            raise RuntimeError(f"comparison incomplete; see {directory / 'comparison.json'}")


def launch(live, skipped):
    deadline = time.monotonic() + TOTAL_SECONDS
    runner = ["python3", "-I", str(RUNNER)]  # Use the designated builder's Python.
    subprocess.run(
        [
            "docker",
            "exec",
            *[arg for key in VISIBILITY for arg in ("-e", f"{key}=")],
            CONTAINER,
            *runner,
            "--check-inputs",
        ],
        check=True,
        timeout=PREFLIGHT_SECONDS,
    )
    if not live:
        return 0
    locked_exec = runpy.run_path(str(WORKTREES / REFERENCE / "tmp-placement-ab/locked_exec.py"))[
        "locked_exec"
    ]
    preflight = shared()["host_preflight"]
    return locked_exec(
        [*runner, "--supervise", str(deadline), "--skip-stages", ",".join(sorted(skipped))],
        container_here=MOUNT / REFERENCE / "tmp-placement-ab",
        attach_stdin=True,
        preflight=lambda fds: preflight(deadline, fds),
        deadline=deadline,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="check inputs offline")
    mode.add_argument(
        "--run", action="store_true", help="operator-approved exclusive GPU window only"
    )
    mode.add_argument("--check-inputs", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--supervise", type=float, help=argparse.SUPPRESS)
    mode.add_argument("--stage", nargs=3, help=argparse.SUPPRESS)
    parser.add_argument(
        "--skip-stages",
        default="",
        help="comma-separated stages already passed on this build: engine,smoke,loops",
    )
    args = parser.parse_args()
    skipped = frozenset(args.skip_stages.split(",")) if args.skip_stages else frozenset()
    if unknown := skipped - STAGES.keys():
        parser.error(f"unknown --skip-stages: {sorted(unknown)}")
    if skipped and not (args.run or args.supervise is not None):
        parser.error("--skip-stages requires --run")
    if skipped == STAGES.keys():
        parser.error("at least one stage must run")
    if args.check_inputs:
        check_inputs()
    elif args.supervise is not None:
        with socket.socket(fileno=int(os.environ.pop("NINFER_LOCK_WATCH_FD"))) as control:
            supervise(args.supervise, control, skipped)
    elif args.stage:
        name, directory, stop_by = args.stage
        run_stage(name, Path(directory), float(stop_by))
    else:
        return launch(args.run, skipped)
    return 0


if __name__ == "__main__":
    sys.exit(main())
