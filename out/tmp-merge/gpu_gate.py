"""Offline preflight or one operator-approved DeepSeek production qualification window."""

import argparse
import concurrent.futures
import ctypes
import filecmp
import http.client
import json
import math
import os
import runpy
import select
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from contextlib import closing, suppress
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
CHECKOUT = Path("/src/out/worktrees/deepseek-prod-1217")
RUNNER = CHECKOUT / "out/tmp-merge/gpu_gate.py"
BUILD = Path("/build/deepseek-prod-1217")
S31 = runpy.run_path(str(OUT / "tmp-s31/gpu_gate.py"))
SHARED = S31["common"]()
CONTAINER = S31["CONTAINER"]
WEIGHTS, ENGRAM = S31["WEIGHTS"], S31["ENGRAM"]
HOT, COLD = S31["PAIR"]
LEGS = S31["LEGS"]
CELLS = tuple(cell for cell in S31["CELLS"] if cell[1] in (1, 4, 12))
ENGINE_CASES = S31["ENGINE_CASES"]
CUDA_CASES = (
    "ninfer_iq_clamped_experts_test",
    "ninfer_iq_clamped_experts_real_test",
    "ninfer_sparse_mqa_attention_test",
)
HIP_CASES = ("ninfer_iq_clamped_experts_helper_test", "ninfer_iq_clamped_experts_helper_real_test")
SERVERS = {
    "A": Path("/build/deepseek-client-log/apps/ninfer-serve"),
    "B": BUILD / "apps/ninfer-serve",
}
DUMP_BEFORE = Path("/build/deepseek-r5-pair/arms/r5a/ninfer_iq_clamped_experts_helper_bench")
DUMP_AFTER = BUILD / "gate-tools/helper_dump"
VISIBILITY = {
    "CUDA_VISIBLE_DEVICES": SHARED["UUID"],
    "HIP_VISIBLE_DEVICES": "0,1",
    "ROCR_VISIBLE_DEVICES": "GPU-61cf1f37e8b26ed6,GPU-c2146e1b61370523",
}
PORT = 18086
HOST = "127.0.0.1"
CHAT = "/v1/chat/completions"
MAX_CONTEXT = 1_048_576
MAX_OUTPUT = 65_536
PLAIN_SAMPLER = 2  # LoggedSampler::Filtered
PLAIN_PRESET = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 0,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "p_less": False,
}
TOTAL_SECONDS = 100 * 60
# Deadlines include startup, workload, and cleanup. None of the serve stages share a process.
STAGES = (
    ("engine", 25),
    ("cuda", 5),
    ("hip", 8),
    ("smoke", 12),
    *((leg, 12) for leg in LEGS),
    ("compare", 1),
)
LOCK_NAMES = {"ninfer-gpu-queue.lock", "gpu.lock"}


def server_args(work):
    return [
        str(WEIGHTS),
        "--ngram-table",
        str(ENGRAM),
        "--ngram-ram-capacity",
        "4096",
        "--expert-helper-pci",
        HOT,
        "--expert-helper-pci",
        COLD,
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
        str(MAX_OUTPUT),
        "--pending-timeout-ms",
        "900000",
        "--expert-route-profile",
        str(work / "routes.json"),
        "--speculation-log",
        str(work / "speculation.jsonl"),
        "--request-log-jsonl",
        str(work / "requests.jsonl"),
        "--host",
        HOST,
        "--port",
        str(PORT),
    ]


def ctest(cases):
    return ["ctest", "--test-dir", BUILD, "--parallel", "1", "-R", "^(" + "|".join(cases) + ")$"]


def check_inputs():
    if any(os.environ.get(key) != "" for key in VISIBILITY):
        raise RuntimeError("offline preflight requires empty GPU visibility variables")
    SHARED["check_port"](PORT)
    for path in (WEIGHTS, ENGRAM):
        if not path.is_file() or not os.access(path, os.R_OK):
            raise RuntimeError(f"unreadable artifact: {path}")
    for path in (DUMP_BEFORE, DUMP_AFTER):
        if not os.access(path, os.X_OK):
            raise RuntimeError(f"missing helper fixture: {path}; see RUN.md")
        S31["require_compiled_marker"](path, "--dump")
    for arm, binary in SERVERS.items():
        S31["require_compiled_marker"](binary, "served-ranked-mirrors")
        help_text = subprocess.check_output([binary, "--help"], text=True, timeout=5)
        for flag in [*server_args(HERE), "--model-id"]:
            if flag.startswith("--") and flag not in help_text:
                raise RuntimeError(f"{arm} lacks {flag}")
        print(f"{arm}: {binary}")
    cases = (*ENGINE_CASES, *CUDA_CASES, *HIP_CASES)
    tests = json.loads(subprocess.check_output([*ctest(cases), "--show-only=json-v1"], timeout=10))
    if {test["name"] for test in tests["tests"]} != set(cases):
        raise RuntimeError("unexpected CTest inventory")
    for test in tests["tests"]:
        if not os.access(test["command"][0], os.X_OK):
            raise RuntimeError(f"missing CTest executable: {test['name']}")
    if sum(minutes for _, minutes in STAGES) * 60 >= TOTAL_SECONDS:
        raise RuntimeError("no time left for lock handoff and idle check")
    print(
        f"Offline preflight passed: {len(cases)} CTests, 2 dump fixtures, {len(CELLS)} cells/leg, port {PORT}"
    )


def inherited_locks():
    locks = {}
    for entry in Path("/proc/self/fd").iterdir():
        with suppress(FileNotFoundError):
            name = entry.readlink().name
            fd = int(entry.name)
            if fd >= 3 and name in LOCK_NAMES and os.get_inheritable(fd):
                locks[name] = fd
    if locks.keys() != LOCK_NAMES:
        raise RuntimeError("GPU stage requires both inherited host locks")
    return tuple(locks.values())


def check_ram(helper):
    # Match the model loader's reclaimable file-page allowance for the builder cgroup.
    minimum = (20 if helper else 45) * (1 << 30)
    available = (
        int(
            next(
                line.split()[1]
                for line in Path("/proc/meminfo").read_text().splitlines()
                if line.startswith("MemAvailable:")
            )
        )
        * 1024
    )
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
            continue  # This level does not have the memory controller enabled.
        usage = int((path / "memory.current").read_text())
        stat = dict(line.split() for line in (path / "memory.stat").read_text().splitlines())
        for cap in ("memory.max", "memory.high"):
            ceiling = (path / cap).read_text().strip()
            if ceiling != "max":
                available = min(
                    available, int(ceiling) - max(0, usage - int(stat["inactive_file"]))
                )
    if available < minimum:
        raise RuntimeError(f"RAM headroom {available / (1 << 30):.1f} GiB < {minimum >> 30} GiB")
    print(f"RAM headroom {available / (1 << 30):.1f} GiB (floor {minimum >> 30} GiB)", flush=True)


def run_ctest(work, cases, locks):
    report = work / "ctest.xml"
    with (work / "ctest.log").open("xb") as log:
        subprocess.run(
            [*ctest(cases), "--output-on-failure", "--no-tests=error", "--output-junit", report],
            stdout=log,
            stderr=subprocess.STDOUT,
            pass_fds=locks,
            check=True,
        )
    results = ET.parse(report).findall(".//testcase")
    if Counter(case.attrib["name"] for case in results) != Counter(cases) or any(
        case.attrib.get("status") != "run"
        or any(case.find(tag) is not None for tag in ("skipped", "failure", "error"))
        for case in results
    ):
        raise RuntimeError(f"missing, skipped or failed CTest case: {report}")


def check_helper_exact(work, locks):
    with (work / "helper-exact.log").open("xb") as log:
        for ownership in (30, 57):
            before, after = (work / f"{arm}-{ownership}.bf16" for arm in ("r5a", "merged"))
            for binary, output in ((DUMP_BEFORE, before), (DUMP_AFTER, after)):
                subprocess.run(
                    [
                        binary,
                        "--mode",
                        "routed",
                        "--owned",
                        str(ownership),
                        "--tokens",
                        "1",
                        "--tokens",
                        "4",
                        "--tokens",
                        "8",
                        "--tokens",
                        "12",
                        "--tokens",
                        "16",
                        "--repeats",
                        "1",
                        "--dump",
                        output,
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    pass_fds=locks,
                    check=True,
                )
            if not before.stat().st_size or not filecmp.cmp(before, after, shallow=False):
                raise RuntimeError(f"R5b helper BF16 bits differ at {ownership}% ownership")


def ready(pid_watch, model, seconds=600):
    # The server binds before model loading; a TCP connect is not readiness. Poll the actual
    # endpoint, treating a read timeout while loading just like a refused connection.
    until = time.monotonic() + seconds
    while (remaining := until - time.monotonic()) > 0 and not pid_watch.poll(0):
        try:
            with closing(http.client.HTTPConnection(HOST, PORT, timeout=min(5, remaining))) as conn:
                conn.request("GET", "/v1/models")
                with conn.getresponse() as reply:
                    if reply.status == 200:
                        if [entry["id"] for entry in json.load(reply)["data"]] != [model]:
                            raise RuntimeError("readiness answered by a different server")
                        if not pid_watch.poll(0):
                            return
        except (TimeoutError, ConnectionError):
            pass
        pid_watch.poll(min(250, max(0, int((until - time.monotonic()) * 1000))))
    raise RuntimeError("owned server exited or did not become ready; see server.log")


def request(path, model, body=None, *, tag="gate", barrier=None):
    headers = {"Content-Type": "application/json", "User-Agent": f"ninfer-prod-gate/{tag}"}
    payload = None if body is None else json.dumps({**body, "model": model})
    with closing(http.client.HTTPConnection(HOST, PORT, timeout=90)) as conn:
        if barrier is not None:
            barrier.wait()
        conn.request("GET" if body is None else "POST", path, payload, headers)
        with conn.getresponse() as reply:
            if reply.status != 200:
                raise RuntimeError(f"{tag}: HTTP {reply.status}: {reply.read(512)!r}")
            if body is None or not body.get("stream"):
                result = json.load(reply)
                if body is not None and result["model"] != model:
                    raise RuntimeError(f"{tag}: wrong model")
                return result
            if not reply.getheader("Content-Type", "").startswith("text/event-stream"):
                raise RuntimeError("expected an SSE response")
            content, finish = [], None
            for line in reply:
                if not line.startswith(b"data: "):
                    continue
                data = line[6:].strip()
                if data == b"[DONE]":
                    if finish == "stop" and "".join(content).strip():
                        return {"finish": finish, "content_chars": sum(map(len, content))}
                    break
                chunk = json.loads(data)
                if chunk["model"] != model:
                    raise RuntimeError("SSE chunk returned the wrong model")
                if not chunk["choices"]:
                    # The server always closes a stream with a usage/timings trailer that has
                    # an empty choices list, whether or not include_usage was requested.
                    if "usage" not in chunk:
                        raise RuntimeError("empty-choices SSE chunk without usage")
                    continue
                (choice,) = chunk["choices"]
                content.append(choice["delta"].get("content") or "")
                finish = choice["finish_reason"] or finish
            raise RuntimeError("stream did not deliver content, stop and [DONE]")


def smoke(work, model):
    metrics = request("/metrics.json", model)["engine"]
    expected = {
        "model_id": model,
        "spec": "dspark",
        "adaptive_draft": "true",
        "p_less": "false",
        "generation_recovery": "true",
        "prefix_reuse": "true",
        "max_context_tokens": MAX_CONTEXT,
        "default_max_tokens": MAX_OUTPUT,
    }
    if any(metrics.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"unexpected engine settings: {metrics}")
    simple = {
        "enable_thinking": False,
        "temperature": 0,
        "seed": 81,
        "messages": [{"role": "user", "content": "Reply with a one-word greeting."}],
    }
    (choice,) = request(CHAT, model, simple, tag="chat")["choices"]  # Exercise the server default.
    if choice["finish_reason"] != "stop" or not (choice["message"].get("content") or "").strip():
        raise RuntimeError("chat did not return a complete answer")
    streamed = request(CHAT, model, {**simple, "stream": True, "max_tokens": 32}, tag="stream")
    log = work / "server.log"
    if not any(
        '"ninfer-prod-gate/chat"' in line and f"max_tokens={MAX_OUTPUT} (server default)" in line
        for line in log.read_text().splitlines()
    ):
        raise RuntimeError("chat did not use the 65,536-token server default")

    # S36's round trip preserves the returned assistant message and replaces only the spelling
    # of its reasoning. A separate omission request checks the rendered token count.
    tool = {
        "type": "function",
        "function": {
            "name": "check_code",
            "description": "Check a synthetic vault code.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
                "additionalProperties": False,
            },
        },
    }
    prompt = {
        "role": "user",
        "content": (
            "A test vault code is the two-digit prime whose digits sum to 10 and whose reversal "
            "is 36 less than the original. Work out and check the code before calling check_code. "
            "If you cannot call it, return the code as text."
        ),
    }
    settings = {
        "enable_thinking": True,
        "reasoning_effort": "high",
        "thinking_token_budget": 192,
        "max_tokens": 384,
        "seed": 83,
        "tools": [tool],
    }

    def chat(tag, messages):
        return request(CHAT, model, {**settings, "messages": messages}, tag=tag)

    first = chat("initial", [prompt])
    (choice,) = first["choices"]
    reply = choice["message"]
    calls = reply.get("tool_calls") or []
    reasoning = reply.get("reasoning_content")
    reasoning_tokens = first["usage"]["completion_tokens_details"]["reasoning_tokens"]
    if (
        choice["finish_reason"] not in {"stop", "tool_calls"}
        or not (calls or (reply.get("content") or "").strip())
        or not reasoning
        or not reasoning.strip()
        or reasoning_tokens <= 0
    ):
        raise RuntimeError("S36 initial turn has no complete answer with reasoning")
    assistant = {key: reply[key] for key in ("role", "content", "tool_calls") if key in reply}
    tail = [
        {"role": "tool", "tool_call_id": call["id"], "content": "Synthetic check complete."}
        for call in calls
    ] or [{"role": "user", "content": "Acknowledge with one word."}]
    details = {"type": "reasoning.text", "text": reasoning, "index": 0}
    replay = chat("details", [prompt, {**assistant, "reasoning_details": [details]}, *tail])[
        "usage"
    ]
    reuse = replay["prompt_tokens_details"]
    control = chat("control", [prompt, assistant, *tail])["usage"]
    delta = replay["prompt_tokens"] - control["prompt_tokens"]
    if (
        reuse["ninfer"]["prefix_reuse_path"] != "append_frontier"
        or reuse["cached_tokens"] <= 0
        or delta <= 0
        or abs(delta - reasoning_tokens) > max(4, reasoning_tokens // 5)
    ):
        raise RuntimeError(
            f"reasoning replay did not extend the exact frontier: {reuse}; delta={delta}"
        )
    chat(
        "conflict",
        [
            prompt,
            {
                **assistant,
                "reasoning_content": reasoning,
                "reasoning_details": [{**details, "text": "Different reasoning."}],
            },
            *tail,
        ],
    )
    for tag, history in (
        ("initial", "0/0"),
        ("details", "1/1(reasoning_details)"),
        ("control", "0/1"),
        ("conflict", "1/1(reasoning_content,reasoning_details;conflicts=1)"),
    ):
        matches = [
            line
            for line in log.read_text().splitlines()
            if f'"ninfer-prod-gate/{tag}"' in line and line.endswith("→ submitted")
        ]
        if len(matches) != 1 or f" history_reasoning={history} " not in matches[0]:
            raise RuntimeError(f"{tag}: missing expected reasoning source log")

    # Require a tool round independently of the S36 case, which is allowed to answer in text.
    response = request(
        CHAT,
        model,
        {
            "tools": [tool],
            "enable_thinking": False,
            "max_tokens": 128,
            "temperature": 0,
            "seed": 82,
            "tool_choice": {"type": "function", "function": {"name": "check_code"}},
            "messages": [{"role": "user", "content": "Call check_code with code 73."}],
        },
        tag="tool",
    )
    (choice,) = response["choices"]
    (call,) = choice["message"]["tool_calls"]
    if (
        choice["finish_reason"] != "tool_calls"
        or not call["id"]
        or call["type"] != "function"
        or call["function"]["name"] != "check_code"
        or json.loads(call["function"]["arguments"]) != {"code": "73"}
    ):
        raise RuntimeError("missing or malformed check_code call")
    (work / "smoke.json").write_text(
        json.dumps(
            {
                "chat": "stop",
                "tool": "check_code",
                "stream": streamed,
                "reasoning_tokens": reasoning_tokens,
                "replay_prompt_delta": delta,
                "reused_tokens": reuse["cached_tokens"],
            },
            indent=2,
        )
        + "\n"
    )


def drive(work, model, leg):
    # S30's matched, disposable request waves. Keep the original budgets and reverse the cell
    # order for the second pair; use one barrier per wave to exercise the requested compact C.
    cells = []
    for panel, rows, budget in CELLS if leg.endswith("1") else CELLS[::-1]:
        barrier = threading.Barrier(rows, timeout=5)
        offset = (100_000 if panel == "code" else 200_000) + rows * 100

        def completion(row, panel=panel, rows=rows, budget=budget, offset=offset, barrier=barrier):
            seed = offset + row
            response = request(
                CHAT,
                model,
                {
                    "seed": seed,
                    "max_completion_tokens": budget,
                    "enable_thinking": True,
                    "ninfer": {"cache_write": False},
                    "messages": [{"role": "user", "content": S31["prompt"](panel, rows, row)}],
                },
                tag=f"{panel}-C{rows}-{row}",
                barrier=barrier,
            )
            return {"seed": seed, **response["usage"]}

        start = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(rows) as pool:
            requests = list(pool.map(completion, range(rows)))
        cells.append(
            {
                "panel": panel,
                "rows": rows,
                "budget": budget,
                "requests": requests,
                "wall_seconds": time.monotonic() - start,
            }
        )
        (work / "cells.json").write_text(json.dumps(cells, indent=2) + "\n")


def summarize(work, candidate):
    cells = json.loads((work / "cells.json").read_text())
    if Counter((c["panel"], c["rows"], c["budget"]) for c in cells) != Counter(CELLS):
        raise RuntimeError("incomplete served leg")
    trace = S31["jsonl"](work / "speculation.jsonl")
    if (
        not trace
        or trace[-1]["type"] != "drops"
        or any(r["type"] == "drops" and r["count"] for r in trace)
    ):
        raise RuntimeError("incomplete or lossy speculation log")
    reqs = [r for r in trace if r["type"] == "request"]
    if reqs and reqs[0]["id"] == 1 and reqs[0]["prompt_tokens"] < 64:
        reqs.pop(0)  # Startup warmup, not part of a measured wave.
    if len(reqs) != sum(c["rows"] for c in cells) or any(
        r["sampler"] != PLAIN_SAMPLER or r["temperature"] != 1.0 or r["outcome"] != 0 for r in reqs
    ):
        raise RuntimeError("unexpected Engine request count, sampler or outcome")
    batches = defaultdict(list)
    for item in trace:
        if item["type"] == "round":
            batches[item["batch"]].append(item)
    timing = {r["batch"]: r for r in trace if r["type"] == "timing"}
    if set(batches) != set(timing):
        raise RuntimeError("missing batch timing telemetry")
    if candidate and any(
        r.get("role") not in {"selected", "pool_probe", "timing_probe"}
        or not {"draft_ms", "settlement_ms", "graph_preparations"} <= r.keys()
        for r in timing.values()
    ):
        raise RuntimeError("candidate is missing DSpark policy or phase telemetry")
    done = {
        r["request"]["sampling"]["seed"]: r
        for r in S31["jsonl"](work / "requests.jsonl")
        if r["event"] == "request_done"
    }
    summary = {}
    offset = 0
    for cell in cells:
        rows = cell["rows"]
        engine = reqs[offset : offset + rows]
        offset += rows
        ids = {r["id"] for r in engine}
        http = cell["requests"]
        if Counter((r["prompt_tokens"], r["output_tokens"]) for r in engine) != Counter(
            (r["prompt_tokens"], r["completion_tokens"]) for r in http
        ):
            raise RuntimeError("Engine and HTTP token counts differ")
        for row in http:
            sampling = done[row["seed"]]["request"]["sampling"]
            if any(sampling[key] != value for key, value in PLAIN_PRESET.items()):
                raise RuntimeError(f"resolved sampler differs for seed {row['seed']}")
        mix, full_rounds, full_tokens = Counter(), 0, 0
        for batch, members in batches.items():
            if not any(r["id"] in ids for r in members):
                continue
            sample = timing[batch]
            c, k = sample["c"], sample["k"]
            if (
                not sample["helper"]
                or not sample["valid"]
                or not 0 < sample["replay_ms"] < math.inf
            ):
                raise RuntimeError("invalid pair timing record")
            if (
                len(members) > c
                or c > rows
                or not 0 <= k <= 5
                or any(
                    r["id"] not in ids
                    or r["sampler"] != PLAIN_SAMPLER
                    or not r["helper"]
                    or (r["c"], r["k"]) != (c, k)
                    for r in members
                )
            ):
                raise RuntimeError("mixed wave or changed sampler, shape or helper mode")
            mix[f"{c}/{k}"] += 1
            if c == len(members) == rows:
                full_rounds += 1
                full_tokens += sum(r["published"] for r in members)
        tokens = sum(r["completion_tokens"] for r in http)
        issues = []
        if full_rounds < 32 or full_tokens < 0.6 * (tokens - rows):
            issues.append("insufficient full-batch decode coverage")
        if any(r["completion_tokens"] < 0.8 * cell["budget"] for r in http):
            issues.append("request under 80% of output budget")
        if any(done[r["seed"]]["recovery"]["attempts"] for r in http):
            issues.append("request recovery")
        summary[f"{cell['panel']}-C{rows}"] = {
            "mix": mix,
            "full_rounds": full_rounds,
            "full_tokens": full_tokens,
            "output_tokens": tokens,
            "prompt_by_seed": {r["seed"]: r["prompt_tokens"] for r in http},
            "wall_tok_s": tokens / cell["wall_seconds"],
            "issues": issues,
        }
    (work / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def compare(directory):
    summaries = [json.loads((directory / leg / "summary.json").read_text()) for leg in LEGS]
    keys = {f"{panel}-C{rows}" for panel, rows, _ in CELLS}
    if any(set(summary) != keys for summary in summaries):
        raise RuntimeError("incomplete ABBA")
    result = {}
    for key in sorted(keys):
        a1, b1, b2, a2 = legs = [summary[key] for summary in summaries]
        issues = [
            f"{leg}: {issue}"
            for leg, cell in zip(LEGS, legs, strict=True)
            for issue in cell["issues"]
        ]
        for a, b, pair in ((a1, b1, 1), (a2, b2, 2)):
            if a["prompt_by_seed"] != b["prompt_by_seed"]:
                issues.append(f"pair {pair}: prompt tokens differ by seed")
            if not a["output_tokens"] or abs(b["output_tokens"] / a["output_tokens"] - 1) > 0.05:
                issues.append(f"pair {pair}: output counts differ by more than 5%")
        rates = [cell["wall_tok_s"] for cell in legs]
        ratios, drift = [], {}
        if not all(math.isfinite(rate) and rate > 0 for rate in rates):
            issues.append("missing positive wall throughput")
        else:
            a, b, c, d = rates
            drift = {"A": max(a, d) / min(a, d), "B": max(b, c) / min(b, c)}
            for arm, value in drift.items():
                if value > 1.10:
                    issues.append(f"{arm}: within-arm wall drift over 10%")
            ratios = [b / a, c / d]
        passed = (
            not issues and min(ratios) >= 0.97 and (not key.endswith("-C4") or min(ratios) > 1.10)
        )
        result[key] = {
            "pass": passed,
            "b_over_a": ratios,
            "wall_drift_ratio": drift,
            "issues": issues,
        }
        print(f"{key}: {ratios} {'PASS' if passed else 'FAIL'} {issues}", flush=True)
    (directory / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    if not all(cell["pass"] for cell in result.values()):
        raise RuntimeError("ABBA did not qualify; see comparison.json")


def serve(work, stage, locks):
    candidate = stage == "smoke" or stage.startswith("B")
    binary = SERVERS["B" if candidate else "A"]
    SHARED["check_port"](PORT)
    model = f"deepseek-prod-gate-{uuid.uuid4().hex}"
    with (work / "server.log").open("xb") as log:
        server = subprocess.Popen(
            ["nice", "-n", "-10", binary, *server_args(work), "--model-id", model],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            pass_fds=locks,
        )
    pidfd = os.pidfd_open(server.pid)
    try:
        watch = select.poll()
        watch.register(pidfd, select.POLLIN)
        ready(watch, model)
        S31["check_startup"](work, "B")  # Both must use the S31 map and packed banks.
        if stage == "smoke":
            smoke(work, model)
        else:
            drive(work, model, stage)
    finally:
        try:
            with suppress(ProcessLookupError):
                signal.pidfd_send_signal(pidfd, signal.SIGTERM)
            try:
                status = server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    signal.pidfd_send_signal(pidfd, signal.SIGKILL)
                raise  # The stage supervisor drains the server before releasing either lock.
        finally:
            os.close(pidfd)
    if status != 0:
        raise RuntimeError(f"server exited with status {status}; see {work / 'server.log'}")
    if stage != "smoke":
        summarize(work, candidate)


def stage(name, directory):
    locks = inherited_locks()
    if name == "compare":
        compare(directory)
        return
    work = directory / name
    work.mkdir()
    if name in ("engine", "cuda", "hip"):
        run_ctest(work, {"engine": ENGINE_CASES, "cuda": CUDA_CASES, "hip": HIP_CASES}[name], locks)
        if name == "hip":
            check_helper_exact(work, locks)
    else:
        serve(work, name, locks)


def supervise(deadline, control):
    locks = inherited_locks()
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER.
        raise OSError(ctypes.get_errno(), "PR_SET_CHILD_SUBREAPER")
    interrupted = False

    def stop(_sig, _frame):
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
    clean = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("NINFER_") and key != "GPU_DEVICE_ORDINAL"
    }

    def check(name, end):
        if interrupted or watch.poll(0) or time.monotonic() >= end - 16:
            raise TimeoutError(f"{name}: interrupted, disconnected or out of time")

    # Stages that already passed on this exact build in an earlier window may be skipped by name
    # (--skip-stages); the log records every skip.
    skipped = SKIPPED_STAGES
    for name, minutes in STAGES:
        if name in skipped:
            print(f"Stage {name} skipped (passed earlier on this build)", flush=True)
            continue
        end = min(deadline, time.monotonic() + minutes * 60)
        check(name, end)
        env = {**clean, **VISIBILITY}
        print(f"Stage {name}", flush=True)
        if name != "compare":
            check_ram(helper=name != "cuda")
        if name == "cuda":
            env.update(HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
        elif name == "compare":
            env.update(dict.fromkeys(VISIBILITY, ""))
        if name in ("engine", "cuda", "hip"):
            env.update(
                NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS=str(WEIGHTS),
                NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM=str(ENGRAM),
            )
        if name == "engine":
            env.update(
                NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI=HOT,
                NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI=COLD,
                NINFER_DEEPSEEK_V4_1_FLASH_REPLAY_DSPARK="1",
            )
        check(name, end)
        child = subprocess.Popen(
            [sys.executable, "-I", str(RUNNER), "--stage", name, str(directory)],
            env=env,
            pass_fds=locks,
            start_new_session=True,
        )
        try:
            while SHARED["exited"](child) is None:
                check(name, end)
                watch.poll(100)
            check(name, end)
        finally:
            try:
                overdue, adopted = SHARED["cleanup"](child, end, control)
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
        if overdue or adopted or child.returncode != 0:
            raise RuntimeError(f"{name} failed or did not exit cleanly ({child.returncode})")


def launch(run):
    runner = ["python3", "-I", str(RUNNER)]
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
        timeout=30,
    )
    if not run:
        return 0
    deadline = time.monotonic() + TOTAL_SECONDS
    locked_exec = runpy.run_path(str(OUT / "tmp-placement-ab/locked_exec.py"))["locked_exec"]
    return locked_exec(
        [*runner, "--supervise", str(deadline), "--skip-stages", ",".join(sorted(SKIPPED_STAGES))],
        container_here=CHECKOUT / "out/tmp-placement-ab",
        attach_stdin=True,
        preflight=lambda fds: SHARED["host_preflight"](deadline, fds),
        deadline=deadline,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="check inputs offline (default)")
    mode.add_argument("--run", action="store_true", help="operator-approved GPU window only")
    mode.add_argument("--check-inputs", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--supervise", type=float, help=argparse.SUPPRESS)
    mode.add_argument("--stage", nargs=2, help=argparse.SUPPRESS)
    parser.add_argument(
        "--skip-stages",
        default="",
        help="comma-separated stages that already passed on this build in an earlier window",
    )
    args = parser.parse_args()
    SKIPPED_STAGES = frozenset(name for name in args.skip_stages.split(",") if name)
    if unknown := SKIPPED_STAGES - {name for name, _ in STAGES}:
        parser.error(f"unknown --skip-stages: {sorted(unknown)}")
    if args.check_inputs:
        check_inputs()
    elif args.supervise is not None:
        with socket.socket(fileno=int(os.environ.pop("NINFER_LOCK_WATCH_FD"))) as control:
            supervise(args.supervise, control)
    elif args.stage:
        stage(args.stage[0], Path(args.stage[1]))
    else:
        sys.exit(launch(args.run))
