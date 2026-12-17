"""Offline preflight or operator-approved readiness gate for DeepSeek 1214 cal1."""

import argparse
import ctypes
import filecmp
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
from collections import Counter
from contextlib import closing, suppress
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
CHECKOUT = Path("/src/out/worktrees/deepseek-1214-prod")
RUNNER = CHECKOUT / "out/tmp-1214prod/gpu_gate.py"
BUILD = Path("/build/deepseek-1214-prod")
S31 = runpy.run_path(str(OUT / "tmp-s31/gpu_gate.py"))
SHARED = S31["common"]()
CONTAINER = S31["CONTAINER"]
WEIGHTS = Path("/models/deepseek-v4.1-flash-1214-cal1/deepseek-v4.1-flash-1214-cal1-dspark.ninfer")
ENGRAM = Path(
    "/ai/deepseek-v4.1-flash-1214-ninfer/engram/deepseek-v4.1-flash-1214-engram-iq4nl.bin"
)
HOT, COLD = S31["PAIR"]
ENGINE_EXE = "ninfer_deepseek_v4_1_flash_engine_real_test"
RECOVERY_EXE = "ninfer_deepseek_v4_1_flash_recovery_executor_test"
IQ_EXE = "ninfer_iq_clamped_experts_test"
HIP_IQ_EXE = "ninfer_iq_clamped_experts_helper_test"
SPARSE_MQA_EXE = "ninfer_sparse_mqa_attention_test"
TEST_STAGES = {
    "recovery": {RECOVERY_EXE: (RECOVERY_EXE,)},
    "engine": {
        ENGINE_EXE: (ENGINE_EXE,),
        "ninfer_deepseek_v4_1_flash_kv_tiers_real_test": (ENGINE_EXE, "--kv-tiers"),
        "ninfer_deepseek_v4_1_flash_prefill_real_test": (ENGINE_EXE, "--prefill"),
        "ninfer_deepseek_v4_1_flash_dspark_logprobs_real_test": (ENGINE_EXE, "--dspark-logprobs"),
        "ninfer_deepseek_v4_1_flash_engine_replay_real_test": (
            ENGINE_EXE,
            "--prefill-mode",
            "replay",
        ),
    },
    "cuda": {
        IQ_EXE: (IQ_EXE,),
        "ninfer_iq_clamped_experts_real_test": (IQ_EXE, "--real"),
        SPARSE_MQA_EXE: (SPARSE_MQA_EXE,),
    },
    "hip": {
        HIP_IQ_EXE: (HIP_IQ_EXE,),
        "ninfer_iq_clamped_experts_helper_real_test": (HIP_IQ_EXE, "--real"),
    },
}
SERVER = BUILD / "apps/ninfer-serve"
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
TOTAL_SECONDS = 54 * 60
# Deadlines include startup, workload, and cleanup.
STAGES = (("recovery", 2), ("engine", 25), ("cuda", 5), ("hip", 8), ("smoke", 12))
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


def check_ctest_commands():
    expected = {name: command for stage in TEST_STAGES.values() for name, command in stage.items()}
    listed = subprocess.check_output([*ctest(expected), "--show-only=json-v1"], timeout=10)
    tests = json.loads(listed)["tests"]
    if Counter(test["name"] for test in tests) != Counter(expected.keys()):
        raise RuntimeError("unexpected CTest inventory")
    for test in tests:
        name = test["name"]
        binary, *args = expected[name]
        exe = BUILD / "tests" / binary
        command = [str(exe), *args]
        if test.get("command") != command:
            raise RuntimeError(
                f"{name}: expected CTest command {command}, got {test.get('command')}"
            )
        if not os.access(exe, os.X_OK):
            raise RuntimeError(f"{name}: CTest executable is not runnable: {exe}")
    return len(tests)


def check_inputs():
    if any(os.environ.get(key) != "" for key in VISIBILITY):
        raise RuntimeError("offline preflight requires empty GPU visibility variables")
    SHARED["check_port"](PORT)
    cache = dict(
        re.findall(r"^(\w+):\w+=(.*)$", (BUILD / "CMakeCache.txt").read_text(), re.MULTILINE)
    )
    expected_settings = {
        "CMAKE_HOME_DIRECTORY": str(CHECKOUT),
        "CMAKE_BUILD_TYPE": "Release",
        "CMAKE_CUDA_ARCHITECTURES": "120a",
        "CMAKE_HIP_ARCHITECTURES": "gfx1201",
        "NINFER_ENABLE_HIP_EXPERT_HELPER": "ON",
    }
    for key, value in expected_settings.items():
        if cache.get(key) != value:
            raise RuntimeError(f"{BUILD}: {key} must be {value}")
    check_asset_pair = runpy.run_path(str(OUT / "tmp-1214w/gpu_gate.py"))["check_asset_pair"]
    check_asset_pair(WEIGHTS, ENGRAM, "1214")
    for path in (WEIGHTS, ENGRAM):
        print(f"Input: {path}")
    for path in (DUMP_BEFORE, DUMP_AFTER):
        if not os.access(path, os.X_OK):
            raise RuntimeError(f"missing helper fixture: {path}; see RUN.md")
        S31["require_compiled_marker"](path, "--dump")
    S31["require_compiled_marker"](SERVER, "served-ranked-mirrors")
    help_text = subprocess.check_output([SERVER, "--help"], text=True, timeout=5)
    flags = set(re.findall(r"--[\w-]+", help_text))
    required = {arg for arg in [*server_args(HERE), "--model-id"] if arg.startswith("--")}
    if missing := required - flags:
        raise RuntimeError(f"{SERVER} lacks flags: {sorted(missing)}")
    print(f"Candidate: {SERVER}")
    test_count = check_ctest_commands()
    if sum(minutes for _, minutes in STAGES) * 60 >= TOTAL_SECONDS:
        raise RuntimeError("no time left for lock handoff and idle check")
    print(f"Offline preflight passed: {test_count} CTests, 2 dump fixtures, port {PORT}")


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
    # Both binaries use the same seeded synthetic driver, independent of checkpoint placement.
    with (work / "helper-exact.log").open("xb") as log:
        for ownership in (30, 57):
            before, after = (work / f"{arm}-{ownership}.bf16" for arm in ("r5a", "candidate"))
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


def request(path, model, body=None, *, tag="gate"):
    headers = {"Content-Type": "application/json", "User-Agent": f"ninfer-prod-gate/{tag}"}
    payload = None if body is None else json.dumps({**body, "model": model})
    with closing(http.client.HTTPConnection(HOST, PORT, timeout=90)) as conn:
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

    # The omission and conflict variants use the same assistant message and tail, so their
    # prompt token counts distinguish omitted reasoning and selection of the shorter loser.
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
    conflict = chat(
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
    )["usage"]
    if conflict["prompt_tokens"] != replay["prompt_tokens"]:
        raise RuntimeError(
            f"S36 conflict rendered {conflict['prompt_tokens']} prompt tokens; "
            f"expected {replay['prompt_tokens']} from the details-only replay"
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
                "details_prompt_tokens": replay["prompt_tokens"],
                "conflict_prompt_tokens": conflict["prompt_tokens"],
                "reused_tokens": reuse["cached_tokens"],
            },
            indent=2,
        )
        + "\n"
    )


def serve(work, locks):
    SHARED["check_port"](PORT)
    model = f"deepseek-prod-gate-{uuid.uuid4().hex}"
    with (work / "server.log").open("xb") as log:
        server = subprocess.Popen(
            ["nice", "-n", "-10", SERVER, *server_args(work), "--model-id", model],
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
        S31["check_startup"](work, "B")  # Check ranked maps and bank slack, not record IDs.
        smoke(work, model)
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


def stage(name, directory):
    locks = inherited_locks()
    work = directory / name
    work.mkdir()
    if name == "smoke":
        serve(work, locks)
    else:
        run_ctest(work, tuple(TEST_STAGES[name]), locks)
        if name == "hip":
            check_helper_exact(work, locks)


def supervise(deadline, control, skipped):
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

    for name, minutes in STAGES:
        if name in skipped:
            print(f"Stage {name} skipped by operator", flush=True)
            continue
        end = min(deadline, time.monotonic() + minutes * 60)
        check(name, end)
        env = {**clean, **VISIBILITY}
        print(f"Stage {name}", flush=True)
        if name != "recovery":
            check_ram(helper=name != "cuda")
        if name == "cuda":
            env.update(HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
        elif name == "recovery":
            env.update(dict.fromkeys(VISIBILITY, ""))
        if name in TEST_STAGES:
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


def launch(run, skipped):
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
        [*runner, "--supervise", str(deadline), "--skip-stages", ",".join(sorted(skipped))],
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
        help="comma-separated stages to omit from this run (at least one must run)",
    )
    args = parser.parse_args()
    skipped = frozenset(args.skip_stages.split(",")) if args.skip_stages else frozenset()
    stage_names = {name for name, _ in STAGES}
    if unknown := skipped - stage_names:
        parser.error(f"unknown --skip-stages: {sorted(unknown)}")
    if skipped and not (args.run or args.supervise is not None):
        parser.error("--skip-stages requires --run")
    if skipped == stage_names:
        parser.error("at least one stage must run")
    if args.check_inputs:
        check_inputs()
    elif args.supervise is not None:
        with socket.socket(fileno=int(os.environ.pop("NINFER_LOCK_WATCH_FD"))) as control:
            supervise(args.supervise, control, skipped)
    elif args.stage:
        stage(args.stage[0], Path(args.stage[1]))
    else:
        sys.exit(launch(args.run, skipped))
