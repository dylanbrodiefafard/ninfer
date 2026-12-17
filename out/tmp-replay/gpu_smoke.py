"""Operator-only DeepSeek reasoning replay smoke gate."""

import argparse
import fcntl
import http.client
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta
from datetime import time as dt_time
from pathlib import Path
from time import monotonic, sleep, time
from zoneinfo import ZoneInfo

CONTAINER = "ninfer-builder-dual-gpu"
DIRECTORY = Path(__file__).resolve().parent
CONTAINER_DIRECTORY = Path("/src/out/worktrees/deepseek-reasoning-replay/out/tmp-replay")
QUEUE_LOCK = Path("/tmp/ninfer-gpu-queue.lock")
GPU_LOCK = Path("/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock")
UUID = "GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810"
SERVER = "/build/deepseek-reasoning-replay/apps/ninfer-serve"
LOOPBACK = "127.0.0.1"
PORT = 8016
MIN_RAM_KIB = 20_000_000_000 // 1024
MAX_SLOT = 20 * 60
CLEANUP_RESERVE = 60
TERM_GRACE = 24


class Interrupt:
    received = False

    def record(self, _signum, _frame):
        self.received = True


INTERRUPT = Interrupt()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def host_zone():
    with Path("/etc/localtime").open("rb") as localtime:
        return ZoneInfo.from_file(localtime)


def work_deadline(start, zone):
    """Return the epoch cutoff for work: 20 minutes, ending before the next weekday 09:10."""
    local = datetime.fromtimestamp(start, zone)
    day = local.date()
    while True:
        handoff = datetime.combine(day, dt_time(9, 10), zone)
        if day.weekday() < 5 and handoff > local:
            break
        day += timedelta(days=1)
    deadline = min(start + MAX_SLOT, handoff.timestamp()) - CLEANUP_RESERVE
    require(start < deadline, "no time before the next weekday 09:10 handoff")
    return deadline


def server_command(capture):
    # Production pair flags from out/tmp-prod/start-deepseek-pair-serve.sh, without its
    # network setup. Only the build, loopback endpoint, replay, KV size and output paths differ.
    art = Path("/ai/deepseek-v4.1-flash-ninfer")
    return [
        "nice",
        "-n",
        "-10",
        SERVER,
        str(art / "deepseek-v4.1-flash-gsq-rco-coder-dspark.ninfer"),
        "--ngram-table",
        str(art / "deepseek-v4.1-engram-iq4nl.bin"),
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
        "--expert-route-profile",
        str(capture / "expert-route-profile.json"),
        "--speculation-log",
        str(capture / "speculation.jsonl"),
        "--host",
        LOOPBACK,
        "--port",
        str(PORT),
        "--model-id",
        "deepseek",
        "--max-concurrency",
        "16",
        "--max-context",
        "262144",
        "--kv-capacity",
        "2970000",
        "--kv-ram-capacity",
        "6144",
        "--kv-ram-system-prompts",
        "16",
        "--default-thinking-token-budget",
        "8192",
        "--pending-timeout-ms",
        "900000",
        "--default-max-tokens",
        "32768",
        "--no-p-less-sampling",
        "--prefill-mode",
        "replay",
    ]


def docker_command(capture, deadline):
    return [
        "docker",
        "exec",
        "-e",
        f"CUDA_VISIBLE_DEVICES={UUID}",
        "-e",
        "ROCR_VISIBLE_DEVICES=GPU-61cf1f37e8b26ed6,GPU-c2146e1b61370523",
        "-e",
        "HIP_VISIBLE_DEVICES=0,1",
        CONTAINER,
        "python3",
        "-I",
        str(CONTAINER_DIRECTORY / "gpu_smoke.py"),
        "--supervise",
        str(capture),
        str(deadline),
    ]


def ram_gate():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            _, available, unit = line.split()
            require(unit == "kB" and int(available) >= MIN_RAM_KIB, "need 20 GB MemAvailable")
            return
    raise RuntimeError("missing host MemAvailable")


def active(deadline, mono_deadline):
    return not INTERRUPT.received and time() < deadline and monotonic() < mono_deadline


def check_idle(deadline, mono_deadline):
    start = monotonic()
    while active(deadline, mono_deadline):
        for query, expected in (("compute-apps=pid", ""), ("gpu=utilization.gpu", "0")):
            sample = subprocess.check_output(
                ["nvidia-smi", "-i", UUID, "--query-" + query, "--format=csv,noheader,nounits"],
                text=True,
                timeout=2,
            )
            require(
                sample.strip() == expected, "host NVIDIA GPU is not idle (or query unavailable)"
            )
        if monotonic() - start >= 5:
            return
        sleep(0.5)
    raise RuntimeError("interrupted or out of time during GPU idle check")


def request(path, body=None, tag="ready", timeout=90):
    conn = http.client.HTTPConnection(LOOPBACK, PORT, timeout=timeout)
    try:
        conn.request(
            "GET" if body is None else "POST",
            path,
            None if body is None else json.dumps(body),
            {"Content-Type": "application/json", "User-Agent": f"ninfer-replay-smoke/{tag}"},
        )
        response = conn.getresponse()
        data = response.read()
        require(response.status == 200, f"{tag}: HTTP {response.status}: {data[:500]!r}")
        return json.loads(data)
    finally:
        conn.close()


def smoke(capture):
    log = capture / "server.log"
    while f"listening on http://{LOOPBACK}:{PORT}" not in log.read_text(errors="replace"):
        sleep(0.5)
    # The server logs its listen address immediately before binding the socket.
    while True:
        try:
            engine = request("/metrics.json", timeout=5)["engine"]
        except ConnectionRefusedError:
            sleep(0.25)
        else:
            break
    expected = {
        "model_id": "deepseek",
        "spec": "dspark",
        "adaptive_draft": "true",
        "generation_recovery": "true",
        "p_less": "false",
        "prefix_reuse": "true",
    }
    require(all(engine.get(k) == v for k, v in expected.items()), f"unexpected engine: {engine}")
    prompt = {
        "role": "user",
        "content": (
            "A test vault code is the two-digit prime whose digits sum to 10 and whose reversal "
            "is 36 less than the original. Work out and check the code before calling check_code. "
            "If you cannot call it, return the code as text."
        ),
    }
    body = {
        "model": "deepseek",
        "enable_thinking": True,
        "reasoning_effort": "high",
        "thinking_token_budget": 192,
        "max_tokens": 384,
        "seed": 83,
        "tools": [
            {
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
        ],
    }

    def chat(tag, messages):
        return request("/v1/chat/completions", {**body, "messages": messages}, tag=tag)

    first = chat("initial", [prompt])
    (choice,) = first["choices"]
    reply = choice["message"]
    calls = reply.get("tool_calls") or []
    reasoning = reply.get("reasoning_content")
    n = first["usage"]["completion_tokens_details"]["reasoning_tokens"]
    require(
        choice["finish_reason"] in {"stop", "tool_calls"}
        and (calls or (reply.get("content") or "").strip()),
        "initial reply has no complete call or text",
    )
    require(
        isinstance(reasoning, str) and reasoning.strip() and n > 0, "initial reply has no reasoning"
    )
    # Round-trip the response unchanged except for reasoning spelling. Tool results are inert.
    assistant = {key: reply[key] for key in ("role", "content", "tool_calls") if key in reply}
    tail = [
        {"role": "tool", "tool_call_id": call["id"], "content": "Synthetic check complete."}
        for call in calls
    ] or [{"role": "user", "content": "Acknowledge with one word."}]
    details = [{"type": "reasoning.text", "text": reasoning, "index": 0}]
    replay = chat("details", [prompt, {**assistant, "reasoning_details": details}, *tail])["usage"]
    reuse = replay["prompt_tokens_details"]
    path = reuse["ninfer"]["prefix_reuse_path"]
    require(
        path == "append_frontier" and reuse["cached_tokens"] > 0,
        f"details replay reused via {path}",
    )
    control = chat("control", [prompt, assistant, *tail])["usage"]
    delta = replay["prompt_tokens"] - control["prompt_tokens"]
    require(
        delta > 0 and abs(delta - n) <= max(4, n // 5),
        f"details grew prompt by {delta} tokens; expected approximately {n}",
    )
    chat(
        "conflict",
        [
            prompt,
            {
                **assistant,
                "reasoning_content": reasoning,
                "reasoning_details": [{**details[0], "text": "Different reasoning."}],
            },
            *tail,
        ],
    )

    lines = log.read_text(errors="replace").splitlines()
    for tag, history in (
        ("initial", "0/0"),
        ("details", "1/1(reasoning_details)"),
        ("control", "0/1"),
        ("conflict", "1/1(reasoning_content,reasoning_details;conflicts=1)"),
    ):
        matching = [
            line
            for line in lines
            if f'"ninfer-replay-smoke/{tag}"' in line and line.endswith("→ submitted")
        ]
        require(
            len(matching) == 1
            and f" history_reasoning={history} " in matching[0]
            and " thinking=on " in matching[0],
            f"{tag}: missing expected submission log",
        )
    print(
        f"Initial {'tool call' if calls else 'text'}; reasoning={n} tokens; "
        f"prompt delta={delta}; reuse={path} ({reuse['cached_tokens']} tokens); conflicts=1.",
        flush=True,
    )


def stop_child(child, grace):
    if child.poll() is None:
        child.terminate()
        try:
            return child.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            print(f"Killing own PID {child.pid} after TERM grace", flush=True)
            child.kill()
    return child.wait()


def supervise(capture, deadline):
    """Container owner: run one server and attest its exact child has been reaped."""
    mono_deadline = monotonic() + min(deadline - time(), MAX_SLOT - CLEANUP_RESERVE)
    server = None
    client = None
    try:
        preflight = subprocess.run(["pgrep", "-x", "ninfer-serve"], timeout=3, check=False)
        require(
            preflight.returncode == 1, "existing ninfer-serve or failed container process check"
        )
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((LOOPBACK, PORT))
        with (capture / "server.log").open("ab", buffering=0) as log:
            require(
                active(deadline, mono_deadline) and not (capture / "stop").exists(),
                "deadline or stop before server launch",
            )
            server = subprocess.Popen(
                server_command(capture),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            (capture / "server.pid").write_text(f"{server.pid}\n")
            client = subprocess.Popen(
                [sys.executable, "-I", __file__, "--client", str(capture)],
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            while active(deadline, mono_deadline) and not (capture / "stop").exists():
                require(server.poll() is None, "server exited during smoke; see server.log")
                status = client.poll()
                if status is not None:
                    return status if status >= 0 else 128 - status
                sleep(0.25)
            raise RuntimeError("smoke deadline or stop; see server.log")
    finally:
        try:
            if client is not None:
                stop_child(client, 2)
        finally:
            if server is not None:
                stop_child(server, TERM_GRACE)
            # Atomic receipt: only the parent may publish it, after wait or before any launch.
            receipt = capture / "receipt.tmp"
            receipt.write_text("not-started\n" if server is None else f"reaped {server.pid}\n")
            receipt.replace(capture / "receipt")


def confirm_cleanup(capture, docker):
    try:
        (capture / "stop").touch()
        docker.wait(timeout=CLEANUP_RESERVE - 5)
        receipt = (capture / "receipt").read_text().strip()
        pid_file = capture / "server.pid"
        if pid_file.exists():
            pid = int(pid_file.read_text())
            require(
                pid > 0 and receipt == f"reaped {pid}", "server reap receipt does not match PID"
            )
        else:
            require(receipt == "not-started", "missing server PID for reap receipt")
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        # A lost Docker client is not evidence that its command stopped or never started.
        print(
            f"Cleanup unconfirmed ({exc}); host PID {os.getpid()} is holding both GPU locks. "
            f"Inspect {capture} and {CONTAINER} before releasing it.",
            file=sys.stderr,
            flush=True,
        )
        while True:
            sleep(60)


def run_live():
    mono_start = monotonic()
    start = time()
    zone = host_zone()
    deadline = work_deadline(start, zone)
    mono_deadline = mono_start + (deadline - start)
    with QUEUE_LOCK.open("a") as queue:
        fcntl.flock(queue, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with GPU_LOCK.open("a") as gpu:
            fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
            ram_gate()
            capture = Path(tempfile.mkdtemp(prefix="gpu-smoke.", dir=DIRECTORY))
            mounted = CONTAINER_DIRECTORY / capture.name
            print(
                f"Capture: {capture}; work cutoff: {datetime.fromtimestamp(deadline, zone).isoformat()}",
                flush=True,
            )
            (capture / "server.log").touch()
            for flag, path in (
                ("-f", mounted / "server.log"),
                ("-x", SERVER),
                ("-r", CONTAINER_DIRECTORY / "gpu_smoke.py"),
            ):
                subprocess.run(
                    ["docker", "exec", CONTAINER, "test", flag, str(path)], timeout=5, check=True
                )
            check_idle(deadline, mono_deadline)
            ram_gate()
            deadline = min(
                deadline, work_deadline(time(), zone), time() + mono_deadline - monotonic()
            )
            require(
                active(deadline, mono_deadline), "interrupted or out of time before docker exec"
            )
            with (capture / "gate.log").open("wb") as log:
                docker = subprocess.Popen(
                    docker_command(mounted, deadline),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    while active(deadline, mono_deadline) and docker.poll() is None:
                        sleep(0.25)
                    status = docker.poll()
                finally:
                    confirm_cleanup(capture, docker)
            require(
                status == 0 and not INTERRUPT.received,
                f"smoke failed (status={status}); see {capture}",
            )
            print("PASS: reasoning replay smoke and exact-PID cleanup confirmed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--authorized-exclusive-window", action="store_true")
    mode.add_argument("--supervise", nargs=2, help=argparse.SUPPRESS)
    mode.add_argument("--client", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.dry_run:
        capture = CONTAINER_DIRECTORY / "gpu-smoke.DRY-RUN"
        print(f"Locks (nonblocking): {QUEUE_LOCK}, then {GPU_LOCK}")
        print(f"Local clock from /etc/localtime: {datetime.now(host_zone()).isoformat()}")
        print("20-minute slot ending before the next weekday 09:10, with 60 s cleanup reserve.")
        print(shlex.join(docker_command(capture, "WORK_DEADLINE_EPOCH")))
        print(shlex.join(server_command(capture)))
        return 0
    if args.client:
        smoke(args.client)
        return 0
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
        signal.signal(sig, INTERRUPT.record)
    if args.supervise:
        directory, deadline = args.supervise
        return supervise(Path(directory), float(deadline))
    run_live()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
