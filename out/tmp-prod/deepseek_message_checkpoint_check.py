#!/usr/bin/env python3
"""Check on all three GPUs what a chat keeps cached after its client drops a cancelled reply.

  program   the Program test of the turn frontier: every checkpoint equals a prefill that ends there
  engine    the Engine test in replay mode, with its cancelled and dropped reply
  served    two servers in turn, `before` and `after` the change, on the production command. At
            about 10,000 and 200,000 tokens each sends the same synthetic conversations and reports
            the cached tokens and the time to the first token of the request after the cancelled one

Without --execute this prints the container command. It refuses to start beside production or
without both GPU locks. A part that has passed with this very server is not run again; after a rebuild it is.
`served` holds the TIMED-RUN mark.
"""

import argparse
import http.client
import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import deepseek_codec_gate as codec
import deepseek_main_gate as gate

ROOT = gate.CHECKOUT / "out/tmp-prod/deepseek-1214-anon-mailbox-messages"
BUILDS = {
    "before": Path("/build/deepseek-1214-recheck-load"),
    "after": Path("/build/deepseek-1214-anon-mailbox"),
}
NAME = "ninfer-deepseek-message-checkpoint"
PACKS = gate.CHECKOUT / "models/deepseek-1214-packs"
PACK = Path(gate.PACK) / "step2/superset.ninfer"
ENGRAM = "/ai/deepseek-v4.1-flash-1214-ninfer/engram/deepseek-v4.1-flash-1214-engram-iq4nl.bin"
TESTS = {
    "program": ["tests/ninfer_deepseek_v4_1_flash_prefill_replay_real_test"],
    "engine": [gate.ENGINE_TEST, "--prefill-mode", "replay"],
}
# The image production runs.
IMAGE = "sha256:deda9bffb853fab9fb70f3d9d7c2cb2054b1c0b1e81dbfbec43cb315a4ab6b62"
PORT = 8002
LANES = 16
SIZES = (10_000, 200_000)
# Tokens of one synthetic log line, for the prompt sizes; the report gives the exact counts.
LINE_TOKENS = 19
# Minutes of the whole container, as an estimate and as the cap.
MINUTES = {"program": (4, 12), "engine": (8, 20), "served": (13, 30)}
ENTRY = codec.ENTRY.replace("deepseek_codec_gate.py", Path(__file__).name)
TOOL = {
    "type": "function",
    "function": {
        "name": "read_log",
        "description": "Read a build log.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}


def server_argv(arm):
    return [
        str(BUILDS[arm] / gate.SERVER),
        f"/models/{PACK}",
        *("--expert-profile", "decomp", "--ngram-table", ENGRAM, "--ngram-ram-capacity", "4096"),
        *("--expert-helper-pci", gate.HELPERS[0], "--expert-helper-pci", gate.HELPERS[1]),
        *("--expert-residency", "static", "--spec", "dspark", "--adaptive-draft"),
        *("--prefill-mode", "replay", "--host", "127.0.0.1", "--port", str(PORT)),
        *("--model-id", "deepseek", "--max-concurrency", str(LANES), "--max-context", "409600"),
        *("--kv-capacity", "2970000", "--kv-ram-capacity", "6144", "--kv-ram-system-prompts", "16"),
        *("--default-thinking-token-budget", "8192", "--temperature", "1.0", "--top-p", "1.0"),
        "--no-p-less-sampling",
    ]


def log_text(size, tag):
    lines = size // LINE_TOKENS
    return "\n".join(
        f"[{tag}-{line:05d}] step {line * 7 % 9973} compiled module_{line * 31 % 8191} without errors"
        for line in range(lines)
    )


def message(role, content, **extra):
    return {"role": role, "content": content, **extra}


def body(messages, thinking=True, tokens=8):
    value = {
        "model": "deepseek",
        "messages": messages,
        "tools": [TOOL],
        "temperature": 0,
        "max_tokens": tokens,
        "enable_thinking": thinking,
    }
    return value | ({"reasoning_effort": "high"} if thinking else {})


def post(value):
    connection = http.client.HTTPConnection("127.0.0.1", PORT, timeout=600)
    connection.request(
        "POST", "/v1/chat/completions", json.dumps(value), {"Content-Type": "application/json"}
    )
    response = connection.getresponse()
    if response.status != 200:
        raise RuntimeError(f"HTTP {response.status}: {response.read(500)!r}")
    return connection, response


def measure(value):
    connection, response = post(value)
    usage = json.loads(response.read())["usage"]
    connection.close()
    details = usage["prompt_tokens_details"]
    stats = details["ninfer"]
    return {
        "prompt": usage["prompt_tokens"],
        "cached": details["cached_tokens"],
        "source": stats["reuse_source"],
        "path": stats["prefix_reuse_path"],
        "first_token_seconds": round(stats["ttft_ms"] / 1000, 3),
    }


def cancel_after_first_tokens(value, deltas=5):
    """Stream the request and drop the connection in its thinking, as pi does on Escape."""
    connection, response = post(value | {"stream": True, "max_tokens": 4096})
    seen = 0
    while seen < deltas:
        line = response.readline()
        if not line:
            raise RuntimeError("the reply ended before it could be cancelled")
        seen += line.startswith(b"data: {") and b'"reasoning' in line
    response.close()
    connection.close()
    time.sleep(3)  # The server notices the closed connection at its next write.


def conversation(size, report):
    """One conversation whose replies are cancelled and dropped, as a client without them continues it."""
    tag = f"b{size}"
    system = message("system", "You are a careful build engineer. Answer briefly.")
    ask = message("user", log_text(size, tag) + "\n\nWhich of these steps failed?")
    chat = [system, ask]
    cancel_after_first_tokens(body(chat))
    follow = [*chat, message("user", "Look at the last ten steps only.")]
    report("next message after a cancelled reply", body(follow))
    report("the same prompt again", body(follow))

    call = {"id": "call_1", "type": "function"}
    call["function"] = {"name": "read_log", "arguments": json.dumps({"path": "build.log"})}
    tool = [
        *follow,
        message("assistant", "", tool_calls=[call], reasoning_content="I read the log."),
        message("tool", "All steps passed.\n", tool_call_id="call_1"),
    ]
    cancel_after_first_tokens(body(tool))
    after_tool = [*tool, message("user", "Never mind, count the steps.")]
    report("next message after a tool result and a cancelled reply", body(after_tool))

    # Other conversations take every lane, so the cancelled request's lane moves to RAM.
    cancel_after_first_tokens(body(after_tool))
    others = [
        body([system, message("user", f"Name {n + 3} colours.")], tokens=400) for n in range(LANES)
    ]
    with ThreadPoolExecutor(LANES) as pool:
        list(pool.map(measure, others))
    report(
        "next message, cancelled request in RAM", body([*after_tool, message("user", "And now?")])
    )

    if size == SIZES[0]:
        # Neither changes with the turn frontier: the text differs before the end of the last message.
        edited = [system, message("user", ask["content"][:-1] + ", if any?")]
        report("last message edited (not covered)", body(edited))
        report("thinking switched off (not covered)", body(edited, thinking=False))


def wait_ready(process):
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"the server ended with {process.returncode}")
        try:
            connection = http.client.HTTPConnection("127.0.0.1", PORT, timeout=2)
            connection.request("GET", "/health")
            if connection.getresponse().status == 200:
                return
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError("the server did not become ready")


def served(output):
    results = {}
    for arm in BUILDS:
        rows = results[arm] = []
        argv = ["nice", "-n", "-10", *server_argv(arm)]
        env = codec.rocr_environment(argv, os.environ)
        with gate.workload(argv, output / f"{arm}.log", env=env) as process:
            wait_ready(process)

            def report(case, value, arm=arm, rows=rows):
                row = {"case": case, **measure(value)}
                rows.append(row)
                print(arm, json.dumps(row), flush=True)

            for size in SIZES:
                conversation(size, report)
    problems = [
        f"{row['case']}: {row['prompt'] - row['cached']} of {row['prompt']} tokens prefilled again"
        for row in results["after"]
        if "not covered" not in row["case"] and row["prompt"] - row["cached"] > 100
    ]
    for before, after in zip(results["before"], results["after"], strict=True):
        if before["prompt"] != after["prompt"]:
            problems.append(f"{before['case']}: the two servers saw different prompts")
        print(
            f"{before['case']} ({before['prompt']} tokens): cached {before['cached']} -> "
            f"{after['cached']}, first token {before['first_token_seconds']} -> "
            f"{after['first_token_seconds']} s"
        )
    return results, problems


def gpu_test(part, output):
    env = os.environ | {
        "NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS": f"/models/{PACK}",
        "NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM": ENGRAM,
        "NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI": gate.HELPERS[0],
        "NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI": gate.HELPERS[1],
    }
    log = output / f"{part}.log"
    test, *options = TESTS[part]
    argv = [str(BUILDS["after"] / test), *options]
    with gate.workload(argv, log, env=codec.rocr_environment(argv, env)) as process:
        code = process.wait()
    print(log.read_text()[-3000:], flush=True)
    return {"exit": code}, [] if code == 0 else [f"the {part} test ended with {code}"]


def worker(part, output):
    server = gate.digest(BUILDS["after"] / gate.SERVER)
    results, problems = SERVED[part](output) if part in SERVED else gpu_test(part, output)
    status = "fail" if problems else "pass"
    (output / "result.json").write_text(
        json.dumps(
            {
                "status": status,
                "server_sha256": server,
                "rocr_driver_memory": codec.ROCR_DRIVER_MEMORY,
                "problems": problems,
                "results": results,
            },
            indent=1,
        )
        + "\n"
    )
    print(status.upper(), *problems, sep="\n  ", flush=True)
    return 1 if problems else 0


def launch_argv(part, output):
    def bind(host, inside, mode=",readonly"):
        return ["--mount", f"type=bind,src={host},dst={inside}{mode}"]

    argv = [
        *("docker", "run", "--rm", "--init", "--name", NAME, "--network", "none", "--pull=never"),
        *("--entrypoint", "/bin/sh", "--cap-add", "SYS_NICE", "--cpuset-cpus", "0-7,16-23"),
        *("--ulimit", "core=0:0", "--ulimit", "memlock=-1:-1", "--ulimit", "nice=30:30"),
        *("--device", f"nvidia.com/gpu={gate.GPU}", "-e", f"CUDA_VISIBLE_DEVICES={gate.GPU}"),
        *("--group-add", "993", "--device", "/dev/kfd"),
        *(item for node in codec.RENDER_NODES for item in ("--device", node)),
        *(
            "-e",
            f"ROCR_VISIBLE_DEVICES={','.join(codec.HELPER_UUIDS)}",
            "-e",
            "HIP_VISIBLE_DEVICES=0,1",
        ),
    ]
    for build in BUILDS.values():
        volume = f"type=volume,src={gate.VOLUME},dst={build},volume-subpath={build.name}"
        argv += ["--mount", f"{volume},volume-nocopy,readonly"]
    for index, lock in enumerate(gate.LOCKS):
        argv += bind(lock, f"/locks/{index}")
    argv += [
        *bind(Path(__file__).resolve().parent, "/gate"),
        *bind(output, "/ab", ""),
        *bind(PACKS / PACK, f"/models/{PACK}"),
        *bind(f"/home/battlefront{ENGRAM}", ENGRAM),
    ]
    return [*argv, IMAGE, "-ec", ENTRY, "sh", str(60 * MINUTES[part][1]), part, "--output=/ab"]


def passed(receipt):
    """Whether the part has passed with the server that is built now and today's ROCr setting."""
    if not receipt.is_file():
        return False
    value = json.loads(receipt.read_text())
    server = BUILDS["after"] / gate.SERVER
    built = gate.run("docker", "exec", gate.BUILDER, "sha256sum", str(server)).split()[0]
    keys = ("status", "server_sha256", "rocr_driver_memory")
    return [value.get(key) for key in keys] == ["pass", built, codec.ROCR_DRIVER_MEMORY]


def stop(signum, _frame):
    raise SystemExit(128 + signum)


# The parts that start servers and report times; the others run a program of TESTS.
SERVED = {"served": served}


def main(description):
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("part", choices=MINUTES)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    options = parser.parse_args()
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, stop)
    if options.worker:
        return worker(options.part, options.output)
    output = ROOT / options.part
    receipt = output / "result.json"
    if passed(receipt):
        print(f"already passed: {receipt}")
        return 0
    argv = launch_argv(options.part, output)
    if not options.execute:
        print(f"about {MINUTES[options.part][0]} minutes, at most {MINUTES[options.part][1]}")
        print(" ".join(argv))
        return 0
    gate.check_production()
    gate.check_memory()
    output.mkdir(parents=True, exist_ok=True)
    receipt.unlink(missing_ok=True)  # A run that ends early leaves none.
    try:
        with codec.timed_run("served" if options.part in SERVED else ""):
            return subprocess.run(argv, check=False).returncode
    except BaseException:
        # Killing the docker client leaves the container running.
        subprocess.run(["docker", "stop", "--time", "60", NAME], check=False, capture_output=True)
        raise


if __name__ == "__main__":
    sys.exit(main(__doc__))
