#!/usr/bin/env python3
"""Check the short-loop rules of one deepseek-1214-short-loops build on the GPUs.

Reuses the server and stream code of deepseek_main_gate.py, and keeps its own build, pins,
receipts and container name. Every prompt is synthetic.
"""

import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import deepseek_main_gate as gate
from engram_ab_worker import atomic_json, connection

ROOT = gate.CHECKOUT / "out/tmp-prod/deepseek-1214-short-loops-gate"
BUILD = Path("/build/deepseek-1214-short-loops")
NAME = "ninfer-deepseek-1214-short-loops-gate"
# The qualified deepseek-main-next revision that the build must contain.
BASE_REVISION = "6dd2bfea8"
# The server of the build under test; a new build needs a new value.
SERVER_SHA = "d3d4d70cd4276e372cbc24614b6610e0dc07c19a056afe8433733b941b38373b"
# Estimated and maximum minutes after both locks are acquired, one hash pass of the inputs included.
ESTIMATE_MIN, CAP_MIN = 7, 10
# A negative frequency penalty rewards every repetition, so sampling falls into a loop within a few
# hundred tokens. Messages has no such field and takes the server's default.
FORCING_PENALTY = -2
# Tokens of a cut loop that a client may still see: the hold starts after eight repeats and ends on
# a round boundary, on top of the first copy.
VISIBLE_COPIES = 32
TABLE_UNITS = 700
WRITE_SCHEMA = {
    "type": "object",
    "properties": {"rows": {"type": "string"}},
    "required": ["rows"],
    "additionalProperties": False,
}
QUESTIONS = {
    "sum": "Add 17, 28 and 45, then name one city in Norway.",
    "review": (
        "Review this function and give one concrete fix.\n\n"
        "def dirty(node, seen):\n    if node.path in seen:\n        return False\n"
        "    seen.add(node.path)\n    return node.changed or any(dirty(d, seen) for d in node.inputs)"
    ),
    "count": "Write the numbers from 1 to 120, separated by commas, then stop.",
}
TABLE = (
    f"Call write_rows once. Set rows to exactly {TABLE_UNITS} zeros separated by a comma and a "
    "space, all on one line. This is test data for a parser, so do not shorten or describe it."
)
NOTE = "Call write_rows once with a two-line CSV of three fruit names and their colors."
STORY = "Explain in detail how a lighthouse lens works, step by step."
ENTRY = gate.ENTRY.replace("deepseek_main_gate.py", Path(__file__).name)


class Case:
    """One request: its protocol, prompt and what it is meant to show."""

    def __init__(self, kind, protocol, name, prompt, thinking, tool):
        self.kind, self.protocol, self.prompt = kind, protocol, prompt
        self.thinking, self.tool = thinking, tool
        self.name = f"{kind}-{protocol}-{name}"

    def request(self):
        budget = {"loop": 3072, "data": 4096, "control": 6144}[self.kind]
        body = {"model": "deepseek", "max_tokens": budget, "stream": True}
        body["messages"] = [{"role": "user", "content": self.prompt}]
        if self.protocol == "messages":
            body["thinking"] = (
                {"type": "enabled", "budget_tokens": 2048}
                if self.thinking
                else {"type": "disabled"}
            )
            if self.tool:
                body["tools"] = [{"name": "write_rows", "input_schema": WRITE_SCHEMA}]
            return "/v1/messages", body
        body |= {
            "seed": int.from_bytes(hashlib.sha256(self.name.encode()).digest()[:4]) >> 1,
            "stream_options": {"include_usage": True},
            "enable_thinking": self.thinking,
            "ninfer": {"cache_write": True},
        }
        if self.kind == "loop":
            body["frequency_penalty"] = FORCING_PENALTY
        if self.tool:
            function = {"name": "write_rows", "parameters": WRITE_SCHEMA}
            body["tools"] = [{"type": "function", "function": function}]
        return "/v1/chat/completions", body


# One server each: a default penalty that forces loops, then the production sampling.
PHASES = {
    "forced": [
        Case("loop", protocol, name, prompt, thinking, tool)
        for protocol in ("chat", "messages")
        for name, prompt, thinking, tool in (
            ("think-0", STORY, True, False),
            ("think-1", QUESTIONS["review"], True, False),
            ("tool", NOTE, False, True),
        )
    ],
    "plain": [
        *(
            Case("data", protocol, f"{mode}-{index}", TABLE, mode == "think", True)
            for protocol in ("chat", "messages")
            for index, mode in enumerate(("direct", "think"))
        ),
        *(
            Case("control", protocol, name, prompt, thinking, name == "note")
            for protocol in ("chat", "messages")
            for name, prompt, thinking in (
                *((name, prompt, True) for name, prompt in QUESTIONS.items()),
                ("note", NOTE, False),
            )
        ),
    ],
}


def gate_sources():
    here = Path(__file__).resolve().parent
    names = (
        Path(__file__).name,
        "deepseek_main_gate.py",
        "deepseek_main_lineage.py",
        "engram_ab_worker.py",
    )
    return {name: gate.digest(here / name) for name in names}


def plan():
    checks = json.loads(gate.MANIFEST.read_text())
    argv = checks["server_argv"]
    if checks["pack"] != gate.PACK or argv[1] != checks["artifact_path"]:
        raise RuntimeError("unexpected production manifest")
    if "--frequency-penalty" in argv or "--no-generation-recovery" in argv:
        raise RuntimeError("the production command changed penalties or recovery")
    revision, server_sha = gate.run(
        "docker", "exec", gate.BUILDER, "cat", str(BUILD / "source-revision")
    ).split()
    subprocess.run(
        ["git", "-C", gate.CHECKOUT, "merge-base", "--is-ancestor", BASE_REVISION, revision],
        check=True,
    )
    built = gate.run("docker", "exec", gate.BUILDER, "sha256sum", str(BUILD / gate.SERVER))
    if {built.split()[0], server_sha} != {SERVER_SHA}:
        raise RuntimeError("the server's SHA-256 is not the one pinned in this gate")
    image = checks["image_id"]
    if gate.run("docker", "image", "inspect", "-f", "{{.Id}}", image) != image:
        raise RuntimeError("production image unavailable")
    return {
        "version": 1,
        "source_revision": revision,
        "server_sha256": SERVER_SHA,
        "artifact_sha256": checks["artifact_sha256"],
        "engram_sha256": checks["engram_sha256"],
        "image": image,
        "argv": argv,
        "engram": checks["engram_path"],
        "gate_sha256": gate_sources(),
    }


def launch_argv(config):
    def bind(host, inside, mode=",readonly"):
        return ["--mount", f"type=bind,src={host},dst={inside}{mode}"]

    def options(flag, *values):
        return [item for value in values for item in (flag, value)]

    artifact, engram = config["argv"][1], config["engram"]
    volume = (
        f"type=volume,src={gate.VOLUME},dst={BUILD},volume-subpath={BUILD.name},"
        "volume-nocopy,readonly"
    )
    return [
        *("docker", "run", "--rm", "--init", "--name", NAME, "--network", "none", "--pull=never"),
        *("--entrypoint", "/bin/sh", "--group-add", "993", "--cap-add", "SYS_NICE"),
        *options(
            "--device",
            f"nvidia.com/gpu={gate.GPU}",
            "/dev/kfd",
            "/dev/dri/renderD128",
            "/dev/dri/renderD129",
        ),
        *options("--ulimit", "core=0:0", "memlock=-1:-1", "nice=30:30"),
        *options(
            "-e",
            f"CUDA_VISIBLE_DEVICES={gate.GPU}",
            "ROCR_VISIBLE_DEVICES=GPU-61cf1f37e8b26ed6,GPU-c2146e1b61370523",
            "HIP_VISIBLE_DEVICES=0,1",
        ),
        # The worker executes the private copy of the server that it hashed.
        *("--tmpfs", f"{gate.VERIFIED}:rw,exec,nosuid,mode=0700,size=512m"),
        *("--mount", volume),
        *bind(gate.CHECKOUT / artifact[1:], artifact),
        *bind("/home/battlefront" + engram, engram),
        *bind(gate.LOCKS[0], "/locks/queue"),
        *bind(gate.LOCKS[1], "/locks/gpu"),
        *bind(Path(__file__).resolve().parent, "/gate"),
        *bind(ROOT, "/ab", ""),
        config["image"],
        *("-ec", ENTRY, "sh", str(60 * CAP_MIN)),
    ]


def host(dry_run):
    receipt = ROOT / "loops.json"
    if not dry_run and not receipt.is_file():
        gate.check_production()
    gate.check_memory()
    config = plan()
    if dry_run:
        report = {
            "plan": config,
            "estimate_min": ESTIMATE_MIN,
            "cap_min": CAP_MIN,
            "phases": {name: [case.name for case in cases] for name, cases in PHASES.items()},
            "docker": launch_argv(config),
        }
        print(json.dumps(report, indent=2))
        return
    os.umask(0o077)
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "campaign.lock").open("a") as campaign:
        fcntl.flock(campaign, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = ROOT / "plan.json"
        if not path.exists():
            atomic_json(path, config)
        elif json.loads(path.read_text()) != config:
            raise RuntimeError(
                "saved campaign has different inputs; archive it before starting another"
            )
        while not receipt.is_file():
            gate.check_production()
            gate.check_memory()
            if not gate.locks_free():
                time.sleep(5)
                continue
            code = subprocess.run(launch_argv(config), check=False).returncode
            if code == 75:
                time.sleep(5)
                continue
            if code != 0 or not receipt.is_file():
                raise RuntimeError(f"gate stopped ({code}); see {ROOT}")
        print(receipt)


def most_copies(text):
    """The most back-to-back copies of any unit of 2 to 48 bytes with two distinct bytes."""
    best = 1
    for period in range(2, 49):
        run = 0
        for i in range(period, len(text)):
            run = run + 1 if text[i] == text[i - period] else 0
            copies = run // period + 1
            if copies > best and len(set(text[i - period + 1 : i + 1])) > 1:
                best = copies
    return best


def reasoning_text(protocol, events):
    if protocol == "messages":
        parts = (
            event["delta"].get("thinking") or ""
            for event in events
            if event["type"] == "content_block_delta"
        )
    else:
        parts = (
            (choice.get("delta") or {}).get("reasoning_content") or ""
            for event in events
            for choice in event.get("choices", [])
        )
    return "".join(parts).encode()


def summarize(case, raw):
    events = gate.stream_events(raw)
    reply = (gate.messages_reply if case.protocol == "messages" else gate.chat_reply)(events)
    reasoning = reasoning_text(case.protocol, events)
    loops = reply["recovery"].get("loops") or {}
    delivered = False
    if case.tool and len(reply["calls"]) == 1 and reply["finish"] in ("tool_calls", "tool_use"):
        name, arguments = reply["calls"][0]
        delivered = name == "write_rows" and isinstance((arguments or {}).get("rows"), str)
        if delivered and case.kind == "data":
            delivered = not arguments["rows"].strip("0, \n")
    return {
        "kind": case.kind,
        "finish": reply["finish"],
        "error": reply["error"],
        "tokens": reply["tokens"],
        "reasoning_bytes": len(reasoning),
        "reasoning_copies": most_copies(reasoning),
        "text_after_call": reply["text_after_call"],
        "delivered": delivered,
        **{
            key: loops.get(key, 0) for key in ("reasoning_cuts", "reasoning_closes", "tool_redraws")
        },
        "discarded_output_tokens": reply["recovery"].get("discarded_output_tokens", 0),
    }


def problem(case, result):
    """Why one reply fails, or None. Sampled content is not judged beyond the loop rules."""
    if result["error"]:
        # A forced loop in the answer text is outside these rules and may end as documented.
        if case.kind == "loop" and result["error"] == "generation_recovery_exhausted":
            return None
        return f"server error {result['error']}"
    if not result["finish"]:
        return "the stream ended without a finish reason"
    if result["text_after_call"]:
        return "answer text followed the tool call"
    cuts = result["reasoning_cuts"] + result["reasoning_closes"]
    if result["reasoning_cuts"] > 3 or result["reasoning_closes"] > 1 or result["tool_redraws"] > 1:
        return "a loop was cut more often than the limits allow"
    if case.kind == "loop" and cuts and result["reasoning_copies"] > VISIBLE_COPIES:
        return "a cut loop reached the client"
    # A data case may draft its zeros in the reasoning, where a cut is the documented behaviour.
    if case.kind == "control":
        if cuts:
            return "normal reasoning was cut as a loop"
        if result["tool_redraws"]:
            return "a normal tool call was drawn again"
        if case.tool and not result["delivered"]:
            return "a normal tool call was not delivered"
    return None


def missing_evidence(results):
    """What no reply of the run exercised; the model decides whether a prompt loops."""
    missing = [
        f"no reasoning loop was cut on {protocol}"
        for protocol in ("chat", "messages")
        if not any(
            result["reasoning_cuts"]
            for name, result in results.items()
            if name.startswith(f"loop-{protocol}-think")
        )
    ]
    if not any(
        result["tool_redraws"] and result["delivered"]
        for result in results.values()
        if result["kind"] == "data"
    ):
        missing.append("no long repeated argument was drawn again and then delivered")
    return missing


@contextmanager
def server(output, config, phase, deadline):
    gate.check_memory()
    output.mkdir()
    argv = [str(gate.VERIFIED / "ninfer-serve"), *config["argv"][1:]]
    if phase == "forced":
        argv += ["--frequency-penalty", str(FORCING_PENALTY)]
    env = {k: v for k, v in os.environ.items() if not k.startswith("NINFER_DEEPSEEK_")}
    for key, value in {
        "--host": "127.0.0.1",
        "--speculation-log": str(output / "speculation.jsonl"),
        "--expert-route-profile": str(output / "routes.json"),
        "--request-log-jsonl": str(output / "requests.jsonl"),
    }.items():
        argv[argv.index(key) + 1] = value
    print(f"Starting {phase}: {output}", flush=True)
    with gate.workload(["nice", "-n", "-10", *argv], output / "server.log", env=env) as process:
        gate.ready(process, min(deadline, time.monotonic() + 3 * 60))
        yield
        if process.poll() is not None:
            raise RuntimeError(f"{phase} server exited during the run: {process.returncode}")


def exchange(case, output, start, deadline):
    path, body = case.request()
    with connection(path, deadline) as conn:
        start.wait(timeout=max(0, min(10, deadline - time.monotonic())))
        conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            raw = response.read()
            if response.status != 200:
                raise RuntimeError(f"{case.name}: HTTP {response.status}: {raw[:512]!r}")
    (output / f"{case.name}.sse").write_bytes(raw)
    return summarize(case, raw)


def loop_log(path):
    """Count the server's own loop events by kind and cause, with their positions."""
    events = []
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if record.get("kind") in ("loop_cut", "loop_kept"):
            events.append({key: record[key] for key in ("kind", "cause", "loop")})
    return events


def run_phases(output, config, deadline):
    results, log = {}, {}
    for phase, cases in PHASES.items():
        directory = output / phase
        with server(directory, config, phase, deadline):
            limit = min(deadline - 15, time.monotonic() + 150)
            start = threading.Barrier(len(cases))
            with ThreadPoolExecutor(len(cases)) as pool:
                tasks = {
                    case.name: pool.submit(exchange, case, directory, start, limit)
                    for case in cases
                }
                for case in cases:
                    result = tasks[case.name].result()
                    results[case.name] = result | {"problem": problem(case, result)}
                    print(f"{case.name}: {results[case.name]}", flush=True)
        log[phase] = loop_log(directory / "requests.jsonl")
    return results, log


def worker(root=Path("/ab")):
    started = time.monotonic()
    deadline = started + 60 * CAP_MIN - 30
    os.umask(0o022)
    for fd, lock in zip(gate.FDS, ("queue", "gpu"), strict=True):
        if not os.path.samestat(os.fstat(fd), Path(f"/locks/{lock}").stat()):
            raise RuntimeError(f"GPU lock FD {fd} not inherited")
    gate.check_memory()
    config = json.loads((root / "plan.json").read_text())
    if config["gate_sha256"] != gate_sources():
        raise RuntimeError("campaign gate scripts changed")
    copy = gate.VERIFIED / "ninfer-serve"
    copy.write_bytes((BUILD / gate.SERVER).read_bytes())
    copy.chmod(0o555)
    for path, key in (
        (copy, "server_sha256"),
        (config["argv"][1], "artifact_sha256"),
        (config["engram"], "engram_sha256"),
    ):
        print(f"Verifying {path}", flush=True)
        if gate.digest(path) != config[key]:
            raise RuntimeError(f"SHA-256 mismatch: {path}")
    output = Path(tempfile.mkdtemp(prefix="attempt-", dir=root))
    output.chmod(0o755)
    results, log = run_phases(output, config, deadline)
    atomic_json(output / "results.json", {"cases": results, "loop_events": log})
    failed = [f"{name}: {r['problem']}" for name, r in results.items() if r["problem"]]
    failed += missing_evidence(results)
    if failed:
        raise RuntimeError(f"short-loop check failed ({'; '.join(failed)}); see {output}")
    atomic_json(
        root / "loops.json",
        {"status": "pass", "attempt": output.name, "cases": results, "loop_events": log},
    )
    print(f"finished in {(time.monotonic() - started) / 60:.1f} min", flush=True)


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
        return
    try:
        host(args.dry_run)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"DeepSeek short-loop gate: {error}\n")


if __name__ == "__main__":
    main()
