"""Offline S30 preflight, or the operator-only isolated pair Engine and served ABBA gate."""

import argparse
import concurrent.futures
import ctypes
import http.client
import json
import math
import os
import re
import runpy
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHECKOUT = Path("/src/out/worktrees/deepseek-s30")
GATE = CHECKOUT / "out/tmp-s30/gpu_gate.py"
SUPPORT = HERE.parents[2] / "deepseek-s31/out"
CONTAINER = "ninfer-builder-dual-gpu"
BUILD = Path("/build/deepseek-s30")
SERVER = {
    # S31 with only the settled timing overlay. The uninstrumented production binary reports
    # forward-only times for speculative rounds and is not a valid full-batch decode control.
    "A": Path("/build/deepseek-s30-control/ninfer-serve"),
    "B": BUILD / "apps/ninfer-serve",
}
OWNER_MAP = "served-ranked-mirrors"
PORT = 18084
PLAIN_SAMPLER_ID = 2  # LoggedSampler::Filtered
PLAIN_PRESET = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 0,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
}
VISIBILITY = {
    "CUDA_VISIBLE_DEVICES": "GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810",
    "HIP_VISIBLE_DEVICES": "0,1",
    "ROCR_VISIBLE_DEVICES": "GPU-61cf1f37e8b26ed6,GPU-c2146e1b61370523",
}
S31 = runpy.run_path(str(SUPPORT / "tmp-s31/gpu_gate.py"))
SHARED = S31["common"]()
ENGINE_CASES = S31["ENGINE_CASES"]
LEGS = S31["LEGS"]
CELLS = S31["CELLS"]
WEIGHTS, ENGRAM = S31["WEIGHTS"], S31["ENGRAM"]
HOT, COLD = S31["PAIR"]
GATE_MINUTES = 60
STAGES = (("engine", 30), *((leg, 7) for leg in LEGS), ("compare", 1))


def server_args(work):
    # Production launcher settings: plain sampling, replay prefill and 2970000 KV tokens.
    # Both arms inherit the registered DeepSeek plain preset; the scorer checks its resolution.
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
        "262144",
        "--max-concurrency",
        "16",
        "--kv-ram-capacity",
        "6144",
        "--kv-ram-system-prompts",
        "16",
        "--default-thinking-token-budget",
        "8192",
        "--default-max-tokens",
        "32768",
        "--pending-timeout-ms",
        "900000",
        "--expert-route-profile",
        str(work / "routes.json"),
        "--speculation-log",
        str(work / "speculation.jsonl"),
        "--request-log-jsonl",
        str(work / "requests.jsonl"),
    ]


def engine_command(*args):
    return [
        "ctest",
        "--test-dir",
        str(BUILD),
        "--parallel",
        "1",
        "-R",
        S31["ENGINE_REGEX"],
        *args,
    ]


def check_inputs():
    if any(os.environ.get(name) != "" for name in VISIBILITY):
        raise RuntimeError("offline preflight requires all GPU visibility variables empty")
    if (HERE / "gpu").exists():
        raise RuntimeError("archive out/tmp-s30/gpu before starting another gate")
    SHARED["check_port"](PORT)
    for path in (WEIGHTS, ENGRAM):
        if not path.is_file() or not os.access(path, os.R_OK):
            raise RuntimeError(f"missing input: {path}")
    for arm, server in SERVER.items():
        binary = server.resolve(strict=True)
        S31["require_compiled_marker"](binary, OWNER_MAP)
        help_text = subprocess.check_output([binary, "--help"], text=True, timeout=5)
        args = server_args(HERE / "gpu" / (arm + "1"))
        for flag in [*args, "--host", "--port", "--model-id"]:
            if flag.startswith("--") and flag not in help_text:
                raise RuntimeError(f"{arm} lacks {flag}")
        print(f"{arm}: {binary} ({OWNER_MAP}), replay, 2970000 KV, plain T=1.0 top-p=1.0")
    listed = subprocess.check_output(engine_command("--show-only=json-v1"), text=True, timeout=5)
    tests = json.loads(listed)["tests"]
    if {test["name"] for test in tests} != set(ENGINE_CASES):
        raise RuntimeError("unexpected CTest Engine suite")
    for test in tests:
        if not os.access(test["command"][0], os.X_OK):
            raise RuntimeError(f"missing Engine binary: {test['name']}")
    print(f"offline preflight: {len(tests)} Engine cases, {len(CELLS)} cells per leg, port {PORT}")


def engine_gate(directory):
    env = {
        **os.environ,
        "NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS": str(WEIGHTS),
        "NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM": str(ENGRAM),
        "NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI": HOT,
        "NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI": COLD,
        "NINFER_DEEPSEEK_V4_1_FLASH_REPLAY_DSPARK": "1",
    }
    with (directory / "engine.log").open("x+") as log:
        subprocess.run(
            engine_command("--output-on-failure", "--no-tests=error"),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
        log.seek(0)
        passed = set(re.findall(r"(ninfer_\w+_real_test)\s+\.+\s+Passed", log.read()))
    if passed != set(ENGINE_CASES):
        raise RuntimeError("an Engine case did not pass; see engine.log")


def drive(work, leg):
    # The readiness probe already verified this invocation's unique model ID. Verify ownership
    # and the exact map on both arms before issuing any measured request.
    S31["check_startup"](work, "B")
    model = os.environ["S33_MODEL_ID"]
    cells = CELLS if leg.endswith("1") else CELLS[::-1]
    with (work / "cells.jsonl").open("x", buffering=1) as manifest:
        for panel, rows, budget in cells:
            barrier = threading.Barrier(rows, timeout=5)
            offset = (100_000 if panel == "code" else 200_000) + rows * 100

            def completion(
                row, barrier=barrier, panel=panel, rows=rows, budget=budget, offset=offset
            ):
                seed = offset + row
                body = json.dumps(
                    {
                        "model": model,
                        "seed": seed,
                        "max_completion_tokens": budget,
                        "enable_thinking": True,
                        "ninfer": {"cache_write": False},
                        "messages": [{"role": "user", "content": S31["prompt"](panel, rows, row)}],
                    }
                )
                conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=75)
                try:
                    barrier.wait()
                    conn.request(
                        "POST", "/v1/chat/completions", body, {"Content-Type": "application/json"}
                    )
                    reply = conn.getresponse()
                    result = json.load(reply)
                    if reply.status != 200:
                        raise RuntimeError(f"HTTP {reply.status} for seed {seed}: {result}")
                    return {"seed": seed, **result["usage"]}
                finally:
                    conn.close()

            start = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(rows) as pool:
                requests = list(pool.map(completion, range(rows)))
            print(
                json.dumps(
                    {
                        "panel": panel,
                        "rows": rows,
                        "budget": budget,
                        "requests": requests,
                        "wall_seconds": time.monotonic() - start,
                    }
                ),
                file=manifest,
            )


def summarize(work, *, require_policy=False):
    jsonl = S31["jsonl"]
    cells = jsonl(work / "cells.jsonl")
    if Counter((c["panel"], c["rows"], c["budget"]) for c in cells) != Counter(CELLS):
        raise RuntimeError("incomplete served cells")
    trace = jsonl(work / "speculation.jsonl")
    if (
        not trace
        or trace[-1]["type"] != "drops"
        or any(r["type"] == "drops" and r["count"] for r in trace)
    ):
        raise RuntimeError("incomplete or lossy speculation log")
    reqs = [r for r in trace if r["type"] == "request"]
    if reqs and reqs[0]["id"] == 1 and reqs[0]["prompt_tokens"] < 64:
        reqs.pop(0)  # Startup warmup, not a measured request.
    if len(reqs) != sum(c["rows"] for c in cells) or any(
        r["sampler"] != PLAIN_SAMPLER_ID
        or r["temperature"] != PLAIN_PRESET["temperature"]
        or r["outcome"] != 0
        for r in reqs
    ):
        raise RuntimeError("request outcomes or sampler differ from the pinned plain cells")
    timing = {r["batch"]: r for r in trace if r["type"] == "timing"}
    if require_policy and any(
        r.get("role") not in {"selected", "pool_probe", "timing_probe"}
        or not {"draft_ms", "settlement_ms", "graph_preparations"} <= r.keys()
        for r in timing.values()
    ):
        raise RuntimeError("candidate is missing DSpark phase or policy telemetry")
    round_rows = defaultdict(list)
    for r in trace:
        if r["type"] == "round":
            round_rows[r["batch"]].append(r)
    done = {
        r["request"]["sampling"]["seed"]: r
        for r in jsonl(work / "requests.jsonl")
        if r["event"] == "request_done"
    }
    summary = {}
    offset = 0
    for c in cells:
        rows = c["rows"]
        requests = reqs[offset : offset + rows]
        offset += rows
        ids = {r["id"] for r in requests}
        http = c["requests"]
        if Counter((r["prompt_tokens"], r["output_tokens"]) for r in requests) != Counter(
            (r["prompt_tokens"], r["completion_tokens"]) for r in http
        ):
            raise RuntimeError("Engine and HTTP counts differ")
        for r in http:
            seed = r["seed"]
            sampling = done[seed]["request"]["sampling"]
            if sampling["p_less"] is not False or any(
                sampling[key] != value for key, value in PLAIN_PRESET.items()
            ):
                raise RuntimeError(f"resolved sampler for seed {seed} differs from plain preset")
        mix, full_rounds, full_tokens, full_settled_ms = Counter(), 0, 0, 0.0
        roles = Counter()
        graph_rounds, graph_ms, draft_ms = 0, 0.0, 0.0
        for batch, members in round_rows.items():
            if not any(r["id"] in ids for r in members):
                continue
            sample = timing[batch]
            if (
                any(r["id"] not in ids or r["sampler"] != PLAIN_SAMPLER_ID for r in members)
                or not sample["helper"]
                or not sample["valid"]
                or not math.isfinite(sample["replay_ms"])
                or sample["replay_ms"] <= 0
                or any((r["c"], r["k"]) != (sample["c"], sample["k"]) for r in members)
            ):
                raise RuntimeError("mixed wave, changed sampler or missing pair timing")
            mix[f"{sample['c']}/{sample['k']}"] += 1
            if sample["c"] == rows and len(members) == rows:
                full_rounds += 1
                full_tokens += sum(r["published"] for r in members)
                # On both pinned binaries this is decode, or speculate plus resolve. Count
                # each compact batch's settled Program time once, irrespective of its K.
                full_settled_ms += sample["replay_ms"]
                if "role" in sample:
                    roles[sample["role"]] += 1
                    draft_ms += sample["draft_ms"]
                    if sample["graph_preparations"]:
                        graph_rounds += 1
                        graph_ms += sample["replay_ms"]
        tokens = sum(r["completion_tokens"] for r in http)
        issues = []
        if full_rounds < 32:
            issues.append("fewer than 32 full-batch rounds")
        if full_tokens < 0.6 * (tokens - rows):
            issues.append("less than 60% full-batch decode coverage")
        if any(r["completion_tokens"] < 0.8 * c["budget"] for r in http):
            issues.append("request under 80% of its output budget")
        if any(done[r["seed"]]["recovery"]["attempts"] for r in http):
            issues.append("request recovery")
        summary[f"{c['panel']}-C{rows}"] = {
            "mix": mix,
            "full_rounds": full_rounds,
            "full_tokens": full_tokens,
            "output_tokens": tokens,
            "settled_decode_tok_s": 1000 * full_tokens / full_settled_ms if full_settled_ms else 0,
            "wall_tok_s": tokens / c["wall_seconds"],
            "representative": not issues,
            "representativeness_issues": issues,
        }
        if roles:
            summary[f"{c['panel']}-C{rows}"]["full_batch_policy"] = {
                "roles": roles,
                "draft_ms": draft_ms,
                "graph_preparation_rounds": graph_rounds,
                "settled_ms_in_graph_preparation_rounds": graph_ms,
            }
    (work / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def compare(directory):
    summaries = [json.loads((directory / leg / "summary.json").read_text()) for leg in LEGS]
    keys = {f"{panel}-C{rows}" for panel, rows, _ in CELLS}
    if any(set(s) != keys for s in summaries):
        raise RuntimeError("incomplete ABBA")
    comparison = {}
    for key in sorted(keys):
        a1, b1, b2, a2 = legs = [s[key] for s in summaries]
        issues = [
            f"{name}: {issue}"
            for name, leg in zip(LEGS, legs, strict=True)
            for issue in leg["representativeness_issues"]
        ]
        for a, b, pair in ((a1, b1, "1"), (a2, b2, "2")):
            if not a["output_tokens"] or abs(b["output_tokens"] / a["output_tokens"] - 1) > 0.05:
                issues.append(f"pair {pair}: output counts differ by more than 5%")
        result = {}
        for metric in ("settled_decode_tok_s", "wall_tok_s"):
            rates = [leg[metric] for leg in legs]
            if not all(rate > 0 for rate in rates):
                issues.append(f"{metric}: missing positive timing")
                continue
            a, b, c, d = rates
            drift = {"A": abs(math.log(a / d)), "B": abs(math.log(b / c))}
            for arm, value in drift.items():
                if value > math.log(1.10):
                    issues.append(f"{arm} {metric}: within-arm drift over 10%")
            noise = max(drift.values())
            ratios = [b / a, c / d]
            floor = math.exp(-max(math.log(1.05), noise))
            result[metric] = {
                "b_over_a": ratios,
                "noise_floor": floor,
                "within_arm_drift": {arm: math.expm1(value) for arm, value in drift.items()},
                "meets_ratio_floor": min(ratios) >= floor,
            }
        comparison[key] = {"comparable": not issues, "comparability_issues": issues, **result}
    (directory / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    regressions = [
        key
        for key, cell in comparison.items()
        if cell["comparable"]
        and not (
            cell["settled_decode_tok_s"]["meets_ratio_floor"]
            and cell["wall_tok_s"]["meets_ratio_floor"]
        )
    ]
    inconclusive = [key for key, cell in comparison.items() if not cell["comparable"]]
    if regressions or inconclusive:
        raise RuntimeError(f"ABBA regressions: {regressions}; inconclusive: {inconclusive}")


def supervise(deadline, control):
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # Linux PR_SET_CHILD_SUBREAPER.
        raise OSError(ctypes.get_errno(), "PR_SET_CHILD_SUBREAPER")
    interrupted = False

    def interrupt(_sig, _frame):
        nonlocal interrupted
        interrupted = True

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)
    control.setblocking(False)
    watch = select.poll()
    watch.register(control, select.POLLIN)
    directory = HERE / "gpu"
    directory.mkdir(mode=0o700)
    # Keep the container's toolchain paths, but select the devices and discard inherited project
    # experiment knobs. Each stage gets the exact model, pair and runtime settings it needs.
    env = {k: v for k, v in os.environ.items() if not k.startswith("NINFER_")}
    env.update(VISIBILITY, S30_GPU_SUPERVISED="1")
    for name, minutes in STAGES:
        end = min(deadline, time.monotonic() + minutes * 60)

        def check(end=end, name=name):
            if interrupted or watch.poll(0) or time.monotonic() >= end - 16:
                raise TimeoutError(f"{name} interrupted, disconnected or out of time")

        check()
        print(f"S30 stage {name}", flush=True)
        child = subprocess.Popen(
            [sys.executable, "-I", str(GATE), "--stage", name], env=env, start_new_session=True
        )
        try:
            while SHARED["exited"](child) is None:
                check()
                watch.poll(100)
            check()
        finally:
            overdue, adopted = SHARED["cleanup"](child, end, control)
        if overdue or adopted or child.returncode != 0:
            raise RuntimeError(f"{name} failed or was not drained (exit {child.returncode})")


def stage(name):
    directory = HERE / "gpu"
    if name == "engine":
        engine_gate(directory)
    elif name == "compare":
        compare(directory)
    else:
        work = directory / name
        SHARED["serve"](
            work,
            SERVER[name[0]],
            server_args(work),
            [sys.executable, "-I", str(GATE), "--drive", name],
            port=PORT,
        )
        summarize(work, require_policy=name.startswith("B"))


def launch(run):
    deadline = time.monotonic() + GATE_MINUTES * 60
    runner = ["python3", "-I", str(GATE)]
    command = ["docker", "exec", "-i"]
    for name in VISIBILITY:
        command += ["-e", f"{name}="]
    status = subprocess.run(
        [*command, CONTAINER, *runner, "--check-inputs"], timeout=30, check=False
    ).returncode
    if status or not run:
        return status
    lock_dir = SUPPORT / "tmp-placement-ab"
    lock = runpy.run_path(str(lock_dir / "locked_exec.py"))
    container_lock_dir = CHECKOUT.parent / "deepseek-s31/out/tmp-placement-ab"
    return lock["locked_exec"](
        [*runner, "--supervise", str(deadline)],
        container_here=container_lock_dir,
        attach_stdin=True,
        preflight=lambda fds: SHARED["host_preflight"](deadline, fds),
        deadline=deadline,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument(
        "--run", action="store_true", help="reserve an idle pair and run the GPU gate"
    )
    mode.add_argument("--check-inputs", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--supervise", type=float, help=argparse.SUPPRESS)
    mode.add_argument("--stage", choices=[name for name, _ in STAGES], help=argparse.SUPPRESS)
    mode.add_argument("--drive", choices=LEGS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.check_inputs:
        check_inputs()
    elif args.supervise:
        with socket.socket(fileno=int(os.environ.pop("NINFER_LOCK_WATCH_FD"))) as control:
            supervise(args.supervise, control)
    elif args.stage or args.drive:
        if os.environ.get("S30_GPU_SUPERVISED") != "1":
            parser.error("internal stage requires the supervised GPU reservation")
        if args.stage:
            stage(args.stage)
        else:
            drive(HERE / "gpu" / args.drive, args.drive)
    else:
        raise SystemExit(launch(args.run))
