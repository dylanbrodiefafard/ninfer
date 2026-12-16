"""S31 isolated pair Engine and production-sampler ABBA, or an offline preflight."""

import argparse
import concurrent.futures
import http.client
import json
import mmap
import os
import re
import runpy
import select
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHECKOUT = Path("/src/out/worktrees/deepseek-s31")
GATE = CHECKOUT / "out/tmp-s31/gpu_gate.py"
CONTAINER = "ninfer-builder-dual-gpu"
BUILD = {"A": Path("/build/deepseek-morning"), "B": Path("/build/deepseek-s31")}
MAPS = {"A": "same_layer-be5b9edda07bdaee", "B": "served-ranked-mirrors"}
P5 = BUILD["B"] / "src/targets/deepseek_v4_1_flash/ninfer_deepseek_v4_1_flash_p5"
KV_CAPACITY = "2970000"
PREFILL_MODE = "replay"
ASSETS = Path("/ai/deepseek-v4.1-flash-ninfer")
WEIGHTS = ASSETS / "deepseek-v4.1-flash-gsq-rco-coder-dspark.ninfer"
ENGRAM = ASSETS / "deepseek-v4.1-engram-iq4nl.bin"
PAIR = ("0000:03:00.0", "0000:16:00.0")
PORT = 18083
SMALLEST_RECORD_BYTES = 7_741_440  # IQ1_M gate|up and down in the GSQ-RCO Coder inventory.
ENGINE_CASES = (
    "ninfer_deepseek_v4_1_flash_engine_real_test",
    "ninfer_deepseek_v4_1_flash_kv_tiers_real_test",
    "ninfer_deepseek_v4_1_flash_prefill_real_test",
    "ninfer_deepseek_v4_1_flash_dspark_logprobs_real_test",
    "ninfer_deepseek_v4_1_flash_engine_replay_real_test",
)
ENGINE_REGEX = "^(" + "|".join(ENGINE_CASES) + ")$"
DISPATCH_CASES = ("ninfer_iq_pair_round_partition_test", "ninfer_iq_pair_mailbox_test")
LEGS = ("A1", "B1", "B2", "A2")
SHAPES = ((1, 2048), (4, 768), (8, 640), (12, 512), (16, 512))
CELLS = tuple((panel, rows, budget) for panel in ("code", "prose") for rows, budget in SHAPES)


def common():
    return runpy.run_path(str(HERE.parent / "tmp-s33/gpu_run.py"))


def server_args(directory):
    return [
        str(WEIGHTS),
        "--ngram-table",
        str(ENGRAM),
        "--ngram-ram-capacity",
        "4096",
        "--expert-helper-pci",
        PAIR[0],
        "--expert-helper-pci",
        PAIR[1],
        "--expert-residency",
        "static",
        "--spec",
        "dspark",
        "--adaptive-draft",
        "--no-p-less-sampling",
        "--max-concurrency",
        "16",
        "--max-context",
        "262144",
        "--kv-capacity",
        KV_CAPACITY,
        "--prefill-mode",
        PREFILL_MODE,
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
        str(directory / "routes.json"),
        "--speculation-log",
        str(directory / "speculation.jsonl"),
        "--request-log-jsonl",
        str(directory / "requests.jsonl"),
    ]


def engine_command(*args):
    return ["ctest", "--test-dir", str(BUILD["B"]), "--parallel", "1", "-R", ENGINE_REGEX, *args]


def require_compiled_marker(binary, marker):
    with binary.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as elf:
        if elf[:4] != b"\x7fELF" or elf.find(marker.encode() + b"\0") < 0:
            raise RuntimeError(f"{binary} lacks compiled marker {marker}")


def check_inputs():
    common()["check_port"](PORT)
    if shutil.which("compute-sanitizer") is None:
        raise RuntimeError("missing compute-sanitizer")
    commands = [path / "apps/ninfer-serve" for path in BUILD.values()]
    commands += [BUILD["B"] / "tests" / case for case in DISPATCH_CASES]
    commands += [BUILD["B"] / "tests" / ENGINE_CASES[0], P5]
    for path in commands:
        if not os.access(path, os.X_OK):
            raise RuntimeError(f"missing executable: {path}")
    for path in (WEIGHTS, ENGRAM):
        if not path.is_file() or not os.access(path, os.R_OK):
            raise RuntimeError(f"missing input: {path}")
    require_compiled_marker(P5, "--stocked-copy-reference")
    for arm, build in BUILD.items():
        binary = (build / "apps/ninfer-serve").resolve(strict=True)
        require_compiled_marker(binary, MAPS[arm])
        print(f"{arm}: {binary} contains {MAPS[arm]}", flush=True)
        help_text = subprocess.check_output(
            [binary, "--help"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=5,
        )
        for flag in server_args(Path(".")):
            if flag.startswith("--") and flag not in help_text:
                raise RuntimeError(f"{arm} missing server option {flag}")
    listed = subprocess.check_output(engine_command("--show-only=json-v1"), text=True, timeout=5)
    if {test["name"] for test in json.loads(listed)["tests"]} != set(ENGINE_CASES):
        raise RuntimeError("CTest Engine suite discovery differs from the gate")
    print("S31 offline inputs, both CLIs, port and Engine test discovery checked", flush=True)


def engine_gate(directory):
    env = {
        **os.environ,
        "NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS": str(WEIGHTS),
        "NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM": str(ENGRAM),
        "NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI": PAIR[0],
        "NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI": PAIR[1],
        "NINFER_DEEPSEEK_V4_1_FLASH_REPLAY_DSPARK": "1",
    }
    env.pop("NINFER_DEEPSEEK_V4_1_FLASH_ADAPTIVE", None)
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
        raise RuntimeError("missing or skipped Engine case; see engine.log")


def dispatch_gate(directory):
    with (directory / "dispatch.log").open("x") as log:
        for tool in ("memcheck", "racecheck"):
            for case in DISPATCH_CASES:
                subprocess.run(
                    [
                        "compute-sanitizer",
                        "--tool",
                        tool,
                        "--error-exitcode",
                        "1",
                        BUILD["B"] / "tests" / case,
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )


def stocked_copy_gate(directory):
    # A fixed teacher-forced batch exercises real routing while keeping both runs' inputs
    # identical even if changing the card's BF16 partial changes a greedy sample.
    lanes, prompt_tokens, steps = 16, 512, 16
    panels = []
    for lane in range(lanes):
        state = 6100 + lane
        tokens = [0]
        for _ in range(prompt_tokens + 8 * lane + steps - 1):
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            tokens.append(1000 + (state >> 8) % 100000)
        panel = directory / f"lane-{lane}.json"
        panel.write_text(json.dumps(tokens))
        panels.append(panel)
    with (directory / "stocked-copy.log").open("x") as log:
        for dispatch in ("durable", "use"):
            subprocess.run(
                [
                    P5,
                    "--weights",
                    WEIGHTS,
                    "--engram-tier",
                    ENGRAM,
                    "--out",
                    directory / f"stocked-{dispatch}.json",
                    "--expert-helper-pci",
                    PAIR[0],
                    "--expert-helper-pci",
                    PAIR[1],
                    "--pair-placement",
                    "ranked-mirrors",
                    "--mirror-dispatch",
                    dispatch,
                    "--stocked-copy-reference",
                    directory / "stocked-reference.bin",
                    "--prefill-mode",
                    PREFILL_MODE,
                    "--kv-capacity",
                    KV_CAPACITY,
                    "--lanes",
                    str(lanes),
                    "--prompt",
                    str(prompt_tokens),
                    "--steps",
                    str(steps),
                    "--speed-rounds",
                    "0",
                    *panels,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    result = json.loads((directory / "stocked-use.json").read_text())
    if not result["ok"] or not sum(result["primary_copy_routes"]):
        raise RuntimeError("no qualified real Primary-to-helper stocked-copy route")


def prompt(panel, rows, row):
    if panel == "code":
        example = "".join(
            f"def test_sensor_{i:03d}():\n    assert normalize({i}, range=97) >= 0\n"
            for i in range(row * 100, row * 100 + 75)
        )
        task = (
            "Write a complete Python sensor normalization library and a large and diverse suite "
            "of explicit executable test cases. Cover ordinary and unusual inputs, and explain "
            "the design tradeoffs after the code. Do not use ellipses or summarize the tests."
        )
    else:
        example = "".join(
            f"Log {i:03d}: The survey crew measured the river before dawn. At station "
            f"{i % 41}, the gauge stood beside a flooded footbridge.\n"
            for i in range(row * 100, row * 100 + 75)
        )
        task = (
            "Use the notes to write a long novel chapter, with developed scenes, sensory detail, "
            "and dialogue. Include a distinct scene for each stage of the expedition. "
            "Do not outline or summarize instead of writing the chapter."
        )
    return f"Expedition {rows}-{row + 1}\n\n{example}\n{task}"


def check_startup(directory, arm):
    log = (directory / "server.log").read_text()
    maps = re.findall(r"^deepseek expert owner map=(\S+)\s", log, re.MULTILINE)
    if maps != [MAPS[arm]]:
        raise RuntimeError(f"{arm} started with {maps!r}, expected {MAPS[arm]}")
    if arm == "B":
        totals = re.findall(
            r"deepseek expert mirrors hot=(\d+)B cold=(\d+)B unused=(\d+)B/(\d+)B", log
        )
        if len(totals) != 1 or max(map(int, totals[0][2:])) >= SMALLEST_RECORD_BYTES:
            raise RuntimeError("candidate helper banks did not pack to within one smallest record")


def drive(directory, leg):
    check_startup(directory, leg[0])
    model = os.environ["S33_MODEL_ID"]  # Passed by the shared exact-child server launcher.
    cells = CELLS if leg.endswith("1") else CELLS[::-1]
    with (directory / "cells.jsonl").open("x", buffering=1) as manifest:
        for panel, rows, budget in cells:
            barrier = threading.Barrier(rows, timeout=5)
            offset = 100_000 * (1 if panel == "code" else 2) + rows * 100

            def completion(
                row, offset=offset, budget=budget, panel=panel, rows=rows, barrier=barrier
            ):
                seed = offset + row
                body = json.dumps(
                    {
                        "model": model,
                        "seed": seed,
                        "max_completion_tokens": budget,
                        "enable_thinking": True,
                        "messages": [{"role": "user", "content": prompt(panel, rows, row)}],
                        "ninfer": {"cache_write": False},
                    }
                )
                connection = http.client.HTTPConnection("127.0.0.1", PORT, timeout=75)
                try:
                    barrier.wait()
                    connection.request(
                        "POST", "/v1/chat/completions", body, {"Content-Type": "application/json"}
                    )
                    reply = connection.getresponse()
                    result = json.load(reply)
                    if reply.status != 200:
                        raise RuntimeError(f"HTTP {reply.status} for seed {seed}: {result}")
                    return {
                        "seed": seed,
                        **result["usage"],
                        "finish": result["choices"][0]["finish_reason"],
                    }
                finally:
                    connection.close()

            started = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(rows) as pool:
                requests = list(pool.map(completion, range(rows)))
            cell = {
                "panel": panel,
                "rows": rows,
                "budget": budget,
                "requests": requests,
                "wall_seconds": time.monotonic() - started,
            }
            print(json.dumps(cell), file=manifest)


def jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def summarize(directory):
    cells = jsonl(directory / "cells.jsonl")
    if {(c["panel"], c["rows"], c["budget"]) for c in cells} != set(CELLS):
        raise RuntimeError("missing ABBA cells")
    spec = jsonl(directory / "speculation.jsonl")
    if (
        not spec
        or spec[-1]["type"] != "drops"
        or any(r["type"] == "drops" and r["count"] for r in spec)
    ):
        raise RuntimeError("incomplete or lossy speculation log")
    requests = [r for r in spec if r["type"] == "request"]
    if requests and requests[0]["id"] == 1 and requests[0]["prompt_tokens"] < 64:
        requests.pop(0)  # Server startup warmup, not a measured request.
    if len(requests) != sum(c["rows"] for c in cells) or any(r["outcome"] != 0 for r in requests):
        raise RuntimeError("Engine request outcomes do not match the served waves")
    timings = {r["batch"]: r for r in spec if r["type"] == "timing"}
    round_rows = defaultdict(list)
    for r in spec:
        if r["type"] == "round":
            round_rows[r["batch"]].append(r)
    done = {
        r["request"]["sampling"]["seed"]: r
        for r in jsonl(directory / "requests.jsonl")
        if r["event"] == "request_done"
    }
    reports = {}
    offset = 0
    for cell in cells:
        panel, rows = cell["panel"], cell["rows"]
        batch_requests = requests[offset : offset + rows]
        ids = {r["id"] for r in batch_requests}
        offset += rows
        matches = defaultdict(list)
        mix = Counter()
        for batch, lane_rows in round_rows.items():
            if not any(r["id"] in ids for r in lane_rows):
                continue
            if any(r["id"] not in ids or r["sampler"] != 2 for r in lane_rows):
                raise RuntimeError("unexpected mixed wave or nonproduction sampler")
            timing = timings[batch]
            if not timing["valid"] or not timing["helper"] or timing["replay_ms"] <= 0:
                raise RuntimeError("missing paired decode timing")
            mix[f"{timing['c']}/{timing['k']}"] += 1
            if timing["c"] == rows:
                matches[timing["k"]].append(
                    (timing["replay_ms"], sum(r["published"] for r in lane_rows))
                )
        timings_by_k = {
            k: {
                "rounds": len(samples),
                "median_ms": statistics.median(r[0] for r in samples),
                "tokens_per_round": statistics.mean(r[1] for r in samples),
                "decode_tok_s": 1000 * sum(r[1] for r in samples) / sum(r[0] for r in samples),
            }
            for k, samples in matches.items()
        }
        http = cell["requests"]
        if Counter((r["prompt_tokens"], r["output_tokens"]) for r in batch_requests) != Counter(
            (r["prompt_tokens"], r["completion_tokens"]) for r in http
        ):
            raise RuntimeError("Engine/HTTP token counts differ")
        served = [done[r["seed"]] for r in http]
        reports[f"{panel}-C{rows}"] = {
            "mix": mix,
            "by_k": timings_by_k,
            "early": any(r["completion_tokens"] < 0.8 * cell["budget"] for r in http),
            "recovery": any(r["recovery"]["attempts"] for r in served),
            "output_tokens": sum(r["completion_tokens"] for r in http),
            "wall_tok_s": sum(r["completion_tokens"] for r in http) / cell["wall_seconds"],
            "prefill_tok_s": sum(r["result"]["computed_prefill_tokens"] for r in served)
            / sum(r["timings_seconds"]["prefill"] for r in served),
            "median_ttft_s": statistics.median(r["timings_seconds"]["ttft"] for r in served),
        }
    (directory / "summary.json").write_text(json.dumps(reports, indent=2) + "\n")


def report(directory):
    summaries = [json.loads((directory / leg / "summary.json").read_text()) for leg in LEGS]
    expected = {f"{panel}-C{rows}" for panel, rows, _ in CELLS}
    if any(set(summary) != expected for summary in summaries):
        raise RuntimeError("incomplete ABBA summary")
    output = {}
    for cell in summaries[0]:
        a1, b1, b2, a2 = arms = [s[cell] for s in summaries]
        ks = set.intersection(*(set(a["by_k"]) for a in arms))
        qualify = [k for k in sorted(ks) if all(a["by_k"][k]["rounds"] >= 32 for a in arms)]

        def distance(left, right):
            a, b = left["mix"], right["mix"]
            return 0.5 * sum(
                abs(a.get(k, 0) / sum(a.values()) - b.get(k, 0) / sum(b.values()))
                for k in a.keys() | b.keys()
            )

        pairs = ((a1, b1), (a2, b2))
        comparable = (
            bool(qualify)
            and all(
                sum(a["by_k"][k]["rounds"] for k in qualify) >= 0.6 * sum(a["mix"].values())
                for a in arms
            )
            and not any(a["early"] or a["recovery"] for a in arms)
            and all(
                distance(a, b) <= 0.15 and abs(b["output_tokens"] / a["output_tokens"] - 1) <= 0.05
                for a, b in pairs
            )
        )
        prefill = [b["prefill_tok_s"] / a["prefill_tok_s"] for a, b in pairs]

        def compare(k, legs):
            speed = [a["by_k"][k]["decode_tok_s"] for a in legs]
            drift = max(abs(speed[0] / speed[3] - 1), abs(speed[1] / speed[2] - 1))
            ratios = speed[1] / speed[0], speed[2] / speed[3]
            return max(ratios) < 1 - max(0.05, drift), min(ratios) > 1 + drift

        decisions = [compare(k, arms) for k in qualify]
        output[cell] = {
            "comparable": comparable,
            "regression": comparable and (any(loss for loss, _ in decisions) or max(prefill) < 0.9),
            "gain": comparable and any(win for _, win in decisions),
            "by_k": {
                k: {
                    field + "_b_over_a": [
                        b["by_k"][k][field] / a["by_k"][k][field] for a, b in pairs
                    ]
                    for field in ("median_ms", "decode_tok_s", "tokens_per_round")
                }
                for k in qualify
            },
            "prefill_b_over_a": prefill,
        }
    (directory / "comparison.json").write_text(json.dumps(output, indent=2) + "\n")
    if not all(cell["comparable"] for cell in output.values()):
        raise RuntimeError("inconclusive ABBA cell(s); see comparison.json")
    if any(cell["regression"] for cell in output.values()) or not any(
        cell["gain"] for cell in output.values()
    ):
        raise RuntimeError(
            "ABBA did not establish a win without material regression; see comparison.json"
        )


def supervise(deadline, control):
    shared = common()
    # Use the shared Linux child-subreaper cleanup protocol. Each stage has its own private
    # process group; only descendants of this invocation can be stopped.
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_CHILD_SUBREAPER")
    interrupted = False

    def interrupt(_sig, _frame):
        nonlocal interrupted
        interrupted = True

    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupt)
    control.setblocking(False)
    watch = select.poll()
    watch.register(control, select.POLLIN)
    directory = HERE / "gpu"
    directory.mkdir(mode=0o700)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": shared["UUID"],
        "HIP_VISIBLE_DEVICES": "0,1",
        "ROCR_VISIBLE_DEVICES": "GPU-61cf1f37e8b26ed6,GPU-c2146e1b61370523",
        "S31_GPU_SUPERVISED": "1",
    }
    env.pop("NINFER_DEEPSEEK_ROUND_TIMING", None)
    stages = [
        ("dispatch", 6),
        ("stocked-copy", 5),
        ("engine", 37),
        *((leg, 10) for leg in LEGS),
        ("report", 1),
    ]
    for name, minutes in stages:
        end = min(deadline, time.monotonic() + minutes * 60)

        def check_deadline(name=name, end=end):
            if interrupted or watch.poll(0) or time.monotonic() >= end - 16:
                raise RuntimeError(f"{name} interrupted or past deadline")

        check_deadline()
        print(f"S31 stage {name}", flush=True)
        child = subprocess.Popen(
            [sys.executable, "-I", str(GATE), "--stage", name], start_new_session=True, env=env
        )
        try:
            while shared["exited"](child) is None:
                check_deadline()
                watch.poll(100)
            check_deadline()
        finally:
            overdue, adopted = shared["cleanup"](child, end, control)
        if overdue or adopted or child.returncode != 0:
            raise RuntimeError(f"{name} failed or did not stop cleanly: {child.returncode}")


def stage(name):
    directory = HERE / "gpu"
    if name == "engine":
        engine_gate(directory)
    elif name == "dispatch":
        dispatch_gate(directory)
    elif name == "stocked-copy":
        stocked_copy_gate(directory)
    elif name == "report":
        report(directory)
    elif name in LEGS:
        work = directory / name
        common()["serve"](
            work,
            BUILD[name[0]] / "apps/ninfer-serve",
            server_args(work),
            [sys.executable, "-I", str(GATE), "--drive", name],
            port=PORT,
        )
        summarize(work)
    else:
        raise ValueError(f"unknown GPU stage: {name}")


def launch(dry_run):
    runner = ["python3", "-I", str(GATE)]
    if dry_run:
        return subprocess.run(
            [
                "docker",
                "exec",
                "-i",
                "-e",
                "CUDA_VISIBLE_DEVICES=",
                "-e",
                "HIP_VISIBLE_DEVICES=",
                "-e",
                "ROCR_VISIBLE_DEVICES=",
                CONTAINER,
                *runner,
                "--check-inputs",
            ],
            check=False,
            timeout=30,
        ).returncode
    preflight = launch(dry_run=True)
    if preflight:
        return preflight
    deadline = time.monotonic() + 90 * 60
    locked = runpy.run_path(str(HERE.parent / "tmp-placement-ab/locked_exec.py"))
    return locked["locked_exec"](
        [*runner, "--supervise", str(deadline)],
        container_here=CHECKOUT / "out/tmp-placement-ab",
        preflight=lambda fds: common()["host_preflight"](deadline, fds),
        deadline=deadline,
        attach_stdin=True,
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
    mode.add_argument("--stage", help=argparse.SUPPRESS)
    mode.add_argument("--drive", choices=LEGS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.check_inputs:
        check_inputs()
    elif args.supervise:
        with socket.socket(fileno=int(os.environ.pop("NINFER_LOCK_WATCH_FD"))) as watch_socket:
            supervise(args.supervise, watch_socket)
    elif args.stage or args.drive:
        if os.environ.get("S31_GPU_SUPERVISED") != "1":
            parser.error("internal stage requires a supervised GPU reservation")
        if args.stage:
            stage(args.stage)
        else:
            drive(HERE / "gpu" / args.drive, args.drive)
    else:
        raise SystemExit(launch(not args.run))
