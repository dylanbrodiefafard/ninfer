#!/usr/bin/env python3
"""Compare `--expert-pair-split layer-balanced` with `ranked` on one deepseek-1214-balance build.

Reuses the workload, telemetry and interval code of deepseek_main_gate.py, and keeps its own
build, pins, receipts and container name.
"""

import argparse
import fcntl
import json
import math
import os
import random
import re
import signal
import statistics
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import deepseek_main_gate as gate
from deepseek_main_gate import Cell
from engram_ab_worker import atomic_json, connection

ROOT = gate.CHECKOUT / "out/tmp-prod/deepseek-1214-balance-gate"
BUILD = Path("/build/deepseek-1214-balance")
NAME = "ninfer-deepseek-1214-balance-gate"
# The qualified deepseek-main-next revision that both splits must contain.
BASE_REVISION = "6dd2bfea8"
# Server and Engine test of the build under test; a new build needs new values.
SERVER_SHA = "75cb6617df9d87f9b62c305d41a62766df0c60f8917a08c36ab6d11f299a1841"
ENGINE_TEST_SHA = "d6318fac051a1212537e69a4d2b97d7ed079914b195cab1de77390c35805070c"
SPLITS = ("ranked", "layer-balanced")
# Estimated and maximum minutes after both locks are acquired. Each launch hashes the inputs once
# (about 3 of these minutes).
PARTS = {"engine": (14, 17), "timing": (8, 10), "ab": (46, 60)}
PAIRS = 6
PAIR_MINUTES = 8
CELLS = [
    Cell("code", 1, 3, 288, 128),
    Cell("prose", 1, 3, 288, 128),
    *(Cell(panel, c, 2, 544, 256) for c in (4, 6, 8) for panel in ("code", "prose")),
]
WIDTHS = (1, 4, 6, 8)
# The split passes if the lower 95% bound of the full-width decode delta exceeds this value at
# every width: a gain at C4, C6 and C8, and no loss beyond C1's resolution.
LOWER_BOUND_PCT = {1: -1, 4: 0, 6: 0, 8: 0}
TARGET_PCT = 4
# Fixed K2 gives both splits the same packed shapes: 3, 12, 24 and 36 columns.
TIMING_DRAFT = 2
TIMING_WIDTHS = (1, 4, 8, 12)
TIMING_TOKENS = 512
MIN_TIMED_ROUNDS = 40
ENGINE_CASES = {
    "profile-tiers": ["--expert-profiles", "--prefill-mode", "replay"],
    "engine-replay": ["--prefill-mode", "replay"],
}
# Long prompts are shuffled blocks of these scripts and notes, about 3.5 characters per token.
CORPUS = (
    "deepseek_main_gate.py",
    "engram-ab-1214.py",
    "engram_ab_worker.py",
    "start-deepseek-1214.sh",
    "test_deepseek_main_gate.py",
    "DEEPSEEK-MAIN.md",
)
BLOCK_LINES = 24
PREFILL_CHARS = 115_000
PREFILL_PROMPTS = 2
MIXED_CHARS = 57_000
MIXED_LANES = 4
MIXED_TOKENS = 400
LONG_METRICS = ("prefill_tok_s", "mixed_decode_tok_s", "mixed_completion_per_s")
ENTRY = gate.ENTRY.replace("deepseek_main_gate.py", "deepseek_balance_gate.py")


def gate_sources():
    here = Path(__file__).resolve().parent
    names = {
        Path(__file__).name,
        "deepseek_main_gate.py",
        "deepseek_main_lineage.py",
        "engram_ab_worker.py",
        *CORPUS,
    }
    return {name: gate.digest(here / name) for name in sorted(names)}


def pair_order(pair):
    return SPLITS[:: 1 if pair % 2 == 0 else -1]


def pair_cells(pair):
    """Give each cell order pairs in both arm orders."""
    return CELLS[:: 1 if pair // 2 % 2 == 0 else -1]


def plan():
    checks = json.loads(gate.MANIFEST.read_text())
    argv = checks["server_argv"]
    if checks["pack"] != gate.PACK or argv[1] != checks["artifact_path"]:
        raise RuntimeError("unexpected production manifest")
    if "--expert-pair-split" in argv or argv[argv.index("--expert-residency") + 1] != "static":
        raise RuntimeError("the production command must leave the static pair split unset")
    revision, server_sha = gate.run(
        "docker", "exec", gate.BUILDER, "cat", str(BUILD / "source-revision")
    ).split()
    subprocess.run(
        ["git", "-C", gate.CHECKOUT, "merge-base", "--is-ancestor", BASE_REVISION, revision],
        check=True,
    )
    built = gate.run(
        "docker",
        "exec",
        gate.BUILDER,
        "sha256sum",
        *(str(BUILD / path) for path in (gate.SERVER, gate.ENGINE_TEST)),
    ).split()[::2]
    if built != [SERVER_SHA, ENGINE_TEST_SHA] or server_sha != SERVER_SHA:
        raise RuntimeError("the build's SHA-256 values are not the ones pinned in this gate")
    image = checks["image_id"]
    if gate.run("docker", "image", "inspect", "-f", "{{.Id}}", image) != image:
        raise RuntimeError("production image unavailable")
    return {
        "version": 1,
        "source_revision": revision,
        "server_sha256": SERVER_SHA,
        "engine_test_sha256": ENGINE_TEST_SHA,
        "artifact_sha256": checks["artifact_sha256"],
        "engram_sha256": checks["engram_sha256"],
        "image": image,
        "argv": argv,
        "engram": checks["engram_path"],
        "gate_sha256": gate_sources(),
    }


def cap_seconds(parts):
    return 60 * sum(PARTS[part][1] for part in parts)


def launch_argv(config, parts):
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
        # The worker executes private copies of the binaries that it hashed.
        *("--tmpfs", f"{gate.VERIFIED}:rw,exec,nosuid,mode=0700,size=512m"),
        *("--mount", volume),
        *bind(gate.CHECKOUT / artifact[1:], artifact),
        *bind("/home/battlefront" + engram, engram),
        *bind(gate.LOCKS[0], "/locks/queue"),
        *bind(gate.LOCKS[1], "/locks/gpu"),
        *bind(Path(__file__).resolve().parent, "/gate"),
        *bind(ROOT, "/ab", ""),
        config["image"],
        *("-ec", ENTRY, "sh", str(cap_seconds(parts))),
        *(f"--only={part}" for part in parts),
    ]


def host(dry_run, parts):
    def unfinished():
        return [part for part in parts if not (ROOT / f"{part}.json").is_file()]

    if not dry_run and unfinished():
        gate.check_production()
    gate.check_memory()
    config = plan()
    if dry_run:
        report = {
            "plan": config,
            "parts": {
                part: dict(zip(("estimate_min", "cap_min"), PARTS[part], strict=True))
                for part in parts
            },
            "estimate_min": sum(PARTS[part][0] for part in parts),
            "cap_min": cap_seconds(parts) // 60,
            "engine": ENGINE_CASES,
            "timing": {"draft": TIMING_DRAFT, "widths": TIMING_WIDTHS},
            "ab_pairs": [
                {
                    "order": pair_order(pair),
                    "cells": [f"{cell.name} x{cell.waves}" for cell in pair_cells(pair)],
                }
                for pair in range(PAIRS)
            ],
            "docker": launch_argv(config, parts),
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
        while todo := unfinished():
            gate.check_production()
            gate.check_memory()
            if not gate.locks_free():
                time.sleep(5)
                continue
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


def engine_part(root, output, config, deadline):
    """Run the replay and profile/SSD Engine cases with the layer-balanced split."""
    env = os.environ | {
        "NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS": config["argv"][1],
        "NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM": config["engram"],
        "NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI": gate.HELPERS[0],
        "NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI": gate.HELPERS[1],
        "NINFER_DEEPSEEK_V4_1_FLASH_PAIR_SPLIT": "layer-balanced",
    }
    for name, options in ENGINE_CASES.items():
        receipt = root / f"engine-{name}.json"
        if receipt.exists():
            continue
        gate.check_memory()
        log = output / f"engine-{name}.log"
        print(f"Engine test {name}: {log}", flush=True)
        command = [str(gate.VERIFIED / Path(gate.ENGINE_TEST).name), *options]
        with gate.workload(command, log, env=env) as test:
            if test.wait(timeout=gate.remaining(deadline)) != 0:
                raise RuntimeError(f"Engine test failed ({test.returncode}): {log}")
        if name == "profile-tiers" and owner_map(log.read_text())["map"] != "layer-balanced":
            raise RuntimeError(f"the Engine test did not use the layer-balanced split: {log}")
        atomic_json(receipt, {"status": "pass", "log": str(log.relative_to(root))})
    return {"status": "pass", "split": "layer-balanced", "cases": list(ENGINE_CASES)}


def owner_map(console):
    """Read the startup placement report: the map, its digests and the durable bytes."""
    split = re.search(
        r"^deepseek decomp owner map=(\S+) layers without records hot=(\d+) cold=(\d+)$",
        console,
        re.MULTILINE,
    )
    digests = re.search(
        r"^deepseek expert placement owner=(\w+) hot=(\w+) cold=(\w+)$", console, re.MULTILINE
    )
    usable = re.search(
        r"^deepseek expert usable bytes primary=(\d+) hot=(\d+) cold=(\d+)$", console, re.MULTILINE
    )
    used = re.search(
        r"^deepseek decomp durable bytes primary=(\d+) hot=(\d+) cold=(\d+) "
        r"mirrors hot=(\d+) cold=(\d+)$",
        console,
        re.MULTILINE,
    )
    if not (split and digests and usable and used):
        raise RuntimeError("the server log lacks the startup placement report")
    return {
        "map": {"served-ranked-mirrors": "ranked"}.get(split[1], split[1]),
        "layers_without_records": {"hot": int(split[2]), "cold": int(split[3])},
        "digests": list(digests.groups()),
        "usable_bytes": [int(value) for value in usable.groups()],
        "durable_and_mirror_bytes": [int(value) for value in used.groups()],
    }


def require_owner_map(owners, split):
    empty = owners["layers_without_records"]
    if owners["map"] != split or (split == "layer-balanced" and any(empty.values())):
        raise RuntimeError(f"unexpected {split} placement: {owners}")


@contextmanager
def server(output, config, split, deadline, timing=False):
    """Start the build with one split. Timing runs add the round stamps and a fixed draft."""
    gate.check_memory()
    output.mkdir()
    log = output / "speculation.jsonl"
    argv = [str(gate.VERIFIED / "ninfer-serve"), *config["argv"][1:], "--expert-pair-split", split]
    env = {k: v for k, v in os.environ.items() if not k.startswith("NINFER_DEEPSEEK_")}
    if timing:
        argv.remove("--adaptive-draft")
        argv += ["--draft-tokens", str(TIMING_DRAFT)]
        env["NINFER_DEEPSEEK_ROUND_TIMING"] = "0"
    for key, value in {
        "--host": "127.0.0.1",
        "--speculation-log": str(log),
        "--expert-route-profile": str(output / "routes.json"),
        "--request-log-jsonl": str(output / "requests.jsonl"),
    }.items():
        argv[argv.index(key) + 1] = value
    print(f"Starting {split}{' with round timing' if timing else ''}: {output}", flush=True)
    started = time.monotonic()
    console = output / "server.log"
    with gate.workload(["nice", "-n", "-10", *argv], console, env=env) as process:
        gate.ready(process, min(deadline, started + 5 * 60))
        owners = owner_map(console.read_text()) | {"startup_s": time.monotonic() - started}
        require_owner_map(owners, split)
        # Wait for the built-in warm-up completion to reach the asynchronous log writer.
        offset, _ = gate.records(log, 0, 1, min(deadline, time.monotonic() + 10))
        yield log, offset, owners
        if process.poll() is not None:
            raise RuntimeError(f"{split} server exited during its visit: {process.returncode}")
    text = console.read_text().lower()
    if any(s in text for s in ("out of memory", "allocation failed", "memory allocation error")):
        raise RuntimeError(f"allocation failure with the {split} split: {console}")


def number_fields(line):
    return {k: float(v) for k, v in re.findall(r"([\w-]+)=(-?[\d.]+)", line)}


def timing_report(console, width):
    """Summarize the shutdown report's rounds of `width` lanes at the fixed draft.

    The 5090 waits for Hot first. A Cold wait after it means that Cold finished later than Hot,
    so the two waits add up to the round's exposed helper wait. Busy time is each R9700's own.
    """
    banks, pair, bank = {"hot": {}, "cold": {}}, None, None
    for line in console.splitlines():
        if line.startswith("round-timing-bank "):
            bank = line.split()[1]
            continue
        if not line.startswith("round-timing"):
            continue
        fields = number_fields(line)
        if (fields.get("rows"), fields.get("width")) != (width, TIMING_DRAFT + 1):
            continue
        kind = line.split()[0]
        if kind == "round-timing-pair":
            pair = fields
        elif kind == "round-timing":
            banks[bank]["rounds"] = fields
        elif kind == "round-timing-layer":
            banks[bank].setdefault("layers", {})[int(fields["layer"])] = fields
    if pair is None or not all("rounds" in value for value in banks.values()):
        raise RuntimeError(f"the round timing report has no C{width} rounds")
    result = {
        "pair_rounds": int(pair["valid"]),
        "p50_us": {
            name: pair.get(f"{name}-p50-us") for name in ("primary-local", "hot-wait", "cold-wait")
        },
        "helper_rounds": {name: int(value["rounds"]["rounds"]) for name, value in banks.items()},
    }
    if min(result["helper_rounds"].values()) < MIN_TIMED_ROUNDS:
        # The R9700 stamps of some import routes are absent; the pair percentiles still hold.
        return result | {"per_layer": None}
    layers = []
    for layer, hot in banks["hot"]["layers"].items():
        cold = banks["cold"]["layers"][layer]
        layers.append(
            {
                "layer": layer,
                "primary_local_us": hot["5090-local-us"],
                "hot_wait_us": hot["5090-wait-us"],
                "cold_extra_wait_us": cold["5090-wait-us"],
                "hot_busy_us": hot["R9700-busy-us"],
                "cold_busy_us": cold["R9700-busy-us"],
                "later": "cold" if cold["R9700-busy-us"] > hot["R9700-busy-us"] else "hot",
            }
        )
    return result | {
        "round_ms": banks["hot"]["rounds"]["replay-ms"],
        "total_ms": {
            key: sum(layer[f"{key}_us"] for layer in layers) / 1e3
            for key in ("primary_local", "hot_wait", "cold_extra_wait", "hot_busy", "cold_busy")
        },
        "later_layers": {
            side: [layer["layer"] for layer in layers if layer["later"] == side]
            for side in ("hot", "cold")
        },
        "per_layer": layers,
    }


def timing_part(root, output, config, deadline):
    """Show per card and layer which GPU is late, once with each split."""
    values = {}
    for split in SPLITS:
        receipt = root / f"timing-{split}.json"
        if not receipt.is_file():
            directory = output / f"timing-{split}"
            with server(directory, config, split, deadline, timing=True) as (log, ready, owners):
                offset = ready
                for c in TIMING_WIDTHS:
                    for panel in ("code", "prose"):
                        limit = min(deadline, time.monotonic() + 90)
                        results = gate.wave(panel, c, TIMING_TOKENS, "timing", limit)
                        offset, _ = gate.records(log, offset, len(results), limit)
            console = (directory / "server.log").read_text()
            widths = {f"C{c}": timing_report(console, c) for c in TIMING_WIDTHS}
            atomic_json(receipt, {"placement": owners, "widths": widths})
        values[split] = json.loads(receipt.read_text())
        for name, value in values[split]["widths"].items():
            shown = value.get("total_ms") or value["p50_us"]
            print(f"{split} {name}: {shown}; later {value.get('later_layers')}", flush=True)
    return {"status": "measured", "draft": TIMING_DRAFT, "splits": values}


def long_prompt(tag, characters):
    """Build a prompt of shuffled corpus blocks that shares no prefix with another tag."""
    here = Path(__file__).resolve().parent
    lines = [line for name in CORPUS for line in (here / name).read_text().splitlines()]
    blocks = [lines[i : i + BLOCK_LINES] for i in range(0, len(lines), BLOCK_LINES)]
    random.Random(tag).shuffle(blocks)
    text = "\n".join(line for block in blocks for line in block)
    if len(text) < characters:
        raise RuntimeError("the long-prompt corpus is too short")
    return f"Case {tag}. Review these shuffled excerpts.\n\n{text[:characters]}\n\nSummarize them."


def stream(body, deadline, arrivals):
    """Stream one completion, appending each token's arrival time; return its final usage."""
    usage = None
    with connection("/v1/chat/completions", deadline) as conn:
        conn.request(
            "POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"}
        )
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {response.read(2048)!r}")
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
                    logs = choice.get("logprobs") or {}
                    scored = (logs.get("content") or []) + (logs.get("reasoning_content") or [])
                    arrivals.extend([now] * len(scored))
            else:
                raise RuntimeError("missing [DONE]")
    if not usage or not arrivals:
        raise RuntimeError("a completion ended without usage or tokens")
    return usage


def long_request(tag, characters, deadline):
    """Prefill one uncached prompt; return its computed tokens and time to first token."""
    body = gate.request_body("prose", 1, 0, 2, tag)
    body["messages"] = [{"role": "user", "content": long_prompt(tag, characters)}]
    arrivals = []
    started = time.monotonic()
    usage = stream(body, deadline, arrivals)
    if (usage.get("prompt_tokens_details") or {}).get("cached_tokens"):
        raise RuntimeError("a long prompt reused cached tokens")
    return {
        "tokens": usage["prompt_tokens"],
        "ttft_s": arrivals[0] - started,
        "first": arrivals[0],
    }


def mixed_wave(tag, deadline):
    """Start a long prompt while four lanes decode; charge fixed work to the time it takes.

    Returns None when a lane ended before its share of the work, which sampling allows.
    """
    lanes = [[] for _ in range(MIXED_LANES)]
    tokens = gate.WINDOW_FIRST + MIXED_TOKENS + 2 * gate.WINDOW_SLACK
    with ThreadPoolExecutor(MIXED_LANES) as pool:
        tasks = [
            pool.submit(
                stream,
                gate.request_body("code", MIXED_LANES, row, tokens, tag),
                deadline,
                lanes[row],
            )
            for row in range(MIXED_LANES)
        ]
        while any(len(lane) < gate.WINDOW_FIRST for lane in lanes):
            gate.remaining(deadline)
            if any(task.done() for task in tasks):
                break
            time.sleep(0.005)
        ranks = [len(lane) for lane in lanes]
        started = time.monotonic()
        long = long_request(tag, MIXED_CHARS, deadline)
        for task in tasks:
            task.result()
    if any(len(lane) < rank + MIXED_TOKENS for lane, rank in zip(lanes, ranks, strict=True)):
        return None
    decoded = max(lane[rank + MIXED_TOKENS - 1] for lane, rank in zip(lanes, ranks, strict=True))
    return {
        "mixed_decode_tok_s": MIXED_LANES * MIXED_TOKENS / (decoded - started),
        "mixed_completion_per_s": 1 / (max(decoded, long["first"]) - started),
        "mixed_ttft_s": long["ttft_s"],
        "mixed_prompt_tokens": long["tokens"],
    }


def long_cell(pair, deadline):
    limit = min(deadline, time.monotonic() + 150)
    prompts = [
        long_request(f"pair{pair}-prefill{i}", PREFILL_CHARS, limit) for i in range(PREFILL_PROMPTS)
    ]
    for attempt in range(gate.WAVE_ATTEMPTS):
        mixed = mixed_wave(f"pair{pair}-mixed-try{attempt}", limit)
        if mixed is not None:
            break
    else:
        raise RuntimeError("mixed lanes kept ending before their share of the work")
    return mixed | {
        "prefill_tok_s": sum(p["tokens"] for p in prompts) / sum(p["ttft_s"] for p in prompts),
        "prefill_prompt_tokens": [p["tokens"] for p in prompts],
        "mixed_replaced": attempt,
    }


def visit(root, output, config, split, pair, deadline):
    cells = {}
    with server(output, config, split, deadline) as (log, ready, owners):
        offset = ready
        for cell in pair_cells(pair):
            # deepseek_main_gate calls this build's telemetry format "main".
            offset, cells[cell.name] = gate.measure_cell(cell, pair, "main", log, offset, deadline)
        # Last, because these requests are not matched against the speculation log.
        long = long_cell(pair, deadline)
    # The server keeps its route counts private to its container user; the campaign directory
    # already restricts them to the owner, who needs them to refit the placement prior.
    for directory in output.glob("routes.json.*"):
        directory.chmod(0o755)
        for snapshot in directory.iterdir():
            snapshot.chmod(0o644)
    return {
        "placement": owners,
        "log": str(log.relative_to(root)),
        "cells": cells,
        "long": long,
    }


def compare(pairs, value):
    ratios = [math.log(value(pair["layer-balanced"]) / value(pair["ranked"])) for pair in pairs]
    return gate.paired_interval(ratios, TARGET_PCT)


def ab_report(pairs):
    def cell(name, metric):
        return lambda visit: visit["cells"][name][metric]

    def pooled(names, metric):
        # Equal panel weights within each restart pair.
        return lambda visit: math.exp(
            statistics.fmean(math.log(visit["cells"][name][metric]) for name in names)
        )

    widths = {}
    for c in WIDTHS:
        names = [item.name for item in CELLS if item.c == c]
        widths[f"C{c}"] = {
            "lower_bound_must_exceed_pct": LOWER_BOUND_PCT[c],
            "full_width_tok_s": compare(pairs, pooled(names, "full_width_tok_s")),
            "cohort_tok_s": compare(pairs, pooled(names, "cohort_tok_s")),
            "panels": {name: compare(pairs, cell(name, "full_width_tok_s")) for name in names},
        }
    long = {
        metric: compare(pairs, lambda visit, metric=metric: visit["long"][metric])
        for metric in LONG_METRICS
    }
    unmet = [
        name
        for name, entry in widths.items()
        if entry["full_width_tok_s"]["ci95_pct"][0] <= entry["lower_bound_must_exceed_pct"]
    ]
    return {
        "verdict": {
            "metric": "full_width_tok_s, layer-balanced over ranked",
            "result": "inconclusive" if unmet else "pass",
            "unmet": unmet,
        },
        "widths": widths,
        "long": long,
    }


def print_report(report):
    def text(entry):
        low, high = entry["ci95_pct"]
        return f"{entry['delta_pct']:+.1f}% [{low:+.1f}, {high:+.1f}]"

    for name, entry in report["widths"].items():
        print(
            f"{name}: full width {text(entry['full_width_tok_s'])} (needs lower bound > "
            f"{entry['lower_bound_must_exceed_pct']:+d}%); cohort {text(entry['cohort_tok_s'])}"
        )
    for metric, entry in report["long"].items():
        print(f"{metric}: {text(entry)}")
    print(f"Decode verdict: {report['verdict']['result']} {report['verdict']['unmet']}", flush=True)


def ab_part(root, output, config, deadline):
    pairs = []
    for pair in range(PAIRS):
        # Adjacent visits are the unit of comparison, so an interrupted pair starts over.
        receipt = root / "ab" / f"pair-{pair}.json"
        if not receipt.is_file():
            if deadline - time.monotonic() < 60 * PAIR_MINUTES:
                raise TimeoutError(f"too little time left for pair {pair}; rerun to resume")
            visits = {
                split: visit(root, output / f"pair-{pair}-{split}", config, split, pair, deadline)
                for split in pair_order(pair)
            }
            atomic_json(receipt, {"order": pair_order(pair), **visits})
        pairs.append(json.loads(receipt.read_text()))
    report = ab_report(pairs)
    print_report(report)
    placements = {
        split: sorted({"/".join(pair[split]["placement"]["digests"]) for pair in pairs})
        for split in SPLITS
    }
    return {"status": "measured", **report, "placement_digests": placements, "pairs": pairs}


def verify_inputs(config):
    if config["gate_sha256"] != gate_sources():
        raise RuntimeError("campaign gate scripts changed")
    for source, key in (
        (gate.SERVER, "server_sha256"),
        (gate.ENGINE_TEST, "engine_test_sha256"),
    ):
        copy = gate.VERIFIED / Path(source).name
        copy.write_bytes((BUILD / source).read_bytes())
        copy.chmod(0o555)
        if gate.digest(copy) != config[key]:
            raise RuntimeError(f"SHA-256 mismatch: {source}")
    gate.VERIFIED.chmod(0o555)
    for path, key in ((config["argv"][1], "artifact_sha256"), (config["engram"], "engram_sha256")):
        print(f"Verifying {path}", flush=True)
        if gate.digest(path) != config[key]:
            raise RuntimeError(f"SHA-256 mismatch: {path}")


def worker(parts, root=Path("/ab")):
    started = time.monotonic()
    deadline = started + cap_seconds(parts) - 30
    os.umask(0o022)
    for fd, lock in zip(gate.FDS, ("queue", "gpu"), strict=True):
        if not os.path.samestat(os.fstat(fd), Path(f"/locks/{lock}").stat()):
            raise RuntimeError(f"GPU lock FD {fd} not inherited")
    gate.check_memory()
    config = json.loads((root / "plan.json").read_text())
    verify_inputs(config)
    output = Path(tempfile.mkdtemp(prefix="attempt-", dir=root))
    output.chmod(0o755)
    run = {"engine": engine_part, "timing": timing_part, "ab": ab_part}
    for part in parts:
        limit = min(deadline, started + 60 * PARTS[part][1])
        atomic_json(root / f"{part}.json", run[part](root, output, config, limit))
        print(f"{part} finished in {(time.monotonic() - started) / 60:.1f} min", flush=True)
        started = time.monotonic()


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
        return
    try:
        host(args.dry_run, parts)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"DeepSeek balance gate: {error}\n")


if __name__ == "__main__":
    main()
