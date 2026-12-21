"""Run an offline preflight or the operator-approved 1017 vs 1214 served speed gate."""

import argparse
import concurrent.futures
import ctypes
import hashlib
import http.client
import json
import math
import mmap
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
import threading
import time
import uuid
from collections import Counter, defaultdict
from contextlib import closing, contextmanager, suppress
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKTREES = HERE.parents[2]
MOUNT = Path("/src/out/worktrees")
RUNNER = MOUNT / "deepseek-1214-prod/out/tmp-1214s/gpu_gate.py"
REFERENCE = WORKTREES / "deepseek-prod-1217/out"
CONTAINER = "ninfer-builder-dual-gpu"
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
# Byte sizes detect truncated inputs; they do not distinguish the dry and cal1 builds.
ASSET_BYTES = {
    "A": (76_478_166_016, 129_530_646_528),
    "B": (76_478_166_016, 129_530_646_528),
}
# Published cal1 kept-experts.json (calibration-1m-12170234 router weight mass),
# encoded as the artifact's layer-major little-endian I32 tensor.
CAL1_KEEP_SHA256 = "a489b87c3403f9ab0b625b04d74f2ead7f661cd85ec1dd317c9f8ae8a5ec5393"
HOT, COLD = "0000:03:00.0", "0000:16:00.0"
LOCK_NAMES = {"ninfer-gpu-queue.lock", "gpu.lock"}
VISIBILITY = {
    "CUDA_VISIBLE_DEVICES": "GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810",
    "HIP_VISIBLE_DEVICES": "0,1",
    "ROCR_VISIBLE_DEVICES": "GPU-61cf1f37e8b26ed6,GPU-c2146e1b61370523",
}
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
BUILDS = {"A": Path("/build/deepseek-prod-1217"), "B": Path("/build/deepseek-1214-prod")}
SERVERS = {arm: build / "apps/ninfer-serve" for arm, build in BUILDS.items()}
PORT = 18088
LEGS = ("A1", "B1", "B2", "A2")
ROUTE_STAGES = ("route-A", "route-B")
STAGES = {**dict.fromkeys(LEGS, 6 * 60), **dict.fromkeys(ROUTE_STAGES, 15 * 60), "compare": 60}
TOTAL_SECONDS = 59 * 60
CLEANUP_SECONDS = 16
CELLS = tuple(
    (panel, rows, budget)
    for panel in ("code", "prose")
    for rows, budget in ((1, 2048), (4, 768), (12, 512))
)
LAYERS, EXPERTS, ROUTES = 40, 192, 6
MIN_MATCHED_ROUNDS = 32  # Per physical shape, in each arm and both banks.
MIN_MATCHED_COVERAGE = 0.60  # Fraction of each diagnostic's forwards.
MAX_MIX_DISTANCE = 0.20  # Total variation between diagnostic and speed (C,K) mixes.
PRIOR_DIRECTORY = "src/targets/deepseek_v4_1_flash/impl/runtime"
TIMING_ENV = "NINFER_DEEPSEEK_ROUND_TIMING"


def shared():
    return runpy.run_path(str(REFERENCE / "tmp-s33/gpu_run.py"))


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(path.read_text())


def key(cell):
    panel, rows, _ = cell
    return f"{panel}-C{rows}"


def server_args(arm, work, model):
    # Execution settings are shared. Only the executable and artifacts, private log paths,
    # and the per-server readiness identity differ between invocations.
    weights, engram = ASSETS[arm]
    return [
        str(SERVERS[arm]),
        str(weights),
        "--ngram-table",
        str(engram),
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
        "--model-id",
        model,
    ]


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


def kept_ids(path, expected_sha256=None):
    # Read only the v2 directory and the tiny I32 keep tensor, not the weight payloads.
    with path.open("rb") as stream:
        magic, size = struct.unpack("<8sQ", stream.read(16))
        if magic != b"NINFER\0\x02" or not 0 < size <= 16 * (1 << 20):
            raise RuntimeError(f"{path}: unexpected NInfer directory")
        directory = json.loads(stream.read(size))
        (tensor,) = (
            obj for obj in directory["objects"] if obj["name"] == "text/routed_experts/kept_experts"
        )
        if (tensor["shape"], tensor["format"], tensor["bytes"]) != (
            [LAYERS, EXPERTS],
            "I32",
            4 * LAYERS * EXPERTS,
        ):
            raise RuntimeError(f"{path}: unexpected keep tensor")
        payload_start = (16 + size + 4095) // 4096 * 4096
        stream.seek(payload_start + tensor["offset"])
        payload = stream.read(tensor["bytes"])
        if expected_sha256 is not None and hashlib.sha256(payload).hexdigest() != expected_sha256:
            raise RuntimeError(f"{path}: kept-experts SHA-256 does not match cal1")
        flat = struct.unpack(f"<{LAYERS * EXPERTS}i", payload)
    result = [flat[i : i + EXPERTS] for i in range(0, len(flat), EXPERTS)]
    if any(tuple(sorted(set(row))) != row or row[0] < 0 or row[-1] >= 384 for row in result):
        raise RuntimeError(f"{path}: invalid source expert IDs")
    return result


def prior_inputs():
    runtime = WORKTREES / "deepseek-1214-prod" / PRIOR_DIRECTORY
    kept = {
        "A": kept_ids(ASSETS["A"][0]),
        "B": kept_ids(ASSETS["B"][0], CAL1_KEEP_SHA256),
    }
    priors = {}
    for arm, suffix in (("A", ""), ("B", "_1214")):
        source = (runtime / f"expert_route_counts{suffix}.h").read_text()
        prior = list(map(int, re.findall(r"(\d+)ULL", source)))
        if len(prior) != LAYERS * EXPERTS:
            raise RuntimeError(f"{arm}: unexpected compiled prior shape")
        priors[arm] = [prior[i : i + EXPERTS] for i in range(0, len(prior), EXPERTS)]
        if arm == "B":
            ids = source.split("kExpertKeep1214 = {", 1)[1].split("};", 1)[0]
            if list(map(int, re.findall(r"(\d+),", ids))) != [n for row in kept[arm] for n in row]:
                raise RuntimeError("B: cal1 packed order does not match the compiled prior")
    return priors, kept


def prior_displacement(prior, kept):
    rows = []
    for layer, (counts, a, b) in enumerate(zip(prior, kept["A"], kept["B"], strict=True)):
        shared_ids = set(a) & set(b)
        same = [left == right for left, right in zip(a, b, strict=True)]
        rows.append(
            {
                "layer": layer,
                "shared_ids": len(shared_ids),
                "same_slot": sum(same),
                "prior_mass": sum(counts),
                "same_slot_mass": sum(n for n, match in zip(counts, same, strict=True) if match),
                "dropped_mass": sum(
                    n for n, expert in zip(counts, a, strict=True) if expert not in shared_ids
                ),
            }
        )
    total = Counter()
    for row in rows:
        total.update({name: value for name, value in row.items() if name != "layer"})
    return {
        "layers": rows,
        "totals": total,
        "slots": LAYERS * EXPERTS,
        "misassigned_prior_mass_fraction": 1 - total["same_slot_mass"] / total["prior_mass"],
        "dropped_prior_mass_fraction": total["dropped_mass"] / total["prior_mass"],
    }


def check_inputs():
    if any(os.environ.get(name) != "" for name in VISIBILITY):
        raise RuntimeError("offline preflight requires empty GPU visibility variables")
    shared()["check_port"](PORT)
    for arm, pair in ASSETS.items():
        for path, size in zip(pair, ASSET_BYTES[arm], strict=True):
            if not path.is_file() or not os.access(path, os.R_OK) or path.stat().st_size != size:
                raise RuntimeError(f"wrong size or unreadable artifact: {path}")
    priors, kept = prior_inputs()
    for arm, binary in SERVERS.items():
        packed = struct.pack(f"<{LAYERS * EXPERTS}Q", *(n for row in priors[arm] for n in row))
        expected_tree = MOUNT / ("deepseek-prod-1217" if arm == "A" else "deepseek-1214-prod")
        cache = (BUILDS[arm] / "CMakeCache.txt").read_text().splitlines()
        expected_settings = {
            f"CMAKE_HOME_DIRECTORY:INTERNAL={expected_tree}",
            "CMAKE_BUILD_TYPE:STRING=Release",
            "NINFER_ENABLE_HIP_EXPERT_HELPER:BOOL=ON",
        }
        if not expected_settings.issubset(cache):
            raise RuntimeError(f"{arm}: wrong build tree, type or helper configuration")
        with (
            binary.open("rb") as stream,
            mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as elf,
        ):
            for marker in (b"served-ranked-mirrors\0", TIMING_ENV.encode() + b"\0", packed):
                if elf[:4] != b"\x7fELF" or elf.find(marker) < 0:
                    raise RuntimeError(
                        f"{arm}: missing ranked mirrors, round timing or compiled prior"
                    )
        text = subprocess.check_output([binary, "--help"], text=True, timeout=5)
        flags = set(re.findall(r"--[\w-]+", text))
        required = {arg for arg in server_args(arm, HERE, "offline") if arg.startswith("--")}
        if missing := required - flags:
            raise RuntimeError(f"{arm} lacks flags: {sorted(missing)}")
        print(f"{arm}: {binary}", flush=True)
    displacement = prior_displacement(priors["A"], kept)
    total = displacement["totals"]
    if sum(STAGES.values()) + 30 >= TOTAL_SECONDS:
        raise RuntimeError("stage budgets leave no room for idle preflight and handoff")
    print(
        f"Offline preflight passed: cal1 keep SHA-256 verified; {len(CELLS)} cells/leg, port {PORT}; "
        f"{total['shared_ids']}/{displacement['slots']} shared expert IDs, "
        f"{total['same_slot']} unchanged slots, "
        f"{displacement['misassigned_prior_mass_fraction']:.2%} legacy 1017 prior displacement, "
        f"{displacement['dropped_prior_mass_fraction']:.2%} on dropped experts",
        flush=True,
    )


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


def wave(cell, model):
    panel, rows, budget = cell
    barrier = threading.Barrier(rows, timeout=5)
    offset = (100_000 if panel == "code" else 200_000) + rows * 100

    def completion(row):
        seed = offset + row
        body = json.dumps(
            {
                "model": model,
                "seed": seed,
                "max_completion_tokens": budget,
                "enable_thinking": True,
                "ninfer": {"cache_write": False},
                "messages": [{"role": "user", "content": prompt(panel, rows, row)}],
            }
        )
        with closing(http.client.HTTPConnection(HOST, PORT, timeout=90)) as conn:
            barrier.wait()
            conn.request("POST", CHAT, body, {"Content-Type": "application/json"})
            with conn.getresponse() as reply:
                if reply.status != 200:
                    raise RuntimeError(
                        f"{key(cell)} seed {seed}: HTTP {reply.status}: {reply.read(512)!r}"
                    )
                result = json.load(reply)
        if result["model"] != model:
            raise RuntimeError("HTTP response returned the wrong model")
        return {"seed": seed, **result["usage"]}

    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(rows) as pool:
        requests = list(pool.map(completion, range(rows)))
    return {"requests": requests, "wall_seconds": time.monotonic() - start}


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def spec_counts(batches, timing, ids, rows):
    counts = Counter()
    mix = Counter()
    widths = Counter()
    roles = Counter()
    by_width = defaultdict(Counter)
    for batch, members in batches.items():
        if ids.isdisjoint(r["id"] for r in members):
            continue
        sample = timing[batch]
        c, k = sample["c"], sample["k"]
        if (
            not sample["helper"]
            or not sample["valid"]
            or not 0 < sample["replay_ms"] < math.inf
            or not 1 <= len(members) <= c <= rows
            or not 0 <= k <= 5
            or any(
                r["id"] not in ids
                or r["sampler"] != PLAIN_SAMPLER
                or not r["helper"]
                or (r["c"], r["k"]) != (c, k)
                or not 0 <= r["accepted"] <= r["extent"] <= k
                for r in members
            )
        ):
            raise RuntimeError("invalid or mixed wave speculation batch")
        mix[f"{c}/{k}"] += 1
        widths[k] += 1
        roles[sample.get("role", "not_logged")] += 1
        for row in members:
            for name, value in (
                ("drafted", row["extent"]),
                ("accepted", row["accepted"]),
                ("drafting_lane_rounds", int(row["extent"] > 0)),
                ("published", row["published"]),
                ("lane_rounds", 1),
            ):
                counts[name] += value
                by_width[k][name] += value
        if c == len(members) == rows:
            counts["full_rounds"] += 1
            counts["full_tokens"] += sum(r["published"] for r in members)
    return {
        **counts,
        "batch_rounds": sum(widths.values()),
        "k_distribution": widths,
        "c_k_distribution": mix,
        "timing_roles": roles,
        "by_k": by_width,
        "acceptance": ratio(counts["accepted"], counts["drafted"]),
        "mean_accepted_length": ratio(counts["accepted"], counts["drafting_lane_rounds"]),
        "published_per_lane_round": ratio(counts["published"], counts["lane_rounds"]),
        "full_rounds": counts["full_rounds"],
        "full_tokens": counts["full_tokens"],
    }


def summarize(work, captures):
    trace = jsonl(work / "speculation.jsonl")
    drops = [item for item in trace if item["type"] == "drops"]
    if not drops or len(drops) != 1 or drops[0] is not trace[-1] or drops[0]["count"] != 0:
        raise RuntimeError("incomplete or lossy speculation log")
    reqs = sorted((r for r in trace if r["type"] == "request"), key=lambda r: r["id"])
    if (
        not reqs
        or reqs[0]["id"] != 1
        or reqs[0]["prompt_tokens"] >= 64
        or reqs[0]["outcome"] != 0
        or reqs[0]["output_tokens"] > 4
    ):
        raise RuntimeError("missing or unsuccessful server warmup")
    warmup, *reqs = reqs
    batches = defaultdict(list)
    for item in trace:
        if item["type"] == "round":
            batches[item["batch"]].append(item)
    timings = [item for item in trace if item["type"] == "timing"]
    timing = {item["batch"]: item for item in timings}
    if set(batches) != timing.keys() or len(timing) != len(timings):
        raise RuntimeError("missing or duplicate batch timing telemetry")
    done = [r for r in jsonl(work / "requests.jsonl") if r["event"] == "request_done"]
    by_seed = {r["request"]["sampling"]["seed"]: r for r in done}
    if (
        len(by_seed) != len(done)
        or len(done) != len(reqs)
        or len(reqs) != sum(c[1] for c in captures)
    ):
        raise RuntimeError("unexpected served request count")
    if [r["id"] for r in reqs] != list(range(2, len(reqs) + 2)):
        raise RuntimeError("missing or duplicate Engine request IDs")
    summary = {}
    offset = 0
    for cell, capture in captures.items():
        _, rows, budget = cell
        engine = reqs[offset : offset + rows]
        offset += rows
        http = capture["requests"]
        if any(
            r["sampler"] != PLAIN_SAMPLER or r["temperature"] != 1.0 or r["outcome"] != 0
            for r in engine
        ) or Counter((r["prompt_tokens"], r["output_tokens"]) for r in engine) != (
            Counter((r["prompt_tokens"], r["completion_tokens"]) for r in http)
        ):
            raise RuntimeError(f"{key(cell)}: Engine/HTTP counts, sampler or outcome mismatch")
        logs = [by_seed[row["seed"]] for row in http]
        for row, log in zip(http, logs, strict=True):
            request, result = log["request"], log["result"]
            if (
                any(request["sampling"][name] != value for name, value in PLAIN_PRESET.items())
                or request["cache_write"]
                or request["requested_output_tokens"] != budget
                or any(result[name] != row[name] for name in ("prompt_tokens", "completion_tokens"))
            ):
                raise RuntimeError(f"{key(cell)}: resolved request differs for seed {row['seed']}")
        spec = spec_counts(batches, timing, {r["id"] for r in engine}, rows)
        tokens = sum(r["completion_tokens"] for r in http)
        issues = []
        if spec["full_rounds"] < 32 or spec["full_tokens"] < 0.6 * (tokens - rows):
            issues.append("insufficient full-batch decode coverage")
        if any(r["completion_tokens"] < 0.8 * budget for r in http):
            issues.append("request under 80% of output budget")
        if any(log["recovery"]["attempts"] for log in logs):
            issues.append("request recovery")
        summary[key(cell)] = {
            "output_tokens": tokens,
            "prompt_by_seed": {r["seed"]: r["prompt_tokens"] for r in http},
            "wall_seconds": capture["wall_seconds"],
            "wall_tok_s": tokens / capture["wall_seconds"],
            "speculation": spec,
            "issues": issues,
        }
    unknown = {r["id"] for members in batches.values() for r in members} - {
        1,
        *(r["id"] for r in reqs),
    }
    if unknown:
        raise RuntimeError(f"rounds for unknown Engine requests: {unknown}")
    return summary, warmup


def last_profile(work):
    (directory,) = work.glob("routes.json.*")
    paths = sorted(directory.glob("routes-*.json"))
    if len(paths) < 2 or "expert route profile failed:" in (work / "server.log").read_text():
        raise RuntimeError("missing final expert route snapshot")
    profile = read_json(paths[-1])
    counts = profile["decode_lookups"]
    lookups = sum(codec["decode_lookups"] for codec in profile["codecs"].values())
    misses = sum(codec["decode_misses"] for codec in profile["codecs"].values())
    rounds = profile["rounds"]
    if (
        rounds <= 0
        or not 0 <= misses <= lookups
        or not lookups
        or len(counts) != LAYERS
        or any(len(row) != EXPERTS or min(row) < 0 for row in counts)
        or lookups != sum(map(sum, counts))
    ):
        raise RuntimeError("invalid final expert route snapshot")
    return {
        "rounds": rounds,
        "lookups": lookups,
        "misses": misses,
        "miss_bytes": profile["miss_bytes"],
        "decode_hit_rate": 1 - misses / lookups,
        "miss_mb_per_round": profile["miss_bytes"] / rounds / 1e6,
    }, counts


def prior_fit(priors, kept, arm, counts):
    # Remapping cannot supply prior observations for experts absent from 1017.
    live = Counter()
    for active, weights, a, b, observed in zip(
        priors[arm], priors["A"], kept["A"], kept[arm], counts, strict=True
    ):
        source = dict(zip(a, weights, strict=True))
        remapped = [source.get(expert, 0) for expert in b]
        live["total"] += sum(observed)
        live["without_prior_id"] += sum(
            n for expert, n in zip(b, observed, strict=True) if expert not in source
        )
        for name, values in (
            ("active", active),
            ("legacy_slots", weights),
            ("legacy_ids", remapped),
        ):
            top = sorted(range(EXPERTS), key=lambda i: (-values[i], i))[:32]
            live[name] += sum(observed[i] for i in top if values[i] > 0)
    return {
        "top32_active_prior_lookup_share": live["active"] / live["total"],
        "top32_legacy_1017_slot_lookup_share": live["legacy_slots"] / live["total"],
        "top32_legacy_1017_id_remapped_lookup_share": live["legacy_ids"] / live["total"],
        "lookup_share_without_1017_id": live["without_prior_id"] / live["total"],
    }


def helper_shares(log, expected_rounds):
    # The ledger reports mean helper assignments per valid timed forward by physical shape.
    # Each forward routes 6 jobs per physical column per layer, including helper-mode padding.
    if "round-timing report failed:" in log:
        raise RuntimeError("server failed to write its round-timing report")
    banks = {"hot": {}, "cold": {}}
    bank = None
    for line in log.splitlines():
        if line.startswith("round-timing-bank "):
            bank = line.split()[1]
        elif line.startswith("round-timing rows="):
            fields = dict(re.findall(r"([\w-]+)=([^ ]+)", line))
            shape = tuple(int(fields[name]) for name in ("rows", "width", "split"))
            rows, width, split = shape
            if (
                bank not in banks
                or shape in banks[bank]
                or fields["helper"] != "1"
                or not (1 <= rows <= 16 and 1 <= width <= 6 and split in (0, 1))
            ):
                raise RuntimeError("unexpected helper timing report")
            banks[bank][shape] = fields
    if not banks["hot"] or banks["hot"].keys() != banks["cold"].keys():
        raise RuntimeError("missing paired helper timing report")
    by_shape = {}
    totals = {bank: Counter() for bank in banks}
    for shape in sorted(banks["hot"]):
        rows, width, split = shape
        jobs = rows * width * LAYERS * ROUTES
        by_shape[f"{rows}/{width - 1}/{split}"] = sides = {}
        forwards = set()
        for bank, samples in banks.items():
            fields = samples[shape]
            valid, invalid = int(fields["rounds"]), int(fields["invalid"])
            assignments = float(fields["helper-routes"])
            if not 0 <= assignments <= jobs or min(valid, invalid) < 0 or valid + invalid <= 0:
                raise RuntimeError("invalid helper assignments or round count")
            forwards.add(valid + invalid)
            totals[bank].update(
                valid=valid, invalid=invalid, routes=assignments * valid, jobs=jobs * valid
            )
            sides[bank] = {
                "valid_rounds": valid,
                "invalid_rounds": invalid,
                "route_share": assignments / jobs if valid else None,
                "mean_gpu_replay_ms": float(fields["replay-ms"]) if valid else None,
                "mean_primary_helper_wait_ms": float(fields["5090-wait-ms"]) if valid else None,
            }
        if len(forwards) != 1:
            raise RuntimeError("helper ledgers disagree on submitted rounds")
    # The final route profile covers every counted forward, including startup warmup.
    for bank, total in totals.items():
        observed = total["valid"] + total["invalid"]
        if observed != expected_rounds:
            raise RuntimeError(
                f"{bank} timing ledger covers {observed} of {expected_rounds} counted forwards"
            )
    shares = {bank: ratio(t["routes"], t["jobs"]) for bank, t in totals.items()}
    combined = sum(shares.values()) if not any(t["invalid"] for t in totals.values()) else None
    if combined is not None and not 0 <= combined <= 1.00001:
        raise RuntimeError("helper assignments exceed all routed jobs")
    return {
        "combined_route_share": combined,
        "side_route_shares": shares,
        "valid_rounds": {bank: t["valid"] for bank, t in totals.items()},
        "invalid_rounds": {bank: t["invalid"] for bank, t in totals.items()},
        "by_c_k_split": by_shape,
    }


def serve(work, arm, cells, locks, stop_by, *, diagnostic=False):
    work.mkdir()
    check_ram()
    shared()["check_port"](PORT)
    model = f"deepseek-1214-speed-{uuid.uuid4().hex}"
    args = server_args(arm, work, model)
    dump(work / "argv.json", args)
    env = {**os.environ, TIMING_ENV: "0"} if diagnostic else os.environ
    with (work / "server.log").open("xb") as log:
        server = subprocess.Popen(
            ["nice", "-n", "-10", *args],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            pass_fds=locks,
            env=env,
        )
    with closing_pidfd(server.pid) as pidfd:
        try:
            watch = select.poll()
            watch.register(pidfd, select.POLLIN)
            ready(watch, model, seconds=min(120, stop_by - time.monotonic() - 15))
            text = (work / "server.log").read_text()
            maps = re.findall(r"^deepseek expert owner map=(\S+)\s", text, re.MULTILINE)
            banks = re.findall(
                r"deepseek expert mirrors hot=\d+B cold=\d+B unused=(\d+)B/(\d+)B", text
            )
            if (
                maps != ["served-ranked-mirrors"]
                or len(banks) != 1
                or max(map(int, banks[0])) >= 7_741_440
            ):
                raise RuntimeError(f"{arm}: unexpected static pair map or bank packing")
            captures = {}
            for cell in cells:
                if time.monotonic() >= stop_by - 15:
                    raise TimeoutError(f"not enough time to start {key(cell)}")
                captures[cell] = wave(cell, model)
                dump(work / "cells.json", {key(c): data for c, data in captures.items()})
        finally:
            with suppress(ProcessLookupError):
                signal.pidfd_send_signal(pidfd, signal.SIGTERM)
            try:
                status = server.wait(timeout=12)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    signal.pidfd_send_signal(pidfd, signal.SIGKILL)
                raise  # The subreaper drains the stage before releasing the locks.
    if status != 0:
        raise RuntimeError(f"server exited with status {status}; see {work / 'server.log'}")
    summary, warmup = summarize(work, captures)
    route, counts = last_profile(work)
    priors, kept = prior_inputs()
    route["prior_fit"] = prior_fit(priors, kept, arm, counts)
    route["startup_warmup_output_tokens"] = warmup["output_tokens"]
    if diagnostic:
        (entry,) = summary.values()
        entry["routing"] = route
        entry["helpers"] = helper_shares((work / "server.log").read_text(), route["rounds"])
        # The diagnostic timers alter execution. Never feed these wall samples into the verdict.
        del entry["wall_tok_s"], entry["wall_seconds"]
    dump(work / "route-total.json", route)
    dump(work / "summary.json", summary)
    return summary


@contextmanager
def closing_pidfd(pid):
    fd = os.pidfd_open(pid)
    try:
        yield fd
    finally:
        os.close(fd)


def arm_summary(samples):
    spec = [sample["speculation"] for sample in samples]
    counts = Counter()
    k_distribution = Counter()
    for entry in spec:
        counts.update(
            {
                name: entry[name]
                for name in (
                    "accepted",
                    "drafted",
                    "drafting_lane_rounds",
                    "published",
                    "lane_rounds",
                    "batch_rounds",
                )
            }
        )
        k_distribution.update(entry["k_distribution"])
    return {
        **counts,
        "k_distribution": k_distribution,
        "acceptance": ratio(counts["accepted"], counts["drafted"]),
        "mean_accepted_length": ratio(counts["accepted"], counts["drafting_lane_rounds"]),
        "published_per_lane_round": ratio(counts["published"], counts["lane_rounds"]),
        "wall_tok_s": sum(s["output_tokens"] for s in samples)
        / sum(s["wall_seconds"] for s in samples),
    }


def compare_speed(directory):
    legs = {leg: read_json(directory / leg / "summary.json") for leg in LEGS}
    keys = {key(cell) for cell in CELLS}
    if any(summary.keys() != keys for summary in legs.values()):
        raise RuntimeError("incomplete ABBA")
    result = {}
    for name in sorted(keys):
        samples = {leg: summary[name] for leg, summary in legs.items()}
        issues = [f"{leg}: {issue}" for leg, cell in samples.items() for issue in cell["issues"]]
        ratios = []
        for pair in (1, 2):
            a, b = samples[f"A{pair}"], samples[f"B{pair}"]
            if a["prompt_by_seed"] != b["prompt_by_seed"]:
                issues.append(f"pair {pair}: prompt tokens differ by seed")
            if not a["output_tokens"] or abs(b["output_tokens"] / a["output_tokens"] - 1) > 0.05:
                issues.append(f"pair {pair}: output counts differ by more than 5%")
            ratios.append(b["wall_tok_s"] / a["wall_tok_s"])
        drift, arms = {}, {}
        for arm in ("A", "B"):
            pair = [samples[f"{arm}{i}"] for i in (1, 2)]
            arms[arm] = arm_summary(pair)
            rates = [cell["wall_tok_s"] for cell in pair]
            drift[arm] = max(rates) / min(rates)
            if drift[arm] > 1.10:
                issues.append(f"{arm}: within-arm wall drift over 10%")
        result[name] = {
            "speed_comparable": not issues,
            "speed_pass": not issues and min(ratios) >= 0.97,
            "b_over_a": ratios,
            "wall_drift_ratio": drift,
            "issues": issues,
            "arms": arms,
            "legs": samples,
        }
        print(f"{name}: B/A={ratios}, drift={drift} {issues}", flush=True)
    dump(directory / "speed-comparison.json", result)


def mix_distance(left, right):
    # Normalize by forwards, not tokens: adaptive width and occupancy change tokens per round.
    a, b = sum(left.values()), sum(right.values())
    if not a or not b:
        return None
    return (
        math.fsum(
            abs(left.get(shape, 0) / a - right.get(shape, 0) / b)
            for shape in left.keys() | right.keys()
        )
        / 2
    )


def routing_comparison(evidence, samples):
    issues, matched, coverage, distances = [], [], {}, {}
    # Aggregate helper shares and miss MB/round describe the observed workloads only.
    # Compare placement and service in the physical shapes with support on both sides.
    supported = {}
    for arm, cell in evidence.items():
        issues.extend(f"route-{arm}: {issue}" for issue in cell["issues"])
        helpers = cell["helpers"]
        if helpers["combined_route_share"] is None:
            issues.append(f"route-{arm}: invalid helper timing")
        supported[arm] = {
            shape: rounds
            for shape, sides in helpers["by_c_k_split"].items()
            if (rounds := min(side["valid_rounds"] for side in sides.values()))
            >= MIN_MATCHED_ROUNDS
        }
        first_leg = samples[f"{arm}1"]
        if cell["prompt_by_seed"] != first_leg["prompt_by_seed"]:
            issues.append(f"route-{arm}/{arm}1: prompt tokens differ by seed")
        if (
            not first_leg["output_tokens"]
            or abs(cell["output_tokens"] / first_leg["output_tokens"] - 1) > 0.05
        ):
            issues.append(f"route-{arm}/{arm}1: output counts differ by more than 5%")
        mix = cell["speculation"]["c_k_distribution"]
        for pair in (1, 2):
            leg = f"{arm}{pair}"
            distance = mix_distance(mix, samples[leg]["speculation"]["c_k_distribution"])
            distances[leg] = distance
            if distance is None or distance > MAX_MIX_DISTANCE:
                issues.append(
                    f"route-{arm}/{leg}: diagnostic (C,K) mix does not represent speed leg"
                )
    if len(evidence) != 2:
        issues.append("missing paired routing diagnostics")
    else:
        a, b = evidence["A"], evidence["B"]
        if a["prompt_by_seed"] != b["prompt_by_seed"]:
            issues.append("routing diagnostics: prompt tokens differ by seed")
        if not a["output_tokens"] or abs(b["output_tokens"] / a["output_tokens"] - 1) > 0.05:
            issues.append("routing diagnostics: output counts differ by more than 5%")
        matched = sorted(supported["A"].keys() & supported["B"].keys())
        for arm, cell in evidence.items():
            coverage[arm] = (
                sum(supported[arm][shape] for shape in matched) / cell["routing"]["rounds"]
            )
            if coverage[arm] < MIN_MATCHED_COVERAGE:
                issues.append(f"route-{arm}: insufficient matched physical shape coverage")
    return {
        "routing_comparable": not issues,
        "routing_issues": issues,
        "routing_matched_c_k_split": matched,
        "routing_matched_forward_fraction": coverage,
        "routing_mix_distance_by_leg": distances,
        "routing_diagnostic": evidence,
    }


def compare(directory):
    result = read_json(directory / "speed-comparison.json")
    diagnostic = {}
    for stage in ROUTE_STAGES:
        path = directory / stage / "summary.json"
        if path.exists():
            diagnostic[stage[-1]] = read_json(path)
    for name, cell in result.items():
        evidence = {arm: data[name] for arm, data in diagnostic.items() if name in data}
        cell.update(routing_comparison(evidence, cell["legs"]))
        print(
            f"{name}: comparable routing={cell['routing_comparable']} {cell['routing_issues']}",
            flush=True,
        )
    dump(directory / "comparison.json", result)
    if not all(cell["speed_pass"] and cell["routing_comparable"] for cell in result.values()):
        raise RuntimeError("speed or attribution did not qualify; see comparison.json")


def run_stage(name, directory, stop_by):
    locks = inherited_locks()
    if name == "compare":
        compare(directory)
    elif name in LEGS:
        cells = CELLS if name.endswith("1") else CELLS[::-1]
        serve(directory / name, name[0], cells, locks, stop_by)
    elif name in ROUTE_STAGES:
        work = directory / name
        work.mkdir()
        summary = {}
        cells = CELLS if name.endswith("A") else CELLS[::-1]
        for cell in cells:
            summary.update(
                serve(work / key(cell), name[-1], (cell,), locks, stop_by, diagnostic=True)
            )
        dump(work / "summary.json", summary)
    else:
        raise ValueError(f"unknown stage: {name}")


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
    priors, kept = prior_inputs()
    dump(
        directory / "placement-prior.json",
        {"legacy_1017_displacement": prior_displacement(priors["A"], kept)},
    )
    dump(directory / "schedule.json", {"stages_seconds": STAGES, "skipped": sorted(skipped)})
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("NINFER_") and k != "GPU_DEVICE_ORDINAL"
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
            env={**env, **dict.fromkeys(VISIBILITY, "")}
            if name == "compare"
            else {**env, **VISIBILITY},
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

    for name, seconds in STAGES.items():
        if name in skipped:
            print(f"Stage {name} skipped by operator", flush=True)
            continue
        if not run(name, min(deadline, time.monotonic() + seconds)):
            raise RuntimeError(f"{name} failed; see {directory}")
        if name == LEGS[-1] and "compare" not in skipped:
            compare_speed(directory)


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
        timeout=30,
    )
    if not live:
        return 0
    locked_exec = runpy.run_path(str(HERE.parent / "tmp-placement-ab/locked_exec.py"))[
        "locked_exec"
    ]
    preflight = shared()["host_preflight"]
    return locked_exec(
        [*runner, "--supervise", str(deadline), "--skip-stages", ",".join(sorted(skipped))],
        container_here=RUNNER.parents[2] / "out/tmp-placement-ab",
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
        help="comma-separated stages to omit (partial runs do not qualify): " + ",".join(STAGES),
    )
    args = parser.parse_args()
    skipped = frozenset(args.skip_stages.split(",")) if args.skip_stages else frozenset()
    if unknown := skipped - STAGES.keys():
        parser.error(f"unknown --skip-stages: {sorted(unknown)}")
    if skipped and not (args.run or args.supervise is not None):
        parser.error("--skip-stages requires --run")
    if skipped == STAGES.keys():
        parser.error("at least one stage must run")
    if skipped.intersection(LEGS) and "compare" not in skipped:
        parser.error("omitting a speed leg also requires omitting compare")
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
