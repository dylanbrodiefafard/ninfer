"""Nonproduction DeepSeek pair A/B: launch, drive, stop, then summarize one arm."""

import argparse
import concurrent.futures
import json
import math
import os
import re
import signal
import threading
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = Path("/build/deepseek-placement")
ARTIFACTS = Path("/ai/deepseek-v4.1-flash-ninfer")
URL = "http://127.0.0.1:18082"
MODEL = "deepseek-placement-ab"
LOOPBACK = urllib.request.build_opener(urllib.request.ProxyHandler({}))
RUNS = {"a1": "A", "b1": "B", "b2": "B", "a2": "A", "diag-a": "A", "diag-b": "B"}
MAPS = {"A": "ranked-m0", "B": "same_layer-be5b9edda07bdaee"}
ROLES = ("primary", "hot", "cold")
OWNER_PREFIX = "deepseek expert owner "
ROLE_FIELDS = " ".join(rf"{role}=(\d+)/(\d+)B" for role in ROLES)
SHAPES = ((1, 5, 9216), (2, 3, 6144), (3, 3, 4608), (4, 0, 3072))
DEVICES = {
    "CUDA_VISIBLE_DEVICES": "GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810",
    "ROCR_VISIBLE_DEVICES": "GPU-61cf1f37e8b26ed6,GPU-c2146e1b61370523",
    "HIP_VISIBLE_DEVICES": "0,1",
}


def launch(run, work, binary_dir):
    work.mkdir(mode=0o700)
    with (work / "pid").open("x", encoding="utf-8") as stream:
        print(os.getpid(), file=stream)
    env = os.environ.copy()
    env.update(DEVICES)
    env.pop("NINFER_DEEPSEEK_ROUND_TIMING", None)
    if run.startswith("diag-"):
        env["NINFER_DEEPSEEK_ROUND_TIMING"] = "0"
    with (work / "server.log").open("xb") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    os.execvpe(
        "nice",
        [
            "nice",
            "-n",
            "-10",
            str(binary_dir / "ninfer-serve"),
            str(ARTIFACTS / "deepseek-v4.1-flash-gsq-rco-coder-dspark.ninfer"),
            "--ngram-table",
            str(ARTIFACTS / "deepseek-v4.1-engram-iq4nl.bin"),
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
            str(work / "routes.json"),
            "--request-log-jsonl",
            str(work / "requests.jsonl"),
            "--speculation-log",
            str(work / "speculation.jsonl"),
            "--host",
            "127.0.0.1",
            "--port",
            "18082",
            "--model-id",
            MODEL,
            "--max-concurrency",
            "16",
            "--max-context",
            "262144",
            "--kv-capacity",
            "3000000",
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
            "--temperature",
            "1.0",
        ],
        env,
    )


def stop(work, binary_dir):
    pid = int((work / "pid").read_text(encoding="utf-8"))
    argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    if (
        argv[0] != os.fsencode(binary_dir / "ninfer-serve")
        or os.fsencode(work / "speculation.jsonl") not in argv
    ):
        raise RuntimeError("not the server for this experiment run")
    os.kill(pid, signal.SIGTERM)


def http(path, payload=None):
    request = urllib.request.Request(
        URL + path,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with LOOPBACK.open(request, timeout=900) as response:
        return json.load(response)


def token_count(system, user):
    return http(
        "/v1/messages/count_tokens",
        {
            "model": MODEL,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        },
    )["input_tokens"]


def corpus(panel, first=0, lines=12_000):
    if panel == "code":
        return "".join(
            f"def test_packet_{n:05d}(queue):\n"
            f"    assert queue.transfer(port={n % 131}, payload=bytes([{n % 256}])) == {n % 7}\n"
            for n in range(first, first + lines)
        )
    return "".join(
        f"Entry {n:05d}: The crew of survey boat {n % 43} measured the river before dawn. "
        f"At station {n % 251}, marker {n % 19} stood beside a flooded footbridge.\n"
        for n in range(first, first + lines)
    )


def fit(text, target, count):
    """Calibrate ASCII fixture length against the actual server tokenizer, not bytes."""
    low, high = 0, len(text)
    for _ in range(16):
        n = (low + high) // 2
        prefix = text[:n]
        actual = count(prefix)
        if abs(actual - target) <= 32:
            return prefix
        if actual < target:
            low = n + 1
        else:
            high = n - 1
    raise RuntimeError(f"cannot calibrate fixture to {target} tokens")


def completion(system, user, seed, budget, write):
    result = http(
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "seed": seed,
            "temperature": 1.0,
            "max_completion_tokens": budget,
            "enable_thinking": True,
            "ninfer": {"cache_write": write},
        },
    )
    return {**result["usage"], "finish_reason": result["choices"][0]["finish_reason"], "seed": seed}


def checked_placement(log, arm):
    baseline = {}
    for line in (HERE / "baseline_inventory.txt").read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            layer, *roles = line.split()
            baseline[int(layer)] = tuple(int(value) for role in roles for value in role.split("/"))

    inventory = {}
    totals = []
    for line in log:
        if not line.startswith(OWNER_PREFIX):
            continue
        fields = line.removeprefix(OWNER_PREFIX)
        if match := re.fullmatch(r"layer=(\d+) " + ROLE_FIELDS, fields):
            layer = int(match[1])
            if layer in inventory:
                raise RuntimeError(f"duplicate startup inventory at layer {layer}")
            inventory[layer] = tuple(map(int, match.groups()[1:]))
        elif match := re.fullmatch(r"map=(\S+) " + ROLE_FIELDS, fields):
            totals.append(match.groups())
        else:
            raise RuntimeError(f"malformed startup inventory: {line}")
    expected = MAPS[arm]
    if len(totals) != 1 or totals[0][0] != expected:
        raise RuntimeError(f"startup did not select exactly one {expected} map")
    for layer in sorted(baseline.keys() | inventory.keys()):
        actual, wanted = inventory.get(layer), baseline.get(layer)
        if actual != wanted:
            raise RuntimeError(
                f"layer {layer}: inventory differs from training baseline "
                f"(primary/hot/cold records and bytes): actual={actual}, expected={wanted}"
            )
    if tuple(map(int, totals[0][1:])) != tuple(map(sum, zip(*inventory.values(), strict=True))):
        raise RuntimeError("startup totals differ from per-layer inventory")
    return {
        "map": expected,
        "layers": [
            {
                role: {"records": values[2 * i], "bytes": values[2 * i + 1]}
                for i, role in enumerate(ROLES)
            }
            for _, values in sorted(inventory.items())
        ],
    }


def drive(run, work):
    ids = {item["id"] for item in http("/v1/models")["data"]}
    if MODEL not in ids:
        raise RuntimeError("loopback server is not the A/B server")
    checked_placement((work / "server.log").read_text(encoding="utf-8").splitlines(), RUNS[run])
    diagnostic = run.startswith("diag-")
    seed = 314_159
    warm_text = "Confirm the fixture is loaded."
    # Keep an ordered cell manifest. Only one cell is in flight at a time; Engine and HTTP
    # request IDs are independent, so summarize by non-overlapping completion groups.
    with (work / "cells.jsonl").open("x", encoding="utf-8") as manifest:

        def cell(label, system, users, budget, write=False, k=None, append=None):
            nonlocal seed
            seeds = list(range(seed, seed + len(users)))
            seed += len(users)
            barrier = threading.Barrier(len(users))

            def worker(user, lane_seed):
                barrier.wait(timeout=30)
                return completion(system, user, lane_seed, budget, write)

            begin = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(users)) as pool:
                futures = [
                    pool.submit(worker, user, s) for user, s in zip(users, seeds, strict=True)
                ]
                results = [future.result() for future in futures]
            row = {
                "label": label,
                "c": len(users),
                "k": k,
                "budget": budget,
                "append": append,
                "elapsed_seconds": time.monotonic() - begin,
                "requests": results,
            }
            print(json.dumps(row), file=manifest, flush=True)
            print(label, [result["completion_tokens"] for result in results], flush=True)

        for panel in ("code", "prose"):
            text = corpus(panel)
            system = fit(text, 75_000, lambda prefix: token_count(prefix, warm_text))
            cell(f"warm-{panel}", system, [warm_text], 1, write=True)
            for c, k, budget in SHAPES:
                task = (
                    "Write 800 numbered, self-contained Python unit tests for an improved packet queue. "
                    "Include varied cases for each operation and real assertions; output only Python."
                    if panel == "code"
                    else "Write an 80-chapter chronicle based on this survey, with multiple detailed scenes "
                    "and original dialogue per chapter. Start at chapter one and keep writing scenes."
                )
                users = [f"Variant {lane + 1} of {c}. {task}" for lane in range(c)]
                cell(f"{panel}-c{c}-k{k}", system, users, 384 if diagnostic else budget, k=k)
            if not diagnostic:
                lead = "Read this new appendix, then acknowledge it in one word.\n"
                base = token_count(system, lead)
                for size in (4096, 16_384):
                    appendix = fit(
                        corpus(panel, first=size * 10),
                        size,
                        lambda prefix, system=system, lead=lead, base=base: (
                            token_count(system, lead + prefix) - base
                        ),
                    )
                    cell(f"{panel}-append-{size}", system, [lead + appendix], 1, append=size)
        if not diagnostic:
            system = fit(
                corpus("prose", first=700_000),
                140_000,
                lambda prefix: token_count(prefix, warm_text),
            )
            cell("long-warm", system, [warm_text], 1, write=True)
            cell("long-restore", system, ["Which markers stood close to the footbridge?"], 32)


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def quantile(values, fraction):
    return sorted(values)[math.ceil(fraction * len(values)) - 1]


def summarize(work, arm):
    log = (work / "server.log").read_text(encoding="utf-8").splitlines()
    placement = checked_placement(log, arm)
    cells = read_jsonl(work / "cells.jsonl")
    spec = read_jsonl(work / "speculation.jsonl")
    if (
        sum(r["type"] == "session" for r in spec) != 1
        or any(r["type"] == "drops" and r["count"] for r in spec)
        or spec[-1]["type"] != "drops"
    ):
        raise RuntimeError(
            "speculation log needs one complete, drop-free session; stop cleanly first"
        )
    engine = [r for r in spec if r["type"] == "request"]
    # ninfer-serve's startup warmup is Engine request 1 with a tiny prompt; it is not a cell.
    if engine and engine[0]["id"] == 1 and engine[0]["prompt_tokens"] < 64:
        engine = engine[1:]
    if any(r["outcome"] != 0 for r in engine) or len(engine) != sum(c["c"] for c in cells):
        raise RuntimeError("Engine request completions do not match the cell manifest")
    done = {
        r["request"]["sampling"]["seed"]: r
        for r in read_jsonl(work / "requests.jsonl")
        if r["event"] == "request_done"
    }
    timing = {r["batch"]: r for r in spec if r["type"] == "timing"}
    rounds = defaultdict(list)
    for row in spec:
        if row["type"] == "round":
            rounds[row["batch"]].append(row)
    if rounds.keys() != timing.keys():
        raise RuntimeError("unpaired lane-rounds and batch timings")
    output = []
    offset = 0
    for cell in cells:
        group = engine[offset : offset + cell["c"]]
        offset += cell["c"]
        ids = {r["id"] for r in group}
        # Match counts as a multiset: submission/completion order within a burst is not fixed.
        if Counter((r["prompt_tokens"], r["output_tokens"]) for r in group) != Counter(
            (r["prompt_tokens"], r["completion_tokens"]) for r in cell["requests"]
        ):
            raise RuntimeError(f"Engine/HTTP token totals differ for {cell['label']}")
        requests = []
        warnings = []
        for request in cell["requests"]:
            record = done[request["seed"]]
            result, times = record["result"], record["timings_seconds"]
            if record["recovery"]["attempts"]:
                warnings.append("generation recovery occurred")
            reused = result["prefix_cache_hit_tokens"]
            if not (cell["label"].startswith("warm-") or cell["label"] == "long-warm"):
                target = 140_000 if cell["label"] == "long-restore" else 75_000
                if abs(reused - target) > 512:
                    warnings.append(f"expected ~{target} reused tokens, got {reused}")
            computed = result["computed_prefill_tokens"]
            if cell["append"] is not None and abs(computed - cell["append"]) > 128:
                warnings.append(f"append computed {computed} tokens, expected ~{cell['append']}")
            decode_tokens = request["prompt_tokens_details"]["ninfer"]["decode"]["tokens"]
            requests.append(
                {
                    "seed": request["seed"],
                    "completion_tokens": request["completion_tokens"],
                    "finish_reason": request["finish_reason"],
                    "prefix_cache_hit_tokens": reused,
                    "decode_tokens": decode_tokens,
                    "decode_tok_s": decode_tokens / times["decode"]
                    if decode_tokens > 0 and times["decode"] > 0
                    else None,
                    "prefill_tokens": computed,
                    "prefill_tok_s": computed / times["prefill"] if times["prefill"] else None,
                    "ttft_seconds": times["ttft"],
                }
            )
        summary = {
            "label": cell["label"],
            "requests": requests,
            "burst_output_tok_s": sum(r["completion_tokens"] for r in requests)
            / cell["elapsed_seconds"],
        }
        if cell["k"] is not None:
            if min(r["completion_tokens"] for r in requests) < 0.8 * cell["budget"]:
                warnings.append("a request stopped well before its output budget")
            exact = []
            mix = Counter()
            for batch, rows in rounds.items():
                if not any(r["id"] in ids for r in rows):
                    continue
                t = timing[batch]
                if (
                    any(r["id"] not in ids or r["sampler"] != 1 for r in rows)
                    or not t["valid"]
                    or not t["helper"]
                ):
                    raise RuntimeError(f"unexpected batch {batch} for {cell['label']}")
                mix[f"c{t['c']}-k{t['k']}"] += 1
                if (t["c"], t["k"]) == (cell["c"], cell["k"]):
                    exact.append((t["replay_ms"], sum(r["published"] for r in rows)))
            summary["round_mix"] = mix
            if len(exact) < 32 or len(exact) < 0.8 * sum(mix.values()):
                warnings.append("not enough matched C/K rounds for a steady-state speed cell")
            if exact:
                ms, published = zip(*exact, strict=True)
                summary["matched_rounds"] = {
                    "count": len(exact),
                    "round_p50_ms": quantile(ms, 0.5),
                    "round_p90_ms": quantile(ms, 0.9),
                    "published_tokens_per_round": sum(published) / len(exact),
                    "aggregate_decode_tok_s": 1000 * sum(published) / sum(ms),
                }
        summary["warnings"] = sorted(set(warnings))
        output.append(summary)
    pair = [
        {key: int(value) for key, value in (token.split("=", 1) for token in line.split()[1:])}
        for line in log
        if line.startswith("round-timing-pair ")
    ]
    warnings = []
    if work.name.startswith("diag-"):
        for c, k, _ in SHAPES:
            if not any(r["rows"] == c and r["width"] == k + 1 and r["valid"] for r in pair):
                warnings.append(f"no valid per-card timing for c{c}-k{k}")
        if any(r["invalid"] for r in pair):
            warnings.append("some pair stamp samples were invalid")
    elif pair:
        raise RuntimeError("speed arm unexpectedly ran per-card timing diagnostics")
    with (work / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(
            {
                "placement": placement,
                "cells": output,
                "pair_round_timing": pair,
                "warnings": warnings,
            },
            stream,
            indent=2,
        )
        print(file=stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("serve", "drive", "stop", "summarize"))
    parser.add_argument("run", choices=RUNS)
    args = parser.parse_args()
    work = HERE / "runs" / args.run
    binary_dir = BUILD / RUNS[args.run]
    if args.command == "serve":
        work.parent.mkdir(mode=0o700, exist_ok=True)
        launch(args.run, work, binary_dir)
    elif args.command == "drive":
        drive(args.run, work)
    elif args.command == "stop":
        stop(work, binary_dir)
    else:
        summarize(work, RUNS[args.run])


if __name__ == "__main__":
    main()
