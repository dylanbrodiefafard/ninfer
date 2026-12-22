#!/usr/bin/env python3
"""Compare two placements of one pack on one server: the compiled route counts and a counts file.

The arms differ only in --expert-placement-counts, so the packs, kernels and draft rules are the same.
The gain depends on which experts real text uses, so the requests are recorded ones: agent turns
(coding and decompiling) and News. Both arms get the same requests and seeds, at 1, 4 and 8 requests.
The other rounding changes the sampled text. The comparison therefore uses the decode rounds that had
all lanes, and reports the time of a round beside the tokens per second.

It also reads the server's own counts of expert use after each start, and passes no judgement on
answers: for that the pack gate must run again with the counts file.

usage: deepseek_counts_ab.py --pack ID --counts FILE --seal        CPU, hashes the build
       deepseek_counts_ab.py --pack ID --dry-run | --execute [--until HH:MM] | --report
"""

import argparse
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import deepseek_balance_gate as balance
import deepseek_candidate_gate as cand
import deepseek_main_gate as gate
import deepseek_pack_gate as pack
from engram_ab_worker import atomic_json, connection

# The build needs --expert-placement-counts and the expert kernels of the qualified next server.
BUILD = Path("/build/deepseek-1214-placement-counts")
RUNS = gate.CHECKOUT / "out/tmp-prod/deepseek-counts-ab"
NAME = "ninfer-deepseek-counts-ab"
PART = "ab"
ARMS = ("compiled", "counts")
COUNTS = "/placement-counts.txt"
PAIRS = 4
# Minutes for a start with its long prompts, and for both arms of a pair.
PAIR_MINUTES = 13
CAP = 90
WIDTHS = (1, 4, 8)
# The shortest recorded contexts, about 45,000 tokens each: longer ones cost minutes of prefill.
TURNS = ("ctxa", "ctxb", "ctxc", "ctxg")
TURN_TOKENS = 500
NEWS_TOKENS = 700
FIRST_SEED = 881 << 24
REQUESTS = {1: 4, 4: 12, 8: 16}
MIN_ROUNDS = 100
# Two-sided 95% Student t quantile for PAIRS - 1 degrees of freedom.
T95 = 3.182


def bind_modules(root):
    pack.BUILD = balance.BUILD = BUILD
    pack.MARGIN_BUILDS = (*pack.MARGIN_BUILDS, BUILD.name)
    balance.ROOT, balance.NAME, balance.PARTS = root, NAME, {PART: (PAIRS * PAIR_MINUTES, CAP)}
    balance.ENTRY = gate.ENTRY.replace("deepseek_main_gate.py", Path(__file__).name)


def sources():
    return {Path(__file__).name: gate.digest(__file__)}


def counts_lines(text):
    """The placement counts by (layer, source ID); the server checks them again."""
    values = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        key, count = line.split(" ")
        layer, source = map(int, key.split(":"))
        if (layer, source) in values:
            raise RuntimeError(f"a second count for {key}")
        values[layer, source] = int(count)
    return values


def seal(name, counts):
    if not counts_lines(counts.read_text()):
        raise RuntimeError(f"{counts} is empty")
    config = pack.seal(name, "layer-balanced", "auto", "layer-balanced")
    served = config["argv"]["new"]
    return config | {
        "argv": {
            "compiled": served,
            "counts": [*served, "--expert-placement-counts", COUNTS],
        },
        "counts": {"path": str(counts), "sha256": gate.digest(counts)},
        "pairs": PAIRS,
        "ab_sha256": sources(),
    }


def launch_argv(config, root):
    # The gate's launcher mounts both packs, the build and the locks.
    argv = pack.launch_argv(config, root, PART)

    def bind(host, inside):
        return ["--mount", f"type=bind,src={host},dst={inside},readonly"]

    at = argv.index(config["image"])
    extra = [
        *bind(config["counts"]["path"], COUNTS),
        *bind(pack.CONTEXTS, "/contexts"),
        *bind(pack.CASE, "/case"),
    ]
    return argv[:at] + extra + argv[at:]


def requests(kind, c, pair):
    """The bodies of one cell: the same for both arms, other seeds in every pair."""
    bodies = []
    for index in range(REQUESTS[c]):
        seed = FIRST_SEED + 10_000 * pair + 100 * c + index
        if kind == "turns":
            path = Path(f"/contexts/contexts/{TURNS[index % len(TURNS)]}.json")
            body = pack.reply_body(json.loads(path.read_text()), seed)
            body["max_tokens"] = TURN_TOKENS
        else:
            import news_local  # Mounted at /case.

            body = news_local.request_body("think-plain", index)
            body |= {"seed": seed, "stream": False, "max_tokens": NEWS_TOKENS}
        bodies.append(body)
    return bodies


def send(body, deadline):
    with connection("/v1/chat/completions", deadline) as conn:
        headers = {"Content-Type": "application/json"}
        conn.request("POST", "/v1/chat/completions", json.dumps(body), headers)
        with conn.getresponse() as response:
            reply = response.read()
            # The text of a reply is private: only its length is reported.
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status} ({len(reply)} bytes)")


def width_rates(rows, c):
    """The rounds that had `c` lanes: their number, mean time, tokens and mix of draft lengths."""
    published = defaultdict(int)
    for row in rows:
        if row["type"] == "round":
            published[row["batch"]] += row["published"]
    times, by_draft = [], defaultdict(list)
    tokens = 0
    for row in rows:
        if row["type"] == "timing" and row["c"] == c and row["valid"]:
            ms = gate.forward_ms(row, "main")
            times.append(ms)
            by_draft[row["k"]].append(ms)
            tokens += published[row["batch"]]
    if len(times) < MIN_ROUNDS:
        raise RuntimeError(f"only {len(times)} rounds had {c} lanes")
    return {
        "rounds": len(times),
        "round_ms": statistics.fmean(times),
        "tok_s": 1000 * tokens / sum(times),
        "tokens_per_round": tokens / len(times),
        "draft": {str(k): [len(v), statistics.fmean(v)] for k, v in sorted(by_draft.items())},
    }


def measure_cell(kind, c, pair, log, offset, deadline):
    limit = min(deadline, time.monotonic() + 240)
    bodies = requests(kind, c, pair)
    with ThreadPoolExecutor(c) as pool:
        list(pool.map(lambda body: send(body, limit), bodies))
    offset, rows = gate.records(log, offset, len(bodies), limit)
    return offset, width_rates(rows, c)


def expert_use(directory):
    """The server's last cumulative count of decode lookups, by layer and source ID."""
    last = max(directory.glob("routes.json.*/routes-*.json"), key=lambda path: path.name)
    value = json.loads(last.read_text())
    return {key: value[key] for key in ("rounds", "decode_lookups", "source_ids")}


def visit(directory, config, arm, pair, deadline):
    served = pack.arm_config(config, arm)
    argv = served["argv"]
    split = pack.option(argv, "--expert-pair-split")
    at = argv.index("--expert-pair-split")  # balance.server() adds the split itself.
    served["argv"] = argv[:at] + argv[at + 2 :]
    load, cells = {}, {}
    with (
        pack.host_load(load),
        balance.server(directory, served, split, deadline) as (log, ready, owners),
    ):
        # Every lane's prompt is in the cache before the first timed round.
        for body in requests("turns", 1, pair):
            send(body | {"max_tokens": 2}, deadline)
        offset, _ = gate.records(log, ready, REQUESTS[1], deadline)
        for c in WIDTHS:
            for kind in ("turns", "news"):
                offset, cells[f"{kind}-C{c}"] = measure_cell(kind, c, pair, log, offset, deadline)
    return {"placement": owners, "cells": cells, "use": expert_use(directory)} | load


def worker(root=Path("/ab")):
    os.umask(0o022)
    cand.require_locks()
    config = json.loads((root / "plan.json").read_text())
    if config["ab_sha256"] != sources() or gate.digest(COUNTS) != config["counts"]["sha256"]:
        raise RuntimeError("this script or the counts file changed after sealing")
    sys.path.insert(0, "/case")
    pack.copy_binaries(config)
    pack.check_files(config, root)
    output = Path(tempfile.mkdtemp(prefix="attempt-", dir=root))
    output.chmod(0o755)
    deadline = time.monotonic() + 60 * CAP - 60
    for pair in range(PAIRS):
        receipt = root / f"pair-{pair}.json"
        if receipt.is_file():
            continue
        visits = {}
        for arm in ARMS[:: 1 if pair % 2 == 0 else -1]:
            visits[arm] = visit(output / f"pair-{pair}-{arm}", config, arm, pair, deadline)
        if visits["compiled"]["placement"]["digests"] == visits["counts"]["placement"]["digests"]:
            raise RuntimeError("both arms placed the experts alike: the counts had no effect")
        atomic_json(receipt, visits)
        print(f"pair {pair} done", flush=True)


def compare(pairs, cell, metric):
    """Percent change of the counts arm over the compiled one, with a 95% interval."""
    logs = [
        math.log(p["counts"]["cells"][cell][metric] / p["compiled"]["cells"][cell][metric])
        for p in pairs
    ]
    mean = statistics.fmean(logs)
    half = T95 * statistics.stdev(logs) / math.sqrt(len(logs)) if len(logs) == PAIRS else math.inf
    return [100 * math.expm1(value) for value in (mean, mean - half, mean + half)]


def report(root):
    pairs = [
        json.loads(path.read_text())
        for pair in range(PAIRS)
        if (path := root / f"pair-{pair}.json").is_file()
    ]
    if not pairs:
        raise RuntimeError("no finished pair")
    print(f"{len(pairs)} of {PAIRS} pairs; counts file over compiled counts")
    for cell in pairs[0]["compiled"]["cells"]:
        for metric in ("round_ms", "tokens_per_round", "tok_s"):
            mean, low, high = compare(pairs, cell, metric)
            print(f"  {cell:9} {metric:16} {mean:+5.1f}% [{low:+.1f}, {high:+.1f}]")
    drafts = Counter()
    for pair in pairs:
        for arm in ARMS:
            for cell in pair[arm]["cells"].values():
                drafts.update({(arm, k): v[0] for k, v in cell["draft"].items()})
    print("  rounds by draft length", {f"{arm} {k}": n for (arm, k), n in sorted(drafts.items())})


def execute(root, config, until):
    with (root / "campaign.lock").open("a") as campaign:
        gate.fcntl.flock(campaign, gate.fcntl.LOCK_EX | gate.fcntl.LOCK_NB)
        cand.ROOT, cand.NAME, cand.TIMED = root, NAME, (PART,)

        def left():
            return sum(not (root / f"pair-{pair}.json").is_file() for pair in range(PAIRS))

        while left():
            if until is not None and time.time() + 60 * PAIR_MINUTES * left() > until:
                raise RuntimeError("it would end after --until: not started")
            gate.check_production()
            if not gate.locks_free():
                time.sleep(5)
                continue
            gate.check_memory()
            with cand.timed_run([PART]):
                gate.check_production()
                if not gate.locks_free():
                    continue
                with subprocess.Popen(launch_argv(config, root)) as client:
                    try:
                        code = client.wait()
                    except BaseException:
                        subprocess.run(["docker", "stop", "--time", "40", NAME], check=False)
                        raise
            if code == 75:
                time.sleep(5)
            elif code != 0 or left():
                raise RuntimeError(f"stopped ({code}); see {root}. Repeat the command to resume")
    report(root)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("--seal", "--dry-run", "--execute", "--report"):
        mode.add_argument(name, action="store_true")
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--pack", metavar="ID")
    parser.add_argument("--counts", type=Path, metavar="FILE")
    parser.add_argument("--until", metavar="HH:MM", help="do not start if it would end later")
    parser.add_argument("--only", help=argparse.SUPPRESS)  # The gates' launcher names the part.
    args = parser.parse_args()

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, stop)
    if args.worker:
        bind_modules(Path("/ab"))
        worker()
        return
    if args.pack is None or args.seal != (args.counts is not None):
        parser.error("--pack is required, and --counts with --seal alone")
    root = RUNS / args.pack
    bind_modules(root)
    plan = root / "plan.json"
    try:
        if args.seal:
            config = seal(args.pack, args.counts.resolve())
            if plan.is_file() and json.loads(plan.read_text()) != config:
                raise RuntimeError(f"{plan} has other inputs; archive {root} first")
            root.mkdir(parents=True, mode=0o700, exist_ok=True)
            atomic_json(plan, config)
            print(plan)
            return
        if args.report:
            report(root)
            return
        config = json.loads(plan.read_text())
        if config["ab_sha256"] != sources() or config["gate_sha256"] != pack.gate_sources():
            raise RuntimeError("the scripts changed after sealing")
        if args.dry_run:
            show = {"minutes": PAIRS * PAIR_MINUTES, "cap_min": CAP, "arms": config["argv"]}
            print(json.dumps(show | {"docker": launch_argv(config, root)}, indent=2))
        else:
            execute(root, config, pack.parse_until(args.until) if args.until else None)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(f"DeepSeek counts A/B: {error}")


if __name__ == "__main__":
    main()
