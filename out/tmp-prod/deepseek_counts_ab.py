#!/usr/bin/env python3
"""Compare two placements of one pack on one server: the compiled route counts and a counts file.

The arms differ only in --expert-placement-counts, so the packs, kernels and draft rules are the same.
The gain depends on which experts real text uses, so the requests are recorded ones: agent turns
(coding and decompiling) and News. None is in the traffic or the collections that the counts come from.
Both arms get the same requests and seeds, at 1, 4 and 8 requests.
The other rounding changes the sampled text. The comparison therefore uses the decode rounds that had
all lanes. Tokens per second decide; the time of a round is compared at equal draft lengths.

It also reads the server's own counts of expert use after each start, and passes no judgement on
answers: for that the pack gate must run again with the counts file.

The servers' own logs quote the requests, so they stay in the private store. Every pair has a container
of its own and frees the locks after it. Still, start this only when no evening of the pack gate runs.

usage: deepseek_counts_ab.py --pack ID --counts FILE --seal        CPU, hashes the build
       deepseek_counts_ab.py --pack ID --dry-run | --execute [--until HH:MM] | --report
"""

import argparse
import fcntl
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import deepseek_balance_gate as balance
import deepseek_candidate_gate as cand
import deepseek_main_gate as gate
import deepseek_pack_gate as pack
from engram_ab_worker import atomic_json, connection

RUNS = gate.CHECKOUT / "out/tmp-prod/deepseek-counts-ab"
NAME = "ninfer-deepseek-counts-ab"
LOGS = pack.PRIVATE / "counts-ab"
ARMS = ("compiled", "counts")
PAIRS = 4
# Minutes for both arms of a pair, each with a start and its long prompts, and the backstop.
PAIR_MINUTES, CAP = 16, 40
PARTS = tuple(f"pair-{pair}" for pair in range(PAIRS))
WIDTHS = (1, 4, 8)
# Turns of three sessions recorded before 2026-12-19, of 46,000 to 124,000 tokens. The collections have
# their system prompts, but under 2% of their other text. ctxg shares a quarter of its
# tool results with them.
TURNS = ("ctxa", "ctxc", "ctxd", "panel1")
TURN_TOKENS = 500
# Requests of stories from before 2026-12-21, from the part of the sample that no collection uses.
NEWS = pack.PRIVATE / "news-sample-20261221/requests"
NEWS_IDS = (
    "topics-contrast-structure:094bc985d02c",
    "bias:efc51da3e925",
    "topics-timeline:ee22a7183806",
    "topics-intl:6b612c8e6ce3",
    "topics-contrast-region:1c4f125e251b",
    "bias-gate:36635a4f759f",
    "topics-contrast-intl:add095092fce",
    "topics-region-summ:2d501ba2bd79",
)
NEWS_TOKENS = 700
FIRST_SEED = 881 << 24
REQUESTS = {1: 4, 4: 16, 8: 32}
MIN_ROUNDS = 100
# A missing cell leaves fewer pairs than the gates expect.
gate.T95 |= {1: 12.706, 2: 4.303}


def bind_modules(root):
    balance.ROOT, balance.NAME = root, NAME
    balance.PARTS = dict.fromkeys(PARTS, (PAIR_MINUTES, CAP))
    balance.ENTRY = gate.ENTRY.replace("deepseek_main_gate.py", Path(__file__).name)


def sources():
    return {Path(__file__).name: gate.digest(__file__)}


def seal(name, counts):
    config = pack.seal(name, "layer-balanced", "auto", "layer-balanced", counts=counts)
    served = config["argv"]["new"]
    at = served.index("--expert-placement-counts")
    return config | {
        "argv": {"compiled": served[:at] + served[at + 2 :], "counts": served},
        "pairs": PAIRS,
        "ab_sha256": sources(),
    }


def launch_argv(config, root, part):
    # The gate's launcher mounts the packs, the counts file, the build and the locks.
    argv = pack.launch_argv(config, root, part)

    def bind(host, inside, mode=",readonly"):
        return ["--mount", f"type=bind,src={host},dst={inside}{mode}"]

    at = argv.index(config["image"])
    extra = [
        *bind(pack.CONTEXTS, "/contexts"),
        *bind(LOGS / config["pack"], "/logs", ""),
        *bind(NEWS, "/news"),
    ]
    return argv[:at] + extra + argv[at:]


def news_request(name, directory=Path("/news")):
    """A recorded News request without its answer schema, whose grammar would change the drafts.

    `cache_prompt` belongs to another server's API.
    """
    with (directory / f"{name.split(':')[0]}.jsonl").open() as lines:
        body = next(row["request"] for row in map(json.loads, lines) if row["id"] == name)
    return {
        key: value for key, value in body.items() if key not in ("response_format", "cache_prompt")
    }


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
            body = news_request(NEWS_IDS[index % len(NEWS_IDS)])
            body |= {"model": "deepseek", "seed": seed, "stream": False, "max_tokens": NEWS_TOKENS}
            body |= {"temperature": 1.0, "top_p": 1.0}  # Greedy lanes would repeat one text.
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
    """The rounds that had `c` lanes: their number, mean time, tokens and draft lengths."""
    published = defaultdict(int)
    for row in rows:
        if row["type"] == "round":
            published[row["batch"]] += row["published"]
    by_draft = defaultdict(list)
    tokens = 0
    for row in rows:
        if row["type"] == "timing" and row["c"] == c and row["valid"]:
            by_draft[row["k"]].append(gate.forward_ms(row, "main"))
            tokens += published[row["batch"]]
    rounds = sum(map(len, by_draft.values()))
    if rounds < MIN_ROUNDS:
        return {"rounds": rounds, "missing": f"fewer than {MIN_ROUNDS} rounds had {c} lanes"}
    return {
        "rounds": rounds,
        "tok_s": 1000 * tokens / sum(map(sum, by_draft.values())),
        "tokens_per_round": tokens / rounds,
        "draft": {str(k): [len(v), statistics.fmean(v)] for k, v in sorted(by_draft.items())},
    }


def measure_cell(kind, c, pair, log, offset, deadline):
    bodies = requests(kind, c, pair)
    with ThreadPoolExecutor(c) as pool:
        list(pool.map(lambda body: send(body, deadline), bodies))
    offset, rows = gate.records(log, offset, len(bodies), deadline)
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


def worker(part, root=Path("/ab")):
    os.umask(0o022)
    cand.require_locks()
    config = json.loads((root / "plan.json").read_text())
    if config["ab_sha256"] != sources():
        raise RuntimeError("this script changed after sealing")
    pack.copy_binaries(config)
    pack.check_files(config, root)
    output = Path(tempfile.mkdtemp(prefix=f"{part}-", dir="/logs"))
    owner = output.parent.stat()
    os.chown(output, owner.st_uid, owner.st_gid)  # The container is root.
    deadline = time.monotonic() + 60 * CAP - 60
    pair = PARTS.index(part)
    visits = {
        arm: visit(output / arm, config, arm, pair, deadline)
        for arm in ARMS[:: 1 if pair % 2 == 0 else -1]
    }
    if visits["compiled"]["placement"]["digests"] == visits["counts"]["placement"]["digests"]:
        raise RuntimeError("both arms placed the experts alike: the counts had no effect")
    atomic_json(root / f"{part}.json", visits)
    print(f"{part} done", flush=True)


def equal_draft_ratio(old, new):
    """The ratio of the round times, each draft length weighted by the rounds of both arms."""
    shared = old["draft"].keys() & new["draft"].keys()
    weights = {k: old["draft"][k][0] + new["draft"][k][0] for k in shared}
    times = [sum(n * arm["draft"][k][1] for k, n in weights.items()) for arm in (old, new)]
    return times[1] / times[0]


METRICS = {
    "tok_s": lambda old, new: new["tok_s"] / old["tok_s"],
    "tokens_per_round": lambda old, new: new["tokens_per_round"] / old["tokens_per_round"],
    "round_ms": equal_draft_ratio,
}


def compare(pairs, cell, metric):
    """Percent change of the counts arm over the compiled one with a 95% interval, and its pairs."""
    arms = [[pair[arm]["cells"][cell] for arm in ARMS] for pair in pairs]
    logs = [
        math.log(METRICS[metric](*values))
        for values in arms
        if not any("missing" in value for value in values)
    ]
    if not logs:
        return None
    mean, half = statistics.fmean(logs), math.inf
    if len(logs) > 1:
        half = gate.T95[len(logs) - 1] * statistics.stdev(logs) / math.sqrt(len(logs))
    low, high = (100 * math.expm1(value) for value in (mean - half, mean + half))
    return 100 * math.expm1(mean), low, high, len(logs)


def report(root):
    pairs = [
        json.loads(path.read_text()) for part in PARTS if (path := root / f"{part}.json").is_file()
    ]
    if not pairs:
        raise RuntimeError("no finished pair")
    print(f"{len(pairs)} of {PAIRS} pairs; counts file over compiled counts; tok_s decides")
    for cell in pairs[0]["compiled"]["cells"]:
        for metric in METRICS:
            value = compare(pairs, cell, metric)
            if value is None:
                print(f"  {cell:9} {metric:16} too few rounds in every pair")
                continue
            mean, low, high, count = value
            print(f"  {cell:9} {metric:16} {mean:+5.1f}% [{low:+.1f}, {high:+.1f}], {count} pairs")
    print(
        "  The requests are not from the traffic or the collections behind the counts file. The turns"
    )
    print("  share their system prompts with it, and under 2% of their tool results and replies.")


def execute(root, config, until):
    logs = LOGS / config["pack"]
    logs.mkdir(parents=True, mode=0o700, exist_ok=True)
    with (root / "campaign.lock").open("a") as campaign:
        fcntl.flock(campaign, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for part in PARTS:
            while not (root / f"{part}.json").is_file():
                run_pair(root, config, part, until)
    report(root)


def run_pair(root, config, part, until):
    """Run one pair, or return to be called again when the cards or the host were taken."""
    cand.ROOT, cand.NAME, cand.TIMED = root, NAME, (part,)
    if until is not None and time.time() + 60 * PAIR_MINUTES > until:
        raise RuntimeError(f"{part} would end after --until: not started")
    gate.check_production()
    if not gate.locks_free():
        time.sleep(5)
        return
    gate.check_memory()
    with ExitStack() as timed:
        try:
            timed.enter_context(cand.timed_run([part]))
        except (FileExistsError, RuntimeError) as error:
            # Another timed run marked the host first, or a build kept its lock.
            print(f"waiting: {error}", flush=True)
            time.sleep(5)
            return
        gate.check_production()
        if not gate.locks_free():
            return
        with subprocess.Popen(launch_argv(config, root, part)) as client:
            try:
                code = client.wait()
            except BaseException:
                subprocess.run(["docker", "stop", "--time", "40", NAME], check=False)
                raise
    if code == 75:
        time.sleep(5)
    elif code != 0 or not (root / f"{part}.json").is_file():
        raise RuntimeError(f"{part} stopped ({code}). Repeat the command to resume")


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
    parser.add_argument("--only", choices=PARTS, help=argparse.SUPPRESS)
    args = parser.parse_args()

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, stop)
    if args.worker:
        bind_modules(Path("/ab"))
        worker(args.only)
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
            show = {"minutes": PAIRS * PAIR_MINUTES, "pair_cap_min": CAP, "arms": config["argv"]}
            print(json.dumps(show | {"docker": launch_argv(config, root, PARTS[0])}, indent=2))
        else:
            execute(root, config, pack.parse_until(args.until) if args.until else None)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(f"DeepSeek counts A/B: {error}")


if __name__ == "__main__":
    main()
