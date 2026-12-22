#!/usr/bin/env python3
"""Time the decode rounds of a pack by card and layer, beside 03u4n, at 1, 4 and 8 requests.

A diagnostic for the speed plan: it passes or fails no pack. It runs the server, the packs and the
settings that deepseek_pack_gate.py sealed for the pack, with a fixed draft of two tokens, and refuses
to start before that gate's `correct` and `speed` have finished. Results are in the folder
round-timing/ of the pack's campaign. A repeated command skips a finished pack.

The server writes for each layer how long each card worked and how long the 5090 waited, and for every
round the experts that each card ran, so the speed model can be checked on the very same rounds.

usage: deepseek_pack_timing.py --pack ID --dry-run | --execute [--until HH:MM] | --report
"""

import argparse
import http.client
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import deepseek_balance_gate as balance
import deepseek_candidate_gate as cand
import deepseek_main_gate as gate
import deepseek_pack_gate as pack
from engram_ab_worker import atomic_json

NAME = "ninfer-deepseek-pack-timing"
PART = "round-timing"
# Minutes once both locks are held. The packs are not hashed again.
ESTIMATE, CAP = 8, 16
WIDTHS = (1, 4, 8)
ORDER = ("new", "03u4n")
BEFORE = ("correct", "speed")
# The gate's own parts take the same locks within seconds of one another.
POLL_S = 2


def sources():
    return {Path(__file__).name: gate.digest(__file__)}


def sealed(campaign):
    """The campaign's plan, if its server and this checkout's scripts are still the sealed ones."""
    config = json.loads((campaign / "plan.json").read_text())
    if config["gate_sha256"] != pack.gate_sources():
        raise RuntimeError("this checkout's gate scripts are not the sealed ones; merge them first")
    return config


def launch_argv(config, root):
    balance.PARTS = {PART: (ESTIMATE, CAP)}
    balance.NAME = NAME
    balance.ENTRY = gate.ENTRY.replace("deepseek_main_gate.py", Path(__file__).name)
    return pack.launch_argv(config, root, PART)


def wait_reason(campaign, now):
    """Why the run cannot start at `now`, or None."""
    if missing := [part for part in BEFORE if not (campaign / f"{part}.json").is_file()]:
        return f"waiting for the pack gate's {' and '.join(missing)}"
    ends = now + 60 * ESTIMATE
    if any(start < ends and now < end for start, end in pack.play_intervals()):
        return "waiting: people play"
    return None if gate.locks_free() else "waiting for the locks of the cards"


def execute(campaign, config, until):
    root = campaign / PART
    root.mkdir(mode=0o700, exist_ok=True)
    plan = root / "plan.json"
    wanted = config | {"timing_sha256": sources()}
    if plan.is_file() and json.loads(plan.read_text()) != wanted:
        raise RuntimeError(f"{plan} has other inputs; archive {root} first")
    atomic_json(plan, wanted)
    cand.ROOT, cand.NAME, cand.TIMED = root, NAME, (PART,)
    said = None
    while not (root / f"{PART}.json").is_file():
        if until is not None and time.time() + 60 * ESTIMATE > until:
            raise RuntimeError("it would end after --until: not started")
        if reason := wait_reason(campaign, time.time()):
            if reason != said:
                print(reason, flush=True)
            said = reason
            time.sleep(POLL_S if "locks" in reason else 20)
            continue
        if cand.TIMED_RUN.exists():
            time.sleep(POLL_S)  # A timed part of the gate is about to take the locks.
            continue
        gate.check_production()
        gate.check_memory()
        inputs = campaign / "inputs.json"  # `correct` compared every file's SHA-256.
        if not (root / inputs.name).is_file():
            atomic_json(root / inputs.name, json.loads(inputs.read_text()))
        with cand.timed_run([PART]):
            # The wait for a build can be long.
            if wait_reason(campaign, time.time()):
                continue
            gate.check_production()
            gate.check_memory()
            with subprocess.Popen(launch_argv(config, root)) as client:
                try:
                    code = client.wait()
                except BaseException:
                    subprocess.run(["docker", "stop", "--time", "40", NAME], check=False)
                    raise
        if code == 75:
            time.sleep(POLL_S)
        elif code != 0 or not (root / f"{PART}.json").is_file():
            raise RuntimeError(f"stopped ({code}); see {root}. Repeat the command to resume")
    report(root)


@contextmanager
def round_timing(value):
    """Start servers with this NINFER_DEEPSEEK_ROUND_TIMING. balance.server() asks for "0"."""
    plain = gate.workload

    def workload(argv, log, env):
        return plain(argv, log, env=env | {"NINFER_DEEPSEEK_ROUND_TIMING": value})

    gate.workload = workload
    try:
        yield
    finally:
        gate.workload = plain


def measure(directory, config, arm, timing):
    served = pack.arm_config(config, arm)
    argv = served["argv"]
    split = pack.option(argv, "--expert-pair-split")
    at = argv.index("--expert-pair-split")  # balance.server() adds the split itself.
    served["argv"] = argv[:at] + argv[at + 2 :]
    limit = pack.far_deadline()
    load = {}
    with (
        round_timing(timing),
        pack.host_load(load),
        balance.server(directory, served, split, limit, timing=True) as (log, ready, owners),
    ):
        offset = ready
        for c in WIDTHS:
            for panel in ("code", "prose"):
                end = time.monotonic() + 90
                results = gate.wave(panel, c, balance.TIMING_TOKENS, "timing", end)
                offset, _ = gate.records(log, offset, len(results), end)
    console = (directory / "server.log").read_text()
    widths = {f"C{c}": balance.timing_report(console, c) for c in WIDTHS}
    listed = console.count("\nround-attribution ")
    log = str(directory / "server.log")
    return {"placement": owners, "log": log, "listed_rounds": listed, "widths": widths} | load


def measure_arm(output, config, arm):
    """Ask for the times and the experts of every round. That list has not run on these packs yet: if
    the server refuses it, take the times alone."""
    try:
        return measure(output / arm, config, arm, "attribution")
    except (OSError, RuntimeError, http.client.HTTPException) as error:
        print(f"{arm}: no list of rounds ({error}); the times alone", flush=True)
        pack.settle()
        return measure(output / f"{arm}-times", config, arm, "0")


def worker(root=Path("/ab")):
    started = time.monotonic()
    os.umask(0o022)
    cand.require_locks()
    config = json.loads((root / "plan.json").read_text())
    if config["timing_sha256"] != sources():
        raise RuntimeError("this script changed after the start")
    pack.copy_binaries(config)
    pack.check_files(config, root)
    output = Path(tempfile.mkdtemp(prefix="attempt-", dir=root))
    output.chmod(0o755)
    for arm in ORDER:
        receipt = root / f"{arm}.json"
        if not receipt.is_file():
            atomic_json(receipt, measure_arm(output, config, arm))
    values = {arm: json.loads((root / f"{arm}.json").read_text()) for arm in ORDER}
    atomic_json(root / f"{PART}.json", {"draft": balance.TIMING_DRAFT, "arms": values})
    print(f"finished in {(time.monotonic() - started) / 60:.1f} min", flush=True)


def report(root):
    value = json.loads((root / f"{PART}.json").read_text())
    for arm, result in value["arms"].items():
        print(
            f"{arm}: {result['listed_rounds']} rounds listed; host load {result['host_busy_cpus']}"
        )
        for width, rounds in result["widths"].items():
            if rounds["per_layer"] is None:
                print(f"  {width}: too few complete rounds; medians in us {rounds['p50_us']}")
                continue
            total = ", ".join(f"{key} {ms:.2f}" for key, ms in rounds["total_ms"].items())
            print(
                f"  {width}: {rounds['pair_rounds']} rounds of {rounds['round_ms']:.2f} ms; {total}"
            )
    print(root / f"{PART}.json")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("--dry-run", "--execute", "--report"):
        mode.add_argument(name, action="store_true")
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--pack", metavar="ID")
    parser.add_argument("--until", metavar="HH:MM", help="do not start if it would end later")
    parser.add_argument("--only", help=argparse.SUPPRESS)  # The gates' launcher names the part.
    args = parser.parse_args()

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, stop)
    if args.worker:
        worker()
        return
    if args.pack is None:
        parser.error("--pack is required")
    campaign = pack.RUNS / args.pack
    try:
        if args.report:
            report(campaign / PART)
            return
        config = sealed(campaign)
        if args.dry_run:
            docker = launch_argv(config, campaign / PART)
            show = {"estimate_min": ESTIMATE, "cap_min": CAP, "arms": config["argv"]}
            show |= {"now": wait_reason(campaign, time.time()), "docker": docker}
            print(json.dumps(show, indent=2))
        else:
            execute(campaign, config, pack.parse_until(args.until) if args.until else None)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(f"DeepSeek pack timing: {error}")


if __name__ == "__main__":
    main()
