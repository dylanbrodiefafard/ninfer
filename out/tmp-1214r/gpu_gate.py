"""Attribute 1017 vs 1214 settled decode/verify rounds at six fixed shapes."""

import argparse
import ctypes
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
import time
import uuid
from collections import Counter, defaultdict
from contextlib import suppress
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
SPEED = runpy.run_path(str(HERE.parent / "tmp-1214s/gpu_gate.py"))
RUNNER = SPEED["RUNNER"].parent.parent / HERE.name / Path(__file__).name
BUILDS = {arm: Path(f"/build/deepseek-1214r-{arm}") for arm in "AB"}
LAYERS, EXPERTS = SPEED["LAYERS"], SPEED["EXPERTS"]
VISIBILITY = SPEED["VISIBILITY"]
PORT, CONTAINER = SPEED["PORT"], SPEED["CONTAINER"]
TIMING_ENV = SPEED["TIMING_ENV"]
FIXED_K0 = "NINFER_DEEPSEEK_FIXED_K0"
CELLS = {0: (1,), 3: (1, 4, 12), 5: (1,), 2: (12,)}
BUDGETS = {1: 1024, 4: 512, 12: 384}
MIN_ROUNDS = 32
TOTAL_SECONDS, STAGE_SECONDS, CLEANUP_SECONDS = 30 * 60, 200, 16
DEVICES = "PHCR"  # Primary fixed, Hot, Cold, mapped host RAM (executes on the primary).


def server_args(arm, k, work, model):
    argv = SPEED["server_args"](arm, work, model)
    argv[0] = str(BUILDS[arm] / "apps/ninfer-serve")
    i = argv.index("--adaptive-draft")
    argv[i : i + 1] = ["--draft-tokens", str(k)] if k else []
    return argv


def stage_env(k):
    env = {name: value for name, value in os.environ.items() if not name.startswith("NINFER_")}
    env.update(VISIBILITY)
    env.pop("GPU_DEVICE_ORDINAL", None)
    env[TIMING_ENV] = "attribution"
    if k == 0:
        env[FIXED_K0] = "1"
    return env


def check_inputs():
    if any(os.environ.get(name) != "" for name in VISIBILITY):
        raise RuntimeError("offline preflight requires empty GPU visibility variables")
    SPEED["shared"]()["check_port"](PORT)
    for arm, paths in SPEED["ASSETS"].items():
        for path, size in zip(paths, SPEED["ASSET_BYTES"][arm], strict=True):
            if not path.is_file() or not os.access(path, os.R_OK) or path.stat().st_size != size:
                raise RuntimeError(f"wrong size or unreadable artifact: {path}")
    priors, _ = SPEED["prior_inputs"]()  # Also checks exact cal1 keep hash and packed order.
    for arm, build in BUILDS.items():
        binary = build / "apps/ninfer-serve"
        cache = set((build / "CMakeCache.txt").read_text().splitlines())
        if (
            not {
                f"CMAKE_HOME_DIRECTORY:INTERNAL={RUNNER.parent / f'source-{arm}'}",
                "CMAKE_BUILD_TYPE:STRING=Release",
                "NINFER_ENABLE_HIP_EXPERT_HELPER:BOOL=ON",
            }
            <= cache
        ):
            raise RuntimeError(f"{arm}: not the dedicated Release HIP attribution build")
        packed = struct.pack(f"<{LAYERS * EXPERTS}Q", *(n for row in priors[arm] for n in row))
        with binary.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as elf:
            markers = (b"served-ranked-mirrors\0", b"round-attribution ", FIXED_K0.encode(), packed)
            if elf[:4] != b"\x7fELF" or any(elf.find(marker) < 0 for marker in markers):
                raise RuntimeError(f"{arm}: missing ranked placement, attribution, K0 or prior")
        flags = set(
            re.findall(
                r"--[\w-]+", subprocess.check_output([binary, "--help"], text=True, timeout=5)
            )
        )
        required = {arg for arg in server_args(arm, 3, HERE, "offline") if arg.startswith("--")}
        if missing := required - flags:
            raise RuntimeError(f"{arm}: missing flags: {sorted(missing)}")
        print(f"{arm}: {binary}", flush=True)
    if len(BUILDS) * len(CELLS) * STAGE_SECONDS + 90 > TOTAL_SECONDS:
        raise RuntimeError("stage caps leave insufficient time for preflight and comparison")
    check_analysis()
    print(
        "Offline preflight passed: six fixed shapes, cal1 keep/prior and round attribution",
        flush=True,
    )


def metadata(log):
    def one(kind):
        (value,) = re.findall(rf"^round-attribution-{kind} (.+)$", log, re.MULTILINE)
        return value

    owners = one("owners")
    counts = list(map(int, one("prior").split()))
    record_bytes = list(map(int, one("record-bytes").split()))
    if (
        len(owners) != LAYERS * EXPERTS
        or set(owners) - set(DEVICES)
        or len(counts) != len(owners)
        or min(counts) < 0
        or len(record_bytes) != LAYERS
        or min(record_bytes) <= 0
    ):
        raise RuntimeError("invalid startup placement metadata")
    return owners, counts, record_bytes


def round_record(line, owners, record_bytes):
    c, width, forward, hot_wait, cold_wait, misses, miss_bytes, *masks = line.split()
    if len(masks) != LAYERS * 3 or any(len(mask) != EXPERTS // 4 for mask in masks):
        raise RuntimeError("wrong route mask geometry")
    durable, executed = Counter(), Counter()
    routed = []
    tail = [0, 0]
    owner_indices = {device: i for i, device in enumerate(DEVICES)}
    for layer in range(LAYERS):
        hits = {}
        for side, mask in zip("PHC", masks[3 * layer : 3 * layer + 3], strict=True):
            for nibble, char in enumerate(mask):
                bits = int(char, 16)
                while bits:
                    low = bits & -bits
                    bits ^= low
                    expert = 4 * nibble + low.bit_length() - 1
                    owner = owners[layer * EXPERTS + expert]
                    if expert in hits or (owner == "R" and side != "P"):
                        raise RuntimeError("inconsistent executed route assignment")
                    actual = "R" if owner == "R" else side
                    durable[owner] += 1
                    executed[actual] += 1
                    # The tuple codes preserve the durable owner when a mirror served the route.
                    hits[expert] = [expert, owner_indices[owner], owner_indices[actual]]
                    if owner == "R":
                        tail[0] += 1
                        tail[1] += record_bytes[layer]
        if not 0 < len(hits) <= min(EXPERTS, int(c) * int(width) * SPEED["ROUTES"]):
            raise RuntimeError("invalid per-layer distinct demand")
        routed.append(list(hits.values()))
    if tail != [int(misses), int(miss_bytes)]:
        raise RuntimeError("tail ledger disagrees with execution and ownership")
    return {
        "c": int(c),
        "k": int(width) - 1,
        "forward_gpu_ms": float(forward),
        "hot_wait_ms": float(hot_wait) / 1000,
        "cold_wait_ms": float(cold_wait) / 1000,
        "misses": tail[0],
        "miss_bytes": tail[1],
        "miss_mb": tail[1] / 1e6,
        "durable_distinct": durable,
        "executed_distinct": executed,
        "mirror_distinct": sum(owner != side for layer in routed for _, owner, side in layer),
        "layer_distinct": list(map(len, routed)),
        "routes_by_layer": routed,
    }


def expected_split(owners, counts, columns):
    """Independent-column distinct hits on the observed durable map, not dispatched mirror jobs."""
    hits = dict.fromkeys(DEVICES, 0.0)
    for layer in range(LAYERS):
        start = layer * EXPERTS
        prior = counts[start : start + EXPERTS]
        total = sum(prior)
        for owner, count in zip(owners[start : start + EXPERTS], prior, strict=True):
            q = min(1.0, SPEED["ROUTES"] * count / total) if total else SPEED["ROUTES"] / EXPERTS
            hits[owner] += 1 - (1 - q) ** columns
    return hits


def timing_split(record, timing):
    forward = record["forward_gpu_ms"]
    hot, cold = record["hot_wait_ms"], record["cold_wait_ms"]
    draft, settlement, settled = (timing[f] for f in ("draft_ms", "settlement_ms", "replay_ms"))
    wait = hot + cold
    if (
        not all(math.isfinite(value) for value in (forward, hot, cold, draft, settlement, settled))
        or min(hot, cold, draft, settlement) < 0
        or not 0 <= wait <= forward <= settled
        or draft + settlement + forward > settled
        or (record["k"] == 0 and draft != 0)
    ):
        raise RuntimeError("invalid timing or overlapping phases")
    return {
        "draft_host_ms": draft,
        "verify_gpu_excl_helper_wait_ms": forward - wait,
        "helper_join_gpu_ms": wait,
        "settlement_host_ms": settlement,
        "other_host_and_transfer_ms": settled - draft - forward - settlement,
        "settled_program_ms": settled,
    }


def check_analysis():
    # A primary-owned route served by Hot, a mapped primary route and a Cold-owned route.
    def mask(digit):
        return digit + "0" * (EXPERTS // 4 - 1)

    owners = ("PRC" + "P" * (EXPERTS - 3)) * LAYERS
    line = f"1 4 10 2000 1000 {LAYERS} {LAYERS * 100} " + " ".join(
        [mask("2"), mask("1"), mask("4")] * LAYERS
    )
    record = round_record(line, owners, [100] * LAYERS)
    counts = [1, 1, 1, *([0] * (EXPERTS - 3))] * LAYERS
    expected = expected_split(owners, counts, 4)
    split = timing_split(record, {"draft_ms": 2, "settlement_ms": 1, "replay_ms": 14})
    if (
        record["mirror_distinct"] != LAYERS
        or record["layer_distinct"] != [3] * LAYERS
        or record["routes_by_layer"][0] != [[1, 3, 3], [0, 0, 1], [2, 2, 2]]
        or record["durable_distinct"] != {"P": LAYERS, "R": LAYERS, "C": LAYERS}
        or record["executed_distinct"] != {"H": LAYERS, "R": LAYERS, "C": LAYERS}
        or expected != {"P": LAYERS, "H": 0, "C": LAYERS, "R": LAYERS}
        or split["verify_gpu_excl_helper_wait_ms"] != 7
        or split["helper_join_gpu_ms"] != 3
        or split["other_host_and_transfer_ms"] != 1
    ):
        raise RuntimeError("offline attribution fixture failed")


def summarize(work, arm, k, captures):
    speed_summary, _ = SPEED["summarize"](work, captures)
    profile, lookups = SPEED["last_profile"](work)
    log = (work / "server.log").read_text()
    owners, actual_prior, record_bytes = metadata(log)
    priors, kept = SPEED["prior_inputs"]()
    expected_prior = [n for row in priors[arm] for n in row]
    if actual_prior != expected_prior:
        raise RuntimeError(f"{arm}: startup placement did not use its expected compiled prior")
    source_ids = kept[arm]
    traces = SPEED["jsonl"](work / "speculation.jsonl")
    timings = sorted((t for t in traces if t["type"] == "timing"), key=lambda t: t["batch"])
    requests = sorted((r for r in traces if r["type"] == "request"), key=lambda r: r["id"])
    members = defaultdict(list)
    for item in traces:
        if item["type"] == "round":
            members[item["batch"]].append(item)
    lines = (
        line.removeprefix("round-attribution ")
        for line in log.splitlines()
        if line.startswith("round-attribution ")
    )
    ledgers = SPEED["helper_shares"](log, profile["rounds"])
    if len(timings) != profile["rounds"]:
        raise RuntimeError("speculation timings and counted forwards disagree")
    wave_ids = {}
    offset = 1  # The first request is server warmup and is not a measured wave.
    for cell in captures:
        for request in requests[offset : offset + cell[1]]:
            wave_ids[request["id"]] = cell[1]
        offset += cell[1]
    have = defaultdict(list)
    reconstructed = [Counter() for _ in range(LAYERS)]
    tail = Counter()
    with (work / "rounds.jsonl").open("w") as out:
        for ordinal, (line, timing) in enumerate(zip(lines, timings, strict=True), 1):
            round_ = round_record(line, owners, record_bytes)
            batch = timing["batch"]
            rows = members[batch]
            waves = {wave_ids.get(row["id"], 0) for row in rows}
            (wave,) = waves
            c, actual_k = round_["c"], round_["k"]
            if batch != ordinal or (c, actual_k) != (timing["c"], timing["k"]) or actual_k > k:
                raise RuntimeError(f"batch {batch}: mismatched physical decode/verify forward")
            tail.update(misses=round_["misses"], miss_bytes=round_["miss_bytes"])
            for counter, layer in zip(reconstructed, round_["routes_by_layer"], strict=True):
                counter.update(route[0] for route in layer)
            if not (
                wave == c == len(rows)
                and actual_k == k
                and timing["valid"]
                and not timing["graph_preparations"]
                and all(row["extent"] == k and row["full_walk"] for row in rows)
            ):
                continue
            if min(round_["hot_wait_ms"], round_["cold_wait_ms"]) < 0:
                continue  # Both helper stamps must be valid for the joined sample.
            round_.update(batch=batch, **timing_split(round_, timing))
            out.write(json.dumps(round_, allow_nan=False) + "\n")
            have[c].append(
                {name: value for name, value in round_.items() if not name.startswith("routes_")}
            )
    if tail != {name: profile[name] for name in ("misses", "miss_bytes")} or any(
        [counts[i] for i in range(EXPERTS)] != expected
        for counts, expected in zip(reconstructed, lookups, strict=True)
    ):
        raise RuntimeError("per-round routes disagree with the cumulative route profile")
    SPEED["dump"](
        work / "placement.json",
        {
            "owner_codes": list(DEVICES),
            "owners": owners,
            "packed_to_source_id": source_ids,
            "prior": f"{1017 if arm == 'A' else 1214} compiled counts (startup match)",
            "record_bytes_by_layer": record_bytes,
        },
    )
    out = {}
    for _, c, _ in captures:
        rounds = have[c]
        if len(rounds) < MIN_ROUNDS:
            raise RuntimeError(f"{arm} C{c} K{k}: only {len(rounds)} clean matched rounds")
        expected = expected_split(owners, expected_prior, c * (k + 1))
        uniform = expected_split(owners, [1] * len(owners), c * (k + 1))

        def count(samples, key):
            return {side: mean(r[key][side] for r in samples) for side in DEVICES}

        durable = count(rounds, "durable_distinct")
        splits = {
            "prior": expected,
            "uniform": uniform,
            "observed_durable": durable,
            "observed_executed": count(rounds, "executed_distinct"),
        }
        out[f"C{c}K{k}"] = {
            "rounds": len(rounds),
            "prompt_by_seed": speed_summary[f"code-C{c}"]["prompt_by_seed"],
            "wave_issues": speed_summary[f"code-C{c}"]["issues"],
            "expected_durable_distinct_per_round": expected,
            "uniform_durable_distinct_per_round": uniform,
            "observed_durable_distinct_per_round": durable,
            "observed_minus_expected_durable_per_round": {
                side: durable[side] - expected[side] for side in DEVICES
            },
            "observed_executed_distinct_per_round": splits["observed_executed"],
            "distinct_route_shares": {
                name: {side: value / sum(split.values()) for side, value in split.items()}
                for name, split in splits.items()
            },
            "mean_layer_distinct": list(
                map(mean, zip(*(r["layer_distinct"] for r in rounds), strict=True))
            ),
            "means": {
                key: mean(r[key] for r in rounds)
                for key in rounds[0]
                if key.endswith("_ms") or key in ("misses", "miss_mb", "mirror_distinct")
            },
        }
    SPEED["dump"](
        work / "summary.json", {"cells": out, "profile": profile, "helper_ledger": ledgers}
    )


def stage(directory, arm, k, stop_by):
    locks = SPEED["inherited_locks"]()
    SPEED["check_ram"]()
    SPEED["shared"]()["check_port"](PORT)
    directory.mkdir()
    model = f"deepseek-attribution-{uuid.uuid4().hex}"
    argv = server_args(arm, k, directory, model)
    SPEED["dump"](directory / "argv.json", argv)
    with (directory / "server.log").open("xb") as log:
        server = subprocess.Popen(
            ["nice", "-n", "-10", *argv],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=stage_env(k),
            pass_fds=locks,
        )
    captures = {}
    with SPEED["closing_pidfd"](server.pid) as pidfd:
        try:
            watch = select.poll()
            watch.register(pidfd, select.POLLIN)
            SPEED["ready"](watch, model, seconds=min(120, stop_by - time.monotonic()))
            log = (directory / "server.log").read_text()
            owners, counts, _ = metadata(log)
            priors, _ = SPEED["prior_inputs"]()
            if counts != [n for row in priors[arm] for n in row] or set("PHC") - set(owners):
                raise RuntimeError(f"{arm}: wrong prior or missing durable GPU owners at startup")
            if log.count("deepseek expert owner map=served-ranked-mirrors ") != 1:
                raise RuntimeError("wrong pair placement mode")
            print(
                f"{arm} K{k}: startup selected {'1017 served' if arm == 'A' else '1214 calibrated'} prior",
                flush=True,
            )
            for c in CELLS[k]:
                cell = ("code", c, BUDGETS[c])
                captures[cell] = SPEED["wave"](cell, model)
                SPEED["dump"](
                    directory / "cells.json",
                    {SPEED["key"](key): data for key, data in captures.items()},
                )
        finally:
            with suppress(ProcessLookupError):
                signal.pidfd_send_signal(pidfd, signal.SIGTERM)
            status = server.wait(timeout=12)  # The supervisor drains the whole group on failure.
    if status != 0:
        raise RuntimeError(f"server exited {status}: {directory / 'server.log'}")
    summarize(directory, arm, k, captures)


def compare(directory):
    output = {}
    for k, shapes in CELLS.items():
        a, b = (SPEED["read_json"](directory / f"{arm}-K{k}/summary.json")["cells"] for arm in "AB")
        for c in shapes:
            key = f"C{c}K{k}"
            left, right = a[key], b[key]
            if left["prompt_by_seed"] != right["prompt_by_seed"]:
                raise RuntimeError(f"{key}: prompt lengths differ")
            delta = {field: right["means"][field] - value for field, value in left["means"].items()}
            output[key] = {"A": left, "B": right, "B_minus_A": delta}
            print(
                f"{key}: {left['rounds']}/{right['rounds']} rounds, B-A {delta['settled_program_ms']:+.3f} ms",
                flush=True,
            )
    SPEED["dump"](directory / "comparison.json", output)


def supervise(deadline, control):
    locks, common = SPEED["inherited_locks"](), SPEED["shared"]()
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0):  # Linux PR_SET_CHILD_SUBREAPER.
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
    print(f"Private logs: {directory}", flush=True)
    for i, k in enumerate(CELLS):
        for arm in "AB" if i % 2 == 0 else "BA":
            end = min(deadline, time.monotonic() + STAGE_SECONDS)
            stop_by = end - CLEANUP_SECONDS

            def check(stop, label):
                if interrupted or watch.poll(0):
                    raise InterruptedError("GPU window interrupted or launcher disconnected")
                if time.monotonic() >= stop:
                    raise TimeoutError(f"{label}: stage deadline exceeded")

            label = f"{arm} K{k}"
            check(stop_by, label)
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    str(RUNNER),
                    "--stage",
                    str(directory / f"{arm}-K{k}"),
                    arm,
                    str(k),
                    str(stop_by),
                ],
                env=stage_env(k),
                pass_fds=locks,
                start_new_session=True,
            )
            try:
                while common["exited"](child) is None:
                    check(stop_by, label)
                    watch.poll(100)
                check(stop_by, label)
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
            if overdue or adopted or child.returncode:
                raise RuntimeError(f"{arm} K{k}: stage or cleanup failed; see {directory}")
    if interrupted or watch.poll(0) or time.monotonic() >= deadline:
        raise RuntimeError("GPU window ended before comparison")
    compare(directory)


def launch(live):
    deadline = time.monotonic() + TOTAL_SECONDS
    runner = ["python3", "-I", str(RUNNER)]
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
    preflight = SPEED["shared"]()["host_preflight"]
    return locked_exec(
        [*runner, "--supervise", str(deadline)],
        container_here=RUNNER.parents[2] / "out/tmp-placement-ab",
        attach_stdin=True,
        preflight=lambda fds: preflight(deadline, fds),
        deadline=deadline,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run", action="store_true", help="offline artifact, build and analysis preflight"
    )
    mode.add_argument(
        "--run", action="store_true", help="operator-approved exclusive GPU window only"
    )
    mode.add_argument("--check-inputs", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--supervise", type=float, help=argparse.SUPPRESS)
    mode.add_argument("--stage", nargs=4, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.check_inputs:
        check_inputs()
    elif args.supervise is not None:
        with socket.socket(fileno=int(os.environ.pop("NINFER_LOCK_WATCH_FD"))) as control:
            supervise(args.supervise, control)
    elif args.stage:
        directory, arm, k, stop_by = args.stage
        stage(Path(directory), arm, int(k), float(stop_by))
    else:
        return launch(args.run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
