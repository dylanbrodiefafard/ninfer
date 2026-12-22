#!/usr/bin/env python3
"""R9700-only qualification of the MXB3 expert kernels: correctness, then speed against IQ2_XS.

    out/tmp-vw/mxb3_hip_qual.py --results DIR [--card 0000:03:00.0|0000:16:00.0] [--plan]

Each step runs the Op test or bench of the build volume in its own container, which sees one R9700
render node and no NVIDIA GPU, under the shared R9700 lock. A step that passed is not repeated: start
the same command again to continue after an interruption. A changed binary invalidates its steps. GPU
time over all runs is limited to 15 minutes, excluding lock waits. A step does not start while
out/tmp-prod/TIMED-RUN exists, while the card holds another process's memory, or with less than 30 GB
of host memory available.

Exit 0: every correctness step passed (read the speed table for the rest). Exit 1: a step failed.
Exit 75: not finished, start again.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

MAIN_CHECKOUT = Path("/ssdpool2nvme/local_llm/ninfer-dylan")
TIMED_RUN = MAIN_CHECKOUT / "out/tmp-prod/TIMED-RUN"
GPU_LOCK = Path("/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock")
IMAGE = "local/ninfer-builder:dual-gpu"
BUILD_VOLUME = "ninfer-dylan-varwidth-build"
BUILD_DIR = "/build/deepseek-1214-iq3-hip"
TEST = f"{BUILD_DIR}/tests/ninfer_iq_clamped_experts_helper_test"
BENCH = f"{BUILD_DIR}/bench/ninfer_iq_clamped_experts_helper_bench"

CARDS = ("0000:03:00.0", "0000:16:00.0")  # the R9700s; never the integrated GPU at 7f:00.0
R9700_DEVICE_ID = "0x7551"
GPU_BUDGET_SECONDS = 900
CONTAINER_MEMORY = "18g"
MIN_AVAILABLE_GB = 30
MAX_IDLE_VRAM_BYTES = 1 << 30
UNFINISHED = 75

BASELINE = "iq2_xs/iq2_xs"
CANDIDATE = "mxb3/mxb3"
# Encoded bytes per weight, MXB3 against IQ2_XS: the time ratio of two memory-bound kernels.
BYTE_RATIO = 105 / 74
SPEED_MARGIN = 1.05
ABBA = ",".join((BASELINE, CANDIDATE, CANDIDATE, BASELINE))


@dataclass(frozen=True)
class Step:
    name: str
    command: tuple[str, ...]
    limit_seconds: int

    @property
    def is_speed(self) -> bool:
        return self.command[0] == BENCH


def bench(name: str, mode: str, tokens: tuple[int, ...], limit: int, *extra: str) -> Step:
    extents = [word for t in tokens for word in ("--tokens", str(t))]
    return Step(name, (BENCH, "--pairs", ABBA, "--mode", mode, *extra, *extents), limit)


# Correctness first. The limits stop a hung step; they sum to the budget.
STEPS = (
    Step("lanes", (TEST, "--mxb3", "lanes"), 30),
    Step("mixed", (TEST, "--mxb3", "mixed"), 150),
    Step("pairs", (TEST, "--mxb3", "pairs"), 330),
    bench("speed-uniform", "uniform", (1, 2, 3, 4, 6, 8, 16, 32, 64), 150),
    bench("speed-routed", "routed", (1, 4, 8, 12, 16, 48), 120, "--owned", "40"),
    bench("speed-prefill", "routed", (1024, 4096), 120, "--owned", "40"),
)

_PAIR = re.compile(r"^(\w+)/(\w+): record \d+ bytes, mode (\w+)")
_CELL = re.compile(r"^\s+T=(\d+)\s+call\s+[\d.]+ us\s+[\d.]+%\s+chained\s+([\d.]+) us\s+([\d.]+)%")


def parse_speed(log: str) -> dict[tuple[str, int], dict[str, list[tuple[float, float]]]]:
    """(mode, T) -> pair -> [(chained microseconds, percent of 640 GB/s)], one per leg."""
    cells: dict[tuple[str, int], dict[str, list[tuple[float, float]]]] = {}
    pair = mode = ""
    for line in log.splitlines():
        if match := _PAIR.match(line):
            pair, mode = f"{match[1]}/{match[2]}".lower(), match[3]
        elif match := _CELL.match(line):
            legs = cells.setdefault((mode, int(match[1])), {})
            legs.setdefault(pair, []).append((float(match[2]), float(match[3])))
    return cells


def speed_table(logs: list[str]) -> str:
    """Means of both legs, their spread, and the time ratio beside the byte ratio."""
    header = f"{'mode':8} {'T':>5} {'IQ2_XS us':>10} {'MXB3 us':>10} {'ratio':>6} "
    header += f"{'IQ2_XS %':>9} {'MXB3 %':>7} {'leg spread':>10}"
    lines = [header]
    slow = []
    for log in logs:
        for (mode, tokens), legs in parse_speed(log).items():
            base, candidate = legs.get(BASELINE, []), legs.get(CANDIDATE, [])
            if len(base) != 2 or len(candidate) != 2:
                raise ValueError(f"{mode} T={tokens}: expected two legs of each codec")
            base_us, candidate_us = (statistics.fmean(us for us, _ in x) for x in (base, candidate))
            base_pct, candidate_pct = (statistics.fmean(p for _, p in x) for x in (base, candidate))
            spread = max(abs(x[0][0] - x[1][0]) / min(x[0][0], x[1][0]) for x in (base, candidate))
            ratio = candidate_us / base_us
            lines.append(
                f"{mode:8} {tokens:5} {base_us:10.2f} {candidate_us:10.2f} {ratio:6.3f} "
                f"{base_pct:9.1f} {candidate_pct:7.1f} {spread:10.1%}"
            )
            if ratio > BYTE_RATIO * SPEED_MARGIN:
                slow.append(f"{mode} T={tokens} ({ratio:.3f})")
    bound = f"{BYTE_RATIO:.3f} (byte ratio) + {SPEED_MARGIN - 1:.0%}"
    lines.append(f"slower than {bound}: {', '.join(slow) if slow else 'none'}")
    return "\n".join(lines)


def available_gb() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) >> 20
    raise RuntimeError("/proc/meminfo has no MemAvailable")


def render_node(card: str) -> Path:
    device = Path("/sys/bus/pci/devices") / card
    if card not in CARDS or (device / "device").read_text().strip() != R9700_DEVICE_ID:
        raise RuntimeError(f"{card} is not one of the R9700s")
    (node,) = (device / "drm").glob("renderD*")
    return Path("/dev/dri") / node.name


def blocker(card: str) -> str | None:
    """Why a step cannot start now; called with the lock held."""
    if TIMED_RUN.exists():
        return f"{TIMED_RUN} exists"
    if (gb := available_gb()) < MIN_AVAILABLE_GB:
        return f"only {gb} GB of host memory available"
    used = int((Path("/sys/bus/pci/devices") / card / "mem_info_vram_used").read_text())
    if used > MAX_IDLE_VRAM_BYTES:
        return f"{card} is in use ({used / 1e9:.1f} GB of device memory)"
    return None


def container(name: str, node: Path | None, command: list[str]) -> list[str]:
    devices: list[str] = []
    if node is not None:
        kfd = Path("/dev/kfd")
        for device in (kfd, node):
            devices += ["--device", str(device), "--group-add", str(device.stat().st_gid)]
    return [
        *("docker", "run", "--rm", "--pull=never", "--init", "--name", name, "--runtime=runc"),
        *("--network", "none", "--memory", CONTAINER_MEMORY, "--memory-swap", CONTAINER_MEMORY),
        *("--user", f"{os.getuid()}:{os.getgid()}", "--env", "HOME=/tmp"),
        *("--security-opt", "seccomp=unconfined", "--cap-add", "SYS_NICE"),
        *("--ulimit", "memlock=-1", "--ulimit", "nice=30", *devices),
        *("--mount", f"type=volume,src={BUILD_VOLUME},dst=/build,readonly"),
        *("--entrypoint", "nice", IMAGE, "-n", "-5", *command),
    ]


def binary_digests() -> dict[str, str]:
    command = container(f"mxb3-hip-digest-{os.getpid()}", None, ["sha256sum", TEST, BENCH])
    output = subprocess.run(command, check=True, capture_output=True, text=True).stdout
    return {path: digest for digest, path in (line.split() for line in output.splitlines())}


def run_step(step: Step, node: Path, log: Path, limit: float) -> tuple[int | None, float]:
    """The step's exit status (None at the limit) and seconds."""
    name = f"mxb3-hip-{step.name}-{os.getpid()}"
    start = time.monotonic()
    with log.open("w") as out:
        child = subprocess.Popen(
            container(name, node, list(step.command)), stdout=out, stderr=subprocess.STDOUT
        )
        try:
            status = child.wait(timeout=limit)
        except BaseException as error:
            # Stop the container before the lock is released, on a limit and on an interrupt.
            subprocess.run(
                ["docker", "stop", "--time", "10", name], capture_output=True, check=False
            )
            child.wait()
            if not isinstance(error, subprocess.TimeoutExpired):
                raise
            status = None
    return status, time.monotonic() - start


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--card", choices=CARDS, default=CARDS[0])
    parser.add_argument("--plan", action="store_true", help="print the steps and stop")
    args = parser.parse_args()
    if args.plan:
        for step in STEPS:
            print(f"{step.name:14} limit {step.limit_seconds:4} s  {' '.join(step.command)}")
        return 0

    args.results.mkdir(parents=True, exist_ok=True)
    state_path = args.results / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    passed: dict[str, str] = state.setdefault("passed", {})  # step -> its binary's digest
    state.setdefault("gpu_seconds", 0.0)
    if state.setdefault("card", args.card) != args.card:
        raise RuntimeError(f"{args.results} holds results of {state['card']}")

    node = render_node(args.card)
    digests = binary_digests()
    for step in STEPS:
        digest = digests[step.command[0]]
        if passed.get(step.name) == digest:
            print(f"{step.name}: already passed")
            continue
        remaining = GPU_BUDGET_SECONDS - state["gpu_seconds"]
        if remaining <= 0:
            print(f"{step.name}: the GPU budget of {GPU_BUDGET_SECONDS} s is spent")
            return 1
        with GPU_LOCK.open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if reason := blocker(args.card):
                print(f"{step.name}: not started, {reason}")
                return UNFINISHED
            log = args.results / f"{step.name}.log"
            status, seconds = None, 0.0
            start = time.monotonic()
            try:
                status, seconds = run_step(step, node, log, min(step.limit_seconds, remaining))
            finally:
                state["gpu_seconds"] += seconds or time.monotonic() - start
                if status == 0:
                    passed[step.name] = digest
                state_path.write_text(json.dumps(state, indent=2) + "\n")
        outcome = "passed" if status == 0 else "hit its limit" if status is None else "FAILED"
        print(f"{step.name}: {outcome} after {seconds:.0f} s ({log})", flush=True)
        if status != 0:
            # The Op test exits 77 without a usable device, which is a failure here.
            return 1

    logs = [(args.results / f"{s.name}.log").read_text() for s in STEPS if s.is_speed]
    table = speed_table(logs)
    (args.results / "speed.txt").write_text(table + "\n")
    print(table)
    print(f"correctness passed; {state['gpu_seconds']:.0f} s of GPU time")
    return 0


if __name__ == "__main__":
    sys.exit(main())
