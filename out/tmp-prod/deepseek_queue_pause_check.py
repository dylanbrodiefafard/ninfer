#!/usr/bin/env python3
"""Check what pauses the R9700s, and the mailbox in pinned anonymous memory, with production stopped.

  probe         runs a to d on the R9700s, about 5 minutes: the kernel reclaims the probe's own
                memory once a second
                  a  today's mailbox memory          must pause the cards
                  b  the new mailbox memory          must not
                  c  ROCr's own memory               must pause the cards
                  d  the same with both variables    must not
  compact       run e on the R9700s, about 4 minutes, with both locks: real compaction, first with today's memory as
                the control, then with the new memory and both variables. It loads the WHOLE host
  mailbox       the mailbox test on both R9700s with the 5090, about 15 minutes
  mailbox-rocr  the same with both variables

The variables are HSA_USE_SVM=0 and HSA_USERPTR_FOR_PAGED_MEM=0. Without --execute this prints the
commands. It takes the GPU locks itself, refuses to start beside production, a timed run or any
program on the cards it uses, and looks again before each run. Results: ROOT/<part>.json.
"""

import argparse
import contextlib
import fcntl
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import deepseek_codec_gate as codec
import deepseek_main_gate as gate

ROOT = gate.CHECKOUT / "out/tmp-prod/deepseek-queue-pause-check"
BUILD = Path("/build/deepseek-1214-anon-mailbox")
MAILBOX_TEST = BUILD / "tests/ninfer_expert_mailbox_test"
SOURCE = Path(__file__).with_name("kfd_evict_probe.cpp")
ROCM = "/opt/rocm/core-10.0"
NAME = "ninfer-queue-pause-check"
KFD = Path("/sys/class/kfd/kfd/proc")
CARDS = {
    "ROCR_VISIBLE_DEVICES": ",".join(codec.HELPER_UUIDS),
    "HIP_VISIBLE_DEVICES": "0,1",
}
ROCR = {"HSA_USE_SVM": "0", "HSA_USERPTR_FOR_PAGED_MEM": "0"}
# Name: what it stands for, the probe's arguments, the variables, whether the cards must pause.
RECLAIM = {
    "a": ("today's mailbox memory", ("shmem", "buffer", "buffer", "30"), {}, True),
    "b": ("new mailbox memory", ("anon", "buffer", "buffer", "30"), {}, False),
    "c": ("ROCr's own memory", ("gtt", "none", "rocr", "30"), {}, True),
    "d": ("ROCr's own memory, variables set", ("gtt", "none", "rocr", "30"), ROCR, False),
}
# The load needs about 30 s to fill its memory before it compacts.
COMPACT = {
    "e-control": ("today's memory", ("shmem", "buffer", "none", "90"), {}, True),
    "e": ("new mailbox memory, variables set", ("anon", "buffer", "none", "90"), ROCR, False),
}
LOAD = ("compact", "30", "85", "35")
LOAD_FREE_GIB = 60
# Pages moved or refused during a run of `compact`, below which it proves nothing.
MOVED_PAGES = 50_000
# Exposed memory pauses both cards at each of the 30 reclaims, so fewer pauses beside pages that the
# host moved by itself say nothing about the memory under test.
FEW_PAUSES = 10
# The mailbox test's options and the limit of each run in seconds.
MAILBOX_CASES = {
    "reclaim": (("reclaim",), 60),
    "word-atomicity": (("word-atomicity",), 300),
    "iq-mapped": (("iq-mapped",), 120),
    "iq-mapped-failures": (("iq-mapped-failures",), 120),
    "suite": ((), 300),
    "async-error": (("async-error",), 90),
    "prefill-cuda-fault": (("prefill-cuda-fault",), 90),
}
PARTS = {"probe": (1,), "compact": (0, 1), "mailbox": (0, 1), "mailbox-rocr": (0, 1)}


def available_gib():
    text = Path("/proc/meminfo").read_text()
    return int(re.search(r"MemAvailable:\s+(\d+)", text)[1]) >> 20


def refuse_company(part):
    """Raise if production, a timed run or another program is there."""
    gate.check_production()
    if codec.TIMED_RUN.exists():
        raise RuntimeError(f"{codec.TIMED_RUN} exists: a timed run is going on")
    if users := sorted(path.name for path in KFD.iterdir()):
        raise RuntimeError(f"processes on the R9700s: {', '.join(users)}")
    if 0 in PARTS[part]:
        query = ("--query-compute-apps=pid", "--format=csv,noheader")
        if users := gate.run("nvidia-smi", f"--id={gate.GPU}", *query):
            raise RuntimeError(f"processes on the 5090: {' '.join(users.split())}")
    if (free := available_gib()) < (LOAD_FREE_GIB if part == "compact" else 30):
        raise RuntimeError(f"only {free} GiB of memory available")


def wait_alone(part):
    """Give the previous run's process up to 20 s to leave the cards."""
    deadline = time.monotonic() + 20
    while True:
        try:
            return refuse_company(part)
        except RuntimeError:
            if time.monotonic() > deadline:
                raise
        time.sleep(1)


@contextlib.contextmanager
def held_locks(part):
    """Hold the locks of the part's cards, in the order that every gate takes them."""
    with contextlib.ExitStack() as stack:
        for index in PARTS[part]:
            stream = stack.enter_context(gate.LOCKS[index].open("rb"))
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f"{gate.LOCKS[index]} is held by another run") from None
        yield


def probe_binary():
    """The probe built from this very source; it takes a few seconds once."""
    binary = ROOT / f"probe-{gate.digest(SOURCE)[:12]}"
    if not binary.exists():
        building = binary.with_suffix(".building")
        subprocess.run(
            [
                *("flock", "/tmp/ninfer-build.lock", "taskset", "-c", "8-15,24-31"),
                *("chrt", "-i", "0", "g++", "-O2", "-std=c++20", "-D__HIP_PLATFORM_AMD__"),
                *(f"-I{ROCM}/include", SOURCE, f"-L{ROCM}/lib", "-lamdhip64", "-lhiprtc"),
                *(f"-Wl,-rpath,{ROCM}/lib", "-o", building),
            ],
            check=True,
        )
        building.rename(binary)
    return binary


@contextlib.contextmanager
def program(argv, log, env):
    """Run a program of this check; whatever happens, it has ended when the block ends."""
    with log.open("w") as stream:
        process = subprocess.Popen(
            [str(word) for word in argv], stdout=stream, stderr=subprocess.STDOUT, env=env
        )
        try:
            yield process
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=30)


def probe_values(text):
    """The numbers of one probe run; None if it printed no result."""
    if "RESULT " not in text:
        return None

    def number(pattern):
        found = re.search(pattern, text)
        return float(found[1]) if found else None

    pauses = re.search(r"pauses: SVM (\d+) USERPTR (\d+) TTM (\d+)", text)
    return {
        "pauses": dict(zip(("svm", "userptr", "ttm"), map(int, pauses.groups()), strict=True)),
        "evicted_ms": sum(map(int, re.findall(r"evicted_ms \+(\d+)", text))),
        "worst_round_ms": number(r"worst_ms=([\d.]+)"),
        "rocr_mib": number(r"ROCR ranges=\d+ MiB=(\d+)"),
        "nothing_to_reclaim": "NOTE nothing to reclaim" in text,
        "host": {key: int(n) for key, n in re.findall(r"host (\w+) \+(-?\d+)", text)},
    }


def judge(values, must_pause, reclaim):
    """`as expected`, `not as expected`, `unclear` or, without a result, `no result`.

    Under reclaim a control must pause at nearly every reclaim, and a few pauses beside pages that the
    host moved by itself say nothing. Under compaction every pause is a result: our load moves the pages.
    """
    if values is None:
        return "no result"
    count = sum(values["pauses"].values())
    paused = count > 0 or values["evicted_ms"] > 0
    if must_pause:
        return "as expected" if count >= (FEW_PAUSES if reclaim else 1) else "not as expected"
    moved = values["host"].get("pgmigrate_success", 0) + values["host"].get("pgmigrate_fail", 0)
    if reclaim and paused and count < FEW_PAUSES and moved > 0:
        return "unclear: the host moved pages itself, run it again"
    return "not as expected" if paused else "as expected"


def run_probe(name, runs, directory, part):
    label, options, variables, must_pause = runs[name]
    wait_alone(part)
    env = os.environ | CARDS | variables
    log = directory / f"{name}.log"
    limit = time.monotonic() + int(options[-1]) + 60
    with contextlib.ExitStack() as stack:
        process = stack.enter_context(program([probe_binary(), "run", *options], log, env))
        loading = part != "compact"
        while process.poll() is None and time.monotonic() < limit:
            if not loading and "READY" in log.read_text():
                loading = True
                stack.enter_context(
                    program([probe_binary(), *LOAD], directory / f"{name}-load.log", os.environ)
                )
            time.sleep(0.5)
    values = probe_values(log.read_text())
    if process.returncode != 0:
        values = None
    row = {
        "run": name,
        "what": label,
        "verdict": judge(values, must_pause, part == "probe"),
        "values": values,
    }
    print(f"{name}  {label}: {describe(row)}", flush=True)
    return row


def describe(row):
    if row["values"] is None:
        return "NO RESULT, see its log"
    values = row["values"]
    return (
        f"{sum(values['pauses'].values())} pauses {values['pauses']}, {values['evicted_ms']} ms, "
        f"slowest round {values['worst_round_ms']} ms, ROCr memory {values['rocr_mib']:.0f} MiB: "
        f"{row['verdict'].upper()}"
    )


def probe(directory):
    rows = {name: run_probe(name, RECLAIM, directory, "probe") for name in RECLAIM}
    good = {name: row["verdict"] == "as expected" for name, row in rows.items()}
    # A quiet run counts only beside a control that the same load did pause.
    summary = {
        "new mailbox memory helps (a and b)": good["a"] and good["b"],
        "the variables help (c and d)": good["c"] and good["d"],
    }
    return list(rows.values()), summary, all(good.values())


def compact(directory):
    rows = []
    for name in COMPACT:
        row = run_probe(name, COMPACT, directory, "compact")
        if row["values"] is not None:
            host = row["values"]["host"]
            moved = host["pgmigrate_success"] + host["pgmigrate_fail"]
            print(f"   pages moved or refused: {moved}", flush=True)
            if moved < MOVED_PAGES and (name != "e" or row["verdict"] == "as expected"):
                row["verdict"] = "not valid: too little compaction"
        rows.append(row)
    passed = all(row["verdict"] == "as expected" for row in rows)
    return rows, {"no pauses under real compaction": passed}, passed


def mailbox_argv(card, options, limit, variables):
    settings = CARDS | variables | {"CUDA_VISIBLE_DEVICES": gate.GPU}
    settings["NINFER_EXPERT_MAILBOX_HELPER_PCI"] = card
    volume = f"type=volume,src={gate.VOLUME},dst={BUILD},volume-subpath={BUILD.name}"
    return [
        *("docker", "run", "--rm", "--init", "--name", NAME, "--network", "none", "--pull=never"),
        *("--cap-add", "SYS_NICE", "--cpuset-cpus", "0-7,16-23", "--ulimit", "core=0:0"),
        *("--ulimit", "memlock=-1:-1", "--device", f"nvidia.com/gpu={gate.GPU}"),
        *("--group-add", "993", "--device", "/dev/kfd"),
        *(word for node in codec.RENDER_NODES for word in ("--device", node)),
        *(word for item in settings.items() for word in ("-e", "=".join(item))),
        *("--mount", f"{volume},volume-nocopy,readonly", "--entrypoint", "timeout"),
        *(codec.TOOL_IMAGE, "--kill-after=20s", str(limit), str(MAILBOX_TEST), *options),
    ]


def stop_container():
    """End the container if one is left: a stopped docker client does not stop it."""
    argv = ["docker", "stop", "--time", "30", NAME]
    subprocess.run(argv, check=False, capture_output=True)


def mailbox(directory, part):
    revision = gate.run("docker", "exec", gate.BUILDER, "cat", str(BUILD / "source-revision"))
    print(f"build: {revision}", flush=True)
    rows = []
    for card in gate.HELPERS:
        for case, (options, limit) in MAILBOX_CASES.items():
            wait_alone(part)
            name = f"{case} {card}"
            log = directory / f"{case}-{card.replace(':', '-')}.log"
            argv = mailbox_argv(card, options, limit, ROCR if part == "mailbox-rocr" else {})
            started = time.monotonic()
            try:
                with program(argv, log, os.environ) as process:
                    code = process.wait(timeout=limit + 60)
            except subprocess.TimeoutExpired:
                code = -1
            finally:
                stop_container()
            verdict = "passed" if code == 0 else f"FAILED, exit code {code}"
            seconds = round(time.monotonic() - started)
            rows.append({"run": name, "verdict": verdict, "seconds": seconds})
            print(f"{name}: {verdict}, {seconds} s", flush=True)
            if code in (-1, 124, 137):
                print("a test hung: the rest is not run", flush=True)
                return rows, {"build": revision}, False
    return rows, {"build": revision}, all(row["verdict"] == "passed" for row in rows)


def execute(part):
    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, stop)
    refuse_company(part)  # Before anything is built.
    ROOT.mkdir(parents=True, exist_ok=True)
    if part in ("probe", "compact"):
        probe_binary()
    with held_locks(part):
        refuse_company(part)
        directory = ROOT / f"{part}-{time.strftime('%m%d-%H%M%S')}"
        directory.mkdir()
        if part == "probe":
            rows, summary, passed = probe(directory)
        elif part == "compact":
            rows, summary, passed = compact(directory)
        else:
            rows, summary, passed = mailbox(directory, part)
    value = {"part": part, "passed": passed, "summary": summary, "runs": rows}
    value["logs"] = str(directory)
    receipt = ROOT / f"{part}.json"
    codec.atomic_json(receipt, value)
    for key, item in summary.items():
        print(f"{key}: { ({True: 'YES', False: 'NO'}.get(item, item)) }")
    print(f"{'PASS' if passed else 'FAIL'}: {receipt}", flush=True)
    return 0 if passed else 1


def preview(part):
    print(f"locks: {', '.join(str(gate.LOCKS[index]) for index in PARTS[part])}")
    if part.startswith("mailbox"):
        variables = ROCR if part == "mailbox-rocr" else {}
        for card in gate.HELPERS:
            for options, limit in MAILBOX_CASES.values():
                print(" ".join(mailbox_argv(card, options, limit, variables)))
        return
    for name, (_, options, variables, _) in (RECLAIM if part == "probe" else COMPACT).items():
        settings = " ".join(f"{key}={value}" for key, value in (CARDS | variables).items())
        print(f"{name}: {settings} probe run {' '.join(options)}")
    if part == "compact":
        print(f"beside each: probe {' '.join(LOAD)}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("part", choices=PARTS)
    parser.add_argument("--execute", action="store_true")
    options = parser.parse_args()
    if options.execute:
        return execute(options.part)
    preview(options.part)
    return 0


if __name__ == "__main__":
    sys.exit(main())
