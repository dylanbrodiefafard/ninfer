#!/usr/bin/env python3
"""GPU tests of one deepseek-1214-next build: the expert helper data check and the R9700 kernels.

  op         RTX 5090: the three join Ops against a scalar classification of injected NaN, infinity
             and implausible values, and unchanged sums
  sanitizer  RTX 5090: the pair join under compute-sanitizer memcheck and racecheck
  disk       RTX 5090: spills dropped at every stage of an abandoned shutdown publish nothing (and
             the other tier tests of direct spills)
  kernels    R9700s: rounding of all 2^32 inputs and damaged inputs on both cards, every format's
             correctness, then outputs and times against today's kernels
  causes     one R9700: what slows single IQ formats in this build's mixed calls: times of today's
             kernels, of today's with the NaN-safe rounding, and of this build's
  decode     all cards: three kinds of damage on each card in decode, verification, prefill and the
             copies of other owners' records; the first round that uses it must fail
  engine     all cards: infinite scales in layer 0 of the hot card; two requests must fail with the
             typed error, and no state may reach the RAM or SSD tier
  failed     all cards: NaN scales on the cold card in a round that also loses the hot card's join
  recheck    all cards: one clean pass over both banks with its times, idle power of the R9700s
             with and without rechecks, two tolerated wrong reads, then one damaged record
  load       all cards: the time that a recheck adds to the round after it, without drafts, at one
             request and at four
  feeder     RTX 5090: every Engram row that a prefill or a decode round uploads, read ahead or not,
             and failed reads, on a small synthetic table
  ahead      all cards: prompts of 1,001 to 20,001 tokens with and without the Engram read-ahead,
             ABBA, and once more with three disk reads that take 40 s: state and logits must be
             identical; prints the prefill times
  replay     all cards: the Engine's tests of interrupted prefills: a short prompt that interrupts a
             long prefill, and cancelled prefills
  tiers      all cards: the Engine's tests of continuations restored from RAM and from the SSD
  full       all cards: the prompts of `ahead` in full prefill mode, once per build: state and logits
             must be identical
  speed      all cards: decode round time against deepseek-1214-c4-v9k, ABBA server visits
  mailbox    all cards: the mailbox's own tests with the ROCr setting that is released, on each R9700:
             the whole suite, reads of the publication word across both links while it is written
             (word-atomicity), reclaim of its pages without a stop of the queues, stalled and failed
             rounds
  mailbox-speed  all cards: decode, prefill and both at once, for the release without the new mailbox,
             with it, and with ROCr's driver memory too; four server visits each, in mirrored order.
             It judges no loss: it prints the changes with 95% intervals. If the servers place the
             experts differently, it says at once by how many records on which card, and goes on

Each part takes only the GPU locks it needs, without waiting for them, and ends early only when its
output stops for the stall time or at about three times its estimate. `speed`, `load`, `ahead` and
`mailbox-speed` hold TIMED-RUN. Running `op`, `sanitizer`, `disk`, `kernels` or `feeder` again skips the steps that passed with the same test
binary.

--adopt runs on the CPU. It takes over a pass of `op`, `sanitizer`, `disk` or `kernels` from the
earlier build, if the part's programs and every compiled object but CHANGED_OBJECTS are
byte-identical. The other parts run on every build.
"""

import argparse
import collections
import filecmp
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import deepseek_balance_gate as balance
import deepseek_codec_gate as codec
import deepseek_main_gate as gate
from deepseek_codec_gate import Limit

BUILD = Path("/build/deepseek-1214-anon-mailbox")
# The same server without the Engram read-ahead: the reference of `ahead`.
AHEAD_BASE = Path("/build/deepseek-1214-recheck-load")
AHEAD_BASE_COMMIT = "18a5eda65ffcc225503062365da4c66fead54f53"
# The build whose own runs passed. --adopt takes them over.
EARLIER_BUILD = Path("/build/deepseek-1214-next")
EARLIER_ROOT = gate.CHECKOUT / "out/tmp-prod/deepseek-1214-next"
BASE = Path("/build/deepseek-1214-c4-v9k")
# The benchmark with the kernels of 2c2f36006, which deepseek-1214-c4-v9k has.
BASE_BENCH = BUILD / "bench-base/today"
BASE_BENCH_SHA256 = "979276bcada3111496daae915084f62fe8d7ee6a3761348b016c5e4932215fbc"
ROOT = codec.HELPER_CHECK
# Any sealed plan of the production pack: it holds the server's arguments, image and file paths.
PLAN = gate.CHECKOUT / "out/tmp-prod/deepseek-1214-c4-v7-gate/plan.json"
HELPER_TEST = "tests/ninfer_deepseek_v4_1_flash_helper_real_test"
PAIR_TEST = "tests/ninfer_iq_pair_mailbox_test"
OP_TESTS = (PAIR_TEST, "tests/ninfer_iq_expert_partition_test", "tests/ninfer_mhc_test")
DISK_TESTS = {
    "tests/ninfer_kv_disk_cache_test": ("--case", "abandon"),
    "tests/ninfer_flash_next_kv_tiers_test": (),
}
SANITIZERS = ("memcheck", "racecheck")
ENGINE_TEST = "tests/ninfer_deepseek_v4_1_flash_engine_real_test"
# The Engine's other replay test runs in deepseek_pack_gate.py's `correct`.
REPLAY_TESTS = {"interrupted": ("--prefill",)}
TIER_TESTS = {"kv-tiers": ("--kv-tiers",)}
FEEDER_TEST = "tests/ninfer_deepseek_v4_1_flash_engram_feeder_test"
PARITY = "src/targets/deepseek_v4_1_flash/ninfer_deepseek_v4_1_flash_parity"
# Token ids of this repository's sources and documentation at 18a5eda65, in ROOT/prompts. The first
# prompt only warms the server up. Every other one reads rows that no earlier one has read.
AHEAD_PROMPTS = {
    "warm-1001": "615dd151b8f5f82076e564cdfd4a909caaba79a82ad3dae35a36755fe8418970",
    "short-3001": "d31e3cc33572f91be166bdfa2bc04d8153cf6b2a29174dd478d0626548bb3ddc",
    "first-14001": "de1776d3ec85a43eab49d37b1f146565ba9d23aebbb7a82d5b67b2838a306157",
    "second-14001": "e7868af475e1528a6e5a6fde9c0718d0ba50800b571bd6582a9a219020015bfb",
    "steps-20001": "1176c1a119481b8268a87f91c7383df067381c2bbf65c92e1f8dd646e378e7e7",
}
AHEAD_WARM_UP = "warm-1001"
# Decode rounds after each prefill whose logits are compared.
AHEAD_LOGITS = 8
# A fifth run holds three row reads for longer than an R9700 waits for a request
# (kExpertPrefillWaitNs, 30 s): the first of each Engram layer, in the warm-up prompt, and the first
# of the chunk that first-14001 reads ahead during its own first one. The library is
# slow_engram_read.c.
SLOW_READ = "bench-base/slow_engram_read.so"
SLOW_READ_SECONDS = 40
# warm-1001 and short-3001 are one chunk each, so this is the second chunk of first-14001.
SLOW_READ_CHUNK = 3
SLOW_READS = (("module 0", 0), ("module 1", 0), ("module 0", SLOW_READ_CHUNK))
KERNEL_BENCH = "bench/ninfer_iq_clamped_experts_helper_bench"
MAILBOX_TEST = "tests/ninfer_expert_mailbox_test"
# Every CTest case of the program that the whole suite does not contain, each a process of its own, since
# some leave a broken CUDA context: the estimate and the cap in minutes.
MAILBOX_TESTS = {
    "suite": Limit(3, 8, 8),
    "word-atomicity": Limit(2, 6, 6),
    "reclaim": Limit(0.2, 2, 2),
    "iq-mapped": Limit(0.5, 3, 3),
    "iq-mapped-failures": Limit(0.5, 2, 2),
    "async-error": Limit(0.2, 2, 2),
    "prefill-cuda-fault": Limit(0.2, 2, 2),
    "late-finish": Limit(0.5, 3, 3),
    "prefill-stall": Limit(0.7, 3, 3),
    "prefill-hip-stall": Limit(0.7, 3, 3),
    "prefill-sparse": Limit(0.3, 3, 3),
    "prefill-blocked-acquire": Limit(0.3, 2, 2),
    "shared-host-alias": Limit(0.2, 2, 2),
}
# The release without the new mailbox: the same sources but for the mailbox and its test.
MAILBOX_BASE = Path("/build/deepseek-1214-release-next")
MAILBOX_BASE_SHA256 = "afef45e220b8397d40b8e2880764a92496f66308649bc7be63b9818905e95307"
# The servers of `mailbox-speed`, and whether ROCr uses driver memory.
MAILBOX_ARMS = {
    "before": (MAILBOX_BASE, False),
    "mailbox": (BUILD, False),
    "mailbox+rocr": (BUILD, True),
}
# Both changes together, each alone. The last one decides whether the ROCr setting is worth its price.
MAILBOX_COMPARISONS = (
    ("mailbox+rocr", "before"),
    ("mailbox", "before"),
    ("mailbox+rocr", "mailbox"),
)
MAILBOX_ORDER = (*MAILBOX_ARMS, *reversed(MAILBOX_ARMS)) * 2
MAILBOX_CELLS = tuple(gate.Cell("code", lanes, 1, 288, 128) for lanes in (1, 4, 8))
# Two-sided 95% quantile of Student's t with the six degrees of freedom of two times four visits.
T95_SIX = 2.447
# The runs of the kernel test: the options and the R9700s, by index.
KERNEL_TESTS = (
    ("damaged", (0, 1)),
    ("mixed", (0, 1)),
    ("vq4b6-downs", (0, 1)),
    ("vq4b7", (0, 1)),
    ("homogeneous", (0,)),
    ("mxb3", (0,)),
    ("mxfp4", (0,)),
    ("vq4b6", (0,)),
    ("narrow", (0,)),
)
# Today's kernels with the NaN-safe rounding and nothing else changed.
ROUNDING_BENCH = Path("/build/deepseek-1214-helper-check") / KERNEL_BENCH
ROUNDING_BENCH_SHA256 = "e6310e6463092d01d76293b57994faecb14d463a289c99496ab37ff05661b9de"
# This build's benchmark: the source commit alone would not reveal a replaced file.
KERNEL_BENCH_SHA256 = "db1e34c50db5ecc6ecabd0be5009739d66a4ec79ca19a5c7f3e4774722aa1d06"
# VQ4B7 alone never takes the combined launch, so it is a control.
CAUSE_FORMATS = ("iq1_m", "iq2_xxs", "iq2_xs", "vq4b6", "vq4b7")
CAUSE_ROUNDS = 4
# The times each kind of call prints.
CAUSE_CELLS = {"mixed": 20, "homogeneous": 20, "iq-together": 44}
KERNEL_FORMATS = ("vq4b6", "iq1_m", "iq2_xxs", "iq2_xs", "mxb3", "mxfp4", "vq4b7")
# Per step. Estimates include the model start of about 1.5 minutes.
LIMITS = {
    "op": Limit(1, 3, 6),
    "sanitizer": Limit(4, 20, 30),
    "disk": Limit(1, 3, 6),
    "feeder": Limit(0.5, 2, 4),
    "ahead": Limit(3, 6, 10),
    # Several Engine starts each; silent between their cases.
    "replay": Limit(12, 10, 30),
    "tiers": Limit(8, 10, 24),
    "full": Limit(3, 6, 10),
    "kernels": Limit(1, 4, 8),
    # Every program: about 5 s.
    "causes": Limit(0.1, 1, 2),
    "decode": Limit(5, 6, 15),
    "failed": Limit(3, 6, 10),
    "engine": Limit(3, 6, 10),
    "recheck": Limit(4, 6, 21),
    # 2,564 rounds and a whole pass of both banks for each of three calls; prints after each.
    "load": Limit(5, 6, 15),
    "speed": Limit(2.5, 3, 8),
    # The start, three widths of decode, two long prompts, then four lanes beside prefills.
    "mailbox-speed": Limit(3.5, 4, 10),
}
PRIMARY_ONLY = ("op", "sanitizer", "disk", "feeder")
HELPERS_ONLY = ("kernels", "causes")
TIMED = ("speed", "load", "ahead", "mailbox-speed")
MODES = {
    "decode": "--program-partial-fault",
    "failed": "--failed-round-fault",
    "engine": "--engine-partial-fault",
    "recheck": "--record-recheck",
    "load": "--recheck-load",
}
# The programs of the parts that --adopt accepts. The others run on every build.
ADOPTED_PROGRAMS = {
    "op": OP_TESTS,
    "sanitizer": (PAIR_TEST,),
    "disk": tuple(DISK_TESTS),
    "kernels": (codec.HIP_TEST, KERNEL_BENCH, "bench-base/today"),
}
# The objects that differ between the earlier build and this one, each with the change behind it. All
# are host code: no object with a kernel (.nv_fatbin or .hip_fatbin) differs.
ENGINE = "src/CMakeFiles/ninfer_engine.dir"
DEEPSEEK = "src/targets/deepseek_v4_1_flash/CMakeFiles/ninfer_deepseek_v4_1_flash"
FLASH_NEXT = "src/targets/qwen3_8_flash_next/CMakeFiles/ninfer_qwen3_8_flash_next"
CHANGED_OBJECTS = (
    # Backs the mailbox with pinned anonymous memory.
    "src/CMakeFiles/ninfer_core.dir/core/expert_mailbox.cpp.o",
    # The recheck between decode rounds and how a fault ends the Engine (concurrent_executor.h), the
    # counts file and the prefill step in EngineOptions.
    f"{ENGINE}/runtime/engine/engine.cpp.o",
    # Take the counts file and the prefill step for DeepSeek and refuse them for every other target.
    f"{ENGINE}/targets/registry.cpp.o",
    f"{ENGINE}/targets/qwen3_8_flash_next/impl/package.cpp.o",
    # Passes the counts file on and checks the prefill step.
    f"{ENGINE}/targets/deepseek_v4_1_flash/impl/package.cpp.o",
    # Ends a prompt's first prefill part at its last message, counts and delays prefill steps by
    # their size, passes the recheck on.
    f"{ENGINE}/targets/deepseek_v4_1_flash/impl/engine/engine_program.cpp.o",
    # Include the changed ninfer/types.h or program.h; their own sources are unchanged.
    f"{ENGINE}/targets/qwen3_8_flash_next/impl/engine/engine_program.cpp.o",
    f"{ENGINE}/targets/deepseek_v4_1_flash/impl/engine/continuation_image.cpp.o",
    # Finds the end of the last message in a prompt.
    f"{ENGINE}/targets/deepseek_v4_1_flash/impl/frontend/frontend.cpp.o",
    f"{DEEPSEEK}_frontend.dir/impl/frontend/tokenizer.cpp.o",
    # The counts and prefill-step options, and a start that fails when the warmup stopped the Engine
    # (generation_service); the others include the changed headers.
    *(
        f"src/CMakeFiles/ninfer_serve.dir/serve/{name}.cpp.o"
        for name in (
            "generation_service",
            "http_server",
            "metrics",
            "request_log",
            "responses_http",
            "serve_options",
            "translate",
        )
    ),
    # Reads and checks the counts file and places the experts by it.
    f"{DEEPSEEK}.dir/impl/load/model.cpp.o",
    # Reads the Engram rows of the next prefill chunk ahead.
    f"{DEEPSEEK}.dir/impl/runtime/engram_feeder.cpp.o",
    # Waits on the host for those rows before it launches the layer that needs them, and commits a
    # prefill's pending pairs once, no longer again for a checkpoint. No launch is new.
    f"{DEEPSEEK}.dir/impl/runtime/forward.cpp.o",
    # Limits a step to the prefill step, splits a prefill at the last message and hands the next chunk to the feeder.
    f"{DEEPSEEK}.dir/impl/runtime/program.cpp.o",
    # No longer keeps views of the checkpoint's and the staged pending pairs.
    f"{DEEPSEEK}.dir/impl/runtime/state.cpp.o",
    # The parity programs: p5 takes a counts file, the others include the changed headers.
    *(
        f"{DEEPSEEK}_{name}.dir/__/__/__/tools/parity/deepseek_v4_1_flash/{name}.cpp.o"
        for name in ("dspark", "p5", "parity")
    ),
    f"{DEEPSEEK}_p5.dir/__/__/__/tools/parity/deepseek_v4_1_flash/resident_records.cpp.o",
    f"{FLASH_NEXT}_parity.dir/__/__/__/tools/parity/qwen3_8_flash_next/parity.cpp.o",
)
ENTRY = codec.ENTRY.replace("deepseek_codec_gate.py --worker", Path(__file__).name)


def argument(config, name):
    argv = config["argv"]
    return argv[argv.index(name) + 1] if name in argv else ""


def part_locks(part):
    """Indices into gate.LOCKS: the 5090's and the R9700s'."""
    if part in PRIMARY_ONLY:
        return (0,)
    return (1,) if part in HELPERS_ONLY else (0, 1)


def rocr_setting(part):
    """The ROCr setting that a pass of the part holds for, or None if it does not depend on it.

    Only runs on all cards have a mailbox. `mailbox-speed` measures both settings.
    """
    return (
        codec.ROCR_DRIVER_MEMORY if len(part_locks(part)) == 2 and part != "mailbox-speed" else None
    )


def container(part):
    return f"ninfer-helper-check-{part}"


def backstop_minutes(part, visits):
    """The caps of all steps of the part, and two minutes for the container and its copies."""
    # The digests of each build count as one step, its four timed runs as another.
    kernels = sum(len(cards) for _, cards in KERNEL_TESTS) + 2
    steps = {
        "op": len(OP_TESTS),
        "sanitizer": len(SANITIZERS),
        "disk": len(DISK_TESTS),
        "kernels": kernels,
        "causes": 2,
        "ahead": len(codec.ARM_ORDER) + 1,
        "replay": len(REPLAY_TESTS),
        "full": 2,
        "mailbox-speed": len(MAILBOX_ORDER),
    }
    if part == "mailbox":
        return len(gate.HELPERS) * sum(limit.cap for limit in MAILBOX_TESTS.values()) + 2
    steps = visits if part == "speed" else steps.get(part, 1)
    return LIMITS[part].cap * steps + 2


def launch_argv(config, part, visits):
    def bind(host, inside, mode=",readonly"):
        return ["--mount", f"type=bind,src={host},dst={inside}{mode}"]

    locks = part_locks(part)
    argv = [
        *("docker", "run", "--rm", "--init", "--name", container(part)),
        *("--network", "none", "--pull=never", "--entrypoint", "/bin/sh", "--cap-add", "SYS_NICE"),
        *("--ulimit", "core=0:0", "--ulimit", "memlock=-1:-1", "--ulimit", "nice=30:30"),
        *("--tmpfs", f"{gate.VERIFIED}:rw,exec,nosuid,mode=0700,size=1g"),
    ]
    if 0 in locks:
        argv += ["--device", f"nvidia.com/gpu={gate.GPU}", "-e", f"CUDA_VISIBLE_DEVICES={gate.GPU}"]
    if 1 in locks:
        argv += ["--group-add", "993", "--device", "/dev/kfd"]
        for node in codec.RENDER_NODES:
            argv += ["--device", node]
        argv += ["-e", f"ROCR_VISIBLE_DEVICES={','.join(codec.HELPER_UUIDS)}"]
        # Without it HIP takes CUDA_VISIBLE_DEVICES as its own filter and finds no R9700.
        argv += ["-e", "HIP_VISIBLE_DEVICES=0,1"]
    if len(locks) == 2:
        argv += bind(config["files"]["artifact"]["path"], config["argv"][1])
        argv += bind(config["files"]["engram"]["path"], config["engram"])
    others = {
        "kernels": (),
        "mailbox": (),
        "causes": (ROUNDING_BENCH.parents[1],),
        "ahead": (AHEAD_BASE,),
        "full": (AHEAD_BASE,),
        "mailbox-speed": (MAILBOX_BASE,),
    }
    for build in (BUILD, *others.get(part, (BASE,))):
        volume = f"type=volume,src={gate.VOLUME},dst={build},volume-subpath={build.name}"
        argv += ["--mount", f"{volume},volume-nocopy,readonly"]
    for lock in locks:
        argv += bind(gate.LOCKS[lock], f"/locks/{lock}")
    argv += [*bind(Path(__file__).resolve().parent, "/gate"), *bind(ROOT, "/ab", "")]
    argv += bind(PLAN, "/plan.json")
    cap = 60 * backstop_minutes(part, visits)
    image = config["image"] if len(locks) == 2 else codec.TOOL_IMAGE
    return [*argv, image, "-ec", ENTRY, "sh", str(round(cap)), part, f"--visits={visits}"]


def receipt(name, binary, argv):
    """Where a step's pass is recorded, and what it is valid for."""
    values = {"sha256": gate.digest(binary), "argv": [str(word) for word in argv]}
    if binary == BUILD / MAILBOX_TEST:
        values["rocr_driver_memory"] = codec.ROCR_DRIVER_MEMORY
    return Path("/ab") / f"step-{name}.json", values


def run_step(directory, limit, name, binary, argv, check=None, **env):
    """Run one step unless it has passed with this binary and command; `check` reads its output."""
    path, values = receipt(name, binary, argv)
    if path.is_file():
        earlier = json.loads(path.read_text())
        if {key: earlier.get(key) for key in values} == values:
            print(f"{name}: passed before, {earlier['run']}", flush=True)
            return
    step = directory / name
    step.mkdir()
    console = codec.command([*codec.LINES, *argv], step, limit, **env)
    if check is not None:
        check(console)
    codec.atomic_json(path, values | {"run": str(step)})
    print(f"{name}: passed", flush=True)


def op(directory, limit, _config, _visits):
    for name in OP_TESTS:
        run_step(directory, limit, Path(name).name, BUILD / name, [BUILD / name])


def sanitizer(directory, limit, _config, _visits):
    for tool in SANITIZERS:
        argv = ["compute-sanitizer", "--tool", tool, "--error-exitcode", "1"]
        test = BUILD / PAIR_TEST
        run_step(directory, limit, tool, test, [*argv, test, "--sanitizer"])


def disk(directory, limit, _config, _visits):
    for name, options in DISK_TESTS.items():
        argv = [BUILD / name, *options]
        # On the results' disk, but outside the run's directory: the tier test takes a scratch path
        # of at most 63 characters, its own 22 included.
        with tempfile.TemporaryDirectory(prefix="t-", dir="/ab") as temporary:
            run_step(directory, limit, Path(name).name, BUILD / name, argv, TMPDIR=temporary)


def kernels(directory, limit, _config, _visits):
    test = BUILD / codec.HIP_TEST
    for mode, cards in KERNEL_TESTS:
        options = [] if mode == "homogeneous" else [f"--{mode}"]
        for card in cards:
            env = {"HIP_VISIBLE_DEVICES": str(card)}
            run_step(
                directory, limit, f"{mode}-{card}", test, [test, *options], codec.op_cases, **env
            )
    compare_kernels(directory, limit)


def bench(directory, limit, arm, pairs, *options):
    directory.mkdir()
    program = BASE_BENCH if arm == "base" else BUILD / KERNEL_BENCH
    argv = [*codec.LINES, program, "--pairs", ",".join(pairs), *options]
    return codec.command(argv, directory, limit, HIP_VISIBLE_DEVICES="0")


def compare_kernels(directory, limit):
    """Require bit-identical outputs of both benchmarks; print the change of every time per call.

    The times are only indicative: CPU work beside this part can disturb them.
    """
    if gate.digest(BASE_BENCH) != BASE_BENCH_SHA256:
        raise RuntimeError(f"{BASE_BENCH} is not the benchmark with today's kernels")

    def tokens(*counts):
        return [word for count in counts for word in ("--tokens", count)]

    pairs = [f"{name}/{name}" for name in KERNEL_FORMATS]
    widths = (1, 2, 3, 4, 5, 6, 7, 8, 13, 16, 17, 48, 96, 129)
    routed = ("--digest", "--mode", "routed", "--owned", 50, *tokens(*widths))
    outputs = len(KERNEL_FORMATS) * len(widths)
    # Calls whose experts have one, two and three codecs, 22 for each number of tokens. Together the
    # lists have every codec but VQ4B7 beside another one.
    several_codecs = {
        "spare": ["vq4b6/iq1_m", "mxb3/mxb3", "vq4b6/iq2_xxs"],
        "downs": ["vq4b6/iq1_m", "mxfp4/mxfp4", "iq2_xxs/iq2_xxs"],
        "small": ["vq4b6/vq4b6", "mxb3/mxb3", "iq2_xs/iq2_xs"],
    }
    several = ("--digest", "--format-cost", *tokens(3, 5, 8, 13, 96))
    for name, count, calls, options in (
        ("digest-homogeneous", outputs, pairs, routed),
        ("digest-mixed", outputs, pairs, (*routed, "--mixed")),
        *(
            (f"digest-several-{name}", 22 * 5, calls, several)
            for name, calls in several_codecs.items()
        ),
    ):
        old, new = (
            bench(directory / f"{name}-{arm}", limit, arm, calls, *options)
            for arm in ("base", "new")
        )
        lines = sum(line.startswith(("  T=", "  digest used=")) for line in old.splitlines())
        if lines != count:
            raise RuntimeError(f"{name}: {lines} outputs of today's kernels instead of {count}")
        if old != new:
            raise RuntimeError(f"{name}: the outputs differ from today's")
        print(f"{name}: equal to today's", flush=True)
    # 20% of the experts owned is about what a card of the server sees: 5 tokens are a round of one
    # request, 13 of four.
    options = ("--mixed", "--mode", "routed", "--owned", 20, *tokens(1, 5, 13, 48))
    times = {}
    for index, arm in enumerate(("base", "new", "new", "base") * 2):
        name = None
        for line in bench(
            directory / f"time-{index}-{arm}", limit, arm, pairs, *options
        ).splitlines():
            if found := re.match(r"(\w+)/\w+: record", line):
                name = found[1]
            elif found := re.search(r"T=(\d+) .*chained\s+([\d.]+) us", line):
                cell = times.setdefault((name, int(found[1])), {"base": [], "new": []})
                cell[arm].append(float(found[2]))
    counts = {len(values) for cell in times.values() for values in cell.values()}
    if len(times) != 4 * len(KERNEL_FORMATS) or counts != {4}:
        raise RuntimeError("the benchmark did not print every time")
    print("times per call, only indicative:")
    for (name, count), cell in times.items():
        old, new = (statistics.mean(cell[arm]) for arm in ("base", "new"))
        spread = {
            arm: round(100 * (max(v) - min(v)) / statistics.mean(v), 1) for arm, v in cell.items()
        }
        print(
            f"{name} {count} tokens: {old:.1f} to {new:.1f} us, {100 * (new / old - 1):+.1f}%, spread % {spread}"
        )


def causes(directory, limit, _config, _visits):
    """Time each program in turns, forwards and backwards; print medians and every round's change."""
    programs = {"today": BASE_BENCH, "rounding": ROUNDING_BENCH, "new": BUILD / KERNEL_BENCH}
    hashes = (BASE_BENCH_SHA256, ROUNDING_BENCH_SHA256, KERNEL_BENCH_SHA256)
    for path, sha in zip(programs.values(), hashes, strict=True):
        if gate.digest(path) != sha:
            raise RuntimeError(f"{path} is another program")
    routed = ["--mode", "routed", "--owned", 20]
    routed += [word for count in (1, 5, 13, 48) for word in ("--tokens", count)]
    routed += ["--pairs", ",".join(f"{name}/{name}" for name in CAUSE_FORMATS)]
    iq = ",".join(f"{name}/{name}" for name in ("iq1_m", "iq2_xxs", "iq2_xs"))
    # The benchmark of `rounding` has no --format-cost.
    calls = {
        "mixed": ([*routed, "--mixed"], tuple(programs)),
        "homogeneous": (routed, tuple(programs)),
        "iq-together": (
            ["--format-cost", "--tokens", 5, "--tokens", 13, "--pairs", iq],
            ("today", "new"),
        ),
    }
    times = {}
    for index in range(CAUSE_ROUNDS):
        for call, (options, names) in calls.items():
            for name in names if index % 2 == 0 else names[::-1]:
                step = directory / f"{call}-{index}-{name}"
                step.mkdir()
                argv = [*codec.LINES, programs[name], *options]
                console = codec.command(argv, step, limit, HIP_VISIBLE_DEVICES="0")
                for cell, value in bench_times(console).items():
                    times.setdefault((call, *cell), {}).setdefault(name, []).append(value)
    printed = collections.Counter(call for call, *_ in times)
    if printed != CAUSE_CELLS:
        raise RuntimeError(f"the benchmark printed {dict(printed)} times, not {CAUSE_CELLS}")
    for cell, values in times.items():
        expected = dict.fromkeys(calls[cell[0]][1], CAUSE_ROUNDS)
        if {name: len(rounds) for name, rounds in values.items()} != expected:
            raise RuntimeError(f"the benchmark did not print every time of {cell}")
        today = values["today"]
        line = f"{' '.join(map(str, cell))}: {statistics.median(today):.1f} us"
        for name in (name for name in programs if name != "today" and name in values):
            changes = [100 * (b / a - 1) for a, b in zip(today, values[name], strict=True)]
            line += f"; {name} {statistics.median(changes):+.1f}% ({', '.join(f'{c:+.1f}' for c in changes)})"
        print(line, flush=True)


def bench_times(console):
    """The chained time per call of every cell of the benchmark, in microseconds."""
    times, group = {}, None
    for line in console.splitlines():
        if found := re.match(r"(\w+)/\w+: record", line):
            group = found[1]
        elif found := re.match(r"(\d+) experts, one token each, (\d+) columns", line):
            group = f"{found[1]} experts, {found[2]} tokens,"
        elif found := re.search(r"T=(\d+) .*chained\s+([\d.]+) us", line):
            times[group, f"{found[1]} tokens"] = float(found[2])
        elif found := re.match(
            r"  (\w+/\S+(?: \([^)]*\))?)\s+([\d.]+)\s+([\d.]+)\s+[\d.]+ MB", line
        ):
            times[group, found[1]] = (float(found[2]) + float(found[3])) / 2
    return times


def model_environment(directory, config):
    temporary = directory / "tmp"
    temporary.mkdir()
    return {
        "NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS": config["argv"][1],
        "NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM": config["engram"],
        "NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI": gate.HELPERS[0],
        "NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI": gate.HELPERS[1],
        "NINFER_DEEPSEEK_V4_1_FLASH_PROFILE": argument(config, "--expert-profile"),
        "NINFER_DEEPSEEK_V4_1_FLASH_PAIR_SPLIT": argument(config, "--expert-pair-split"),
        "NINFER_DEEPSEEK_V4_1_FLASH_PRIMARY_PINS": argument(config, "--expert-primary-pins"),
        "TMPDIR": str(temporary),
    }


def model_test(mode):
    def run(directory, limit, config, _visits):
        env = model_environment(directory, config)
        codec.command([*codec.LINES, BUILD / HELPER_TEST, mode], directory, limit, **env)

    return run


def engine_tests(tests):
    def run(directory, limit, config, _visits):
        env = model_environment(directory, config)
        for name, options in tests.items():
            step = directory / name
            step.mkdir()
            argv = [*codec.LINES, BUILD / ENGINE_TEST, *options, "--prefill-mode", "replay"]
            codec.command(argv, step, limit, **env)
            print(f"{name}: passed", flush=True)

    return run


def feeder(directory, limit, _config, _visits):
    test = BUILD / FEEDER_TEST
    temporary = directory / "tmp"
    temporary.mkdir()
    run_step(directory, limit, "feeder", test, [test], TMPDIR=str(temporary))


def parity_prompts():
    """The prompts' paths, once the two builds are the right ones."""
    prompts = {name: Path("/ab/prompts") / f"{name}.json" for name in AHEAD_PROMPTS}
    if changed := [
        name for name, sha in AHEAD_PROMPTS.items() if gate.digest(prompts[name]) != sha
    ]:
        raise RuntimeError(f"prompts changed: {changed}")
    # Two copies of one tool would agree in everything.
    tools = {
        arm: gate.digest(build / PARITY) for arm, build in (("base", AHEAD_BASE), ("codec", BUILD))
    }
    print(f"parity tools: {tools}", flush=True)
    base_commit = (AHEAD_BASE / "source-revision").read_text().split()[0]
    if tools["base"] == tools["codec"] or base_commit != AHEAD_BASE_COMMIT:
        raise RuntimeError(f"wrong builds: {tools}, base commit {base_commit}")
    return prompts


def parity_run(step, limit, config, arm, mode, prompts, **env):
    """Prefill every prompt with one build; return the step, the tool's summary and its output."""
    step.mkdir()
    argv = [
        (AHEAD_BASE if arm == "base" else BUILD) / PARITY,
        *("--weights", config["argv"][1], "--engram-tier", config["engram"]),
        *("--engram-ram-bytes", int(argument(config, "--ngram-ram-capacity")) << 20),
        *("--expert-profile", argument(config, "--expert-profile")),
        *("--expert-helper-pci", gate.HELPERS[0], "--expert-helper-pci", gate.HELPERS[1]),
        *("--prefill-mode", mode, "--state-taps"),
        *("--tail", AHEAD_LOGITS, "--out", step / "state", *prompts.values()),
    ]
    console = codec.command(argv, step, limit, **env)
    summary = json.loads((step / f"state/summary.step-{mode}.json").read_text())
    return {"step": step, "summary": summary, "console": console}


def require_same_state(runs, prompts):
    """Every run must have written the same bytes of state and logits as the first one."""
    first = runs[0]
    names = sorted(
        path.name for path in (first["step"] / "state").iterdir() if path.name[:8] != "summary."
    )
    if len(names) < 10 * len(prompts):
        raise RuntimeError(f"the parity tool wrote only {len(names)} files")
    for run in runs[1:]:
        if run["summary"]["owner_digest"] != first["summary"]["owner_digest"]:
            raise RuntimeError(f"{run['step'].name} placed the experts differently")
        _, different, missing = filecmp.cmpfiles(
            first["step"] / "state", run["step"] / "state", names, shallow=False
        )
        if different or missing:
            raise RuntimeError(f"{run['step'].name}: different {different}, missing {missing}")
    print(f"{len(names)} files of state and logits are identical in all {len(runs)} runs")


def full(directory, limit, config, _visits):
    prompts = parity_prompts()
    runs = [
        parity_run(directory / arm, limit, config, arm, "full", prompts)
        for arm in ("base", "codec")
    ]
    require_same_state(runs, prompts)


def ahead(directory, limit, config, _visits):
    """Compare every file that the parity tool writes; print the prefill times of each prompt."""
    prompts = parity_prompts()
    mode = argument(config, "--prefill-mode")
    runs = [
        parity_run(directory / f"visit-{index}-{arm}", limit, config, arm, mode, prompts)
        for index, arm in enumerate(codec.ARM_ORDER)
    ]
    slow = {
        "LD_PRELOAD": str(BUILD / SLOW_READ),
        "SLOW_READ_SECONDS": str(SLOW_READ_SECONDS),
        "SLOW_READ_CHUNK": str(SLOW_READ_CHUNK),
    }
    runs.append(parity_run(directory / "slow", limit, config, "slow", mode, prompts, **slow))
    if any(
        f"held a row read of Engram {module} in chunk {chunk} " not in runs[-1]["console"]
        for module, chunk in SLOW_READS
    ):
        raise RuntimeError("the three disk reads were not held")
    require_same_state(runs, prompts)
    slowed = {panel["panel"]: panel["prefill_seconds"] for panel in runs.pop()["summary"]["panels"]}
    warm, long = slowed[AHEAD_WARM_UP], slowed["first-14001"]
    if warm < 2 * SLOW_READ_SECONDS or long < SLOW_READ_SECONDS:
        raise RuntimeError(f"the held reads delayed no prefill: {warm:.1f} s and {long:.1f} s")
    print(f"reads of {SLOW_READ_SECONDS} s: prefills of {warm:.1f} s and {long:.1f} s passed")
    panels = [{panel["panel"]: panel for panel in run["summary"]["panels"]} for run in runs]
    # Without the read-ahead the gathers add to the forwards' time; with it most of them do not.
    for run, arm in zip(panels, codec.ARM_ORDER, strict=True):
        values = run["first-14001"]
        phases = values["prefill_phases_seconds"]
        exposed = values["prefill_seconds"] - phases["encoder"] - phases["tail"]
        share = exposed / phases["host_engram"]
        print(
            f"first-14001 {arm}: {100 * share:.0f}% of the gathers' time lies outside the forwards"
        )
        if (share > 0.5) != (arm == "base"):
            raise RuntimeError("the read-ahead is not where it should be")
    for name in AHEAD_PROMPTS:
        times = {
            arm: [
                1000 * run[name]["prefill_seconds"]
                for run, of in zip(panels, codec.ARM_ORDER, strict=True)
                if of == arm
            ]
            for arm in ("base", "codec")
        }
        base, new = (statistics.mean(times[arm]) for arm in ("base", "codec"))
        gather = statistics.mean(
            1000 * run[name]["prefill_phases_seconds"]["host_engram"] for run in panels
        )
        rounded = {arm: [round(value, 1) for value in values] for arm, values in times.items()}
        note = " (warm-up)" if name == AHEAD_WARM_UP else ""
        print(
            f"{name}{note}: prefill ms without and with {rounded}, change "
            f"{100 * (new / base - 1):+.1f}%, row gathers {gather:.0f} ms"
        )


def speed(directory, limit, config, visits):
    """Whole ABBA blocks; prints the change of the round time and the spread within each build."""
    for arm, build in (("base", BASE), ("codec", BUILD)):
        copy = gate.VERIFIED / f"{arm}-ninfer-serve"
        copy.write_bytes((build / gate.SERVER).read_bytes())
        copy.chmod(0o555)
    order = [codec.ARM_ORDER[i % len(codec.ARM_ORDER)] for i in range(visits)]
    results = []
    for index, arm in enumerate(order):
        step = directory / f"visit-{index}-{arm}"
        step.mkdir()
        results.append(codec.speed_visit(step, limit, config, arm))
        (directory / "visits.json").write_text(json.dumps(results))
    codec.require_same_placement([result["placement"] for result in results])
    for cell in codec.SPEED_CELLS:
        logs = {arm: [] for arm in ("base", "codec")}
        for result in results:
            logs[result["arm"]].append(math.log(result["cells"][cell.name]["round_forward_ms"]))
        change = 100 * math.expm1(statistics.mean(logs["codec"]) - statistics.mean(logs["base"]))
        spread = {arm: round(100 * statistics.stdev(values), 2) for arm, values in logs.items()}
        times = {arm: round(math.exp(statistics.mean(v)), 3) for arm, v in logs.items()}
        print(f"{cell.name}: round ms {times}, change {change:+.2f}%, visit sd % {spread}")


def mailbox(directory, _limit, _config, _visits):
    test = BUILD / MAILBOX_TEST
    for card, pci in enumerate(gate.HELPERS):
        for name, limit in MAILBOX_TESTS.items():
            argv = [test] if name == "suite" else [test, name]
            env = {"NINFER_EXPERT_MAILBOX_HELPER_PCI": pci}
            run_step(directory, limit, f"mailbox-{name}-{card}", test, argv, **env)


def owned_records(console):
    """The records that each card holds, by layer, from the server's start report."""
    line = r"^deepseek expert owner layer=(\d+) primary=(\d+)/\d+B hot=(\d+)/\d+B cold=(\d+)/\d+B"
    found = [tuple(map(int, values)) for values in re.findall(line, console, re.MULTILINE)]
    if not found or [layer for layer, *_ in found] != list(range(len(found))):
        raise RuntimeError("the server log does not name every layer's owners")
    return [counts for _, *counts in found]


def placement_difference(old, new):
    """How one server's expert placement differs from another's, as text, or None."""
    if old["placement"]["digests"] == new["placement"]["digests"]:
        return None
    changes = [
        [b - a for a, b in zip(*counts, strict=True)]
        for counts in zip(old["records"], new["records"], strict=True)
    ]
    moved = sum(max(0, change) for layer in changes for change in layer)
    layers = sum(any(layer) for layer in changes)
    cards = ("5090", "hot R9700", "cold R9700")
    # The report has counts by layer, so records that swapped places within a layer do not show.
    lines = [f"at least {moved} records have another owner, in {layers} layers"]
    for index, card in enumerate(cards):
        count = sum(layer[index] for layer in new["records"])
        change = sum(layer[index] for layer in changes)
        usable = (
            new["placement"]["usable_bytes"][index] - old["placement"]["usable_bytes"][index]
        ) / 2**20
        lines.append(f"{card}: {change:+d} records, now {count}; usable memory {usable:+.1f} MiB")
    kinds = ("owners", "mirrors on the hot R9700", "mirrors on the cold R9700")
    pairs = zip(kinds, old["placement"]["digests"], new["placement"]["digests"], strict=True)
    lines.append("different maps: " + ", ".join(kind for kind, a, b in pairs if a != b))
    return "\n  ".join(lines)


def mailbox_visit(step, limit, config, arm):
    step.mkdir()
    build, driver_memory = MAILBOX_ARMS[arm]
    binary = gate.VERIFIED / f"{build.name}-ninfer-serve"
    with codec.server(step, limit, binary, config, rocr=driver_memory) as started:
        log, ready, owners, deadline = started
        offset, cells = ready, {}
        for cell in MAILBOX_CELLS:
            offset, cells[cell.name] = gate.measure_cell(cell, 0, "main", log, offset, deadline)
        # Last, because these requests are not matched against the speculation log.
        long = balance.long_cell(0, deadline)
    rates = {name: 1000 / value["round_forward_ms"] for name, value in cells.items()}
    rates["prefill"] = long["prefill_tok_s"]
    rates["decode beside prefills"] = long["mixed_decode_tok_s"]
    records = owned_records((step / "console.log").read_text())
    return {
        "arm": arm,
        "placement": owners,
        "records": records,
        "rates": rates,
        "cells": cells,
        "long": long,
    }


def mailbox_changes(visits):
    """The change of every rate between two arms, in percent, with its 95% interval."""
    logs = {
        arm: {
            name: [math.log(visit["rates"][name]) for visit in visits if visit["arm"] == arm]
            for name in visits[0]["rates"]
        }
        for arm in MAILBOX_ARMS
    }
    changes = {}
    for arm, base in MAILBOX_COMPARISONS:
        for name, values in logs[arm].items():
            old = logs[base][name]
            if len(old) != 4 or len(values) != 4:
                raise RuntimeError("every arm needs four visits")
            mean = statistics.mean(values) - statistics.mean(old)
            pooled = (statistics.variance(values) + statistics.variance(old)) / 2
            half = T95_SIX * math.sqrt(pooled / 2)
            changes[f"{arm} against {base}, {name}"] = [
                100 * math.expm1(value) for value in (mean, mean - half, mean + half)
            ]
    return changes


def mailbox_speed(directory, limit, config, _visits):
    """What the new mailbox and ROCr's driver memory cost: the changed allocation may be read more slowly
    by either side."""
    for build in (MAILBOX_BASE, BUILD):
        copy = gate.VERIFIED / f"{build.name}-ninfer-serve"
        copy.write_bytes((build / gate.SERVER).read_bytes())
        copy.chmod(0o555)
        if build == MAILBOX_BASE and gate.digest(copy) != MAILBOX_BASE_SHA256:
            raise RuntimeError(f"{build} is another build")
    visits, differences = [], {}
    for index, arm in enumerate(MAILBOX_ORDER):
        visits.append(mailbox_visit(directory / f"visit-{index}-{arm}", limit, config, arm))
        (directory / "visits.json").write_text(json.dumps(visits))
        # The R9700s' free memory decides the placement, and the ROCr setting may change it. That is known
        # after the third server, and the owner decides with the speed that belongs to it.
        first = next(visit for visit in visits if visit["arm"] == arm)
        if first is not visits[-1]:
            codec.require_same_placement([first["placement"], visits[-1]["placement"]])
        elif text := placement_difference(visits[0], first):
            differences[arm] = text
            print(
                f"OTHER EXPERT PLACEMENT, {arm} against {visits[0]['arm']}:\n  {text}", flush=True
            )
    changes = mailbox_changes(visits)
    codec.atomic_json(
        directory / "changes.json", {"rates_pct": changes, "other_placement": differences}
    )
    print(
        "change of the rates, 95% interval. Of this many intervals, one may well miss zero by chance:"
    )
    for name, (mean, low, high) in changes.items():
        note = "  CLEARLY SLOWER" if high < 0 else ""
        print(f"  {name}: {mean:+.1f}% [{low:+.1f}, {high:+.1f}]{note}")
    for arm, text in differences.items():
        print(f"{arm} placed the experts differently, and its changes include that:\n  {text}")


PARTS = {
    "op": op,
    "sanitizer": sanitizer,
    "disk": disk,
    "kernels": kernels,
    "causes": causes,
    "feeder": feeder,
    "ahead": ahead,
    "replay": engine_tests(REPLAY_TESTS),
    "tiers": engine_tests(TIER_TESTS),
    "full": full,
    **{part: model_test(mode) for part, mode in MODES.items()},
    "speed": speed,
    "mailbox": mailbox,
    "mailbox-speed": mailbox_speed,
}


def worker(part, visits):
    os.umask(0o022)
    # Children keep only this part's locks open.
    gate.FDS = tuple(gate.FDS[lock] for lock in part_locks(part))
    config = json.loads(Path("/plan.json").read_text())
    directory = Path(tempfile.mkdtemp(prefix=f"{part}-", dir="/ab"))
    directory.chmod(0o755)
    # deepseek_codec_gate.py requires some of these receipts. A failed repetition leaves none.
    receipt = Path("/ab") / f"{part}.json"
    receipt.unlink(missing_ok=True)
    binaries = {path: gate.digest(BUILD / path) for path in (gate.SERVER, codec.HIP_TEST)}
    print(f"server: SHA-256 {binaries[gate.SERVER]}", flush=True)
    PARTS[part](directory, LIMITS.get(part), config, visits)
    codec.atomic_json(
        receipt,
        {"binaries": binaries, "rocr_driver_memory": rocr_setting(part), "run": str(directory)},
    )
    print(f"{part}: passed, {ROOT / directory.name}", flush=True)


def builder_digests(build, paths):
    """The SHA-256 of each file, read in the builder, by its path inside the build."""
    argv = ("docker", "exec", "-w", str(build), gate.BUILDER, "sha256sum", *paths)
    return {
        path: sha for sha, path in (line.split(None, 1) for line in gate.run(*argv).splitlines())
    }


def adopt(part):
    """Take over the earlier build's pass of a part.

    Its programs, and every object of the server but CHANGED_OBJECTS, must be byte-identical.
    """
    if any(ROOT.glob(f"{part}*")):
        raise RuntimeError(f"{part} has already run on this build or been taken over")
    earlier = EARLIER_ROOT / f"{part}.json"
    value = json.loads(earlier.read_text())
    tested = (gate.SERVER, codec.HIP_TEST)
    if builder_digests(EARLIER_BUILD, tested) != value["binaries"]:
        raise RuntimeError(f"{earlier} is not of {EARLIER_BUILD} as it is now")
    programs = ADOPTED_PROGRAMS[part]
    changed_objects = [word for path in CHANGED_OBJECTS for word in ("-not", "-path", path)]
    find = ("find", "src", "-name", "*.o", *changed_objects)
    objects = [
        sorted(gate.run("docker", "exec", "-w", str(build), gate.BUILDER, *find).split())
        for build in (EARLIER_BUILD, BUILD)
    ]
    if not objects[0] or objects[0] != objects[1]:
        raise RuntimeError("the two builds have different objects")
    old, new = (
        builder_digests(build, (*programs, *objects[0])) for build in (EARLIER_BUILD, BUILD)
    )
    if changed := [path for path in old if old[path] != new[path]]:
        raise RuntimeError(f"run {part} on this build, it differs in {changed}")
    # The programs must also be those that ran. The benchmarks of `kernels` have no step receipt.
    steps = [json.loads(path.read_text()) for path in EARLIER_ROOT.glob("step-*.json")]
    for path in programs:
        ran = {step["sha256"] for step in steps if str(EARLIER_BUILD / path) in step["argv"]}
        if ran != {old[path]} and not path.startswith("bench"):
            raise RuntimeError(f"{path} of {EARLIER_BUILD} is not the program that passed")
    ROOT.mkdir(mode=0o700, exist_ok=True)
    target = ROOT / f"{part}.json"
    origin = {"build": EARLIER_BUILD.name, "receipt_sha256": gate.digest(earlier)}
    codec.atomic_json(
        target,
        {
            "binaries": builder_digests(BUILD, tested),
            "rocr_driver_memory": rocr_setting(part),
            "run": value["run"],
            "programs": {path: new[path] for path in programs},
            "adopted_from": origin,
        },
    )
    print(f"{part}: taken over from {EARLIER_BUILD.name}, {len(objects[0])} objects identical")


def check_source():
    """Require that the build comes from this worktree's sources; `out` and `plans` reach no program."""
    build = gate.run("docker", "exec", gate.BUILDER, "cat", str(BUILD / "source-revision")).strip()
    build = build.split()[0]
    git = ("git", "-C", str(Path(__file__).resolve().parents[2]))
    changed = gate.run(*git, "diff", "--name-only", build, "--", ".", ":!out", ":!plans").split()
    if changed:
        raise RuntimeError(f"{BUILD} is commit {build}, but these files differ: {changed}")
    print(f"build: commit {build}", flush=True)


def launch(argv, part):
    """Run the part's container; on any interruption stop it before returning."""
    try:
        return subprocess.run(argv, check=False).returncode
    except BaseException:
        # Killing the docker client leaves the container running.
        subprocess.run(
            ["docker", "stop", "--time", "60", container(part)], check=False, capture_output=True
        )
        raise


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("part", choices=PARTS)
    parser.add_argument("--visits", type=int, default=8, help="server visits of speed")
    parser.add_argument("--dry-run", action="store_true", help="print the container command")
    parser.add_argument("--adopt", action="store_true", help="take over the earlier build's pass")
    args = parser.parse_args()
    if args.adopt and args.part not in ADOPTED_PROGRAMS:
        parser.error(f"--adopt takes one of {', '.join(ADOPTED_PROGRAMS)}")
    if args.visits < 4 or args.visits % 4 != 0:
        parser.error("--visits must be a multiple of four")

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, stop)
    if Path("/locks").is_dir():
        worker(args.part, args.visits)
        return 0
    argv = launch_argv(json.loads(PLAN.read_text()), args.part, args.visits)
    if args.dry_run:
        print(json.dumps(argv, indent=1))
        return 0
    check_source()
    if args.adopt:
        adopt(args.part)
        return 0
    ROOT.mkdir(mode=0o700, exist_ok=True)
    with codec.timed_run("served" if args.part in TIMED else args.part):
        # The wait for another run's mark can be long.
        if args.part not in PRIMARY_ONLY:
            gate.check_production()
        gate.check_memory()
        return launch(argv, args.part)


if __name__ == "__main__":
    sys.exit(main())
