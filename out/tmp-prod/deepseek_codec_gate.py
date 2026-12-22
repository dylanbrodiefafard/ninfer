#!/usr/bin/env python3
"""Qualify per-plane expert codecs on every card, for one deepseek-1214-c4-v9k build.

Seven parts, each under only the GPU locks it needs, so the first three can run beside work on the
other cards:
  primary    RTX 5090: every codec pair family against the CPU oracle
  racecheck  RTX 5090: the mixed kernels under compute-sanitizer
  pairs      RTX 5090: VQ4B6 gate|up beside IQ1_M and IQ2_XXS downs against the CPU oracle
  helper     both R9700s: the codecs with gfx1201 kernels against the CPU oracle
  program    all three: every resident expert record against the pack, whole-model logits against a
             reference, and replayed packets
  served     all three: the synthetic mixed pack in the server, then the production pack against the
             base build (same placement, decode speed)
  margin     all three: the server with --expert-helper-margin 128 and full R9700s, started three
             times and then under full load beside a prompt near the context limit

A step ends early only when its output has been silent for its stall time, or at a backstop of about
three times its estimate. A failed step does not stop the later ones. Running a part again repeats
only the steps that have not passed, and does nothing when the part has passed. The TIMED-RUN mark
exists while `served` runs; a mark that a killed run of this script left is replaced.

The codecs may own R9700 memory only once their correctness tests have passed there, so
--seal, and with it every GPU part, is refused until all have passed on an R9700 in one build that
has the R9700 kernels of the build under test.

--adopt takes over a passed part of deepseek-1214-c4-v9 that the changed R9700 kernels cannot affect, after
comparing the two plans, the sources and every 5090 expert kernel.

--seal runs on the CPU and hashes the build. It takes a pack's hash from an earlier build's sealed plan
if the file still has the stamp recorded there, and hashes it otherwise; the GPU parts then only compare
file stamps.

Logit criteria of `program`, fixed before any run:
  - Production pack, base build against this build: the files must be identical. Both builds must
    print the same placement, so every record runs the same arithmetic on the same card.
  - Synthetic pack in three placements: `pinned` keeps every record with an MXFP4, MXB3 or VQ4B6 plane
    on the 5090; `swapped` moves every record that `pinned` has on the 5090 to an R9700; `balanced` is
    the planner's layer-balanced placement with its copies. An R9700 rounds its partial sum to BF16
    and adds in another order, so the logits cannot be identical, and only a third placement tells how
    far apart sound ones are.
    The first 96 rows count, where each of 12 lanes decodes 8 steps alone; later rows repeat them.
      * Spread: of the three pairs' mean KL, the largest may not exceed 1.5 times the smallest with
        95% confidence over the lanes. A fault in one placement raises both of its pairs.
      * Shift: for each pair, the mean correlation between lanes of the logit differences of a step,
        each less its mean over the vocabulary, is at most 0.05. Rounding is unrelated between lanes.
    A spread above 1.5 that is not proven, or a mean KL above 0.025, passes and prints INSPECT. An
    error common to all placements stays unseen here: the Op tests, the comparison of the resident
    records and the production pack cover it.
"""

import argparse
import fcntl
import filecmp
import itertools
import json
import math
import os
import re
import signal
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import deepseek_balance_gate as balance
import deepseek_candidate_gate as cand
import deepseek_main_gate as gate
from deepseek_main_gate import Cell
from engram_ab_worker import atomic_json

ROOT = gate.CHECKOUT / "out/tmp-prod/deepseek-1214-c4-v9k-gate"
WORKTREES = gate.CHECKOUT / "out/worktrees"
WORKTREE = WORKTREES / "deepseek-1214-c4-v9k"
# mixcodec_synthetic.py of deepseek-1214-codec-vq4 wrote it, without VQ4B7: a pack holds at most six
# codecs. The Op tests cover VQ4B7. The runs do not stream weights from this disk.
MIXED = Path("/home/battlefront/ai/deepseek-1214-codec-vq4/full/mixed.ninfer")
RECEIPT = MIXED.with_name("receipt.json")
RECEIPT_INSIDE = Path("/receipt.json")
# An interpreter with NumPy, for the logit comparison on the host.
NUMPY_PYTHON = gate.CHECKOUT / "out/tmp-1214/pipeline/.venv/bin/python"
TIMED_RUN = gate.CHECKOUT / "out/tmp-prod/TIMED-RUN"
PANELS = gate.CHECKOUT / "out/sol/deepseek-v41/s7b/panels"
BUILDS = {
    "base": Path("/build/deepseek-1214-balance"),
    "codec": Path("/build/deepseek-1214-c4-v9k"),
}
# The builds under test and their worktrees; each has its own plan and receipts.
CODEC_BUILDS = {
    "deepseek-1214-c4-v9k": "deepseek-1214-c4-v9k",
}
CUDA_TEST = "tests/ninfer_iq_clamped_experts_test"
HIP_TEST = "tests/ninfer_iq_clamped_experts_helper_test"
P5 = "src/targets/deepseek_v4_1_flash/ninfer_deepseek_v4_1_flash_p5"
BINARIES = {
    "base": (gate.SERVER, P5),
    "codec": (gate.SERVER, CUDA_TEST, HIP_TEST, P5),
}
# The Op tests and compute-sanitizer need the toolchain image; the pair part runs in production's.
TOOL_IMAGE = "local/ninfer-builder:dual-gpu"
HELPER_UUIDS = ("GPU-61cf1f37e8b26ed6", "GPU-c2146e1b61370523")
RENDER_NODES = ("/dev/dri/renderD128", "/dev/dri/renderD129")


@dataclass(frozen=True)
class Limit:
    """Minutes: the estimate, the longest silence of the output, and the backstop."""

    estimate: float
    stall: float
    cap: float


# The separate R9700 build whose correctness runs qualify the kernels: every family of cases of one test
# binary, because the table reads of IQ1_M, IQ2 and MXB3 changed and all share the grouping kernels of
# mixed packets.
R9700_CODECS = ("iq", "mxb3", "mixed", "mxfp4", "vq4b6", "vq4b7")
R9700_BUILD = Path("/build/deepseek-1214-hip-decode")
R9700_RESULTS = WORKTREES / "deepseek-1214-hip-decode/out/tmp-mxfp4-hip/results-suite"
# The Op tests print a line per case; P5 is silent while it loads 93 GB and replays packets.
ORACLE = Limit(2, 3, 6)
PROGRAM = Limit(3, 6, 10)
# Reads about 81 GB back from the cards without printing, and has not been timed.
RESIDENT = Limit(3, 15, 20)
VISIT = Limit(2.5, 3, 8)
# No racecheck run has been timed, and compute-sanitizer may hold its output to the end.
RACECHECK = Limit(3, 60, 60)
# Each step runs all cases and has these kernels checked, by a part of their names. The last step
# checks every kernel that the others do not, so together they check what one unfiltered run would.
RACECHECK_KERNELS = {
    "cuda-racecheck-gate-up": "iq_gate_up_decode_kernel",
    "cuda-racecheck-down": "iq_down_decode_kernel",
    "cuda-racecheck-gate-up-wide": "iq_gate_up_wide_kernel",
}
RACECHECK_REST = "cuda-racecheck-rest"
STEPS = {
    "primary": {
        "cuda-oracle": ORACLE,
        "cuda-vq4b6": ORACLE,
        "cuda-vq4b7": ORACLE,
        "cuda-uniform": Limit(5, 5, 30),
        "cuda-narrow": Limit(3, 3, 10),
    },
    "pairs": {"cuda-vq4b6-downs": ORACLE},
    "racecheck": dict.fromkeys((*RACECHECK_KERNELS, RACECHECK_REST), RACECHECK),
    "helper": dict.fromkeys(
        (
            *("hip-mixed-0", "hip-mixed-1", "hip-homogeneous", "hip-vq4b7-1"),
            *("hip-vq4b6-downs-0", "hip-vq4b6-downs-1"),
        ),
        ORACLE,
    ),
    "program": dict.fromkeys(("resident-pinned", "resident-swapped"), RESIDENT)
    | dict.fromkeys(
        (
            *("uniform-base", "uniform-codec", "mixed-pinned", "mixed-swapped", "mixed-balanced"),
            "replay",
        ),
        PROGRAM,
    ),
    "served": {"served-mixed": Limit(3, 3, 9)} | {f"visit-{index}": VISIT for index in range(4)},
    "margin": {"margin-start-0": VISIT, "margin-start-1": VISIT, "margin-load": Limit(6, 4, 20)},
}
PARTS = tuple(STEPS)
VERIFY_MINUTES = 1
# Indices into gate.LOCKS: the 5090 queue and the R9700s.
PART_LOCKS = {
    "primary": (0,),
    "pairs": (0,),
    "racecheck": (0,),
    "helper": (1,),
    "program": (0, 1),
    "served": (0, 1),
    "margin": (0, 1),
}
LANES = 12
VOCAB = 129280
KV_TOKENS = "2970000"
FIXED_DRAFT = "2"
WIDEST_DRAFT = "5"
# MiB of each R9700's record budget that `margin` leaves unallocated, and the largest part of the rest
# that may stay empty because no record copy fits.
HELPER_MARGIN_MIB = 128
LARGEST_UNFILLED_BYTES = 16 << 20
SERVICE_LINE = re.compile(
    r"^expert-helper service-vram round=(\w+) tokens=(\d+) free=(\d+) "
    r"growth-since-upload=(-?\d+) headroom=(\d+)",
    re.MULTILINE,
)
ARM_ORDER = ("base", "codec", "codec", "base")
SPEED_CELLS = (Cell("code", 1, 1, 288, 128), Cell("code", 8, 1, 288, 128))
# ABBA over two visits per arm only screens for a large loss.
LARGEST_LOSS_PCT = 5
# The logit criteria above. T_95 is the one-sided 95% quantile of Student's t for LANES - 1 = 11 degrees
# of freedom.
SOLO_STEPS = 8
LARGEST_SPREAD = 1.5
LARGEST_SHIFT = 0.05
INSPECTED_MEAN_KL = 0.025
T_95 = 1.796
CODEC_LINE = re.compile(
    r"^deepseek decomp codec (\S+) records=\d+/\d+B primary=(\d+) hot=(\d+) cold=(\d+)$",
    re.MULTILINE,
)
# Room for copies on each R9700 in `replay`.
COPY_BYTES = 2_400_000_000
# The codecs of the synthetic pack that no layer uses by default.
ADDED_CODECS = ("mxfp4", "mxb3", "vq4b6")
# block_bytes and table_bytes of kIqExpertCodecs. A gate|up plane has 5,760 chunks of 16 blocks, a
# down plane 2,880, and each ends with the codec's table.
BLOCK_BYTES = {
    "iq1_m": 56,
    "iq2_xxs": 66,
    "iq2_xs": 74,
    "mxfp4": 136,
    "mxb3": 105,
    "vq4b6": 57,
    "vq4b7": 65,
}
TABLE_BYTES = {"vq4b6": 4096, "vq4b7": 4096}
PLANE_BLOCKS = (16 * 5760, 16 * 2880)
ENTRY = """
for lock in /locks/*; do
  case $lock in */0) exec 8<$lock; flock -n -E 75 8;; */1) exec 9<$lock; flock -n -E 75 9;; esac
done
cap=$1
shift
exec timeout --foreground --kill-after=20s "$cap" \
  python3 -B /gate/deepseek_codec_gate.py --worker "$@"
"""


def results_root(build):
    return gate.CHECKOUT / f"out/tmp-prod/{build}-gate"


def select_build(build):
    """Test this build instead of the default one."""
    global ROOT, WORKTREE
    ROOT, WORKTREE = results_root(build), WORKTREES / CODEC_BUILDS[build]
    BUILDS["codec"] = Path("/build") / build


# This gate and every script it imports, directly or not.
SCRIPTS = (
    "deepseek_balance_gate.py",
    "deepseek_candidate_gate.py",
    "deepseek_close_continue_gate.py",
    "deepseek_codec_gate.py",
    "deepseek_main_gate.py",
    "deepseek_main_lineage.py",
    "deepseek_short_loops_gate.py",
    "engram_ab_worker.py",
)
# Builds whose sealed plans may already hold the hashes of the packs.
SEALED_BEFORE = ("deepseek-1214-c4-v9", "deepseek-1214-c4-v7")


# The build whose passed parts --adopt may take over, these parts, and the only sources that may differ:
# the R9700 kernels, which must, and the Op tests, which have the cases of `pairs` here.
ADOPTED_BUILD = "deepseek-1214-c4-v9"
ADOPTED_PARTS = ("primary", "racecheck", "margin")
R9700_KERNELS = "src/ops/r9700/iq_clamped_experts_helper_kernels.cuh"
OP_TESTS = (
    "tests/ops/r9700/test_iq_clamped_experts_helper.hip",
    "tests/ops/test_iq_clamped_experts.cpp",
)


def gate_sources():
    here = Path(__file__).resolve().parent
    return {name: gate.digest(here / name) for name in SCRIPTS}


def known_digest(path):
    """The SHA-256 of a large file: an earlier sealed plan's while its stamp is unchanged."""
    for build in SEALED_BEFORE:
        plan = results_root(build) / "plan.json"
        if not plan.is_file():
            continue
        for value in json.loads(plan.read_text())["files"].values():
            if value["path"] == str(path) and value["stamp"] == stamp(path):
                print(f"{path}: hashed for {build}", flush=True)
                return value["sha256"]
    return gate.digest(path)


def minutes(part):
    """The estimate and the backstop of a part once it holds its locks."""
    limits = STEPS[part].values()
    return tuple(
        VERIFY_MINUTES * scale + sum(times)
        for scale, times in (
            (1, [limit.estimate for limit in limits]),
            (3, [limit.cap for limit in limits]),
        )
    )


def stamp(path):
    """Identify an unchanged file: a rewrite in place changes its modification time."""
    value = Path(path).stat()
    return [value.st_size, value.st_mtime_ns, value.st_ino]


def qualified(codec, results, test_sha):
    """Require a passing R9700 correctness log of the codec by the test with this SHA-256."""
    log, receipt = results / f"{codec}-rerun.log", results / f"{codec}-rerun.sha256"
    if not log.is_file() or not receipt.is_file():
        raise RuntimeError(f"{codec} is not qualified on the R9700: no passing {log}")
    if receipt.read_text().strip() != test_sha:
        raise RuntimeError(f"{log} is of another R9700 test binary")
    return {"cases": op_cases(log.read_text()), "test_sha256": test_sha}


def r9700_qualification():
    """The codecs' R9700 results, valid only while the build under test has the same kernels."""
    test = gate.run("docker", "exec", gate.BUILDER, "sha256sum", str(R9700_BUILD / HIP_TEST))
    value = {codec: qualified(codec, R9700_RESULTS, test.split()[0]) for codec in R9700_CODECS}
    script = str(BUILDS["codec"] / "source/out/tmp-prod/uniform_kernels.py")
    in_builder = ("docker", "exec", gate.BUILDER, "python3", script, "--r9700-digest")
    digests = [
        gate.run(*in_builder, str(build), timeout=120) for build in (R9700_BUILD, BUILDS["codec"])
    ]
    if digests[0] != digests[1]:
        raise RuntimeError("the qualified R9700 kernels differ from this build's")
    return value | {"kernels_sha256": digests[0]}


def seal():
    qualification = r9700_qualification()
    checks = json.loads(gate.MANIFEST.read_text())
    argv = checks["server_argv"]
    if checks["pack"] != gate.PACK or argv[1] != checks["artifact_path"]:
        raise RuntimeError("unexpected production manifest")
    # The commit alone, or the commit and the server's SHA-256.
    revision, *_ = gate.run(
        "docker", "exec", gate.BUILDER, "cat", str(BUILDS["codec"] / "source-revision")
    ).split()
    # Scripts under out/ are not compiled; gate_sha256 pins this gate's own.
    changed = gate.run(
        *("git", "-C", WORKTREE, "diff", "--name-only", revision, "HEAD", "--", ".", ":!out")
    )
    if changed or gate.run("git", "-C", WORKTREE, "status", "--porcelain", "-uno"):
        raise RuntimeError("the build is not of the worktree's committed sources")
    binaries = {}
    for arm, paths in BINARIES.items():
        hashes = gate.run(
            *("docker", "exec", gate.BUILDER, "sha256sum"),
            *(str(BUILDS[arm] / path) for path in paths),
        ).split()[::2]
        binaries[arm] = dict(zip(paths, hashes, strict=True))
    # Today's packs must run the base build's kernels, except the 5090's decode kernels: their loads
    # were reordered, so `primary` tests them and `program` compares whole-model logits. The check
    # prints what changed.
    subprocess.run(
        [
            *("docker", "exec", gate.BUILDER, "python3"),
            str(BUILDS["codec"] / "source/out/tmp-prod/uniform_kernels.py"),
            *(str(BUILDS[arm]) for arm in ("base", "codec")),
        ],
        check=True,
        timeout=300,
    )
    if binaries["base"][gate.SERVER] != balance.SERVER_SHA:
        raise RuntimeError("the base build is not the pinned balance build")
    files = {
        "artifact": gate.CHECKOUT / argv[1][1:],
        "engram": Path("/home/battlefront" + checks["engram_path"]),
        "mixed": MIXED,
        "receipt": RECEIPT,
    }
    hashes = {name: known_digest(path) for name, path in files.items()}
    for name in ("artifact", "engram"):
        if hashes[name] != checks[f"{name}_sha256"]:
            raise RuntimeError(f"the {name} differs from production's")
    return {
        "version": 3,
        "source_revision": revision,
        "r9700": qualification,
        "binaries": binaries,
        "image": checks["image_id"],
        "argv": argv,
        "engram": checks["engram_path"],
        "files": {
            name: {"path": str(path), "sha256": hashes[name], "stamp": stamp(path)}
            for name, path in files.items()
        },
        "gate_sha256": gate_sources(),
    }


def adopt(part):
    """Take over the other build's receipt of a part that tests nothing in which the builds differ."""
    if part not in ADOPTED_PARTS:
        raise RuntimeError(f"{part} runs the changed R9700 kernels: run it on this build")
    source = results_root(ADOPTED_BUILD)
    theirs, ours = (json.loads((root / "plan.json").read_text()) for root in (source, ROOT))
    for key in ("files", "argv", "image", "engram"):
        if theirs[key] != ours[key]:
            raise RuntimeError(f"the two plans differ in {key}")
    revisions = (theirs["source_revision"], ours["source_revision"])
    changed = gate.run(
        *("git", "-C", WORKTREE, "diff", "--name-only", *revisions, "--", ".", ":!out")
    )
    if set(changed.split()) - set(OP_TESTS) != {R9700_KERNELS}:
        raise RuntimeError(f"the two builds do not differ in just the R9700 kernels: {changed}")
    for name, plan in ((ADOPTED_BUILD, theirs), (BUILDS["codec"].name, ours)):
        path = str(Path("/build") / name / CUDA_TEST)
        now = gate.run("docker", "exec", gate.BUILDER, "sha256sum", path).split()[0]
        if now != plan["binaries"]["codec"][CUDA_TEST]:
            raise RuntimeError(f"{path} changed after sealing")
    script = str(BUILDS["codec"] / "source/out/tmp-prod/uniform_kernels.py")
    digests = {
        gate.run(
            *("docker", "exec", gate.BUILDER, "python3", script, "--5090-digest", f"/build/{name}"),
            timeout=300,
        )
        for name in (ADOPTED_BUILD, BUILDS["codec"].name)
    }
    if len(digests) != 1:
        raise RuntimeError("the two builds have different 5090 kernels")
    target = ROOT / f"{part}.json"
    if target.exists():
        raise RuntimeError(f"{target} exists already")
    receipt = source / f"{part}.json"
    value = json.loads(receipt.read_text())
    if value["status"] != "measured":
        raise RuntimeError(f"{receipt} is not a passed part")
    origin = {"build": ADOPTED_BUILD, "receipt_sha256": gate.digest(receipt)}
    atomic_json(target, value | {"adopted_from": origin})
    print(f"{part}: taken over from {ADOPTED_BUILD}: {target}")


def container(part):
    return f"ninfer-deepseek-codec-{part}"


def launch_argv(config, part):
    def bind(host, inside, mode=",readonly"):
        return ["--mount", f"type=bind,src={host},dst={inside}{mode}"]

    argv = [
        *("docker", "run", "--rm", "--init", "--name", container(part)),
        *("--network", "none", "--pull=never", "--entrypoint", "/bin/sh", "--cap-add", "SYS_NICE"),
        *("--ulimit", "core=0:0", "--ulimit", "memlock=-1:-1", "--ulimit", "nice=30:30"),
        *("--tmpfs", f"{gate.VERIFIED}:rw,exec,nosuid,mode=0700,size=1g"),
    ]
    if 0 in PART_LOCKS[part]:
        argv += ["--device", f"nvidia.com/gpu={gate.GPU}", "-e", f"CUDA_VISIBLE_DEVICES={gate.GPU}"]
    if 1 in PART_LOCKS[part]:
        argv += ["--group-add", "993", "--device", "/dev/kfd"]
        for node in RENDER_NODES:
            argv += ["--device", node]
        argv += ["-e", f"ROCR_VISIBLE_DEVICES={','.join(HELPER_UUIDS)}"]
        # Without it HIP takes CUDA_VISIBLE_DEVICES as its own filter and finds no R9700. The steps of
        # `helper` replace it to select one card.
        argv += ["-e", "HIP_VISIBLE_DEVICES=0,1"]
    for build in BUILDS.values():
        volume = f"type=volume,src={gate.VOLUME},dst={build},volume-subpath={build.name}"
        argv += ["--mount", f"{volume},volume-nocopy,readonly"]
    for lock in PART_LOCKS[part]:
        argv += bind(gate.LOCKS[lock], f"/locks/{lock}")
    argv += [*bind(Path(__file__).resolve().parent, "/gate"), *bind(ROOT, "/ab", "")]
    whole_model = len(PART_LOCKS[part]) == 2
    if whole_model:
        argv += [
            *bind(config["files"]["artifact"]["path"], config["argv"][1]),
            *bind(config["files"]["engram"]["path"], config["engram"]),
            *bind(config["files"]["mixed"]["path"], "/mixed.ninfer"),
            *bind(config["files"]["receipt"]["path"], "/receipt.json"),
            *bind(PANELS, "/panels"),
        ]
    image = config["image"] if whole_model else TOOL_IMAGE
    return [
        *argv,
        image,
        "-ec",
        ENTRY,
        "sh",
        str(round(60 * minutes(part)[1])),
        f"--only={part}",
        f"--build={BUILDS['codec'].name}",
    ]


def locks_free(part):
    """An advisory probe; the container acquires the same locks again."""
    streams = [gate.LOCKS[lock].open("rb") for lock in PART_LOCKS[part]]
    try:
        for stream in streams:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    finally:
        for stream in streams:
            stream.close()
    return True


def left_by_dead_run(mark):
    """Whether an earlier run of this script wrote the mark and has ended without removing it."""
    owner, _, pid = mark.partition(" ")
    return owner == Path(__file__).name and pid.isdigit() and not Path(f"/proc/{pid}").exists()


@contextmanager
def timed_run(part):
    """Mark a timed run for `served`; wait while another owner's mark exists."""
    if part != "served":
        yield
        return
    waiting = False
    while True:
        try:
            with TIMED_RUN.open("x") as stream:
                stream.write(f"{Path(__file__).name} {os.getpid()}")
            break
        except FileExistsError:
            try:
                stale = left_by_dead_run(TIMED_RUN.read_text())
            except FileNotFoundError:
                continue
            if stale:
                TIMED_RUN.unlink(missing_ok=True)
                continue
            if not waiting:
                print(f"waiting: another run holds {TIMED_RUN}", flush=True)
            waiting = True
            time.sleep(5)
    try:
        yield
    finally:
        TIMED_RUN.unlink(missing_ok=True)


def launch(config, part):
    """Run the part's container; on any interruption stop it before returning."""
    try:
        return subprocess.run(launch_argv(config, part), check=False).returncode
    except BaseException:
        # Killing the docker client leaves the container running.
        subprocess.run(
            ["docker", "stop", "--time", "60", container(part)], check=False, capture_output=True
        )
        raise


def execute(part):
    receipt = ROOT / f"{part}.json"
    config = json.loads((ROOT / "plan.json").read_text())
    with (ROOT / f"{part}.lock").open("a") as campaign:
        fcntl.flock(campaign, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not receipt.is_file():
            gate.check_production()
            gate.check_memory()
            if not locks_free(part):
                time.sleep(5)
                continue
            with timed_run(part):
                # The wait for another run's mark can be long.
                gate.check_production()
                gate.check_memory()
                code = launch(config, part)
            if code == 75:
                time.sleep(5)
            elif code != 0 or not receipt.is_file():
                raise RuntimeError(f"{part} stopped ({code}); see {ROOT}. Rerun to resume")
    print(f"{part} passed: {receipt}")
    if part == "program":
        # On the host: this needs NumPy and no GPU, so the locks are free again.
        compare = ["--compare", f"--build={BUILDS['codec'].name}"]
        subprocess.run([NUMPY_PYTHON, "-B", Path(__file__).resolve(), *compare], check=True)


def verify_inputs(config, part):
    if config["gate_sha256"] != gate_sources():
        raise RuntimeError("the gate scripts changed after sealing")
    for arm, hashes in config["binaries"].items():
        for source, expected in hashes.items():
            copy = gate.VERIFIED / f"{arm}-{Path(source).name}"
            copy.write_bytes((BUILDS[arm] / source).read_bytes())
            copy.chmod(0o555)
            if gate.digest(copy) != expected:
                raise RuntimeError(f"SHA-256 mismatch: {source}")
    if len(PART_LOCKS[part]) == 2:
        inside = {
            "artifact": config["argv"][1],
            "engram": config["engram"],
            "mixed": "/mixed.ninfer",
            "receipt": "/receipt.json",
        }
        for name, path in inside.items():
            if stamp(path) != config["files"][name]["stamp"]:
                raise RuntimeError(f"the {name} file changed after sealing")


class Steps:
    """Runs a part's steps, each once: a passed step keeps its result for a repeated command."""

    def __init__(self, part, root, output):
        self.limits, self.root, self.output = STEPS[part], root, output
        self.failures = []

    def run(self, name, action, *needs):
        """Return action(directory, limit), or None when it or a step it needs has failed."""
        receipt = self.root / f"step-{name}.json"
        if receipt.is_file():
            return json.loads(receipt.read_text())["result"]
        if any(need is None for need in needs):
            self.failures.append(f"{name}: not run, an earlier step failed")
            return None
        started = time.monotonic()
        directory = self.output / name
        directory.mkdir()
        try:
            value = action(directory, self.limits[name])
        except (
            OSError,
            RuntimeError,
            ValueError,
            LookupError,
            subprocess.SubprocessError,
        ) as error:
            self.failures.append(f"{name}: {error}")
            print(f"FAILED {self.failures[-1]}", flush=True)
            return None
        seconds = round(time.monotonic() - started, 1)
        atomic_json(receipt, {"seconds": seconds, "result": value})
        print(f"{name}: passed in {seconds:.0f} s", flush=True)
        return value

    def finish(self):
        if self.failures:
            raise RuntimeError("; ".join(self.failures))


def written_bytes(directory):
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


@contextmanager
def limited(argv, directory, limit, env, poll_seconds=2.0):
    """Run a workload; end it when nothing in `directory` grows for the stall time, or at the cap."""
    gate.check_memory()
    done, stopped = threading.Event(), []
    log = directory / "console.log"
    print(f"{directory.name}: {log}", flush=True)

    def watch(process):
        started = changed = time.monotonic()
        size = 0
        while not done.wait(poll_seconds):
            now, current = time.monotonic(), written_bytes(directory)
            if current != size:
                size, changed = current, now
            if now - changed > 60 * limit.stall:
                stopped.append(f"no output for {limit.stall} min")
            elif now - started > 60 * limit.cap:
                stopped.append(f"over the backstop of {limit.cap} min")
            else:
                continue
            for code in (signal.SIGTERM, signal.SIGKILL):
                if process.poll() is None:
                    os.killpg(process.pid, code)
                if done.wait(15):
                    break
            return

    with gate.workload([str(item) for item in argv], log, env=env) as process:
        watcher = threading.Thread(target=watch, args=(process,), daemon=True)
        watcher.start()
        try:
            yield process
        except Exception as error:
            if stopped:
                raise RuntimeError(f"stopped, {stopped[0]}: {log}") from error
            raise
        finally:
            done.set()
            watcher.join()
    if stopped:
        raise RuntimeError(f"stopped, {stopped[0]}: {log}")


def command(argv, directory, limit, passing=(0,), **env):
    with limited(argv, directory, limit, os.environ | env) as process:
        code = process.wait()
    log = directory / "console.log"
    if code not in passing:
        raise RuntimeError(f"exit code {code}: {log}")
    return log.read_text()


def op_cases(console):
    """Return the case count of an Op test, which must have run some and failed none."""
    counts = re.search(r"^(\d+) cases, (\d+) failed$", console, re.MULTILINE)
    if counts is None or int(counts[1]) == 0 or int(counts[2]) != 0:
        raise RuntimeError("the Op test did not report passing cases")
    return int(counts[1])


# The Op tests print through stdio, which buffers a file by the page.
LINES = ("stdbuf", "-oL")


def primary_part(steps, _config):
    test = gate.VERIFIED / f"codec-{Path(CUDA_TEST).name}"

    def oracle(name, *options):
        return steps.run(name, lambda *a: op_cases(command([*LINES, test, *options], *a)))

    return {
        "mixed": oracle("cuda-oracle", "--mixed"),
        "vq4b6": oracle("cuda-vq4b6", "--vq4b6"),
        "vq4b7": oracle("cuda-vq4b7", "--vq4b7"),
        # The uniform decode kernels of today's packs, which uniform_kernels.py does not compare.
        "uniform": oracle("cuda-uniform"),
        # Layers with fewer than 192 experts, which the new packs have.
        "narrow": oracle("cuda-narrow", "--narrow"),
    }


def pairs_part(steps, _config):
    test = gate.VERIFIED / f"codec-{Path(CUDA_TEST).name}"
    argv = [*LINES, test, "--vq4b6-downs"]
    return {
        "vq4b6_downs": steps.run("cuda-vq4b6-downs", lambda *a: op_cases(command(argv, *a))),
    }


def racecheck_filters():
    """compute-sanitizer's kernel filter of each racecheck step."""
    selected = {name: f"kernel_substring={part}" for name, part in RACECHECK_KERNELS.items()}
    filters = {name: ("--kernel-name", value) for name, value in selected.items()}
    rest = [word for value in selected.values() for word in ("--kernel-name-exclude", value)]
    return filters | {RACECHECK_REST: tuple(rest)}


def racecheck_part(steps, _config):
    test = gate.VERIFIED / f"codec-{Path(CUDA_TEST).name}"
    program = test.read_bytes()
    for name, part in RACECHECK_KERNELS.items():
        if part.encode() not in program:
            raise RuntimeError(f"{name}: the test has no kernel named {part}")
    sanitizer = [*LINES, "compute-sanitizer", "--tool", "racecheck", "--error-exitcode", "1"]

    def check(name, options):
        argv = [*sanitizer, *options, test, "--mixed-sanitizer"]
        return steps.run(name, lambda *a: op_cases(command(argv, *a)))

    return {name: check(name, options) for name, options in racecheck_filters().items()}


def helper_part(steps, _config):
    test = gate.VERIFIED / f"codec-{Path(HIP_TEST).name}"

    def oracle(name, card, *options):
        argv = [*LINES, test, *options]
        return steps.run(
            name, lambda *a: op_cases(command(argv, *a, HIP_VISIBLE_DEVICES=str(card)))
        )

    return {
        "mixed": [oracle(f"hip-mixed-{card}", card, "--mixed") for card in (0, 1)],
        "homogeneous": oracle("hip-homogeneous", 0),
        # Card 0 ran this test for R9700_RESULTS.
        "vq4b7": oracle("hip-vq4b7-1", 1, "--vq4b7"),
        "vq4b6_downs": [
            oracle(f"hip-vq4b6-downs-{card}", card, "--vq4b6-downs") for card in (0, 1)
        ],
    }


def program_run(directory, limit, config, arm, artifact, split, *extra):
    """Run P5's numerical checks on one pack; return the placement it printed.

    P5 also ends with code 2 when batching alone changes a few logits more than its route floors
    allow, which describes the pack. Its exact checks are read from the report instead.
    """
    report = directory / "report.json"
    argv = [
        gate.VERIFIED / f"{arm}-{Path(P5).name}",
        *("--weights", artifact, "--engram-tier", config["engram"]),
        *("--expert-profile", "decomp", "--pair-placement", split),
        *("--expert-helper-pci", gate.HELPERS[0], "--expert-helper-pci", gate.HELPERS[1]),
        *("--prefill-mode", "replay", "--kv-capacity", KV_TOKENS, "--lanes", LANES),
        *("--prompt", 256, "--steps", SOLO_STEPS, "--speed-rounds", 0, "--out", report),
        *extra,
        *(f"/panels/p{lane:02}.json" for lane in range(LANES)),
    ]
    resident = "--resident-only" in extra
    values = placement(command(argv, directory, limit, passing=(0,) if resident else (0, 2)))
    summary = json.loads(report.read_text())
    if summary.get("mixed_inventory", False) != (artifact == "/mixed.ninfer"):
        raise RuntimeError("the pack was bound with the wrong kind of inventory")
    if not resident and (problem := cand.p5_problem(summary)):
        raise RuntimeError(f"P5: {problem}: {report}")
    return values


def added_codec_records(values):
    """Records with a plane of each added codec on the 5090, the hot and the cold R9700."""
    return {
        codec: [
            sum(counts[side] for pair, *counts in values["codecs"] if codec in pair)
            for side in range(3)
        ]
        for codec in ADDED_CODECS
    }


def require_added_codecs(values, on_primary, on_helpers):
    """Require records of every added codec on (True) or off (False) the 5090 and each R9700."""
    records = added_codec_records(values)
    for codec, counts in records.items():
        expected = (on_primary, on_helpers, on_helpers)
        if any(
            want is not None and (count > 0) != want
            for count, want in zip(counts, expected, strict=True)
        ):
            raise RuntimeError(f"{codec} records on 5090/hot/cold are {counts}")
    return records


def require_on_helpers(records):
    """Require records of every added codec on the R9700s, and some on each of the two."""
    for codec, (_, hot, cold) in records.items():
        if hot + cold == 0:
            raise RuntimeError(f"no R9700 has {codec} records")
    if any(sum(counts[side] for counts in records.values()) == 0 for side in (1, 2)):
        raise RuntimeError(f"an R9700 has no added codec: {records}")


def added_codec_pins(receipt):
    """The --expert-primary-pins list of every record with a plane of an added codec."""
    return "".join(
        f"{index}:{source}\n"
        for index, layer in enumerate(receipt["layers"])
        for source, record in layer["records"].items()
        if any(codec in record["new"] for codec in ADDED_CODECS)
    )


def map_records(assignment, receipt):
    """The codecs and the bytes of every record, in the map's order."""
    sources = assignment["source_ids"]
    codecs, row = [], 0
    for layer in receipt["layers"]:
        records = layer["records"]
        codecs += [records[str(source)]["new"] for source in sources[row : row + len(records)]]
        row += len(records)
    if not row == len(codecs) == len(assignment["owners"]):
        raise RuntimeError("the receipt and the placement map list different records")
    sizes = [
        sum(
            n * BLOCK_BYTES[c] + TABLE_BYTES.get(c, 0)
            for n, c in zip(PLANE_BLOCKS, pair, strict=True)
        )
        for pair in codecs
    ]
    return codecs, sizes


def spread_order(count):
    """Every index once, with a stride coprime with the count that spreads them over the layers."""
    stride = next(n for n in range(997, 2000) if math.gcd(n, count) == 1)
    return [step * stride % count for step in range(count)]


def swapped_map(assignment, receipt, usable):
    """Give every record of the 5090 to an R9700, and the 5090 enough of theirs to make room."""
    owners = assignment["owners"]
    _, sizes = map_records(assignment, receipt)
    swapped, used = list(owners), [0, 0, 0]
    for index, owner in enumerate(owners):
        if owner == 0:
            # Alternate the cards within each layer.
            swapped[index] = 1 + index % 2
        used[swapped[index]] += sizes[index]
    for index in spread_order(len(owners)):
        side = owners[index]
        if side != 0 and used[side] > usable[side]:
            swapped[index] = 0
            used[side] -= sizes[index]
            used[0] += sizes[index]
    if any(bytes_ > limit for bytes_, limit in zip(used, usable, strict=True)):
        raise RuntimeError(f"the swapped placement needs {used} of {usable} bytes")
    return {"source_ids": assignment["source_ids"], "owners": swapped, "mirrors": [[], []]}


def copied_map(swapped, receipt, usable):
    """Give each R9700 copies of the other's records, those with an added codec first.

    A round uses copies only if they shorten its slowest card, which with P5's batches is an R9700.
    The planner copies mostly records of the 5090, so its placement would leave them unused here. The
    5090 takes records without an added codec, which it has room for in the swapped placement.
    """
    codecs, sizes = map_records(swapped, receipt)
    added = [any(codec in ADDED_CODECS for codec in pair) for pair in codecs]
    owners, copies = list(swapped["owners"]), [[False] * len(sizes) for _ in range(2)]
    used = [sum(n for n, owner in zip(sizes, owners, strict=True) if owner == k) for k in range(3)]
    order = spread_order(len(sizes))
    for index in order:
        side = owners[index]
        if (
            side != 0
            and not added[index]
            and usable[side] - used[side] < COPY_BYTES
            and used[0] + sizes[index] <= usable[0]
        ):
            owners[index] = 0
            used[side] -= sizes[index]
            used[0] += sizes[index]
    for index in sorted(order, key=lambda index: not added[index]):
        other = 3 - owners[index]
        if other != 3 and used[other] + sizes[index] <= usable[other]:
            copies[other - 1][index] = True
            used[other] += sizes[index]
    if min(map(sum, copies)) == 0:
        raise RuntimeError(f"no room for copies: {used} of {usable} bytes are used")
    return {"source_ids": swapped["source_ids"], "owners": owners, "mirrors": copies}


def program_part(steps, config):
    logits = "logits.bin"

    def result(directory, values):
        path = (directory / logits).relative_to(steps.root)
        return {"placement": values, "logits": str(path)}

    def uniform(arm):
        def run(directory, limit):
            extra = ("--logit-output", directory / logits)
            pack = config["argv"][1]
            values = program_run(directory, limit, config, arm, pack, "layer-balanced", *extra)
            return result(directory, values)

        return steps.run(f"uniform-{arm}", run)

    def mixed(directory, limit, name, *extra):
        """Run the mixed pack without mirrors, with the added codecs on the 5090 or swapped."""
        swapped = name == "swapped"
        if swapped:
            pins = "none"
            extra += ("--expert-map-in", steps.root / pinned["swapped"])
        else:
            pins = directory / "pins.txt"
            pins.write_text(added_codec_pins(json.loads(RECEIPT_INSIDE.read_text())))
        extra += ("--expert-primary-pins", pins)
        values = program_run(
            directory, limit, config, "codec", "/mixed.ninfer", "interleaved", *extra
        )
        require_added_codecs(values, on_primary=not swapped, on_helpers=swapped)
        return values

    def resident(directory, limit, name, *extra):
        values = mixed(directory, limit, name, "--resident-only", *extra)
        report = json.loads((directory / "report.json").read_text())
        return {"placement": values, "resident_records": report["resident_records"]}

    def record_room(run):
        # A later start may measure slightly less free memory.
        return [size - (64 << 20) for size in run["placement"]["usable_bytes"]]

    def resident_pinned(directory, limit):
        path, swapped = directory / "map.json", directory / "swapped.json"
        value = resident(directory, limit, "pinned", "--expert-map-out", path)
        source, receipt = (json.loads(p.read_text()) for p in (path, RECEIPT_INSIDE))
        swapped.write_text(json.dumps(swapped_map(source, receipt, record_room(value))))
        return value | {"swapped": str(swapped.relative_to(steps.root))}

    def mixed_logits(name):
        def run(directory, limit):
            extra = ("--logit-output", directory / logits)
            return result(directory, mixed(directory, limit, name, *extra))

        return run

    def mixed_balanced(directory, limit):
        extra = ("--expert-primary-pins", "none", "--logit-output", directory / logits)
        values = program_run(
            directory, limit, config, "codec", "/mixed.ninfer", "layer-balanced", *extra
        )
        return result(directory, values)

    def replay(directory, limit):
        # Replays every packet that used a copy from fresh artifact records, on both R9700s.
        path = directory / "copied.json"
        source, receipt = (
            json.loads(p.read_text()) for p in (steps.root / pinned["swapped"], RECEIPT_INSIDE)
        )
        path.write_text(json.dumps(copied_map(source, receipt, record_room(pinned))))
        extra = ("--expert-primary-pins", "none", "--check-stocked-copies", "--expert-map-in", path)
        values = program_run(
            directory, limit, config, "codec", "/mixed.ninfer", "layer-balanced", *extra
        )
        require_on_helpers(added_codec_records(values))
        mirrors = values["durable_and_mirror_bytes"][3:]
        if min(mirrors) == 0:
            raise RuntimeError(f"an R9700 has no copies: {mirrors} bytes on hot and cold")
        # P5 throws on a wrong packet, but only its exit code tells that it replayed none.
        summary = json.loads((directory / "report.json").read_text())
        packets = {
            phase: summary[phase]["mixed_copy_packets_by_bank"]
            for phase in ("copy_decode", "copy_verify")
        }
        if min(min(counts) for counts in packets.values()) == 0:
            raise RuntimeError(f"no packet with a copy was replayed on an R9700: {packets}")
        return {"placement": values, "replayed_packets": packets}

    pinned = steps.run("resident-pinned", resident_pinned)
    runs = {"resident-pinned": pinned}
    runs["resident-swapped"] = steps.run(
        "resident-swapped", lambda *a: resident(*a, "swapped"), pinned
    )
    runs |= {f"uniform-{arm}": uniform(arm) for arm in BUILDS}
    runs["mixed-pinned"] = steps.run("mixed-pinned", mixed_logits("pinned"))
    runs["mixed-swapped"] = steps.run("mixed-swapped", mixed_logits("swapped"), pinned)
    runs["mixed-balanced"] = steps.run("mixed-balanced", mixed_balanced)
    runs["replay"] = steps.run("replay", replay, pinned)
    return runs


def solo_logits(path, vocab):
    """The FP64 logits [lane, step, token] of the runs with one lane; all rows must be finite."""
    import numpy as np  # Only the host interpreter has it.

    rows = np.memmap(path, dtype="<f4", mode="r").reshape(-1, vocab)
    if not all(np.isfinite(rows[first : first + 32]).all() for first in range(0, len(rows), 32)):
        raise RuntimeError(f"a logit is not finite: {path}")
    solo = rows[: LANES * SOLO_STEPS].astype(np.float64)
    return solo.reshape(LANES, SOLO_STEPS, vocab)


def judge_placements(paths, vocab):
    """Apply the module's spread and shift criteria to P5's logit files of three placements.

    `paths` maps each placement's name to its file. An empty `failures` is a pass.
    """
    import numpy as np

    logits = {name: solo_logits(path, vocab) for name, path in paths.items()}
    lane_kl, pairs = {}, {}
    for one, two in itertools.combinations(logits, 2):
        x, y = (
            z - np.logaddexp.reduce(z, axis=2, keepdims=True) for z in (logits[one], logits[two])
        )
        error = logits[one] - logits[two]
        error -= error.mean(axis=2, keepdims=True)
        # Equal rows have no error to scale.
        error /= np.maximum(np.linalg.norm(error, axis=2, keepdims=True), np.finfo(float).tiny)
        # The squared sum of LANES unit vectors is LANES plus their pairwise products.
        products = (error.sum(axis=0) ** 2).sum(axis=1) - LANES
        name = f"{one}-{two}"
        lane_kl[name] = (np.exp(x) * (x - y)).sum(axis=2).mean(axis=1)
        pairs[name] = {
            "kl_mean": float(lane_kl[name].mean()),
            "top1": float((x.argmax(axis=2) == y.argmax(axis=2)).mean()),
            "shift": float(products.mean() / (LANES * (LANES - 1))),
        }
    low, *_, high = sorted(pairs, key=lambda name: pairs[name]["kl_mean"])
    excess = lane_kl[high] - LARGEST_SPREAD * lane_kl[low]
    proven = float(excess.mean() - T_95 * excess.std(ddof=1) / math.sqrt(LANES))
    failures = [
        f"{name}: the lanes share a shift" for name in pairs if pairs[name]["shift"] > LARGEST_SHIFT
    ]
    inspect = [
        f"{name}: mean KL above {INSPECTED_MEAN_KL}"
        for name in pairs
        if pairs[name]["kl_mean"] > INSPECTED_MEAN_KL
    ]
    spread = f"{high} is more than {LARGEST_SPREAD} times as far apart as {low}"
    if proven > 0:
        failures.append(spread)
    elif excess.mean() > 0:
        inspect.append(f"{spread}, not proven")
    smallest, largest = (pairs[name]["kl_mean"] for name in (low, high))
    return {
        "pairs": pairs,
        "spread": largest / smallest if smallest > 0 else None,
        "excess_lower_bound": proven,
        "failures": failures,
        "inspect": inspect,
    }


def compare_logits(root):
    """Apply the module's logit criteria to the finished program part."""
    runs = json.loads((root / "program.json").read_text())["result"]
    uniform = [runs[f"uniform-{arm}"] for arm in BUILDS]
    require_same_placement([run["placement"] for run in uniform])
    identical = filecmp.cmp(*(root / run["logits"] for run in uniform), shallow=False)
    placements = judge_placements(
        {
            name: root / runs[f"mixed-{name}"]["logits"]
            for name in ("pinned", "swapped", "balanced")
        },
        VOCAB,
    )
    passed = identical and not placements["failures"]
    value = {"passed": passed, "uniform_identical": identical, "placements": placements}
    atomic_json(root / "program-logits.json", value)
    print(json.dumps(value, indent=2))
    for line in placements["inspect"]:
        print(f"INSPECT {line}")
    if not passed:
        raise RuntimeError("the logits miss a criterion")


def placement(console):
    values = balance.owner_map(console)
    values["codecs"] = [[pair, *map(int, counts)] for pair, *counts in CODEC_LINE.findall(console)]
    return values


@contextmanager
def server(
    directory, limit, binary, config, artifact=None, extra=(), draft=FIXED_DRAFT, context=None
):
    """Start one build at a fixed draft; yield its telemetry log, offset, placement and deadline."""
    log = directory / "speculation.jsonl"
    argv = [str(binary), *config["argv"][1:], *extra]
    if artifact is not None:
        argv[1] = artifact
    argv.remove("--adaptive-draft")
    argv += ["--draft-tokens", draft]
    if context is not None:
        argv[argv.index("--max-context") + 1] = str(context)
    for key, value in {
        "--host": "127.0.0.1",
        "--speculation-log": str(log),
        "--expert-route-profile": str(directory / "routes.json"),
        "--request-log-jsonl": str(directory / "requests.jsonl"),
    }.items():
        argv[argv.index(key) + 1] = value
    env = {k: v for k, v in os.environ.items() if not k.startswith("NINFER_DEEPSEEK_")}
    deadline = time.monotonic() + 60 * limit.cap
    with limited(["nice", "-n", "-10", *argv], directory, limit, env) as process:
        gate.ready(process, deadline)
        offset, _ = gate.records(log, 0, 1, deadline)
        yield log, offset, placement((directory / "console.log").read_text()), deadline
        if process.poll() is not None:
            raise RuntimeError(f"the server exited during its visit: {process.returncode}")


def served_mixed(directory, limit, config):
    binary = gate.VERIFIED / "codec-ninfer-serve"
    # The ranked split releases most added codecs of this pack; layer-balanced releases few layers.
    # It puts nearly all MXB3 records on one R9700, so the server must have every added codec on the
    # R9700s together. `mixed-swapped` ran each of them on each card.
    extra = ("--expert-pair-split", "ranked", "--expert-primary-pins", "none")
    with server(directory, limit, binary, config, "/mixed.ninfer", extra) as (
        log,
        ready,
        owners,
        deadline,
    ):
        offset = ready
        records = added_codec_records(owners)
        require_on_helpers(records)
        for panel in ("code", "prose"):
            results = gate.wave(panel, 4, 256, "codec-mixed", deadline)
            offset, _ = gate.records(log, offset, len(results), deadline)
    return {"placement": owners, "added_codec_records": records}


def speed_visit(directory, limit, config, arm):
    binary = gate.VERIFIED / f"{arm}-ninfer-serve"
    with server(directory, limit, binary, config) as (log, ready, owners, deadline):
        offset, cells = ready, {}
        for cell in SPEED_CELLS:
            # Both builds log settlement times, which this function calls the main format.
            offset, cells[cell.name] = gate.measure_cell(cell, 0, "main", log, offset, deadline)
    return {"arm": arm, "placement": owners, "cells": cells}


def require_same_placement(placements):
    """Require one placement of the production pack by both builds."""
    if len({json.dumps(values["digests"]) for values in placements}) == 1:
        return
    usable = [values["usable_bytes"] for values in placements]
    cause = (
        "the usable bytes differ too, which alone can change the plan"
        if len({json.dumps(values) for values in usable}) != 1
        else "with equal usable bytes, so the planner or the inventory changed"
    )
    raise RuntimeError(f"the builds place the production pack differently, {cause}: {usable}")


def compare(visits):
    """Require one placement in both builds and no large loss in the full-width round time."""
    require_same_placement([visit["placement"] for visit in visits])
    result = {}
    for cell in SPEED_CELLS:
        times = {arm: [] for arm in BUILDS}
        for visit in visits:
            times[visit["arm"]].append(math.log(visit["cells"][cell.name]["round_forward_ms"]))
        loss = math.expm1(
            sum(times["codec"]) / len(times["codec"]) - sum(times["base"]) / len(times["base"])
        )
        result[cell.name] = {"round_time_change_pct": 100 * loss}
        if 100 * loss > LARGEST_LOSS_PCT:
            raise RuntimeError(f"{cell.name}: rounds are {100 * loss:.1f}% slower than the base")
    return result


def served_part(steps, config):
    mixed = steps.run("served-mixed", lambda *a: served_mixed(*a, config))
    visits = [
        steps.run(f"visit-{index}", lambda *a, arm=arm: speed_visit(*a, config, arm))
        for index, arm in enumerate(ARM_ORDER)
    ]
    steps.finish()
    return {"served": mixed, "uniform": compare(visits)}


def require_full_helpers(console, owners):
    """Require the lowered margin and both R9700s filled up to it; return their unfilled bytes."""
    margin = re.search(r"^deepseek helper margin bytes=(\d+)$", console, re.MULTILINE)
    if margin is None or int(margin[1]) != HELPER_MARGIN_MIB << 20:
        raise RuntimeError("the server did not report the lowered helper margin")
    _, *usable = owners["usable_bytes"]
    _, hot, cold, *mirrors = owners["durable_and_mirror_bytes"]
    unfilled = [
        size - durable - mirror
        for size, durable, mirror in zip(usable, (hot, cold), mirrors, strict=True)
    ]
    if not all(0 <= size <= LARGEST_UNFILLED_BYTES for size in unfilled):
        raise RuntimeError(f"an R9700 is not full: {unfilled} bytes are free")
    return unfilled


def service_memory(console):
    """The R9700s' lowest free memory in service; fail if they took more than their reserve."""
    lines = [tuple(map(int, row[1:])) for row in SERVICE_LINE.findall(console)]
    if not lines:
        raise RuntimeError("the server did not report the R9700s' memory in service")
    if any(growth > headroom for _, _, growth, headroom in lines):
        raise RuntimeError("an R9700 took more memory in service than its reserve holds")
    return {
        "lowest_free_bytes": min(free for _, free, _, _ in lines),
        "largest_growth_bytes": max(growth for _, _, growth, _ in lines),
        "widest_round_tokens": max(tokens for tokens, *_ in lines),
    }


def full_load(deadline):
    """Fill 12 and 16 lanes, then read a prompt near the context limit while 15 lanes decode."""
    for lanes in (12, 16):
        gate.wave("prose", lanes, 384, f"margin-{lanes}", deadline)
    small = cand.count_tokens(cand.long_messages("margin", 2000), deadline)
    per_line = (cand.count_tokens(cand.long_messages("margin", 12000), deadline) - small) / 10000
    lines = 2000 + round((cand.LONG_TOKENS - small) / per_line)
    with ThreadPoolExecutor(1) as pool:
        beside = pool.submit(gate.wave, "prose", 15, 2048, "margin-beside", deadline)
        long = cand.chat(cand.long_messages("margin", lines), 120, deadline)
        beside.result()
    if long["status"] != 200 or long["prompt_tokens"] < cand.LONG_RANGE[0]:
        raise RuntimeError(f"the long prompt did not run at its length: {long}")
    missing = [phrase for _, phrase, _ in cand.NEEDLES if phrase not in long["text"]]
    if missing:
        raise RuntimeError(f"the answer to the long prompt lacks {missing}")
    return {key: long[key] for key in ("prompt_tokens", "ttft_s")}


def margin_step(directory, limit, config, load):
    """Start the synthetic pack, whose record copies fill both R9700s, and run one wave or all."""
    extra = (
        *("--expert-pair-split", "layer-balanced", "--expert-primary-pins", "none"),
        *("--expert-helper-margin", str(HELPER_MARGIN_MIB)),
    )
    console = directory / "console.log"
    with server(
        *(directory, limit, gate.VERIFIED / "codec-ninfer-serve", config, "/mixed.ninfer", extra),
        draft=WIDEST_DRAFT,
        context=cand.MAX_CONTEXT,
    ) as (_, _, owners, deadline):
        unfilled = require_full_helpers(console.read_text(), owners)
        gate.wave("code", 4, 128, "margin", deadline)
        long = full_load(deadline) if load else None
    value = {"placement": owners, "unfilled_bytes": unfilled, "long_prompt": long}
    return value | service_memory(console.read_text())


def margin_part(steps, config):
    return {
        name: steps.run(name, lambda *a, load=load: margin_step(*a, config, load))
        for name, load in (
            ("margin-start-0", False),
            ("margin-start-1", False),
            ("margin-load", True),
        )
    }


def worker(part, root=Path("/ab")):
    started = time.monotonic()
    os.umask(0o022)
    for lock in PART_LOCKS[part]:
        if not os.path.samestat(os.fstat(gate.FDS[lock]), Path(f"/locks/{lock}").stat()):
            raise RuntimeError(f"GPU lock {lock} was not inherited")
    # Children keep only this part's locks open.
    gate.FDS = tuple(gate.FDS[lock] for lock in PART_LOCKS[part])
    config = json.loads((root / "plan.json").read_text())
    verify_inputs(config, part)
    output = Path(tempfile.mkdtemp(prefix=f"{part}-", dir=root))
    output.chmod(0o755)
    run = {
        "primary": primary_part,
        "pairs": pairs_part,
        "racecheck": racecheck_part,
        "helper": helper_part,
        "program": program_part,
        "served": served_part,
        "margin": margin_part,
    }[part]
    steps = Steps(part, root, output)
    result = run(steps, config)
    steps.finish()
    atomic_json(root / f"{part}.json", {"status": "measured", "result": result})
    print(f"{part} finished in {(time.monotonic() - started) / 60:.1f} min", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="print the containers and times")
    mode.add_argument(
        "--seal", action="store_true", help="CPU only: hash the inputs, write the plan"
    )
    mode.add_argument("--execute", action="store_true", help="run --only's part on the GPUs")
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument(
        "--compare",
        action="store_true",
        help="CPU only: judge the logits of a finished program part",
    )
    mode.add_argument(
        "--adopt", action="store_true", help=f"CPU only: take over --only's part of {ADOPTED_BUILD}"
    )
    parser.add_argument("--only", choices=PARTS)
    parser.add_argument("--build", choices=tuple(CODEC_BUILDS), default=BUILDS["codec"].name)
    args = parser.parse_args()
    if args.build != BUILDS["codec"].name:
        select_build(args.build)
    if (args.execute or args.worker or args.adopt) and args.only is None:
        parser.error("--only is required")

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, stop)
    if args.worker:
        worker(args.only)
        return
    os.umask(0o077)
    try:
        if args.seal:
            ROOT.mkdir(parents=True, exist_ok=True)
            path = ROOT / "plan.json"
            config = seal()
            if path.exists() and json.loads(path.read_text()) != config:
                raise RuntimeError("another plan is sealed here; archive it first")
            atomic_json(path, config)
            print(path)
        elif args.compare:
            compare_logits(ROOT)
        elif args.adopt:
            adopt(args.only)
        elif args.execute:
            execute(args.only)
        else:
            config = json.loads((ROOT / "plan.json").read_text())
            parts = [args.only] if args.only else list(PARTS)
            report = {
                part: {
                    "estimate_min": minutes(part)[0],
                    "backstop_min": minutes(part)[1],
                    "steps": {name: vars(limit) for name, limit in STEPS[part].items()},
                    "locks": [str(gate.LOCKS[lock]) for lock in PART_LOCKS[part]],
                    "docker": launch_argv(config, part),
                }
                for part in parts
            }
            print(json.dumps(report, indent=2))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"DeepSeek codec gate: {error}\n")


if __name__ == "__main__":
    main()
