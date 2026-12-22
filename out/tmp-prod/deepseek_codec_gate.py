#!/usr/bin/env python3
"""Qualify per-plane expert codecs on every card, for one deepseek-1214-codec build.

Three parts, each under only the GPU locks it needs, so the first two can run side by side:
  primary  RTX 5090: every codec pair family against the CPU oracle, and racecheck
  helper   both R9700s: the codecs with gfx1201 kernels against the CPU oracle
  pair     all three: the synthetic mixed pack end to end, then the production pack against the
           base build (same placement, decode speed)

--seal runs on the CPU and hashes the build and packs once; the GPU parts then only compare file
stamps. A finished step is not repeated when a part is rerun.
"""

import argparse
import fcntl
import json
import math
import os
import re
import signal
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import deepseek_balance_gate as balance
import deepseek_main_gate as gate
from deepseek_main_gate import Cell
from engram_ab_worker import atomic_json

ROOT = gate.CHECKOUT / "out/tmp-prod/deepseek-1214-codec-gate"
WORKTREE = gate.CHECKOUT / "out/worktrees/deepseek-1214-codec"
MIXED = WORKTREE / "out/tmp-codec/full/mixed.ninfer"
PANELS = gate.CHECKOUT / "out/sol/deepseek-v41/s7b/panels"
BUILDS = {"base": Path("/build/deepseek-1214-balance"), "codec": Path("/build/deepseek-1214-codec")}
CUDA_TEST = "tests/ninfer_iq_clamped_experts_test"
HIP_TEST = "tests/ninfer_iq_clamped_experts_helper_test"
P5 = "src/targets/deepseek_v4_1_flash/ninfer_deepseek_v4_1_flash_p5"
BINARIES = {
    "base": (gate.SERVER,),
    "codec": (gate.SERVER, CUDA_TEST, HIP_TEST, P5),
}
# The Op tests and compute-sanitizer need the toolchain image; the pair part runs in production's.
TOOL_IMAGE = "local/ninfer-builder:dual-gpu"
HELPER_UUIDS = ("GPU-61cf1f37e8b26ed6", "GPU-c2146e1b61370523")
RENDER_NODES = ("/dev/dri/renderD128", "/dev/dri/renderD129")
# Estimated and maximum minutes once the part holds its locks.
PARTS = {"primary": (4, 7), "helper": (4, 7), "pair": (15, 18)}
# Indices into gate.LOCKS: the 5090 queue and the R9700s.
PART_LOCKS = {"primary": (0,), "helper": (1,), "pair": (0, 1)}
LANES = 12
KV_TOKENS = "2970000"
FIXED_DRAFT = "2"
ARM_ORDER = ("base", "codec", "codec", "base")
SPEED_CELLS = (Cell("code", 1, 1, 288, 128), Cell("code", 8, 1, 288, 128))
# ABBA over two visits per arm only screens for a large loss.
LARGEST_LOSS_PCT = 5
CODEC_LINE = re.compile(r"^deepseek decomp codec .*$", re.MULTILINE)
ENTRY = """
for lock in /locks/*; do
  case $lock in */0) exec 8<$lock; flock -n -E 75 8;; */1) exec 9<$lock; flock -n -E 75 9;; esac
done
cap=$1
shift
exec timeout --foreground --kill-after=20s "$cap" \
  python3 -B /gate/deepseek_codec_gate.py --worker "$@"
"""


def gate_sources():
    here = Path(__file__).resolve().parent
    return balance.gate_sources() | {
        name: gate.digest(here / name) for name in (Path(__file__).name, "deepseek_balance_gate.py")
    }


def stamp(path):
    """Identify an unchanged file: a rewrite in place changes its modification time."""
    value = Path(path).stat()
    return [value.st_size, value.st_mtime_ns, value.st_ino]


def seal():
    checks = json.loads(gate.MANIFEST.read_text())
    argv = checks["server_argv"]
    if checks["pack"] != gate.PACK or argv[1] != checks["artifact_path"]:
        raise RuntimeError("unexpected production manifest")
    head = gate.run("git", "-C", WORKTREE, "rev-parse", "HEAD")
    revision = gate.run(
        "docker", "exec", gate.BUILDER, "cat", str(BUILDS["codec"] / "source-revision")
    )
    if revision != head or gate.run("git", "-C", WORKTREE, "status", "--porcelain", "-uno"):
        raise RuntimeError("the build is not of the worktree's committed head")
    binaries = {}
    for arm, paths in BINARIES.items():
        hashes = gate.run(
            *("docker", "exec", gate.BUILDER, "sha256sum"),
            *(str(BUILDS[arm] / path) for path in paths),
        ).split()[::2]
        binaries[arm] = dict(zip(paths, hashes, strict=True))
    # Today's packs must run the base build's kernels; the check prints what changed.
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
    }
    hashes = {name: gate.digest(path) for name, path in files.items()}
    for name in ("artifact", "engram"):
        if hashes[name] != checks[f"{name}_sha256"]:
            raise RuntimeError(f"the {name} differs from production's")
    return {
        "version": 1,
        "source_revision": revision,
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


def launch_argv(config, part):
    def bind(host, inside, mode=",readonly"):
        return ["--mount", f"type=bind,src={host},dst={inside}{mode}"]

    argv = [
        *("docker", "run", "--rm", "--init", "--name", f"ninfer-deepseek-codec-{part}"),
        *("--network", "none", "--pull=never", "--entrypoint", "/bin/sh", "--cap-add", "SYS_NICE"),
        *("--ulimit", "core=0:0", "--ulimit", "memlock=-1:-1", "--ulimit", "nice=30:30"),
        *("--tmpfs", f"{gate.VERIFIED}:rw,exec,nosuid,mode=0700,size=1g"),
    ]
    if part != "helper":
        argv += ["--device", f"nvidia.com/gpu={gate.GPU}", "-e", f"CUDA_VISIBLE_DEVICES={gate.GPU}"]
    if part != "primary":
        argv += ["--group-add", "993", "--device", "/dev/kfd"]
        for node in RENDER_NODES:
            argv += ["--device", node]
        argv += ["-e", f"ROCR_VISIBLE_DEVICES={','.join(HELPER_UUIDS)}"]
    for build in BUILDS.values():
        volume = f"type=volume,src={gate.VOLUME},dst={build},volume-subpath={build.name}"
        argv += ["--mount", f"{volume},volume-nocopy,readonly"]
    for lock in PART_LOCKS[part]:
        argv += bind(gate.LOCKS[lock], f"/locks/{lock}")
    argv += [*bind(Path(__file__).resolve().parent, "/gate"), *bind(ROOT, "/ab", "")]
    if part == "pair":
        argv += [
            *bind(config["files"]["artifact"]["path"], config["argv"][1]),
            *bind(config["files"]["engram"]["path"], config["engram"]),
            *bind(config["files"]["mixed"]["path"], "/mixed.ninfer"),
            *bind(PANELS, "/panels"),
        ]
    image = config["image"] if part == "pair" else TOOL_IMAGE
    return [*argv, image, "-ec", ENTRY, "sh", str(60 * PARTS[part][1]), f"--only={part}"]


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
            code = subprocess.run(launch_argv(config, part), check=False).returncode
            if code == 75:
                time.sleep(5)
            elif code != 0 or not receipt.is_file():
                raise RuntimeError(f"{part} stopped ({code}); see {ROOT}. Rerun to resume")
    print(receipt)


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
    if part == "pair":
        inside = {
            "artifact": config["argv"][1],
            "engram": config["engram"],
            "mixed": "/mixed.ninfer",
        }
        for name, path in inside.items():
            if stamp(path) != config["files"][name]["stamp"]:
                raise RuntimeError(f"the {name} file changed after sealing")


def step(root, name, action):
    """Run a step once and keep its result for a resumed part."""
    receipt = root / f"step-{name}.json"
    if not receipt.is_file():
        started = time.monotonic()
        value = action()
        atomic_json(receipt, {"seconds": round(time.monotonic() - started, 1), "result": value})
        print(f"{name}: {time.monotonic() - started:.0f} s", flush=True)
    return json.loads(receipt.read_text())


def command(output, name, argv, deadline, **env):
    gate.check_memory()
    log = output / f"{name}.log"
    print(f"{name}: {log}", flush=True)
    with gate.workload([str(item) for item in argv], log, env=os.environ | env) as process:
        code = process.wait(timeout=gate.remaining(deadline))
    if code != 0:
        raise RuntimeError(f"{name} failed ({code}): {log}")
    return log.read_text()


def op_cases(console):
    """Return the case count of an Op test, which must have run some and failed none."""
    counts = re.search(r"^(\d+) cases, (\d+) failed$", console, re.MULTILINE)
    if counts is None or int(counts[1]) == 0 or int(counts[2]) != 0:
        raise RuntimeError("the Op test did not report passing cases")
    return int(counts[1])


def primary_part(root, output, _config, deadline):
    test = gate.VERIFIED / f"codec-{Path(CUDA_TEST).name}"

    def racecheck():
        argv = ["compute-sanitizer", "--tool", "racecheck", "--error-exitcode", "1"]
        return op_cases(command(output, "racecheck", [*argv, test, "--mixed-sanitizer"], deadline))

    return {
        "oracle": step(
            root,
            "cuda-oracle",
            lambda: op_cases(command(output, "cuda", [test, "--mixed"], deadline)),
        ),
        "racecheck": step(root, "cuda-racecheck", racecheck),
    }


def helper_part(root, output, _config, deadline):
    test = gate.VERIFIED / f"codec-{Path(HIP_TEST).name}"

    def oracle(card, *options):
        name = f"hip-{card}{''.join(options)}"
        return op_cases(
            command(output, name, [test, *options], deadline, HIP_VISIBLE_DEVICES=str(card))
        )

    return {
        "mixed": [
            step(root, f"hip-mixed-{card}", lambda c=card: oracle(c, "--mixed")) for card in (0, 1)
        ],
        "homogeneous": step(root, "hip-homogeneous", lambda: oracle(0)),
    }


def program_run(output, config, pins, deadline):
    """Run the P5 numerical checks and replay every copied packet from fresh artifact records."""
    name = f"p5-pins-{pins}"
    report = output / f"{name}.json"
    console = command(
        output,
        name,
        [
            gate.VERIFIED / f"codec-{Path(P5).name}",
            *("--weights", "/mixed.ninfer", "--engram-tier", config["engram"]),
            *("--expert-profile", "decomp", "--expert-primary-pins", pins),
            *("--pair-placement", "layer-balanced", "--check-stocked-copies"),
            *("--expert-helper-pci", gate.HELPERS[0], "--expert-helper-pci", gate.HELPERS[1]),
            *("--prefill-mode", "replay", "--kv-capacity", KV_TOKENS, "--lanes", LANES),
            *("--prompt", 256, "--steps", 8, "--speed-rounds", 0, "--out", report),
            *(f"/panels/p{lane:02}.json" for lane in range(LANES)),
        ],
        deadline,
    )
    if json.loads(report.read_text())["mixed_inventory"] is not True:
        raise RuntimeError("the synthetic pack was not loaded as a typed inventory")
    return {"placement": placement(console), "report": report.name}


def placement(console):
    values = balance.owner_map(console)
    values["codecs"] = CODEC_LINE.findall(console)
    return values


@contextmanager
def server(output, binary, config, deadline, artifact=None, extra=()):
    """Start one build at a fixed draft; yield its telemetry log, offset and placement."""
    gate.check_memory()
    output.mkdir()
    log = output / "speculation.jsonl"
    argv = [str(binary), *config["argv"][1:], *extra]
    if artifact is not None:
        argv[1] = artifact
    argv.remove("--adaptive-draft")
    argv += ["--draft-tokens", FIXED_DRAFT]
    for key, value in {
        "--host": "127.0.0.1",
        "--speculation-log": str(log),
        "--expert-route-profile": str(output / "routes.json"),
        "--request-log-jsonl": str(output / "requests.jsonl"),
    }.items():
        argv[argv.index(key) + 1] = value
    env = {k: v for k, v in os.environ.items() if not k.startswith("NINFER_DEEPSEEK_")}
    console = output / "server.log"
    print(f"Starting {binary.name}: {output}", flush=True)
    limit = min(deadline, time.monotonic() + 5 * 60)
    with gate.workload(["nice", "-n", "-10", *argv], console, env=env) as process:
        gate.ready(process, limit)
        offset, _ = gate.records(log, 0, 1, min(deadline, time.monotonic() + 10))
        yield log, offset, placement(console.read_text())
        if process.poll() is not None:
            raise RuntimeError(f"the server exited during its visit: {process.returncode}")


def served_mixed(output, config, deadline):
    binary = gate.VERIFIED / "codec-ninfer-serve"
    extra = ("--expert-pair-split", "layer-balanced", "--expert-primary-pins", "none")
    with server(output / "mixed", binary, config, deadline, "/mixed.ninfer", extra) as (
        log,
        ready,
        owners,
    ):
        offset = ready
        for panel in ("code", "prose"):
            limit = min(deadline, time.monotonic() + 60)
            results = gate.wave(panel, 4, 256, "codec-mixed", limit)
            offset, _ = gate.records(log, offset, len(results), limit)
    return {"placement": owners}


def speed_visit(output, config, arm, visit, deadline):
    binary = gate.VERIFIED / f"{arm}-ninfer-serve"
    with server(output / f"visit-{visit}-{arm}", binary, config, deadline) as (log, ready, owners):
        offset, cells = ready, {}
        for cell in SPEED_CELLS:
            # Both builds log settlement times, which this function calls the main format.
            offset, cells[cell.name] = gate.measure_cell(cell, 0, "main", log, offset, deadline)
    return {"arm": arm, "placement": owners, "cells": cells}


def compare(visits):
    """Require one placement in both builds and no large loss in the full-width round time."""
    if len({json.dumps(visit["placement"]["digests"]) for visit in visits}) != 1:
        raise RuntimeError("the production pack is placed differently from the base build")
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


def pair_part(root, output, config, deadline):
    programs = {
        pins: step(root, f"program-{pins}", lambda p=pins: program_run(output, config, p, deadline))
        for pins in ("none", "auto")
    }
    mixed = step(root, "served-mixed", lambda: served_mixed(output, config, deadline))
    visits = [
        step(
            root,
            f"visit-{index}",
            lambda i=index, a=arm: speed_visit(output, config, a, i, deadline),
        )["result"]
        for index, arm in enumerate(ARM_ORDER)
    ]
    return {"programs": programs, "served": mixed, "uniform": compare(visits)}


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
    run = {"primary": primary_part, "helper": helper_part, "pair": pair_part}[part]
    deadline = started + 60 * PARTS[part][1] - 30
    atomic_json(root / f"{part}.json", {"status": "measured"} | run(root, output, config, deadline))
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
    parser.add_argument("--only", choices=PARTS)
    args = parser.parse_args()
    if (args.execute or args.worker) and args.only is None:
        parser.error("--only is required")
    if args.worker:

        def stop(signum, _frame):
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, stop)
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
        elif args.execute:
            execute(args.only)
        else:
            config = json.loads((ROOT / "plan.json").read_text())
            parts = [args.only] if args.only else list(PARTS)
            report = {
                part: {
                    "estimate_min": PARTS[part][0],
                    "cap_min": PARTS[part][1],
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
