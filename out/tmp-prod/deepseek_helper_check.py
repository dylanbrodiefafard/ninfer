#!/usr/bin/env python3
"""GPU tests of the expert helper data check in one deepseek-1214-helper-check build.

  op         RTX 5090: the three join Ops against a scalar classification of injected NaN, infinity
             and implausible values, and unchanged sums
  sanitizer  RTX 5090: the pair join under compute-sanitizer memcheck and racecheck
  decode     all cards: NaN scales in one layer of the cold card; a decode round must fail
  engine     all cards: infinite scales in layer 0 of the hot card; two requests must fail with the
             typed error, and no state may reach the RAM or SSD tier
  recheck    all cards: one clean pass over both banks with its times, then one damaged record
  speed      all cards: decode round time against deepseek-1214-c4-v8, ABBA server visits

Each part takes only the GPU locks it needs, without waiting for them, and ends early only when its
output stops for the stall time or at about three times its estimate. `speed` holds TIMED-RUN.
"""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import deepseek_codec_gate as codec
import deepseek_main_gate as gate
from deepseek_codec_gate import Limit

BUILD = Path("/build/deepseek-1214-helper-check")
BASE = Path("/build/deepseek-1214-c4-v8")
ROOT = gate.CHECKOUT / "out/tmp-prod/deepseek-1214-helper-check"
# Any sealed plan of the production pack: it holds the server's arguments, image and file paths.
PLAN = gate.CHECKOUT / "out/tmp-prod/deepseek-1214-c4-v7-gate/plan.json"
HELPER_TEST = "tests/ninfer_deepseek_v4_1_flash_helper_real_test"
PAIR_TEST = "tests/ninfer_iq_pair_mailbox_test"
# Estimates include the model start of about 1.5 minutes. None of these runs has been timed.
LIMITS = {
    "op": Limit(1, 3, 6),
    "sanitizer": Limit(4, 20, 30),
    "decode": Limit(3, 6, 10),
    "engine": Limit(3, 6, 10),
    "recheck": Limit(4, 6, 12),
    "speed": Limit(2.5, 3, 8),
}
PRIMARY_ONLY = ("op", "sanitizer")
MODES = {
    "decode": "--program-partial-fault",
    "engine": "--engine-partial-fault",
    "recheck": "--record-recheck",
}
ENTRY = codec.ENTRY.replace("deepseek_codec_gate.py --worker", Path(__file__).name)


def argument(config, name):
    argv = config["argv"]
    return argv[argv.index(name) + 1] if name in argv else ""


def launch_argv(config, part, visits):
    def bind(host, inside, mode=",readonly"):
        return ["--mount", f"type=bind,src={host},dst={inside}{mode}"]

    locks = (0,) if part in PRIMARY_ONLY else (0, 1)
    argv = [
        *("docker", "run", "--rm", "--init", "--name", f"ninfer-helper-check-{part}"),
        *("--network", "none", "--pull=never", "--entrypoint", "/bin/sh", "--cap-add", "SYS_NICE"),
        *("--ulimit", "core=0:0", "--ulimit", "memlock=-1:-1", "--ulimit", "nice=30:30"),
        *("--tmpfs", f"{gate.VERIFIED}:rw,exec,nosuid,mode=0700,size=1g"),
        *("--device", f"nvidia.com/gpu={gate.GPU}", "-e", f"CUDA_VISIBLE_DEVICES={gate.GPU}"),
    ]
    if 1 in locks:
        argv += ["--group-add", "993", "--device", "/dev/kfd"]
        for node in codec.RENDER_NODES:
            argv += ["--device", node]
        argv += ["-e", f"ROCR_VISIBLE_DEVICES={','.join(codec.HELPER_UUIDS)}"]
        argv += bind(config["files"]["artifact"]["path"], config["argv"][1])
        argv += bind(config["files"]["engram"]["path"], config["engram"])
    for build in (BUILD, BASE):
        volume = f"type=volume,src={gate.VOLUME},dst={build},volume-subpath={build.name}"
        argv += ["--mount", f"{volume},volume-nocopy,readonly"]
    for lock in locks:
        argv += bind(gate.LOCKS[lock], f"/locks/{lock}")
    argv += [*bind(Path(__file__).resolve().parent, "/gate"), *bind(ROOT, "/ab", "")]
    argv += bind(PLAN, "/plan.json")
    limit = LIMITS[part]
    cap = 60 * limit.cap * (visits if part == "speed" else 1) + 120
    image = codec.TOOL_IMAGE if part in PRIMARY_ONLY else config["image"]
    return [*argv, image, "-ec", ENTRY, "sh", str(round(cap)), part, f"--visits={visits}"]


def op(directory, limit, _config, _visits):
    for name in (PAIR_TEST, "tests/ninfer_iq_expert_partition_test", "tests/ninfer_mhc_test"):
        step = directory / Path(name).name
        step.mkdir()
        codec.command([*codec.LINES, BUILD / name], step, limit)


def sanitizer(directory, limit, _config, _visits):
    for tool in ("memcheck", "racecheck"):
        step = directory / tool
        step.mkdir()
        argv = [*codec.LINES, "compute-sanitizer", "--tool", tool, "--error-exitcode", "1"]
        codec.command([*argv, BUILD / PAIR_TEST, "--sanitizer"], step, limit)


def model_test(mode):
    def run(directory, limit, config, _visits):
        temporary = directory / "tmp"
        temporary.mkdir()
        env = {
            "NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS": config["argv"][1],
            "NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM": config["engram"],
            "NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI": gate.HELPERS[0],
            "NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI": gate.HELPERS[1],
            "NINFER_DEEPSEEK_V4_1_FLASH_PROFILE": argument(config, "--expert-profile"),
            "NINFER_DEEPSEEK_V4_1_FLASH_PAIR_SPLIT": argument(config, "--expert-pair-split"),
            "NINFER_DEEPSEEK_V4_1_FLASH_PRIMARY_PINS": argument(config, "--expert-primary-pins"),
            "TMPDIR": str(temporary),
        }
        codec.command([*codec.LINES, BUILD / HELPER_TEST, mode], directory, limit, **env)

    return run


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


PARTS = {
    "op": op,
    "sanitizer": sanitizer,
    **{part: model_test(mode) for part, mode in MODES.items()},
    "speed": speed,
}


def worker(part, visits):
    os.umask(0o022)
    # Children keep only this part's locks open.
    gate.FDS = gate.FDS[: 1 if part in PRIMARY_ONLY else 2]
    config = json.loads(Path("/plan.json").read_text())
    directory = Path(tempfile.mkdtemp(prefix=f"{part}-", dir="/ab"))
    directory.chmod(0o755)
    PARTS[part](directory, LIMITS[part], config, visits)
    print(f"{part}: passed, {ROOT / directory.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("part", choices=PARTS)
    parser.add_argument("--visits", type=int, default=8, help="server visits of speed")
    parser.add_argument("--dry-run", action="store_true", help="print the container command")
    args = parser.parse_args()
    if args.visits < 4 or args.visits % 4 != 0:
        parser.error("--visits must be a multiple of four")
    if Path("/locks").is_dir():
        worker(args.part, args.visits)
        return 0
    argv = launch_argv(json.loads(PLAN.read_text()), args.part, args.visits)
    if args.dry_run:
        print(json.dumps(argv, indent=1))
        return 0
    ROOT.mkdir(mode=0o700, exist_ok=True)
    with codec.timed_run("served" if args.part == "speed" else args.part):
        return subprocess.run(argv, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
