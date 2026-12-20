"""Print the docker command (JSON argv) for one multi-context arm, derived from the 4b container.

The command reuses max_profile.container for step 5 (same image, build volume, superset,
Engram, devices, nice limit, network none, Python), swaps the worker for worker.py and mounts the
private screen root read-write instead of the 4b inputs.

usage: cmd.py ROOT ARM PROFILE [--superset PATH] [--name NAME] [--cpu-check] [--write]
              [-- WORKER_ARGS...]
ROOT must be a real directory inside the private store; it is checked before anything is
written. With --write the command is written atomically (0600) to ROOT/arms/cmd-ARM.json, the
container gets `--cidfile ROOT/arms/cid-ARM-<time>` (its immutable ID for teardown), the
directories ROOT/work and ROOT/work/tmpdir are created or narrowed to 0700, and the two paths are
printed as `CMD CIDFILE`; without it the JSON argv is printed. --cpu-check uses 4b's CPU container form
(runc, NVIDIA_VISIBLE_DEVICES=void, empty GPU visibility, no devices) and runs worker.py --check.
"""

import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
TMPVW = HERE.parent
sys.path.insert(0, str(TMPVW))
sys.path.insert(0, str(HERE))
import common as c  # noqa: E402
import max_profile as mp  # noqa: E402

GPU_ENV = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
SENTINELS = ("/nonexistent-request", "/nonexistent-panel", "/nonexistent-out")


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        extra = argv[argv.index("--") + 1 :]
        argv = argv[: argv.index("--")]
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("arm")
    p.add_argument("profile", choices=("decomp", "cal1"))
    p.add_argument("--superset", type=Path)
    p.add_argument("--name")
    p.add_argument("--cpu-check", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args(argv)
    args.root = c.private_dir(args.root)
    c.safe_key(args.arm)
    c.private_dir(args.root / "work" / "tmpdir", create=True)
    arms = c.private_dir(args.root / "arms", create=True)
    work = TMPVW / f"runs/{mp.C2_CAMPAIGN}/step4-leak"
    binding = json.loads(
        (mp.PRIVATE / "max-leak-max-1214-protected-02-abba/inputs.json").read_text()
    )
    ns = Namespace(
        step=5,
        request=Path(SENTINELS[0]),
        loop_panel=Path(SENTINELS[1]),
        leak_out=Path(SENTINELS[2]),
        image=mp.C2_IMAGE,
        repeats=4,
        prod_kv=2_970_000,
        cal1_kv=2_970_000,
    )
    cmd = mp.container(ns, work, True, image_id=binding["executable"]["image_id"])
    out = []
    i = 0
    while i < len(cmd):
        if cmd[i] == "-v" and cmd[i + 1].split(":")[0] in SENTINELS:
            i += 2
            continue
        if cmd[i] == "-v" and cmd[i + 1] == f"{work}:/qualification:rw":
            out += ["-v", f"{args.root / 'work'}:/qualification:rw"]
            i += 2
            continue
        if cmd[i] == "-v" and cmd[i + 1].endswith(":/input/superset.ninfer:ro") and args.superset:
            out += ["-v", f"{args.superset.resolve(strict=True)}:/input/superset.ninfer:ro"]
            i += 2
            continue
        if args.cpu_check and cmd[i] in ("--device", "--group-add"):
            i += 2
            continue
        if args.cpu_check and cmd[i] == "-e" and cmd[i + 1].split("=")[0] in GPU_ENV:
            out += ["-e", cmd[i + 1].split("=")[0] + "="]
            i += 2
            continue
        if args.cpu_check and cmd[i] == "--ulimit" and cmd[i + 1] == "core=0":
            # 4b's CPU form: the build image has no libcuda alias without CDI.
            out += ["--runtime=runc", "-e", "NVIDIA_VISIBLE_DEVICES=void"]
        out.append(cmd[i])
        i += 1
    cmd = out
    assert f"{args.root / 'work'}:/qualification:rw" in cmd, "qualification mount not found"
    assert any(x.endswith(":/input/superset.ninfer:ro") for x in cmd), "superset mount not found"
    k = cmd.index("/max_gpu.py")
    python = cmd[k - 1]
    build = cmd[cmd.index("--build-dir") + 1]
    engram = cmd[cmd.index("--engram") + 1]
    head = cmd[: k - 1]
    image = head[-1]
    head = [
        *head[:-1],
        "-v",
        f"{HERE}:/multictx:ro",
        "-v",
        f"{args.root}:{args.root}:rw",
        "--name",
        args.name or f"multictx-{args.arm}",
        image,
    ]
    if head[1] == "create":
        head[1] = "run"
        head.insert(2, "--rm")
    cidfile = None
    if args.write:
        import time

        cidfile = c.private_file(arms, f"cid-{args.arm}-{time.time_ns()}")
        if cidfile.exists():
            raise c.RowError("cidfile_exists")
        head.insert(3, f"--cidfile={cidfile}")
    worker = [python, "/multictx/worker.py", str(args.root), args.arm, args.profile, engram, build]
    if args.cpu_check:
        worker.append("--check")
    command = json.dumps(head + worker + extra)
    if args.write:
        target = c.private_file(arms, f"cmd-{args.arm}.json")
        c.write_private(target, command)
        print(target, cidfile)
    else:
        print(command)


if __name__ == "__main__":
    try:
        main()
    except c.RowError as error:
        raise SystemExit(f"refused: {error.reason}") from None
