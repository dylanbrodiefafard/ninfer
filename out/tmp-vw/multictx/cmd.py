"""Print the docker command (JSON argv) for one multi-context arm, derived from the 4b container.

The command reuses the step 5 runner resources (image, build volume, Engram, devices, nice
limit, network none, Python), but takes an explicit superset and mounts the private screen root
read-write for worker.py instead of the 4b inputs.

usage: cmd.py ROOT ARM PROFILE --superset PATH [--name NAME] [--cpu-check] [--write]
              [-- WORKER_ARGS...]
ROOT must be a real directory inside the private store; it is checked before anything is
written. With --write, save a Docker create command to ROOT/arms/cmd-ARM-<time>.json (0600),
with a unique cidfile; print its command path, cidfile path and name as a JSON array.
The launcher starts that ID separately and owns its removal. Without --write, print a
self-contained Docker run command. --cpu-check uses 4b's CPU container form
(runc, NVIDIA_VISIBLE_DEVICES=void, empty GPU visibility, no devices) and runs worker.py --check.
"""

import argparse
import json
import sys
import time
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
TMPVW = HERE.parent
sys.path.insert(0, str(TMPVW))
sys.path.insert(0, str(HERE))
import common as c  # noqa: E402
import max_profile as mp  # noqa: E402

GPU_ENV = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")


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
    p.add_argument("--superset", type=Path, required=True, help="path to the campaign pack")
    p.add_argument("--name")
    p.add_argument("--cpu-check", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args(argv)
    args.root = c.private_dir(args.root)
    c.safe_key(args.arm)
    superset = args.superset.resolve()
    if not superset.is_file():
        p.error("--superset must name an existing file")
    image = mp.runner_image(Namespace(image=mp.C2_IMAGE))
    work = args.root / "work"
    c.private_dir(work / "tmpdir", create=True)
    arms = c.private_dir(args.root / "arms", create=True)
    cmd = mp.container_command(5, work, True, build=mp.C2_BUILD, image=image, superset=superset)
    docker, python = cmd[:-2], cmd[-2]
    out = []
    i = 0
    while i < len(docker):
        if args.cpu_check and docker[i] in ("--device", "--group-add"):
            i += 2
            continue
        if args.cpu_check and docker[i] == "-e" and docker[i + 1].split("=")[0] in GPU_ENV:
            out += ["-e", docker[i + 1].split("=")[0] + "="]
            i += 2
            continue
        if args.cpu_check and docker[i] == "--ulimit" and docker[i + 1] == "core=0":
            # 4b's CPU form: the build image has no libcuda alias without CDI.
            out += ["--runtime=runc", "-e", "NVIDIA_VISIBLE_DEVICES=void"]
        out.append(docker[i])
        i += 1
    name = args.name or f"multictx-{args.arm}"
    head = [
        "docker",
        *(["create"] if args.write else ["run", "--rm"]),
        *out[2:-1],
        "-v",
        f"{HERE}:/multictx:ro",
        "-v",
        f"{args.root}:{args.root}:rw",
        "--name",
        name,
        image,
    ]
    if args.write:
        launch = f"{args.arm}-{time.time_ns()}"
        cidfile = c.private_file(arms, f"cid-{launch}")
        if cidfile.exists():
            raise c.RowError("cidfile_exists")
        head.insert(2, f"--cidfile={cidfile}")
    worker = [
        python,
        "/multictx/worker.py",
        str(args.root),
        args.arm,
        args.profile,
        str(mp.ENGRAM),
        mp.C2_BUILD,
    ]
    if args.cpu_check:
        worker.append("--check")
    command = json.dumps(head + worker + extra)
    if args.write:
        target = c.private_file(arms, f"cmd-{launch}.json")
        c.write_private(target, command)
        print(json.dumps([str(target), str(cidfile), name]))
    else:
        print(command)


if __name__ == "__main__":
    try:
        main()
    except c.RowError as error:
        raise SystemExit(f"refused: {error.reason}") from None
