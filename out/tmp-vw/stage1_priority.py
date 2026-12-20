"""Exec a GPU-driving command with best-effort CPU and I/O priority."""

import os
import resource
import subprocess as sp
import sys
from pathlib import Path

GPU_NICE = -5


def warn(message):
    print(f"Warning: {message}", file=sys.stderr, flush=True)


def set_gpu_nice():
    try:
        os.setpriority(os.PRIO_PROCESS, 0, GPU_NICE)
    except OSError:
        pass
    else:
        print(f"GPU worker using nice {GPU_NICE}", file=sys.stderr, flush=True)
        return

    try:
        inherited = os.getpriority(os.PRIO_PROCESS, 0)
    except OSError as error:
        warn(f"cannot read inherited GPU niceness; leaving it unchanged: {error}")
        return
    try:
        soft_limit, _ = resource.getrlimit(resource.RLIMIT_NICE)
    except (OSError, ValueError):
        soft_limit = 0
    # Linux expresses the lowest permitted nice as 20 minus the soft limit. A zero
    # limit permits no increase in priority, but leaving the inherited value needs no permission.
    floor = -20 if soft_limit == resource.RLIM_INFINITY else 20 - soft_limit
    for nice in range(max(GPU_NICE + 1, floor), inherited):
        try:
            os.setpriority(os.PRIO_PROCESS, 0, nice)
        except OSError:
            continue
        warn(f"GPU nice {GPU_NICE} refused; using nice {nice}")
        return
    warn(f"GPU nice {GPU_NICE} refused; using inherited nice {inherited}")


def gpu_command(command, *, quiet=False):
    return [sys.executable, Path(__file__).resolve(), "quiet" if quiet else "inherit", *command]


def main(quiet, command):
    set_gpu_nice()
    try:
        if os.sched_getscheduler(0) != os.SCHED_OTHER:
            os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
    except OSError as error:
        warn(f"cannot set GPU worker scheduler to SCHED_OTHER: {error}")
    try:
        sp.run(["ionice", "-c", "2", "-n", "4", "-p", str(os.getpid())], check=True, timeout=2)
    except (OSError, sp.SubprocessError) as error:
        warn(f"cannot set GPU worker I/O priority: {error}")
    if quiet:
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), 2)
    os.execvp(command[0], command)


if __name__ == "__main__":
    main(sys.argv[1] == "quiet", sys.argv[2:])
