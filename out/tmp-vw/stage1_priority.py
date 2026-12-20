"""Exec a GPU-driving command at absolute nice -5, without inherited idle I/O."""

import os
import subprocess as sp
import sys
from pathlib import Path

GPU_NICE = -5
GPU_PRIORITIES = (GPU_NICE, 0)


def set_gpu_nice():
    try:
        os.setpriority(os.PRIO_PROCESS, 0, GPU_NICE)
    except PermissionError:
        try:
            os.setpriority(os.PRIO_PROCESS, 0, 0)
        except PermissionError:
            inherited = os.getpriority(os.PRIO_PROCESS, 0)
            raise SystemExit(
                f"Cannot run GPU worker at nice -5 or 0 (inherited nice {inherited}); "
                "launch at nice 0 without a positive nice wrapper"
            ) from None
        print("Warning: GPU nice -5 refused; using nice 0", file=sys.stderr, flush=True)


def gpu_command(command, *, quiet=False):
    return [sys.executable, Path(__file__).resolve(), "quiet" if quiet else "inherit", *command]


def is_gpu_priority(pid):
    nice = os.getpriority(os.PRIO_PROCESS, pid)
    policy = os.sched_getscheduler(pid)
    return (policy == os.SCHED_OTHER and nice in GPU_PRIORITIES) or (
        nice == 0 and policy == os.SCHED_IDLE
    )


def main(quiet, command):
    set_gpu_nice()
    if os.sched_getscheduler(0) != os.SCHED_OTHER:
        try:
            os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
        except PermissionError:
            # A hard RLIMIT_NICE below 20 can also prevent leaving SCHED_IDLE at nice 0.
            if os.getpriority(os.PRIO_PROCESS, 0) != 0 or os.sched_getscheduler(0) != os.SCHED_IDLE:
                raise
            print(
                "Warning: GPU worker cannot leave SCHED_IDLE at nice 0", file=sys.stderr, flush=True
            )
    sp.run(["ionice", "-c", "2", "-n", "4", "-p", str(os.getpid())], check=True)
    if quiet:
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), 2)
    os.execvp(command[0], command)


if __name__ == "__main__":
    main(sys.argv[1] == "quiet", sys.argv[2:])
