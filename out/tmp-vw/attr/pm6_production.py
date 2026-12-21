"""Production-side PM6 interlock. Never use fuser output as a kill list."""

import json
import os
import re
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

from pm6_handoff import (
    CONTAINER_LABEL,
    DOCKER,
    HANDOFF,
    HANDOFF_START,
    IDENTITIES,
    LOCKS,
    PRODUCTION,
    START,
    StopRun,
    container_ids,
    kfd_idle,
    locks,
    nvidia_idle,
    query,
    same_pid,
    verify_handoff,
)
from pm6_schedule import finish, unit_empty


def read_inventory(path):
    record = json.loads(path.read_text())
    uid = os.getuid()
    worker_slice = f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service/app.slice"
    if (
        record["window"] != START
        or record["boot_id"] != Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        or record["worker_slice"] != worker_slice
        or record["container_labels"] != [CONTAINER_LABEL]
        or not isinstance(record["container_ids"], list)
        or any(not re.fullmatch(r"[0-9a-f]{64}", cid) for cid in record["container_ids"])
        or any(
            not re.fullmatch(r"ninfer-pm6-[a-z-]+-[0-9a-f]{32}\.service", unit)
            for unit in record["units"]
        )
    ):
        raise StopRun("unexpected PM6 identity record")
    identities = [record["driver"], record["keeper"]]
    identities.extend(entry["launcher"] for entry in record["units"].values() if entry["launcher"])
    if any(
        type(identity[key]) is not int or identity[key] <= 0
        for identity in identities
        for key in ("pid", "start_ticks", "pgid")
    ):
        raise StopRun("invalid PM6 process identity")
    return record


def inspect_locks(paths):
    for path in paths:
        result = subprocess.run(
            ["fuser", str(path)], capture_output=True, text=True, timeout=2, check=False
        )
        pids = result.stdout.split()
        if (
            result.returncode not in (0, 1)
            or (result.returncode == 1 and (pids or result.stderr))
            or (result.returncode == 0 and not pids)
            or any(not pid.isdecimal() for pid in pids)
        ):
            raise StopRun(f"inconclusive fuser result for {path}: {result.stderr.strip()}")
        print(f"fuser {path}: {' '.join(pids) or 'no visible openers'}", flush=True)


def kill_pid(identity, deadline):
    # Open the pidfd before checking start ticks, so a later PID reuse cannot redirect KILL.
    pid = identity["pid"]
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        return
    try:
        if not same_pid(identity):
            return
        try:
            signal.pidfd_send_signal(fd, signal.SIGKILL)
        except ProcessLookupError:
            return
        if not select.select([fd], [], [], max(0, deadline - time.time()))[0]:
            raise StopRun(f"PM6 PID {pid} did not exit")
    finally:
        os.close(fd)


def wait_until(when):
    while (remaining := when - time.time()) > 0:
        time.sleep(min(1, remaining))


def handoff(command, *, dry_run=False, identities=IDENTITIES, paths=LOCKS):
    if not dry_run and not HANDOFF_START <= time.time() < PRODUCTION:
        raise StopRun("invoke the production interlock between 09:16 and 09:20 CST")
    record = read_inventory(identities)
    inspect_locks(paths)
    if dry_run:
        print(json.dumps(record, indent=2), flush=True)
        print(
            "Would stop only matching PM6 processes, owned units and recorded container IDs; "
            "wait for the keeper, lock in order, and verify both vendors. Nothing killed or started."
        )
        return

    # Let PM6's normal TERM/KILL, report and driver verification finish before taking over.
    wait_until(HANDOFF)
    kill_pid(record["driver"], PRODUCTION)
    # With the driver gone, reread its final publications before targeting anything else.
    record = read_inventory(identities)
    worker_slice = Path(record["worker_slice"])
    for unit, entry in record["units"].items():
        if entry["launcher"] is not None:
            kill_pid(entry["launcher"], PRODUCTION)
        finish(unit, worker_slice / unit, None, PRODUCTION, sys.stderr)
    owned = set(record["container_ids"])
    if owned:
        for cid in sorted(container_ids(PRODUCTION) & owned):
            query([*DOCKER, "rm", "--force", cid], PRODUCTION)

    # Do not signal the keeper or any fuser opener. The keeper releases on its own by 09:19.
    # Lock acquisition is the interlock, not the fuser listing; retain both through exec.
    with locks(paths, PRODUCTION) as lock_files:
        wait_until(PRODUCTION)
        verify_handoff(
            lambda limit: all(
                unit_empty(unit, worker_slice / unit, limit, sys.stderr) for unit in record["units"]
            ),
            lambda limit: (
                not (
                    container_ids(limit, label=CONTAINER_LABEL)
                    or (owned and container_ids(limit) & owned)
                )
            ),
            nvidia_idle,
            kfd_idle,
            PRODUCTION + 15,
        )
        for lock in lock_files:
            os.set_inheritable(lock.fileno(), True)
        os.execvp(command[0], command)


def main(args):
    if args == ["--dry-run"]:
        dry_run, command = True, []
    elif len(args) > 1 and args[0] == "--":
        dry_run, command = False, args[1:]
    else:
        print("usage: pm6-handoff.sh --dry-run | -- PRODUCTION_COMMAND [ARG ...]", file=sys.stderr)
        return 2
    try:
        handoff(command, dry_run=dry_run)
        return 0
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        StopRun,
        subprocess.SubprocessError,
    ) as exc:
        print(f"PM6 production interlock: DO NOT START: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main(sys.argv[1:]))
