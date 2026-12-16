"""Run a command in the isolated builder with both host GPU locks inherited."""

import fcntl
import os
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTAINER = "ninfer-builder-dual-gpu"
CONTAINER_HERE = Path("/src/out/worktrees/deepseek-placement/out/tmp-placement-ab")
LOCKS = (
    "/tmp/ninfer-gpu-queue.lock",
    "/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock",
)


def wait_watched(client, peer, deadline):
    while (remaining := deadline - time.monotonic()) > 0:
        if (status := client.poll()) is not None:
            return status
        peer.settimeout(min(0.25, remaining))
        try:
            message = peer.recv(1)
        except TimeoutError:
            continue
        if message == b"F":
            raise SystemExit(
                "A GPU gate child survived SIGKILL; the container is holding both locks"
            )
        if not message:
            break  # The supervisor exited; still bound the Docker client's wait for its status.
        raise RuntimeError("invalid GPU supervisor status")
    try:
        return client.wait(timeout=max(0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        raise SystemExit(
            "GPU run exceeded the host deadline; the container retains locks until cleanup completes"
        ) from None


def locked_exec(
    command, *, container_here=CONTAINER_HERE, preflight=None, deadline=None, attach_stdin=False
):
    """With an absolute monotonic deadline, the receiver must supervise the run.

    It inherits NINFER_LOCK_WATCH_FD, which reaches EOF if the host launcher goes away.
    It can send b"F" to fail the launcher early while it quarantines the locks.
    If given, preflight receives both locked file descriptors before any handoff.
    attach_stdin opts into docker exec -i; the watch socket still supervises the run.
    """
    # Use a relative bind name on the host to stay within sockaddr_un's path limit.
    os.chdir(HERE)
    with ExitStack() as watch, ExitStack() as stack:
        locks = [stack.enter_context(open(path, "ab")) for path in LOCKS]
        for path, lock in zip(LOCKS, locks, strict=True):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise SystemExit(f"GPU lock is already held: {path}") from error
        if preflight is not None:
            preflight(tuple(lock.fileno() for lock in locks))
        directory = stack.enter_context(tempfile.TemporaryDirectory(dir=".", prefix=".locks-"))
        address = Path(directory).name + "/handoff"
        listener = stack.enter_context(socket.socket(socket.AF_UNIX))
        listener.bind(address)
        listener.listen(1)
        client = subprocess.Popen(
            [
                "docker",
                "exec",
                *(["-i"] if attach_stdin else []),
                CONTAINER,
                "python3",
                "-I",
                str(container_here / Path(__file__).name),
                "--receive",
                str(container_here / address),
                *command,
            ]
        )
        watch.callback(client.kill)  # Popen only signals its own unreaped child.
        handoff_by = time.monotonic() + 10
        if deadline is not None:
            handoff_by = min(handoff_by, deadline)
        while (remaining := handoff_by - time.monotonic()) > 0:
            listener.settimeout(min(0.5, remaining))
            try:
                peer, _ = listener.accept()
                break
            except TimeoutError:
                if client.poll() is not None:
                    raise SystemExit("Docker exec exited before receiving GPU locks") from None
        else:
            raise SystemExit("Docker exec did not connect for GPU lock handoff")
        # SCM_RIGHTS passes the locked open file descriptions, not just names or inode numbers.
        # Closing the host descriptors leaves the locks held by the receiver (or queued message).
        watch.enter_context(peer)
        peer.settimeout(max(0, handoff_by - time.monotonic()))
        marker = b"L" if deadline is None else b"W"
        if socket.send_fds(peer, [marker], [lock.fileno() for lock in locks]) != 1:
            raise RuntimeError("GPU lock handoff did not complete")
        stack.close()
        if deadline is not None:
            return wait_watched(client, peer, deadline)
        peer.close()
        return client.wait()


def receive(address, command):
    with socket.socket(socket.AF_UNIX) as peer:
        peer.connect(address)
        message, fds, flags, _ = socket.recv_fds(peer, 1, len(LOCKS))
        if message not in (b"L", b"W") or flags & socket.MSG_CTRUNC or len(fds) != len(LOCKS):
            raise RuntimeError("expected both GPU lock descriptors before launching")
        if message == b"W":
            watch_fd = peer.detach()
            os.set_inheritable(watch_fd, True)
            os.environ["NINFER_LOCK_WATCH_FD"] = str(watch_fd)
    for fd in fds:
        os.set_inheritable(fd, True)
    os.execvp(command[0], command)


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) >= 3 and args[0] == "--receive":
        receive(args[1], args[2:])
    elif args and args[0] != "--receive":
        raise SystemExit(locked_exec(args))
    else:
        raise SystemExit(f"usage: {sys.argv[0]} COMMAND [ARG ...]")
