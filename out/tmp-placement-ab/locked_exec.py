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


def locked_exec(command, *, container_here=CONTAINER_HERE, preflight=None):
    # Use a relative bind name on the host to stay within sockaddr_un's path limit.
    os.chdir(HERE)
    with ExitStack() as stack:
        locks = [stack.enter_context(open(path, "ab")) for path in LOCKS]
        for path, lock in zip(LOCKS, locks, strict=True):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise SystemExit(f"GPU lock is already held: {path}") from error
        if preflight is not None:
            preflight()
        directory = stack.enter_context(tempfile.TemporaryDirectory(dir=".", prefix=".locks-"))
        address = Path(directory).name + "/handoff"
        listener = stack.enter_context(socket.socket(socket.AF_UNIX))
        listener.bind(address)
        listener.listen(1)
        listener.settimeout(0.5)
        client = subprocess.Popen(
            [
                "docker",
                "exec",
                CONTAINER,
                "python3",
                "-I",
                str(container_here / Path(__file__).name),
                "--receive",
                str(container_here / address),
                *command,
            ]
        )
        deadline = time.monotonic() + 10
        while True:
            try:
                peer, _ = listener.accept()
                break
            except TimeoutError:
                if client.poll() is not None:
                    raise SystemExit("Docker exec exited before receiving GPU locks") from None
                if time.monotonic() >= deadline:
                    # The container cannot start the command without the descriptors.
                    client.kill()
                    client.wait(timeout=2)
                    raise SystemExit("Docker exec did not connect for GPU lock handoff") from None
        # SCM_RIGHTS passes the locked open file descriptions, not just names or inode numbers.
        # Closing the host descriptors leaves the locks held by the receiver (or queued message).
        with peer:
            if socket.send_fds(peer, [b"L"], [lock.fileno() for lock in locks]) != 1:
                raise RuntimeError("GPU lock handoff did not complete")
    return client.wait()


def receive(address, command):
    with socket.socket(socket.AF_UNIX) as peer:
        peer.connect(address)
        message, fds, flags, _ = socket.recv_fds(peer, 1, len(LOCKS))
    if message != b"L" or flags & socket.MSG_CTRUNC or len(fds) != len(LOCKS):
        raise RuntimeError("expected both GPU lock descriptors before launching")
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
