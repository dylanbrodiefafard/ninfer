"""Own a qualification container and its inherited GPU locks."""

import re
import select
import signal
import subprocess as sp
import sys
import time
from pathlib import Path


def remove(container):
    # Retain the inherited lock descriptions even if the supervisor dies or Docker is down.
    # Removing by immutable ID also fences a start request that outlives its client.
    while True:
        try:
            result = sp.run(
                ["docker", "rm", "--force", container],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if result.returncode == 0 or result.stderr.strip() == (
                f"Error response from daemon: No such container: {container}"
            ):
                return
        except (OSError, sp.TimeoutExpired):
            pass
        print("Waiting for Docker to confirm qualification container removal", flush=True)
        time.sleep(5)


def run(identity, create):
    cancelled = 0

    def cancel(signum, _frame):
        # Defer exit so a signal cannot interrupt ID discovery or Docker removal.
        nonlocal cancelled
        cancelled = signum

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, cancel)

    # A failed or interrupted create cannot launch any container processes.
    container = sp.check_output(create, text=True, timeout=90).strip()
    if not re.fullmatch(r"[0-9a-f]{64}", container):
        raise ValueError("expected a Docker container ID")
    client = None
    status = 1
    try:
        # Publish the immutable ID before start so the supervisor can fence even a dead keeper.
        staged = identity.with_suffix(".tmp")
        staged.write_text(container)
        staged.replace(identity)
        if not cancelled and not select.select([sys.stdin], [], [], 0)[0]:
            client = sp.Popen(["docker", "start", "--attach", container], stdin=sp.DEVNULL)
            while not cancelled:
                code = client.poll()
                if code is not None:
                    status = code
                    break
                if select.select([sys.stdin], [], [], 0.5)[0]:
                    break  # EOF also covers unexpected supervisor death.
    finally:
        try:
            if client is not None and client.poll() is None:
                client.kill()
                client.wait()
        finally:
            remove(container)
    return 128 + cancelled if cancelled else status


if __name__ == "__main__":
    sys.exit(run(Path(sys.argv[1]), sys.argv[2:]))
