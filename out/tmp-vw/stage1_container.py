"""Own a qualification container and its inherited GPU locks."""

import re
import select
import subprocess as sp
import sys
import time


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


def run(create):
    # A failed or interrupted create cannot launch any container processes.
    container = sp.check_output(create, text=True, timeout=90).strip()
    if not re.fullmatch(r"[0-9a-f]{64}", container):
        raise ValueError("expected a Docker container ID")
    client = None
    try:
        if select.select([sys.stdin], [], [], 0)[0]:
            return 1  # The supervisor closed the control pipe before startup.
        client = sp.Popen(["docker", "start", "--attach", container], stdin=sp.DEVNULL)
        while (status := client.poll()) is None:
            if select.select([sys.stdin], [], [], 0.5)[0]:
                return 1  # EOF also covers unexpected supervisor death.
        return status
    finally:
        if client is not None and client.poll() is None:
            client.kill()
            client.wait()
        remove(container)


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
