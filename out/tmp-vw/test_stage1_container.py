"""Exercise keeper termination without Docker, devices or GPU locks."""

import os
import signal
import subprocess as sp
import sys
import tempfile
import time
import unittest
from contextlib import suppress
from pathlib import Path

KEEPER = Path(__file__).with_name("stage1_container.py").resolve()
CONTAINER = "a" * 64


class KeeperTest(unittest.TestCase):
    def test_term_waits_for_removal(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            docker = work / "docker"
            docker.write_text(
                f"""#!/bin/sh
set -eu
case "$*" in
    create) echo {CONTAINER} ;;
    'start --attach {CONTAINER}') touch started; exec sleep 30 ;;
    'rm --force {CONTAINER}')
        touch removing
        until [ -f allow-removal ]; do sleep 0.05; done
        rm started ;;
    *) exit 2 ;;
esac
"""
            )
            docker.chmod(0o700)
            with sp.Popen(
                [sys.executable, KEEPER, work / "container-id", "docker", "create"],
                cwd=work,
                env=os.environ | {"PATH": f"{tmp}:{os.environ['PATH']}"},
                stdin=sp.PIPE,
                start_new_session=True,
            ) as keeper:
                try:
                    for marker in ("started", "removing"):
                        deadline = time.monotonic() + 5
                        while not (work / marker).exists():
                            self.assertIsNone(keeper.poll(), f"keeper exited before {marker}")
                            self.assertLess(time.monotonic(), deadline, f"never saw {marker}")
                            time.sleep(0.01)
                        if marker == "started":
                            keeper.terminate()
                    # Keep the control pipe open: only TERM can have initiated cleanup.
                    self.assertIsNone(keeper.poll())
                    (work / "allow-removal").touch()
                    self.assertEqual(keeper.wait(timeout=5), 128 + signal.SIGTERM)
                    self.assertFalse((work / "started").exists())
                finally:
                    with suppress(ProcessLookupError):
                        os.killpg(keeper.pid, signal.SIGKILL)


if __name__ == "__main__":
    unittest.main()
