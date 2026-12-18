"""Run the audited 1214 code worker under the watchdog and seal its completed output.

Run as a file with deepseek-1214-measure first on PYTHONPATH.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from extras_audit_1214 import CONSUMER, IMATRIX, PASSED, PRIVATE_ROOT, SEAL, completed_run

from tools.reference.deepseek_v4_1_flash import manifest_audit_1214 as gate


def run_watchdog(directory, worker):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.reference.deepseek_v4_1_flash.measure_watchdog",
            "--estimate-seconds",
            "6600",
            "--timeout",
            "10800",
            str(directory),
            "--",
            *worker,
        ],
        check=True,
    )


def collect(root, args, supervise=run_watchdog):
    """Seal only a successful worker and its report from the measurement watchdog."""
    run = gate.private_path(root, args.out).resolve()
    run.mkdir(mode=0o700)
    watchdog = run / "watchdog"
    watchdog.mkdir(mode=0o700)
    worker = [
        sys.executable,
        str(Path(__file__).resolve().with_name("calibrate_1214_code.py")),
        "--source",
        str(args.source),
        "--keep",
        str(args.keep),
        "--manifest",
        str(args.manifest),
        "--audit-receipt",
        str(args.audit_receipt),
        "--out",
        str(run / "worker"),
    ]
    supervise(watchdog, worker)
    bindings, receipt = completed_run(run, run / IMATRIX)
    marker = run / PASSED
    marker.touch(exist_ok=False)
    bindings[str(marker)] = gate.digest(marker)
    outputs = sorted(bindings)
    audit_module = Path(gate.__file__).resolve()
    bindings[str(audit_module)] = gate.digest(audit_module)
    gate.publish(
        root,
        run / SEAL,
        {
            "version": gate.VERSION,
            "invocation": gate.invocation(
                CONSUMER, receipt["source"], receipt["manifest"], {"output": str(run)}, {}
            ),
            "summary": {"passed": 1},
            "outputs": outputs,
            "bindings": bindings,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "keep", "manifest", "audit-receipt", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    collect(PRIVATE_ROOT.resolve(strict=True), args)


if __name__ == "__main__":
    main()
