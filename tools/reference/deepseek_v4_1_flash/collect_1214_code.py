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


def prepare(root, args, *, worker_name="calibrate_1214_code.py", worker_inputs=()):
    """Create a fresh private collection directory and return the watchdog and worker inputs."""
    run = gate.private_path(root, args.out).resolve()
    run.mkdir(mode=0o700)
    watchdog = run / "watchdog"
    watchdog.mkdir(mode=0o700)
    worker = [
        sys.executable,
        str(Path(__file__).resolve().with_name(worker_name)),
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
        *worker_inputs,
    ]
    return watchdog, worker


def seal(root, run, *, consumer=CONSUMER):
    """Seal only a successful worker and its report from the measurement watchdog."""
    run = gate.private_path(root, run).resolve()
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
                consumer, receipt["source"], receipt["manifest"], {"output": str(run)}, {}
            ),
            "summary": {"passed": 1},
            "outputs": outputs,
            "bindings": bindings,
        },
    )


def collect(root, args):
    watchdog, worker = prepare(root, args)
    run_watchdog(watchdog, worker)
    seal(root, watchdog.parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal-only", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    for name in ("source", "keep", "manifest", "audit-receipt"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    inputs = (args.source, args.keep, args.manifest, args.audit_receipt)
    if (args.seal_only and any(inputs)) or (not args.seal_only and not all(inputs)):
        parser.error("provide the four worker inputs for collection, or only --out for sealing")
    os.umask(0o077)
    root = PRIVATE_ROOT.resolve(strict=True)
    if args.seal_only:
        seal(root, args.out)
    else:
        collect(root, args)


if __name__ == "__main__":
    main()
