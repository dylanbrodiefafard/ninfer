"""Run the audited 1214 code worker under the watchdog and seal its completed output.

Run as a file with deepseek-1214-measure first on PYTHONPATH. Only the collection
operator may write the run directory until it is sealed or access the signing key.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from extras_audit_1214 import (
    AUTHORITY_KEY,
    IMATRIX,
    PRIVATE_ROOT,
    SEAL,
    completed_run,
    seal_signature,
)

from tools.reference.deepseek_v4_1_flash import manifest_audit_1214 as gate


def collect(root, args):
    key = args.signing_key.resolve(strict=True)
    public_key = root / AUTHORITY_KEY
    # Reject a misconfigured authority before taking a GPU window.
    probe = {"key-check": os.urandom(16).hex()}
    seal_signature(probe, public_key, seal_signature(probe, key))
    run = gate.private_path(root, args.out)
    run.mkdir(mode=0o700)
    watchdog = run / "watchdog"
    watchdog.mkdir(mode=0o700)
    command = [
        sys.executable,
        "-m",
        "tools.reference.deepseek_v4_1_flash.measure_watchdog",
        "--estimate-seconds",
        "6600",
        "--timeout",
        "10800",
        str(watchdog),
        "--",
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
    subprocess.run(command, check=True)
    bindings, _ = completed_run(run, run / IMATRIX)
    gate.publish(
        root, run / SEAL, {"bindings": bindings, "signature": seal_signature(bindings, key)}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "keep", "manifest", "audit-receipt", "out", "signing-key"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    collect(PRIVATE_ROOT.resolve(strict=True), args)


if __name__ == "__main__":
    main()
