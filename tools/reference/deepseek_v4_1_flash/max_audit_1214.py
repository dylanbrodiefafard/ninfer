"""Bind max-profile importance to the audited fit, exact turn mask and final ordered keep."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from extras_audit_1214 import MAX_RECIPE, PRIVATE_ROOT, digest, validated_inputs, verify_collection

HERE = Path(__file__).resolve().parent
WORKTREES = HERE.parents[3]
MEASURE = WORKTREES / "deepseek-1214-measure"
TURNCTL = WORKTREES / "deepseek-1214-turnctl"
MASK = TURNCTL / "tools/reference/deepseek_v4_1_flash/turn_control_1214.py"
CONSUMER = "max-profile-extras"
TURN_ROWS = 601
TURN_WEIGHT = 4


def frozen_overlay(freeze, native_keep):
    raw = freeze.read_bytes()
    frozen = json.loads(raw)
    if digest(native_keep) != frozen["native_sha256"]:
        raise ValueError("source MXFP4 overlay differs from the frozen campaign")
    return frozen, hashlib.sha256(raw).hexdigest()


def max_inputs(root, audit, source, manifest, keep, *, freeze, native_keep):
    frozen, sha = frozen_overlay(freeze, native_keep)
    if keep != frozen["ordered_keep"]:
        raise ValueError("ordered keep differs from the frozen campaign")
    v4 = root / "corrected-calib-1214-v4"
    if audit.resolve() != v4 / "audit/calibration.receipt.json" or (
        manifest.resolve() != v4 / "calibration/manifest.json"
    ):
        raise ValueError("max-profile calibration requires the canonical audited v4 fit")
    audit_inputs = validated_inputs(root, audit, source, manifest, keep)
    return {
        **audit_inputs,
        "recipe": MAX_RECIPE,
        "freeze_sha256": sha,
        "native_sha256": frozen["native_sha256"],
        "max_collector_sha256": digest(HERE / "calibrate_1214_max.py"),
        "turn_mask_sha256": digest(MASK),
        "measurement_revision": subprocess.check_output(
            ["git", "-C", MEASURE, "rev-parse", "HEAD"], text=True
        ).strip(),
        "turn_rows": TURN_ROWS,
        "turn_weight": TURN_WEIGHT,
        "imatrix_rows": audit_inputs["counted_rows"] + (TURN_WEIGHT - 1) * TURN_ROWS,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "source", "manifest", "collection", "imatrix"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--freeze", required=True, type=Path)
    parser.add_argument("--native-keep", required=True, type=Path)
    parser.add_argument("--hot-mirror-min-bytes", required=True, type=int)
    args = parser.parse_args()
    try:
        frozen, _ = frozen_overlay(args.freeze, args.native_keep)
        if frozen["hot_mirror_min_bytes"] != args.hot_mirror_min_bytes:
            raise ValueError("Hot mirror floor differs from the frozen campaign")
        inputs = verify_collection(
            PRIVATE_ROOT.resolve(strict=True),
            args.audit,
            args.source,
            args.manifest,
            json.load(sys.stdin),
            args.collection,
            args.imatrix,
            inputs_for=lambda *call: max_inputs(
                *call, freeze=args.freeze, native_keep=args.native_keep
            ),
            consumer=CONSUMER,
        )
        print(inputs)
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError):
        parser.exit(1, "Invalid sealed max-profile calibration inputs.\n")


if __name__ == "__main__":
    main()
