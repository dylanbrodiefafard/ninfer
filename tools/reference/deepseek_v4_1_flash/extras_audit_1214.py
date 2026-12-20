"""Verify watchdog-sealed code extras against the measurement calibration audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

RECIPE = "1214-v4-code-counted-llama-collector-unweighted-down-v1"
MAX_RECIPE = "1214-v4-max-counted-with-turn-control-unweighted-down-v1"
MIN_EXPERT_ROWS = 32
KEEP_DIGEST = "a555b610fff6ff33c4774db47aea2eeecd49eb2a8a6e5e634ad68b5ba37bf081"
PRIVATE_ROOT = Path.home() / "ai/deepseek-1214-calib/private"
CONSUMER = "code-extras"
IMATRIX = "worker/imatrix-llama-collector.gguf"
WORKER_RECEIPT = "worker/extras.receipt.json"
WATCHDOG_REPORT = "watchdog/watchdog.json"
PASSED = "gate-passed"
SEAL = "manifest-audit-result.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_code_keep(keep):
    if hashlib.sha256(np.concatenate(keep, dtype="<i4")).hexdigest() != KEEP_DIGEST:
        raise ValueError("expected the measured v4 +1.5 GB code keep")


def read_audit(root, path):
    """Read a passing gate receipt once; return the SHA-256 of those bytes and their parse.

    The digest that the sealed collection binds and the bindings validated here (including
    the manifest's) therefore describe the same receipt bytes. The checks are the gate's
    `read_receipt` checks, applied to that one buffer.
    """
    from tools.reference.deepseek_v4_1_flash import manifest_audit_1214 as gate

    path = gate.private_path(root, path)
    with path.open("rb") as stream:
        if os.fstat(stream.fileno()).st_mode & 0o077:
            raise ValueError("receipt is not private")
        raw = stream.read()
    receipt = json.loads(raw)
    if (
        receipt["version"] != gate.VERSION
        or receipt["summary"]["passed"] != 1
        or receipt["bindings"].get(str(Path(gate.__file__).resolve())) != gate.digest(gate.__file__)
    ):
        raise ValueError("not a passing receipt for this gate")
    return hashlib.sha256(raw).hexdigest(), receipt


def validated_inputs(root, audit_path, source, manifest, keep):
    from tools.reference.deepseek_v4_1_flash import manifest_audit_1214 as gate

    source = source.resolve(strict=True)
    manifest = gate.private_path(root, manifest)
    audit_digest, audit = read_audit(root, audit_path)
    call = audit["invocation"]
    allocator = str(Path(gate.__file__).resolve().with_name("corpus_v4_1214.py"))
    if (
        audit["outputs"]
        or audit["checkpoint_id"] != "1214"
        or call["consumer"] != "corpus-calibration"
        or call["source"] != str(source)
        or call["manifest"] != str(manifest)
        or call["inputs"].get("allocator") != allocator
        or not isinstance(audit["bindings"].get(allocator), str)
        or not isinstance(audit["bindings"].get(str(manifest)), str)
        or audit["summary"]["weighted_rows"] <= 0
    ):
        raise ValueError(
            "expected a passing 1214 corpus calibration audit for this source and manifest"
        )
    # Prove the receipt covers the full checkpoint, not just its index. The authority stats
    # large shards rather than re-reading model weights.
    checkpoint = gate.Bindings()
    if checkpoint.checkpoint(source) != audit["checkpoint"] or any(
        audit["bindings"].get(path) != value for path, value in checkpoint.items()
    ):
        raise ValueError("stale or incomplete audit checkpoint bindings")
    gate.check_bound(audit["bindings"])
    return {
        "recipe": RECIPE,
        "checkpoint": "1214",
        "source": str(source),
        "manifest": str(manifest),
        "audit_receipt_sha256": audit_digest,
        "collector_sha256": gate.digest(Path(__file__).with_name("calibrate_1214_code.py")),
        "counted_rows": audit["summary"]["weighted_rows"],
        "kept_experts": keep,
    }


def worker_receipt(inputs, imatrix):
    return {**inputs, "imatrix_sha256": digest(imatrix)}


def completed_run(run, imatrix):
    from tools.reference.deepseek_v4_1_flash import manifest_audit_1214 as gate

    watchdog = (run / WATCHDOG_REPORT).read_bytes()
    worker = (run / WORKER_RECEIPT).read_bytes()
    if json.loads(watchdog)["exit_status"] != 0:
        raise ValueError("extras collector did not pass the measurement watchdog")
    receipt = json.loads(worker)
    bindings = {
        str(run / WATCHDOG_REPORT): gate.hash_bytes(watchdog),
        str(run / WORKER_RECEIPT): gate.hash_bytes(worker),
        str(run / IMATRIX): gate.digest(imatrix),
    }
    if receipt["imatrix_sha256"] != bindings[str(run / IMATRIX)]:
        raise ValueError("extras worker receipt does not bind its imatrix output")
    return bindings, receipt


def verify_collection(
    root,
    audit,
    source,
    manifest,
    keep,
    run,
    imatrix,
    *,
    inputs_for=validated_inputs,
    consumer=CONSUMER,
):
    from tools.reference.deepseek_v4_1_flash import manifest_audit_1214 as gate

    run = gate.private_path(root, run).resolve(strict=True)
    outputs = [run / name for name in (PASSED, WATCHDOG_REPORT, WORKER_RECEIPT, IMATRIX)]
    seal = gate.result_receipt(root, run / SEAL, consumer, run, outputs)
    # Hash the private snapshot in place of the collection path: these are the bytes packed.
    actual, receipt = completed_run(run, imatrix)
    actual[str(run / PASSED)] = gate.digest(run / PASSED)
    if any(seal["bindings"].get(path) != sha for path, sha in actual.items()):
        raise ValueError("extras run output differs from the watchdog seal")
    inputs = inputs_for(root, audit, source, manifest, keep)
    if receipt != {**inputs, "imatrix_sha256": actual[str(run / IMATRIX)]}:
        raise ValueError("sealed extras run does not match the audited collection inputs")
    return inputs.get("imatrix_rows", inputs["counted_rows"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "source", "manifest", "collection", "imatrix"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        # The packer passes the already validated canonical keep in exactly its packed order.
        keep = json.load(sys.stdin)
        require_code_keep(keep)
        print(
            verify_collection(
                PRIVATE_ROOT.resolve(strict=True),
                args.audit,
                args.source,
                args.manifest,
                keep,
                args.collection,
                args.imatrix,
            )
        )
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"invalid 1214 extras collection: {exc}\n")


if __name__ == "__main__":
    main()
