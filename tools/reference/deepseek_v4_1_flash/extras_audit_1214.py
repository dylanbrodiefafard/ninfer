"""Verify watchdog-sealed code extras against the measurement calibration audit."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

RECIPE = "1214-v4-code-counted-llama-collector-unweighted-down-v1"
KEEP_DIGEST = "a555b610fff6ff33c4774db47aea2eeecd49eb2a8a6e5e634ad68b5ba37bf081"
PRIVATE_ROOT = Path.home() / "ai/deepseek-1214-calib/private"
AUTHORITY_KEY = "extras-authority.pub.pem"
IMATRIX = "worker/imatrix-llama-collector.gguf"
WORKER_RECEIPT = "worker/extras.receipt.json"
WATCHDOG_REPORT = "watchdog/watchdog.json"
SEAL = "extras.seal.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_code_keep(keep):
    if hashlib.sha256(np.concatenate(keep, dtype="<i4")).hexdigest() != KEEP_DIGEST:
        raise ValueError("expected the measured v4 +1.5 GB code keep")


def validated_inputs(root, audit_path, source, manifest, keep):
    from tools.reference.deepseek_v4_1_flash import manifest_audit_1214 as gate

    source = source.resolve(strict=True)
    manifest = gate.private_path(root, manifest)
    audit_path = gate.private_path(root, audit_path)
    audit_digest = gate.digest(audit_path)
    audit = gate.read_receipt(root, audit_path)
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
    if gate.digest(audit_path) != audit_digest:
        raise ValueError("calibration audit changed during validation")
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


def seal_signature(bindings, key, signature=None):
    """Sign with the collector's private key, or verify with the pinned public key."""
    with tempfile.TemporaryDirectory(prefix="1214-extras-seal-") as tmp:
        message = Path(tmp) / "message"
        message.write_bytes(
            b"ninfer-1214-extras-seal-v1\n"
            + json.dumps(bindings, sort_keys=True, separators=(",", ":")).encode()
        )
        command = ["openssl", "pkeyutl", "-rawin", "-inkey", str(key), "-in", str(message)]
        if signature is None:
            return base64.b64encode(subprocess.check_output([*command, "-sign"])).decode()
        signed = Path(tmp) / "signature"
        signed.write_bytes(base64.b64decode(signature, validate=True))
        if subprocess.run(
            [*command, "-verify", "-pubin", "-sigfile", str(signed)],
            stdout=subprocess.DEVNULL,
            check=False,
        ).returncode:
            raise ValueError("extras seal is not signed by the collection authority")
        return None


def completed_run(run, imatrix):
    from tools.reference.deepseek_v4_1_flash import manifest_audit_1214 as gate

    watchdog = (run / WATCHDOG_REPORT).read_bytes()
    worker = (run / WORKER_RECEIPT).read_bytes()
    if json.loads(watchdog)["exit_status"] != 0:
        raise ValueError("extras collector did not pass the measurement watchdog")
    receipt = json.loads(worker)
    bindings = {
        WATCHDOG_REPORT: gate.hash_bytes(watchdog),
        WORKER_RECEIPT: gate.hash_bytes(worker),
        IMATRIX: gate.digest(imatrix),
    }
    if receipt["imatrix_sha256"] != bindings[IMATRIX]:
        raise ValueError("extras worker receipt does not bind its imatrix output")
    return bindings, receipt


def verify_collection(root, audit, source, manifest, keep, run, imatrix):
    from tools.reference.deepseek_v4_1_flash import manifest_audit_1214 as gate

    run = gate.private_path(root, run).resolve(strict=True)
    seal = gate.load(run / SEAL)
    bindings = seal["bindings"]
    signature = seal["signature"]
    if not isinstance(signature, str):
        raise ValueError("missing extras collection signature")
    seal_signature(bindings, root / AUTHORITY_KEY, signature)
    actual, receipt = completed_run(run, imatrix)
    if bindings != actual:
        raise ValueError("extras run output differs from the authority's seal")
    inputs = validated_inputs(root, audit, source, manifest, keep)
    if receipt != {**inputs, "imatrix_sha256": bindings[IMATRIX]}:
        raise ValueError("sealed extras run does not match the audited collection inputs")
    return inputs["counted_rows"]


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
