"""Report absolute and paired-gain KL on held-out families, scoring only non-Opus targets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from max_inputs import open_packed_snapshot
from stage1 import PRIVATE, load, require
from stage1_kl import panel_receipt, replay


def opus_rows(view):
    from tools.reference.deepseek_v4_1_flash import manifest_audit_1214 as audit

    manifest, receipt = panel_receipt(view)
    bindings = receipt["bindings"]

    def bound_bytes(path):
        raw = audit.private_path(PRIVATE, path).read_bytes()
        require(
            hashlib.sha256(raw).hexdigest() == bindings.get(str(path)),
            f"{view}: stale Opus exclusion input",
        )
        return raw

    intake = json.loads(bound_bytes(manifest.with_name("intake.json")))["prefixes"]
    rows = []
    offset = 0
    opus = audit.MODELS.index("opus")
    for session in json.loads(bound_bytes(manifest))["sessions"]:
        path = Path(intake[session["tokens"]]["models"])
        length = session["length"]
        require(path.suffix == ".u8", f"{view}: expected a numeric model sidecar")
        models = np.frombuffer(bound_bytes(path), dtype=np.uint8)
        require(
            len(models) == session["source_length"] == length + 1
            and np.all(models < len(audit.MODELS)),
            f"{view}: invalid model sidecar",
        )
        # The model tag is at the predicted token, not at the forward position.
        rows.append(offset + np.flatnonzero(models[1:] == opus))
        offset += length
    excluded = np.concatenate(rows)
    print(f"{view}: {len(excluded):,} Opus-tagged targets masked", flush=True)
    return excluded


def opus_exclusions():
    return {view: opus_rows(view) for view in ("work", "decomp")}


if __name__ == "__main__":
    from max_kl_readout import write_absolute_kl
    from max_quality_readouts import observe

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("keep", type=Path)
    parser.add_argument("confirmation", type=Path)
    parser.add_argument("snapshot", type=json.loads)
    parser.add_argument(
        "--non-inferior",
        action="store_true",
        help="Require each paired 95%% KL gain interval's upper bound to be nonnegative",
    )
    args = parser.parse_args()
    replay(
        args.work,
        args.keep,
        candidate="decomp",
        exclude=load(args.confirmation)["reserved_families"],
        exclude_rows=opus_exclusions(),
        diagnostics=observe,
        absolute_readout=write_absolute_kl,
        packed_artifact=open_packed_snapshot(
            args.work.parent / "step2/superset.ninfer", args.snapshot
        ),
        non_inferior=args.non_inferior,
    )
