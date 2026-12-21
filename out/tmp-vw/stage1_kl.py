"""Paired native-position KL of the actual packed cal1 and expanded weights to 1214 full.

The measurement reference supplies the teacher-forced forward and KL head. Both arms use its
common source Engram and reference arithmetic; the served gate separately tests the runtime.
Only already-audited numeric inputs are replayed. No raw transcript evidence is reopened.
"""

import os
import sys
from argparse import Namespace
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from stage1 import GIB, MEASURE, PRIVATE, SOURCE, V4, load, require

import tools.reference

# Keep artifact tools from the executing checkout and take the audited forward from measurement.
tools.reference.__path__.insert(0, str(MEASURE / "tools/reference"))


def panel_receipt(view):
    from tools.reference.deepseek_v4_1_flash import manifest_audit_1214 as audit

    manifest = V4 / f"evaluation/{view}.json"
    receipt = audit.read_receipt(PRIVATE, V4 / f"audit/{view}.receipt.json")
    call = receipt["invocation"]
    require(
        receipt["checkpoint_id"] == "1214"
        and call["consumer"] == "native-holdout"
        and call["source"] == str(SOURCE)
        and call["manifest"] == str(manifest)
        and receipt["score_mask"]["rows"] == {"work": 42471, "decomp": 6837}[view]
        and audit.digest(manifest) == receipt["bindings"][str(manifest)],
        f"{view}: not the audited v4 native family panel",
    )
    return manifest, receipt


def load_panel(view, *, snapshot_tokens=None, checkpoint_sha256=None):
    import numpy as np
    from tools.reference.deepseek_v4_1_flash.corrected_labels_1214 import load_labels
    from tools.reference.deepseek_v4_1_flash.measure_roles import role_file
    from tools.reference.deepseek_v4_1_flash.v4_candidates_1214 import check_mask

    from tools.reference.deepseek_v4_1_flash import manifest_audit_1214 as audit
    from tools.reference.deepseek_v4_1_flash import measure_1214 as base

    manifest, receipt = panel_receipt(view)
    sessions, total, _, split = base.manifest(manifest, None)
    require(split == "evaluation", "expected a holdout")
    checkpoint = audit.Bindings()
    require(checkpoint.checkpoint(SOURCE) == receipt["checkpoint"], "wrong source checkpoint")
    if checkpoint_sha256 is not None:
        require(checkpoint_sha256 == receipt["checkpoint"], "opened source differs from audit")
    bindings = receipt["bindings"]
    require(
        all(bindings.get(path) == value for path, value in checkpoint.items()),
        "stale source checkpoint",
    )
    families, replay_sessions = [], []
    for s, row in zip(sessions, load(manifest)["sessions"], strict=True):
        role = role_file(manifest.parent / "roles", s.path)
        require(
            s.path.suffix == ".u32"
            and s.path.is_relative_to(manifest.parent / "tokens")
            and role.suffix == ".u8"
            and role.resolve() == role,
            "holdout replay must use private token and role sidecars",
        )
        require(audit.digest(role) == bindings[str(role)], "stale numeric holdout roles")
        token_sha = bindings[str(s.path)]
        if snapshot_tokens is None:
            require(audit.digest(s.path) == token_sha, "stale numeric holdout tokens")
            replay_sessions.append(s)
        else:
            replay_sessions.append(replace(s, path=snapshot_tokens(s, token_sha)))
        p = row["provenance"]
        keys = (
            *map(tuple, p["keys"]),
            ("rendered", p["prompt_sha256"]),
            ("tokens", bindings[str(s.path)]),
        )
        families.append(SimpleNamespace(keys=keys, offset=s.offset, length=s.length))
    roles = load_labels(manifest, sessions, total, prior=True)
    indices = np.flatnonzero(roles)
    check_mask(receipt["score_mask"], indices, roles)
    groups = np.full(total, -1, dtype=np.int64)
    for i, family in enumerate(audit.components(families)):
        for row in family:
            groups[row.offset : row.offset + row.length] = i
    require(np.all(groups >= 0), "incomplete pairing by family")
    return replay_sessions, indices, groups[indices]


def replay_panel(
    view, excluded_families=(), excluded_rows=None, *, snapshot_tokens=None, checkpoint_sha256=None
):
    """Keep only sessions with scores, preserving their whole causal prefixes."""
    import numpy as np

    sessions, indices, groups = load_panel(
        view, snapshot_tokens=snapshot_tokens, checkpoint_sha256=checkpoint_sha256
    )
    rows_excluded = 0
    if excluded_rows is not None:
        include = ~np.isin(indices, excluded_rows)
        rows_excluded = int(np.count_nonzero(~include))
        indices, groups = indices[include], groups[include]
    include = ~np.isin(groups, excluded_families)
    indices, groups = indices[include], groups[include]
    replay_sessions, replay_indices, offset = [], [], 0
    for session in sessions:
        lo, hi = np.searchsorted(indices, (session.offset, session.offset + session.length))
        if lo != hi:
            replay_sessions.append(replace(session, offset=offset))
            replay_indices.append(indices[lo:hi] - session.offset + offset)
            offset += session.length
    require(replay_sessions, "no sessions with release scores")
    return replay_sessions, np.concatenate(replay_indices), groups, rows_excluded


def kl_passes(gain_ci, *, non_inferior):
    """Test the paired gain (cal1 KL minus candidate KL) against zero."""
    lower, upper = gain_ci
    return upper >= 0 if non_inferior else lower > 0


def replay(
    work,
    keep_path=None,
    *,
    candidate="code",
    exclude=None,
    exclude_rows=None,
    packed_artifact=None,
    diagnostics=None,
    absolute_readout=None,
    non_inferior=False,
):
    import numpy as np
    import torch
    from stage1 import KEEP
    from stage1_kl_weights import PackedLayerWeights, PackedWeights
    from tools.reference.deepseek_v4_1_flash.measure_sensitivity import paired_reduction
    from tools.reference.deepseek_v4_1_flash.measure_watchdog import note_progress
    from tools.reference.deepseek_v4_1_flash.measure_weights import (
        SOURCE_EXPERTS,
        ReadFiles,
        Source,
    )

    from tools.artifact.container import Artifact
    from tools.convert.deepseek_v4_1_flash.profiles import (
        PROFILES,
        core_keep,
        read_keep,
        validate_profile_directory,
    )
    from tools.reference.deepseek_v4_1_flash import measure_1214 as ref
    from tools.reference.deepseek_v4_1_flash.engram import (
        build_compressed_token_map,
        derive_constants,
    )

    # Without a promotion bank, both reference variants use the same packed codecs and head.
    # Their ordered route lists select cal1 and the candidate from one native-ID bank, and both KLs
    # consume the very same full distribution within each scored tile.
    variants = ("full", "quantized", "promoted")
    pairs = [("full", "quantized"), ("full", "promoted")]
    args = Namespace(
        chunk=4096,
        tile=8192,
        imatrix=False,
        coverage=False,
        pilot=None,
        stop_after_layer=ref.ref.N_LAYERS - 1,
    )
    # Use the measurement worker's atomic heartbeat as the stage heartbeat during KL.
    os.environ["NINFER_MEASURE_HEARTBEAT"] = str(work / "heartbeat")
    device = ref.gated_device()
    reports = {}
    with ExitStack() as bind:
        original = ref.LayerWeights
        ref.LayerWeights = PackedLayerWeights
        bind.callback(setattr, ref, "LayerWeights", original)
        files = bind.enter_context(ReadFiles())
        artifact = bind.enter_context(
            packed_artifact
            if packed_artifact is not None
            else Artifact.open(work.parent / "step2/superset.ninfer")
        )
        source = Source(SOURCE, files)
        ref.check_source(source, range(ref.ref.N_LAYERS))
        token_map, _ = build_compressed_token_map(SOURCE / "tokenizer.json")
        constants = derive_constants(np.asarray(token_map, dtype=np.int64))
        validate_profile_directory(artifact)
        profile = next(p for p in PROFILES if p.name == candidate)
        cal1, selected = core_keep(artifact), read_keep(keep_path or KEEP, profile)
        packed = PackedWeights(artifact, source, selected, profile)
        routes = {
            v: dict(enumerate(rows)) for (_, v), rows in zip(pairs, (cal1, selected), strict=True)
        }
        native_ids = [list(range(SOURCE_EXPERTS))] * ref.ref.N_LAYERS
        capacity = ref.tile_capacity(args, len(variants))
        for view in ("work", "decomp"):
            replay_sessions, indices, groups, rows_excluded = replay_panel(
                view,
                exclude[view] if exclude else (),
                exclude_rows[view] if exclude_rows is not None else None,
            )
            plan = list(ref.sweeps(replay_sessions, len(variants), 32 * GIB, capacity))
            require(plan and not any(s.disk for s in plan), "native KL requires RAM-only sweeps")
            metrics = np.full(
                (len(indices), len(variants) + 2 * len(pairs)), np.nan, dtype=np.float32
            )
            totals = [ref.LayerStats() for _ in native_ids]
            with torch.inference_mode(), ExitStack() as stack:
                if diagnostics is not None:
                    stack.enter_context(diagnostics(ref, work, view, replay_sessions, indices))
                timing = ref.Timing(device)
                pages = ref.PageReads(stack, timing, 4 * GIB, ())
                decode = ref.ExpertDecode(device)
                for index, sweep in enumerate(plan, 1):
                    note_progress()
                    print(f"{view}: sweep {index}/{len(plan)}", flush=True)
                    ref.run_sweep(
                        args,
                        source,
                        packed,
                        None,
                        constants,
                        native_ids,
                        sweep,
                        variants,
                        capacity,
                        device,
                        decode,
                        timing,
                        pages,
                        totals,
                        {},
                        ref.LayerStats(),
                        pairs,
                        metrics,
                        alternate_ids=routes,
                        promoted=packed,
                        score_rows=indices,
                    )
            require(np.isfinite(metrics).all(), "native KL has unscored positions")
            family_ids, families = np.unique(groups, return_inverse=True)
            counts = np.bincount(families)
            # The reference head emits one entropy per stream, then KL and agreement per pair.
            cal1_kl, candidate_kl = metrics[:, len(variants) :: 2].astype(np.float64).T
            delta = cal1_kl - candidate_kl
            means = np.bincount(families, weights=delta) / counts
            require(len(means) >= 2, "not enough scored families for a paired CI")
            mean, ci, _ = paired_reduction(
                means, np.zeros_like(means), np.arange(len(means)), len(means)
            )
            reports[view] = {
                "rows": len(indices),
                "families": len(means),
                "gain_nats": mean,
                "paired_family_ci95_nats": ci.tolist(),
                "passed": bool(kl_passes(ci, non_inferior=non_inferior)),
            }
            if exclude_rows is not None:
                reports[view]["targets_excluded"] = len(exclude_rows[view])
                reports[view]["scored_rows_excluded"] = rows_excluded
            # Keep the gate payload byte-identical and expose it only after the write closes.
            staged = work / f".kl-{view}.json.tmp"
            ref.write_json(staged, reports[view])
            staged.replace(work / f"kl-{view}.json")
            if absolute_readout is not None:
                absolute_readout(
                    work, view, metrics[:, len(variants) :], family_ids, families, counts
                )
    require(
        all(r["passed"] for r in reports.values()),
        "quantized KL gain misses the paired CI threshold on at least one view",
    )


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
