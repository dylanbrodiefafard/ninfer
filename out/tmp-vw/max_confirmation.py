"""Consume completed, numeric-only evidence from the three-sweep pooled ablation."""

import hashlib
import json
import math

from stage1 import V4, require

ARMS = ("confirmation-minus", "confirmation-random", "confirmation-sink-exposure")
BOS_TOLERANCE = 0.10


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def next_token_scores(summary):
    scores = {}
    for arm, stream in zip(ARMS, ("mixed-1", "mixed-2", "mixed-3"), strict=True):
        metrics = summary["output"]["summary"]
        kl = metrics[f"kl_full_to_{stream}"]["mean"]
        agreement = metrics[f"agree_full_to_{stream}"]["mean"]
        require(math.isfinite(kl) and kl >= 0 and 0 <= agreement <= 1, "invalid ablation scores")
        scores[arm] = {"kl": kl, "top1_agreement": agreement}
    return scores


def confirms_massive_activation(peaks):
    """The deletion must halve each diagnostic peak, while both controls preserve it."""
    return all(
        full > 100
        and minus <= 0.5 * full
        and all(abs(control - full) <= BOS_TOLERANCE * full for control in (random, sink))
        for full, _cal1, minus, random, sink in (peaks[layer] for layer in (20, 25, 39))
    )


def check_bos(reference, packed):
    import numpy as np

    require(
        reference.shape == packed.shape == (40,)
        and np.isfinite(reference).all()
        and np.isfinite(packed).all()
        and (reference > 0).all(),
        "incomplete per-layer BOS peaks",
    )
    errors = np.abs(packed - reference) / reference
    failed = np.flatnonzero(errors > BOS_TOLERANCE).tolist()
    return {
        "full": reference.tolist(),
        "packed": packed.tolist(),
        "relative_error": errors.tolist(),
        "failed_layers": failed,
        "passed": not failed,
    }


def selection_verdict(selection, output, watchdog):
    from stage1_kl import load_panel, panel_receipt

    # The external runner publishes its zero-exit receipt only after the worker (including its
    # residual capture) exits. Do not probe the output directory before that boundary.
    require(watchdog.is_file(), "awaiting completed three-arm ablation watchdog receipt")
    require(read(watchdog)["exit_status"] == 0, "ablation watchdog did not pass")
    capture = output / "residual_rows.npz"
    nomination = selection / "confirmation-candidates.json"
    selected = read(nomination)
    document = output / "summary.json"
    summary = read(document)
    mix = summary["mixkeep"]
    sample = mix["sample"]
    require(
        selected["sweeps"] == 3
        and tuple(selected["arms"]) == ARMS
        and summary["status"] == "complete"
        and sample["nomination_sha256"] == digest(nomination)
        and sample["keep_sha256"]["pruned"] == digest(V4 / "v4-candidates/keeps/cal1.json")
        and sum(row["matched"] for row in selected["sink_exposure_match_by_layer"].values()) > 0,
        "ablation does not bind the complete three-sweep nominations",
    )
    for i, name in enumerate(ARMS, 1):
        arm = selection / f"{name}.json"
        key = f"mixed-{i}"
        require(
            mix["candidate_keeps"][key] == str(arm) and sample["keep_sha256"][key] == digest(arm),
            "ablation arm does not match the selector keep",
        )
    work, _ = panel_receipt("work")
    require(
        sample["manifest_sha256"] == digest(work)
        and sample["audit_receipt_sha256"] == digest(work.parents[1] / "audit/work.receipt.json"),
        "ablation must bind the audited work holdout",
    )
    sessions, indices, groups = load_panel("work")
    entries = sample["manifest_entry_indices"]
    require(entries and entries == sorted(set(entries)), "invalid ablation panel entries")
    reserved, offset, scored = set(), 0, 0
    import numpy as np

    offsets = []
    for i in entries:
        require(0 <= i < len(sessions), "invalid ablation panel entry")
        s = sessions[i]
        lo, hi = np.searchsorted(indices, (s.offset, s.offset + s.length))
        require(lo < hi, "ablation panel entry had no audited scores")
        scored += int(hi - lo)
        reserved.update(map(int, groups[lo:hi]))
        offsets.append(offset)
        offset += s.length
    require(
        offsets == sample["replay_session_offsets"]
        and scored == summary["output"]["by_role"]["all"]["tokens"],
        "ablation scores do not match the whole audited entries",
    )

    nominees = [set() for _ in range(40)]
    for row in selected["candidates"]:
        layer, expert = row["layer"], row["expert"]
        require(0 <= layer < 40 and 0 <= expert < 384, "invalid super-expert nomination")
        nominees[layer].add(expert)
    require(any(nominees), "missing super-expert nominations")
    minus = read(selection / f"{ARMS[0]}.json")["kept_experts"]
    require(
        all(set(range(384)) - set(minus[str(layer)]) == ids for layer, ids in enumerate(nominees)),
        "minus arm does not delete the nominated cohort",
    )
    with np.load(capture, allow_pickle=False) as rows:
        first = rows["first_token"]
        variants = rows["variants"].tolist()
        require(
            variants == ["full", "pruned", "mixed-1", "mixed-2", "mixed-3"]
            and first.dtype == np.bool_
            and rows["replay_row"][first].tolist() == offsets,
            "ablation BOS capture does not match the audited entries and arms",
        )
        token_ids = rows["token_id"][first].tolist()
        require(
            token_ids
            == [int(np.fromfile(sessions[i].path, dtype="<u4", count=1)[0]) for i in entries],
            "ablation BOS token IDs do not match the audited sessions",
        )
        residual = rows["abs_peak"][:, :, first, :]
        require(
            residual.shape == (40, 5, len(entries), 4)
            and np.isfinite(residual).all()
            and (residual >= 0).all(),
            "invalid ablation residual capture",
        )
        peaks = residual.max(axis=(2, 3)).tolist()
    require(
        confirms_massive_activation(peaks), "pooled deletion did not isolate the massive activation"
    )
    return {
        "source_summary_sha256": digest(document),
        "residual_rows_sha256": digest(capture),
        "bos_entry_indices": entries,
        "bos_token_ids": token_ids,
        "bos_peaks_by_arm": peaks,
        "nomination_sha256": digest(nomination),
        "inputs": {
            name: digest(selection / name)
            for name in (
                "PROTECTED.json",
                "s-fill-protected.json",
                "report.json",
                "outlier-report.json",
            )
        },
        "pooled_confirmed": True,
        "score_rows": scored,
        "scores": next_token_scores(summary),
        "sink_exposure_match_by_layer": selected["sink_exposure_match_by_layer"],
        "confirmed_super": [sorted(ids) for ids in nominees],
        "reserved_families": {"work": sorted(reserved), "decomp": []},
    }
