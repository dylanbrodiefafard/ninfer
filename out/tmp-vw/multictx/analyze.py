"""Score multi-context arms and apply the declared fail-closed verdict. Prints counts only.

usage: analyze.py ROOT --arms A[,B...] [--candidate ARM --full ARM]
  Local arms: ROOT/arms/<arm>/<context>/seed-<seed>.sse sealed with seed-<seed>.json, for exactly
  the manifest's seeds, with earlier recovery draws reclassified from failed captures in place;
  hosted arms: sample-000..024.sse sealed with .meta.json. Analyze only finished arms.
  Tool-need labels: ROOT/labels.json, the private adjudication
  {"<context key>": "tool" | "answer" | "either"} for every context. It is frozen when the
  candidate arm starts (the worker binds its sha256 into the arm config); a missing, partial or
  changed file leaves the verdict incomplete. The hosted majority action is a reference only.
  Local arms need their config.json (manifest digest, `stop_cause: log`): every row must join
  its server request_done record (server-requests-*.jsonl in the arm), and a content close is a
  precursor event.
  Judging: each run writes ROOT/analysis/<arm>-worklist.json (terminator stops, precursor
  spikes, a 20-row EOS sample; see common.build_worklist). A private Claude judge writes
  <arm>-judged.json for it ({"worklist_sha256", "rows": [{"key", "sample", "code", ...}]}, codes
  from common.JUDGE_CODES). Until that file covers the work list exactly, the verdict is
  incomplete; the judged LEAK_DELIBERATION + CUT_* count is a verdict part.
Writes ROOT/analysis/<arm>-rows.json, <arm>-summary.json, <arm>-worklist.json and
verdict-<candidate>.json (0600); the verdict file is replaced by an `analysis_not_finished`
record before any scoring.
"""

import argparse
import hashlib
import json
import os
import statistics
import sys
from collections import Counter
from math import isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as c  # noqa: E402

# Appended, so a PYTHONPATH entry (the 4b modules with the diff applied) takes precedence.
sys.path += [str(c.TURNCTL), str(c.TMPVW), str(c.CLIENT_PACKAGES)]
from tools.reference.deepseek_v4_1_flash import leak_gate_1214 as capture  # noqa: E402

LABELS = ("tool", "answer", "either")


def first_recovery(directory, attempts, sealed_start_ms, tools, vocab):
    """Return the earliest scorable archived retry preceding the seal, without rewriting it."""
    first = None
    for stamp, name in sorted(attempts):
        if not c.private_file(directory, name).exists():
            continue  # Transport failures have sidecars but no stream.
        raw = c.read_private(directory, name)
        try:
            row = c.parse_local(raw.splitlines(keepends=True), tools, vocab)
        except c.RowError:
            continue  # Still not a scorable response under the strict parser.
        if (
            row["recovery_retried"]
            and first is None
            and (sealed_start_ms is None or stamp <= sealed_start_ms)
        ):
            first = name, raw, row
    return first


def score_arm(root, arm, manifest, manifest_sha, vocab):
    arm_dir = c.private_dir(root / "arms" / c.safe_key(arm))
    hosted = arm.startswith("hosted")
    reasons = []
    try:
        config = json.loads(c.read_private(arm_dir, "config.json"))
    except FileNotFoundError:
        config = {}
        reasons.append(f"{arm}_config_missing")
    if config and config.get("manifest_sha256") != manifest_sha:
        reasons.append(f"{arm}_config_manifest_mismatch")
    mode = None if hosted else config.get("stop_cause")
    completions = None
    if not hosted:
        if mode == "log":
            completions, logs = c.load_stop_causes(arm_dir)
            if not logs:
                reasons.append(f"{arm}_stop_cause_log_missing")
        else:
            reasons.append(f"{arm}_stop_cause_log_not_configured")
    rows, missing, invalid, failed_attempts = {}, 0, Counter(), Counter()
    errors = {}  # Unattributable stream errors: invalid, but listed for a rerun or a judgement.
    seen_ids = set()  # A response ID may back one measurement row only.
    for item in manifest["contexts"]:
        tools = c.load_context(root, item)["tools"]
        directory = arm_dir / item["key"]
        attempts = {}
        if directory.exists():
            directory = c.private_dir(directory)
            for path in sorted(directory.glob("*.failed-*.json")):
                record = json.loads(c.read_private(directory, path.name))
                failed_attempts[c.reason_code(record.get("reason"))] += 1
                name, stamp = path.stem.rsplit(".failed-", 1)
                if not hosted and stamp.isascii() and stamp.isdecimal():
                    attempts.setdefault(name, []).append((int(stamp), f"{path.stem}.sse"))
        names = (
            [f"sample-{k:03d}" for k in range(c.SEEDS_PER_CONTEXT)]
            if hosted
            else [f"seed-{s}" for s in item["seeds"]]
        )
        for k, name in enumerate(names):
            meta_name = f"{name}.meta.json" if hosted else f"{name}.json"
            filename = f"{name}.sse"
            sealed = directory.exists() and all(
                c.private_file(directory, n).exists() for n in (filename, meta_name)
            )
            parsed = None
            try:
                meta = json.loads(c.read_private(directory, meta_name)) if sealed else {}
                archived = attempts.get(name, ())
                sealed_start_ms = None
                if sealed and not hosted:
                    if (meta.get("context"), meta.get("seed"), meta.get("warmup")) != (
                        item["key"],
                        item["seeds"][k],
                        False,
                    ):
                        raise c.RowError("row_identity")
                    if archived:
                        # The failure name records completion in Unix ms; the sidecar records
                        # the sealed draw's start in Unix seconds. They can share a millisecond.
                        started = meta.get("t_send")
                        if type(started) not in (int, float) or not isfinite(started):
                            raise c.RowError("row_identity")
                        sealed_start_ms = int(started * 1000)
                recovery = first_recovery(directory, archived, sealed_start_ms, tools, vocab)
                if recovery is not None:
                    filename, raw, parsed = recovery
                elif sealed:
                    raw = c.read_private(directory, filename)
                else:
                    missing += 1
                    continue
                # Hash exactly the bytes scored, including when the first draw was archived.
                capture_sha256 = hashlib.sha256(raw).hexdigest()
                capture_file = f"{item['key']}/{filename}"
                lines = raw.splitlines(keepends=True)
                if hosted:
                    row = c.parse_hosted(lines, tools, meta, cap=config.get("cap", c.CAP))
                    c.hosted_response_id(lines, seen_ids)
                else:
                    row = parsed if parsed is not None else c.parse_local(lines, tools, vocab)
                    parsed = row
                    row["stop_cause"] = (
                        c.stop_cause(lines, completions, seen_ids) if mode == "log" else None
                    )
            except c.RowError as error:
                invalid[error.reason] += 1
                if (parsed or {}).get("finish_mechanism") == "stream_error" or (
                    error.reason == "hosted_stream_error"
                ):
                    errors[item["key"], k] = dict(
                        parsed
                        or dict(
                            finish="error",
                            finish_mechanism="stream_error",
                            censored=0,
                            spike=0,
                            stop_cause=None,
                        ),
                        context=item["index"],
                        key=item["key"],
                        sample=k,
                        capture_sha256=capture_sha256,
                        capture_file=capture_file,
                        invalid_reason=error.reason,
                    )
                continue
            row.update(
                context=item["index"],
                key=item["key"],
                sample=k,
                capture_sha256=capture_sha256,
                capture_file=capture_file,
                reclassified=int(recovery is not None),
            )
            rows[(item["key"], k)] = row
    return rows, dict(
        missing=missing,
        invalid=invalid,
        stream_errors=errors,
        failed_attempts=dict(failed_attempts),
        config=config,
        hosted=hosted,
        reasons=reasons,
        stop_cause=mode,
    )


def load_labels(root, manifest):
    """(labels, sha256, reason): a missing or invalid file yields no labels and a reason."""
    if not c.private_file(root, "labels.json").exists():
        return {}, None, "labels_missing"
    raw = c.read_private(root, "labels.json")
    try:
        labels = json.loads(raw)
    except ValueError:
        return {}, None, "labels_invalid"
    keys = {item["key"] for item in manifest["contexts"]}
    if (
        not isinstance(labels, dict)
        or set(labels) != keys
        or any(v not in LABELS for v in labels.values())
    ):
        return {}, None, "labels_invalid"
    return labels, hashlib.sha256(raw).hexdigest(), None


def judge(out, arm, rows, info):
    """Write the arm's judging work list and attach any judgement that covers it exactly.

    Unattributable stream errors are listed too: each needs a rerun (the worker and hosted.py
    refetch such rows) or an explicit judgement. A judged local stream error becomes a scored
    row (an event and a broken call); a hosted one has no scorable stream and stays invalid."""
    listed = rows | info["stream_errors"]
    worklist = c.build_worklist(listed)
    for item in worklist:
        row = listed[item["key"], item["sample"]]
        item["file"] = row["capture_file"]
        item["capture_sha256"] = row["capture_sha256"]
    digest = c.worklist_sha256(worklist)
    c.write_private(
        c.private_file(out, f"{arm}-worklist.json"),
        json.dumps(dict(arm=arm, worklist_sha256=digest, rows=worklist), indent=0),
    )
    codes, reason = c.read_judgement(out, f"{arm}-judged.json", worklist)
    if reason:
        info["reasons"].append(f"{arm}_{reason}")
    for ident, row in info["stream_errors"].items():
        if codes is not None and not info["hosted"]:
            rows[ident] = row
            info["invalid"][row["invalid_reason"]] -= 1
    info["invalid"] = +info["invalid"]  # Drops reasons whose rows were all judged.
    for (key, sample), row in rows.items():
        row["judged"] = None if codes is None else codes.get((key, sample))
    info["judged"] = codes is not None
    info["worklist_rows"] = len(worklist)


def summarize(rows, info, manifest, labels):
    usable = list(rows.values())
    for r in usable:
        r["event"] = int(
            bool(r.get("spike"))
            or r["broken_call"] == "stream_error"
            or r.get("stop_cause") == "content_close"
        )
    # Gate-side counts: a censored (client-capped hosted) row never adds a leak, call or broken
    # call to the reference and is left out of the needed-call rate, which only tightens the
    # candidate's gates; its observed events still count.
    gate = [r for r in usable if not r["censored"]]
    by_ctx = Counter(r["key"] for r in usable)
    prompt_mismatch = 0
    if not info["hosted"]:
        for item in manifest["contexts"]:
            values = {
                r["prompt_tokens"]
                for r in usable
                if r["key"] == item["key"] and r["prompt_tokens"] is not None
            }
            expected = item["expected_prompt_tokens"]
            if len(values) > 1 or (expected and values and values != {expected}):
                prompt_mismatch += 1
    scored = [r for r in usable if r["precursor"] is not None]
    pre = [r["precursor"] for r in scored]
    q = statistics.quantiles(pre, n=100) if len(pre) > 1 else [0.0] * 99
    lab = [(r, labels.get(r["key"])) for r in usable]
    return dict(
        rows=len(usable),
        missing_rows=info["missing"],
        invalid_rows=dict(info["invalid"]),
        failed_attempts=info["failed_attempts"],
        censored=sum(r["censored"] for r in usable),
        terminal_censoring=int(not info["hosted"] and info["stop_cause"] != "log"),
        length_finishes=sum(r["finish"] == "length" and not r["censored"] for r in usable),
        stop_cause=info["stop_cause"],
        stop_causes=dict(Counter(r.get("stop_cause") for r in usable if r.get("stop_cause"))),
        content_closes=sum(r.get("stop_cause") == "content_close" for r in usable),
        contexts=len(by_ctx),
        rows_per_context=dict(sorted(by_ctx.items())),
        events=sum(r["event"] for r in usable),
        event_ub95=round(c.upper_bound(sum(r["event"] for r in usable), len(usable)), 5),
        spikes=sum(r.get("spike", 0) for r in usable),
        worklist_rows=info["worklist_rows"],
        judged_codes=dict(Counter(r["judged"] for r in usable if r["judged"])),
        judged_leaks=(
            sum(c.judged_failure(r["judged"] or "") for r in usable) if info["judged"] else None
        ),
        gate_judged_leaks=(
            sum(c.judged_failure(r["judged"] or "") for r in gate) if info["judged"] else None
        ),
        leaks=sum(r["leak"] for r in usable),
        gate_leaks=sum(r["leak"] for r in gate),
        loops=sum(r["loop"] for r in usable),
        recovery_retried=sum(r.get("recovery_retried", 0) for r in usable),
        discarded_reasoning_tokens=sum(r.get("discarded_reasoning_tokens", 0) for r in usable),
        reclassified=sum(r.get("reclassified", 0) for r in usable),
        precursor_p50_p90_p99_max=[
            round(q[49], 4),
            round(q[89], 4),
            round(q[98], 4),
            round(max(pre, default=0), 4),
        ],
        precursor_gt={str(t): sum(p > t for p in pre) for t in (0.02, 0.05, 0.1, 0.3)},
        finish_mechanism=dict(Counter(r["finish_mechanism"] for r in usable)),
        tool_rows=sum(r["action"] == "tool" for r in usable),
        tool_rows_valid=sum(r["tool_calls_valid"] for r in usable),
        answer_rows=sum(r["action"] == "answer" for r in usable),
        answers_complete=sum(r["answer_complete"] for r in usable if r["action"] == "answer"),
        empty_rows=sum(r["action"] == "empty" for r in usable),
        broken_calls=sum(r["broken_call"] is not None for r in gate),
        broken_call_kinds=dict(Counter(r["broken_call"] for r in usable if r["broken_call"])),
        needed_rows=sum(1 for r, label in lab if label == "tool" and not r["censored"]),
        needed_valid_calls=sum(
            r["tool_calls_valid"] for r, label in lab if label == "tool" and not r["censored"]
        ),
        unneeded_rows=sum(1 for r, label in lab if label == "answer"),
        unneeded_calls=sum(
            r["action"] == "tool" and not r["censored"] for r, label in lab if label == "answer"
        ),
        prompt_token_mismatched_contexts=prompt_mismatch,
        completion_tokens_mean=round(
            statistics.fmean(
                [r["completion_tokens"] for r in usable if r["completion_tokens"] is not None]
                or [0]
            ),
            1,
        ),
        per_context=[
            dict(
                context=item["index"],
                rows=len(rs),
                events=sum(r["event"] for r in rs),
                leaks=sum(r["leak"] for r in rs),
                loops=sum(r["loop"] for r in rs),
                tool_rate=round(sum(r["action"] == "tool" for r in rs) / len(rs), 3),
                broken=sum(r["broken_call"] is not None for r in rs),
                label=labels.get(item["key"]),
                max_precursor=round(max((r["precursor"] or 0) for r in rs), 4),
            )
            for item in manifest["contexts"]
            if (rs := [r for r in usable if r["key"] == item["key"]])
        ],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--arms", required=True)
    p.add_argument("--candidate")
    p.add_argument("--full")
    args = p.parse_args()
    os.umask(0o077)
    if (
        args.candidate is not None
        and args.full is not None
        and (
            args.candidate == args.full
            or not args.full.startswith("hosted")
            or args.candidate.startswith("hosted")
        )
    ):
        # The reference is the hosted full model and the candidate a local arm, never the same.
        raise SystemExit("refused: candidate_and_reference")
    root = c.private_dir(args.root)
    out = c.private_dir(root / "analysis", create=True)
    if args.candidate:
        # An aborted analysis must not leave an earlier verdict standing.
        c.write_private(
            c.private_file(out, f"verdict-{c.safe_key(args.candidate)}.json"),
            json.dumps(dict(status="incomplete", incomplete_reasons=["analysis_not_finished"])),
        )
    manifest, manifest_sha = c.load_manifest(root)
    vocab = capture.token_ids(c.TOKENIZER)
    labels, labels_sha, labels_reason = load_labels(root, manifest)
    arms = [c.safe_key(a) for a in args.arms.split(",")]
    summaries, infos = {}, {}
    for arm in arms:
        rows, info = score_arm(root, arm, manifest, manifest_sha, vocab)
        infos[arm] = info
        judge(out, arm, rows, info)
        summary = summarize(rows, info, manifest, labels)
        summaries[arm] = (summary, rows)
        c.write_private(
            c.private_file(out, f"{arm}-rows.json"), json.dumps(list(rows.values()), default=str)
        )
        c.write_private(c.private_file(out, f"{arm}-summary.json"), json.dumps(summary, indent=0))
        print(
            arm,
            json.dumps(
                {k: v for k, v in summary.items() if k not in ("per_context", "rows_per_context")}
            ),
        )
        for line in summary["per_context"]:
            print("  ", json.dumps(line))
    if args.full in summaries:
        rows = summaries[args.full][1].values()
        majority = {}
        for item in manifest["contexts"]:
            rs = [r for r in rows if r["key"] == item["key"]]
            if rs:
                majority[item["index"]] = round(sum(r["action"] == "tool" for r in rs) / len(rs), 3)
        print("reference: full-model tool rate by context", json.dumps(majority))
    if args.candidate and args.full:
        cand, full = summaries[args.candidate][0], summaries[args.full][0]
        matched = sum(
            1
            for item in manifest["contexts"]
            if min(
                cand["rows_per_context"].get(item["key"], 0),
                full["rows_per_context"].get(item["key"], 0),
            )
            >= c.MIN_ROWS_PER_CONTEXT
        )
        extra = infos[args.candidate]["reasons"] + infos[args.full]["reasons"]
        if infos[args.candidate]["config"].get("server_sha256") != c.SERVER_SHA256:
            extra.append("candidate_server_not_pinned")
        if labels_reason:
            extra.append(labels_reason)
        elif infos[args.candidate]["config"].get("labels_sha256") != labels_sha:
            # The labels must be the ones bound when the candidate arm started.
            extra.append("labels_changed_or_unbound_since_candidate_start")
        result = c.verdict(
            cand,
            full,
            labels_frozen=labels_sha is not None,
            matched_contexts=matched,
            extra_reasons=extra,
        )
        result.update(labels_sha256=labels_sha, matched_contexts=matched)
        c.write_private(
            c.private_file(out, f"verdict-{args.candidate}.json"), json.dumps(result, indent=0)
        )
        print("verdict", json.dumps(result))


if __name__ == "__main__":
    try:
        main()
    except c.RowError as error:
        raise SystemExit(f"refused: {error.reason}") from None
