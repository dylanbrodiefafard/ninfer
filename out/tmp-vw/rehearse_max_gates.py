"""Read-only replay of archived max-profile gate inputs in the device-free run image."""

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import max_gpu
import max_leak
import max_profile as launch
from max_inputs import open_packed_snapshot


def archived_numerics(run, build):
    args = SimpleNamespace(step=5, previous_attempt=9, build_dir=build)
    return launch.numerics_receipt(run / "step4-leak-attempt-2", args)


def numerics(run, artifact, build, *, rehash):
    pack = artifact.with_name("verdict")
    launch.require_published_pack(pack)
    subprocess.run(
        [
            *launch.frozen_pack_options(artifact.parent, run / "step1"),
            "--source-bf16-embedding",
            "--audit-receipt",
            launch.V4_RECEIPT,
            "--collection",
            launch.PRIVATE / f"max-profile-{run.name.removeprefix('max-')}",
            "--check-packed",
            artifact,
        ],
        check=True,
        env=launch.env(launch.PACK_ENV),
    )
    stage = run / "step3-attempt-9"
    freeze = launch.load(run / "step1/freeze.json")
    for visit in (1, 2):
        stem = stage / f"sentinel-{visit}-decomp"
        saved = launch.load(stem.with_suffix(".admission.json"))
        actual = max_gpu.admission(
            stem.with_suffix(".server.log").read_text(), saved["placement"], freeze
        )
        assert json.loads(json.dumps(actual)) == saved
    _, receipt = archived_numerics(run, build)
    tested = launch.load(stage / "tested-inputs.json")
    assert receipt == dict(status="PASS", **tested)
    assert launch.file_stamp(artifact) == tested["artifact"]["snapshot"]
    if rehash:
        assert launch.artifact_identity(artifact) == tested["artifact"]
    max_gpu.check_stocked_copy_report(1, stage / "cal1-p5.json")
    max_gpu.check_decomp_report(2, stage / "decomp-p5.json")
    print(
        "Step 3 archived: packed seal, two admission readbacks and exact artifact and verdict checks passed",
        flush=True,
    )


def hosted_rows(root, tools):
    sys.path.insert(0, str(launch.HERE / "multictx"))
    import common

    totals = Counter()
    for i in range(100):
        row = launch.load(root / "samples" / f"{i:03d}.json")
        # Hosted has no retained SSE or reasoning logprobs. Reconstruct only the events
        # represented by the capture, in memory, using its native structured tool deltas.
        events = [{"choices": [{"delta": {"reasoning_content": row["reasoning"]}}]}]
        for j, token in enumerate(row["content_logprobs"]):
            delta = {"content": row["content"]} if j == 0 else {}
            events.append({"choices": [{"delta": delta, "logprobs": {"content": [token]}}]})
        if not row["content_logprobs"] and row["content"]:
            events.append({"choices": [{"delta": {"content": row["content"]}}]})
        events.extend(
            {"choices": [{"delta": {"tool_calls": batch}}]} for batch in row["tool_deltas"]
        )
        events.append(
            {"choices": [{"delta": {}, "finish_reason": row["finish"]}], "usage": row["usage"]}
        )
        stream = io.BytesIO(
            b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
            + b"data: [DONE]\n\n"
        )
        # The archive predates the client's recorded recount, so the sidecar recount is taken
        # from the reconstructed events; the cap and finish checks still apply.
        recount = sum(common.hosted_cap_count(e) for e in events)
        meta = {"client_cap": row["client_cap"], "client_tokens": recount}
        result = common.parse_hosted(stream, tools, meta)
        totals["rows"] += 1
        totals["leaks"] += result["leak"]
        totals["tool_finishes"] += row["finish"] == "tool_calls"
        totals["broken_calls"] += result["broken_call"] is not None
    return totals


def archived_broken_call_reports(prefix, root, *, wellformed):
    # Archived sidecars have the sampled IDs, but not the scored tool arguments. Evaluate
    # both bounds on that missing input rather than silently assuming every call was valid.
    for i, block in enumerate(prefix):
        sidecar = launch.load(max_leak.completion_ids_path(root, i))
        assert sidecar["binding_sha256"] == block["binding_sha256"]
        records = {r["seed"]: r for r in sidecar["leak"]}
        for row in block["leak"]:
            record = records[row["seed"]]
            assert (record["finish"], record["completion_tokens"]) == (
                row["finish"],
                row["completion_tokens"],
            )
            content = []
            spans = record["channel_spans"]
            tokens = record["token_ids"]
            for j, (start, channel) in enumerate(spans):
                stop = spans[j + 1][0] if j + 1 < len(spans) else len(tokens)
                if channel == 1:
                    content.extend(tokens[start:stop])
            # The sidecar observed IDs before the reader trimmed the held opener. The archive
            # keeps exactly one logprob entry per content ID that survived that trim.
            visible = len(row["content_logprobs"])
            assert visible <= len(content)
            row["broken_call"] = max_leak.broken_call(content[:visible], row["finish"], wellformed)
    # Without a judgement the gate reaches no terminal status. The archive has no stop-cause
    # log or marker counts, so it cannot be judged through the work list; its automated
    # failure flags stand in for the codes (no reply text is read).
    assert max_leak.report(prefix)["status"] == "awaiting_judgement"
    codes = {
        (block["arm"], row["seed"]): "LEAK_DELIBERATION" if row["failure"] else "COMPLETE"
        for block in prefix
        for row in block["leak"]
    }
    return {
        rule: max_leak.report(prefix, codes, release_rule=rule) for rule in max_leak.RELEASE_RULES
    }


def archive_leak_rules(root):
    sha = hashlib.sha256((root / "inputs.json").read_bytes()).hexdigest()
    prefix = max_leak.read_prefix(root, sha)
    for wellformed in (True, False):
        reports = archived_broken_call_reports(prefix, root, wellformed=wellformed)
        strict, relative = reports["strict"], reports["beat-cal1"]
        for report in reports.values():
            assert report["status"] == "fail"
            leak = report["leak"]
            assert (leak["decomp_judged_failures"], leak["cal1_judged_failures"]) == (3, 14)
            assert (leak["decomp_tools"], leak["cal1_tools"]) == (1, 9)
        assert relative["checks"]["judged_leaks"] and relative["checks"]["loops"]
        assert not relative["checks"]["tool_calls"]
        assert not strict["checks"]["judged_leaks"] and "tool_calls" not in strict["checks"]
    print("4b c2: strict FAIL; beat-cal1 FAIL (tools 1/9; leaks 3/14, loops 0/0)", flush=True)


def judged_fixture(root, eot, vocabulary):
    """A complete judged 4b campaign rebuilt from the EOT A/B captures (A as decomp, B as cal1)
    through the real join, reply sidecars, work list and judgement reader. Stop causes come
    from the EOT attribution; cal1 rows carry the EOT judge's codes and decomp rows the
    synthetic code COMPLETE, so the screen passes. Returns (report, attestation); prints counts
    only."""
    from tools.reference.deepseek_v4_1_flash import leak_gate_1214 as capture

    rows = launch.load(eot / "completeness.json")["rows"]
    rows += launch.load(eot / "supplement-20261220.json")["rows"]
    codes = {(r["arm"], r["seed"]): r["code"] for r in rows}
    ends = {(r["arm"], r["seed"]): r.get("end") for r in rows}
    source = {"decomp": "A", "cal1": "B"}
    token_bytes = {token: raw for raw, token in vocabulary.items()}
    blocks = []
    for index, (arm, group) in enumerate(max_leak.BLOCKS):
        sealed, log, replies = [], [], []
        for seed in max_leak.schedule(group):
            ids = max_leak.CompletionIds(vocabulary)
            wire = (eot / source[arm] / f"seed-{seed}.sse").read_bytes()
            row = capture.receive_sse(
                ids.tap(wire.splitlines(keepends=True)), vocabulary, observe=ids.observe
            )
            replies.append(
                dict(
                    ids.record(row["completion_tokens"], finish=row["finish"], complete=True),
                    seed=seed,
                )
            )
            content = b"".join(token_bytes[t] for t in row["content_ids"])
            broken = max_leak.broken_call(
                row["content_ids"], row["finish"], ids.tool_calls_wellformed
            )
            del row["content_ids"], row["reasoning_ids"]
            sealed.append(
                dict(
                    row,
                    seed=seed,
                    broken_call=broken,
                    response_id=ids.response_id,
                    markers=max_leak.deliberation_markers(content.decode("utf-8", "replace")),
                )
            )
            result = {
                0: dict(finish_reason="stop_token", stop_cause="eos", tool_call_count=0),
                1: dict(finish_reason="output_limit", stop_cause="length", tool_call_count=0),
                2: dict(finish_reason="stop_token", stop_cause="eos", tool_call_count=1),
            }[row["finish"]]
            if ends.get((source[arm], seed - max_leak.FIRST_SEED)) == "terminator":
                result["stop_cause"] = "content_close"
            log.append(
                json.dumps(
                    dict(
                        artifact_type="ninfer_serve_request_log",
                        schema_version=25,
                        event="request_done",
                        request=dict(
                            protocol="openai_chat_completions", response_id=ids.response_id
                        ),
                        result=result,
                    )
                )
            )
        max_leak.request_log_path(root, index).write_text("\n".join(log) + "\n")
        max_leak.save_completion_ids(
            root, index, "fixture", dict(warmup=None, leak=replies, loop=[])
        )
        blocks.append(
            dict(
                block=index,
                arm=arm,
                binding_sha256="fixture",
                settings={},
                attempt=1,
                started_unix_ns=0,
                ended_unix_ns=0,
                leak=sealed,
                loop=[
                    dict(trial=i, seed=max_leak.LOOP_TRIALS[i][1], outcome=0)
                    for i in max_leak.loop_indices(group)
                ],
            )
        )
    work = max_leak.judge_worklist(root, blocks)
    judged = [
        dict(
            arm=i["arm"],
            seed=i["seed"],
            capture_sha256=i["capture_sha256"],
            code=codes[source[i["arm"]], i["seed"] - max_leak.FIRST_SEED]
            if i["arm"] == "cal1"
            else "COMPLETE",
        )
        for i in work
    ]
    digest = hashlib.sha256(json.dumps(work, sort_keys=True).encode()).hexdigest()
    (root / "judged.json").write_text(json.dumps(dict(worklist_sha256=digest, rows=judged)))
    codes, attestation = max_leak.read_judgement(root, blocks)
    report = max_leak.report(blocks, codes)
    print(
        "4b judged fixture: work list",
        len(work),
        "codes",
        dict(Counter(codes.values())),
        "status",
        report["status"],
        flush=True,
    )
    return report, attestation


def leak_admission(run, out, eot, vocabulary, numerics_ref, build):
    """Required 4a admission under the judged gate, both ways: an attested 4b PASS admits; the
    same PASS without its attestation, and c2's archived unattested FAIL, are refused."""
    args = SimpleNamespace(
        step=4,
        previous_attempt=9,
        leak_attempt=2,
        allow_before_leak=False,
        build_dir=build,
        release_rule="strict",
    )
    root = out / "fixture-leak"
    root.mkdir(mode=0o700)
    report, attestation = judged_fixture(root, eot, vocabulary)
    assert report["status"] == "pass"
    guard = SimpleNamespace(check=lambda: None)
    receipt = dict(
        status="PASS",
        incident_status="pass",
        numerics=numerics_ref,
        binding_sha256=hashlib.sha256(b"fixture").hexdigest(),
        release_rule="strict",
        improved_over_cal1=report["improved_over_cal1"],
        judgement=dict(attestation, release_rule="strict"),
    )
    for name, published in (
        ("attested", receipt),
        ("unattested", {k: v for k, v in receipt.items() if k != "judgement"}),
    ):
        leak = out / name / "step4-leak-attempt-2"
        leak.mkdir(mode=0o700, parents=True)
        launch.publish_verdict(leak, published, guard)
    work = out / "attested" / "step4"
    admitted = launch.require_leak_completion(work, args, numerics_ref)
    assert admitted["binding_sha256"] == receipt["binding_sha256"]
    refusals = []
    for work, reason in (
        (out / "unattested" / "step4", "no judgement attestation"),
        (run / "step4-attempt-2", "4b did not pass"),
    ):
        try:
            launch.require_leak_completion(work, args, numerics_ref)
        except RuntimeError as error:
            assert reason in str(error), str(error)
            refusals.append(reason)
    assert len(refusals) == 2
    print("4a admission: attested PASS admitted; refused:", refusals, flush=True)


def incident(run, root, hosted, numerics_ref):
    raw = (root / "inputs.json").read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    binding = json.loads(raw)
    assert binding["numerics"] == numerics_ref
    from tools.reference.deepseek_v4_1_flash import leak_gate_1214 as capture

    vocabulary = capture.token_ids(launch.SOURCE / "tokenizer.json")
    capture.dry_run(vocabulary)
    private = launch.PRIVATE / "turnctl-replay"
    request, _ = max_leak.inputs(
        private / "request-a.json",
        binding["request_sha256"],
        private / "loop-panel.json",
        binding["loop_panel_sha256"],
    )
    counts = hosted_rows(hosted, request["tools"])
    assert counts == dict(rows=100, leaks=0, tool_finishes=7, broken_calls=0)
    prefix = max_leak.read_prefix(root, sha)
    report, worst = (
        archived_broken_call_reports(prefix, root, wellformed=wellformed)["strict"]
        for wellformed in (True, False)
    )
    assert report["status"] == worst["status"] == "fail"
    print(
        "4b broken-call archive bounds:",
        [
            (row["leak"]["decomp_broken_calls"], row["leak"]["cal1_broken_calls"])
            for row in (report, worst)
        ],
        flush=True,
    )
    assert [report["leak"][k] for k in ("pairs", "decomp_failed", "cal1_failed")] == [100, 3, 14]
    assert [report["loop"][k] for k in ("trials", "decomp_flagged", "cal1_flagged")] == [9, 0, 0]
    completion = json.loads(launch.read_published_verdict(run / "step4-leak-attempt-2/verdict"))
    assert completion["numerics"] == numerics_ref and completion["binding_sha256"] == sha
    assert completion["status"] == "FAIL" and "judgement" not in completion
    assert completion["completion_ids_sha256"] == [
        max_leak.completion_ids_digest(root, i) for i in range(4)
    ]
    print(
        "4b archived: 4 visits, 100 pairs, 3/14 failures, 0/0 loops, FAIL; hosted",
        dict(counts),
        flush=True,
    )
    ids = max_leak.CompletionIds(vocabulary)
    wire = capture.synthetic_sse(capture.synthetic_events("tool_calls"))
    row = capture.receive_sse(ids.tap(io.BytesIO(wire)), vocabulary, observe=ids.observe)
    result = max_leak.broken_call(row["content_ids"], row["finish"], ids.tool_calls_wellformed)
    assert result is None, "valid tool call misclassified by the gate"
    print(
        "4b corrected reader: valid tool batch plus terminal tool_calls finish passed", flush=True
    )
    return vocabulary


def quality(run, artifact, out, build):
    import numpy as np
    import torch
    from iq_bank_decode import decode_bank
    from stage1_kl_weights import PackedWeights

    from tools.artifact.ggml_layouts import decode_iq_lane_tiles_plane
    from tools.convert.deepseek_v4_1_flash.profiles import DECOMP, layer_prefix, read_keep

    args = SimpleNamespace(
        step=4, previous_attempt=9, leak_attempt=2, allow_before_leak=False, build_dir=build
    )
    # c2's archived 4b FAIL never admits 4a (4b's leak_admission rehearses both directions).
    try:
        launch.require_leak_completion(run / "step4-attempt-2", args)
        raise AssertionError("c2's 4b FAIL admitted required 4a")
    except RuntimeError as error:
        assert "4b did not pass" in str(error), str(error)
    torch.set_num_threads(min(8, len(os.sched_getaffinity(0))))
    torch.set_num_interop_threads(1)
    keep = read_keep(run / "step1/keep.json", DECOMP)
    counts = Counter()
    with open_packed_snapshot(artifact, launch.file_stamp(artifact)) as packed:
        weights = PackedWeights(packed, None, keep, DECOMP)
        names = {obj.name for obj in packed.objects}
        covered = set()
        for layer in range(40):
            for bank in ("routed_experts/", DECOMP.extra_path):
                for part in ("gate_up", "down"):
                    name = layer_prefix(layer) + bank + part
                    if bank == DECOMP.extra_path and name not in names:
                        continue
                    obj = packed.find(name)
                    count, rows, k = obj.shape
                    with packed.payload(obj) as raw:
                        plane = np.frombuffer(raw, np.uint8).reshape(count, -1)[count // 2].copy()
                    # Decode one full on-disk record from every present plane at real model shape.
                    actual = decode_bank(torch.from_numpy(plane[None]), obj.format, rows, k)
                    expected = decode_iq_lane_tiles_plane(plane, obj.format, rows, k)
                    np.testing.assert_array_equal(actual.numpy()[0], expected)
                    counts[obj.format] += 1
                    if obj.format not in covered:
                        projections = weights.experts(layer, "cpu")
                        assert len(projections) == 3
                        del projections
                        covered.add(obj.format)
    assert set(counts) == {"GGML_IQ1_M", "GGML_IQ2_XXS", "GGML_IQ2_XS"}
    print("4a real IQ bank planes:", dict(counts), flush=True)
    archive_bos_rules(run, out, keep)
    from max_kl import opus_exclusions

    opus_exclusions()


def archive_bos_rules(run, out, keep=None):
    import max_screen
    import numpy as np

    archived = launch.load(run / "step4-attempt-2/bos.json")
    ablation = launch.load(run / "step0/screen.json")["ablation"]
    shape = (
        40,
        len(ablation["bos_entry_indices"]),
        max_screen.base.ref.HC * max_screen.base.ref.DIM,
    )
    # C2 retained the reduced peaks, not the activation tensor. Broadcast the peaks at the
    # forward boundary and exercise the real held-out panel verification and writer.
    peaks = np.broadcast_to(np.asarray(archived["packed"])[:, None, None], shape)
    with patch.object(
        max_screen, "forward", return_value=(None, None, None, {"promoted": peaks}, None)
    ):
        for rule in max_leak.RELEASE_RULES:
            directory = out / rule
            directory.mkdir()
            relative = rule == "beat-cal1"
            args = SimpleNamespace(out=directory / "precision.json", bos_report_only=relative)
            try:
                max_screen.bos_gate(args, None, None, keep, None, ablation)
            except RuntimeError as error:
                assert not relative and "outside 10%" in str(error)
            else:
                assert relative
            assert launch.load(directory / "bos.json") == dict(archived, report_only=relative)
    assert not archived["passed"]
    print("4a c2 BOS: strict FAIL; beat-cal1 report-only", archived["failed_layers"], flush=True)


def synthetic_kl_rules():
    from stage1_kl import kl_passes

    straddling, worse = (-1, 1), (-2, -1)
    assert not kl_passes(straddling, non_inferior=False)
    assert kl_passes(straddling, non_inferior=True)
    assert not kl_passes(worse, non_inferior=False)
    assert not kl_passes(worse, non_inferior=True)
    print("4a paired KL: straddling CI passes only beat-cal1; negative CI fails both", flush=True)


def main():
    os.umask(0o077)
    for key in (*launch.GPU_OFF, "NVIDIA_VISIBLE_DEVICES"):
        assert os.getenv(key, "") in ("", "void")
    assert not any(Path(dev).exists() for dev in ("/dev/nvidiactl", "/dev/kfd", "/dev/dri"))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("3", "4b", "4a", "release-rules"))
    p.add_argument("run", type=Path)
    p.add_argument("artifact", type=Path)
    p.add_argument("leak", type=Path)
    p.add_argument("hosted", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("build")
    p.add_argument("--rehash", action="store_true", help="step 3: also reread the entire artifact")
    p.add_argument(
        "--eot",
        type=Path,
        default=launch.PRIVATE / "eot-ab-20261219-1632",
        help="4b: EOT A/B captures and codes for the judged admission fixture",
    )
    a = p.parse_args()
    if a.stage == "3":
        numerics(a.run, a.artifact, a.build, rehash=a.rehash)
    elif a.stage == "4b":
        ref, _ = archived_numerics(a.run, a.build)
        vocabulary = incident(a.run, a.leak, a.hosted, ref)
        a.out.mkdir(mode=0o700)
        leak_admission(a.run, a.out, a.eot, vocabulary, ref, a.build)
    elif a.stage == "4a":
        a.out.mkdir(mode=0o700)
        quality(a.run, a.artifact, a.out, a.build)
    else:
        a.out.mkdir(mode=0o700)
        synthetic_kl_rules()
        archive_leak_rules(a.leak)
        archive_bos_rules(a.run, a.out)


if __name__ == "__main__":
    main()
