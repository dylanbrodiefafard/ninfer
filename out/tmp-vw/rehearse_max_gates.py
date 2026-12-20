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
        result = common.parse_hosted(stream, tools, {"client_cap": row["client_cap"]})
        totals["rows"] += 1
        totals["leaks"] += result["leak"]
        totals["tool_finishes"] += row["finish"] == "tool_calls"
        totals["broken_calls"] += result["broken_call"] is not None
    return totals


def archived_broken_call_report(prefix, root, *, wellformed):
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
    return max_leak.report(prefix)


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
    if hasattr(max_leak, "broken_call"):
        report, worst = (
            archived_broken_call_report(prefix, root, wellformed=wellformed)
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
    else:
        report = max_leak.report(prefix)
    assert report["status"] == "fail"
    assert [report["leak"][k] for k in ("pairs", "decomp_failed", "cal1_failed")] == [100, 3, 14]
    assert [report["loop"][k] for k in ("trials", "decomp_flagged", "cal1_flagged")] == [9, 0, 0]
    completion = json.loads(launch.read_published_verdict(run / "step4-leak-attempt-2/verdict"))
    assert completion["numerics"] == numerics_ref and completion["binding_sha256"] == sha
    assert completion["completion_ids_sha256"] == [
        max_leak.completion_ids_digest(root, i) for i in range(4)
    ]
    print(
        "4b archived: 4 visits, 100 pairs, 3/14 failures, 0/0 loops, FAIL; hosted",
        dict(counts),
        flush=True,
    )
    if hasattr(max_leak, "broken_call"):
        ids = max_leak.CompletionIds(vocabulary)
        wire = capture.synthetic_sse(capture.synthetic_events("tool_calls"))
        row = capture.receive_sse(ids.tap(io.BytesIO(wire)), vocabulary, observe=ids.observe)
        result = max_leak.broken_call(row["content_ids"], row["finish"], ids.tool_calls_wellformed)
        assert result is None, "valid tool call misclassified by the pending gate"
        print(
            "4b corrected reader: valid tool batch plus terminal tool_calls finish passed",
            flush=True,
        )


def quality(run, artifact, out, build):
    import max_screen
    import numpy as np
    import torch
    from iq_bank_decode import decode_bank
    from stage1_kl_weights import PackedWeights

    from tools.artifact.ggml_layouts import decode_iq_lane_tiles_plane
    from tools.convert.deepseek_v4_1_flash.profiles import DECOMP, layer_prefix, read_keep

    args = SimpleNamespace(
        step=4, previous_attempt=9, leak_attempt=2, allow_before_leak=False, build_dir=build
    )
    launch.require_leak_completion(run / "step4-attempt-2", args)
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
        try:
            max_screen.bos_gate(
                SimpleNamespace(out=out / "precision.json"), None, None, keep, None, ablation
            )
        except RuntimeError as error:
            if "outside 10%" not in str(error):
                raise
    assert launch.load(out / "bos.json") == archived and not archived["passed"]
    print("4a BOS archived: 14 inputs, 40 layers, FAIL", archived["failed_layers"], flush=True)
    from max_kl import opus_exclusions

    opus_exclusions()


def main():
    os.umask(0o077)
    for key in (*launch.GPU_OFF, "NVIDIA_VISIBLE_DEVICES"):
        assert os.getenv(key, "") in ("", "void")
    assert not any(Path(dev).exists() for dev in ("/dev/nvidiactl", "/dev/kfd", "/dev/dri"))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("3", "4b", "4a"))
    p.add_argument("run", type=Path)
    p.add_argument("artifact", type=Path)
    p.add_argument("leak", type=Path)
    p.add_argument("hosted", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("build")
    p.add_argument("--rehash", action="store_true", help="step 3: also reread the entire artifact")
    a = p.parse_args()
    if a.stage == "3":
        numerics(a.run, a.artifact, a.build, rehash=a.rehash)
    elif a.stage == "4b":
        ref, _ = archived_numerics(a.run, a.build)
        incident(a.run, a.leak, a.hosted, ref)
    else:
        a.out.mkdir(mode=0o700)
        quality(a.run, a.artifact, a.out, a.build)


if __name__ == "__main__":
    main()
