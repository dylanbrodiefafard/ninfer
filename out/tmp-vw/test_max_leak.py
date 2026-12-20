import errno
import hashlib
import io
import json
import math
import os
import stat
import threading
import time
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import max_gpu as gpu
import max_leak as leak
import max_profile as profile
import pytest

from tools.reference import deepseek_v4_1_flash as reference_package

EXECUTABLE = dict(image_id="sha256:" + "a" * 64, server_sha256="b" * 64, build_dir=profile.BUILD)


@pytest.fixture(autouse=True)
def turnctl_capture(monkeypatch):
    # Production mounts the sibling capture module inside this package for the 4b worker.
    reference = profile.TURNCTL / "tools/reference/deepseek_v4_1_flash"
    monkeypatch.setattr(
        reference_package, "__path__", [*reference_package.__path__, str(reference)]
    )
    from tools.reference.deepseek_v4_1_flash import leak_gate_1214

    return leak_gate_1214


def block(index, *, attempt=1, binding_sha256=None):
    arm, group = leak.BLOCKS[index]
    return dict(
        block=index,
        arm=arm,
        binding_sha256=binding_sha256,
        settings=dict(placement=arm, usable_bytes=[4, 5, 6]),
        attempt=attempt,
        started_unix_ns=index * 10,
        ended_unix_ns=index * 10 + 9,
        leak=[
            dict(
                seed=seed,
                failure=int(arm == "cal1" and seed <= leak.FIRST_SEED + 6),
                finish=0,
                broken_call=None,
                content_logprobs=[[-0.1, [[16, -3.0]]]],
                response_id=f"chatcmpl-{arm}-{seed}",
                markers=0,
            )
            for seed in leak.schedule(group)
        ],
        loop=[
            dict(
                trial=i,
                seed=leak.LOOP_TRIALS[i][1],
                outcome=None
                if i == 0 or (i == 2 and arm == "cal1")
                else int(i == 1 and arm == "decomp"),
            )
            for i in leak.loop_indices(group)
        ],
    )


def judgement(blocks):
    """Judged codes: the six cal1 automated failures are deliberation leaks, the rest complete."""
    return {
        (b["arm"], row["seed"]): "LEAK_DELIBERATION" if row["failure"] else "COMPLETE"
        for b in blocks
        for row in b["leak"]
    }


def test_paired_scores_and_censored_loop_trials():
    blocks = [block(index) for index in range(4)]
    assert leak.report(blocks)["status"] == "awaiting_judgement"
    result = leak.report(blocks, judgement(blocks))
    assert result["status"] == "pass"
    assert (result["leak"]["decomp_judged_failures"], result["leak"]["cal1_judged_failures"]) == (
        0,
        6,
    )
    assert result["leak"]["pairs"] == 100
    assert result["leak"]["cal1_only"] == 6
    assert result["leak"]["mcnemar_exact_p"] == 0.03125
    assert [row["cal1_only"] for row in result["leak"]["by_group"]] == [6, 0]
    assert result["loop"]["common_observed"] == 7
    assert result["loop"]["cal1_missing_only"] == 1
    assert result["loop"]["both_missing"] == 1
    assert result["loop"]["censored_pairs"] == 2
    assert result["loop"]["neither"] == 6
    assert result["loop"]["scheduled_risk_difference_bounds"] == pytest.approx([-1 / 9, 2 / 9])
    assert result["loop"]["candidate_only"] == 1
    assert result["loop"]["mcnemar_exact_p"] == 1.0
    blocks[0]["leak"][0]["broken_call"] = "cut_mid_call"
    result = leak.report(blocks, judgement(blocks))
    assert result["status"] == "fail"
    assert result["leak"]["decomp_broken_calls"] == {"cut_mid_call": 1}
    blocks[0]["leak"][0]["broken_call"] = None
    del blocks[0]["leak"][1]["broken_call"]
    with pytest.raises(KeyError):
        leak.report(blocks)
    blocks[0]["leak"][1]["broken_call"] = None
    codes = judgement(blocks)
    codes["decomp", blocks[0]["leak"][2]["seed"]] = "LEAK_DELIBERATION"
    codes["decomp", blocks[0]["leak"][3]["seed"]] = "CUT_MID_SENTENCE"
    assert leak.report(blocks, codes)["leak"]["decomp_judged_failures"] == 2
    assert leak.report(blocks, codes)["status"] == "fail"
    for row in blocks[0]["leak"][:2]:
        row["content_logprobs"] = [[-0.1, [[leak.THINK_CLOSE_ID, math.log(0.5)]]]]
    # Two decomp spikes still need complete judgement coverage before a terminal verdict.
    assert leak.report(blocks)["status"] == "awaiting_judgement"
    assert leak.report(blocks, judgement(blocks))["status"] == "fail"
    for row in blocks[0]["leak"][:2]:
        row["content_logprobs"] = []
    for row in blocks[1]["leak"]:
        row["failure"] = 0
    assert leak.report(blocks, judgement(blocks))["status"] == "inconclusive"


@pytest.mark.parametrize(
    ("cal1_tool_calls", "candidate_loop", "expected"),
    [(5, 0, "pass"), (6, 0, "fail"), (5, 1, "fail"), (5, None, "fail")],
)
def test_beat_cal1_checks_tool_margin_and_scheduled_loops(
    cal1_tool_calls, candidate_loop, expected
):
    blocks = [block(index) for index in range(4)]
    remaining = cal1_tool_calls
    for visit in blocks:
        for row in visit["leak"]:
            row["failure"] = 0  # An equal, clean control is admissible under beat-cal1.
            if visit["arm"] == "cal1" and remaining:
                row["finish"] = leak.FINISH_TOOL_CALLS
                remaining -= 1
        for row in visit["loop"]:
            row["outcome"] = candidate_loop if visit["arm"] == "decomp" and row["trial"] == 0 else 0
    codes = judgement(blocks)
    assert leak.report(blocks, codes)["status"] == "inconclusive"
    relative = leak.report(blocks, codes, release_rule="beat-cal1")
    assert relative["status"] == expected
    assert relative["checks"]["tool_calls"] == (cal1_tool_calls == 5)
    assert relative["checks"]["loops"] == (candidate_loop == 0)
    assert not relative["improved_over_cal1"]


def json_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(finish, cause):
    """The request_done result the server logs for a row with this wire finish."""
    if finish == leak.FINISH_LENGTH:
        return dict(finish_reason="output_limit", stop_cause="length", tool_call_count=0)
    calls = int(finish == leak.FINISH_TOOL_CALLS)
    return dict(finish_reason="stop_token", stop_cause=cause, tool_call_count=calls)


def write_replies(root, blocks):
    """The completion-ids sidecars the judge reads: one reply record per leak row."""
    for b in blocks:
        leak.save_completion_ids(
            root,
            b["block"],
            b["binding_sha256"],
            dict(
                warmup=None,
                leak=[dict(seed=row["seed"], token_ids=[5, row["seed"] % 7]) for row in b["leak"]],
                loop=[],
            ),
        )


def judged_rows(work, codes):
    return [
        dict(
            arm=i["arm"],
            seed=i["seed"],
            code=codes[i["arm"], i["seed"]],
            capture_sha256=i["capture_sha256"],
        )
        for i in work
    ]


def write_logs(root, blocks, *, cause=lambda _seed: "eos", skip=()):
    for b in blocks:
        lines = [
            json.dumps(
                dict(
                    artifact_type="ninfer_serve_request_log",
                    schema_version=25,
                    event="request_done",
                    request=dict(
                        protocol="openai_chat_completions", response_id=row["response_id"]
                    ),
                    result=record(row["finish"], cause(row["seed"])),
                )
            )
            for row in b["leak"]
            if row["seed"] not in skip
        ]
        leak.request_log_path(root, b["block"]).write_text("\n".join(lines) + "\n")


def test_judge_worklist_and_coverage(tmp_path):
    blocks = [block(index) for index in range(4)]
    terminators = {leak.FIRST_SEED + 3, leak.FIRST_SEED + 60}
    write_logs(
        tmp_path,
        blocks,
        cause=lambda seed: "content_close" if seed in terminators else "eos",
    )
    with pytest.raises(RuntimeError, match="sidecar missing"):
        leak.judge_worklist(tmp_path, blocks)
    write_replies(tmp_path, blocks)
    blocks[1]["leak"][0]["content_logprobs"] = [[-0.1, [[leak.THINK_CLOSE_ID, math.log(0.4)]]]]
    late = max(row["seed"] for row in blocks[0]["leak"])
    for row in blocks[0]["leak"]:
        row["markers"] = int(row["seed"] in (leak.FIRST_SEED + 1, late))
    work = leak.judge_worklist(tmp_path, blocks)
    sets = Counter(tuple(item["sets"]) for item in work)
    assert sets == {
        ("terminator",): 4,
        ("precursor",): 1,
        ("eos_sample",): 39,
        ("marker", "eos_sample"): 1,
        ("marker",): 1,
    }
    eos = sorted(i["seed"] for i in work if i["arm"] == "decomp" and "eos_sample" in i["sets"])
    assert eos[0] == leak.FIRST_SEED + 1 and len(eos) == leak.EOS_SAMPLE
    assert leak.read_judgement(tmp_path, blocks) == (None, None)
    digest = hashlib.sha256(json.dumps(work, sort_keys=True).encode()).hexdigest()
    rows = judged_rows(work, {(i["arm"], i["seed"]): "COMPLETE" for i in work})
    (tmp_path / "judged.json").write_text(json.dumps(dict(worklist_sha256=digest, rows=rows)))
    codes, attestation = leak.read_judgement(tmp_path, blocks)
    assert len(codes) == len(work)
    judged_sha256 = json_sha(tmp_path / "judged.json")
    assert attestation == dict(worklist_sha256=digest, judged_sha256=judged_sha256)
    # A code must name the digest of the reply it judged.
    unbound = [dict(rows[0], capture_sha256="0" * 64), *rows[1:]]
    (tmp_path / "judged.json").write_text(json.dumps(dict(worklist_sha256=digest, rows=unbound)))
    with pytest.raises(RuntimeError, match="another reply"):
        leak.read_judgement(tmp_path, blocks)
    # A replaced reply changes its digest, so the earlier judgement no longer applies.
    (tmp_path / "judged.json").write_text(json.dumps(dict(worklist_sha256=digest, rows=rows)))
    blocks[0]["leak"][0]["seed"], seed = -1, blocks[0]["leak"][0]["seed"]
    write_replies(tmp_path, blocks[:1])
    blocks[0]["leak"][0]["seed"] = seed
    with pytest.raises(RuntimeError, match="does not cover the block"):
        leak.read_judgement(tmp_path, blocks)
    sidecar = json.loads(leak.completion_ids_path(tmp_path, 0).read_bytes())
    sidecar["leak"][0]["seed"] = seed
    sidecar["leak"][0]["token_ids"] = [9, 9]
    leak.completion_ids_path(tmp_path, 0).write_text(json.dumps(sidecar))
    with pytest.raises(RuntimeError):
        leak.read_judgement(tmp_path, blocks)
    write_replies(tmp_path, blocks[:1])
    for broken in (rows[1:], [*rows[:-1], dict(rows[-1], code="MAYBE")]):
        (tmp_path / "judged.json").write_text(json.dumps(dict(worklist_sha256=digest, rows=broken)))
        with pytest.raises(leak.IncompleteJudgement):
            leak.read_judgement(tmp_path, blocks)
    (tmp_path / "judged.json").write_text(json.dumps(dict(worklist_sha256="0" * 64, rows=rows)))
    with pytest.raises(RuntimeError):
        leak.read_judgement(tmp_path, blocks)
    write_logs(tmp_path, blocks, skip={leak.FIRST_SEED + 5})
    with pytest.raises(RuntimeError):
        leak.judge_worklist(tmp_path, blocks)
    write_logs(tmp_path, blocks)
    del blocks[2]["leak"][0]["markers"]
    with pytest.raises(RuntimeError):
        leak.judge_worklist(tmp_path, blocks)


def test_join_is_one_to_one_and_lists_length_finishes(tmp_path):
    blocks = [block(index) for index in range(4)]
    blocks[3]["leak"][2]["finish"] = leak.FINISH_LENGTH
    write_logs(tmp_path, blocks)
    write_replies(tmp_path, blocks)
    work = {(i["arm"], i["seed"]): i for i in leak.judge_worklist(tmp_path, blocks)}
    assert work["decomp", blocks[3]["leak"][2]["seed"]]["sets"] == ["length"]
    # A length record behind a stop row fails closed.
    blocks[3]["leak"][2]["finish"] = 0
    with pytest.raises(RuntimeError, match="wire finish"):
        leak.judge_worklist(tmp_path, blocks)
    # One record cannot back two sealed rows.
    blocks = [block(index) for index in range(4)]
    write_logs(tmp_path, blocks)
    blocks[1]["leak"][0]["response_id"] = blocks[1]["leak"][1]["response_id"]
    with pytest.raises(RuntimeError, match="duplicate sealed"):
        leak.judge_worklist(tmp_path, blocks)
    # A row joins only its own block's log.
    blocks = [block(index) for index in range(4)]
    blocks[1]["leak"][0]["response_id"] = "chatcmpl-elsewhere"
    write_logs(tmp_path, blocks)
    blocks[0]["leak"][0]["response_id"] = "chatcmpl-elsewhere"
    blocks[1]["leak"][0]["response_id"] = "chatcmpl-decomp-moved"
    with pytest.raises(RuntimeError, match="without a server stop cause"):
        leak.judge_worklist(tmp_path, blocks)


@pytest.mark.parametrize(
    "content,count",
    [
        ("The commit count is 3.", 0),
        ("Done.\n\nThe user wants a shorter draft. Let me refine it. Keep concise.", 3),
        ("```\nthe user = load()\n```\nHere it is.", 0),
        ("```\nunterminated the user", 0),
        ("Wait\nActually, I think so. Good catch.", 3),
    ],
)
def test_deliberation_markers(content, count):
    assert leak.deliberation_markers(content) == count


@pytest.mark.parametrize(
    "content,finish,wellformed,reason",
    [
        ([5, 6], 0, None, None),
        ([5, leak.DSML_ID, 6], 0, None, "dsml_in_content"),
        ([5, leak.DSML_ID], 1, None, "cut_mid_call"),
        ([5, 6], 1, None, None),
        ([5, 6], 2, True, None),
        ([5, 6], 2, False, "malformed_call"),
        ([5, 6], 2, None, "malformed_call"),
    ],
)
def test_broken_call(content, finish, wellformed, reason):
    assert leak.broken_call(content, finish, wellformed) == reason


def _chunk(delta, finish=None):
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    return b"data: " + json.dumps({"choices": [choice]}).encode()


@pytest.mark.parametrize(
    "arguments,expected",
    [
        ("{}", True),
        ('{"a": 1}', True),
        ("{", False),
        ("[]", False),
        ('{"n": NaN}', False),
        ('{"n": Infinity}', False),
        ('{"n": -Infinity}', False),
    ],
)
def test_tap_checks_batches_and_ignores_the_finish_chunk(arguments, expected):
    ids = leak.CompletionIds({})
    call = {
        "index": 0,
        "id": "c",
        "type": "function",
        "function": {"name": "a", "arguments": arguments},
    }
    # The server's real sequence: the batch chunk, then the finish chunk with an empty delta.
    lines = [_chunk({"tool_calls": [call]}), _chunk({}, "tool_calls"), b"data: [DONE]"]
    assert list(ids.tap(lines)) == lines
    assert ids.tool_calls_wellformed is expected


def test_tap_without_tools_stays_unset():
    ids = leak.CompletionIds({})
    list(ids.tap([_chunk({"content": "x"}), _chunk({}, "stop")]))
    assert ids.tool_calls_wellformed is None


def test_interrupted_visit_restarts_only_unsealed_block(tmp_path, monkeypatch):
    campaign = tmp_path / "campaign"
    (campaign / "step2").mkdir(parents=True)
    (campaign / "attempt-2").mkdir()
    artifact = campaign / "step2/superset.ninfer"
    artifact.write_bytes(b"passed pack")
    for attempt in ("step3", "step3-attempt-2"):
        (campaign / attempt).mkdir()
        profile.publish_verdict(
            campaign / attempt,
            dict(
                status="PASS", artifact=profile.artifact_identity(artifact), executable=EXECUTABLE
            ),
            SimpleNamespace(check=lambda: None),
        )
    (tmp_path / "tokenizer.json").touch()
    engram = tmp_path / "engram"
    engram.touch()
    reference = tmp_path / "tools/reference/deepseek_v4_1_flash"
    reference.mkdir(parents=True)
    for name in ("leak_gate_1214.py", "post_answer_deliberation.py"):
        (reference / name).touch()
    for key, value in dict(
        PRIVATE=tmp_path, SOURCE=tmp_path, ENGRAM=engram, TURNCTL=tmp_path
    ).items():
        monkeypatch.setattr(profile, key, value)
    monkeypatch.setattr(profile, "check_idle", lambda *_, **__: None)
    monkeypatch.setattr(profile, "container", lambda *_, image_id: ["test-container", image_id])
    environment = dict(EXECUTABLE)
    monkeypatch.setattr(profile, "runner_executable", lambda *_: dict(environment))
    root = tmp_path / "private-seals"
    args = SimpleNamespace(
        leak_out=root,
        request=Path("private-875"),
        request_sha256="875",
        port=18077,
        loop_panel=Path("private-loop"),
        loop_panel_sha256="S37",
        step=5,
        attempt=1,
        previous_attempt=1,
        build_dir=EXECUTABLE["build_dir"],
        release_rule="strict",
    )
    visits = []

    def run(command, fds, **kwargs):
        assert fds == [4, 5] and kwargs["container"]
        index = int(command[command.index("--block") + 1])
        assert kwargs["cap"] == 3 * leak.BLOCK_ESTIMATES[index]
        assert command[1] == command[command.index("--image-id") + 1] == EXECUTABLE["image_id"]
        visits.append(index)
        if visits == [0, 1]:
            (root / "unpublished").write_text('{"block":1')
            raise RuntimeError("interrupted")
        binding_sha256 = command[command.index("--binding-sha256") + 1]
        assert binding_sha256 == hashlib.sha256((root / "inputs.json").read_bytes()).hexdigest()
        inputs = block(index, attempt=args.attempt, binding_sha256=binding_sha256)
        if index == 2:
            inputs["settings"] = dict(placement="drifted", usable_bytes=[3, 5, 6])
        leak.write_seal(leak.seal_path(root, index), inputs)
        write_logs(root, [inputs])
        write_replies(root, [inputs])  # The judged replies; without them no verdict is published.

    guard = SimpleNamespace(run=run, check=lambda: None)
    artifact.write_bytes(b"wrong pack!")
    with pytest.raises(RuntimeError, match="packed artifact content changed"):
        profile.leak_campaign(args, campaign / "attempt-1", guard, [4, 5])
    assert not visits and not root.exists()
    artifact.write_bytes(b"passed pack")
    # A failed visit (here interrupted; equally a truncated capture) seals no block: capture
    # coverage is incomplete, so the stage publishes no verdict.
    with pytest.raises(profile.AwaitingJudgement, match="block 2 visit failed: interrupted"):
        profile.leak_campaign(args, campaign / "attempt-1", guard, [4, 5])
    assert not (root / "summary.json").exists()
    original_binding = (root / "inputs.json").read_bytes()
    artifact.rename(artifact.with_suffix(".old"))
    artifact.write_bytes(b"passed pack")
    args.attempt = 2
    args.previous_attempt = 2
    with pytest.raises(RuntimeError, match="sealed replay inputs"):
        profile.leak_campaign(args, campaign / "attempt-2", guard, [4, 5])
    args.previous_attempt = 1
    environment["image_id"] = "sha256:" + "c" * 64
    with pytest.raises(RuntimeError, match="environment changed"):
        profile.leak_campaign(args, campaign / "attempt-2", guard, [4, 5])
    assert visits == [0, 1]
    environment.update(EXECUTABLE)
    first = leak.seal_path(root, 0)
    original = first.read_bytes()
    leak.write_seal(first, dict(json.loads(original), binding_sha256="unrelated"))
    with pytest.raises(RuntimeError, match="invalid sealed ABBA block"):
        profile.leak_campaign(args, campaign / "attempt-2", guard, [4, 5])
    first.write_bytes(original)
    with pytest.raises(RuntimeError, match="awaiting_judgement"):
        profile.leak_campaign(args, campaign / "attempt-2", guard, [4, 5])
    assert not (campaign / "attempt-2/verdict").exists()
    prefix = leak.read_prefix(root, json_sha(root / "inputs.json"))
    work = leak.judge_worklist(root, prefix)
    codes = judgement(prefix)
    digest = hashlib.sha256(json.dumps(work, sort_keys=True).encode()).hexdigest()
    rows = judged_rows(work, codes)
    (root / "judged.json").write_text(json.dumps(dict(worklist_sha256=digest, rows=rows)))
    profile.leak_campaign(args, campaign / "attempt-2", guard, [4, 5])
    completion = json.loads((campaign / "attempt-2/verdict").read_bytes())
    assert (root / "inputs.json").read_bytes() == original_binding
    assert completion["artifact"] == profile.pack_content(profile.artifact_identity(artifact))
    assert completion["status"] == "PASS" and completion["incident_status"] == "pass"
    assert json.loads((root / "inputs.json").read_bytes())["release_rule"] == "strict"
    assert completion["release_rule"] == completion["judgement"]["release_rule"] == "strict"
    assert completion["numerics"]["path"] == "step3/verdict"
    for index, digest in enumerate(completion["completion_ids_sha256"]):
        path = root / f"block-{index + 1:02d}-completion-ids.json"
        assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
        assert path.stat().st_mode & 0o777 == 0o600
    assert visits == [0, 1, 1, 2, 3]
    result = json.loads((root / "summary.json").read_bytes())
    assert result["status"] == "pass"
    assert [visit["attempt"] for visit in result["visits"]] == [1, 2, 2, 2]
    assert result["visits"][2]["placement"] == "drifted"
    assert result["visits"][2]["usable_bytes"] == [3, 5, 6]
    changed = leak.seal_path(root, 2)
    original = changed.read_bytes()
    row = json.loads(original)
    row["settings"]["usable_bytes"] = [4, 5, 6]
    leak.write_seal(changed, row)
    with pytest.raises(RuntimeError, match="placement changed at equal usable budgets"):
        leak.read_prefix(root, completion["binding_sha256"])
    changed.write_bytes(original)
    for key in EXECUTABLE:
        environment[key] = "changed"
        with pytest.raises(RuntimeError, match="environment changed"):
            profile.leak_campaign(args, campaign / "attempt-3", guard, [4, 5])
        environment.update(EXECUTABLE)
    args.release_rule = "beat-cal1"
    with pytest.raises(RuntimeError, match="inputs or executable environment changed"):
        profile.leak_campaign(args, campaign / "attempt-3", guard, [4, 5])
    args.release_rule = "strict"
    args.loop_panel_sha256 = "changed"
    with pytest.raises(RuntimeError, match="inputs or executable environment changed"):
        profile.leak_campaign(args, campaign / "attempt-3", guard, [4, 5])


@pytest.mark.parametrize(
    ("change", "fault"),
    [("before", None), ("during", None)]
    + [(None, fault) for fault in (None, "write", "file-fsync", "replace", "dir-fsync")],
)
def test_leak_worker_seals_before_optional_capture(tmp_path, monkeypatch, change, fault):
    artifact = tmp_path / "superset.ninfer"
    artifact.write_bytes(b"passed pack")
    engram = tmp_path / "engram"
    engram.touch()
    binding = dict(
        executable=EXECUTABLE,
        artifact=profile.artifact_identity(artifact),
        engram=profile.file_stamp(engram),
    )
    path = tmp_path / "inputs.json"
    leak.write_seal(path, binding)
    args = SimpleNamespace(
        block=0,
        attempt=1,
        leak_out=tmp_path,
        request=None,
        request_sha256=None,
        loop_panel=None,
        loop_panel_sha256=None,
        engram=str(engram),
        image_id=EXECUTABLE["image_id"],
        binding_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    monkeypatch.setattr(gpu.gpu, "BUILD", Path(EXECUTABLE["build_dir"]))
    monkeypatch.setattr(gpu.gpu, "SUPER", str(artifact))
    monkeypatch.setattr(gpu.gpu, "PORT", 0)
    monkeypatch.setattr(gpu, "server_sha256", lambda: EXECUTABLE["server_sha256"])
    monkeypatch.setattr(
        reference_package,
        "leak_gate_1214",
        SimpleNamespace(token_ids=lambda _: None),
        raising=False,
    )
    monkeypatch.setattr(leak, "inputs", lambda *_: (None, None))
    rows = block(0)
    monkeypatch.setattr(leak, "collect", lambda *_: (rows["leak"], rows["loop"], dict(warmup=[])))
    monkeypatch.setattr(gpu, "leak_settings", lambda *_: rows["settings"])

    @contextmanager
    def server(*_):
        yield ""
        if change == "during":
            artifact.write_bytes(b"wrong pack!")

    monkeypatch.setattr(gpu, "leak_server", server)
    if change == "before":
        artifact.write_bytes(b"wrong pack!")
    seal = leak.seal_path(tmp_path, 0)
    sidecar = leak.completion_ids_path(tmp_path, 0)
    save = leak.save_completion_ids
    injected = False

    def no_space(*_):
        nonlocal injected
        injected = True
        raise OSError(errno.ENOSPC, "injected sidecar failure")

    def partial_write(_data, stream, **_):
        stream.write('{"block":')
        stream.flush()
        no_space()

    fsync = os.fsync

    def fsync_fault(fd):
        directory = stat.S_ISDIR(os.fstat(fd).st_mode)
        if (fault == "dir-fsync" and directory) or (fault == "file-fsync" and not directory):
            no_space()
        fsync(fd)

    def save_after_seal(*capture_args):
        assert len(leak.read_prefix(tmp_path, args.binding_sha256)) == 1
        before = set(tmp_path.iterdir())
        with monkeypatch.context() as patch:
            if fault == "write":
                patch.setattr(json, "dump", partial_write)
            elif fault == "replace":
                patch.setattr(os, "replace", no_space)
            elif fault is not None:
                patch.setattr(os, "fsync", fsync_fault)
            save(*capture_args)
        assert set(tmp_path.iterdir()) == before | ({sidecar} if fault is None else set())

    monkeypatch.setattr(leak, "save_completion_ids", save_after_seal)
    if change is not None:
        phase = 1 if change == "before" else 6
        with pytest.raises(RuntimeError, match=f"phase={phase}"):
            gpu.leak_block(args)
        assert not seal.exists()
    else:
        gpu.leak_block(args)
        prefix = leak.read_prefix(tmp_path, args.binding_sha256)
        assert len(prefix) == 1 and prefix[0]["leak"] == rows["leak"]
        digest = leak.completion_ids_digest(tmp_path, 0)
        assert injected == (fault is not None)
        if fault is None:
            assert digest == hashlib.sha256(sidecar.read_bytes()).hexdigest()
        else:
            assert digest is None


def mock_chat_response(monkeypatch, wire):
    calls = []

    def response():
        calls.append(1)
        stream = io.BytesIO(wire)
        stream.status = 200
        return stream

    monkeypatch.setattr(
        leak.http.client,
        "HTTPConnection",
        lambda *_args, **_kwargs: SimpleNamespace(
            request=lambda *_: None,
            getresponse=response,
            close=lambda: None,
        ),
    )
    return calls


@pytest.mark.parametrize(
    ("finish", "channel", "total"),
    [
        ("stop", "content", 1),
        ("stop", "reasoning_content", 3),
        ("length", "reasoning_content", 1),
        ("tool_calls", None, 48),
        ("tool_calls", "content", 50),
    ],
)
def test_both_readers_accept_serializer_sequence(
    monkeypatch, turnctl_capture, finish, channel, total
):
    capture = turnctl_capture
    events = capture.synthetic_events(finish, channel, completion_tokens=total)
    visible = [16] if channel == "content" else []
    reasoning = [16] if channel == "reasoning_content" else []
    if finish == "tool_calls":
        batch = events[-3]["choices"][0]["delta"]["tool_calls"]
        batch.append(
            dict(
                batch[0],
                index=1,
                id="call_second",
                function=dict(name="second", arguments='{"x": 1}'),
            )
        )
        if channel == "content":
            # The provider can flush content before the tools without new logprobs.
            flush = deepcopy(events[1])
            tokens = events[1]["choices"][0]["logprobs"]["content"]
            tokens.extend(flush["choices"][0]["logprobs"]["content"])
            flush["choices"][0]["logprobs"]["content"] = []
            events.insert(2, flush)
            visible = [16, 16]
    wire = capture.synthetic_sse(events)
    mock_chat_response(monkeypatch, wire)
    vocabulary = {b".": 16}
    incident_ids = leak.CompletionIds(vocabulary)
    incident = capture.receive_sse(
        io.BytesIO(wire), vocabulary, warmup=True, observe=incident_ids.observe
    )
    assert incident["content_ids"] == visible and incident["reasoning_ids"] == reasoning
    assert incident["completion_tokens"] == total
    loop = leak.loop_sample(0, {}, capture.PROMPT_TOKENS, 1, ids=leak.CompletionIds(vocabulary))
    assert loop["outcome"] == loop["deadline"] == 0
    assert loop["capture"] == incident_ids.record(total, finish=incident["finish"], complete=True)
    assert loop["capture"]["token_ids"] == reasoning + visible
    assert loop["capture"]["full_count_match"] == int(total == len(reasoning + visible))


@pytest.mark.parametrize(
    ("variant", "capture_kind", "loop_kind"),
    [
        ("finish", "FINISH_OR_USAGE", "LOOP_FINISH"),
        ("trailer", "FINISH_OR_USAGE", "LOOP_FINISH"),
        ("conflict", "DUPLICATE_USAGE", "LOOP_USAGE"),
        ("extra", "DUPLICATE_USAGE", "LOOP_USAGE"),
        ("early", "DUPLICATE_USAGE", "LOOP_USAGE"),
        ("usage-on-role", "DUPLICATE_USAGE", "LOOP_USAGE"),
        ("usage-on-delta", "DUPLICATE_USAGE", "LOOP_USAGE"),
        ("usage-on-tool", "DUPLICATE_USAGE", "LOOP_USAGE"),
        ("missing-role", "CHOICE", "LOOP_CHOICE"),
        ("multichoice", "CHOICE", "LOOP_CHOICE"),
        ("no-tools", "CHOICE", "LOOP_CHOICE"),
        ("missing-name", "CHOICE", "LOOP_CHOICE"),
        ("tool-index", "CHOICE", "LOOP_CHOICE"),
        ("second-batch", "CHOICE", "LOOP_CHOICE"),
        ("delta-after-tools", "CHOICE", "LOOP_CHOICE"),
        ("wrong-tool-finish", "CHOICE", "LOOP_CHOICE"),
        ("no-done", "TERMINATOR", "LOOP_FINISH"),
        ("after-done", "TERMINATOR", "LOOP_FINISH"),
        ("comment", "MALFORMED_EVENT", "LOOP_EVENT"),
        ("stream-error", "STREAM_ERROR", "LOOP_STREAM"),
    ],
)
def test_both_readers_reject_non_serializer_sequences(
    monkeypatch, turnctl_capture, variant, capture_kind, loop_kind
):
    capture = turnctl_capture
    events = capture.synthetic_events("tool_calls", "content", completion_tokens=24)
    if variant == "finish":
        events.pop()
    elif variant == "trailer":
        events[-2]["usage"] = None
    elif variant == "conflict":
        events[-1] = deepcopy(events[-1])
        events[-1]["usage"]["prompt_tokens_details"]["ninfer"]["ttft_ms"] += 1
    elif variant == "extra":
        events.append(events[-1])
    elif variant == "early":
        events.insert(1, events.pop())
    elif variant.startswith("usage-on-"):
        index = ("usage-on-role", "usage-on-delta", "usage-on-tool").index(variant)
        events[index]["usage"] = events[-1]["usage"]
    elif variant == "missing-role":
        events.pop(0)
    elif variant == "multichoice":
        events[1]["choices"].append(events[1]["choices"][0])
    elif variant == "no-tools":
        events.pop(2)
    elif variant in {"missing-name", "tool-index"}:
        call = events[2]["choices"][0]["delta"]["tool_calls"][0]
        if variant == "missing-name":
            call["function"]["name"] = ""
        else:
            call["index"] = 1
    elif variant == "second-batch":
        events.insert(3, events[2])
    elif variant == "delta-after-tools":
        events.insert(3, events[1])
    elif variant == "wrong-tool-finish":
        events[-2]["choices"][0]["finish_reason"] = "stop"
    elif variant == "stream-error":
        events[1:] = [{"error": {"message": "synthetic failure"}}]
    wire = capture.synthetic_sse(events, done=variant not in {"no-done", "stream-error"})
    if variant == "after-done":
        wire += capture.synthetic_sse(events[-1:], done=False)
    elif variant == "comment":
        wire = b": synthetic keepalive\n\n" + wire
    mock_chat_response(monkeypatch, wire)
    with pytest.raises(capture.CaptureError) as incident:
        capture.receive_sse(io.BytesIO(wire), {b".": 16})
    assert incident.value.kind == capture.CaptureFailure[capture_kind]
    with pytest.raises(leak.ReplayError) as loop:
        leak.loop_sample(0, {}, capture.PROMPT_TOKENS, 1)
    assert loop.value.kind == leak.Phase3Failure[loop_kind]


@pytest.mark.parametrize(
    ("finish", "total", "arguments", "kind"),
    [
        ("stop", 1, None, "OUTPUT_CAPTURE"),
        ("tool_calls", 24, '{"x":', "OUTPUT_CAPTURE"),
        ("tool_calls", 0, "{}", "COMPLETION_USAGE"),
    ],
)
def test_collect_refuses_invalid_warmup_before_scoring(
    monkeypatch, turnctl_capture, finish, total, arguments, kind
):
    capture = turnctl_capture
    events = capture.synthetic_events(finish, None, completion_tokens=total)
    if arguments is not None:
        events[1]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] = arguments
    calls = mock_chat_response(monkeypatch, capture.synthetic_sse(events))
    with pytest.raises(capture.CaptureError) as warmup:
        leak.collect(0, 0, {}, [], capture, {b".": 16}, lambda: None, lambda: None)
    assert warmup.value.kind == capture.CaptureFailure[kind]
    assert calls == [1]


@pytest.mark.parametrize("idle", [False, True])
def test_loop_settle_retries_transients_without_accepting_busy_scheduler(monkeypatch, idle):
    now = 0.0
    timeouts = []

    def sleep(seconds):
        nonlocal now
        now += seconds

    @contextmanager
    def request(path, *, timeout):
        assert path == "/metrics.json"
        timeouts.append(timeout)
        if len(timeouts) == 1:
            raise OSError("synthetic disconnect")
        if len(timeouts) == 2:
            yield io.BytesIO(b"{")
        elif len(timeouts) == 3:
            yield io.BytesIO(b'{"scheduler":{"running":false,"waiting":0}}')
        else:
            sleep(min(timeout, 2.5))
            running = 0 if idle and len(timeouts) == 5 else 1
            yield io.BytesIO(json.dumps(dict(scheduler=dict(running=running, waiting=0))).encode())

    monkeypatch.setattr(gpu, "time", SimpleNamespace(monotonic=lambda: now, sleep=sleep))
    monkeypatch.setattr(gpu.gpu, "request", request)
    if idle:
        gpu.settle_loop()
        assert timeouts == [3] * 5
    else:
        with pytest.raises(leak.ReplayError) as error:
            gpu.settle_loop()
        assert error.value.kind == leak.Phase3Failure.LOOP_SETTLE
        assert now == 15 and timeouts[-1] == 0.5


def test_loop_settle_bounds_a_blocked_metrics_response(monkeypatch):
    @contextmanager
    def request(path, *, timeout):
        assert path == "/metrics.json" and 0 < timeout <= 0.2
        time.sleep(5)
        yield io.BytesIO(b'{"scheduler":{"running":0,"waiting":0}}')

    monkeypatch.setattr(gpu.gpu, "request", request)
    monkeypatch.setattr(gpu, "LOOP_SETTLE_SECONDS", 0.2)
    start = time.monotonic()
    with pytest.raises(leak.ReplayError) as error:
        gpu.settle_loop()
    assert error.value.kind == leak.Phase3Failure.LOOP_SETTLE
    assert time.monotonic() - start < 1.5


def test_loop_stream_deadline_preserves_only_completed_repetition_boundaries(turnctl_capture):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.end_headers()
            prefix = "\n".join(f"Synthetic line {i}" for i in range(20))
            if request["closed"]:
                prefix += "\n"
            events = turnctl_capture.synthetic_events(
                "length", "reasoning_content", completion_tokens=leak.LOOP_CAP
            )
            events[1]["choices"][0]["delta"]["reasoning_content"] = prefix
            events[1]["choices"][0]["logprobs"]["reasoning_content"] = []
            # A trial can time out before the finish or after it but before the trailer.
            prefix = events[:-1] if request.get("cap_hit") else events[:-2]
            self.wfile.write(turnctl_capture.synthetic_sse(prefix, done=False))
            time.sleep(0.5)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            for closed, expected in ((False, None), (True, 1)):
                row = leak.loop_sample(server.server_port, {"closed": closed}, 1, 0.2)
                assert row["deadline"] == 1
                assert row["outcome"] == expected
                assert "Synthetic" not in json.dumps(row)
            ids = leak.CompletionIds({})
            row = leak.loop_sample(
                server.server_port,
                {"closed": False, "cap_hit": True},
                turnctl_capture.PROMPT_TOKENS,
                0.2,
                ids=ids,
            )
            assert row["capture"]["finish"] == 1 and not row["capture"]["full_count_match"]
            assert row["capture"]["stop_token_id"] is None
            assert row["deadline"] == row["cap_hit"] == row["outcome"] == 1
            assert row["repeated"] == 0
        finally:
            server.shutdown()
            thread.join()
    assert leak.repetition("\n\n".join(["Synthetic block"] * 10), complete=True)


def test_completion_ids_capture_stream_order_without_guessing_unpublished_tokens():
    ids = leak.CompletionIds({b"a": 1, b"b": 2, b"c": 3})
    for channel, tokens in [
        ("reasoning_content", [b"a"]),
        ("content", [b"b", b"?"]),
        ("reasoning_content", [b"c"]),
    ]:
        ids.observe({"logprobs": {channel: [{"bytes": list(token)} for token in tokens]}})
    row = ids.record(8, finish=2, complete=True)
    assert row["token_ids"] == [1, 2, None, 3]
    assert row["channel_spans"] == [[0, 0], [1, 1], [3, 0]]
    assert row["known_ids"] == 3 and row["finish"] == 2 and not row["full_count_match"]
    assert row["stop_token_id"] is None

    # A diagnostic decoding error does not discard a subsequently reported finish.
    ids = leak.CompletionIds({})
    ids.observe({"logprobs": {"content": [{}]}})
    assert ids.record(None, finish=None, complete=False)["finish"] is None
    row = ids.record(1, finish=0, complete=True)
    assert row["read_error"] == 1 and row["finish"] == 0 and row["stop_token_id"] is None


@pytest.mark.parametrize(
    "pre_term,status,phase", [(0, 0, 4), (7, 7, 4), (None, 7, 5), (None, 0, None)]
)
def test_leak_requires_owned_clean_shutdown(pre_term, status, phase):
    term = []
    job = SimpleNamespace(
        poll=lambda: pre_term, terminate=lambda: term.append(True), wait=lambda **_: status
    )
    if phase is None:
        gpu.stop_leak_server(job)
    else:
        with pytest.raises(gpu.LeakServerExit) as error:
            gpu.stop_leak_server(job)
        assert (error.value.phase, error.value.status) == (phase, status)
    assert bool(term) == (pre_term is None)
