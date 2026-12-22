import errno
import hashlib
import json
import os
import signal
import stat
import subprocess
import sys
from argparse import Namespace
from contextlib import contextmanager
from types import SimpleNamespace

import max_gpu
import max_kl
import max_leak
import max_profile
import numpy as np
import pytest
import stage1
from max_confirmation import check_bos, confirms_massive_activation
from max_gpu import admission, sentinel_comparison
from max_inputs import file_stamp, open_packed_snapshot
from max_kl_readout import read_absolute_kl, write_absolute_kl
from max_profile import predecessor, predecessor_verdict
from stage1_kl import kl_passes

from tools.artifact.container import (
    Artifact,
    ArtifactIdentity,
    ResourceSpec,
    TensorSpec,
    write_artifact,
)


@pytest.mark.parametrize("scenario", ["recovery", "busy", "cancelled"])
def test_idle_wait_requires_a_fresh_window(monkeypatch, scenario):
    now = 0.0

    def sleep(seconds):
        nonlocal now
        now += seconds

    def probe(deadline, check, *, select_device=False):
        check()
        if select_device:
            return stage1.UUID
        if scenario == "recovery" and now == 3:
            sleep(deadline - now)
            return None
        busy = 17 if scenario == "busy" or now == 1 else 0
        helpers = [(stage1.PCIS[0], 0, 0), (stage1.PCIS[1], busy, 4096)]
        return 24, 0, 0, helpers, None if busy else (62 * stage1.GIB, 41 * stage1.GIB)

    def check():
        if scenario == "cancelled" and now >= 2:
            raise RuntimeError("cancelled")

    monkeypatch.setattr(stage1, "time", SimpleNamespace(monotonic=lambda: now, sleep=sleep))
    monkeypatch.setattr(stage1, "idle_probe", probe)
    if scenario == "recovery":
        stage1.check_idle(61 * stage1.GIB, stage1.KL_GROUP_FLOOR, check=check)
        assert now == 9.5
    else:
        message = "17, 4096" if scenario == "busy" else "cancelled"
        with pytest.raises(RuntimeError, match=message):
            stage1.check_idle(61 * stage1.GIB, stage1.KL_GROUP_FLOOR, check=check)
        assert now == (120 if scenario == "busy" else 2)


@pytest.mark.parametrize("blocked_read", ["amd", "ram"])
@pytest.mark.parametrize("cancelled", [False, True])
def test_idle_probe_preempts_blocked_telemetry(monkeypatch, tmp_path, blocked_read, cancelled):
    # Exercise the real probe process and deadline without any GPU device access.
    import time

    child = None
    entered = tmp_path / "entered"
    spawn = subprocess.Popen
    script = f"""
import json, sys, time, types
from pathlib import Path
import stage1
watch = types.ModuleType('tools.reference.deepseek_v4_1_flash.measure_watchdog')
watch.gpu_sample = lambda uuid: (0, 0, set())
sys.modules[watch.__name__] = watch
stage1.sp.check_output = lambda *args: b'0'
def blocked():
    Path({str(entered)!r}).touch()
    time.sleep(30)
Path.read_text = lambda self: blocked() if {blocked_read == "amd"} else '0'
stage1.ram_headroom = blocked
print(json.dumps(stage1.idle_telemetry(False)))
"""

    def popen(args, **kwargs):
        nonlocal child
        child = spawn([*args[:2], script], **kwargs)
        return child

    def check():
        if cancelled and entered.exists():
            raise RuntimeError("cancelled")

    monkeypatch.setattr(stage1.sp, "Popen", popen)
    start = time.monotonic()
    if cancelled:
        with pytest.raises(RuntimeError, match="cancelled"):
            stage1.idle_probe(start + 5, check)
    else:
        assert stage1.idle_probe(start + 0.75, check) is None
    assert entered.exists()
    assert time.monotonic() - start < 2
    assert child.wait(timeout=1) == -signal.SIGKILL


def test_c2_pack_seals_only_the_source_bf16_embedding(tmp_path, monkeypatch):
    pytest.importorskip("conversion")
    import max_pack
    from stage1_kl_weights import PackedWeights

    from tools.convert.deepseek_v4_1_flash import pack_1214_delta as delta

    name = delta.EMBEDDING_NAME
    shape = (3, 256)
    q5 = TensorSpec(name, shape, "GGML_Q5_K", "ggml-block-rows-v1")
    bf16 = TensorSpec(name, shape, "BF16", "contiguous-le-v1")
    other = TensorSpec("text/output_norm", (256,), "FP32", "contiguous-le-v1")
    vocab = ResourceSpec("frontend/bpe_vocabulary.json", "raw-bytes-v1", 2)
    identity = ArtifactIdentity("deepseek-v4.1-flash", "gsq-rco-coder")
    q5_bytes = bytes(3 * 176)
    other_bytes = bytes(range(256)) * 4
    source_words = np.arange(768, dtype="<u2").reshape(shape) + 0x8000
    source_desc = SimpleNamespace(dtype="BF16", shape=shape, mmap_bytes=lambda: source_words)
    source = SimpleNamespace(descriptor=lambda key: {"embed.weight": source_desc}[key])
    base_path, output, freeze, verdict = (tmp_path / s for s in ("base", "c2", "freeze", "verdict"))
    write_artifact(base_path, identity, [(vocab, b"{}"), (q5, q5_bytes), (other, other_bytes)])
    freeze.write_bytes(b"sealed collection inputs")
    monkeypatch.setattr(delta, "BF16_EMBEDDING", bf16)
    monkeypatch.setattr(max_pack, "BF16_EMBEDDING", bf16)
    monkeypatch.setattr(max_pack, "Q5K_EMBEDDING", q5)
    monkeypatch.setattr(delta, "core_keep", lambda _: [])
    monkeypatch.setattr(delta, "base_specs", lambda _: [vocab, q5, other])
    with Artifact.open(base_path) as base:
        delta.assemble(
            Namespace(source_bf16_embedding=True, hot_mirror_min_bytes=0),
            base,
            source,
            None,
            [],
            [],
            output,
            delta.DECOMP,
            None,
            [],
        )
        max_pack.check_packed_embedding(
            base, file_stamp(base_path), freeze, verdict, source_bf16=False
        )
        verdict.write_bytes(b"{}")
        with pytest.raises(RuntimeError, match="expected packed source BF16"):
            max_pack.check_packed_embedding(
                base, file_stamp(base_path), freeze, verdict, source_bf16=True
            )
    source_raw = source_words.tobytes()
    max_leak.write_seal(
        verdict,
        dict(
            status="PASS",
            supervised=True,
            freeze_sha256=hashlib.sha256(freeze.read_bytes()).hexdigest(),
            embedding=dict(
                format="BF16", bytes=len(source_raw), sha256=hashlib.sha256(source_raw).hexdigest()
            ),
            importance=dict(kind="sealed", imatrix_sha256="c" * 64),
            artifact=file_stamp(output),
        ),
    )
    sealed = json.loads(verdict.read_bytes())
    with Artifact.open(output) as candidate:
        for receipt, message in (
            (dict(sealed, importance=dict(kind="unsealed-experiment")), "unsealed experimental"),
            (dict(sealed, artifact=[0, 0, 0, 0, 0]), "not the sealed one"),
        ):
            verdict.write_text(json.dumps(receipt))
            with pytest.raises(RuntimeError, match=message):
                max_pack.check_packed_embedding(
                    candidate, file_stamp(output), freeze, verdict, source_bf16=True
                )
        verdict.write_text(json.dumps(sealed))
        assert bytes(candidate.payload(name)) == source_raw
        assert bytes(candidate.payload(other.name)) == other_bytes
        # The qualification bridge reads these same packed rows, not source or Q5_K rows.
        ids = np.array([2, 0, 2, 1])
        actual = PackedWeights(candidate, None, [], delta.DECOMP).rows(
            "token_embd.weight", ids, "cpu"
        )
        np.testing.assert_array_equal(
            actual.numpy().view("<u4"), source_words[ids].astype("<u4") << 16
        )
        max_pack.check_packed_embedding(
            candidate, file_stamp(output), freeze, verdict, source_bf16=True
        )
        with pytest.raises(RuntimeError, match="expected inherited Q5_K"):
            max_pack.check_packed_embedding(
                candidate, file_stamp(output), freeze, verdict, source_bf16=False
            )
        with pytest.raises(RuntimeError, match="differs from the pack seal"):
            altered = tmp_path / "altered"
            write_artifact(altered, identity, [(bf16, source_raw[::-1])])
            with Artifact.open(altered) as tampered:
                max_pack.check_packed_embedding(
                    tampered, file_stamp(output), freeze, verdict, source_bf16=True
                )
        freeze.write_bytes(b"altered collection inputs")
        with pytest.raises(RuntimeError, match="differs from the pack seal"):
            max_pack.check_packed_embedding(
                candidate, file_stamp(output), freeze, verdict, source_bf16=True
            )


@pytest.mark.parametrize(
    "failure", [None, "worker", "file-fsync", "directory-fsync", "link", "substitute"]
)
def test_c2_step3_requires_launcher_acceptance_of_pack(tmp_path, monkeypatch, request, failure):
    campaign = tmp_path / "runs" / max_profile.C3_CAMPAIGN
    pack, numerics = campaign / "step2", campaign / "step3"
    verdict = pack / "verdict"
    result = pack / max_profile.PACK_RESULT
    args = Namespace(step=3, previous_attempt=1, dry_run=False)
    evidence = dict(freeze_sha256="a" * 64, embedding=dict(format="BF16", bytes=2, sha256="b" * 64))
    keep = tmp_path / "keep.json"
    keep.touch()
    monkeypatch.setattr(max_profile, "HERE", tmp_path)
    monkeypatch.setattr(max_profile, "preflight", lambda *_: None)
    monkeypatch.setattr(max_profile, "require_proposal", lambda *_: None)
    monkeypatch.setattr(max_profile, "require_derived_swap", lambda *_: None)
    fsync, link = os.fsync, os.link
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        handler = signal.getsignal(sig)
        request.addfinalizer(lambda sig=sig, handler=handler: signal.signal(sig, handler))

    def during_fsync(fd):
        directory = stat.S_ISDIR(os.fstat(fd).st_mode)
        if (failure == "file-fsync" and not directory) or (
            failure == "directory-fsync" and directory
        ):
            assert not verdict.exists()
            with pytest.raises(RuntimeError, match="previous max-profile verdict is required"):
                predecessor(numerics, args)
            if directory:
                raise OSError(errno.EIO, "injected directory fsync failure")
            signal.raise_signal(signal.SIGTERM)
        fsync(fd)

    def during_link(source, target):
        link(source, target)
        if failure == "link":
            signal.raise_signal(signal.SIGTERM)
            with pytest.raises(RuntimeError, match="publication is in progress"):
                predecessor(numerics, args)

    monkeypatch.setattr(
        max_profile,
        "os",
        SimpleNamespace(
            **(
                vars(os)
                | dict(umask=lambda _: None, dup2=lambda *_: None, environ={}, link=during_link)
            )
        ),
    )

    def run(*_args, **_kwargs):
        (pack / "superset.ninfer").write_bytes(b"packed")
        evidence.update(
            importance=dict(kind="sealed", imatrix_sha256="c" * 64),
            artifact=file_stamp(pack / "superset.ninfer"),
        )
        max_leak.write_seal(result, evidence)
        with pytest.raises(RuntimeError, match="previous max-profile verdict is required"):
            predecessor(numerics, args)
        if failure == "substitute":
            # Another file replaces the verified artifact before step 2 publishes its seal.
            (pack / "superset.ninfer").unlink()
            (pack / "superset.ninfer").write_bytes(b"packed")
        if failure == "worker":
            raise RuntimeError("cancelled (signal 15)")
        monkeypatch.setattr(max_leak.os, "fsync", during_fsync)

    monkeypatch.setattr(max_profile.Supervisor, "run", run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "max_profile.py",
            "2",
            "--execute-reviewed",
            "--keep",
            str(keep),
            max_profile.C3_CAMPAIGN.removeprefix("max-"),
        ],
    )
    if failure:
        if failure == "directory-fsync":
            with pytest.raises(OSError, match="injected directory fsync failure") as error:
                max_profile.main()
            assert error.value.errno == errno.EIO
        elif failure == "substitute":
            with pytest.raises(RuntimeError, match="not the instance the packer verified"):
                max_profile.main()
        else:
            with pytest.raises(RuntimeError, match=r"cancelled \(signal 15\)"):
                max_profile.main()
        assert verdict.read_bytes() == b"FAIL\n"
        with pytest.raises(RuntimeError, match="no complete launcher publication record"):
            predecessor(numerics, args)
    else:
        assert max_profile.main() == 0
        assert json.loads(verdict.read_bytes()) == dict(evidence, status="PASS", supervised=True)
        assert predecessor(numerics, args)
        # A replaced artifact is not the instance the pack seal binds.
        (pack / "superset.ninfer").unlink()
        (pack / "superset.ninfer").write_bytes(b"packed")
        with pytest.raises(RuntimeError, match="not the instance its pack seal binds"):
            predecessor(numerics, args)
    assert not result.exists()


def test_c2_rejects_incomplete_publication_but_c1_accepts_plain_pass(tmp_path):
    args = Namespace(step=3, previous_attempt=1, dry_run=False)
    c2 = tmp_path / max_profile.C2_CAMPAIGN
    verdict = c2 / "step2/verdict"
    verdict.parent.mkdir(parents=True)
    legacy = dict(
        status="PASS",
        freeze_sha256="a" * 64,
        embedding=dict(format="BF16", bytes=2, sha256="b" * 64),
    )
    supervised = dict(legacy, supervised=True)
    for receipt in (legacy, supervised):
        max_leak.write_seal(verdict, receipt)
        with pytest.raises(RuntimeError, match="no complete launcher publication record"):
            predecessor(c2 / "step3", args)
    max_leak.write_seal(verdict.with_name(max_profile.PACK_VERDICT_RECORD), supervised)
    with pytest.raises(RuntimeError, match="no complete launcher publication record"):
        predecessor(c2 / "step3", args)
    c1 = tmp_path / "max-candidate-1"
    for step in (2, 3):
        verdict = c1 / f"step{step - 1}/verdict"
        verdict.parent.mkdir(parents=True)
        verdict.write_bytes(b"PASS\n")
        assert predecessor(c1 / f"step{step}", Namespace(**(vars(args) | dict(step=step))))


def test_confirmation_requires_collapse_only_in_the_minus_arm():
    peaks = np.tile([1000, 400, 80, 990, 1010], (40, 1))
    assert confirms_massive_activation(peaks)
    peaks[39, 4] = 500
    assert not confirms_massive_activation(peaks)
    peaks[39, 4] = 1010
    peaks[20, 2] = 501
    assert not confirms_massive_activation(peaks)


def test_packed_bos_gate_reports_each_failed_layer_even_when_average_error_is_small():
    full = np.full(40, 100.0)
    packed = full.copy()
    packed[8], packed[20] = 90, 110
    assert check_bos(full, packed)["passed"]
    packed[8], packed[20] = 89, 111
    result = check_bos(full, packed)
    assert not result["passed"]
    assert result["failed_layers"] == [8, 20]


def test_admission_cannot_fund_one_cards_shortfall_with_another_cards_spare():
    log = (
        "deepseek expert usable bytes primary=120 hot=90 cold=100\n"
        "deepseek decomp durable bytes primary=110 hot=70 cold=90 mirrors hot=5 cold=8\n"
        "deepseek decomp native bytes primary=24 wide layers=27\n"
    )
    frozen = dict(native_bytes=24, wide_layers=27, durable_bytes=270, hot_mirror_min_bytes=12)
    receipt = admission(log, "fingerprint", frozen)
    assert receipt["kv_pages"] == 46_407
    assert receipt["cards"]["primary"]["iq"] == 86
    assert receipt["cards"]["hot"]["spare"] == 8
    with pytest.raises(RuntimeError, match="unfunded live hot expert bank"):
        admission(log, "fingerprint", dict(frozen, hot_mirror_min_bytes=21))
    with pytest.raises(RuntimeError, match="differs from the frozen routed inventory"):
        admission(log, "fingerprint", dict(frozen, native_bytes=0))


@pytest.mark.parametrize(
    ("decode", "completion", "gross"),
    [
        ((0.85, 0.80), (0.92, 0.90), False),
        ((0.4, 0.5), (0.6, 0.4), False),
        ((0.4, 0.45), (0.9, 0.9), True),
        ((0.9, 0.9), (0.4, 0.45), True),
    ],
)
def test_sentinel_rejects_only_repeated_gross_throughput_misses(decode, completion, gross):
    rows = {}
    for pair, (d, c) in enumerate(zip(decode, completion, strict=True), 1):
        rows["cal1", pair] = dict(decode_tok_s=100, completion_tok_s=100, p95_sse_ms=10)
        rows["decomp", pair] = dict(decode_tok_s=d * 100, completion_tok_s=c * 100, p95_sse_ms=30)
    result = sentinel_comparison(rows)
    assert result["gross_regression"] is gross
    assert result["ratios"]["p95_sse_ms"] == [3, 3]
    assert result["ratios"]["decode_tok_s"] == list(decode)
    assert result["ratios"]["completion_tok_s"] == list(completion)


def test_leak_requires_selected_numerics_attempt_independent_of_quality(tmp_path):
    args = Namespace(step=5, previous_attempt=2, dry_run=False, build_dir=max_profile.BUILD)
    work = tmp_path / "step4-leak"
    quality = tmp_path / "step4"
    quality.mkdir()
    (quality / "verdict").write_text("PASS\n")
    with pytest.raises(RuntimeError, match="previous max-profile verdict is required"):
        predecessor(work, args)
    numerics = tmp_path / "step3-attempt-2"
    numerics.mkdir()
    verdict = numerics / "verdict"
    for raw in (b"FAIL\n", b"PASS\n"):
        verdict.write_bytes(raw)
        with pytest.raises(RuntimeError, match="no complete launcher publication record"):
            predecessor(work, args)
    verdict.unlink()
    seal_numerics(verdict)
    (quality / "verdict").write_text("FAIL\n")
    assert predecessor(work, args)
    assert predecessor_verdict(work, args) == verdict


def test_cpu_freeze_does_not_authorize_pack_or_allow_a_different_collection(tmp_path, monkeypatch):
    monkeypatch.setattr(max_profile, "HERE", tmp_path)
    monkeypatch.setattr(max_profile, "PRIVATE", tmp_path)
    monkeypatch.setattr(max_profile, "read_file", lambda _: None)
    monkeypatch.setattr(max_profile.sp, "run", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(max_profile, "os", SimpleNamespace(umask=lambda _: None, environ={}))
    monkeypatch.setattr(
        max_profile, "execute", lambda *_: pytest.fail("CPU freeze or rejected inputs executed")
    )
    keep = tmp_path / "s-fill-protected.json"
    keep.write_text("proposal")
    native = tmp_path / "precursors.json"
    native.write_text("approved upgrades")
    campaign = tmp_path / "runs/max-candidate"
    zero = campaign / "step0"
    zero.mkdir(parents=True)
    (zero / "verdict").write_text("PASS\n")

    def fit(args, output, _confirmation):
        for name in max_profile.FROZEN_FILES:
            (output / name).write_bytes(args.native_keep.read_bytes())

    monkeypatch.setattr(max_profile, "freeze_inputs", fit)

    def cli(step, mode, *options):
        monkeypatch.setattr(
            sys,
            "argv",
            ["max_profile.py", str(step), mode, "--keep", str(keep), *options, "candidate"],
        )
        return max_profile.main()

    assert cli(1, "--freeze-only", "--native-keep", str(native)) == 0
    step1 = campaign / "step1"
    assert not (step1 / "verdict").exists()
    with pytest.raises(RuntimeError, match="previous max-profile verdict is required"):
        predecessor(campaign / "step2", Namespace(step=2, previous_attempt=1, dry_run=False))
    assert cli(1, "--dry-run", "--native-keep", str(native)) == 0
    native.write_text("different upgrades")
    with pytest.raises(RuntimeError, match="differ from the CPU freeze"):
        cli(1, "--execute-reviewed", "--native-keep", str(native))
    assert (step1 / "native.json").read_text() == "approved upgrades"
    assert not (step1 / "verdict").exists()


def publish(verdict, receipt):
    max_profile.publish_verdict(verdict.parent, receipt, SimpleNamespace(check=lambda: None))


def seal_numerics(verdict):
    publish(
        verdict,
        dict(
            status="PASS",
            artifact=dict(sha256="a" * 64),
            executable=dict(
                image_id="sha256:" + "b" * 64,
                server_sha256="c" * 64,
                build_dir=max_profile.BUILD,
            ),
        ),
    )


@pytest.mark.parametrize("step", [3, 5])
@pytest.mark.parametrize(
    "fault",
    [
        None,
        "file-fsync",
        "directory-fsync",
        "rename-eio",
        "rename-signal",
        "link",
        "coverage",
        "capture",
    ],
)
def test_admission_requires_completed_verdict_publication(
    tmp_path, monkeypatch, request, step, fault
):
    campaign = tmp_path / "runs" / max_profile.C2_CAMPAIGN
    work = campaign / max_profile.MODE[step]
    verdict = work / "verdict"
    record = work / max_profile.VERDICT_RECORD
    args = Namespace(
        step=5,
        previous_attempt=1,
        dry_run=False,
        build_dir=max_profile.C2_BUILD,
        release_rule="strict",
    )
    artifact = campaign / "step2/superset.ninfer"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"candidate")
    executable = dict(
        image_id="sha256:" + "a" * 64,
        server_sha256="b" * 64,
        build_dir=max_profile.C2_BUILD,
    )
    tested = dict(executable=executable, artifact=max_profile.artifact_identity(artifact))
    keep = tmp_path / "keep.json"
    keep.touch()
    cli = [
        "max_profile.py",
        str(step),
        "--execute-reviewed",
        "--keep",
        str(keep),
        "--build-dir",
        executable["build_dir"],
    ]
    if step == 5:
        args.step, args.allow_before_leak, args.leak_attempt = 4, False, 1
        numerics = campaign / "step3/verdict"
        numerics.parent.mkdir()
        publish(numerics, dict(tested, status="PASS"))
        cli += [
            "--request",
            str(keep),
            "--loop-panel",
            str(keep),
            "--request-sha256",
            "c" * 64,
            "--loop-panel-sha256",
            "d" * 64,
        ]
        # Supply fixture files for the real replay binding; the four visits are stubbed.
        for name in (
            "max_profile.py",
            "max_leak.py",
            "max_gpu.py",
            "max_inputs.py",
            "stage1.py",
            "stage1_gpu.py",
            "stage1_container.py",
            "tokenizer.json",
            "tools/reference/deepseek_v4_1_flash/leak_gate_1214.py",
            "tools/reference/deepseek_v4_1_flash/post_answer_deliberation.py",
        ):
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        monkeypatch.setattr(max_leak, "read_prefix", lambda *_: [{} for _ in max_leak.BLOCKS])
        monkeypatch.setattr(
            max_leak,
            "report",
            lambda *_, **__: dict(status="pass", checks={}, improved_over_cal1=True),
        )
        attestation = dict(worklist_sha256="e" * 64, judged_sha256="f" * 64)
        monkeypatch.setattr(max_leak, "read_judgement", lambda *_: ({}, attestation))
    else:
        cal1 = tmp_path / "cal1.ninfer"
        cal1.write_bytes(b"profiled Q5_K control")
        cli += ["--cal1-identity-weights", str(cal1)]
    if fault in ("coverage", "capture") and step != 5:
        pytest.skip("capture and judgement coverage are 4b conditions")
    if fault == "capture":
        # A truncated capture fails its visit before the block is sealed.
        monkeypatch.setattr(max_leak, "read_prefix", lambda *_: [])
    if fault == "coverage":

        def partial(*_):
            raise max_leak.IncompleteJudgement("judgement coverage")

        # A partial, stale or unbound judgement publishes nothing, as when no judgement exists.
        monkeypatch.setattr(max_leak, "read_judgement", partial)
    cli.append(max_profile.C2_CAMPAIGN.removeprefix("max-"))
    monkeypatch.setattr(sys, "argv", cli)
    for key, value in dict(
        HERE=tmp_path, PRIVATE=tmp_path, SOURCE=tmp_path, TURNCTL=tmp_path, ENGRAM=keep
    ).items():
        monkeypatch.setattr(max_profile, key, value)
    monkeypatch.setattr(max_profile, "preflight", lambda *_: None)
    monkeypatch.setattr(max_profile, "require_proposal", lambda *_: None)
    monkeypatch.setattr(max_profile, "check_idle", lambda *_, **__: None)
    monkeypatch.setattr(max_profile, "runner_executable", lambda *_: executable)
    monkeypatch.setattr(max_profile, "container", lambda *_args, **_kwargs: ["numerics"])
    monkeypatch.setattr(max_profile.Supervisor, "locks", lambda *_: [])

    def run(_guard, command, *_args, **_kwargs):
        if fault == "capture" and "--block" in command:
            raise RuntimeError("private leak/loop block failed (phase=3, truncated_stream)")
        if command[0] == "numerics":
            max_leak.write_seal(work / "tested-inputs.json", tested)

    monkeypatch.setattr(max_profile.Supervisor, "run", run)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        handler = signal.getsignal(sig)
        request.addfinalizer(lambda sig=sig, handler=handler: signal.signal(sig, handler))

    def admit():
        if step == 3:
            return predecessor(campaign / "step4-leak", args)
        return max_profile.require_leak_completion(campaign / "step4", args)

    injected = False

    def inject(*, cancel=False):
        nonlocal injected
        injected = True
        if cancel:
            signal.raise_signal(signal.SIGTERM)
        with pytest.raises(
            RuntimeError, match=r"verdict is required|needs completed|publication is in progress"
        ):
            admit()
        if not cancel:
            raise OSError(errno.EIO, "injected publication failure")

    fsync, replace, link, write_seal = os.fsync, os.replace, os.link, max_leak.write_seal

    def during_fsync(fd):
        directory = stat.S_ISDIR(os.fstat(fd).st_mode)
        if fault == "directory-fsync" and directory:
            inject()
        if fault == "file-fsync" and not directory:
            inject(cancel=True)
        fsync(fd)

    def during_replace(source, target):
        if target in (record, verdict) and fault == "rename-eio":
            inject()
        replace(source, target)
        if target in (record, verdict) and fault == "rename-signal":
            inject(cancel=True)

    def during_link(source, target):
        link(source, target)
        if target == verdict and fault == "link":
            inject(cancel=True)

    def seal(path, data):
        if path in (record, verdict):
            with monkeypatch.context() as patch:
                patch.setattr(os, "fsync", during_fsync)
                write_seal(path, data)
        else:
            write_seal(path, data)

    monkeypatch.setattr(max_leak, "write_seal", seal)
    monkeypatch.setattr(os, "replace", during_replace)
    monkeypatch.setattr(
        max_profile,
        "os",
        SimpleNamespace(
            **(
                vars(os)
                | dict(
                    umask=lambda _: None,
                    dup2=lambda *_: None,
                    environ={},
                    link=during_link,
                )
            )
        ),
    )
    if fault in ("coverage", "capture"):
        reason = "does not cover the work list" if fault == "coverage" else "capture coverage"
        with pytest.raises(max_profile.AwaitingJudgement, match=reason):
            max_profile.main()
        assert not verdict.exists() and not record.exists()
        with pytest.raises(RuntimeError, match="needs completed step4-leak first"):
            admit()
        return
    if fault is None:
        assert max_profile.main() == 0
        assert verdict.samefile(record)
        assert admit()
        verdict.unlink()
        verdict.write_bytes(record.read_bytes())
    else:
        if fault in ("directory-fsync", "rename-eio"):
            with pytest.raises(OSError, match="injected publication failure") as error:
                max_profile.main()
            assert error.value.errno == errno.EIO
        else:
            with pytest.raises(RuntimeError, match=r"cancelled \(signal 15\)"):
                max_profile.main()
        assert injected
        if step == 5:
            assert json.loads(verdict.read_bytes()) == dict(status="FAIL", release_rule="strict")
        else:
            assert verdict.read_bytes() == b"FAIL\n"
        assert not record.exists()
    with pytest.raises(RuntimeError, match="no complete launcher publication record"):
        admit()


def test_interrupted_kl_publishes_failure_and_admits_retry(tmp_path, monkeypatch):
    keep = tmp_path / "keep.json"
    keep.touch()
    campaign = tmp_path / "runs/max-test"
    first = campaign / "step4"
    cli = ["max_profile.py", "4", "--keep", str(keep), "test", "--execute-reviewed"]
    monkeypatch.setattr(sys, "argv", cli)
    monkeypatch.setattr(max_profile, "HERE", tmp_path)
    monkeypatch.setattr(max_profile, "require_leak_completion", lambda *_: None)
    monkeypatch.setattr(max_profile, "preflight", lambda *_: None)
    monkeypatch.setattr(
        max_profile,
        "os",
        SimpleNamespace(
            **(vars(os) | dict(umask=lambda _: None, dup2=lambda *_: None, environ={}))
        ),
    )

    def interrupted(_args, work):
        assert work == first
        (work / "kl-work.json").write_text('{"passed": true, "family_mean_kl_nats": {}}\n')
        (work / "kl-decomp.json").write_text('{"passed":')
        raise RuntimeError("KL worker stopped during publication")

    monkeypatch.setattr(max_profile, "execute", interrupted)
    with pytest.raises(RuntimeError, match="KL worker stopped during publication"):
        max_profile.main()
    assert (first / "verdict").read_bytes() == b'{"status": "FAIL", "release_rule": "strict"}\n'

    def check_retry(args, work):
        assert args.attempt == 2
        assert work == campaign / "step4-attempt-2"

    monkeypatch.setattr(max_profile, "preflight", check_retry)
    cli[-1:] = ["--attempt", "2", "--dry-run"]
    assert max_profile.main() == 0


def test_live_required_quality_refuses_order_override(tmp_path, monkeypatch):
    keep = tmp_path / "keep.json"
    keep.touch()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "max_profile.py",
            "4",
            "--execute-reviewed",
            "--keep",
            str(keep),
            "--allow-before-leak",
            max_profile.C2_CAMPAIGN.removeprefix("max-"),
        ],
    )
    with pytest.raises(SystemExit):
        max_profile.main()


def test_required_quality_needs_selected_completed_leak_attempt(tmp_path):
    args = Namespace(
        step=4,
        previous_attempt=1,
        leak_attempt=2,
        allow_before_leak=False,
        build_dir=max_profile.BUILD,
        release_rule="strict",
    )
    work = tmp_path / "step4"
    numerics = tmp_path / "step3/verdict"
    numerics.parent.mkdir()
    seal_numerics(numerics)
    reference, _ = max_profile.numerics_receipt(work, args)
    first = tmp_path / "step4-leak/verdict"
    first.parent.mkdir()
    complete = dict(
        status="PASS",
        incident_status="pass",
        numerics=reference,
        binding_sha256="d" * 64,
        release_rule="strict",
        improved_over_cal1=True,
        judgement=dict(worklist_sha256="e" * 64, judged_sha256="f" * 64, release_rule="strict"),
    )
    publish(first, complete)
    with pytest.raises(RuntimeError, match="completed step4-leak-attempt-2 first"):
        max_profile.require_leak_completion(work, args)
    args.allow_before_leak = True
    max_profile.require_leak_completion(work, args)
    args.allow_before_leak = False
    selected = tmp_path / "step4-leak-attempt-2/verdict"
    selected.parent.mkdir()
    selected.write_text("FAIL\n")
    with pytest.raises(RuntimeError, match="no complete launcher publication record"):
        max_profile.require_leak_completion(work, args)
    selected.unlink()
    publish(selected, dict(complete, numerics=dict(reference, sha256="old")))
    with pytest.raises(RuntimeError, match="different step 3 receipt"):
        max_profile.require_leak_completion(work, args)
    selected.unlink()
    publish(selected, complete)
    strict = max_profile.require_leak_completion(work, args)
    assert strict["binding_sha256"] == complete["binding_sha256"]
    args.release_rule = "beat-cal1"
    assert max_profile.require_leak_completion(work, args) == strict
    relative = dict(
        complete,
        release_rule="beat-cal1",
        judgement=dict(complete["judgement"], release_rule="beat-cal1"),
    )
    selected.unlink()
    publish(selected, relative)
    admitted = max_profile.require_leak_completion(work, args)
    assert admitted["release_rule"] == "beat-cal1" and admitted["sha256"] != strict["sha256"]
    args.release_rule = "strict"
    with pytest.raises(
        RuntimeError, match="4b release rule beat-cal1 does not satisfy requested strict"
    ):
        max_profile.require_leak_completion(work, args)
    # A PASS without a complete attestation for the recorded rule never admits.
    legacy = {k: v for k, v in complete.items() if k != "judgement"}
    for receipt in (
        legacy,
        dict(complete, judgement=dict(worklist_sha256="e" * 64)),
        dict(relative, judgement=complete["judgement"]),
    ):
        selected.unlink()
        publish(selected, receipt)
        with pytest.raises(RuntimeError, match="no judgement attestation"):
            max_profile.require_leak_completion(work, args)
    for receipt in (
        dict(complete, status="FAIL", incident_status="inconclusive"),
        dict(complete, status="FAIL", incident_status="fail"),
    ):
        selected.unlink()
        publish(selected, receipt)
        with pytest.raises(RuntimeError, match="4b did not pass"):
            max_profile.require_leak_completion(work, args)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (None, None),
        ("artifact_before", "step 3 packed artifact changed"),
        ("server_before", "step 3 executable environment changed"),
        ("image_before", "step 3 executable environment changed"),
        ("artifact_after", "packed artifact changed during 4a"),
        ("server_after", "executable environment changed during 4a"),
        ("image_after", "executable environment changed during 4a"),
        ("receipt_after", "numerics verdict changed during 4a"),
        ("precision_failed", None),
        ("reuse", None),
        ("reuse_wrong_campaign", "screen is from a different campaign"),
        ("reuse_wrong_receipt", "screen used a different step 3 receipt"),
        ("reuse_changed_readout", "changed precision.json"),
    ],
)
@pytest.mark.parametrize("release_rule", ["strict", "beat-cal1"])
def test_required_quality_seals_only_the_tested_inputs(
    tmp_path, monkeypatch, change, error, release_rule
):
    reuse = change is not None and change.startswith("reuse")
    relative = release_rule == "beat-cal1"
    precision_failed = reuse or change == "precision_failed"
    args = Namespace(
        step=4,
        id="test-campaign",
        attempt=3 if reuse else 1,
        previous_attempt=1,
        leak_attempt=1,
        allow_before_leak=False,
        build_dir=max_profile.BUILD,
        release_rule=release_rule,
        precision_report_only=precision_failed and relative,
        reuse_screen=2 if reuse else None,
    )
    work = tmp_path / max_profile.step_name(4, args.attempt)
    work.mkdir()
    path = tmp_path / "step2/superset.ninfer"
    path.parent.mkdir()
    path.write_bytes(b"candidate")
    identify = max_profile.artifact_identity
    artifact = identify(path)
    executable = dict(
        build_dir=max_profile.BUILD, image_id="sha256:" + "a" * 64, server_sha256="b" * 64
    )
    step3 = tmp_path / "step3/verdict"
    step3.parent.mkdir()
    publish(step3, dict(status="PASS", executable=executable, artifact=artifact))
    numerics, _ = max_profile.numerics_receipt(work, args)
    step4b = tmp_path / "step4-leak/verdict"
    step4b.parent.mkdir()
    binding_sha256 = "c" * 64
    publish(
        step4b,
        dict(
            status="PASS",
            incident_status="pass",
            numerics=numerics,
            binding_sha256=binding_sha256,
            release_rule=release_rule,
            improved_over_cal1=True,
            judgement=dict(
                worklist_sha256="e" * 64, judged_sha256="f" * 64, release_rule=release_rule
            ),
        ),
    )
    hashes, workers = [], []

    def hash_artifact(candidate):
        hashes.append(candidate)
        return identify(candidate)

    def runner(*_):
        phase = "after" if workers else "before"
        if change == f"server_{phase}":
            return dict(executable, server_sha256="d" * 64)
        if change == f"image_{phase}":
            return dict(executable, image_id="sha256:" + "d" * 64)
        return executable

    bos = dict(passed=not relative, report_only=relative)
    precision = dict(passed=not precision_failed, report_only=args.precision_report_only)
    reuse_screen = {}
    if reuse:
        donor = tmp_path / "step4-attempt-2"
        donor.mkdir()
        max_leak.write_seal(donor / "bos.json", bos)
        max_leak.write_seal(donor / "precision.json", dict(passed=False, report_only=False))
        receipt = max_profile.seal_quality_screen(
            Namespace(id=args.id, attempt=2, precision_report_only=False), donor, numerics, None
        )
        seal = donor / max_profile.SCREEN_RECEIPT
        if change == "reuse_wrong_campaign":
            max_leak.write_seal(seal, dict(receipt, campaign="different-campaign"))
        elif change == "reuse_wrong_receipt":
            max_leak.write_seal(seal, dict(receipt, numerics=dict(numerics, sha256="9" * 64)))
        elif change == "reuse_changed_readout":
            max_leak.write_seal(donor / "precision.json", dict(passed=True, report_only=False))
        reuse_screen = dict(
            reuse_screen=dict(
                attempt=2,
                path=str(seal.relative_to(tmp_path)),
                sha256=max_profile.file_sha256(seal),
                readouts=receipt["readouts"],
            )
        )
    precision_blocked = precision_failed and not args.precision_report_only and error is None
    if precision_blocked:
        error = "protected precision gate failed"
    gain_intervals = dict.fromkeys(("work", "decomp"), [-1, 1] if relative else [1, 2])

    def run(command, *_args, **_kwargs):
        workers.append(command[1].name)
        if workers[-1] == "max_screen.py":
            assert command[command.index("--artifact") + 1] == path
            assert ("--bos-report-only" in command) == relative
            snapshot = command[command.index("--artifact-snapshot") + 1]
            assert ("--precision-report-only" in command) == args.precision_report_only
            max_leak.write_seal(work / "bos.json", bos)
            max_leak.write_seal(work / "precision.json", precision)
        else:
            non_inferior = "--non-inferior" in command
            assert non_inferior == relative
            snapshot = command[-1]
            for view, ci in gain_intervals.items():
                passed = kl_passes(ci, non_inferior=non_inferior)
                max_leak.write_seal(
                    work / f"kl-{view}.json", dict(paired_family_ci95_nats=ci, passed=passed)
                )
                assert passed
            # Neither a truncated absolute panel nor an absent one is a gate input.
            (work / "kl-absolute-work.json").write_text('{"cal1":')
            if change == "artifact_after":
                path.write_bytes(b"different")
            if change == "receipt_after":
                step3.write_bytes(step3.read_bytes() + b"\n")
        assert json.loads(snapshot) == artifact["snapshot"]

    monkeypatch.setattr(max_profile, "artifact_identity", hash_artifact)
    monkeypatch.setattr(max_profile, "runner_executable", runner)
    if change == "artifact_before":
        # The ordering override must not bypass the input check.
        args.allow_before_leak = True
        path.write_bytes(b"different")
    guard = SimpleNamespace(run=run, check=lambda: None)
    verdict = work / "verdict"
    if error:
        with pytest.raises(RuntimeError, match=error):
            max_profile.qualify_quality(args, work, guard, [], {})
        assert not verdict.exists()
    else:
        max_profile.qualify_quality(args, work, guard, [], {})
        assert json.loads(verdict.read_bytes()) == dict(
            status="PASS",
            release_rule=release_rule,
            numerics=numerics,
            executable=executable,
            artifact=artifact,
            leak=max_profile.require_leak_completion(work, args),
            bos=bos,
            precision=precision,
            readouts={
                name: max_profile.file_sha256(work / name)
                for name in ("bos.json", "precision.json", "kl-work.json", "kl-decomp.json")
            },
            **reuse_screen,
        )
    if reuse:
        assert workers == ([] if error else ["max_kl.py"])
    elif change and change.endswith("_before"):
        assert not workers
    else:
        assert workers == (
            ["max_screen.py"] if precision_blocked else ["max_screen.py", "max_kl.py"]
        )
    if precision_blocked or error is None:
        assert max_profile.load(work / "precision.json") == precision
        assert max_profile.load(work / max_profile.SCREEN_RECEIPT)["precision"] == precision
    assert hashes == ([] if change in ("server_before", "image_before") else [path])
    if change is None and relative:
        # Two non-inferior views are not enough without an improvement in 4b or KL.
        verdict.unlink()
        step4b.unlink()
        updated = max_profile.load(step4b.with_name(max_profile.VERDICT_RECORD))
        publish(step4b, dict(updated, improved_over_cal1=False))
        with pytest.raises(RuntimeError, match="needs an improvement in 4b or paired KL"):
            max_profile.qualify_quality(args, work, guard, [], {})
        assert not verdict.exists()
        gain_intervals["decomp"] = [1, 2]
        max_profile.qualify_quality(args, work, guard, [], {})
        assert json.loads(verdict.read_bytes())["status"] == "PASS"


@pytest.mark.parametrize(
    ("gain_ci", "strict", "relative"),
    [
        ((-2, -1), False, False),
        ((-1, 0), False, True),
        ((-1, 1), False, True),
        ((0, 1), False, True),
        ((1, 2), True, True),
    ],
)
def test_kl_uses_the_bound_for_each_release_rule(gain_ci, strict, relative):
    assert kl_passes(gain_ci, non_inferior=False) == strict
    assert kl_passes(gain_ci, non_inferior=True) == relative


def test_kl_readout_uses_paired_equal_family_bootstrap(tmp_path):
    # The first family has twice as many rows as either of the other two families.
    groups = np.array([2, 7, 2, 11])
    pairs = np.array([[0, 1, 2, 0], [4, 0, 2, 1], [2, 1, 2, 1], [7, 0, 5, 1]], dtype=np.float32)
    ids, families, counts = np.unique(groups, return_inverse=True, return_counts=True)
    write_absolute_kl(tmp_path, "work", pairs, ids, families, counts)
    report = read_absolute_kl(tmp_path, "work")
    cal1 = np.array([1, 4, 7])
    candidate = np.array([2, 2, 5])
    draws = np.random.default_rng(1214).integers(3, size=(10_000, 3))

    def ci(means):
        return np.quantile(means[draws].mean(axis=1), [0.025, 0.975]).tolist()

    assert report == {
        "rows": 4,
        "families": 3,
        "status": "available",
        "family_mean_kl_nats": {
            "cal1": {"2": 1, "7": 4, "11": 7},
            "candidate": {"2": 2, "7": 2, "11": 5},
        },
        "cal1": {
            "mean_kl_nats": 4,
            "paired_family_ci95_nats": ci(cal1),
            "mean_top1_agreement": 0.5,
        },
        "candidate": {
            "mean_kl_nats": 3,
            "paired_family_ci95_nats": ci(candidate),
            "mean_top1_agreement": 0.75,
        },
    }


@pytest.mark.parametrize("partial", [None, '{"cal1":', '{"cal1": {"mean_kl_nats": 0.5}}'])
def test_missing_or_partial_absolute_kl_is_unavailable(tmp_path, partial):
    if partial is not None:
        (tmp_path / "kl-absolute-decomp.json").write_text(partial)
    assert read_absolute_kl(tmp_path, "decomp") == {"status": "unavailable"}


def test_reference_worker_rejects_a_same_shape_artifact_replacement(tmp_path):
    path = tmp_path / "superset.ninfer"
    identity = ArtifactIdentity("test", "test")
    spec = ResourceSpec("data", "raw-bytes-v1", 1)
    write_artifact(path, identity, [(spec, b"a")])
    snapshot = max_profile.artifact_identity(path)["snapshot"]
    with open_packed_snapshot(path, snapshot) as artifact:
        assert bytes(artifact.payload("data")) == b"a"
    replacement = tmp_path / "replacement.ninfer"
    write_artifact(replacement, identity, [(spec, b"b")])
    replacement.replace(path)
    with (
        pytest.raises(RuntimeError, match="packed artifact changed before reference worker"),
        open_packed_snapshot(path, snapshot),
    ):
        pytest.fail("opened an untested artifact")


@pytest.mark.parametrize("replace", [False, True])
def test_numerics_worker_seals_only_the_tested_artifact(tmp_path, monkeypatch, replace):
    artifact = tmp_path / "superset.ninfer"
    artifact.write_bytes(b"candidate")
    monkeypatch.setattr(max_gpu.gpu, "SUPER", str(artifact))
    monkeypatch.setattr(max_gpu.gpu, "WORK", tmp_path)
    monkeypatch.setattr(max_gpu, "server_sha256", lambda: "a" * 64)
    monkeypatch.setattr(max_gpu, "sentinel", lambda *_: None)

    def numeric(*_):
        if replace:
            artifact.with_suffix(".replacement").write_bytes(b"different")
            artifact.with_suffix(".replacement").replace(artifact)

    monkeypatch.setattr(max_gpu, "numeric", numeric)
    args = Namespace(
        image_id="sha256:" + "b" * 64,
        expected_server_sha256="a" * 64,
        engram="engram",
        prod_kv=1,
        cal1_kv=1,
        cal1_identity_weights=None,
        source_bf16_embedding=False,
    )
    receipt = tmp_path / "tested-inputs.json"
    if replace:
        with pytest.raises(RuntimeError, match="artifact changed during numerics"):
            max_gpu.qualify_numerics(args, {})
        assert not receipt.exists()
    else:
        max_gpu.qualify_numerics(args, {})
        sealed = json.loads(receipt.read_bytes())
        assert sealed["artifact"]["sha256"] == hashlib.sha256(b"candidate").hexdigest()
        assert sealed["executable"]["server_sha256"] == "a" * 64
        assert sealed["executable"]["image_id"] == args.image_id


def test_attribution_failure_does_not_revoke_numerics_pass(tmp_path, monkeypatch, capsys):
    image_id = "sha256:" + "a" * 64
    executable = dict(image_id=image_id, build_dir=max_profile.BUILD, server_sha256="b" * 64)
    monkeypatch.setattr(max_profile, "runner_executable", lambda *_: executable)
    monkeypatch.setattr(
        max_profile, "container", lambda *_, timing=False, **__: ["probe" if timing else "test"]
    )
    work = tmp_path / "step3"
    work.mkdir()
    artifact = tmp_path / "step2/superset.ninfer"
    artifact.parent.mkdir()
    artifact.write_bytes(b"candidate")
    identity = max_profile.artifact_identity(artifact)
    tested = dict(artifact=identity, executable=executable)

    def run(command, *_args, **_kwargs):
        if command == ["test", "--image-id", image_id, "--expected-server-sha256", "b" * 64]:
            assert not (work / "verdict").exists()
            max_leak.write_seal(work / "tested-inputs.json", tested)
        else:
            assert command == ["probe"]
            assert json.loads((work / "verdict").read_bytes()) == dict(status="PASS", **tested)
            raise OSError("diagnostic write error")

    guard = SimpleNamespace(run=run, check=lambda: None)
    args = Namespace(attribute_speed=True, expected_server_sha256="c" * 64)
    with pytest.raises(RuntimeError, match="differs from the reviewed build"):
        max_profile.run_numerics(args, work, guard, [])
    assert not (work / "verdict").exists()
    args.expected_server_sha256 = executable["server_sha256"]
    max_profile.run_numerics(args, work, guard, [])
    assert json.loads((work / "verdict").read_bytes()) == dict(status="PASS", **tested)
    assert "Diagnostic speed attribution failed: diagnostic write error" in capsys.readouterr().out


@pytest.mark.parametrize("failing_arm", [None, "cal1", "decomp"])
def test_sentinel_requires_both_served_smokes(tmp_path, monkeypatch, failing_arm):
    monkeypatch.setattr(max_gpu.gpu, "WORK", tmp_path)
    monkeypatch.setattr(
        max_gpu.gpu, "wave", lambda *_, **__: dict(decode_tok_s=1, completion_tok_s=1, p95_sse_ms=1)
    )

    @contextmanager
    def serve(arm, *_args, **_kwargs):
        yield arm, "placement"

    def smoke(arm, *, temperature):
        assert temperature == 1.0
        smoked.append(arm)
        if arm == failing_arm:
            raise RuntimeError("smoke assertion")

    smoked = []
    monkeypatch.setattr(max_gpu, "speed_server", serve)
    monkeypatch.setattr(max_gpu.gpu, "smoke", smoke)
    if failing_arm is None:
        max_gpu.sentinel("engram", {})
        assert smoked == ["decomp", "cal1"]
    else:
        with pytest.raises(RuntimeError, match="smoke assertion"):
            max_gpu.sentinel("engram", {})


def test_opus_exclusion_uses_bound_next_token_tags_and_flat_offsets(tmp_path, monkeypatch):
    monkeypatch.setattr(max_kl, "PRIVATE", tmp_path)
    manifest, intake_path = tmp_path / "work.json", tmp_path / "intake.json"
    sessions = [dict(tokens=f"{i}.u32", length=3, source_length=4) for i in range(2)]
    manifest.write_text(json.dumps(dict(sessions=sessions)))
    sidecars = (tmp_path / "0.u8", tmp_path / "1.u8")
    sidecars[0].write_bytes(bytes([2, 0, 2, 5]))
    sidecars[1].write_bytes(bytes([0, 2, 0, 2]))
    intake = {
        row["tokens"]: {"models": str(path)} for row, path in zip(sessions, sidecars, strict=True)
    }
    intake_path.write_text(json.dumps(dict(prefixes=intake)))
    bindings = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (manifest, intake_path, *sidecars)
    }
    monkeypatch.setattr(max_kl, "panel_receipt", lambda _: (manifest, dict(bindings=bindings)))
    assert max_kl.opus_exclusions()["work"].tolist() == [1, 3, 5]
    sidecars[1].write_bytes(bytes([0, 2, 0, 0]))
    with pytest.raises(RuntimeError, match="stale Opus exclusion input"):
        max_kl.opus_exclusions()


@pytest.mark.parametrize(
    "extra",
    [
        ["--weighted-importance", "w"],
        ["--weighted-importance", "w", "--unsealed-experiment", "--check-packed", "p.ninfer"],
        [
            "--weighted-importance",
            "w",
            "--unsealed-experiment",
            "--adopted-collection",
            "collection.json",
            "--collection-freeze",
            "freeze.json",
            "--collection-native-keep",
            "native.json",
        ],
        ["--collection-freeze", "freeze.json", "--collection-native-keep", "native.json"],
    ],
)
def test_sealed_packs_refuse_unsealed_importance(tmp_path, monkeypatch, extra):
    pytest.importorskip("conversion")
    import max_pack

    monkeypatch.setattr(sys, "argv", ["max_pack", "--keep", "k", "--work", str(tmp_path), *extra])
    with pytest.raises(SystemExit):
        max_pack.main()


def _turn_weight_case(tmp_path, monkeypatch):
    """A sealed donor collection and its sealed partition run, with one routed tensor."""
    pytest.importorskip("gguf")
    import turn_weighted_imatrix_1214 as tw
    from tools.reference.deepseek_v4_1_flash.measure_stats import write_imatrix

    monkeypatch.setattr(tw, "PRIVATE_ROOT", tmp_path)
    monkeypatch.setattr(tw, "verify_collection", lambda *_, **__: None)
    donor, run = tmp_path / "donor", tmp_path / "partitions"
    (donor / "worker").mkdir(parents=True)
    (run / "worker").mkdir(parents=True)
    (run / "watchdog").mkdir()
    sums = np.array([[[1.0, 2.0], [3.0, 4.0]], [[0.5, 0.25], [0.0, 1.0]]])
    counts = np.array([[3, 5], [1, 0]], dtype=np.int64)
    sealed_rows = 100 + 3 * tw.TURN_ROWS
    write_imatrix(
        donor / tw.IMATRIX,
        {
            "blk.0.ffn_down_exps.weight": (
                (sums[0] + tw.TURN_WEIGHT * sums[1]).astype(np.float32),
                (counts[0] + tw.TURN_WEIGHT * counts[1]).astype(np.float32),
            )
        },
        sealed_rows,
        dataset=tw.MAX_RECIPE,
    )
    inputs = dict(counted_rows=100 + tw.TURN_ROWS, imatrix_rows=sealed_rows, recipe="max")
    donor_receipt = dict(inputs, imatrix_sha256=tw.digest(donor / tw.IMATRIX))
    (donor / tw.WORKER_RECEIPT).write_text(json.dumps(donor_receipt))

    def seal(parts=sums, extra=None):
        archive = run / "worker/partitions.npz"
        with archive.open("wb") as stream:
            np.savez(
                stream,
                **{"blk.0.ffn_down_exps.weight.sums": parts},
                **{"blk.0.ffn_down_exps.weight.counts": counts},
            )
        receipt = dict(
            inputs,
            donor_run=str(donor),
            donor_receipt_sha256=tw.digest(donor / tw.WORKER_RECEIPT),
            donor_imatrix_sha256=donor_receipt["imatrix_sha256"],
            partitions_sha256=tw.digest(archive),
            **(extra or {}),
        )
        (run / "worker/partitions.receipt.json").write_text(json.dumps(receipt))
        (run / "watchdog/watchdog.json").write_text(json.dumps(dict(exit_status=0)))
        (run / "partitions.seal.json").unlink(missing_ok=True)
        (run / "partitions.seal.json").write_text(
            json.dumps(
                dict(
                    watchdog_sha256=tw.digest(run / "watchdog/watchdog.json"),
                    receipt_sha256=tw.digest(run / "worker/partitions.receipt.json"),
                    partitions_sha256=receipt["partitions_sha256"],
                )
            )
        )

    return tw, donor, run, seal, sums


def test_turn_weighting_reproduces_the_sealed_split_and_reweights(tmp_path, monkeypatch):
    tw, donor, run, seal, _ = _turn_weight_case(tmp_path, monkeypatch)
    seal()
    tw.reweight(donor, run, 289, tmp_path / "w1")
    result = json.loads((tmp_path / "w1" / tw.RECEIPT).read_text())
    assert result["imatrix_rows"] == 100 + 289 * tw.TURN_ROWS
    with pytest.raises(ValueError, match="must stay private"):
        tw.reweight(donor, run, 289, tmp_path.parent / "outside")


@pytest.mark.parametrize("bad", ["nan", "inf"])
def test_turn_weighting_rejects_non_finite_partitions(tmp_path, monkeypatch, bad):
    tw, donor, run, seal, sums = _turn_weight_case(tmp_path, monkeypatch)
    parts = sums.copy()
    parts[1, 0, 1] = float(bad)
    parts[0, 1, 0] += 1.0  # An otherwise out-of-tolerance finite entry.
    seal(parts)
    with pytest.raises(FloatingPointError, match="non-finite"):
        tw.reweight(donor, run, 289, tmp_path / "w1")


def test_turn_weighting_requires_the_sealed_run_and_donor_inputs(tmp_path, monkeypatch):
    tw, donor, run, seal, _ = _turn_weight_case(tmp_path, monkeypatch)
    seal(extra=dict(recipe="other"))
    with pytest.raises(ValueError, match="sealed donor's inputs"):
        tw.reweight(donor, run, 289, tmp_path / "w1")
    seal()
    (run / "watchdog/watchdog.json").write_text(json.dumps(dict(exit_status=1)))
    with pytest.raises(ValueError, match="watchdog seal"):
        tw.reweight(donor, run, 289, tmp_path / "w1")
    seal()
    (run / "worker/partitions.receipt.json").write_text("{}")
    with pytest.raises(ValueError, match="watchdog seal"):
        tw.reweight(donor, run, 289, tmp_path / "w1")


def test_turn_weighting_refuses_symlinks_beneath_private_runs(tmp_path, monkeypatch):
    tw, donor, run, seal, _ = _turn_weight_case(tmp_path, monkeypatch)
    seal()
    outside = tmp_path.parent / f"{tmp_path.name}-outside.json"
    outside.write_bytes((run / "watchdog/watchdog.json").read_bytes())
    (run / "watchdog/watchdog.json").unlink()
    (run / "watchdog/watchdog.json").symlink_to(outside)
    with pytest.raises(ValueError, match="may not be symlinks"):
        tw.reweight(donor, run, 289, tmp_path / "w1")


def test_open_verified_binds_the_opened_instance(tmp_path):
    from max_inputs import open_verified

    path = tmp_path / "superset.ninfer"
    vocab = ResourceSpec("frontend/bpe_vocabulary.json", "raw-bytes-v1", 2)
    write_artifact(path, ArtifactIdentity("deepseek-v4.1-flash", "gsq-rco-coder"), [(vocab, b"{}")])
    original = file_stamp(path)
    with (
        pytest.raises(RuntimeError, match="changed while it was verified"),
        open_verified(path) as (artifact, identity),
    ):
        assert identity == original
        # Replacing the pathname leaves the mapped instance readable, but unlinking it
        # changes its identity, so the verification fails rather than sealing either file.
        replacement = tmp_path / "replacement"
        replacement.write_bytes(path.read_bytes())
        replacement.rename(path)
        assert bytes(artifact.payload(vocab.name)) == b"{}"
    assert file_stamp(path) != original


def test_swap_seal_binds_only_the_instance_its_receipt_verified():
    from max_inputs import swap_binding

    receipt = dict(
        kind="sealed-adoption",
        base_identity=[1, 2, 3, 4, 5],
        base_sha256="b" * 64,
        inputs={
            "base-seal.json": "c" * 64,
            "base-digest.json": "d" * 64,
            "freeze/freeze.json": "f" * 64,
        },
        imatrix_sha256="e" * 64,
        output_identity=[6, 7, 8, 9, 10],
    )
    raw = json.dumps(receipt).encode()
    assert swap_binding(raw, [6, 7, 8, 9, 10]) == (
        dict(
            base_identity=[1, 2, 3, 4, 5],
            base_sha256="b" * 64,
            base_seal_sha256="c" * 64,
            base_digest_sha256="d" * 64,
            receipt_sha256=hashlib.sha256(raw).hexdigest(),
        ),
        dict(freeze_sha256="f" * 64, imatrix_sha256="e" * 64),
    )
    with pytest.raises(RuntimeError, match="another instance"):
        swap_binding(raw, [6, 7, 8, 9, 11])
    experiment = json.dumps(receipt | dict(kind="unsealed-target-map")).encode()
    with pytest.raises(RuntimeError, match="sealed adoption"):
        swap_binding(experiment, [6, 7, 8, 9, 10])


def swap_seal_values():
    """Return (swap receipt bytes, admitted base, admitted freeze SHA-256, the derived seal)."""
    embedding = dict(format="BF16", bytes=8, sha256="9" * 64)
    raw = json.dumps(
        dict(
            kind="sealed-adoption",
            base_identity=[1, 2, 3, 4, 5],
            base_sha256="b" * 64,
            inputs={
                "base-seal.json": "c" * 64,
                "base-digest.json": "d" * 64,
                "freeze/freeze.json": "f" * 64,
            },
            imatrix_sha256="e" * 64,
            object_sha256={"text/token_embedding": "9" * 64},
            output_identity=[6, 7, 8, 9, 10],
        )
    ).encode()
    admitted = dict(base_seal_sha256="c" * 64, base_digest_sha256="d" * 64, embedding=embedding)
    sealed = dict(
        freeze_sha256="f" * 64,
        embedding=embedding,
        importance=dict(kind="sealed", imatrix_sha256="e" * 64),
        artifact=[6, 7, 8, 9, 10],
        swap=dict(
            base_identity=[1, 2, 3, 4, 5],
            base_sha256="b" * 64,
            base_seal_sha256="c" * 64,
            base_digest_sha256="d" * 64,
            receipt_sha256=hashlib.sha256(raw).hexdigest(),
        ),
    )
    return raw, admitted, "f" * 64, sealed


def changed_results():
    """Yield (label, pack result) with exactly one field of the derived seal changed or extra."""
    sealed = swap_seal_values()[3]
    for key, value in sealed.items():
        yield f"{key} removed", {k: v for k, v in sealed.items() if k != key}
        if isinstance(value, dict):
            for inner in value:
                yield f"{key}.{inner}", dict(sealed, **{key: dict(value, **{inner: "0" * 64})})
            yield f"{key} extra", dict(sealed, **{key: dict(value, extra=1)})
        else:
            yield key, dict(sealed, **{key: [0, 0, 0, 0, 0]})
    yield "extra field", dict(sealed, extra=1)


def test_launcher_seals_the_swap_result_derived_from_verified_sources(tmp_path):
    raw, admitted, freeze_sha256, sealed = swap_seal_values()
    (tmp_path / "swap-receipt.json").write_bytes(raw)
    assert max_profile.swap_pack_seal(tmp_path, sealed, freeze_sha256, admitted) == sealed


@pytest.mark.parametrize(
    "result", [r for _, r in changed_results()], ids=[label for label, _ in changed_results()]
)
def test_launcher_refuses_any_changed_pack_result_field(tmp_path, result):
    raw, admitted, freeze_sha256, _ = swap_seal_values()
    (tmp_path / "swap-receipt.json").write_bytes(raw)
    with pytest.raises(RuntimeError, match="verified sources"):
        max_profile.swap_pack_seal(tmp_path, result, freeze_sha256, admitted)


@pytest.mark.parametrize(
    "change",
    [
        dict(base_seal_sha256="0" * 64),
        dict(base_digest_sha256="0" * 64),
        dict(embedding=dict(format="BF16", bytes=8, sha256="0" * 64)),
        dict(freeze="0" * 64),
    ],
)
def test_launcher_refuses_a_receipt_other_than_the_admitted_inputs(tmp_path, change):
    raw, admitted, freeze_sha256, sealed = swap_seal_values()
    (tmp_path / "swap-receipt.json").write_bytes(raw)
    freeze_sha256 = change.pop("freeze", freeze_sha256)
    with pytest.raises(RuntimeError, match="admitted base, freeze or embedding"):
        max_profile.swap_pack_seal(tmp_path, sealed, freeze_sha256, admitted | change)


def test_audit_digest_and_bindings_come_from_one_read(tmp_path, monkeypatch):
    from pathlib import Path as RealPath

    from extras_audit_1214 import read_audit

    from tools.reference.deepseek_v4_1_flash import manifest_audit_1214 as gate

    gate_file = str(RealPath(gate.__file__).resolve())
    original = dict(
        version=gate.VERSION,
        summary=dict(passed=1),
        bindings={gate_file: gate.digest(gate.__file__), "manifest": "a" * 64},
    )
    path = tmp_path / "calibration.receipt.json"
    raw = json.dumps(original).encode()
    path.write_bytes(raw)
    path.chmod(0o600)
    opened = []
    real_open = RealPath.open

    def counting_open(self, *args, **kwargs):
        if self == path:
            opened.append(self)
            # A replacement after the first read must not reach the digest or the parse.
            stream = real_open(self, *args, **kwargs)
            replaced = dict(original, bindings=dict(original["bindings"], manifest="b" * 64))
            # Builtin open: Path.open is patched here.
            with open(path, "wb") as replacement:
                replacement.write(json.dumps(replaced).encode())
            return stream
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(RealPath, "open", counting_open)
    sha256, receipt = read_audit(tmp_path, path)
    assert len(opened) == 1
    assert receipt["bindings"]["manifest"] in ("a" * 64, "b" * 64)
    assert sha256 == hashlib.sha256(json.dumps(receipt).encode()).hexdigest()


@pytest.mark.parametrize(
    ("lineage", "swap_freeze", "allowed"),
    [
        ({}, None, True),
        ({"target_map": {}, "base_freeze_sha256": "a" * 64}, "a" * 64, True),
        ({"target_map": {}, "base_freeze_sha256": "a" * 64}, None, False),
        ({"target_map": {}, "base_freeze_sha256": "a" * 64}, "b" * 64, False),
        ({"base_freeze_sha256": "a" * 64}, "a" * 64, False),
        ({"target_map": {}}, "a" * 64, False),
    ],
)
def test_a_derived_freeze_packs_only_as_a_swap_from_its_base(
    tmp_path, lineage, swap_freeze, allowed
):
    """Step 2 packs a derived step 1 freeze only through a swap from the base it names."""
    (tmp_path / "freeze.json").write_text(json.dumps({"ordered_keep": []} | lineage))
    args = Namespace(swap_base=None if swap_freeze is None else "base")
    if swap_freeze is not None:
        args.swap_admitted = dict(base_freeze_sha256=swap_freeze)
    if allowed:
        max_profile.require_derived_swap(args, tmp_path)
    else:
        with pytest.raises(RuntimeError, match="packed only by a swap from the base"):
            max_profile.require_derived_swap(args, tmp_path)
