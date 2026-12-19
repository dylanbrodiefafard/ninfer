import hashlib
import json
from argparse import Namespace

import max_kl
import numpy as np
import pytest
from max_confirmation import check_bos, confirms_massive_activation
from max_gpu import admission, sentinel_comparison
from max_profile import passed_verdict, predecessor, predecessor_verdict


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
    args = Namespace(step=5, previous_attempt=2, dry_run=False)
    work = tmp_path / "step4-leak"
    quality = tmp_path / "step4"
    quality.mkdir()
    (quality / "verdict").write_text("PASS\n")
    with pytest.raises(RuntimeError, match="previous max-profile verdict is required"):
        predecessor(work, args)
    numerics = tmp_path / "step3-attempt-2"
    numerics.mkdir()
    verdict = numerics / "verdict"
    verdict.write_text("FAIL\n")
    with pytest.raises(RuntimeError, match="predecessor did not PASS"):
        predecessor(work, args)
    verdict.write_text("PASS\n")
    (quality / "verdict").write_text("FAIL\n")
    assert predecessor(work, args)
    assert predecessor_verdict(work, args) == verdict
    assert passed_verdict(verdict) == hashlib.sha256(b"PASS\n").hexdigest()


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
