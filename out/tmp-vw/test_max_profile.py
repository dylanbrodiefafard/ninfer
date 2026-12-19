import json

import numpy as np
import pytest
from max_confirmation import check_bos, confirms_massive_activation
from max_gpu import admission
from max_progress import receipt_progress


def test_replay_progress_requires_new_complete_receipts_on_either_arm(tmp_path):
    progress = receipt_progress(tmp_path)
    (gate := tmp_path / "gate").mkdir()
    seed = (875 << 24) + 1
    candidate = gate / f"candidate-{seed}.json"
    candidate.write_text(f'{{"seed":{seed}')
    assert not progress()
    candidate.write_text(json.dumps({"seed": seed}) + "\n")
    assert progress()
    candidate.touch()
    assert not progress()
    (gate / f"cal1-{seed}.json").write_text(json.dumps({"seed": seed}) + "\n")
    assert progress()
    assert not progress()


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
