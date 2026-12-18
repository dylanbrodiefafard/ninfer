"""Stage-one profile packing on numeric-only fixtures."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from tools.convert.deepseek_v4_1_flash.profiles import directory_rows


def test_router_rows_and_physical_planes_have_independent_order():
    core = list(range(1, 384, 2))
    code = sorted([*core, 0, 190, 382])
    extras, rows = directory_rows(core, code)
    assert extras == [0, 190, 382]
    expected = {0: 192, 190: 193, 382: 194}
    assert rows.tolist() == [
        [e, expected[e] if e in expected else (e - 1) // 2, i] for i, e in enumerate(code)
    ]
    with pytest.raises(ValueError, match="include all cal1"):
        directory_rows(core, code[1:-1])


def test_router_uses_native_text_rows_and_zero_padding():
    pytest.importorskip("conversion")
    from tools.convert.deepseek_v4_1_flash.pack_1214_delta import router_payload

    rng = np.random.default_rng(1214)
    gate = rng.integers(0, 127 << 7, (384, 5120), dtype="<u2")
    bias = np.arange(384, dtype="<f4") - 200
    payload = {"layers.7.ffn.gate.weight": (gate, "BF16"), "layers.7.ffn.gate.bias": (bias, "F32")}

    class Source:
        def raw(self, name):
            return payload[name][0].view("u1")

        def descriptor(self, name):
            return SimpleNamespace(dtype=payload[name][1], shape=payload[name][0].shape)

    keep = [13, 83, 358]
    for name, expected in (("gate", gate), ("bias", bias)):
        actual = router_payload(Source(), 7, keep, name)
        assert actual.shape[0] == 224
        for row, expert in enumerate(keep):
            assert actual[row].tobytes() == expected[expert].tobytes()
        assert not any(actual[len(keep) :].tobytes())


def test_extras_importance_is_bound_to_candidate_ids_and_support(tmp_path):
    pytest.importorskip("conversion")
    from tools.convert.deepseek_v4_1_flash.pack_1214_delta import (
        INDEX,
        RECIPE,
        Q,
        routed_importance,
        validate_receipt,
    )

    keep = [[1, 191, 190, 383]]  # Receipt is explicitly source-ID indexed, not sorted on read.
    sources = {INDEX: b"checkpoint index", "audit.json": b"audit receipt", "stats.gguf": b"data"}
    for name, data in sources.items():
        (tmp_path / name).write_bytes(data)
    receipt = dict(
        recipe=RECIPE,
        checkpoint="1214",
        kept_experts=keep,
        source_index_sha256=hashlib.sha256(sources[INDEX]).hexdigest(),
        audit_receipt_sha256=hashlib.sha256(sources["audit.json"]).hexdigest(),
        imatrix_sha256=hashlib.sha256(sources["stats.gguf"]).hexdigest(),
    )
    args = tmp_path, keep, tmp_path / "stats.gguf", tmp_path / "audit.json"
    validate_receipt(json.loads(json.dumps(receipt)), *args)
    with pytest.raises(ValueError, match="does not bind"):
        validate_receipt({**receipt, "kept_experts": [[1, 190, 191, 383]]}, *args)
    with pytest.raises(ValueError, match="does not bind"):
        validate_receipt({**receipt, "checkpoint": "1017"}, *args)
    args[2].write_bytes(b"different importance bytes")
    with pytest.raises(ValueError, match="does not bind"):
        validate_receipt(receipt, *args)

    n = np.array([201, 211, 100, 503], dtype=np.float32)
    sq = np.arange(12, dtype=np.float32).reshape(4, 3) + 1
    tensors = {
        "w.in_sum2": SimpleNamespace(data=sq, tensor_type=Q.F32),
        "w.counts": SimpleNamespace(data=n, tensor_type=Q.F32),
    }
    got_sq, got_n = routed_importance(tensors, "w", 3, keep[0], [190, 383])
    np.testing.assert_array_equal(got_sq, sq[[2, 3]])
    np.testing.assert_array_equal(got_n, [100, 503])
    n[2] = 0
    with pytest.raises(ValueError, match="insufficient"):
        routed_importance(tensors, "w", 3, keep[0], [190, 383])
