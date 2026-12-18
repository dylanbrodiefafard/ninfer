"""Stage-one profile packing on numeric-only fixtures."""

import json
from pathlib import Path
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


@pytest.mark.parametrize(
    "change",
    [
        None,
        "opaque",
        "failed",
        "holdout",
        "bound-input",
        "shard",
        "missing-shard-binding",
        "keep",
        "recipe",
        "imatrix",
    ],
)
def test_extras_receipt_revalidates_authority(change, tmp_path, monkeypatch):
    from tools.reference import deepseek_v4_1_flash as reference
    from tools.reference.deepseek_v4_1_flash import extras_audit_1214 as extras

    checkout = Path(extras.__file__).resolve().parents[4] / "deepseek-1214-measure"
    authority = checkout / "tools/reference/deepseek_v4_1_flash"
    if not (authority / "manifest_audit_1214.py").is_file():
        pytest.skip("measurement authority checkout unavailable")
    monkeypatch.setattr(reference, "__path__", [*reference.__path__, str(authority)])
    from tools.reference.deepseek_v4_1_flash import manifest_audit_1214 as gate

    # Use the real verifier and private receipt framing on synthetic numeric files only.
    source = tmp_path / "source"
    (source / "encoding").mkdir(parents=True)
    for name in gate.CHECKPOINT_FILES:
        (source / name).write_text("{}")
    shard = source / "weights.safetensors"
    shard.write_bytes(b"weights")
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x": shard.name}})
    )
    manifest, sidecar, audit, stats = (
        tmp_path / name for name in ("manifest", "sidecar", "audit", "stats")
    )
    for path in (manifest, sidecar, stats):
        path.write_bytes(b"123")
    allocator = authority / "corpus_v4_1214.py"
    bindings = gate.Bindings()
    checkpoint = bindings.checkpoint(source)
    for path in (manifest, sidecar, allocator, gate.__file__):
        bindings.file(path)
    receipt = {
        "version": gate.VERSION,
        "checkpoint_id": "1214",
        "invocation": gate.invocation(
            "corpus-calibration", source, manifest, {}, {"allocator": allocator}
        ),
        "bindings": bindings,
        "checkpoint": checkpoint,
        "outputs": [],
        "summary": {"passed": 1, "weighted_rows": 32},
    }
    keep = [[1, 190, 191, 383]]
    gate.publish(tmp_path, audit, receipt)
    inputs = extras.validated_inputs(tmp_path, audit, source, manifest, keep)
    collected = extras.collection_receipt(inputs, stats)
    if change == "opaque":
        audit.write_text("not an audit")
    elif change in ("failed", "holdout", "missing-shard-binding"):
        if change == "failed":
            receipt["summary"]["passed"] = 0
        elif change == "holdout":
            receipt["invocation"]["consumer"] = "native-holdout"
        else:
            del bindings[str(shard)]
        audit.write_text(json.dumps(receipt))
    elif change == "bound-input":
        sidecar.write_bytes(b"456")
    elif change == "shard":
        # Replacing a shard with exactly the same size/bytes leaves the index untouched.
        replacement = source / "replacement"
        replacement.write_bytes(shard.read_bytes())
        replacement.replace(shard)
    elif change == "keep":
        collected["kept_experts"] = [[1, 191, 190, 383]]
    elif change == "recipe":
        collected["recipe"] = "unaudited"
    elif change == "imatrix":
        stats.write_bytes(b"456")
    if change in ("opaque", "failed", "holdout", "missing-shard-binding"):
        # A locally authored digest over a rejected audit must not admit the stats.
        collected["audit_receipt_sha256"] = extras.digest(audit)
    args = tmp_path, audit, source, manifest, keep, stats, collected
    if change is None:
        assert extras.verify_collection(*args) == 32
    else:
        with pytest.raises(ValueError):
            extras.verify_collection(*args)


@pytest.mark.parametrize("failure", [None, "router", "assembled"])
def test_delta_pack_publishes_only_a_closed_valid_artifact(tmp_path, monkeypatch, failure):
    pytest.importorskip("conversion")
    from tools.artifact.container import (
        RAW_BYTES_V1,
        Artifact,
        ArtifactIdentity,
        ResourceSpec,
        write_artifact,
    )
    from tools.convert.deepseek_v4_1_flash import pack_1214_delta as delta

    args = SimpleNamespace(
        base=tmp_path / "base",
        out=tmp_path / "published",
        source=tmp_path,
        imatrix=tmp_path / "imatrix",
        threads=1,
        keep=tmp_path / "keep",
        quantizer=delta.LLAMA / "build-cpu/bin/llama-quantize",
    )
    core = list(range(192))
    keep = [*core, 192]
    identity = ArtifactIdentity("deepseek-v4.1-flash", "gsq-rco-coder")
    prefix = delta.layer_prefix(0)
    entries = [
        (ResourceSpec(prefix + "router/gate", RAW_BYTES_V1, 384), bytes(384)),
        (ResourceSpec(prefix + "router/bias", RAW_BYTES_V1, 768), bytes(768)),
    ]
    specs = [
        ResourceSpec(f"extra-{i}", RAW_BYTES_V1, size)
        for i, size in enumerate((4, 193 * 12, 386, 772, 1, 1))
    ]
    write_artifact(args.base, identity, entries)
    monkeypatch.setattr(delta, "LAYERS", 1)
    monkeypatch.setattr(delta, "HIDDEN", 1)
    monkeypatch.setattr(delta, "read_code_keep", lambda _: [keep])
    monkeypatch.setattr(delta, "core_keep", lambda _: [core])
    monkeypatch.setattr(delta, "legacy_specs", lambda _: [spec for spec, _ in entries])
    monkeypatch.setattr(delta, "profile_specs", lambda _: specs)
    monkeypatch.setattr(delta, "audited_row_count", lambda *_: 32)
    metadata = {
        "general.architecture": "imatrix",
        "imatrix.datasets": [delta.RECIPE],
        "imatrix.chunk_size": 32,
        "imatrix.chunk_count": 1,
    }
    fields = {
        key: SimpleNamespace(contents=lambda value=value: value) for key, value in metadata.items()
    }
    monkeypatch.setattr(delta.gguf, "GGUFReader", lambda _: SimpleNamespace(fields=fields))
    monkeypatch.setattr(delta.subprocess, "check_output", lambda *a, **kw: delta.PIN)
    monkeypatch.setattr(delta.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(delta, "Source", lambda path: path)
    monkeypatch.setattr(delta, "select_imatrix", lambda *parts: parts[-1].touch())
    part = tmp_path / "quantized"
    part.touch()
    monkeypatch.setattr(delta, "convert_layer", lambda *a, **kw: part)
    monkeypatch.setattr(delta, "layer_payloads", lambda *_: (b"G", b"D"))

    def router(_native, _layer, _ids, name):
        dtype = "<u2" if name == "gate" else "<u4"
        words = np.zeros(193, dtype=dtype)
        words[0] = int(name == "bias" and failure == "router")
        return words

    def validate(assembled):
        assert not args.out.exists()
        if failure == "assembled":
            raise ValueError("invalid assembled directory")
        assert bytes(assembled.payload(specs[-1].name)) == b"D"

    monkeypatch.setattr(delta, "router_payload", router)
    monkeypatch.setattr(delta, "validate_profile_directory", validate)
    if failure:
        message = "differs from cal1" if failure == "router" else "invalid assembled directory"
        with pytest.raises(ValueError, match=message):
            delta.pack(args)
        assert not args.out.exists()
    else:
        delta.pack(args)
        with Artifact.open(args.out) as published:
            for spec, data in entries:
                assert bytes(published.payload(spec.name)) == data
            assert bytes(published.payload(specs[-2].name)) == b"G"


def test_extras_importance_uses_candidate_order_and_support():
    pytest.importorskip("conversion")
    from tools.convert.deepseek_v4_1_flash.pack_1214_delta import Q, routed_importance

    keep = [1, 191, 190, 383]  # Read by source ID, not by sorted position.
    n = np.array([201, 211, 100, 503], dtype=np.float32)
    sq = np.arange(12, dtype=np.float32).reshape(4, 3) + 1
    tensors = {
        "w.in_sum2": SimpleNamespace(data=sq, tensor_type=Q.F32),
        "w.counts": SimpleNamespace(data=n, tensor_type=Q.F32),
    }
    got_sq, got_n = routed_importance(tensors, "w", 3, keep, [190, 383])
    np.testing.assert_array_equal(got_sq, sq[[2, 3]])
    np.testing.assert_array_equal(got_n, [100, 503])
    n[2] = 0
    with pytest.raises(ValueError, match="insufficient"):
        routed_importance(tensors, "w", 3, keep, [190, 383])
