"""1214 profile packing on numeric-only fixtures."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tools.convert.deepseek_v4_1_flash import profiles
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


@pytest.mark.parametrize("stride", [224, 320])
def test_router_uses_native_text_rows_and_zero_padding(stride):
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

    keep = [13, 83, 358] if stride == 224 else [*range(308), 358]
    for name, expected in (("gate", gate), ("bias", bias)):
        actual = router_payload(Source(), 7, keep, name, stride)
        assert actual.shape[0] == stride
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
        "snapshot",
        "different-bytes",
        "worker-bytes",
        "self-attested",
        "missing-marker",
        "watchdog",
        "watchdog-failure",
        "max-overlay-valid",
        "max-overlay-changed",
        "max-overlay-refrozen",
    ],
)
def test_extras_collection_revalidates_watchdog_seal(change, tmp_path, monkeypatch):
    from tools.reference import deepseek_v4_1_flash as reference
    from tools.reference.deepseek_v4_1_flash import extras_audit_1214 as extras

    checkout = Path(extras.__file__).resolve().parents[4] / "deepseek-1214-measure"
    authority = checkout / "tools/reference/deepseek_v4_1_flash"
    if not (authority / "manifest_audit_1214.py").is_file():
        pytest.skip("measurement authority checkout unavailable")
    monkeypatch.setattr(reference, "__path__", [*reference.__path__, str(authority)])
    monkeypatch.syspath_prepend(str(Path(extras.__file__).parent))
    import collect_1214_code as collector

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
    max_profile = change is not None and change.startswith("max-overlay-")
    consumer, inputs_for = extras.CONSUMER, extras.validated_inputs
    manifest, sidecar, audit = (tmp_path / name for name in ("manifest", "sidecar", "audit"))
    if max_profile:
        from max_audit_1214 import CONSUMER, MASK, max_inputs

        if not MASK.is_file():
            pytest.skip("turn-mask authority checkout unavailable")
        v4 = tmp_path / "corrected-calib-1214-v4"
        manifest = v4 / "calibration/manifest.json"
        audit = v4 / "audit/calibration.receipt.json"
        manifest.parent.mkdir(parents=True)
        audit.parent.mkdir()
        consumer = CONSUMER
        freeze, native = tmp_path / "freeze.json", tmp_path / "native.json"

        def inputs_for(*args):
            return max_inputs(*args, freeze=freeze, native_keep=native)

        def refreeze():
            freeze.write_text(
                json.dumps({"ordered_keep": keep, "native_sha256": extras.digest(native)})
            )

    run = tmp_path / "collection"
    stats = run / extras.IMATRIX
    worker = run / extras.WORKER_RECEIPT
    report = run / extras.WATCHDOG_REPORT
    for path in (manifest, sidecar):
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
    if max_profile:
        native.write_text("[[190]]")
        refreeze()
    inputs = inputs_for(tmp_path, audit, source, manifest, keep)

    def write_outputs(status):
        stats.parent.mkdir()
        stats.write_bytes(b"123")
        collected = extras.worker_receipt(inputs, stats)
        if change == "recipe":
            collected["recipe"] = "unaudited"
        worker.write_text(json.dumps(collected))
        report.write_text(json.dumps({"exit_status": status}))

    def watchdog(command, *, check):
        assert check and "tools.reference.deepseek_v4_1_flash.measure_watchdog" in command
        status = int(change == "watchdog-failure")
        write_outputs(status)
        if status:
            raise subprocess.CalledProcessError(status, command)

    launch = SimpleNamespace(
        out=run, source=source, manifest=manifest, keep=tmp_path / "keep", audit_receipt=audit
    )
    if not max_profile:
        monkeypatch.setattr(collector.subprocess, "run", watchdog)
    if change == "watchdog-failure":
        with pytest.raises(subprocess.CalledProcessError):
            collector.collect(tmp_path, launch)
        assert not (run / extras.PASSED).exists()
        assert not (run / extras.SEAL).exists()
        return
    if change == "self-attested":
        run.mkdir()
        report.parent.mkdir()
        write_outputs(0)
        (run / extras.PASSED).touch()  # A marker alone cannot substitute for a result receipt.
    elif max_profile:
        collector.prepare(tmp_path, launch)
        write_outputs(0)
        collector.seal(tmp_path, run, consumer=consumer)
    else:
        collector.collect(tmp_path, launch)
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
        keep = [[1, 191, 190, 383]]
    elif change == "different-bytes":
        # A genuine completion seal cannot be reused with a new matrix and matching receipt.
        stats.write_bytes(b"456")
        worker.write_text(json.dumps(extras.worker_receipt(inputs, stats)))
    elif change == "worker-bytes":
        worker.write_bytes(worker.read_bytes() + b"\n")
    elif change == "missing-marker":
        (run / extras.PASSED).unlink()
    elif change == "watchdog":
        report.write_text(json.dumps({"exit_status": 1}))
    snapshot = tmp_path / "imatrix-snapshot"
    shutil.copyfile(stats, snapshot)
    if change == "snapshot":
        snapshot.write_bytes(b"456")
    args = tmp_path, audit, source, manifest, keep, run, snapshot
    if max_profile:
        if change == "max-overlay-valid":
            assert extras.verify_collection(*args, inputs_for=inputs_for, consumer=consumer) == 1835
            return
        native.write_text("[[]]")
        if change == "max-overlay-refrozen":
            refreeze()
        with pytest.raises(ValueError, match=r"frozen campaign|sealed extras run"):
            extras.verify_collection(*args, inputs_for=inputs_for, consumer=consumer)
    elif change is None:
        assert extras.verify_collection(*args) == 32
    elif change in ("self-attested", "missing-marker"):
        with pytest.raises(FileNotFoundError):
            extras.verify_collection(*args)
    else:
        changed_bytes = change in ("different-bytes", "worker-bytes")
        message = "differs from the watchdog seal" if changed_bytes else None
        with pytest.raises(ValueError, match=message):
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
        profile="code",
        base=tmp_path / "base",
        out=tmp_path / "published",
        source=tmp_path,
        payload_source_receipt=None,
        collection=tmp_path / "collection",
        adopted_collection=None,
        collection_freeze=None,
        weighted_importance=None,
        threads=1,
        source_bf16_embedding=False,
        keep=tmp_path / "keep",
        quantizer=delta.LLAMA / "build-cpu/bin/llama-quantize",
        expert_inputs=None,
    )
    imatrix = args.collection / delta.IMATRIX
    imatrix.parent.mkdir(parents=True)
    imatrix.touch()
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
    monkeypatch.setattr(delta, "HIDDEN", 1)
    monkeypatch.setattr(delta, "read_keep", lambda *_: [keep])
    monkeypatch.setattr(delta, "core_keep", lambda _: [core])
    monkeypatch.setattr(delta, "base_specs", lambda _: [spec for spec, _ in entries])
    monkeypatch.setattr(delta, "profile_specs", lambda *_: specs)
    monkeypatch.setattr(delta, "audited_row_count", lambda *_, **__: 32)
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
    monkeypatch.setattr(delta, "select_imatrix", lambda *parts: parts[-2].touch())
    part = tmp_path / "quantized"
    part.touch()
    monkeypatch.setattr(delta, "convert_layer", lambda *a, **kw: part)
    monkeypatch.setattr(delta, "layer_payloads", lambda *_: (b"G", b"D"))

    def router(_native, _layer, _ids, name, _stride):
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


@pytest.mark.parametrize(
    "fault", [None, "slot", "padding", "core", "missing-down", "floor", "native-id"]
)
def test_code_and_decomp_directories_are_independent(fault, monkeypatch):
    core = list(range(383, 0, -2))
    widths = (309, 320, 192, 215)
    code = sorted([*core, 0])
    decomp = [sorted([*core, *range(0, 2 * (n - 192), 2)]) for n in widths]
    monkeypatch.setattr(profiles, "HIDDEN", 2)
    monkeypatch.setattr(profiles, "core_keep", lambda _: [core] * len(widths))
    monkeypatch.setattr(profiles, "CODE_WIDTHS", (193,) * len(widths))
    monkeypatch.setattr(
        profiles,
        "CODE_KEEP",
        hashlib.sha256(np.array([code] * len(widths), dtype="<i4")).hexdigest(),
    )
    objects = {}
    payloads = {}
    floor = profiles.DECOMP_MIRROR_FLOOR
    objects[floor] = profiles.TensorSpec(floor, (2,), "I32", profiles.CONTIGUOUS)
    payloads[floor] = (-1 if fault == "floor" else 4_000_000_000).to_bytes(8, "little", signed=True)
    declared = {objects[floor]}
    for layer, keep in enumerate(decomp):
        for profile, ids in ((profiles.CODE, code), (profiles.DECOMP, keep)):
            # Promote both a core and (where present) an extra. The latter is omitted
            # from the IQ planes, while the former's cal1 bytes are unchanged.
            overlay = [core[0], 0] if profile == profiles.DECOMP and layer == 0 else []
            overlay.sort()
            specs = profiles.profile_specs(
                layer, profile, len(ids), len(overlay), int(bool(overlay))
            )
            for spec in specs:
                objects[spec.name] = spec
            declared.update(specs)
            extras, rows = directory_rows(core, ids)
            if overlay:
                native_spec = specs[-3]
                words = [0, 382] if fault == "native-id" else overlay
                payloads[native_spec.name] = np.asarray(words, dtype="<i4").tobytes()
            if extras:
                payloads[specs[0].name] = np.asarray(extras, dtype="<i4").tobytes()
                if fault == "missing-down" and profile == profiles.DECOMP and layer == 0:
                    del objects[specs[-1].name]
                specs = specs[1:]
            if fault == "slot" and profile == profiles.DECOMP and layer == 0:
                rows[-1, 1] = 256
            payloads[specs[0].name] = rows.tobytes()
            for spec, part, dtype, columns in zip(
                specs[1:3], ("gate", "bias"), ("<u2", "<u4"), (2, 1), strict=True
            ):
                native = np.repeat(np.arange(384, dtype=dtype)[:, None], columns, axis=1)
                original = profiles.layer_prefix(layer) + "router/" + part
                payloads[original] = native[core].tobytes()
                stride = 224 if len(ids) <= 224 else 320
                router = np.zeros((stride, columns), dtype=dtype)
                router[: len(ids)] = native[ids]
                if profile == profiles.DECOMP and layer == 0:
                    if fault == "padding":
                        router[len(ids), 0] = 1
                    if fault == "core":
                        router[ids.index(core[0]), 0] = 0
                payloads[spec.name] = router.tobytes()
    artifact = SimpleNamespace(
        objects=objects.values(), find=objects.__getitem__, payload=payloads.__getitem__
    )
    if fault:
        with pytest.raises(ValueError):
            profiles.validate_profile_directory(artifact)
    else:
        assert profiles.validate_profile_directory(artifact) == declared


def test_source_overlay_preserves_every_mxfp4_word(monkeypatch):
    pytest.importorskip("conversion")
    from tools.artifact.ggml_layouts import decode_iq_lane_tiles_plane
    from tools.convert.deepseek_v4_1_flash import pack_1214_delta as delta

    monkeypatch.setattr(delta, "HIDDEN", 256)
    monkeypatch.setattr(delta, "INTERMEDIATE", 256)
    rng = np.random.default_rng(1214)
    words = {
        p: (rng.integers(0, 256, (256, 128), np.uint8), rng.integers(100, 130, (256, 8), np.uint8))
        for p in ("w1", "w2", "w3")
    }

    def raw(name):
        part, field = name.rsplit(".", 2)[-2:]
        return words[part][field == "scale"]

    source = SimpleNamespace(
        raw=raw,
        descriptor=lambda name: SimpleNamespace(
            shape=raw(name).shape,
            dtype="I8" if name.endswith("weight") else "F8_E8M0",
        ),
    )
    fused, down = delta.native_payloads(source, 0, [319])
    gu = decode_iq_lane_tiles_plane(np.frombuffer(next(fused), np.uint8), "MXFP4_E2M1", 512, 256)
    dw = decode_iq_lane_tiles_plane(np.frombuffer(next(down), np.uint8), "MXFP4_E2M1", 256, 256)
    split = gu.reshape(32, 2, 8, 136)
    for name, decoded in (("w1", split[:, 0]), ("w2", dw), ("w3", split[:, 1])):
        rows = decoded.reshape(256, 136)
        np.testing.assert_array_equal(rows[:, :8], words[name][1])
        np.testing.assert_array_equal(rows[:, 8:], words[name][0])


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
    sq[2] = 0
    with pytest.raises(ValueError, match="insufficient"):
        routed_importance(tensors, "w", 3, keep, [190, 383])
    shrunk, count = routed_importance(tensors, "w", 3, keep, [190, 383], prior_rows=128)
    pooled = sq.sum(axis=0, dtype=np.float64) / n.sum()
    np.testing.assert_allclose(
        shrunk / count[:, None], (sq[[2, 3]] + 128 * pooled) / (n[[2, 3], None] + 128)
    )


@pytest.mark.parametrize("part", ["gate_up", "down"])
def test_mixed_plane_imatrix_has_exact_pooled_pseudocounts(tmp_path, monkeypatch, part):
    pytest.importorskip("conversion")
    import gguf

    from tools.convert.deepseek_v4_1_flash import pack_1214_delta as delta

    # Counts sum to 12 (two tokens at top-6); the zero-count row is present but unrouted.
    keep = [24, 4, 17, 2]
    selected = [2, 4, 11]
    counts = [2, 0, 7, 3]
    sums = [[9.5, 0.25], [0, 0], [19, 3.75], [0.75, 7.5]]
    fields = {"imatrix.chunk_size": SimpleNamespace(contents=lambda: 2)}
    names = [f"blk.0.ffn_{projection}_exps.weight" for projection in ("gate", "up", "down")]
    tensors = []
    for i, name in enumerate(names, start=1):
        for suffix, values in ((".in_sum2", np.array(sums) * i), (".counts", counts)):
            tensors.append(
                SimpleNamespace(
                    name=name + suffix,
                    data=np.asarray(values, dtype=np.float32),
                    tensor_type=delta.Q.F32,
                )
            )
    monkeypatch.setattr(delta, "layer_spec", lambda *_: dict.fromkeys(names, (None, (2,))))
    collected = SimpleNamespace(fields=fields, tensors=tensors)
    path = tmp_path / "importance.gguf"
    projections = delta.PLANE_PROJECTIONS[part]
    delta.select_imatrix(
        collected,
        0,
        keep,
        selected,
        path,
        delta.MAX_RECIPE,
        unobserved=True,
        projections=projections,
    )
    result = {t.name: t.data for t in gguf.GGUFReader(path).tensors}
    # Independent scalar recipe: 128 * (29.25, 11.5) / 12 gives (312, 368/3).
    # The last two rows have no observations: one has a slot, and one is absent.
    factor = {"gate": 1, "up": 2, "down": 3}
    expected_names = set()
    for projection in {"gate", "up"} if part == "gate_up" else {"down"}:
        name = f"blk.0.ffn_{projection}_exps.weight"
        expected_names.update((name + ".in_sum2", name + ".counts"))
        want = np.asarray([[312.75, 368 / 3 + 7.5], [312, 368 / 3], [312, 368 / 3]], np.float64)
        np.testing.assert_array_equal(
            result[name + ".in_sum2"], (want * factor[projection]).astype(np.float32)
        )
        np.testing.assert_array_equal(result[name + ".counts"], [131, 128, 128])
    assert result.keys() == expected_names


def test_adopted_importance_reads_collected_order_and_priors_only_unobserved_controls():
    pytest.importorskip("conversion")
    from tools.convert.deepseek_v4_1_flash.pack_1214_delta import Q, routed_importance

    collected = [1, 191, 190, 383]  # The adopted campaign's order, not the packed keep's.
    n = np.array([201, 211, 100, 503], dtype=np.float32)
    sq = np.arange(12, dtype=np.float32).reshape(4, 3) + 1
    tensors = {
        "w.in_sum2": SimpleNamespace(data=sq, tensor_type=Q.F32),
        "w.counts": SimpleNamespace(data=n, tensor_type=Q.F32),
    }
    with pytest.raises(ValueError, match="no collected importance"):
        routed_importance(tensors, "w", 3, collected, [190, 7], prior_rows=128)
    with pytest.raises(ValueError, match="no collected importance"):
        routed_importance(tensors, "w", 3, collected, [190, 7], unobserved=True)
    shrunk, count = routed_importance(
        tensors, "w", 3, collected, [190, 7], prior_rows=128, unobserved=True
    )
    pooled = sq.sum(axis=0, dtype=np.float64) / n.sum()
    np.testing.assert_array_equal(count, [228, 128])
    np.testing.assert_allclose(shrunk[0], sq[2] + 128 * pooled, rtol=1e-6)
    np.testing.assert_allclose(shrunk[1], 128 * pooled, rtol=1e-6)


REST = [[] for _ in range(39)]


def _adoption_case(tmp_path):
    import hashlib
    import json

    def write(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        return path

    rest = [[] for _ in range(39)]
    donor_freeze = write("donor-freeze.json", {"ordered_keep": [[1, 2, 3, 4], *rest]})
    donor_native = write("donor-native.json", [[4], *rest])
    imatrix = tmp_path / "imatrix.gguf"
    imatrix.write_bytes(b"sealed importance")
    native = write("native.json", [[5], *rest])
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()  # noqa: E731
    recipient = write(
        "freeze.json",
        {
            "ordered_keep": [[1, 2, 5], *rest],
            "native_sha256": digest(native),
            "hot_mirror_min_bytes": 0,
        },
    )
    record = dict(
        freeze_sha256=digest(donor_freeze),
        native_sha256=digest(donor_native),
        imatrix_sha256=digest(imatrix),
        recipient_freeze_sha256=digest(recipient),
    )
    return record, donor_freeze, donor_native, imatrix, recipient, native


def test_adoption_pins_snapshots_and_requires_donor_iq_records(tmp_path):
    pytest.importorskip("conversion")
    from tools.convert.deepseek_v4_1_flash.pack_1214_delta import check_adoption

    record, donor_freeze, donor_native, imatrix, recipient, native = _adoption_case(tmp_path)
    check_adoption(
        record, donor_freeze, donor_native, imatrix, recipient, [[1, 2, 5], *REST], native, 0
    )
    with pytest.raises(ValueError, match="differs from the adopted recipient freeze"):
        check_adoption(
            record, donor_freeze, donor_native, imatrix, recipient, [[1, 5], *REST], native, 0
        )
    for key in record:
        with pytest.raises(ValueError, match="differ from the step 1 record"):
            check_adoption(
                record | {key: "0" * 64},
                donor_freeze,
                donor_native,
                imatrix,
                recipient,
                [[1, 2, 5], *REST],
                native,
                0,
            )
    # Donor-native 4 demoted to IQ has no donor IQ importance row.
    import hashlib
    import json

    native.write_text(json.dumps([[], *REST]))
    recipient.write_text(
        json.dumps(
            {
                "ordered_keep": [[1, 4], *REST],
                "native_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
                "hot_mirror_min_bytes": 0,
            }
        )
    )
    record["recipient_freeze_sha256"] = hashlib.sha256(recipient.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="not a donor IQ record"):
        check_adoption(
            record, donor_freeze, donor_native, imatrix, recipient, [[1, 4], *REST], native, 0
        )


def test_verified_source_rejects_unproven_or_changed_copies(tmp_path):
    pytest.importorskip("conversion")
    import json
    import struct

    from tools.convert.deepseek_v4_1_flash import source_copy

    canonical, copy = tmp_path / "canonical", tmp_path / "copy"
    for root in (canonical, copy):
        root.mkdir()
        meta = json.dumps({"weight_map": {"t": "model-1.safetensors"}}).encode()
        (root / source_copy.INDEX).write_bytes(meta)
        head = json.dumps({"t": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}}).encode()
        (root / "model-1.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + b"abcd")
    receipt = source_copy.build_receipt(
        source_copy.hash_side(canonical, 1), source_copy.hash_side(copy, 1)
    )
    # Without download etags the shard is unproven against upstream.
    assert receipt["identical"] is False
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="does not prove identity"):
        source_copy.VerifiedSource(path, canonical, tmp_path / "unproven")
    for entry in receipt["files"].values():
        entry["etag_match"] = True
    receipt["identical"] = True
    path.write_text(json.dumps(receipt))
    snapshots = iter(tmp_path / f"snapshot-{n}" for n in range(8))
    source = source_copy.VerifiedSource(path, canonical, next(snapshots))
    assert source.directory != copy and (source.directory / source_copy.INDEX).is_file()
    assert bytes(source.raw("t").reshape(-1)) == b"abcd"
    with pytest.raises(ValueError, match="does not prove identity"):
        source_copy.VerifiedSource(path, copy, next(snapshots))
    # A tensor reads the checked descriptor's mapping, not a later pathname lookup, and the
    # replaced pathname fails the closing check.
    shard = copy / "model-1.safetensors"
    displaced = tmp_path / "displaced"
    shard.rename(displaced)
    shard.write_bytes(displaced.read_bytes().replace(b"abcd", b"wxyz"))
    assert bytes(source.raw("t").reshape(-1)) == b"abcd"
    with pytest.raises(ValueError, match="differs from the hashed instance"):
        source.close()
    with pytest.raises(ValueError, match="differs from the hashed instance"):
        source_copy.VerifiedSource(path, canonical, next(snapshots))


@pytest.mark.parametrize(
    "extra",
    [
        ["--weighted-importance", "w", "--unsealed-experiment", "--adopted-collection", "r"],
        ["--weighted-importance", "w"],
        [],
    ],
)
def test_converter_refuses_sealed_reweighting_and_unflagged_experiments(monkeypatch, extra):
    pytest.importorskip("conversion")
    import sys

    from tools.convert.deepseek_v4_1_flash import pack_1214_delta as delta

    common = ["--collection-freeze", "f", "--collection-native-keep", "n"]
    argv = ["pack_1214_delta", "--profile", "decomp", "--freeze", "z", "--native-keep", "n"]
    monkeypatch.setattr(sys, "argv", [*argv, "--hot-mirror-min-bytes", "0", *common, *extra])
    monkeypatch.setattr(delta, "pack", lambda _: pytest.fail("refused arguments reached pack"))
    with pytest.raises(SystemExit):
        delta.main()
