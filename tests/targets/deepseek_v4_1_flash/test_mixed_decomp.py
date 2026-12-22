"""Byte-level tests of mixed decomp assembly from legacy compacted planes."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tools.artifact.container import Artifact, ArtifactIdentity, ArtifactWriter, TensorSpec
from tools.convert.deepseek_v4_1_flash import mixed_decomp as mix
from tools.convert.deepseek_v4_1_flash import profiles as p

IQ_CODECS = tuple(slug for slug in p.CODECS if slug != "mxfp4")


def test_sparse_map(tmp_path):
    path = tmp_path / "pairs.json"
    path.write_text(
        '{"0:4":{"gate_up":"iq1_m","down":"iq2_xs"},'
        '"1:5":"native","2:6":"inherited","3:7":"dropped",'
        '"4:8":{"gate_up":"mxfp4","down":"iq2_xs"}}'
    )
    assert mix.read_pair_map(path) == {
        (0, 4): ("iq1_m", "iq2_xs"),
        (1, 5): p.NATIVE_PAIR,
        (2, 6): "inherited",
        (3, 7): "dropped",
        (4, 8): ("mxfp4", "iq2_xs"),
    }
    for text in (
        '{"0:4":"native","0:4":"dropped"}',
        '{"00:4":"native"}',
        '{"40:4":"native"}',
        '{"0:384":"native"}',
        '{"0:4":{"gate_up":"mxfp4","down":"q5_k"}}',
        '{"0:4":{"gate_up":"mxfp4","down":"mxfp4"}}',
    ):
        path.write_text(text)
        with pytest.raises(ValueError):
            mix.read_pair_map(path)


def _payload(layer, source, part, codec):
    byte = (layer + 3 * source + list(p.CODECS).index(codec) * 41 + len(part)) % 251
    return bytes([byte]) * mix.plane_bytes(codec, part)


def _router(layer, source, part):
    width = p.HIDDEN if part == "gate" else 1
    dtype = "<u2" if part == "gate" else "<u4"
    return np.full(width, 1 + layer + source, dtype=dtype).tobytes()


def _routers(layer, ids):
    return [b"".join(_router(layer, source, part) for source in ids) for part in ("gate", "bias")]


def _write_w0(path, core, orphan=False):
    floor = TensorSpec(p.DECOMP_MIRROR_FLOOR, (2,), "I32", p.CONTIGUOUS)
    tensors = [(floor, (600).to_bytes(8, "little"))]
    for layer, extras in enumerate(([192, 193], list(range(192, 226)))):
        prefix = p.layer_prefix(layer)
        core_router = (
            TensorSpec(prefix + "router/gate", (192, p.HIDDEN), "BF16", p.CONTIGUOUS),
            TensorSpec(prefix + "router/bias", (192,), "FP32", p.CONTIGUOUS),
        )
        tensors.extend(zip(core_router, _routers(layer, core), strict=True))
        codecs = p.default_pair(layer)
        for part, spec, codec in zip(
            ("gate_up", "down"),
            p.expert_plane_specs(
                prefix + "routed_experts/", len(core), *(p.CODECS[c].format for c in codecs)
            ),
            codecs,
            strict=True,
        ):
            tensors.append((spec, b"".join(_payload(layer, s, part, codec) for s in core)))
        native = [7, 192] if layer == 0 else []
        ids = core + extras
        specs = p.profile_specs(
            layer, p.DECOMP, len(ids), len(native), len(set(native) & set(extras))
        )
        _, rows = p.directory_rows(core, ids)
        tensors.extend(
            zip(specs[:2], (np.asarray(extras, dtype="<i4").tobytes(), rows.tobytes()), strict=True)
        )
        for spec, data in zip(specs[2:4], _routers(layer, ids), strict=True):
            tensors.append((spec, data.ljust(len(data) * spec.shape[0] // len(ids), b"\0")))
        for part, spec, codec in zip(
            ("gate_up", "down"), specs[4:6], p.default_pair(layer), strict=True
        ):
            tensors.append(
                (spec, b"".join(_payload(layer, s, part, codec) for s in extras if s not in native))
            )
        if native:
            tensors.append((specs[6], np.asarray(native, dtype="<i4").tobytes()))
            for part, spec in zip(("gate_up", "down"), specs[7:], strict=True):
                tensors.append((spec, b"".join(_payload(layer, s, part, "mxfp4") for s in native)))
        code_ids = [*core, 383]
        code_specs = p.profile_specs(layer, p.CODE, len(code_ids))
        _, code_rows = p.directory_rows(core, code_ids)
        tensors.extend(zip(code_specs[:2], (b"\x7f\x01\0\0", code_rows.tobytes()), strict=True))
        for spec, data in zip(code_specs[2:4], _routers(layer, code_ids), strict=True):
            tensors.append((spec, data.ljust(len(data) * spec.shape[0] // len(code_ids), b"\0")))
        for part, spec, codec in zip(("gate_up", "down"), code_specs[4:], codecs, strict=True):
            tensors.append((spec, _payload(layer, 383, part, codec)))
    opaque = TensorSpec("dspark/test", (1,), "I32", p.CONTIGUOUS)
    tensors.append((opaque, b"test"))
    if orphan:
        spec = TensorSpec(
            p.bucket_prefix(0, p.NATIVE_PAIR) + "source_ids", (1,), "I32", p.CONTIGUOUS
        )
        tensors.append((spec, b"\xc0\0\0\0"))
    with ArtifactWriter(
        path, ArtifactIdentity("deepseek", "test"), [s for s, _ in tensors]
    ) as writer:
        for spec, data in tensors:
            writer.write(spec.name, data)


def test_mixed_pack_projects_independently_and_preserves_compacted_source_bytes(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(p, "HIDDEN", 256)
    monkeypatch.setattr(p, "INTERMEDIATE", 256)
    core = list(range(192))
    monkeypatch.setattr(p, "core_keep", lambda _: [core] * 2)
    monkeypatch.setattr(p, "CODE_WIDTHS", (193, 193))
    code_keep = np.asarray([[*core, 383]] * 2, dtype="<i4")
    monkeypatch.setattr(p, "CODE_KEEP", hashlib.sha256(code_keep.tobytes()).hexdigest())
    w0 = tmp_path / "w0.ninfer"
    _write_w0(w0, core)
    calls = []

    def supply(layer, source, part, codec):
        calls.append((layer, source, part, codec))
        return _payload(layer, source, part, codec), {"fixture": "encoder"}

    def pack(base, output, changes, ceiling_bytes=2**30):
        with Artifact.open(base) as artifact:
            return mix.assemble_mixed_decomp(
                artifact,
                output,
                changes,
                protected={(0, 192)},
                ceiling_bytes=ceiling_bytes,
                restore_router=_router,
                supply_plane=supply,
                audited_inputs={"w0": "fixture"},
            )

    control = tmp_path / "marked-w0.ninfer"
    pack(w0, control, {})
    assert calls == []
    with Artifact.open(w0) as baseline, Artifact.open(control) as marked:
        for layer in range(2):
            router_prefix = p.layer_prefix(layer) + "router/decomp/"
            for name in ("rows", "gate", "bias"):
                with (
                    baseline.payload(router_prefix + name) as before,
                    marked.payload(router_prefix + name) as after,
                ):
                    assert before == after
            extras = [193] if layer == 0 else range(192, 226)
            groups = [(p.default_pair(layer), extras)]
            if layer == 0:
                groups.append((p.NATIVE_PAIR, (7, 192)))
            for pair, ids in groups:
                prefix = p.bucket_prefix(layer, pair)
                with marked.payload(prefix + "source_ids") as members:
                    assert np.frombuffer(members, "<i4").tolist() == list(ids)
                for part, codec in zip(("gate_up", "down"), pair, strict=True):
                    with marked.payload(prefix + part) as plane:
                        assert plane == b"".join(_payload(layer, s, part, codec) for s in ids)

    mixed = tmp_path / "mixed.ninfer"
    gate, down = p.default_pair(0)
    new_gate = next(codec for codec in IQ_CODECS if codec != gate)
    new_down = next(codec for codec in reversed(IQ_CODECS) if codec != down)
    receipt = pack(
        w0,
        mixed,
        {
            (0, 7): "inherited",
            (0, 193): (gate, new_down),
            (0, 194): (new_gate, down),
            (1, 192): "dropped",
        },
    )
    core_revert = receipt["layers"][0]["records"]["7"]
    assert (
        core_revert["previous_planes"]["down"]["sha256"]
        == hashlib.sha256(_payload(0, 7, "down", "mxfp4")).hexdigest()
    )
    assert core_revert["down"]["sha256"] == hashlib.sha256(_payload(0, 7, "down", down)).hexdigest()
    assert sorted(calls) == sorted(
        [
            (0, 193, "down", new_down),
            (0, 194, "gate_up", new_gate),
            (0, 194, "down", down),
        ]
    )
    with Artifact.open(w0) as baseline, Artifact.open(mixed) as result:
        p.validate_profile_directory(result)
        for obj in baseline.objects:
            if "/router/decomp/" in obj.name or "/routed_experts/decomp_extra/" in obj.name:
                continue
            assert p.object_spec(result.find(obj.name)) == p.object_spec(obj)
            with baseline.payload(obj.name) as before, result.payload(obj.name) as after:
                assert before == after, obj.name
        for part, codec in (("gate_up", gate), ("down", new_down)):
            name = p.bucket_prefix(0, (gate, new_down)) + part
            with result.payload(name) as payload:
                assert bytes(payload) == _payload(0, 193, part, codec)
            rec = receipt["layers"][0]["records"]["193"][part]
            assert rec["sha256"] == hashlib.sha256(_payload(0, 193, part, codec)).hexdigest()
        assert receipt["layers"][0]["records"]["193"]["gate_up"]["provenance"]["w0_slot"] == 0
        with result.payload(p.layer_prefix(0) + "router/decomp/gate") as router:
            assert router[194 * 512 : 195 * 512] == _router(0, 194, "gate")
        with result.payload(p.layer_prefix(1) + "router/decomp/rows") as router:
            assert np.frombuffer(router, "<i4")[3 * 192] == 193
        marker = result.find(p.DECOMP_CODEC_VERSION.name)
        bucket = result.find(p.bucket_prefix(0, (new_gate, down)) + "source_ids")
        payload_start = result.payload_offset
    for spec, bad_word, message in (
        (marker, 3, "unknown decomp codec inventory version"),
        (bucket, 193, "invalid codec bucket members"),  # Duplicate across distinct buckets.
        (bucket, 195, "invalid codec bucket members"),  # Inactive source.
        (bucket, 3, "missing codec buckets"),  # Valid core override, uncovered extra.
    ):
        changed = tmp_path / "corrupt.ninfer"
        changed.write_bytes(mixed.read_bytes())
        with changed.open("r+b") as file:
            file.seek(payload_start + spec.offset)
            file.write(bad_word.to_bytes(4, "little"))
        with Artifact.open(changed) as artifact, pytest.raises(ValueError, match=message):
            p.validate_profile_directory(artifact)
    rejected = tmp_path / "refused.ninfer"
    with pytest.raises(ValueError, match="cannot drop"):
        pack(w0, rejected, {(0, 192): "dropped"})
    with pytest.raises(ValueError, match="campaign ceiling"):
        pack(w0, rejected, {}, receipt["durable_bytes"] // 2)
    assert not rejected.exists()

    hybrid = tmp_path / "hybrid.ninfer"
    _write_w0(hybrid, core, orphan=True)
    with pytest.raises(ValueError, match="unknown decomp profile object"):
        pack(hybrid, rejected, {})


def test_encoder_bundle_supplies_exact_splice_inputs(tmp_path, monkeypatch):
    pytest.importorskip("conversion")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "out/tmp-vw"))
    import mixcodec_encode as encoder
    from mixcodec_inputs import SealedW0
    from mixcodec_pack import ApprovedPlanes, approval_digest
    from mixcodec_qual import file_identity

    monkeypatch.setattr(p, "HIDDEN", 256)
    monkeypatch.setattr(p, "INTERMEDIATE", 256)
    core = list(range(192))
    monkeypatch.setattr(p, "core_keep", lambda _: [core] * 2)
    monkeypatch.setattr(p, "CODE_WIDTHS", (193, 193))
    code_keep = np.asarray([[*core, 383]] * 2, dtype="<i4")
    monkeypatch.setattr(p, "CODE_KEEP", hashlib.sha256(code_keep.tobytes()).hexdigest())
    w0 = tmp_path / "w0.ninfer"
    _write_w0(w0, core)
    gate, down = p.default_pair(0)
    new_down = next(codec for codec in IQ_CODECS if codec != down)
    audited = {
        "w0_sha256": "fixture",
        "w0_collection": {"imatrix_sha256": "fixture"},
        "w0_collection_seal_sha256": "fixture",
        "selection_policy": {"protected_sha256": "fixture"},
    }
    sealed_w0 = SealedW0(w0, tuple(file_identity(w0.stat())))
    monkeypatch.setattr(
        encoder, "binding", lambda _: (sealed_w0, set(), {"durable_bytes": 2**30}, audited)
    )
    monkeypatch.setattr(
        encoder,
        "collection_inputs",
        lambda *_: SimpleNamespace(
            root=Path("/fixture"),
            snapshot=None,
            shards={},
            metadata={},
            checkpoint_audit={"canonical": "/fixture"},
            collection_audit={**audited["w0_collection"], "seal_sha256": "fixture"},
        ),
    )
    monkeypatch.setattr(encoder, "AuditedSource", lambda *_: None)
    monkeypatch.setattr(encoder, "encoder_identity", lambda *_: {"quantizer": "fixture"})
    calls = []

    def batches(_args, _inputs, work, jobs):
        for index, ((layer, part, codec), ids) in enumerate(jobs.items()):
            scratch = work / str(index)
            scratch.mkdir()
            for expert in ids:
                if codec != "mxfp4":
                    calls.append((expert, part, codec))
                (scratch / f"{expert}.bin").write_bytes(_payload(layer, expert, part, codec))
            yield (layer, part, codec, ids), scratch, {}

    monkeypatch.setattr(encoder, "execute_batches", batches)
    monkeypatch.setattr(
        encoder,
        "router_payload",
        lambda _, layer, ids, part, _stride: np.frombuffer(_router(layer, ids[0], part), np.uint8),
    )
    pairs = tmp_path / "selection.json"
    pairs.write_text(
        json.dumps(
            {
                "0:7": {"gate_up": gate, "down": new_down},  # One exact cal1 slice, one re-encode.
                "0:193": {"gate_up": gate, "down": new_down},  # W0 gate is not supplied.
                "0:194": "native",  # New source: both planes and both router rows.
                "1:192": "dropped",
            }
        )
    )
    output = tmp_path / "bundle"
    encoder.encode(
        SimpleNamespace(
            out=output,
            pair_map=pairs,
            w0=w0,
            collection=tmp_path,
            code=w0,
            workers=1,
            quantizer=None,
        )
    )
    assert calls == [(7, "down", new_down), (193, "down", new_down)]
    approval = output / "approval.json"
    draft = json.loads(approval.read_bytes())
    for (expert, part, codec), kind in {
        (7, "gate_up", gate): "inherited-cal1",
        (7, "down", new_down): "cal1-cpu-quantizer",
        (193, "down", new_down): "cal1-cpu-quantizer",
        (194, "gate_up", "mxfp4"): "source-mxfp4",
        (194, "down", "mxfp4"): "source-mxfp4",
    }.items():
        entry = draft["planes"][f"0:{expert}:{part}:{codec}"]
        assert entry["donor"]["kind"] == kind
        assert (output / entry["path"]).read_bytes() == _payload(0, expert, part, codec)
    assert set(draft["router_rows"]) == {"0:194:gate", "0:194:bias"}
    assert draft["selection_review"] is None
    review = {
        "approval_payload_sha256": approval_digest(draft),
        "approved_low_support_iq": {},
    }
    draft["selection_review"] = encoder.store(output, "review.json", json.dumps(review).encode())
    approval.write_text(json.dumps(draft | {"low_support_iq": {"0:7:down:iq2_xs": 0}}))
    with pytest.raises(ValueError, match="selection review does not approve"):
        ApprovedPlanes(approval, audited)
    approval.write_text(json.dumps(draft))
    with pytest.raises(ValueError, match="does not bind the W0 seal"):
        ApprovedPlanes(approval, audited | {"selection_policy": {"protected_sha256": "edited"}})
    supplied = ApprovedPlanes(approval, audited)
    with Artifact.open(w0) as artifact:
        mix.assemble_mixed_decomp(
            artifact,
            tmp_path / "mixed.ninfer",
            supplied.changes,
            protected=set(),
            ceiling_bytes=2**30,
            restore_router=supplied.router,
            supply_plane=supplied.plane,
            audited_inputs=audited,
        )
    supplied.complete()
