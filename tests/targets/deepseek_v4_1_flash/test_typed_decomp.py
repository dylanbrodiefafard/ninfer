"""Byte-level tests of the typed decomp inventories built from an expert list."""

import json

import numpy as np
import pytest

from tools.artifact.container import Artifact
from tools.convert.deepseek_v4_1_flash import profiles as p
from tools.convert.deepseek_v4_1_flash import typed_decomp as td

from .test_mixed_decomp import _payload, _router, _write_w0


def expert_list(layers, native=()):
    return json.dumps({"mxfp4": list(native), "codecs": layers}).encode()


def filled(extra=(), drop=()):
    records = {f"{layer}:{e}": ["iq2_xxs", "iq2_xxs"] for layer in range(40) for e in range(6)}
    records |= dict(extra)
    return {key: value for key, value in records.items() if key not in drop}


def test_expert_list_keeps_a_codec_for_each_plane():
    selection = td.parse_selection(
        expert_list(filled([("3:200", ["mxb3", "iq1_m"])], ["7:2"]), native=["7:2"])
    )
    assert selection[3][200] == ("mxb3", "iq1_m") and list(selection[3]) == [0, 1, 2, 3, 4, 5, 200]
    assert selection[7][2] == p.NATIVE_PAIR and list(selection[7]) == [0, 1, 2, 3, 4, 5]
    assert td.buckets(selection[7]) == [
        (("iq2_xxs", "iq2_xxs"), [0, 1, 3, 4, 5]),
        (p.NATIVE_PAIR, [2]),
    ]
    for raw in (
        expert_list(filled(), native=["7:2"]),  # Listed twice.
        expert_list(filled([("3:200", ["mxb3", "q5_k"])])),
        expert_list(filled([("3:384", ["mxb3", "mxb3"])])),
        expert_list(filled([("03:20", ["mxb3", "mxb3"])])),
        expert_list(filled(drop=["7:2"])),  # Five experts cannot route a token.
        b'{"mxfp4": [], "codecs": {"0:1": ["mxb3", "mxb3"], "0:1": ["iq1_m", "iq1_m"]}}',
    ):
        with pytest.raises(ValueError):
            td.parse_selection(raw)


def test_protected_records_stay_at_three_bits_or_better():
    selection = td.parse_selection(
        expert_list(
            filled([("0:9", ["mxb3", "mxb3"]), ("0:10", ["mxb3", "iq2_xs"])], ["1:3"]), ["1:3"]
        )
    )
    td.require_protected(selection, [[9], [3]])
    for layer in ([9, 10], [9, 11]):  # One plane below 3 bits; an absent record.
        with pytest.raises(ValueError, match="1 protected"):
            td.require_protected(selection, [layer, [3]])


def test_pinned_records_must_fit_the_primary():
    selection = td.parse_selection(expert_list(filled([("0:9", ["iq1_m", "mxb3"])]), ["1:9"]))
    pinned = td.routed_bytes({0: ("iq1_m", "mxb3"), 1: p.NATIVE_PAIR})
    codecs = ("mxb3", "mxfp4")
    assert td.require_startable(selection, codecs, pinned) == pinned
    assert td.require_startable(selection, (), 0) == 0
    with pytest.raises(ValueError, match="cannot start"):
        td.require_startable(selection, codecs, pinned - 1)


@pytest.fixture
def base(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "HIDDEN", 256)
    monkeypatch.setattr(p, "INTERMEDIATE", 256)
    core = list(range(192))
    monkeypatch.setattr(p, "core_keep", lambda _: [core] * 2)
    path = tmp_path / "base.ninfer"
    _write_w0(path, core)
    return path


def router_rows(layer, ids, part, stride):
    data = b"".join(_router(layer, source, part) for source in ids)
    return data.ljust(len(data) // len(ids) * stride, b"\0")


def planes(layer, pair, ids, part):
    codec = pair[td.PARTS.index(part)]
    return (_payload(layer, source, part, codec) for source in ids)


def test_separate_artifact_holds_only_the_listed_experts(tmp_path, base):
    codecs = list(p.CODECS)
    selection = [
        # 129 experts of which some lie outside the core, in every codec and in mixed pairs.
        {s: (codecs[s % len(codecs)], codecs[s // 3 % len(codecs)]) for s in range(0, 384, 3)}
        | {383: p.NATIVE_PAIR},
        dict.fromkeys(range(20, 260), p.default_pair(1)),
    ]
    assert [len(layer) for layer in selection] == [129, 240]
    output = tmp_path / "separate.ninfer"
    with Artifact.open(base) as source:
        td.assemble(source, output, selection, p.SEPARATE, router_rows=router_rows, planes=planes)
        dense = {spec.name for spec in td.base_specs(source, p.SEPARATE)}
        assert dense == {
            p.DECOMP_MIRROR_FLOOR,
            "dspark/test",
            *(
                f"text/layers/{layer}/router/{part}"
                for layer in (0, 1)
                for part in ("gate", "bias")
            ),
        }
        with Artifact.open(output) as packed:
            routed = p.validate_profile_directory(packed)
            assert p.inventory_version(packed) == p.SEPARATE
            assert {obj.name for obj in packed.objects} == dense | {spec.name for spec in routed}
            for name in dense:
                with source.payload(name) as before, packed.payload(name) as after:
                    assert before == after
            for layer, chosen in enumerate(selection):
                stored = {}
                for pair, ids in td.buckets(chosen):
                    prefix = p.bucket_prefix(layer, pair)
                    with packed.payload(prefix + "source_ids") as members:
                        assert np.frombuffer(members, "<i4").tolist() == ids
                    for part, codec in zip(td.PARTS, pair, strict=True):
                        with packed.payload(prefix + part) as data:
                            assert data == b"".join(_payload(layer, s, part, codec) for s in ids)
                    stored |= dict.fromkeys(ids, pair)
                assert dict(sorted(stored.items())) == chosen
                with packed.payload(p.layer_prefix(layer) + "router/decomp/rows") as rows:
                    assert np.frombuffer(rows, "<i4").reshape(-1, 3).tolist() == [
                        [s, row, row] for row, s in enumerate(chosen)
                    ]
            start = packed.payload_offset
            marker = packed.find(p.DECOMP_CODEC_VERSION.name).offset
            bucket = packed.find(p.bucket_prefix(1, p.default_pair(1)) + "source_ids").offset
            gate = packed.find("text/layers/0/router/decomp/gate").offset
            rows = packed.find("text/layers/0/router/decomp/rows").offset
        for offset, word, message in (
            (marker, 1, "missing or invalid"),  # A shared inventory needs the core experts.
            (marker, 3, "unknown decomp codec inventory version"),
            (bucket, 21, "invalid codec bucket members"),
            (gate, 77, "structural padding differs"),  # The row of a cal1 expert.
            (rows + 4, 5, "inconsistent physical slots"),
        ):
            changed = tmp_path / "corrupt.ninfer"
            changed.write_bytes(output.read_bytes())
            with changed.open("r+b") as file:
                file.seek(start + offset)
                file.write(word.to_bytes(4, "little"))
            with Artifact.open(changed) as artifact, pytest.raises(ValueError, match=message):
                p.validate_profile_directory(artifact)


def test_shared_artifact_keeps_the_core_planes_it_inherits(tmp_path, base):
    default = [p.default_pair(layer) for layer in range(2)]
    selection = [
        dict.fromkeys(range(192), default[0])
        | {7: ("mxb3", "mxb3"), 8: p.NATIVE_PAIR, 9: (default[0][0], "mxb3")}
        | {200: default[0], 383: ("mxb3", "iq2_xs")},
        dict.fromkeys(range(192), default[1]),
    ]
    output = tmp_path / "shared.ninfer"
    asked = []

    def supply(layer, pair, ids, part):
        asked.extend((layer, source, part) for source in ids)
        return planes(layer, pair, ids, part)

    with Artifact.open(base) as source:
        td.assemble(
            source, output, selection, p.SHARED_CORE, router_rows=router_rows, planes=supply
        )
        assert sorted(asked) == sorted(
            (0, s, part) for s in (7, 8, 9, 200, 383) for part in td.PARTS
        )
        with Artifact.open(output) as packed:
            p.validate_profile_directory(packed)
            assert p.inventory_version(packed) == p.SHARED_CORE
            for name in {spec.name for spec in td.base_specs(source, p.SHARED_CORE)}:
                with source.payload(name) as before, packed.payload(name) as after:
                    assert before == after
            with packed.payload("text/layers/0/router/decomp/rows") as rows:
                assert np.frombuffer(rows, "<i4").reshape(-1, 3)[-2:].tolist() == [
                    [200, 192, 192],
                    [383, 193, 193],
                ]
        del selection[0][5]
        with pytest.raises(ValueError, match="cannot drop"):
            td.assemble(
                source,
                tmp_path / "refused.ninfer",
                selection,
                p.SHARED_CORE,
                router_rows=router_rows,
                planes=planes,
            )
