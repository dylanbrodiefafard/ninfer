import argparse
import hashlib
import json
import os

import pytest

from tools.convert.deepseek_v4_1_flash.swap_1214_delta import sealed_base

FREEZE = b'{"ordered_keep": []}\n'
ARTIFACT = [1, 2, 3, 4, 5]


def seal(**changes):
    value = dict(
        status="PASS",
        supervised=True,
        freeze_sha256=hashlib.sha256(FREEZE).hexdigest(),
        embedding=dict(format="BF16", bytes=8, sha256="e" * 64),
        importance=dict(kind="sealed", imatrix_sha256="a" * 64),
        artifact=ARTIFACT,
    )
    return json.dumps(value | changes).encode()


def digest(seal_raw, **changes):
    value = dict(
        verdict_sha256=hashlib.sha256(seal_raw).hexdigest(), artifact=ARTIFACT, sha256="b" * 64
    )
    return json.dumps(value | changes).encode()


def test_sealed_base_returns_the_seal_and_its_recorded_digest():
    raw = seal()
    sealed, content = sealed_base(raw, digest(raw), FREEZE)
    assert sealed["artifact"] == ARTIFACT
    assert content == (ARTIFACT[2], "b" * 64)


@pytest.mark.parametrize(
    ("seal_raw", "digest_changes", "message"),
    [
        (seal(importance=dict(kind="unsealed-experiment")), {}, "sealed importance"),
        (seal(supervised=False), {}, "sealed importance"),
        (seal(freeze_sha256="0" * 64), {}, "freeze"),
        (seal(embedding=dict(format="Q5_K")), {}, "BF16"),
        (seal(), dict(verdict_sha256="0" * 64), "digest record"),
        (seal(), dict(artifact=[1, 2, 3, 4, 6]), "digest record"),
        (seal(), dict(sha256="B" * 64), "digest record"),
    ],
)
def test_sealed_base_refuses_unbound_seals_and_digests(seal_raw, digest_changes, message):
    with pytest.raises(ValueError, match=message):
        sealed_base(seal_raw, digest(seal_raw, **digest_changes), FREEZE)


def test_cleanup_ownership_follows_the_inode_not_the_name(tmp_path):
    from tools.convert.deepseek_v4_1_flash.swap_1214_delta import owned

    out = tmp_path / "out.ninfer"
    out.write_bytes(b"ours")
    fd = os.open(out, os.O_RDONLY)
    try:
        assert owned(out, fd)
        replacement = tmp_path / "other"
        replacement.write_bytes(b"theirs")
        replacement.rename(out)
        assert not owned(out, fd)
        out.unlink()
        assert not owned(out, fd)
    finally:
        os.close(fd)


def test_admission_refuses_seal_bytes_other_than_the_admitted_ones(tmp_path):
    from tools.convert.deepseek_v4_1_flash.swap_1214_delta import admit_inputs

    raw = seal()
    (tmp_path / "seal.json").write_bytes(raw)
    (tmp_path / "digest.json").write_bytes(digest(raw))
    step1 = tmp_path / "step1"
    step1.mkdir()
    (step1 / "freeze.json").write_bytes(FREEZE)
    (step1 / "native.json").write_bytes(b"[]\n")
    args = argparse.Namespace(
        base_seal=tmp_path / "seal.json",
        base_digest=tmp_path / "digest.json",
        base_seal_sha256=hashlib.sha256(raw).hexdigest(),
        base_digest_sha256=hashlib.sha256(digest(raw)).hexdigest(),
        base_step1=step1,
        collection_freeze=None,
        collection_native_keep=None,
        manifest=None,
        audit_receipt=None,
        payload_source_receipt=None,
        target_map=None,
        adopted_collection=None,
    )
    work = tmp_path / "work"
    work.mkdir()
    snapshot, _, content = admit_inputs(args, work)
    assert content == (ARTIFACT[2], "b" * 64)
    assert args.base_step1 == work / "inputs/base-step1"
    assert snapshot.digests["base-step1/freeze.json"] == hashlib.sha256(FREEZE).hexdigest()
    args.base_step1 = step1
    args.base_seal_sha256 = "0" * 64
    (tmp_path / "work2").mkdir()
    with pytest.raises(ValueError, match="admitted bytes"):
        admit_inputs(args, tmp_path / "work2")


class ReachedImportance(Exception):
    """Raised by the stubbed `sealed_importance`, after every input is admitted and selected."""


def write_step1(directory, keep):
    directory.mkdir()
    native = b"[" + b", ".join([b"[]"] * 40) + b"]\n"
    (directory / "native.json").write_bytes(native)
    (directory / "keep.json").write_text(
        json.dumps({"kept_experts": {str(i): ids for i, ids in enumerate(keep)}})
    )
    freeze = dict(
        ordered_keep=keep, native_sha256=hashlib.sha256(native).hexdigest(), hot_mirror_min_bytes=0
    )
    (directory / "freeze.json").write_text(json.dumps(freeze, sort_keys=True))
    return directory


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


DERIVE_CORE = [list(range(192)) for _ in range(40)]
DERIVE_KEEP = [ids if layer != 10 else [*ids, 200] for layer, ids in enumerate(DERIVE_CORE)]
DERIVE_MAP = {"10:0": "native", "10:200": "dropped"}


def stale_base(tmp_path):
    """Return (freeze bytes, overlay bytes) of a base whose inventory fields are stale."""
    base = write_step1(tmp_path / "base", DERIVE_KEEP)
    frozen = json.loads((base / "freeze.json").read_bytes())
    stale = dict(
        durable_bytes=1, native_bytes=2, wide_layers=3, native_core=[], protection={"x": 1}
    )
    (base / "freeze.json").write_text(json.dumps(frozen | stale, sort_keys=True))
    return (base / "freeze.json").read_bytes(), (base / "native.json").read_bytes()


def test_derived_freeze_recomputes_the_routed_inventory(tmp_path):
    """A derived freeze charges each record at its new encoding; the base's fields are stale."""
    from tools.convert.deepseek_v4_1_flash.profiles import freeze_inventory
    from tools.convert.deepseek_v4_1_flash.swap_1214_delta import derive_freeze

    freeze_raw, native_raw = stale_base(tmp_path)
    sealed = hashlib.sha256(freeze_raw).hexdigest()
    files = derive_freeze(freeze_raw, sealed, native_raw, DERIVE_CORE, DERIVE_MAP)
    derived = json.loads(files["freeze.json"])
    # Layer 10 stores IQ2_XXS gate/up and down: 9,123,840 B per record; source MXFP4 18,800,640 B.
    before = freeze_inventory(DERIVE_CORE, DERIVE_KEEP, [[] for _ in range(40)])["durable_bytes"]
    assert derived["durable_bytes"] == before - 2 * 9_123_840 + 18_800_640
    assert derived["native_bytes"] == 18_800_640 and derived["wide_layers"] == 0
    assert derived["native_core"][10] == [0] and derived["ordered_keep"][10] == DERIVE_CORE[10]
    assert derived["protection"] == {"x": 1}
    assert derived["target_map"] == DERIVE_MAP
    assert derived["base_freeze_sha256"] == sealed
    assert derived["native_sha256"] == hashlib.sha256(files["native.json"]).hexdigest()


def test_derivation_refuses_a_base_other_than_the_sealed_one(tmp_path):
    """A stale overlay, or a freeze other than the sealed one, cannot reach the derivation."""
    from tools.convert.deepseek_v4_1_flash.swap_1214_delta import derive_freeze

    freeze_raw, native_raw = stale_base(tmp_path)
    sealed = hashlib.sha256(freeze_raw).hexdigest()
    # The review's case: an extra native 0:0 in the overlay beside the unchanged sealed freeze.
    stale = json.loads(native_raw)
    stale[0] = [0]
    with pytest.raises(ValueError, match="overlay is not the one its freeze binds"):
        derive_freeze(freeze_raw, sealed, json.dumps(stale).encode(), DERIVE_CORE, DERIVE_MAP)
    with pytest.raises(ValueError, match="not the one its pack seal binds"):
        derive_freeze(freeze_raw, "0" * 64, native_raw, DERIVE_CORE, DERIVE_MAP)


def test_a_sealed_swap_replays_a_derived_recipient_against_its_admitted_base(tmp_path):
    """Only the exact derivation of the admitted base passes; a recipient without a map is a
    step 1 fit freeze and is not replayed."""
    from tools.convert.deepseek_v4_1_flash.swap_1214_delta import check_lineage, derive_freeze

    freeze_raw, native_raw = stale_base(tmp_path)
    sealed = hashlib.sha256(freeze_raw).hexdigest()
    files = derive_freeze(freeze_raw, sealed, native_raw, DERIVE_CORE, DERIVE_MAP)
    check_lineage(files, freeze_raw, sealed, native_raw, DERIVE_CORE)
    fit = {"freeze.json": b'{"ordered_keep": []}', "native.json": b"", "keep.json": b""}
    check_lineage(fit, freeze_raw, sealed, native_raw, DERIVE_CORE)
    frozen = json.loads(files["freeze.json"])
    for changed in (
        dict(hot_mirror_min_bytes=1),
        dict(base_freeze_sha256="0" * 64),
        dict(
            ordered_keep=[
                *frozen["ordered_keep"][:10],
                DERIVE_KEEP[10],
                *frozen["ordered_keep"][11:],
            ]
        ),
    ):
        forged = files | {"freeze.json": json.dumps(frozen | changed, sort_keys=True).encode()}
        with pytest.raises(ValueError, match="not its target map applied to the admitted base"):
            check_lineage(forged, freeze_raw, sealed, native_raw, DERIVE_CORE)
    # Part of the lineage cannot switch the replay off, whichever field is removed.
    for field in ("target_map", "base_freeze_sha256"):
        partial = {k: v for k, v in frozen.items() if k != field}
        forged = files | {"freeze.json": json.dumps(partial, sort_keys=True).encode()}
        with pytest.raises(ValueError, match="partial derive lineage"):
            check_lineage(forged, freeze_raw, sealed, native_raw, DERIVE_CORE)
    # The same recipient against another base: the base's own overlay gains 0:0.
    other = json.loads(native_raw)
    other[0] = [0]
    other_raw = json.dumps(other).encode()
    other_freeze = json.dumps(
        json.loads(freeze_raw) | {"native_sha256": hashlib.sha256(other_raw).hexdigest()}
    ).encode()
    with pytest.raises(ValueError, match="not its target map applied to the admitted base"):
        check_lineage(
            files, other_freeze, hashlib.sha256(other_freeze).hexdigest(), other_raw, DERIVE_CORE
        )


def test_derived_freeze_files_appear_together_or_not_at_all(tmp_path):
    """An existing name refuses the whole set and leaves no file of it behind."""
    from tools.convert.deepseek_v4_1_flash.swap_1214_delta import derive_freeze, write_freeze

    freeze_raw, native_raw = stale_base(tmp_path)
    sealed = hashlib.sha256(freeze_raw).hexdigest()
    files = derive_freeze(freeze_raw, sealed, native_raw, DERIVE_CORE, DERIVE_MAP)
    taken = tmp_path / "taken"
    taken.mkdir()
    (taken / "freeze.json").write_bytes(b"other")
    with pytest.raises(FileExistsError):
        write_freeze(files, taken)
    assert sorted(p.name for p in taken.iterdir()) == ["freeze.json"]
    assert (taken / "freeze.json").read_bytes() == b"other"
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    write_freeze(files, fresh)
    assert {p.name: p.read_bytes() for p in fresh.iterdir()} == files


@pytest.mark.parametrize("mode", ["target-map", "adoption", "prove-layer"])
def test_cli_admits_and_selects_inputs_before_reading_importance(tmp_path, monkeypatch, mode):
    """Run the converter's real argument path up to its first heavy read on a tiny fixture."""
    import sys
    from contextlib import nullcontext

    from tools.convert.deepseek_v4_1_flash import swap_1214_delta as swap

    core = [list(range(192)) for _ in range(40)]
    base_keep = [[*ids, 200] for ids in core]
    base = write_step1(tmp_path / "base-step1", base_keep)
    collection = tmp_path / "collection"
    (collection / "worker").mkdir(parents=True)
    (collection / "worker/imatrix-llama-collector.gguf").write_bytes(b"imatrix")
    seal_raw = json.dumps(
        dict(
            status="PASS",
            supervised=True,
            freeze_sha256=sha(base / "freeze.json"),
            embedding=dict(format="BF16", bytes=8, sha256="e" * 64),
            importance=dict(kind="sealed", imatrix_sha256=hashlib.sha256(b"imatrix").hexdigest()),
            artifact=ARTIFACT,
        )
    ).encode()
    (tmp_path / "seal.json").write_bytes(seal_raw)
    (tmp_path / "digest.json").write_bytes(digest(seal_raw))
    for name in ("manifest.json", "audit.json", "source-copy.json"):
        (tmp_path / name).write_bytes(b"{}")
    out = tmp_path / "out"
    out.mkdir()
    argv = [
        "swap_1214_delta",
        *("--cal1-base", str(tmp_path / "cal1.ninfer"), "--source", str(tmp_path / "source")),
        *("--out", str(out / "swapped.ninfer"), "--collection", str(collection)),
        *("--manifest", str(tmp_path / "manifest.json")),
        *("--audit-receipt", str(tmp_path / "audit.json")),
        *("--collection-freeze", str(base / "freeze.json")),
        *("--collection-native-keep", str(base / "native.json")),
        *("--base-step1", str(base), "--base-seal", str(tmp_path / "seal.json")),
        *("--base-digest", str(tmp_path / "digest.json")),
        *("--base-seal-sha256", hashlib.sha256(seal_raw).hexdigest()),
        *("--base-digest-sha256", hashlib.sha256(digest(seal_raw)).hexdigest()),
        *("--payload-source-receipt", str(tmp_path / "source-copy.json")),
    ]
    freeze_dir = tmp_path / "freeze"
    if mode == "target-map":
        (tmp_path / "map.json").write_text(json.dumps({"0:201": "native", "1:200": "dropped"}))
        argv += ["--target-map", str(tmp_path / "map.json"), "--unsealed-experiment"]
    else:
        write_step1(freeze_dir, [[*ids, 200, 210] for ids in core])
        record = dict(
            freeze_sha256=sha(base / "freeze.json"),
            native_sha256=sha(base / "native.json"),
            imatrix_sha256=hashlib.sha256(b"imatrix").hexdigest(),
            recipient_freeze_sha256=sha(freeze_dir / "freeze.json"),
        )
        (tmp_path / "collection.json").write_text(json.dumps(record))
        argv += ["--adopted-collection", str(tmp_path / "collection.json")]
    argv += ["--freeze-dir", str(freeze_dir)]
    if mode == "prove-layer":
        argv += ["--prove-layer", "0", "--prove-stride", "2"]
    else:
        argv += ["--base", str(tmp_path / "base.ninfer"), "--receipt", str(out / "receipt.json")]

    seen = {}

    def reached(args, keep, profile, work):
        frozen = json.loads(args.freeze.read_bytes())
        record = json.loads(args.adopted_collection.read_bytes())
        seen.update(
            keep=keep,
            snapshot=args.freeze.is_relative_to(work / "inputs"),
            recipient=record["recipient_freeze_sha256"] == sha(args.freeze),
            canonical=(args.manifest, args.audit_receipt),
            floor=args.hot_mirror_min_bytes == frozen["hot_mirror_min_bytes"],
        )
        raise ReachedImportance

    monkeypatch.setattr(swap, "sealed_importance", reached)
    monkeypatch.setattr(swap.Artifact, "open", lambda _: nullcontext())
    monkeypatch.setattr(swap, "core_keep", lambda _: core)
    monkeypatch.setattr(swap, "base_specs", lambda _: [])
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ReachedImportance):
        swap.main()
    assert seen["snapshot"] and seen["recipient"] and seen["floor"]
    assert seen["canonical"] == (tmp_path / "manifest.json", tmp_path / "audit.json")
    if mode == "target-map":
        assert seen["keep"][0] == [*core[0], 200, 201]
        assert seen["keep"][1] == core[1]
        # The derived freeze and record stay private until the output is published.
        assert not freeze_dir.exists()
    else:
        assert seen["keep"][0] == [*core[0], 200, 210]


def tiny_specs(layer, profile, width, native_count=0, native_extras=0):
    """Stand-in for `profile_specs` with 16-byte records and the same per-layer object order."""
    from tools.artifact.container import TensorSpec
    from tools.convert.deepseek_v4_1_flash.profiles import CONTIGUOUS

    def spec(name, shape):
        return TensorSpec(f"L{layer}/{name}", shape, "I32", CONTIGUOUS)

    extra = width - 192
    iq = extra - native_extras
    return [
        *([spec("extra/ids", (extra,))] if extra else []),
        spec("router/rows", (width, 3)),
        spec("router/gate", (4,)),
        spec("router/bias", (4,)),
        *([spec("iq/gate_up", (iq, 4)), spec("iq/down", (iq, 4))] if iq else []),
        *(
            [
                spec("native/ids", (native_count,)),
                spec("native/gate_up", (native_count, 4)),
                spec("native/down", (native_count, 4)),
            ]
            if native_count
            else []
        ),
    ]


def record_bytes(layer, expert, part):
    return hashlib.sha256(f"{layer}:{expert}/{part}".encode()).digest()[:16]


@pytest.mark.parametrize("mutate", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
def test_swap_accepts_a_relocated_base_but_rejects_changed_content(
    tmp_path, monkeypatch, mutate, legacy
):
    """Run a target-map swap through publication on a tiny base; a changed base is refused.

    Stubs replace only the heavy or checkpoint-bound parts: cal1 geometry, router and native
    payload construction, importance and the source reader. Admission, base streaming and its
    digest, slice copying, writing, publication, the reread and the receipt are the real ones.
    """
    import sys
    from types import SimpleNamespace

    from tools.artifact.container import Artifact, ArtifactIdentity, TensorSpec, write_artifact
    from tools.artifact.geometry import encoded_size
    from tools.convert.deepseek_v4_1_flash import swap_1214_delta as swap
    from tools.convert.deepseek_v4_1_flash.profiles import (
        CONTIGUOUS,
        DECOMP_MIRROR_FLOOR,
        read_native_keep,
    )

    embedding = TensorSpec(swap.EMBEDDING_NAME, (2, 2), "BF16", CONTIGUOUS)
    core = [list(range(192)) for _ in range(40)]
    base_keep = [[*ids, 200] for ids in core]
    step1 = write_step1(tmp_path / "base-step1", base_keep)
    entries = [
        (embedding, b"embedded"),
        (TensorSpec(DECOMP_MIRROR_FLOOR, (2,), "I32", CONTIGUOUS), bytes(8)),
    ]
    for layer, ids in enumerate(base_keep):
        for spec in tiny_specs(layer, None, len(ids)):
            part = spec.name.rsplit("/", 1)[1]
            if spec.name.endswith("extra/ids"):
                payload = (200).to_bytes(4, "little")
            elif "/iq/" in spec.name:
                payload = record_bytes(layer, 200, part)
            else:
                payload = bytes(encoded_size(spec.layout, spec.format, spec.shape))
            entries.append((spec, payload))
    base = tmp_path / "base.ninfer"
    write_artifact(base, ArtifactIdentity("deepseek-v4.1-flash", "gsq-rco-coder"), entries)
    write_artifact(
        tmp_path / "cal1.ninfer", ArtifactIdentity("cal1", "cal1"), [(embedding, bytes(8))]
    )
    collection = tmp_path / "collection"
    (collection / "worker").mkdir(parents=True)
    (collection / "worker/imatrix-llama-collector.gguf").write_bytes(b"imatrix")
    stat = os.stat(base)
    original = [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    content = dict(size=stat.st_size, sha256=sha(base))
    artifact = original if legacy else dict(content, snapshot=original)
    relocated = tmp_path / "relocated.ninfer"
    relocated.write_bytes(base.read_bytes())
    assert relocated.stat().st_ino != stat.st_ino
    base.unlink()
    base = relocated
    seal_raw = json.dumps(
        dict(
            status="PASS",
            supervised=True,
            freeze_sha256=sha(step1 / "freeze.json"),
            embedding=dict(format="BF16", bytes=8, sha256=hashlib.sha256(b"embedded").hexdigest()),
            importance=dict(kind="sealed", imatrix_sha256=hashlib.sha256(b"imatrix").hexdigest()),
            artifact=artifact,
        )
    ).encode()
    digest_raw = json.dumps(
        dict(
            verdict_sha256=hashlib.sha256(seal_raw).hexdigest(),
            **(dict(artifact=original, sha256=content["sha256"]) if legacy else content),
        )
    ).encode()
    (tmp_path / "seal.json").write_bytes(seal_raw)
    (tmp_path / "digest.json").write_bytes(digest_raw)
    (tmp_path / "source-copy.json").write_bytes(b"{}")
    (tmp_path / "map.json").write_text(json.dumps({"0:201": "native", "1:200": "dropped"}))
    out = tmp_path / "out"
    out.mkdir()
    published, receipt_path = out / "swapped.ninfer", out / "swap-receipt.json"

    def importance(args, keep, profile, work):
        (work / "sealed-imatrix.gguf").write_bytes(b"imatrix")
        if mutate:
            # The base changes after admission; the swap must refuse it and publish nothing.
            with Artifact.open(base) as packed:
                offset = packed.payload_offset + packed.find(swap.EMBEDDING_NAME).offset
            with base.open("r+b") as stream:
                stream.seek(offset)
                stream.write(b"X")
        return None, keep, None, read_native_keep(args.native_keep)

    def routers(writer, native, base, layer, ids, rows, specs):
        for spec in specs[:3]:
            writer.write(spec.name, bytes(encoded_size(spec.layout, spec.format, spec.shape)))

    def natives(native, layer, ids):
        return tuple([record_bytes(layer, e, part) for e in ids] for part in ("gate_up", "down"))

    monkeypatch.setattr(swap, "BF16_EMBEDDING", embedding)
    monkeypatch.setattr(swap, "base_specs", lambda _: [embedding])
    monkeypatch.setattr(swap, "core_keep", lambda _: core)
    monkeypatch.setattr(swap, "profile_specs", tiny_specs)
    monkeypatch.setattr(swap, "validate_profile_directory", lambda _: None)
    monkeypatch.setattr(swap, "check_decomp_selection", lambda *_: None)
    monkeypatch.setattr(swap, "sealed_importance", importance)
    monkeypatch.setattr(swap, "write_routers", routers)
    monkeypatch.setattr(swap, "native_payloads", natives)
    monkeypatch.setattr(swap, "payload_source", lambda *_: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "swap_1214_delta",
            *("--cal1-base", str(tmp_path / "cal1.ninfer"), "--source", str(tmp_path / "source")),
            *("--out", str(published), "--collection", str(collection)),
            *("--manifest", str(tmp_path / "manifest.json")),
            *("--audit-receipt", str(tmp_path / "audit.json")),
            *("--collection-freeze", str(step1 / "freeze.json")),
            *("--collection-native-keep", str(step1 / "native.json")),
            *("--base-step1", str(step1), "--base-seal", str(tmp_path / "seal.json")),
            *("--base-digest", str(tmp_path / "digest.json")),
            *("--base-seal-sha256", hashlib.sha256(seal_raw).hexdigest()),
            *("--base-digest-sha256", hashlib.sha256(digest_raw).hexdigest()),
            *("--payload-source-receipt", str(tmp_path / "source-copy.json")),
            *("--target-map", str(tmp_path / "map.json"), "--unsealed-experiment"),
            *("--freeze-dir", str(tmp_path / "freeze"), "--base", str(base)),
            *("--receipt", str(receipt_path)),
        ],
    )
    if mutate:
        with pytest.raises(ValueError, match="streamed base differs from the SHA-256"):
            swap.main()
        assert sorted(p.name for p in out.iterdir()) == []
        assert not (tmp_path / "freeze").exists()
        return
    swap.main()
    assert sorted(p.name for p in (tmp_path / "freeze").iterdir()) == [
        "freeze.json",
        "keep.json",
        "native.json",
        "swap-collection.json",
    ]
    receipt = json.loads(receipt_path.read_bytes())
    info = os.stat(published)
    assert receipt["output_identity"] == [
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    ]
    assert receipt["base_sha256"] == sha(base)
    assert [(r["layer"], r["expert"], r["old"], r["new"]) for r in receipt["changed_records"]] == [
        (0, 201, "dropped", "native"),
        (1, 200, "iq", "dropped"),
    ]
    assert sorted(p.name for p in out.iterdir()) == ["swap-receipt.json", "swapped.ninfer"]
    with Artifact.open(published) as artifact:
        names = [obj.name for obj in artifact.objects]
        assert sorted(names) == list(receipt["object_sha256"])
        # Layer 2's IQ record is copied from the base; layer 0's native record is fresh.
        assert bytes(artifact.payload("L2/iq/gate_up")) == record_bytes(2, 200, "gate_up")
        assert bytes(artifact.payload("L0/native/down")) == record_bytes(0, 201, "down")
        assert "L1/iq/gate_up" not in names
