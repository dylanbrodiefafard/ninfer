"""CPU provenance regressions and an opt-in, bounded real-record clean-pack proof."""

import hashlib
import json
import os
import selectors
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import gguf
import mixcodec_encode as enc
import pytest
from mixcodec_clean_reference import Checkpoint, clean_iq, clean_plane
from mixcodec_inputs import SealedW0, binding
from mixcodec_pack import approval_digest, pack
from mixcodec_qual import file_identity
from mixcodec_source import AuditedSource, snapshot_source

from tools.artifact.container import Artifact, ArtifactIdentity, ArtifactWriter, TensorSpec
from tools.convert.deepseek_v4_1_flash import mixed_decomp as mix
from tools.convert.deepseek_v4_1_flash import profiles as p


def test_same_support_wrong_collector_order():
    with pytest.raises(ValueError, match="collector row order"):
        enc.collection_order({"ordered_keep": [[11, 7]]}, {"kept_experts": [[7, 11]]})


def test_replaced_checkpoint_shard_is_refused_even_with_same_size_and_mtime(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    name = "model.safetensors"
    index = root / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"test": name}}))
    header = b'{"test":{"dtype":"I8","shape":[1],"data_offsets":[0,1]}}'
    payload = struct.pack("<Q", len(header)) + header
    shard = root / name
    shard.write_bytes(payload + b"a")
    before = shard.stat()
    digest = hashlib.sha256(index.read_bytes()).hexdigest()
    audit = {
        "invocation": {"source": str(root)},
        "checkpoint": {index.name: digest},
        "bindings": {str(index): digest, str(shard): file_identity(before)},
    }
    private = tmp_path / "metadata"
    shards, _ = snapshot_source(audit, root, private)
    source = AuditedSource(root, private, shards)
    assert source.raw("test").tobytes() == b"a"
    replacement = tmp_path / "replacement"
    replacement.write_bytes(payload + b"b")
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    replacement.replace(shard)
    assert source.raw("test").tobytes() == b"a"  # The mapped tensor did not reopen the path.
    with pytest.raises(ValueError, match="opened shard differs"):
        AuditedSource(root, private, shards).raw("test")
    with pytest.raises(ValueError, match="checkpoint incarnation"):
        snapshot_source(audit, root, tmp_path / "other-metadata")


@pytest.fixture
def sealed_encoder(tmp_path, monkeypatch):
    root = tmp_path / "w0"
    step0, step1, step2 = (root / f"step{i}" for i in range(3))
    root.mkdir()
    for path in (step0, step1, step2):
        path.mkdir()
    donor = step2 / "superset.ninfer"
    identity = ArtifactIdentity("fixture", "w0")
    spec = TensorSpec("donor", (1,), "I32", "contiguous-le-v1")
    write_pack(donor, identity, {spec: words([1])})
    artifact = file_identity(donor.stat())
    protected = enc.json_bytes(
        {"kept_experts": {str(layer): [1] if layer == 0 else [] for layer in range(40)}}
    )
    (step1 / "protected.json").write_bytes(protected)
    screen = enc.json_bytes({"ablation": {"inputs": {"PROTECTED.json": enc.digest(protected)}}})
    (step0 / "screen.json").write_bytes(screen)
    freeze = enc.json_bytes({"durable_bytes": 1 << 30, "screen_sha256": enc.digest(screen)})
    (step1 / "freeze.json").write_bytes(freeze)
    collection = {"imatrix_sha256": "fixture"}
    swap = enc.json_bytes(
        {"inputs": {"freeze/freeze.json": enc.digest(freeze)}, "collection": collection}
    )
    (step2 / "swap-receipt.json").write_bytes(swap)
    verdict = enc.json_bytes(
        {
            "artifact": artifact,
            "status": "PASS",
            "supervised": True,
            "swap": {"receipt_sha256": enc.digest(swap)},
            "freeze_sha256": enc.digest(freeze),
            "importance": collection,
        }
    )
    (step2 / "verdict").write_bytes(verdict)
    donor_sha = enc.sha(donor)
    pack_digest = enc.json_bytes(
        {"sha256": donor_sha, "artifact": artifact, "verdict_sha256": enc.digest(verdict)}
    )
    (step2 / "pack-digest.json").write_bytes(pack_digest)
    monkeypatch.setattr("mixcodec_inputs.W0_SHA", donor_sha)
    monkeypatch.setattr("mixcodec_inputs.W0_PACK_DIGEST_SHA", enc.digest(pack_digest))
    pairs = tmp_path / "pairs.json"
    pairs.write_text('{"0:1":"dropped", "0:2":{"gate_up":"iq1_m","down":"iq2_xxs"}}')
    return SimpleNamespace(
        w0=root, pair_map=pairs, out=tmp_path / "publish" / "bundle", identity=identity, spec=spec
    )


def test_protected_drop_cannot_be_enabled_by_editing_only_the_sidecar(sealed_encoder, monkeypatch):
    args = sealed_encoder
    monkeypatch.setattr(p, "core_keep", lambda _: [[2]])
    old = {source: mix.FileRecord(p.default_pair(0), "", 0) for source in (1, 2)}
    monkeypatch.setattr(mix, "_w0_records", lambda *_: ([1, 2], old))
    monkeypatch.setattr(enc, "populate", lambda *_: pytest.fail("encoded a protected drop"))

    with pytest.raises(ValueError, match="cannot drop source 1"):
        enc.encode(args)
    sidecar = args.w0 / "step1/protected.json"
    edited = json.loads(sidecar.read_bytes())
    edited["kept_experts"]["0"].remove(1)
    sidecar.write_bytes(enc.json_bytes(edited))
    # The W0 artifact, seal, freeze and selection are unchanged.
    with pytest.raises(ValueError, match=r"protected\.json: audited digest mismatch"):
        enc.encode(args)
    assert not args.out.exists()


def test_replaced_w0_cannot_supply_selection_or_bytes(sealed_encoder, monkeypatch, tmp_path):
    args = sealed_encoder
    donor = args.w0 / "step2/superset.ninfer"
    replacement = tmp_path / "replacement"
    write_pack(replacement, args.identity, {args.spec: words([2])})
    before = donor.stat()
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))

    def bind_then_replace(root):
        sealed = binding(root)
        replacement.replace(donor)
        return sealed

    monkeypatch.setattr(enc, "binding", bind_then_replace)
    monkeypatch.setattr(enc, "requests", lambda *_: pytest.fail("used unsealed W0"))
    with pytest.raises(ValueError, match="opened W0 differs from the sealed 03n artifact"):
        enc.encode(args)
    assert not args.out.exists()


def test_create_only_bundle_publication(sealed_encoder, monkeypatch):
    args = sealed_encoder
    monkeypatch.setattr(enc, "requests", lambda *_: ([], {}, []))

    def populate(_, stage, w0, audit, pair_map, *_jobs):
        assert object_bytes(w0, args.spec.name) == words([1])
        assert not args.out.exists()
        plane = enc.store(stage, "planes/first.bin", b"sample")
        if outcome == "error":
            raise ValueError("injected batch failure")
        if outcome == "collision":
            args.out.mkdir()  # A concurrent publisher may claim the name after the initial check.
        return {"planes": {"first": plane}, "pair_map": pair_map, "w0_sha256": audit["w0_sha256"]}

    monkeypatch.setattr(enc, "populate", populate)
    outcome = "error"
    with pytest.raises(ValueError, match="injected batch failure"):
        enc.encode(args)
    assert not list(args.out.parent.iterdir())
    outcome = "collision"
    with pytest.raises(FileExistsError):
        enc.encode(args)
    assert list(args.out.parent.iterdir()) == [args.out]
    assert not list(args.out.iterdir())
    args.out.rmdir()
    outcome = "success"
    enc.encode(args)
    assert list(args.out.parent.iterdir()) == [args.out]
    approval = enc.load(args.out / "approval.json")
    first = approval["planes"]["first"]
    assert (args.out / first["path"]).read_bytes() == b"sample"
    assert first["sha256"] == enc.digest(b"sample")
    assert (args.out / approval["pair_map"]["path"]).read_bytes() == args.pair_map.read_bytes()


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_signal_during_bundle_build(sealed_encoder, signum):
    args = sealed_encoder
    script = """
import sys
import time
from pathlib import Path

import mixcodec_encode as enc
import mixcodec_inputs

root = Path(sys.argv[1])
mixcodec_inputs.W0_SHA = enc.sha(root / "step2/superset.ninfer")
mixcodec_inputs.W0_PACK_DIGEST_SHA = enc.sha(root / "step2/pack-digest.json")
enc.requests = lambda *_: ([], {}, [])

def populate(_, stage, *_jobs):
    enc.store(stage, "planes/first.bin", b"sample")
    print("ready", flush=True)
    # Not signal.pause(): a signal delivered just before the call would leave it waiting.
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        time.sleep(0.01)
    raise AssertionError("expected a termination signal")

enc.populate = populate
sys.argv = ["mixcodec_encode", "--w0", str(root), "--pair-map", sys.argv[2],
            "--out", sys.argv[3], "--collection", ".", "--collection-step1", ".", "--code", "."]
enc.main()
"""
    env = os.environ | {
        "PYTHONPATH": os.pathsep.join([str(Path(__file__).resolve().parent), *sys.path]),
    }
    with subprocess.Popen(
        ["chrt", "--idle", "0", sys.executable, "-c", script, args.w0, args.pair_map, args.out],
        env=env,
        stdout=subprocess.PIPE,
        text=True,
    ) as child:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(child.stdout, selectors.EVENT_READ)
                assert selector.select(timeout=60), "encoder never reached its first staged plane"
                assert child.stdout.readline() == "ready\n"
            assert not args.out.exists()
            (stage,) = args.out.parent.iterdir()
            assert (stage / "planes/first.bin").read_bytes() == b"sample"
            child.send_signal(signum)
            assert child.wait(timeout=30) == 128 + signum
        finally:
            if child.poll() is None:
                child.kill()
    assert not list(args.out.parent.iterdir())


CORE = (0, 2, 4)
LAYER = "text/layers/0/"
CORE_PLANES = LAYER + "routed_experts/"
DEFAULT = ("iq1_m", "iq1_m")
NATIVE = ("mxfp4", "mxfp4")
CHANGES = {
    0: ("iq1_m", "iq2_xxs"),  # Reuse the inherited gate/up plane.
    2: "inherited",  # Undo the fixture's source-native core override.
    3: ("iq2_xs", "iq1_m"),  # Restore a source absent from the collector.
    4: ("iq2_xxs", "iq1_m"),
    6: NATIVE,
    7: "dropped",
}


def words(values):
    return b"".join(struct.pack("<i", v) for v in values)


def object_bytes(artifact, name):
    with artifact.payload(name) as payload:
        return bytes(payload)


def routing(profile, extras, gather):
    route = LAYER + f"router/{profile}/"
    extra_dir = CORE_PLANES + ("decomp_extra/" if profile == "decomp" else "extra/")
    slots = {src: j for j, src in enumerate((*CORE, *extras))}
    sources = sorted(slots)
    return {
        TensorSpec(extra_dir + "source_ids", (len(extras),), "I32", "contiguous-le-v1"): words(
            extras
        ),
        TensorSpec(route + "rows", (len(sources), 3), "I32", "contiguous-le-v1"): words(
            i for row, src in enumerate(sources) for i in (src, slots[src], row)
        ),
        TensorSpec(route + "gate", (224, 5120), "BF16", "contiguous-le-v1"): gather(
            sources, "gate"
        ).ljust(224 * 10240, b"\0"),
        TensorSpec(route + "bias", (224,), "FP32", "contiguous-le-v1"): gather(
            sources, "bias"
        ).ljust(224 * 4, b"\0"),
    }


def add_planes(objects, prefix, pair, records):
    for projection, (part, codec, shape) in enumerate(
        zip(("gate_up", "down"), pair, ((4608, 5120), (5120, 2304)), strict=True)
    ):
        fmt = "MXFP4_E2M1" if codec == "mxfp4" else "GGML_" + codec.upper()
        objects[TensorSpec(prefix + part, (len(records), *shape), fmt, "iq-lane-tiles-v1")] = (
            b"".join(r[projection] for r in records)
        )


def write_pack(path, identity, objects):
    with ArtifactWriter(path, identity, objects) as writer:
        for spec, payload in objects.items():
            writer.write(spec.name, payload)


def slice_planes(artifact, prefix, pair, slot):
    # Read legacy record slices without the splice resolver or plane reader.
    result = []
    for part, codec, rows in zip(("gate_up", "down"), pair, (4608, 2304), strict=True):
        size = rows * 20 * {"iq1_m": 56, "mxfp4": 136}[codec]
        with artifact.payload(prefix + part) as data:
            result.append(bytes(data[slot * size : (slot + 1) * size]))
    return tuple(result)


def native_record(source, expert):
    return (
        clean_plane("mxfp4", source.native(0, expert, "gate"), source.native(0, expert, "up")),
        clean_plane("mxfp4", source.native(0, expert, "down")),
    )


def bounded_donors(real, source, sample, code_path):
    ids = object_bytes(real, p.CORE_IDS)
    full_core = struct.unpack_from("<192i", ids)
    inherited = {
        src: slice_planes(real, CORE_PLANES, DEFAULT, full_core.index(src)) for src in CORE
    }
    unchanged_names = (
        "text/output_norm",
        "dspark/stages/0/hc_attention/scale",
        p.DECOMP_MIRROR_FLOOR,
    )
    preserved = {
        p.object_spec(real.find(name)): object_bytes(real, name) for name in unchanged_names
    }
    for part, width, typ, shape in (("gate", 10240, "BF16", (3, 5120)), ("bias", 4, "FP32", (3,))):
        name = LAYER + "router/" + part
        with real.payload(name) as data:
            picked = [full_core.index(src) for src in CORE]
            preserved[TensorSpec(name, shape, typ, "contiguous-le-v1")] = b"".join(
                data[j * width : (j + 1) * width] for j in picked
            )
    add_planes(preserved, CORE_PLANES, DEFAULT, list(inherited.values()))
    extra_dir = CORE_PLANES + "decomp_extra/"
    old_native = object_bytes(real, extra_dir + "native/source_ids")
    native_ids = [v for (v,) in struct.iter_unpack("<i", old_native)]
    old_extras = object_bytes(real, extra_dir + "source_ids")
    iq_ids = [v for (v,) in struct.iter_unpack("<i", old_extras) if v not in native_ids]
    extra = slice_planes(real, extra_dir, DEFAULT, iq_ids.index(7))
    active = [
        src
        for (src, _, _) in struct.iter_unpack(
            "<iii", object_bytes(real, LAYER + "router/decomp/rows")
        )
    ]

    def gather(ordered, part):
        width = 10240 if part == "gate" else 4
        with real.payload(LAYER + "router/decomp/" + part) as data:
            return b"".join(
                data[active.index(src) * width : (active.index(src) + 1) * width] for src in ordered
            )

    code = routing("code", [7], gather)
    add_planes(code, CORE_PLANES + "extra/", DEFAULT, [extra])
    write_pack(code_path, real.identity, code_inventory(preserved, code))
    baseline = preserved | routing("decomp", [1, 7], gather)
    add_planes(baseline, extra_dir, DEFAULT, [extra])
    baseline[TensorSpec(extra_dir + "native/source_ids", (2,), "I32", "contiguous-le-v1")] = words(
        [1, 2]
    )
    add_planes(
        baseline,
        extra_dir + "native/",
        NATIVE,
        [
            slice_planes(real, extra_dir + "native/", NATIVE, native_ids.index(1)),
            native_record(source, 2),
        ],
    )
    write_pack(sample, real.identity, baseline)
    return inherited, preserved, code


def code_inventory(preserved, code):
    return {
        spec: payload for spec, payload in preserved.items() if spec.name != p.DECOMP_MIRROR_FLOOR
    } | code


def clean_pack(args, inputs, source, inherited, preserved, code, work, identity):
    reader = gguf.GGUFReader(inputs.imatrix)
    groups = {NATIVE: [(1, native_record(source, 1)), (6, native_record(source, 6))]}
    for expert in (0, 3, 4):
        pair = CHANGES[expert]
        scratch = work / f"clean-{expert}"
        scratch.mkdir()
        blocks = clean_iq(source, reader, inputs.keep[0], args.quantizer, scratch, 0, expert, pair)
        gate = (
            inherited[expert][0]
            if expert == 0
            else clean_plane(pair[0], blocks["gate"], blocks["up"])
        )
        down = inherited[expert][1] if expert == 4 else clean_plane(pair[1], blocks["down"])
        groups[pair] = [(expert, (gate, down))]
    # Keep W0's inactive objects in donor order, then append the floor and sorted code overlay.
    floor = next(spec for spec in preserved if spec.name == p.DECOMP_MIRROR_FLOOR)
    objects = {spec: payload for spec, payload in preserved.items() if spec != floor}
    objects[floor] = preserved[floor]
    objects.update((spec, code[spec]) for spec in sorted(code, key=lambda spec: spec.name))
    objects[
        TensorSpec(
            "text/routed_experts/decomp_codec_inventory_version", (1,), "I32", "contiguous-le-v1"
        )
    ] = words([1])
    objects.update(routing("decomp", [1, 3, 6], lambda ids, part: source.router(0, ids, part)))
    # Gate codec is the major key, down codec the minor key; source-native comes after IQ.
    codec_rank = {c: i for i, c in enumerate(("iq1_m", "iq2_xxs", "iq2_xs", "mxfp4"))}
    for pair in sorted(groups, key=lambda pair: tuple(codec_rank[c] for c in pair)):
        group = groups[pair]
        prefix = CORE_PLANES + "decomp_extra/codec/" + "-".join(pair) + "/"
        objects[TensorSpec(prefix + "source_ids", (len(group),), "I32", "contiguous-le-v1")] = (
            words(src for src, _ in group)
        )
        add_planes(objects, prefix, pair, [record for _, record in group])
    path = work / "clean.ninfer"
    write_pack(path, identity, objects)
    return path


@pytest.mark.skipif("C4_W0" not in os.environ, reason="requires the local audited 1214 inputs")
def test_real_clean_pack_and_worker_scaling(tmp_path, monkeypatch):
    assert os.sched_getscheduler(0) == os.SCHED_IDLE
    args = SimpleNamespace(
        w0=Path(os.environ["C4_W0"]),
        collection=Path(os.environ["C4_COLLECTION"]),
        collection_step1=Path(os.environ["C4_DONOR_STEP1"]),
        quantizer=enc.LLAMA / "build-cpu/bin/llama-quantize",
        workers=1,
    )
    sealed_w0, _, freeze, audit = binding(args.w0)
    inputs = enc.collection_inputs(
        args, audit["w0_collection"], audit["w0_collection_seal_sha256"], tmp_path
    )
    source = Checkpoint(inputs.root)
    baseline = tmp_path / "sample.ninfer"
    args.code = tmp_path / "code.ninfer"
    with sealed_w0.open() as real:
        inherited, preserved, code = bounded_donors(real, source, baseline, args.code)
        identity = real.identity
    # Only the fixture's count/keep is reduced. Model dimensions, codecs and the production
    # splice, descriptor and profile-directory validation all run unmodified.
    monkeypatch.setattr(p, "EXPERTS", len(CORE))
    monkeypatch.setattr(p, "core_keep", lambda _: [list(CORE)])
    monkeypatch.setattr(p, "CODE_WIDTHS", (4,))
    monkeypatch.setattr(p, "CODE_KEEP", hashlib.sha256(words([*CORE, 7])).hexdigest())
    monkeypatch.setattr(enc, "collection_inputs", lambda *_: inputs)
    sample = SealedW0(baseline, tuple(file_identity(baseline.stat())))
    monkeypatch.setattr("mixcodec_pack.binding", lambda _: (sample, {(0, 1)}, freeze, audit.copy()))
    selections = {
        f"0:{expert}": "native"
        if choice == NATIVE
        else dict(zip(enc.PARTS, choice, strict=True))
        if isinstance(choice, tuple)
        else choice
        for expert, choice in CHANGES.items()
    }
    pair_data = enc.json_bytes(selections)
    pair_path = tmp_path / "pairs.json"
    pair_path.write_bytes(pair_data)
    changes = mix.read_pair_map(pair_path)
    with Artifact.open(baseline) as w0:
        jobs = enc.requests(w0, changes, {(0, 1)}, freeze["durable_bytes"])
        clean = clean_pack(args, inputs, source, inherited, preserved, code, tmp_path, identity)
        for workers in map(int, os.environ.get("C4_WORKERS", "1").split(",")):
            args.workers = workers
            output = tmp_path / f"bundle-{workers}"
            work = tmp_path / f"workers-{workers}"
            for directory in (output / "planes", output / "router", work):
                directory.mkdir(parents=True)
            pair_id = enc.store(output, "pairs.json", pair_data)
            start = time.monotonic()
            draft = enc.populate(args, output, w0, audit, pair_id, work, *jobs)
            print(
                f"C4 workers={workers}: staging {len(draft['planes'])} planes in {time.monotonic() - start:.3f} s",
                flush=True,
            )
            assert draft["low_support_iq"] == {"0:3:gate_up:iq2_xs": 0, "0:3:down:iq1_m": 0}
            review = {
                "approval_payload_sha256": approval_digest(draft),
                "approved_low_support_iq": draft["low_support_iq"],
            }
            draft["selection_review"] = enc.store(output, "review.json", enc.json_bytes(review))
            approval = output / "approval.json"
            approval.write_bytes(enc.json_bytes(draft))
            pack_dir = tmp_path / f"pack-{workers}"
            pack_dir.mkdir()
            code_path = pack_dir / "code.ninfer"
            pack_args = SimpleNamespace(
                w0=args.w0, output=pack_dir, kind="candidate", approval=approval
            )
            if workers == 1:
                # Change a copiable byte without changing the checkpoint, code keep or descriptors.
                spec = next(spec for spec in code if spec.name.endswith("/gate_up"))
                payload = code[spec]
                edited = code | {spec: bytes([payload[0] ^ 1]) + payload[1:]}
                write_pack(code_path, identity, code_inventory(preserved, edited))
                with pytest.raises(ValueError, match="code donor differs from approval"):
                    pack(pack_args)
                assert not (pack_dir / "candidate.ninfer").exists()
                code_path.unlink()
            os.link(args.code, code_path)
            pack(pack_args)
            with (
                Artifact.open(clean) as expected,
                Artifact.open(pack_dir / "candidate.ninfer") as got,
            ):
                assert expected.identity == got.identity
                assert expected.objects == got.objects
                for obj in expected.objects:
                    with expected.payload(obj.name) as ref, got.payload(obj.name) as actual:
                        assert ref == actual, obj.name
