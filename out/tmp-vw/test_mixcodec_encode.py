"""CPU provenance regressions and an opt-in, bounded real-record clean-pack proof."""

import hashlib
import json
import os
import struct
import time
from pathlib import Path
from types import SimpleNamespace

import gguf
import mixcodec_encode as enc
import pytest
from mixcodec_clean_reference import Checkpoint, clean_iq, clean_plane
from mixcodec_inputs import binding
from mixcodec_pack import ApprovedPlanes, approval_digest
from mixcodec_source import AuditedSource, snapshot_source

from tools.artifact.container import Artifact, ArtifactWriter, TensorSpec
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
        "bindings": {str(index): digest, str(shard): enc.file_identity(before)},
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


def bounded_w0(real, source, sample):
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

    preserved.update(routing("code", [7], gather))
    add_planes(preserved, CORE_PLANES + "extra/", DEFAULT, [extra])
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
    return inherited, preserved


def clean_pack(args, inputs, source, inherited, preserved, work, identity):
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
    objects = preserved | routing(
        "decomp", [1, 3, 6], lambda ids, part: source.router(0, ids, part)
    )
    objects[
        TensorSpec(
            "text/routed_experts/decomp_codec_inventory_version", (1,), "I32", "contiguous-le-v1"
        )
    ] = words([1])
    for pair, group in groups.items():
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
    w0_path, _, freeze, audit = binding(args.w0)
    inputs = enc.collection_inputs(args, audit["w0_collection"], tmp_path)
    source = Checkpoint(inputs.root)
    baseline = tmp_path / "sample.ninfer"
    with Artifact.open(w0_path) as real:
        inherited, preserved = bounded_w0(real, source, baseline)
        identity = real.identity
    # Only the fixture's count/keep is reduced. Model dimensions, codecs and the production
    # splice, descriptor and profile-directory validation all run unmodified.
    monkeypatch.setattr(p, "EXPERTS", len(CORE))
    monkeypatch.setattr(p, "core_keep", lambda _: [list(CORE)])
    monkeypatch.setattr(p, "CODE_WIDTHS", (4,))
    monkeypatch.setattr(p, "CODE_KEEP", hashlib.sha256(words([*CORE, 7])).hexdigest())
    monkeypatch.setattr(enc, "collection_inputs", lambda *_: inputs)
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
        jobs = enc.requests(w0, changes, set(), freeze["durable_bytes"])
        clean = clean_pack(args, inputs, source, inherited, preserved, tmp_path, identity)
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
            supplier = ApprovedPlanes(approval, audit)
            spliced = tmp_path / f"spliced-{workers}.ninfer"
            mix.assemble_mixed_decomp(
                w0,
                spliced,
                changes,
                protected=set(),
                ceiling_bytes=freeze["durable_bytes"],
                restore_router=supplier.router,
                supply_plane=supplier.plane,
                audited_inputs=audit,
            )
            supplier.complete()
            with Artifact.open(clean) as expected, Artifact.open(spliced) as got:
                assert expected.identity == got.identity
                assert {p.object_spec(obj) for obj in expected.objects} == {
                    p.object_spec(obj) for obj in got.objects
                }
                for obj in expected.objects:
                    with expected.payload(obj.name) as ref, got.payload(obj.name) as actual:
                        assert ref == actual, obj.name
