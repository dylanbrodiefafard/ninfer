"""Build a marked decomp pack with every codec pair family from planes that already exist.

The base is a sealed unmarked decomp pack with its IQ2_XS control: the llama.cpp IQ2_XS encoding of
every source MXFP4 record. Each such record then has up to five encodings of the same expert per
plane (MXFP4, IQ2_XS, MXB3 and VQ4B6 made from its MXFP4 words with equal importances and, for a cal1
core record, the inherited layer codec), so a mixed record stays a valid expert. The pack qualifies
loading, placement and numerics; it is not a quality candidate.

In LOW_BIT_LAYERS no IQ1_M or IQ2_XXS plane is left: VQ4B6 and some MXB3 planes, made from the decoded
old ones, replace them, as in a pack that uses VQ4B6 for its low-bit records.

Every VQ4B6 plane stores the same books in another order, so a kernel that reads the table of another
record computes wrong weights.

The encoded planes stay in the directory --planes, from which a later run takes them.

With --hollow the base's large objects become file holes except for the planes the map changes, so
the CPU load and placement check does not read or store the whole pack.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import gguf
import numpy as np

from tools.artifact import vq4b6
from tools.artifact.container import Artifact
from tools.artifact.ggml_layouts import encode_iq_lane_tiles_plane
from tools.artifact.numeric import decode_e2m1_word
from tools.convert.deepseek_v4_1_flash import mixed_decomp as mix
from tools.convert.deepseek_v4_1_flash import mxb3_encode, vq4_encode
from tools.convert.deepseek_v4_1_flash import profiles as p
from tools.convert.deepseek_v4_1_flash.inventory import HIDDEN, INTERMEDIATE
from tools.convert.deepseek_v4_1_flash.pack_1214_delta import iq_plane_payloads
from tools.reference.deepseek_v4_1_flash.ninfer_decode import PLANE_DECODERS

CONTROL = "iq2_xs"
SMALL_OBJECT_BYTES = 64 << 20
COPY_BYTES = 8 << 20
ENCODER_THREADS = 6
# Layer 27 has a small share of planes to encode: only its down planes are in IQ1_M.
LOW_BIT_LAYERS = (27,)
LOW_BIT_CODECS = ("iq1_m", "iq2_xxs")
E2M1 = np.array([decode_e2m1_word(word) for word in range(8)], np.float32)


def low_bit_replacements(records, default):
    """New pairs of a LOW_BIT_LAYERS layer's records in the layer codecs, in source ID order."""
    changes = {}
    for index, source in enumerate(s for s, r in sorted(records.items()) if r.pair == default):
        # MXB3 is larger, so only every fourth record gets it, in one plane.
        low = ("mxb3" if index % 4 == 0 else "vq4b6", "vq4b6")
        changes[source] = tuple(
            new if old in LOW_BIT_CODECS else old for old, new in zip(default, low, strict=True)
        )
    return changes


def choose(native, core, default, turn):
    """Cycle through the pair families of one layer's MXFP4 records, in source ID order, from
    family `turn` on."""
    gate, down = default
    anywhere = (
        (CONTROL, CONTROL),
        ("mxfp4", CONTROL),
        ("mxb3", "mxb3"),
        (CONTROL, "mxfp4"),
        ("mxb3", CONTROL),
        "native",
        ("mxfp4", "mxb3"),
        (CONTROL, "mxb3"),
        ("mxb3", "mxfp4"),
        ("vq4b6", "vq4b6"),
        ("vq4b6", CONTROL),
        ("mxfp4", "vq4b6"),
        ("vq4b6", "mxb3"),
        (CONTROL, "vq4b6"),
        ("vq4b6", "mxfp4"),
        ("mxb3", "vq4b6"),
    )
    families = (
        *anywhere,
        ("mxfp4", down),
        (gate, "mxfp4"),
        (CONTROL, down),
        (gate, CONTROL),
        ("vq4b6", down),
        (gate, "vq4b6"),
    )
    changes = {}
    for source in native:
        inherited = source in core
        # A record outside the core has no plane in the layer codec to reuse.
        family = families[turn % len(families if inherited else anywhere)]
        turn += 1
        if family == "native":
            continue
        changes[source] = "inherited" if inherited and family == default else family
    return changes


def pair_map(base):
    core = p.core_keep(base)
    changes = {}
    for layer, ids in enumerate(core):
        native = p.native_ids(base, layer, p.DECOMP)
        default = p.default_pair(layer)
        chosen = {}
        if layer in LOW_BIT_LAYERS:
            _, records = mix._w0_records(base, layer, ids)
            chosen = low_bit_replacements(records, default)
        # A layer has fewer such records than there are families, so each layer starts elsewhere.
        # Without core records it uses no family with a layer codec.
        inherited = () if layer in LOW_BIT_LAYERS else ids
        chosen |= choose(native, inherited, default, 5 * layer)
        for source, choice in chosen.items():
            changes[layer, source] = choice
    return changes


def e2m1_words(values):
    """The nearest MXFP4_E2M1 code bytes and scales of FP32 rows."""
    groups = values.reshape(len(values), -1, 32)
    power = np.frexp(np.abs(groups).max(axis=-1) / E2M1[-1])[1]
    scaled = np.abs(groups) * np.ldexp(np.float32(1), -power)[..., None]
    words = np.searchsorted((E2M1[1:] + E2M1[:-1]) / 2, scaled).astype(np.uint8)
    words |= np.signbit(groups).astype(np.uint8) << 3
    words = words.reshape(len(values), -1)
    return words[:, ::2] | words[:, 1::2] << 4, (power + 127).astype(np.uint8)


def mxb3_plane(rows, _seed):
    codes, scales = e2m1_words(rows)
    blocks = mxb3_encode.encode(codes, scales, np.ones(2 * codes.shape[1]))
    return encode_iq_lane_tiles_plane(blocks, "MXB3_BOOK64")


def vq4b6_plane(rows, seed):
    blocks = vq4_encode.encode(rows, np.ones(rows.shape[1], np.float32), threads=ENCODER_THREADS)
    # Book b becomes book b + shift: bits 0..4 of the eight descriptors after the base byte.
    shift = 1 + seed % 31
    descriptors = blocks[..., 1:9]
    descriptors[...] = (descriptors & 0xE0) | ((descriptors + shift) & 0x1F)
    return encode_iq_lane_tiles_plane(blocks, "VQ4B6_BOOK32", np.roll(vq4b6.BOOKS, shift, axis=0))


ENCODERS = {"mxb3": mxb3_plane, "vq4b6": vq4b6_plane}


def reencode(plane, part, old, codec, seed):
    """Encode a stored plane in another codec, row for row."""
    rows, k = (2 * INTERMEDIATE, HIDDEN) if part == "gate_up" else (HIDDEN, INTERMEDIATE)
    decode = PLANE_DECODERS[p.CODECS[old].format]
    values = decode(np.frombuffer(plane, np.uint8), rows, k).astype(np.float32)
    return ENCODERS[codec](values, seed).tobytes()


def supplier(base, control, encoded):
    """Return the plane source of assemble_mixed_decomp for records of pair_map; `encoded` keeps the
    planes that it encodes."""
    core = p.core_keep(base)
    readers = {}

    def supply(layer, source, part, codec):
        if (
            codec == p.default_pair(layer)[("gate_up", "down").index(part)]
            and source in core[layer]
        ):
            record = mix.FileRecord(
                p.default_pair(layer),
                p.layer_prefix(layer) + "routed_experts/",
                core[layer].index(source),
            )
            return mix._read_plane(base, record, part, mix.plane_bytes(codec, part))
        if codec in ENCODERS:
            _, records = mix._w0_records(base, layer, core[layer])
            old = records[source].pair[("gate_up", "down").index(part)]
            plane, origin = mix._read_plane(base, records[source], part, mix.plane_bytes(old, part))
            path = encoded / f"{layer}-{source}-{part}.{codec}"
            if not path.is_file():
                partial = path.with_suffix(".partial")
                partial.write_bytes(reencode(plane, part, old, codec, 97 * layer + source))
                partial.replace(path)
            return path.read_bytes(), origin | {"encoder": "equal importances", "from": old}
        if codec != CONTROL:
            raise ValueError(f"layer {layer}: no existing {codec} {part} plane for {source}")
        native = p.native_ids(base, layer, p.DECOMP)
        if layer not in readers:
            path = control / f"layer-{layer:02d}.gguf"
            readers[layer] = {t.name: t for t in gguf.GGUFReader(path).tensors}
        planes = iq_plane_payloads(
            readers[layer], layer, len(native), part, p.CODECS[CONTROL].format
        )
        slot = native.index(source)
        data = next(plane for j, plane in enumerate(planes) if j == slot)
        return bytes(data), {"iq2_control_layer": layer, "slot": slot}

    return supply


def no_restored_router(layer, source, part):
    raise ValueError(f"layer {layer}: the pair map must not restore expert {source} ({part})")


def hollow(base_path, out, changes):
    """Copy the base with holes for large objects, except the planes that changed records reuse."""
    with Artifact.open(base_path) as base, base_path.open("rb") as source, out.open("xb") as target:

        def copy(offset, size):
            source.seek(offset)
            target.seek(offset)
            while size:
                data = source.read(min(size, COPY_BYTES))
                if not data:
                    raise ValueError("base ended inside an object")
                target.write(data)
                size -= len(data)

        copy(0, base.payload_offset)
        for obj in base.objects:
            if obj.bytes <= SMALL_OBJECT_BYTES:
                copy(base.payload_offset + obj.offset, obj.bytes)
        core = p.core_keep(base)
        for layer, ids in enumerate(core):
            _, records = mix._w0_records(base, layer, ids)
            for source_id in (s for index, s in changes if index == layer):
                slots = [records[source_id]]
                if source_id in ids:
                    slots.append(
                        mix.FileRecord(
                            p.default_pair(layer),
                            p.layer_prefix(layer) + "routed_experts/",
                            ids.index(source_id),
                        )
                    )
                for record in slots:
                    for part, codec in zip(("gate_up", "down"), record.pair, strict=True):
                        obj = base.find(record.prefix + part)
                        size = mix.plane_bytes(codec, part)
                        copy(base.payload_offset + obj.offset + record.slot * size, size)
        target.truncate(os.fstat(source.fileno()).st_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="sealed unmarked decomp pack")
    parser.add_argument("--control", type=Path, required=True, help="its iq2-control directory")
    parser.add_argument("--out", type=Path, required=True, help="new directory for the results")
    parser.add_argument("--planes", type=Path, required=True, help="directory of encoded planes")
    parser.add_argument("--hollow", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(mode=0o700)
    args.planes.mkdir(exist_ok=True)
    base_path = args.base.resolve(strict=True)
    with Artifact.open(base_path) as base:
        changes = pair_map(base)
    if args.hollow:
        hollow(base_path, args.out / "hollow-base.ninfer", changes)
        base_path = args.out / "hollow-base.ninfer"
    with Artifact.open(base_path) as base:
        receipt = mix.assemble_mixed_decomp(
            base,
            args.out / "mixed.ninfer",
            changes,
            protected=(),
            ceiling_bytes=sys.maxsize,
            restore_router=no_restored_router,
            supply_plane=supplier(base, args.control, args.planes),
            audited_inputs={"synthetic": str(args.base)},
        )
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    pairs = {}
    for layer in receipt["layers"]:
        for record in layer["records"].values():
            name = "-".join(record["new"])
            pairs[name] = pairs.get(name, 0) + 1
    print(json.dumps({"durable_bytes": receipt["durable_bytes"], "pairs": pairs}, sort_keys=True))


if __name__ == "__main__":
    main()
