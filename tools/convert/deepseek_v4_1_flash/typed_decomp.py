"""Assemble a 1214 artifact with a typed decomp inventory from an expert list.

The dense model, the DSpark companion and the canonical cal1 router come from an existing 1214
artifact, the router rows from the checkpoint, and the routed records from the caller. In a
separate inventory (profiles.SEPARATE) the caller supplies every record. A shared one
(profiles.SHARED_CORE) needs every cal1 expert in the list and keeps the base's own planes for those
in their layer's default codecs. Both are specified in docs/maintainer/deepseek-v4.1-flash-artifact.md
Section 5.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from tools.artifact.container import Artifact, ArtifactWriter

from . import profiles as p
from .inventory import LAYERS

PARTS = ("gate_up", "down")
THREE_BIT = frozenset(("mxb3", "mxfp4"))
_KEY = re.compile(r"(0|[1-9][0-9]*):(0|[1-9][0-9]*)")


def _record(key):
    match = _KEY.fullmatch(key)
    layer, source = map(int, match.groups()) if match else (LAYERS, 0)
    if layer >= LAYERS or source >= 384:
        raise ValueError(f"invalid record in the expert list: {key}")
    return layer, source


def parse_selection(raw):
    """The bytes of an expert list as one ``{source ID: (gate|up codec, down codec)}`` per layer.

    ``mxfp4`` lists the records kept at source precision, ``codecs`` maps every other kept
    ``layer:source`` to its two codecs, and an expert in neither is absent.
    """

    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate key in the expert list")
        return result

    document = json.loads(raw, object_pairs_hook=unique)
    layers = [{} for _ in range(LAYERS)]
    records = [(key, p.NATIVE_PAIR) for key in document["mxfp4"]]
    records += [(key, tuple(pair)) for key, pair in document["codecs"].items()]
    for key, pair in records:
        layer, source = _record(key)
        if pair not in p.CODEC_PAIRS or source in layers[layer]:
            raise ValueError(f"invalid codecs or repeated record: {key}")
        layers[layer][source] = pair
    layers = [dict(sorted(layer.items())) for layer in layers]
    for layer in layers:
        p.separate_rows(list(layer))
    return layers


def require_protected(selection, protected):
    """Refuse a list that drops a protected record or stores one of its planes below 3 bits."""
    wrong = [
        f"{layer}:{source}"
        for layer, ids in enumerate(protected)
        for source in ids
        if not THREE_BIT.issuperset(selection[layer].get(source, ("dropped",)))
    ]
    if wrong:
        raise ValueError(f"{len(wrong)} protected records are absent or below 3 bits: {wrong}")


def require_startable(selection, pinned_codecs, primary_bytes):
    """Return the bytes of the records pinned to the primary GPU, those with a plane in
    ``pinned_codecs``. Refuse a list whose pinned records exceed ``primary_bytes``: the server has no
    placement for it."""
    pinned = sum(
        routed_bytes({source: pair})
        for layer in selection
        for source, pair in layer.items()
        if not set(pinned_codecs).isdisjoint(pair)
    )
    if pinned > primary_bytes:
        raise ValueError(
            f"{pinned:,} bytes are pinned to the primary GPU, which has {primary_bytes:,}:"
            " the server cannot start with these pins"
        )
    return pinned


def stored_records(selection, core, inventory):
    """The records that need codec buckets, by layer: all of them, or in a shared inventory all but
    the cal1 records in the layer's default codecs, which are the artifact's core planes."""
    if inventory == p.SEPARATE:
        return selection
    out = []
    for layer, (chosen, ids) in enumerate(zip(selection, core, strict=True)):
        if missing := set(ids) - chosen.keys():
            raise ValueError(f"layer {layer}: a shared inventory cannot drop {sorted(missing)}")
        inherited = {s for s in ids if chosen[s] == p.default_pair(layer)}
        out.append({s: pair for s, pair in chosen.items() if s not in inherited})
    return out


def buckets(layer_selection):
    """The codec buckets of one layer in canonical order: ``[(pair, source IDs)]``."""
    groups = defaultdict(list)
    for source, pair in layer_selection.items():
        groups[pair].append(source)
    return [(pair, groups[pair]) for pair in p.CODEC_PAIRS if pair in groups]


def plane_bytes(codec, part):
    return p.encoded_size(
        "iq-lane-tiles-v1",
        p.CODECS[codec].format,
        (1, 2 * p.INTERMEDIATE, p.HIDDEN) if part == "gate_up" else (1, p.HIDDEN, p.INTERMEDIATE),
    )


def routed_bytes(layer_selection):
    return sum(
        plane_bytes(codec, part)
        for pair in layer_selection.values()
        for codec, part in zip(pair, PARTS, strict=True)
    )


def base_specs(base, inventory):
    """The base's objects that the artifact keeps: all but its expanded profiles, and in a separate
    inventory also all but its routed experts."""
    dropped = {p.DECOMP_CODEC_VERSION.name}
    if inventory == p.SEPARATE:
        dropped |= p.core_plane_names()
    profile_parts = tuple(
        part
        for profile in p.PROFILES
        for part in (f"/router/{profile.name}/", "/" + profile.extra_path)
    )
    return [
        p.object_spec(obj)
        for obj in base.objects
        if obj.name not in dropped and not any(part in obj.name for part in profile_parts)
    ]


def pieces(raw, size=8 << 20):
    return (raw[at : at + size] for at in range(0, len(raw), size))


def assemble(base, output, selection, inventory, *, router_rows, planes, copied=pieces):
    """Publish a create-only artifact.

    ``router_rows(layer, ids, part, stride)`` returns the encoded, zero-padded router tensor, and
    ``planes(layer, pair, ids, part)`` yields the encoded planes of one bucket in ID order.
    ``copied(raw)`` yields a base object's bytes in pieces, and may pause between them.
    """
    core = p.core_keep(base)
    stored = stored_records(selection, core, inventory)
    kept = base_specs(base, inventory)
    if p.DECOMP_MIRROR_FLOOR not in {spec.name for spec in kept}:
        raise ValueError("the base has no decomp mirror floor")
    layers = []
    added = [p.DECOMP_CODEC_VERSION]
    for layer, chosen in enumerate(selection):
        ids = list(chosen)
        if inventory == p.SEPARATE:
            directory = [p.separate_rows(ids)]
            specs = p.router_specs(layer, p.DECOMP, len(ids))
        else:
            extras, rows = p.directory_rows(core[layer], ids)
            directory = [np.asarray(extras, dtype="<i4"), rows] if extras else [rows]
            specs = p.profile_directory_specs(layer, p.DECOMP, len(ids))
        groups = [
            (pair, members, p.bucket_specs(layer, pair, len(members)))
            for pair, members in buckets(stored[layer])
        ]
        added.extend(specs)
        added.extend(spec for _, _, bucket in groups for spec in bucket)
        layers.append((ids, directory, specs, groups))
    with tempfile.TemporaryDirectory(prefix=".typed-", dir=output.parent) as stage:
        packed = Path(stage) / "typed.ninfer"
        with ArtifactWriter(packed, base.identity, kept + added) as writer:
            for spec in kept:
                with base.payload(spec.name) as raw:
                    writer.write(spec.name, copied(raw))
                base.release(spec.name)
            writer.write(p.DECOMP_CODEC_VERSION.name, inventory.to_bytes(4, "little"))
            for layer, (ids, directory, specs, groups) in enumerate(layers):
                *directory_specs, gate, bias = specs
                for spec, table in zip(directory_specs, directory, strict=True):
                    writer.write(spec.name, table.tobytes())
                for spec, part in ((gate, "gate"), (bias, "bias")):
                    writer.write(spec.name, router_rows(layer, ids, part, spec.shape[0]))
                for pair, members, (id_spec, *plane_specs) in groups:
                    writer.write(id_spec.name, np.asarray(members, dtype="<i4").tobytes())
                    for spec, part in zip(plane_specs, PARTS, strict=True):
                        writer.write(spec.name, planes(layer, pair, members, part))
        with Artifact.open(packed) as artifact:
            p.validate_profile_directory(artifact)
        os.link(packed, output)
