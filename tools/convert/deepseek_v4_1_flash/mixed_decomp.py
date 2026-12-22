"""Assemble typed decomp buckets from an audited W0 and encoded plane variants.

The campaign driver owns source/collection audits and encoding. This module owns map resolution,
exact plane selection, and .ninfer framing. See plans/deepseek-1214-mixcodec.md for the handoff.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tools.artifact.container import Artifact, ArtifactWriter
from tools.artifact.geometry import encoded_size

from . import profiles as p
from .inventory import LAYERS

_KEY = re.compile(r"(0|[1-9][0-9]*):(0|[1-9][0-9]*)")


@dataclass(frozen=True)
class FileRecord:
    pair: tuple[str, str]
    prefix: str
    slot: int


def read_pair_map(path, *, expected_sha256=None):
    """Read sparse W0-relative selections from the exact reviewed bytes when sealed."""

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate pair-map key: {key}")
            result[key] = value
        return result

    data = path.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"{path}: reviewed pair map digest mismatch")
    document = json.loads(data, object_pairs_hook=unique)
    if not isinstance(document, dict):
        raise ValueError("pair map must be a JSON object")
    result = {}
    for key, value in document.items():
        match = _KEY.fullmatch(key)
        if match is None:
            raise ValueError(f"noncanonical pair-map key: {key}")
        layer, source = map(int, match.groups())
        if layer >= LAYERS or source >= 384:
            raise ValueError(f"out-of-range pair-map key: {key}")
        if isinstance(value, dict) and value.keys() == {"gate_up", "down"}:
            pair = (value["gate_up"], value["down"])
            if pair in p.CODEC_PAIRS and pair != p.NATIVE_PAIR:
                result[layer, source] = pair
                continue
        if value == "native":
            result[layer, source] = p.NATIVE_PAIR
        elif value in ("inherited", "dropped"):
            result[layer, source] = value
        else:
            raise ValueError(f"invalid pair-map value for {key}")
    return result


def plane_bytes(codec, part):
    rows, cols = (2 * p.INTERMEDIATE, p.HIDDEN) if part == "gate_up" else (p.HIDDEN, p.INTERMEDIATE)
    return encoded_size("iq-lane-tiles-v1", p.CODECS[codec].format, (1, rows, cols))


def _ids(artifact, name):
    with artifact.payload(name) as raw:
        return np.frombuffer(raw, "<i4").tolist()


def _w0_records(w0, layer, core):
    """Resolve legacy compacted IQ extras and native overlay to their physical tensor slots."""
    layer_path = p.layer_prefix(layer)
    extra_path = layer_path + p.DECOMP.extra_path
    records = {
        source: FileRecord(p.default_pair(layer), layer_path + "routed_experts/", slot)
        for slot, source in enumerate(core)
    }
    active = _ids(w0, layer_path + "router/decomp/rows")[::3]
    native = p.native_ids(w0, layer, p.DECOMP)
    for slot, source in enumerate(sorted(set(active) - set(core) - set(native))):
        records[source] = FileRecord(p.default_pair(layer), extra_path, slot)
    for slot, source in enumerate(native):
        records[source] = FileRecord(p.NATIVE_PAIR, extra_path + "native/", slot)
    return active, records


def _record_size(pair):
    return sum(
        plane_bytes(codec, part) for codec, part in zip(pair, ("gate_up", "down"), strict=True)
    )


def _resolve(layer, core, old, changes, protected):
    selected = {source: record.pair for source, record in old.items()}
    for source, choice in changes.items():
        if choice == "dropped":
            if source in core or source in protected or source not in old:
                raise ValueError(f"layer {layer}: cannot drop source {source}")
            del selected[source]
        elif choice == "inherited":
            if source not in core:
                raise ValueError(f"layer {layer}: cannot inherit non-core source {source}")
            selected[source] = p.default_pair(layer)
        else:
            selected[source] = choice
    if len(selected) > p.DECOMP.max_width:
        raise ValueError(f"layer {layer}: decomp router width exceeds {p.DECOMP.max_width}")
    return selected


def _assemble_router(w0, layer, spec, part, active, selected, restore_router):
    row_bytes = 2 * p.HIDDEN if part == "gate" else 4
    router_name = p.layer_prefix(layer) + "router/decomp/" + part
    index = {source: row for row, source in enumerate(active)}
    data = bytearray(spec.shape[0] * row_bytes)
    with w0.payload(router_name) as previous:
        for row, source in enumerate(selected):
            if source in index:
                begin = index[source] * row_bytes
                values = bytes(previous[begin : begin + row_bytes])
            else:
                values = restore_router(layer, source, part)
                if len(values) != row_bytes:
                    raise ValueError(f"layer {layer}: invalid restored {part} row for {source}")
            data[row * row_bytes : (row + 1) * row_bytes] = values
    return data


def code_specs(artifact):
    """Validate the code donor and return its copied objects in canonical order."""
    specs = sorted(
        (
            spec
            for spec in p.validate_profile_directory(artifact)
            if "/router/code/" in spec.name or "/" + p.CODE.extra_path in spec.name
        ),
        key=lambda spec: spec.name,
    )
    if not specs:
        raise ValueError("code source needs a code profile")
    return specs


def assemble_mixed_decomp(
    w0,
    output,
    changes,
    *,
    protected,
    ceiling_bytes,
    restore_router,
    supply_plane,
    audited_inputs,
    inactive_base=None,
    code_source=None,
):
    """Publish a create-only mixed rewrite and return an exact plane/byte receipt.

    w0 is the opened, sealed legacy decomp artifact. changes comes from read_pair_map. protected
    contains all campaign-protected (layer, source) tuples, and ceiling_bytes is the frozen campaign
    ceiling. restore_router returns one canonical source gate or bias row as encoded bytes.
    supply_plane(layer, source, part, codec) returns (encoded bytes, audited provenance dict) for
    each newly selected plane; it must not use an old quantized plane as an encoder input.
    audited_inputs describes the W0 seal and the audited source, encoder and collection identities.
    Unchanged planes use the exact W0 bytes under the frozen inputs, not supply_plane; do not use
    this interface for swaps that change the recipe of a reused plane. GPU admission is separate.
    """
    if not audited_inputs:
        raise ValueError("mixed decomp assembly requires audited W0 input provenance")
    core = p.core_keep(w0)
    extensions = p.validate_profile_directory(w0)
    if p.DECOMP_CODEC_VERSION in extensions or not any(
        spec.name == "text/layers/0/router/decomp/rows" for spec in extensions
    ):
        raise ValueError("mixed decomp assembly requires a sealed legacy decomp base")
    if inactive_base is not None and code_source is not None:
        raise ValueError("choose either an inactive-profile base or a code-only source")
    inactive = inactive_base if inactive_base is not None else w0
    if inactive.identity != w0.identity or p.core_keep(inactive) != core:
        raise ValueError("inactive-profile base differs from W0 checkpoint/core")
    other = p.validate_profile_directory(inactive) if inactive is not w0 else extensions
    if p.DECOMP_CODEC_VERSION in other:
        raise ValueError("inactive-profile base must be unmarked")
    copied = [
        (inactive, p.object_spec(obj))
        for obj in inactive.objects
        if "/router/decomp/" not in obj.name
        and "/" + p.DECOMP.extra_path not in obj.name
        and obj.name != p.DECOMP_MIRROR_FLOOR
    ]
    copied.append((w0, p.object_spec(w0.find(p.DECOMP_MIRROR_FLOOR))))
    if code_source is not None:
        if code_source.identity != w0.identity or p.core_keep(code_source) != core:
            raise ValueError("code source differs from W0 checkpoint/core")
        copied.extend((code_source, spec) for spec in code_specs(code_source))
    existing = [spec for _, spec in copied]
    added = [p.DECOMP_CODEC_VERSION]
    layers = []
    total = 0
    receipt = {"inputs": audited_inputs, "ceiling_bytes": ceiling_bytes, "layers": []}
    for layer, keep in enumerate(core):
        active, old = _w0_records(w0, layer, keep)
        layer_changes = {
            source: choice for (index, source), choice in changes.items() if index == layer
        }
        selected = _resolve(
            layer,
            keep,
            old,
            layer_changes,
            {source for index, source in protected if index == layer},
        )
        total += sum(map(_record_size, selected.values()))
        ordered = sorted(selected)
        extras, rows = p.directory_rows(keep, ordered)
        dir_specs = p.profile_directory_specs(layer, p.DECOMP, len(ordered))
        added.extend(dir_specs)
        groups = []
        for pair in p.CODEC_PAIRS:
            ids = [
                s
                for s in ordered
                if selected[s] == pair and (s in extras or pair != p.default_pair(layer))
            ]
            if ids:
                specs = p.bucket_specs(layer, pair, len(ids))
                groups.append((pair, ids, specs))
                added.extend(specs)
        layers.append((active, old, ordered, extras, rows, dir_specs, groups))
        receipt["layers"].append(
            {
                "layer": layer,
                "records": {
                    str(source): {
                        "old": old[source].pair if source in old else "dropped",
                        "new": selected.get(source, "dropped"),
                        "delta_bytes": (_record_size(selected[source]) if source in selected else 0)
                        - (_record_size(old[source].pair) if source in old else 0),
                    }
                    for source in sorted(set(old) | set(selected))
                },
            }
        )
    if total > ceiling_bytes:
        raise ValueError(
            f"mixed decomp payload {total} exceeds the campaign ceiling {ceiling_bytes}"
        )
    receipt["durable_bytes"] = total

    with tempfile.TemporaryDirectory(dir=output.parent) as stage:
        packed = Path(stage) / "mixed.ninfer"
        with ArtifactWriter(packed, w0.identity, existing + added) as writer:
            for donor, spec in copied:
                with donor.payload(spec.name) as raw:
                    writer.write(spec.name, raw)
                donor.release(spec.name)
            writer.write(p.DECOMP_CODEC_VERSION.name, b"\x01\x00\x00\x00")
            for layer, (active, old, ordered, extras, rows, specs, groups) in enumerate(layers):
                if extras:
                    writer.write(specs[0].name, np.asarray(extras, dtype="<i4").tobytes())
                row_spec, gate_spec, bias_spec = specs[int(bool(extras)) :]
                writer.write(row_spec.name, rows.tobytes())
                for part, spec in (("gate", gate_spec), ("bias", bias_spec)):
                    writer.write(
                        spec.name,
                        _assemble_router(w0, layer, spec, part, active, ordered, restore_router),
                    )
                record_receipts = receipt["layers"][layer]["records"]
                core_slots = {source: slot for slot, source in enumerate(core[layer])}
                for source_id, record_receipt in record_receipts.items():
                    source = int(source_id)
                    if record_receipt["old"] == record_receipt["new"]:
                        continue
                    if source in old:
                        record_receipt["previous_planes"] = _plane_digests(w0, old[source])
                    if source in core_slots and record_receipt["new"] == p.default_pair(layer):
                        inherited = FileRecord(
                            p.default_pair(layer),
                            p.layer_prefix(layer) + "routed_experts/",
                            core_slots[source],
                        )
                        record_receipt.update(_plane_digests(w0, inherited))
                for pair, ids, (id_spec, gate_spec, down_spec) in groups:
                    writer.write(id_spec.name, np.asarray(ids, dtype="<i4").tobytes())
                    for j, (part, spec) in enumerate((("gate_up", gate_spec), ("down", down_spec))):
                        writer.write(
                            spec.name,
                            _planes(
                                w0, layer, old, ids, pair[j], part, j, supply_plane, record_receipts
                            ),
                        )
        with Artifact.open(packed) as artifact:
            p.validate_profile_directory(artifact)
        os.link(packed, output)
    return receipt


def _read_plane(artifact, record, part, size):
    name = record.prefix + part
    offset = record.slot * size
    with artifact.payload(name) as raw:
        data = bytes(raw[offset : offset + size])
    if len(data) != size:
        raise ValueError(f"{name}: missing encoded plane at slot {record.slot}")
    return data, {"w0_tensor": name, "w0_slot": record.slot}


def _plane_digests(artifact, record):
    result = {}
    for part, codec in zip(("gate_up", "down"), record.pair, strict=True):
        data, provenance = _read_plane(artifact, record, part, plane_bytes(codec, part))
        result[part] = {"sha256": hashlib.sha256(data).hexdigest(), "provenance": provenance}
    return result


def _planes(w0, layer, old, ids, codec, part, projection, supply_plane, receipt):
    size = plane_bytes(codec, part)
    for source in ids:
        record = old.get(source)
        if record is not None and record.pair[projection] == codec:
            data, provenance = _read_plane(w0, record, part, size)
        else:
            data, provenance = supply_plane(layer, source, part, codec)
        if len(data) != size or not provenance:
            raise ValueError(f"layer {layer}: invalid {part} plane or provenance for {source}")
        receipt[str(source)][part] = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "provenance": provenance,
        }
        yield data
