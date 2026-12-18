"""Closed 1214 cal1 + code inventory shared by the converter and DSpark appender."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from tools.artifact.container import Artifact, ResourceObject, ResourceSpec, TensorSpec

from .checkpoint import artifact_checkpoint
from .inventory import EXPERTS, HIDDEN, INTERMEDIATE, LAYERS, down_codec, gate_up_codec

CORE_IDS = "text/routed_experts/kept_experts"
CODE_STRIDE = 224
CAL1_KEEP = "a489b87c3403f9ab0b625b04d74f2ead7f661cd85ec1dd317c9f8ae8a5ec5393"
CODE_KEEP = "a555b610fff6ff33c4774db47aea2eeecd49eb2a8a6e5e634ad68b5ba37bf081"
CODE_WIDTHS = (
    198,
    200,
    198,
    201,
    198,
    198,
    201,
    199,
    195,
    200,
    194,
    196,
    200,
    201,
    199,
    198,
    198,
    193,
    195,
    193,
    198,
    197,
    194,
    193,
    195,
    197,
    194,
    197,
    197,
    195,
    199,
    195,
    195,
    198,
    194,
    195,
    194,
    193,
    193,
    193,
)


def layer_prefix(layer):
    return f"text/layers/{layer}/"


def read_code_keep(path: Path) -> list[list[int]]:
    document = json.loads(path.read_text())
    table = document.get("kept_experts", document)
    if table.keys() != {str(i) for i in range(LAYERS)}:
        raise ValueError("code keep must describe layers 0..39")
    keep = [table[str(i)] for i in range(LAYERS)]
    if (
        any(
            len(ids) != width
            or any(type(v) is not int or not 0 <= v < 384 for v in ids)
            or ids != sorted(set(ids))
            for ids, width in zip(keep, CODE_WIDTHS, strict=True)
        )
        or hashlib.sha256(np.concatenate(keep, dtype="<i4").tobytes()).hexdigest() != CODE_KEEP
    ):
        raise ValueError("code keep is not the measured v4 +1.5 GB mask")
    return keep


def directory_rows(core, code):
    """Return the physical extra order and the ordered (source ID, slot, router row) relation."""
    if len(core) != EXPERTS or not set(core) <= set(code) or list(code) != sorted(set(code)):
        raise ValueError("code must include all cal1 IDs in increasing source ID order")
    extras = sorted(set(code) - set(core))
    slots = {v: j for j, v in enumerate([*core, *extras])}
    return extras, np.array([(v, slots[v], row) for row, v in enumerate(code)], dtype="<i4")


def profile_specs(layer):
    p = layer_prefix(layer)
    width = CODE_WIDTHS[layer]
    extra = width - EXPERTS
    contiguous = "contiguous-le-v1"
    return (
        TensorSpec(p + "routed_experts/extra/source_ids", (extra,), "I32", contiguous),
        TensorSpec(p + "router/code/rows", (width, 3), "I32", contiguous),
        TensorSpec(p + "router/code/gate", (CODE_STRIDE, HIDDEN), "BF16", contiguous),
        TensorSpec(p + "router/code/bias", (CODE_STRIDE,), "FP32", contiguous),
        TensorSpec(
            p + "routed_experts/extra/gate_up",
            (extra, 2 * INTERMEDIATE, HIDDEN),
            "GGML_" + gate_up_codec(layer),
            "iq-lane-tiles-v1",
        ),
        TensorSpec(
            p + "routed_experts/extra/down",
            (extra, HIDDEN, INTERMEDIATE),
            "GGML_" + down_codec(layer),
            "iq-lane-tiles-v1",
        ),
    )


def object_spec(obj):
    if isinstance(obj, ResourceObject):
        return ResourceSpec(obj.name, obj.encoding, obj.bytes)
    return TensorSpec(obj.name, obj.shape, obj.format, obj.layout)


def core_keep(artifact: Artifact):
    if artifact_checkpoint(artifact) != "1214":
        raise ValueError("expert profiles require a 1214 base")
    core = bytes(artifact.payload(CORE_IDS))
    if hashlib.sha256(core).hexdigest() != CAL1_KEEP:
        raise ValueError("expert profiles require the canonical cal1 packed core")
    return np.frombuffer(core, "<i4").reshape(LAYERS, EXPERTS).tolist()


def validate_profile_directory(artifact: Artifact) -> None:
    extension = {
        obj.name
        for obj in artifact.objects
        if "/router/code/" in obj.name or "/routed_experts/extra/" in obj.name
    }
    if not extension:
        return
    core = core_keep(artifact)
    if extension != {s.name for layer in range(LAYERS) for s in profile_specs(layer)}:
        raise ValueError("incomplete or unknown 1214 expert profile directory")
    ordered = []
    for layer, keep in enumerate(core):
        specs = profile_specs(layer)
        for spec in specs:
            if object_spec(artifact.find(spec.name)) != spec:
                raise ValueError(f"{spec.name}: invalid descriptor")
        ids = np.frombuffer(bytes(artifact.payload(specs[0].name)), "<i4")
        rows = np.frombuffer(bytes(artifact.payload(specs[1].name)), "<i4").reshape(-1, 3)
        extra, expected = directory_rows(keep, rows[:, 0].tolist())
        if not np.array_equal(ids, extra) or not np.array_equal(rows, expected):
            raise ValueError(f"layer {layer}: inconsistent physical slots and router rows")
        ordered.append(rows[:, 0])
        for spec, part in zip(specs[2:4], ("gate", "bias"), strict=True):
            dtype = "<u2" if part == "gate" else "<u4"
            target = np.frombuffer(bytes(artifact.payload(spec.name)), dtype).reshape(
                CODE_STRIDE, -1
            )
            original = np.frombuffer(
                bytes(artifact.payload(layer_prefix(layer) + "router/" + part)), dtype
            ).reshape(EXPERTS, -1)
            live = rows[:, 1] < EXPERTS
            if (
                not np.array_equal(target[np.flatnonzero(live)], original[rows[live, 1]])
                or target[len(rows) :].any()
            ):
                raise ValueError(f"{spec.name}: cal1 or structural padding differs")
    if hashlib.sha256(np.concatenate(ordered, dtype="<i4").tobytes()).hexdigest() != CODE_KEEP:
        raise ValueError("code rows do not match the measured v4 +1.5 GB mask")
