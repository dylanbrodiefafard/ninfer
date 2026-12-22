"""Closed 1214 expert profile inventory shared by the converter and DSpark appender."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from tools.artifact.container import Artifact, ResourceObject, ResourceSpec, TensorSpec
from tools.artifact.geometry import encoded_size

from .checkpoint import artifact_checkpoint
from .inventory import EXPERTS, HIDDEN, INTERMEDIATE, LAYERS, build_plan, down_codec, gate_up_codec

CORE_IDS = "text/routed_experts/kept_experts"
DECOMP_MIRROR_FLOOR = "text/routed_experts/decomp_hot_mirror_min_bytes"
CONTIGUOUS = "contiguous-le-v1"
DECOMP_CODEC_VERSION = TensorSpec(
    "text/routed_experts/decomp_codec_inventory_version", (1,), "I32", CONTIGUOUS
)
# The marker's values. A shared inventory extends the packed cal1 core. A separate one is the
# artifact's only profile: it names any MIN_EXPERTS to 320 experts of a layer, each has its own
# record in a codec bucket, and the artifact stores no core planes.
SHARED_CORE, SEPARATE = 1, 2
MIN_EXPERTS = 6  # The routes of one token.


class PlaneCodec(NamedTuple):
    """A routed-plane codec: its artifact format, and the pinned llama.cpp type that encodes it.

    A codec without a llama.cpp type needs its own entry in mixcodec_encode.ENCODERS.
    """

    format: str
    llama_type: str | None


# In the order of kIqExpertCodecs (include/ninfer/ops/iq_expert_record.h), with the same slugs.
CODECS = {
    "iq1_m": PlaneCodec("GGML_IQ1_M", "IQ1_M"),
    "iq2_xxs": PlaneCodec("GGML_IQ2_XXS", "IQ2_XXS"),
    "iq2_xs": PlaneCodec("GGML_IQ2_XS", "IQ2_XS"),
    "mxfp4": PlaneCodec("MXFP4_E2M1", None),
    "mxb3": PlaneCodec("MXB3_BOOK64", None),
    "vq4b6": PlaneCodec("VQ4B6_BOOK32", None),
    "vq4b7": PlaneCodec("VQ4B7_BOOK16", None),
}
NATIVE_PAIR = ("mxfp4", "mxfp4")
CODEC_PAIRS = tuple((gate, down) for gate in CODECS for down in CODECS)


class Profile(NamedTuple):
    name: str
    max_width: int
    extra_path: str


CODE = Profile("code", 224, "routed_experts/extra/")
DECOMP = Profile("decomp", 320, "routed_experts/decomp_extra/")
PROFILES = (CODE, DECOMP)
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


def read_keep(path: Path, profile: Profile) -> list[list[int]]:
    document = json.loads(path.read_text())
    table = document.get("kept_experts", document)
    if not isinstance(table, dict) or table.keys() != {str(i) for i in range(LAYERS)}:
        raise ValueError(f"{profile.name} keep must describe layers 0..39")
    keep = [table[str(i)] for i in range(LAYERS)]
    if any(
        not isinstance(ids, list)
        or not EXPERTS <= len(ids) <= profile.max_width
        or any(type(v) is not int or not 0 <= v < 384 for v in ids)
        or ids != sorted(set(ids))
        for ids in keep
    ):
        raise ValueError(
            f"{profile.name} keep must have sorted unique source IDs within its bucket"
        )
    if profile == CODE:
        check_code_keep(keep)
    return keep


def check_code_keep(keep):
    if (
        tuple(map(len, keep)) != CODE_WIDTHS
        or hashlib.sha256(np.concatenate(keep, dtype="<i4").tobytes()).hexdigest() != CODE_KEEP
    ):
        raise ValueError("code keep is not the measured v4 +1.5 GB mask")


def directory_rows(core, keep):
    """Return sorted extras and the ordered (source ID, physical slot, router row) relation."""
    if (
        len(core) != EXPERTS
        or not set(core) <= set(keep)
        or list(keep) != sorted(set(keep))
        or not 0 <= keep[0] <= keep[-1] < 384
    ):
        raise ValueError("keep must include all cal1 IDs in increasing source ID order")
    extras = sorted(set(keep) - set(core))
    slots = {v: j for j, v in enumerate([*core, *extras])}
    return extras, np.array([(v, slots[v], row) for row, v in enumerate(keep)], dtype="<i4")


def separate_rows(keep):
    """The (source ID, router row, router row) relation of one layer of a separate inventory."""
    if (
        not MIN_EXPERTS <= len(keep) <= DECOMP.max_width
        or list(keep) != sorted(set(keep))
        or not 0 <= keep[0] <= keep[-1] < 384
    ):
        raise ValueError("a separate layer needs 6 to 320 IDs in increasing source ID order")
    return np.array([(v, row, row) for row, v in enumerate(keep)], dtype="<i4")


def router_stride(width):
    return CODE.max_width if width <= CODE.max_width else DECOMP.max_width


def router_specs(layer, profile, width):
    router = layer_prefix(layer) + f"router/{profile.name}/"
    stride = router_stride(width)
    return (
        TensorSpec(router + "rows", (width, 3), "I32", CONTIGUOUS),
        TensorSpec(router + "gate", (stride, HIDDEN), "BF16", CONTIGUOUS),
        TensorSpec(router + "bias", (stride,), "FP32", CONTIGUOUS),
    )


def core_plane_names():
    return {
        layer_prefix(layer) + "routed_experts/" + part
        for layer in range(LAYERS)
        for part in ("gate_up", "down")
    }


def profile_directory_specs(layer, profile, width):
    extra_path = layer_prefix(layer) + profile.extra_path
    extra = width - EXPERTS
    routers = router_specs(layer, profile, width)
    specs = (TensorSpec(extra_path + "source_ids", (extra,), "I32", CONTIGUOUS),) if extra else ()
    return specs + routers


def expert_plane_specs(prefix, count, gate_up, down):
    return (
        TensorSpec(
            prefix + "gate_up", (count, 2 * INTERMEDIATE, HIDDEN), gate_up, "iq-lane-tiles-v1"
        ),
        TensorSpec(prefix + "down", (count, HIDDEN, INTERMEDIATE), down, "iq-lane-tiles-v1"),
    )


def profile_specs(layer, profile, width, native_count=0, native_extras=0):
    specs = profile_directory_specs(layer, profile, width)
    extra_path = layer_prefix(layer) + profile.extra_path
    iq_count = width - EXPERTS - native_extras
    if iq_count:
        specs += expert_plane_specs(
            extra_path, iq_count, "GGML_" + gate_up_codec(layer), "GGML_" + down_codec(layer)
        )
    if native_count:
        native_path = extra_path + "native/"
        specs += (TensorSpec(native_path + "source_ids", (native_count,), "I32", CONTIGUOUS),)
        specs += expert_plane_specs(native_path, native_count, "MXFP4_E2M1", "MXFP4_E2M1")
    return specs


def record_bytes(layer, *, native=False):
    """Encoded payload bytes of one decomp routed record: the layer's IQ pair or source MXFP4.

    These are the residency bytes a record charges against the routed ceiling; directories,
    routers and artifact padding are separate.
    """
    count = int(native)
    planes = profile_specs(layer, DECOMP, EXPERTS + 1, count, count)[-2:]
    return sum(encoded_size(s.layout, s.format, s.shape) for s in planes)


# The lineage a derived max-profile step 1 freeze records; a fit freeze records neither field.
DERIVED_FIELDS = frozenset({"target_map", "base_freeze_sha256"})


def is_derived(frozen):
    """Return whether a parsed freeze records derive lineage; refuse a partial lineage."""
    present = DERIVED_FIELDS & frozen.keys()
    if present and present != DERIVED_FIELDS:
        raise ValueError("freeze records a partial derive lineage")
    return bool(present)


def freeze_inventory(core, keep, native):
    """Return the routed-inventory fields of a max-profile freeze for this keep and overlay.

    A native record holds source MXFP4 on the primary in place of its IQ slice, so every kept
    record charges exactly one of the two encodings. A promoted cal1 core slice stays in the
    file for the cal1 profile but is not resident in decomp.
    """
    durable = 0
    for layer, (ids, overlay) in enumerate(zip(keep, native, strict=True)):
        if not set(overlay) <= set(ids):
            raise ValueError(f"layer {layer}: native records must be kept")
        durable += (len(ids) - len(overlay)) * record_bytes(layer)
        durable += len(overlay) * record_bytes(layer, native=True)
    return dict(
        native_core=[sorted(set(row) & set(c)) for row, c in zip(native, core, strict=True)],
        native_bytes=sum(map(len, native)) * record_bytes(0, native=True),
        durable_bytes=durable,
        wide_layers=sum(router_stride(len(ids)) == DECOMP.max_width for ids in keep),
    )


def bucket_prefix(layer, pair):
    return layer_prefix(layer) + DECOMP.extra_path + f"codec/{'-'.join(pair)}/"


def bucket_specs(layer, pair, count):
    if pair not in CODEC_PAIRS or not 0 < count <= DECOMP.max_width:
        raise ValueError("invalid mixed decomp codec group")
    prefix = bucket_prefix(layer, pair)
    return (
        TensorSpec(prefix + "source_ids", (count,), "I32", CONTIGUOUS),
        *expert_plane_specs(prefix, count, *(CODECS[codec].format for codec in pair)),
    )


def default_pair(layer):
    return gate_up_codec(layer).lower(), down_codec(layer).lower()


def mixed_bucket_specs(artifact, objects, layer, core, extra):
    """Validate bucket members; every extra must have exactly one physical record. The core of a
    separate inventory is empty, so all of its records are extras."""
    claimed = set()
    inherited = set(core)
    extras = set(extra)
    active = inherited | extras
    for pair in CODEC_PAIRS:
        name = bucket_prefix(layer, pair) + "source_ids"
        if name not in objects:
            continue
        obj = objects[name]
        if isinstance(obj, ResourceObject) or len(obj.shape) != 1:
            raise ValueError(f"{name}: invalid codec bucket directory")
        specs = bucket_specs(layer, pair, obj.shape[0])
        for spec in specs:
            checked_spec(objects, spec)
        with artifact.payload(name) as raw:
            ids = np.frombuffer(bytes(raw), "<i4").tolist()
        if (
            ids != sorted(set(ids))
            or not set(ids) <= active
            or claimed.intersection(ids)
            or (pair == default_pair(layer) and inherited.intersection(ids))
        ):
            raise ValueError(f"{name}: invalid codec bucket members")
        claimed.update(ids)
        yield from specs
    if not extras <= claimed:
        raise ValueError(f"layer {layer}: missing codec buckets for decomp extras")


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


def closed_base_specs(artifact, companion=()):
    specs = [object_spec(obj) for obj in artifact.objects]
    try:
        vocabulary = artifact.find("frontend/bpe_vocabulary.json")
    except KeyError as exc:
        raise ValueError("base artifact lacks vocabulary") from exc
    expected = {entry.spec for entry in build_plan(vocabulary.bytes)}
    expected.update(companion)
    if inventory_version(artifact) == SEPARATE:
        core_planes = core_plane_names()
        expected = {spec for spec in expected if spec.name not in core_planes}
    expected.update(validate_profile_directory(artifact))
    if set(specs) != expected:
        raise ValueError("base has an incomplete or unrecognized DeepSeek inventory")
    return specs


def inventory_version(artifact):
    """The marker of a typed decomp inventory, or None for an unmarked artifact."""
    objects = {obj.name: obj for obj in artifact.objects}
    if DECOMP_CODEC_VERSION.name not in objects:
        return None
    checked_spec(objects, DECOMP_CODEC_VERSION)
    with artifact.payload(DECOMP_CODEC_VERSION.name) as version:
        value = int.from_bytes(version, "little")
    if value not in (SHARED_CORE, SEPARATE):
        raise ValueError("unknown decomp codec inventory version")
    return value


def checked_spec(objects, spec):
    obj = objects.get(spec.name)
    if obj is None or object_spec(obj) != spec:
        raise ValueError(f"{spec.name}: missing or invalid descriptor")


def validate_profile_directory(artifact: Artifact) -> set[TensorSpec]:
    """Return the validated extensions for closed-inventory assembly."""
    extension_specs = set()
    objects = {obj.name: obj for obj in artifact.objects}
    core = None
    if inventory_version(artifact) == SEPARATE and (
        core_plane_names() & objects.keys()
        or any("/router/code/" in name or "/" + CODE.extra_path in name for name in objects)
    ):
        raise ValueError("a separate decomp inventory stores no other expert profile")
    for profile in PROFILES:
        router = f"/router/{profile.name}/"
        names = {name for name in objects if router in name or "/" + profile.extra_path in name}
        if profile == DECOMP:
            names.update(
                name for name in (DECOMP_MIRROR_FLOOR, DECOMP_CODEC_VERSION.name) if name in objects
            )
        if not names:
            continue
        if core is None:
            core = core_keep(artifact)
        specs = validate_profile(artifact, objects, profile, core)
        if names != {spec.name for spec in specs}:
            raise ValueError(f"unknown {profile.name} profile object")
        extension_specs.update(specs)
    return extension_specs


def read_native_keep(path):
    """Optional source-precision IDs, not an expanded router keep and not a cal1 directory."""
    return parse_native_keep(path.read_bytes()) if path else [[] for _ in range(LAYERS)]


def parse_native_keep(raw):
    """Validate the bytes of a native keep: 40 rows of sorted unique source IDs."""
    table = json.loads(raw)
    if not isinstance(table, list) or len(table) != LAYERS:
        raise ValueError("native keep must be a 40-row numeric table")
    for row in table:
        if (
            not isinstance(row, list)
            or any(type(e) is not int or not 0 <= e < 384 for e in row)
            or row != sorted(set(row))
        ):
            raise ValueError("invalid sorted unique native source IDs")
    return table


def native_ids(artifact, layer, profile):
    if profile != DECOMP:
        return []
    name = layer_prefix(layer) + profile.extra_path + "native/source_ids"
    try:
        raw = artifact.payload(name)
    except KeyError:
        return []
    ids = np.frombuffer(bytes(raw), "<i4").tolist()
    if not ids or ids != sorted(set(ids)):
        raise ValueError(f"{name}: expected nonempty, sorted distinct IDs")
    return ids


def validate_profile(artifact, objects, profile, core):
    bound = set()
    mixed = profile == DECOMP and DECOMP_CODEC_VERSION.name in objects
    separate = mixed and inventory_version(artifact) == SEPARATE
    if mixed:
        bound.add(DECOMP_CODEC_VERSION)
    if profile == DECOMP:
        floor = TensorSpec(DECOMP_MIRROR_FLOOR, (2,), "I32", CONTIGUOUS)
        checked_spec(objects, floor)
        if int.from_bytes(artifact.payload(floor.name), "little", signed=True) < 0:
            raise ValueError("negative decomp Hot mirror floor")
        bound.add(floor)
    ordered = []
    for layer, keep in enumerate(core):
        rows_name = layer_prefix(layer) + f"router/{profile.name}/rows"
        obj = objects.get(rows_name)
        if (
            obj is None
            or isinstance(obj, ResourceObject)
            or len(obj.shape) != 2
            or not (MIN_EXPERTS if separate else EXPERTS) <= obj.shape[0] <= profile.max_width
        ):
            raise ValueError(f"{rows_name}: missing or invalid profile width")
        width = obj.shape[0]
        native = [] if mixed else native_ids(artifact, layer, profile)
        checked_spec(objects, TensorSpec(rows_name, (width, 3), "I32", CONTIGUOUS))
        rows = np.frombuffer(bytes(artifact.payload(rows_name)), "<i4").reshape(-1, 3)
        if separate:
            extra, expected = rows[:, 0].tolist(), separate_rows(rows[:, 0].tolist())
        else:
            extra, expected = directory_rows(keep, rows[:, 0].tolist())
        if not set(native) <= set(rows[:, 0]):
            raise ValueError(f"{rows_name}: source MXFP4 IDs must be active")
        if separate:
            specs = router_specs(layer, profile, width)
            bound.update(mixed_bucket_specs(artifact, objects, layer, (), extra))
        elif mixed:
            specs = profile_directory_specs(layer, profile, width)
            bound.update(mixed_bucket_specs(artifact, objects, layer, keep, extra))
        else:
            specs = profile_specs(layer, profile, width, len(native), len(set(native) & set(extra)))
        for spec in specs:
            checked_spec(objects, spec)
        bound.update(specs)
        has_extra = not separate and width > EXPERTS
        ids = np.frombuffer(bytes(artifact.payload(specs[0].name)), "<i4") if has_extra else []
        _, gate, bias = specs[int(has_extra) : int(has_extra) + 3]
        if (not separate and not np.array_equal(ids, extra)) or not np.array_equal(rows, expected):
            raise ValueError(f"layer {layer}: inconsistent physical slots and router rows")
        ordered.append(rows[:, 0])
        for spec, part in ((gate, "gate"), (bias, "bias")):
            dtype = "<u2" if part == "gate" else "<u4"
            target = np.frombuffer(bytes(artifact.payload(spec.name)), dtype).reshape(
                spec.shape[0], -1
            )
            original = np.frombuffer(
                bytes(artifact.payload(layer_prefix(layer) + "router/" + part)), dtype
            ).reshape(EXPERTS, -1)
            slots = {source: slot for slot, source in enumerate(keep)}
            live = [(row, slots[e]) for row, e in enumerate(rows[:, 0].tolist()) if e in slots]
            packed, stored = np.array(live, dtype=np.intp).reshape(-1, 2).T
            if not np.array_equal(target[packed], original[stored]) or target[len(rows) :].any():
                raise ValueError(f"{spec.name}: cal1 or structural padding differs")
    if profile == CODE:
        check_code_keep(ordered)
    return bound
