"""Repack a sealed 1214 decomp superset for another freeze by swapping only changed records.

A decomp superset stores, per layer, the IQ extras at the layer's cal1 codec and the source
MXFP4 overlay. Each is a slot-major plane of per-record lane tiles in ascending source ID order.
A record's bytes depend only on its own source weights, plus, for IQ, its own imatrix row and
the collection's layer prior:
- `native_payloads` is a lossless layout change of one expert's E2M1 codes and E8M0 scales;
- `encode_iq` hands the encoder one 3D tensor, and both encoders treat each expert slice alone
  with that slice's imatrix row, sharing no state between slices (`--expert-inputs` must be as in
  the base's pack);
- `select_imatrix` derives each record's importance from its collected row and a layer prior
  over the whole collection, independent of which records are selected.
The swap therefore copies every record whose representation is unchanged from the sealed base
and encodes only the rest, producing the bytes that a full pack of the new freeze produces.
`--prove-layer` checks the IQ independence claim against a full single-layer encode.

Everything outside the profile (cal1 core, dense tensors, the source BF16 embedding, DSpark) is
copied from the base, which its own pack compared against cal1 and source. The router rows, gate
and bias are rebuilt from source and checked against the cal1 router, as in a full pack.

The base is the instance that its campaign's published step 2 pack seal (`--base-seal`) binds:
a supervised PASS of sealed importance whose freeze is the base step 1 freeze, whose imatrix is
the collection used here, and whose BF16 embedding the base carries. `--base-digest` records the
SHA-256 of that sealed instance, taken through a descriptor with the seal's stat identity. The
base file is read once, front to back, through one descriptor whose identity must equal the
seal's before and after, and the SHA-256 taken while it streams must equal the recorded one.

Every input file the swap reads is copied into a private snapshot when the swap starts, and
every later read uses the copy; the seal and digest copies must have the SHA-256 the caller
admitted. The calibration manifest and audit receipt are read only by the audit worker, at the
canonical paths it requires. Payloads are read only through descriptors that the source copy
receipt identifies.

Every written object's bytes are hashed as they are written, including the rebuilt router,
directory and floor objects. The output is published create-only under `--out` (a hard link,
after which the private name is removed), then reread through the descriptor that was opened on
the written file: every object must be in that ledger and match its hash. The receipt records
the stat identity of that verified instance; a packer seals the output only as that instance.
If verification or the receipt fails, `--out` is removed only while it still names this output.

Importance comes from the collection that the base campaign packed with: its own, or the one
its step 1 `collection.json` adopted. The new freeze is a step 1 freeze (`--freeze-dir`), or a
target map (`--target-map`, {"layer:expert": state}) applied to the base freeze, which writes the
derived freeze to `--freeze-dir` and is an unsealed experiment. A step 1 freeze that records a
`target_map` (a supervised derived campaign) must be exactly that map's derivation of this
swap's admitted base freeze and overlay. Record states per layer:
`native` (source MXFP4 overlay), `iq` (the layer codec: a cal1 core record or an extra) and
`dropped` (pruned). Core cal1 records cannot be dropped, and no record can take another IQ
codec, because the decomp format stores one IQ codec per layer. Every new IQ record must be an
IQ record of the collecting campaign, so that it has its own collected importance row.

The receipt binds its kind (a sealed adoption or an unsealed target map), the base identity and
SHA-256, the SHA-256 of every input snapshot (base seal, digest record, base step 1 files, new
freeze files, adoption record, collection freeze and overlay, source copy receipt, target map),
the imatrix copy that was audited and read, every changed record
with its old and new state and the SHA-256 of each new slice, every copied record's slice
SHA-256, every object's SHA-256 and the verified output identity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from tools.artifact.container import Artifact, ArtifactWriter, TensorSpec
from tools.artifact.geometry import encoded_size

from .inventory import LAYERS
from .pack_1214 import LLAMA, add_expert_inputs
from .pack_1214_delta import (
    BF16_EMBEDDING,
    EMBEDDING_NAME,
    IMATRIX,
    base_specs,
    check_decomp_selection,
    encode_iq,
    file_sha256,
    native_payloads,
    sealed_importance,
    write_iq2_control,
    write_routers,
)
from .profiles import (
    CONTIGUOUS,
    DECOMP,
    DECOMP_MIRROR_FLOOR,
    core_keep,
    directory_rows,
    down_codec,
    freeze_inventory,
    gate_up_codec,
    is_derived,
    object_spec,
    parse_native_keep,
    profile_specs,
    read_keep,
    validate_profile_directory,
)
from .source_copy import VerifiedSource, identity

CHUNK_BYTES = 16 << 20
PROGRESS_BYTES = 8 << 30
STATES = ("native", "iq", "dropped")
# Step 1 file names of a max-profile campaign.
FREEZE, NATIVE, KEEP, ADOPTED = "freeze.json", "native.json", "keep.json", "collection.json"
# Adoption record that a target-map swap derives beside its derived freeze.
DERIVED_RECORD = "swap-collection.json"
SEALED_IMPORTANCE = "sealed"
SHA256_HEX = frozenset("0123456789abcdef")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def sealed_base(seal_raw, digest_raw, base_freeze_raw):
    """Check the base's pack seal and digest record; return the seal and the sealed SHA-256.

    The seal is the base campaign's published step 2 verdict: a supervised PASS of sealed
    importance that binds the base step 1 freeze and the artifact instance by stat identity.
    The digest record binds those exact seal bytes and that identity to the instance's SHA-256.
    """
    seal = json.loads(seal_raw)
    digest = json.loads(digest_raw)
    if (
        seal.get("status") != "PASS"
        or seal.get("supervised") is not True
        or seal.get("importance", {}).get("kind") != SEALED_IMPORTANCE
    ):
        raise ValueError("base pack seal is not a supervised PASS of sealed importance")
    if seal.get("freeze_sha256") != sha256(base_freeze_raw):
        raise ValueError("base step 1 freeze is not the one its pack sealed")
    embedding = seal.get("embedding", {})
    if embedding.get("format") != BF16_EMBEDDING.format:
        raise ValueError("base pack seal does not bind a source BF16 embedding")
    if (
        set(digest) != {"verdict_sha256", "artifact", "sha256"}
        or digest["verdict_sha256"] != sha256(seal_raw)
        or digest["artifact"] != seal.get("artifact")
        or not (len(digest["sha256"]) == 64 and set(digest["sha256"]) <= SHA256_HEX)
    ):
        raise ValueError("base digest record does not bind this pack seal and instance")
    return seal, digest["sha256"]


class Snapshot:
    """Private copies of the swap's input files, and the SHA-256 of each copy.

    Every later read of an input uses its copy, so the receipt's digests are of the bytes that
    were checked and used. The collection's imatrix is copied by `sealed_importance`.
    """

    def __init__(self, directory):
        self.directory = directory
        self.directory.mkdir(mode=0o700)
        self.digests = {}

    def take(self, name, path):
        copy = self.directory / name
        data = path.read_bytes()
        with copy.open("xb") as stream:
            stream.write(data)
        self.digests[name] = sha256(data)
        return copy

    def tree(self, name, directory, names):
        """Copy the named files of `directory` that exist; return the copy's directory."""
        (self.directory / name).mkdir(mode=0o700)
        for file in names:
            if (directory / file).is_file():
                self.take(f"{name}/{file}", directory / file)
        return self.directory / name


def admit_inputs(args, work):
    """Snapshot the inputs, point `args` at the copies, and check the base seal and digest.

    The seal and digest record must be the exact bytes the caller admitted (`--base-seal-sha256`,
    `--base-digest-sha256`). Return the snapshot, the seal and the base's sealed SHA-256.

    The manifest and calibration audit receipt stay at their canonical paths: the audit worker
    accepts only those, binds the manifest to the receipt's bindings and the receipt's SHA-256
    to the sealed collection's worker receipt, and the swap reads neither file itself.
    """
    snapshot = Snapshot(work / "inputs")
    seal_path = snapshot.take("base-seal.json", args.base_seal)
    digest_path = snapshot.take("base-digest.json", args.base_digest)
    if (
        snapshot.digests["base-seal.json"] != args.base_seal_sha256
        or snapshot.digests["base-digest.json"] != args.base_digest_sha256
    ):
        raise ValueError("base seal or digest record differs from the admitted bytes")
    args.base_step1 = snapshot.tree("base-step1", args.base_step1, (FREEZE, NATIVE, ADOPTED))
    for option in (
        "collection_freeze",
        "collection_native_keep",
        "payload_source_receipt",
        "target_map",
        "adopted_collection",
    ):
        if (path := getattr(args, option)) is not None:
            setattr(args, option, snapshot.take(option.replace("_", "-") + ".json", path))
    seal, base_digest = sealed_base(
        seal_path.read_bytes(), digest_path.read_bytes(), (args.base_step1 / FREEZE).read_bytes()
    )
    return snapshot, seal, base_digest


def owned(path, fd):
    """Return whether `path` names, without following a link, the inode open as `fd`."""
    try:
        info = os.stat(path, follow_symlinks=False)
    except FileNotFoundError:
        return False
    mine = os.fstat(fd)
    return (info.st_dev, info.st_ino) == (mine.st_dev, mine.st_ino)


def record_states(core, keep, native):
    """Return {(layer, expert): state} for every kept record of a freeze."""
    states = {}
    for layer, (baseline, ids, overlay) in enumerate(zip(core, keep, native, strict=True)):
        if not set(overlay) <= set(ids) or not set(baseline) <= set(ids):
            raise ValueError(f"layer {layer}: keep must hold the cal1 core and the overlay")
        for expert in ids:
            states[layer, expert] = "native" if expert in overlay else "iq"
    return states


def apply_target_map(core, keep, native, targets):
    """Apply {"layer:expert": state} to a base freeze; return the new keep and overlay."""
    layers = [set(ids) for ids in keep]
    overlay = [set(ids) for ids in native]
    for key, state in targets.items():
        layer, expert = map(int, key.split(":"))
        if not (0 <= layer < len(keep) and 0 <= expert < 384):
            raise ValueError(f"{key}: no such routed record")
        if state not in STATES:
            raise ValueError(
                f"{key}: unsupported codec {state!r}; layer {layer} stores IQ records only at "
                f"{gate_up_codec(layer)}/{down_codec(layer)} (gate_up/down), so use 'iq', "
                "'native' or 'dropped'"
            )
        if state == "dropped" and expert in core[layer]:
            raise ValueError(f"{key}: cal1 core records cannot be dropped")
        layers[layer].discard(expert)
        overlay[layer].discard(expert)
        if state != "dropped":
            layers[layer].add(expert)
        if state == "native":
            overlay[layer].add(expert)
    return [sorted(ids) for ids in layers], [sorted(ids) for ids in overlay]


def derive_freeze(freeze_raw, freeze_sha256, native_raw, core, targets):
    """Return {name: bytes} of the freeze, overlay and keep that `targets` make of a base freeze.

    `freeze_raw` must be the base freeze its pack seal binds (`freeze_sha256`) and `native_raw`
    the overlay that freeze binds; the map is applied to exactly these buffers. The routed
    inventory fields are recomputed for the new keep and overlay, so a live startup readback can
    be checked against them; the base's fit provenance (`protection`, screen and Hot mirror
    floor) is kept, and `target_map` with `base_freeze_sha256` records the derivation. The bytes
    depend only on the inputs, so a sealed consumer can replay the derivation and compare.
    """
    if sha256(freeze_raw) != freeze_sha256:
        raise ValueError("base freeze is not the one its pack seal binds")
    frozen = json.loads(freeze_raw)
    if sha256(native_raw) != frozen["native_sha256"]:
        raise ValueError("base overlay is not the one its freeze binds")
    keep, native = apply_target_map(
        core, frozen["ordered_keep"], parse_native_keep(native_raw), targets
    )
    native_bytes = (json.dumps(native) + "\n").encode()
    keep_bytes = (
        json.dumps({"kept_experts": {str(i): ids for i, ids in enumerate(keep)}}) + "\n"
    ).encode()
    derived = dict(
        frozen,
        **freeze_inventory(core, keep, native),
        ordered_keep=keep,
        native_sha256=sha256(native_bytes),
        target_map=dict(sorted(targets.items())),
        base_freeze_sha256=freeze_sha256,
    )
    freeze_bytes = (json.dumps(derived, sort_keys=True) + "\n").encode()
    return {NATIVE: native_bytes, KEEP: keep_bytes, FREEZE: freeze_bytes}


def write_freeze(files, directory):
    """Create all files of `derive_freeze` in `directory`, or none of them.

    Every file is written in a private directory on the same filesystem first, then hard-linked
    create-only into place; if any name already exists, the names already linked are removed.
    """
    with tempfile.TemporaryDirectory(prefix=".freeze-", dir=directory) as staging:
        for name, data in files.items():
            with (Path(staging) / name).open("xb") as stream:
                stream.write(data)
        linked = []
        try:
            for name in files:
                os.link(Path(staging) / name, directory / name)
                linked.append(directory / name)
        except BaseException:
            for path in linked:
                path.unlink()
            raise


def check_lineage(recipient, base_freeze_raw, freeze_sha256, base_native_raw, core):
    """Require a derived recipient freeze to be its map's derivation of the admitted base.

    A recipient that records derive lineage is accepted only if replaying its `target_map` over
    the base freeze and overlay this swap admitted yields the recipient's exact freeze, overlay
    and keep bytes, which also pins its base digest, Hot mirror floor and inventory fields. A
    recipient with only part of that lineage is refused; one with none is a step 1 fit freeze.
    """
    frozen = json.loads(recipient[FREEZE])
    if not is_derived(frozen):
        return
    expected = derive_freeze(
        base_freeze_raw, freeze_sha256, base_native_raw, core, frozen["target_map"]
    )
    if expected != recipient:
        raise ValueError("derived freeze is not its target map applied to the admitted base")


def adoption_record(args, directory, importance):
    """Return the record that pins the base campaign's collection to the new freeze.

    The base campaign packed with its own collection, collected under the base freeze, or with
    the one its sealed step 1 `collection.json` adopted; the importance used here must be that
    same collection, and its imatrix must be the one the base pack seal names (`importance`).
    A sealed new campaign supplies its own step 1 record (`--adopted-collection`), which must
    name that collection and the new freeze. A target map derives the record into `directory`,
    beside its derived freeze. The packer checks its private snapshots against the record
    before reading importance.
    """
    base_freeze = args.base_step1 / FREEZE
    donor = dict(
        freeze_sha256=file_sha256(args.collection_freeze),
        native_sha256=file_sha256(args.collection_native_keep),
        imatrix_sha256=file_sha256(args.collection / IMATRIX),
    )
    if donor["imatrix_sha256"] != importance["imatrix_sha256"]:
        raise ValueError("collection imatrix is not the one the base pack sealed")
    if (adopted := args.base_step1 / ADOPTED).is_file():
        sealed = json.loads(adopted.read_bytes())
        if any(sealed[key] != value for key, value in donor.items()) or (
            sealed["recipient_freeze_sha256"] != file_sha256(base_freeze)
        ):
            raise ValueError("collection differs from the one the base campaign adopted")
    elif donor["freeze_sha256"] != file_sha256(base_freeze) or donor[
        "native_sha256"
    ] != file_sha256(args.base_step1 / NATIVE):
        raise ValueError("collection is not the base campaign's own")
    pinned = dict(donor, recipient_freeze_sha256=file_sha256(args.freeze))
    if args.adopted_collection is not None:
        record = json.loads(args.adopted_collection.read_bytes())
        if any(record[key] != value for key, value in pinned.items()):
            raise ValueError("the new campaign's step 1 record names another collection or freeze")
        return args.adopted_collection
    record = directory / DERIVED_RECORD
    with record.open("x") as stream:
        json.dump(pinned, stream, sort_keys=True)
    return record


def select_freeze(args):
    """Point the packer arguments at the new freeze; return its keep and parsed freeze."""
    args.freeze, args.native_keep = args.freeze_dir / FREEZE, args.freeze_dir / NATIVE
    frozen = json.loads(args.freeze.read_bytes())
    keep = read_keep(args.freeze_dir / KEEP, DECOMP)
    if keep != frozen["ordered_keep"] or file_sha256(args.native_keep) != frozen["native_sha256"]:
        raise ValueError("new freeze files are inconsistent")
    args.hot_mirror_min_bytes = frozen["hot_mirror_min_bytes"]
    return keep, frozen


class BaseStream:
    """Read the opened base descriptor once, front to back, hashing every byte including gaps."""

    def __init__(self, fd):
        self.fd = fd
        self.position = 0
        self.sha256 = hashlib.sha256()

    def read_exact(self, length):
        data = os.pread(self.fd, length, self.position)
        while len(data) < length:
            more = os.pread(self.fd, length - len(data), self.position + len(data))
            if not more:
                raise ValueError("base artifact is truncated")
            data += more
        self.sha256.update(data)
        self.position += length
        return data

    def skip_to(self, offset):
        if offset < self.position:
            raise ValueError("base reads must be monotone")
        while self.position < offset:
            self.read_exact(min(CHUNK_BYTES, offset - self.position))

    def chunks(self, offset, length):
        self.skip_to(offset)
        end = offset + length
        while self.position < end:
            yield self.read_exact(min(CHUNK_BYTES, end - self.position))

    def take(self, offset, length):
        self.skip_to(offset)
        return self.read_exact(length)

    def finish(self):
        while data := os.pread(self.fd, CHUNK_BYTES, self.position):
            self.sha256.update(data)
            self.position += len(data)
        return self.sha256.hexdigest()


class LedgerWriter:
    """Pass every payload to the artifact writer, recording the SHA-256 of what it received."""

    def __init__(self, writer):
        self.writer = writer
        self.objects = {}

    def write(self, name, payload):
        self.writer.write(name, self.hashed(name, payload))

    def hashed(self, name, payload):
        chunks = [payload] if isinstance(payload, (bytes, bytearray, memoryview)) else payload
        digest = hashlib.sha256()
        for chunk in chunks:
            digest.update(chunk)
            yield chunk
        self.objects[name] = digest.hexdigest()


def merged(stream, base, spec, ids, base_ids, fresh, layer, records):
    """Yield a plane's records in ascending ID order: base slices, else the next fresh slice."""
    size = encoded_size(spec.layout, spec.format, spec.shape) // spec.shape[0]
    start, base_slot = 0, {}
    if base_ids:
        obj = base.find(spec.name)
        expected = TensorSpec(spec.name, (len(base_ids), *spec.shape[1:]), spec.format, spec.layout)
        if object_spec(obj) != expected:
            raise ValueError(f"{spec.name}: base record layout differs")
        base_slot = {e: i for i, e in enumerate(base_ids)}
        start = base.payload_offset + obj.offset
    part = spec.name.rsplit("/", 1)[1]
    for expert in ids:
        if expert in base_slot:
            data = stream.take(start + base_slot[expert] * size, size)
        else:
            data = bytes(next(fresh))
            if len(data) != size:
                raise ValueError(f"layer {layer} expert {expert}: encoded slice has the wrong size")
        records[f"{layer}:{expert}/{part}"] = hashlib.sha256(data).hexdigest()
        yield data
    if next(fresh, None) is not None:
        raise ValueError(f"layer {layer}: unconsumed encoded records")


class Swap:
    """One swap: the opened inputs, and the object and slice hashes the receipt reports."""

    def __init__(self, args, work, base, native, reader, collected, recipe, stream, core):
        self.args, self.work, self.base, self.native = args, work, base, native
        self.reader, self.collected, self.recipe = reader, collected, recipe
        self.stream, self.core = stream, core
        self.records = {}

    def layer(self, writer, layer, ids, specs, natives, base_ids, base_natives):
        """Write one layer's profile objects in plan order, as `assemble` does."""
        extra, rows = directory_rows(self.core[layer], ids)
        iq = sorted(set(extra) - set(natives))
        if extra:
            writer.write(specs[0].name, np.asarray(extra, dtype="<i4").tobytes())
        specs = specs[int(bool(extra)) :]
        write_routers(writer, self.native, self.base, layer, ids, rows, specs)
        base_iq = sorted(set(base_ids) - set(self.core[layer]) - set(base_natives))
        if iq:
            encode = [e for e in iq if e not in base_iq]
            part, planes = None, ((), ())
            if encode:
                part, planes = encode_iq(
                    self.args,
                    self.native,
                    self.reader,
                    layer,
                    self.collected[layer],
                    encode,
                    self.work,
                    self.recipe,
                    specs[3:5],
                )
            for spec, fresh in zip(specs[3:5], planes, strict=True):
                slices = merged(
                    self.stream, self.base, spec, iq, base_iq, iter(fresh), layer, self.records
                )
                writer.write(spec.name, slices)
            if part is not None:
                part.unlink()
        if natives:
            if control := self.args.iq2_control:
                self.control(layer, natives, base_natives, control)
            native_spec, *planes = specs[-3:]
            writer.write(native_spec.name, np.asarray(natives, dtype="<i4").tobytes())
            encode = [e for e in natives if e not in base_natives]
            fresh = native_payloads(self.native, layer, encode)
            for spec, payloads in zip(planes, fresh, strict=True):
                slices = merged(
                    self.stream,
                    self.base,
                    spec,
                    natives,
                    base_natives,
                    iter(payloads),
                    layer,
                    self.records,
                )
                writer.write(spec.name, slices)

    def control(self, layer, natives, base_natives, control):
        """Copy an unchanged layer's diagnostic IQ2_XS control, or regenerate it in full."""
        name = f"layer-{layer:02d}"
        if natives == base_natives and self.args.base_iq2_control:
            for suffix in (".gguf", ".quant.log"):
                source = self.args.base_iq2_control / (name + suffix)
                (control / (name + suffix)).write_bytes(source.read_bytes())
        else:
            write_iq2_control(
                self.args,
                self.native,
                self.reader,
                layer,
                self.collected[layer],
                natives,
                self.work,
                self.recipe,
                control,
            )


def payload_source(args, work):
    """Read payloads only through descriptors that the source copy receipt identifies."""
    return VerifiedSource(args.payload_source_receipt, args.source, work / "source")


def swap(args):
    started = time.monotonic()
    with (
        tempfile.TemporaryDirectory(prefix="1214-swap-", dir=args.out.parent) as tmp,
        ExitStack() as stack,
    ):
        work = Path(tmp)
        snapshot, seal, base_digest = admit_inputs(args, work)
        # One buffer of each private copy serves the checks, the swap and any derivation.
        base_freeze_raw = (args.base_step1 / FREEZE).read_bytes()
        base_native_raw = (args.base_step1 / NATIVE).read_bytes()
        base_frozen = json.loads(base_freeze_raw)
        base_keep = base_frozen["ordered_keep"]
        base_native = parse_native_keep(base_native_raw)
        if sha256(base_freeze_raw) != seal["freeze_sha256"]:
            raise ValueError("base step 1 freeze is not the one its pack sealed")
        if sha256(base_native_raw) != base_frozen["native_sha256"]:
            raise ValueError("base overlay differs from the base freeze")
        with Artifact.open(args.cal1_base) as cal1:
            core = core_keep(cal1)
            # The base pack sealed the source BF16 embedding; the swap copies it.
            existing = [BF16_EMBEDDING if s.name == EMBEDDING_NAME else s for s in base_specs(cal1)]
        kind = "unsealed-target-map" if args.target_map else "sealed-adoption"
        # A target map's freeze and derived adoption record are built privately; they appear
        # at `--freeze-dir` only once the output and its receipt are published.
        visible = args.freeze_dir
        if args.target_map:
            if os.path.lexists(visible):
                raise ValueError("--freeze-dir of a target map must not exist")
            targets = json.loads(args.target_map.read_bytes())
            files = derive_freeze(
                base_freeze_raw, seal["freeze_sha256"], base_native_raw, core, targets
            )
            derived = work / "derived-freeze"
            derived.mkdir(mode=0o700)
            write_freeze(files, derived)
        frozen_dir = derived if args.target_map else visible
        args.freeze_dir = snapshot.tree("freeze", frozen_dir, (FREEZE, NATIVE, KEEP))
        keep, frozen = select_freeze(args)
        check_lineage(
            {name: (args.freeze_dir / name).read_bytes() for name in (NATIVE, KEEP, FREEZE)},
            base_freeze_raw,
            seal["freeze_sha256"],
            base_native_raw,
            core,
        )
        record = adoption_record(args, frozen_dir, seal["importance"])
        if record != args.adopted_collection:
            args.adopted_collection = snapshot.take("adopted-collection.json", record)
        reader, collected, recipe, overlay = sealed_importance(args, keep, DECOMP, work)
        # The private imatrix copy that was audited, checked against the record and read.
        imatrix_sha256 = file_sha256(work / "sealed-imatrix.gguf")
        torch.set_num_threads(args.threads)
        native = payload_source(args, work)
        output = work / "swapped.ninfer"
        # The base is the instance its step 2 pack seal binds: one descriptor, checked against
        # that identity before and after, serves both the mapped directory and the stream.
        base_fd = os.open(args.base, os.O_RDONLY | os.O_NOFOLLOW)
        stack.callback(os.close, base_fd)
        if identity(os.fstat(base_fd)) != seal["artifact"]:
            raise ValueError("base artifact is not the instance its pack seal binds")
        with Artifact.open(f"/proc/self/fd/{base_fd}") as base:
            if core_keep(base) != core:
                raise ValueError("base does not carry the canonical cal1 core")
            validate_profile_directory(base)
            check_decomp_selection(
                base, base_keep, base_native, base_frozen["hot_mirror_min_bytes"]
            )
            if [object_spec(o) for o in base.objects[: len(existing)]] != existing:
                raise ValueError("base inherited inventory differs from a full pack's")
            old = record_states(core, base_keep, base_native)
            new = record_states(core, keep, overlay)
            plan = [TensorSpec(DECOMP_MIRROR_FLOOR, (2,), "I32", CONTIGUOUS)]
            layers = []
            for layer, ids in enumerate(keep):
                extra, _ = directory_rows(core[layer], ids)
                natives = overlay[layer]
                native_extras = len(set(extra) & set(natives))
                specs = profile_specs(layer, DECOMP, len(ids), len(natives), native_extras)
                plan.extend(specs)
                layers.append(specs)
            stream = BaseStream(base_fd)
            run = Swap(args, work, base, native, reader, collected, recipe, stream, core)
            with ArtifactWriter(output, base.identity, existing + plan) as artifact_writer:
                writer = LedgerWriter(artifact_writer)
                # A supervising launcher treats a silent child as stalled, so report progress
                # through the copy of inherited objects, each layer and the verification.
                copied = 0
                for spec in existing:
                    obj = base.find(spec.name)
                    offset = base.payload_offset + obj.offset
                    writer.write(spec.name, stream.chunks(offset, obj.bytes))
                    if (copied + obj.bytes) // PROGRESS_BYTES != copied // PROGRESS_BYTES:
                        print(f"inherited objects: {(copied + obj.bytes) >> 30} GiB", flush=True)
                    copied += obj.bytes
                writer.write(DECOMP_MIRROR_FLOOR, args.hot_mirror_min_bytes.to_bytes(8, "little"))
                for layer, specs in enumerate(layers):
                    run.layer(
                        writer,
                        layer,
                        keep[layer],
                        specs,
                        overlay[layer],
                        base_keep[layer],
                        base_native[layer],
                    )
                    print(f"layer {layer}: written", flush=True)
            base_sha256 = stream.finish()
        if identity(os.fstat(base_fd)) != seal["artifact"]:
            raise ValueError("base artifact changed while it was streamed")
        if base_sha256 != base_digest:
            raise ValueError("streamed base differs from the SHA-256 its digest record binds")
        if writer.objects[EMBEDDING_NAME] != seal["embedding"]["sha256"]:
            raise ValueError("base embedding differs from the one its pack sealed")
        written = time.monotonic()
        print("output written; verifying it", flush=True)
        native.close()
        output_fd = os.open(output, os.O_RDONLY | os.O_NOFOLLOW)
        stack.callback(os.close, output_fd)
        # A hard link publishes create-only: it fails if `--out` exists and never replaces it.
        os.link(output, args.out)
        try:
            # Drop the private name now, so that no later removal changes the inode's ctime.
            output.unlink()
            output_identity = verify(output_fd, keep, overlay, args, writer.objects)
            if not owned(args.out, output_fd):
                raise ValueError("--out no longer names the verified output")
            moved = changed_records(old, new, run.records)
            receipt = dict(
                kind=kind,
                base_sha256=base_sha256,
                base_identity=seal["artifact"],
                inputs=dict(sorted(snapshot.digests.items())),
                imatrix_sha256=imatrix_sha256,
                collection=json.loads(args.adopted_collection.read_bytes()),
                target_map=frozen.get("target_map"),
                changed_records=moved,
                copied_records={
                    k: v
                    for k, v in sorted(run.records.items())
                    if k.split("/")[0] not in {f"{r['layer']}:{r['expert']}" for r in moved}
                },
                object_sha256=dict(sorted(writer.objects.items())),
                output_identity=output_identity,
                seconds=dict(
                    write=round(written - started, 1),
                    verify=round(time.monotonic() - written, 1),
                ),
            )
            staged = work / "swap-receipt.json"
            with staged.open("x") as receipt_stream:
                json.dump(receipt, receipt_stream, indent=1, sort_keys=True)
            if args.target_map:
                # `rename` refuses a non-empty existing directory and another filesystem.
                derived.rename(visible)
            os.link(staged, args.receipt)
        except BaseException:
            # Remove the published name only while it is still this output's; never another
            # file that took the name. A published derived freeze returns to the private work
            # directory.
            if owned(args.out, output_fd):
                args.out.unlink()
            if args.target_map and not derived.exists():
                visible.rename(derived)
            raise
    print(
        json.dumps(dict(changed=len(receipt["changed_records"]), seconds=receipt["seconds"])),
        flush=True,
    )


def changed_records(old, new, records):
    """List every record whose state changed, with the SHA-256 of each new slice (None if dropped)."""
    changed = []
    for key in sorted(set(old) | set(new)):
        before, after = old.get(key, "dropped"), new.get(key, "dropped")
        if before != after:
            slices = {p: records.get(f"{key[0]}:{key[1]}/{p}") for p in ("gate_up", "down")}
            changed.append(dict(layer=key[0], expert=key[1], old=before, new=after, **slices))
    return changed


def verify(fd, keep, overlay, args, objects):
    """Reread the output through `fd`; return the stat identity of that verified instance.

    The directory must be closed, the selection the new freeze's, and the objects exactly the
    written ones, each with the SHA-256 the writer received. The identity must be unchanged
    when the reread ends.
    """
    verified = identity(os.fstat(fd))
    with Artifact.open(f"/proc/self/fd/{fd}") as artifact:
        validate_profile_directory(artifact)
        check_decomp_selection(artifact, keep, overlay, args.hot_mirror_min_bytes)
        if [obj.name for obj in artifact.objects] != list(objects):
            raise ValueError("output objects differ from the written ones")
        for obj in artifact.objects:
            digest = hashlib.sha256()
            with artifact.payload(obj) as payload:
                for start in range(0, obj.bytes, CHUNK_BYTES):
                    digest.update(payload[start : start + CHUNK_BYTES])
            if digest.hexdigest() != objects[obj.name]:
                raise ValueError(f"{obj.name}: written payload differs from its hash")
    if identity(os.fstat(fd)) != verified:
        raise ValueError("output changed while it was verified")
    return verified


def prove_layer(args):
    """Compare a full single-layer IQ encode with encodes of a strided subset and one record.

    The subset (every `--prove-stride`th extra IQ record) must be a nonempty proper subset, so
    the comparison tests that a record's bytes do not depend on which records share its encode.
    """
    with Artifact.open(args.cal1_base) as cal1:
        core = core_keep(cal1)
    with tempfile.TemporaryDirectory(prefix="1214-swap-proof-", dir=args.out.parent) as tmp:
        work = Path(tmp)
        snapshot, seal, _ = admit_inputs(args, work)
        args.freeze_dir = snapshot.tree("freeze", args.freeze_dir, (FREEZE, NATIVE, KEEP))
        keep, _ = select_freeze(args)
        record = adoption_record(args, work, seal["importance"])
        if record != args.adopted_collection:
            args.adopted_collection = snapshot.take("adopted-collection.json", record)
        reader, collected, recipe, overlay = sealed_importance(args, keep, DECOMP, work)
        torch.set_num_threads(args.threads)
        native = payload_source(args, work)
        layer = args.prove_layer
        ids, natives = keep[layer], overlay[layer]
        extra, _ = directory_rows(core[layer], ids)
        iq = sorted(set(extra) - set(natives))
        native_extras = len(set(extra) & set(natives))
        specs = profile_specs(layer, DECOMP, len(ids), len(natives), native_extras)
        first = int(bool(extra)) + 3
        iq_specs = specs[first : first + 2]

        def encode(records):
            part, planes = encode_iq(
                args, native, reader, layer, collected[layer], records, work, recipe, iq_specs
            )
            slices = [[bytes(s) for s in plane] for plane in planes]
            part.unlink()
            return slices

        subset = iq[:: args.prove_stride]
        if not 0 < len(subset) < len(iq):
            raise ValueError(f"layer {layer}: stride {args.prove_stride} is not a proper subset")
        single = [next(e for e in iq if e not in subset)]
        full = encode(iq)
        index = {e: i for i, e in enumerate(iq)}
        equal = all(
            split[p][j] == full[p][index[e]]
            for records in (subset, single)
            for split in [encode(records)]
            for p in range(2)
            for j, e in enumerate(records)
        )
        native.close()
    print(
        json.dumps(
            dict(
                layer=layer,
                codecs=[gate_up_codec(layer), down_codec(layer)],
                records=len(iq),
                subset=len(subset),
                single=single[0],
                equal=equal,
            )
        )
    )
    if not equal:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("cal1-base", "source", "out", "collection", "manifest", "audit-receipt"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--collection-freeze", required=True, type=Path)
    parser.add_argument("--collection-native-keep", required=True, type=Path)
    parser.add_argument("--base-step1", required=True, type=Path, help="base campaign's step 1")
    parser.add_argument("--freeze-dir", required=True, type=Path, help="new freeze's step 1 files")
    parser.add_argument("--base", type=Path, help="sealed base superset")
    parser.add_argument(
        "--base-seal", required=True, type=Path, help="base campaign's published step 2 verdict"
    )
    parser.add_argument(
        "--base-digest", required=True, type=Path, help="SHA-256 record of the sealed instance"
    )
    parser.add_argument("--base-seal-sha256", required=True, help="admitted seal bytes' SHA-256")
    parser.add_argument("--base-digest-sha256", required=True, help="admitted digest's SHA-256")
    parser.add_argument("--base-iq2-control", type=Path)
    parser.add_argument("--target-map", type=Path, help="derive --freeze-dir from the base freeze")
    parser.add_argument("--adopted-collection", type=Path, help="the new campaign's step 1 record")
    parser.add_argument("--unsealed-experiment", action="store_true")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--payload-source-receipt", required=True, type=Path)
    parser.add_argument("--iq2-control", type=Path)
    parser.add_argument("--quantizer", type=Path, default=LLAMA / "build-cpu/bin/llama-quantize")
    add_expert_inputs(parser)
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--prove-layer", type=int)
    parser.add_argument("--prove-stride", type=int, default=3)
    args = parser.parse_args()
    args.profile = DECOMP.name
    args.weighted_importance = None
    if (args.target_map is not None) != args.unsealed_experiment:
        parser.error("a target map is an unsealed experiment and requires its flag")
    if (args.adopted_collection is None) == (args.target_map is None) and args.prove_layer is None:
        parser.error("a swap packs either a sealed freeze with its record or a target map")
    if args.prove_layer is not None:
        if args.target_map:
            parser.error("--prove-layer reads an existing freeze")
        if not 0 <= args.prove_layer < LAYERS or args.prove_stride < 2:
            parser.error(f"--prove-layer must be 0..{LAYERS - 1} and --prove-stride at least 2")
        prove_layer(args)
        return
    if not (args.base and args.receipt):
        parser.error("a swap needs --base and --receipt")
    for path in (args.out, args.receipt):
        if path.exists():
            raise FileExistsError(path)
    if args.iq2_control:
        args.iq2_control.mkdir(mode=0o700)
    swap(args)


if __name__ == "__main__":
    main()
