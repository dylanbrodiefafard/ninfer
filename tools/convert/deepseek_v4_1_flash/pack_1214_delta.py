"""Append a 1214 profile, quantizing only its candidate-calibrated extra records."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import gguf
import numpy as np
import torch

from tools.artifact.container import Artifact, ArtifactWriter, TensorSpec
from tools.artifact.ggml_layouts import encode_iq_lane_tiles_plane, mxfp4_e2m1_segments
from tools.artifact.numeric import decode_e2m1_word
from tools.reference.deepseek_v4_1_flash.extras_audit_1214 import (
    IMATRIX,
    MAX_RECIPE,
    MIN_EXPERT_ROWS,
    RECIPE,
)

from . import mxb3_encode, vq4_encode
from .append_dspark import inventory as dspark_inventory
from .convert import check_block_scales, gate_up_lane_plane
from .inventory import EXPERTS, HIDDEN, INTERMEDIATE, VOCAB
from .pack_1214 import LLAMA, PIN, PROJ, Q, Source, convert_layer, layer_spec, write
from .profiles import (
    CODE,
    CODECS,
    CONTIGUOUS,
    DECOMP,
    DECOMP_MIRROR_FLOOR,
    PROFILES,
    closed_base_specs,
    core_keep,
    directory_rows,
    layer_prefix,
    profile_specs,
    read_keep,
    read_native_keep,
    router_stride,
    validate_profile_directory,
)
from .profiles import (
    native_ids as packed_native_ids,
)
from .source_copy import VerifiedSource

EMBEDDING_NAME = "text/token_embedding"
SOURCE_EMBEDDING = "embed.weight"
BF16_EMBEDDING = TensorSpec(EMBEDDING_NAME, (VOCAB, HIDDEN), "BF16", CONTIGUOUS)
MAX_PRIOR_ROWS = 128
PLANE_PROJECTIONS = {"gate_up": ("gate", "up"), "down": ("down",)}


def source_embedding_descriptor(source):
    desc = source.descriptor(SOURCE_EMBEDDING)
    if desc.dtype != "BF16" or tuple(desc.shape) != BF16_EMBEDDING.shape:
        raise ValueError(f"{SOURCE_EMBEDDING}: expected source BF16 {BF16_EMBEDDING.shape}")
    return desc


def audited_row_count(args, keep, imatrix, *, freeze=None, native_path=None, hot_floor=None):
    """Verify the sealed collection against the frozen campaign that gathered it.

    `keep`, `freeze`, `native_path` and `hot_floor` describe that collecting campaign, which is
    the packed campaign itself unless the pack adopts another campaign's sealed collection.
    """
    verifier = "max_audit_1214.py" if args.profile == DECOMP.name else "extras_audit_1214.py"
    worker = Path(__file__).resolve().parents[2] / "reference/deepseek_v4_1_flash" / verifier
    authority = Path(__file__).resolve().parents[4] / "deepseek-1214-measure"
    return int(
        subprocess.check_output(
            [
                str(authority / "out/tmp-measure/.venv/bin/python3.11"),
                str(worker),
                *(
                    str(p.absolute())
                    for p in (
                        args.audit_receipt,
                        args.source,
                        args.manifest,
                        args.collection,
                        imatrix,
                    )
                ),
                *(
                    [
                        "--freeze",
                        str((freeze or args.freeze).absolute()),
                        "--native-keep",
                        str(native_path.absolute()),
                        "--hot-mirror-min-bytes",
                        str(args.hot_mirror_min_bytes if hot_floor is None else hot_floor),
                    ]
                    if args.profile == DECOMP.name
                    else []
                ),
            ],
            cwd=authority,
            env={**os.environ, "PYTHONPATH": str(authority)},
            input=json.dumps(keep),
            text=True,
        )
    )


def routed_importance(tensors, name, columns, keep, extras, *, prior_rows=0, unobserved=False):
    """GGUF collector row order is the receipt's selected source IDs, not cal1 order.

    `keep` is the collecting campaign's ordered keep. With `unobserved`, a requested record the
    collection never routed receives zero observations, so its importance is the layer prior
    alone. The caller must explicitly opt in to this recipe for unobserved records.
    """
    sums, counts = (tensors[name + suffix] for suffix in (".in_sum2", ".counts"))
    if (
        sums.tensor_type != Q.F32
        or counts.tensor_type != Q.F32
        or sums.data.shape != (len(keep), columns)
        or counts.data.shape != (len(keep),)
    ):
        raise ValueError(f"{name}: incompatible candidate collector shape")
    slots = {source: row for row, source in enumerate(keep)}
    missing = [e for e in extras if e not in slots]
    if missing and not (unobserved and prior_rows):
        raise ValueError(f"{name}: {len(missing)} records have no collected importance")
    square = np.zeros((len(extras), columns), dtype=np.float32)
    n = np.zeros(len(extras), dtype=np.float32)
    observed = [i for i, e in enumerate(extras) if e in slots]
    take = [slots[extras[i]] for i in observed]
    square[observed], n[observed] = sums.data[take], counts.data[take]
    if prior_rows:
        full_square, full_n = sums.data, counts.data
        if (
            not np.isfinite(full_square).all()
            or not np.isfinite(full_n).all()
            or (full_square < 0).any()
            or (full_n < 0).any()
            or np.any((full_n == 0) & full_square.any(axis=1))
            or full_n.sum(dtype=np.float64) == 0
        ):
            raise ValueError(f"{name}: invalid layer prior statistics")
        mean = full_square.sum(axis=0, dtype=np.float64) / full_n.sum(dtype=np.float64)
        if not mean.any():
            raise ValueError(f"{name}: zero layer prior")
        return (square + prior_rows * mean).astype(np.float32), n + prior_rows
    if (
        not np.isfinite(square).all()
        or not np.isfinite(n).all()
        or (square < 0).any()
        or np.any(~square.any(axis=1))
        or np.any(n < MIN_EXPERT_ROWS)
        or np.any(n != np.floor(n))
    ):
        raise ValueError(f"{name}: invalid or insufficient profile extras observations")
    return square, n


def collected_tensors(reader, layer):
    """The collector's tensors by name, after checking the layer's row counts: every projection
    counts the same rows, six routes for each audited one."""
    tensors = {t.name: t for t in reader.tensors}
    counted_rows = reader.fields["imatrix.chunk_size"].contents()
    support = None
    for projection in PROJ:
        name = f"blk.{layer}.ffn_{projection}_exps.weight"
        counts = tensors[name + ".counts"].data
        if (
            not np.isfinite(counts).all()
            or (counts < 0).any()
            or np.any(counts != np.floor(counts))
            or counts.sum(dtype=np.float64) != 6 * counted_rows
            or (support is not None and not np.array_equal(counts, support))
        ):
            raise ValueError(f"{name}: support does not match the audited six-route population")
        support = counts
    return tensors


def select_imatrix(
    reader, layer, keep, extras, path, recipe, *, unobserved=False, projections=tuple(PROJ)
):
    """Stage collector rows for the requested projections without renormalizing their sums."""
    tensors = collected_tensors(reader, layer)
    writer = gguf.GGUFWriter(path=None, arch="imatrix")
    writer.add_array("imatrix.datasets", [recipe])
    writer.add_uint32("imatrix.chunk_count", 1)
    writer.add_uint32("imatrix.chunk_size", reader.fields["imatrix.chunk_size"].contents())
    spec = layer_spec(layer, len(extras), False)
    for projection in PROJ:
        name = f"blk.{layer}.ffn_{projection}_exps.weight"
        if projection in projections:
            square, counts = routed_importance(
                tensors,
                name,
                spec[name][1][0],
                keep,
                extras,
                prior_rows=MAX_PRIOR_ROWS if recipe == MAX_RECIPE else 0,
                unobserved=unobserved,
            )
            writer.add_tensor(name + ".in_sum2", square if len(extras) > 1 else square[0])
            writer.add_tensor(name + ".counts", counts)
    write(writer, path)


def router_payload(source, layer, keep, part, stride):
    if part == "gate":
        name, dtype, shape, word = "weight", "BF16", (384, HIDDEN), "<u2"
    else:
        name, dtype, shape, word = "bias", "F32", (384,), "<u4"
    name = f"layers.{layer}.ffn.gate.{name}"
    descriptor = source.descriptor(name)
    if descriptor.dtype != dtype or tuple(descriptor.shape) != shape:
        raise ValueError(f"{name}: expected {dtype} {shape}")
    raw = source.raw(name).view(word).reshape(shape)
    out = np.zeros((stride, *shape[1:]), dtype=word)
    out[: len(keep)] = raw[keep]
    values = out.view("<f4") if part == "bias" else (out.astype("<u4") << 16).view("<f4")
    if not np.isfinite(values).all():
        raise ValueError(f"{name}: nonfinite selected router word")
    return out


def iq_plane_payloads(tensors, layer, count, part, fmt):
    """Yield one lane-tile plane per slot from quantized GGUF blocks, without requantizing."""

    def blocks(projection, slot, rows, cols):
        t = tensors[f"blk.{layer}.ffn_{projection}_exps.weight"]
        q = Q[fmt.removeprefix("GGML_")]
        shape = tuple(int(n) for n in t.shape)
        if t.tensor_type != q or shape not in ((cols, rows, count), (cols, rows, count, 1)):
            raise ValueError(f"{t.name}: unexpected profile delta shape or codec")
        out = t.data.reshape(count, rows, cols // 256, -1)[slot]
        check_block_scales(out.reshape(-1, out.shape[-1]), q.name, t.name)
        return out

    for slot in range(count):
        if part == "gate_up":
            g = blocks("gate", slot, INTERMEDIATE, HIDDEN)
            u = blocks("up", slot, INTERMEDIATE, HIDDEN)
            yield memoryview(gate_up_lane_plane(g, u, fmt))
        elif part == "down":
            yield memoryview(
                encode_iq_lane_tiles_plane(blocks("down", slot, HIDDEN, INTERMEDIATE), fmt)
            )
        else:
            raise ValueError(f"invalid routed plane: {part}")


def layer_payloads(path, layer, count, gate_up_spec, down_spec):
    tensors = {t.name: t for t in gguf.GGUFReader(path).tensors}
    return (
        iq_plane_payloads(tensors, layer, count, "gate_up", gate_up_spec.format),
        iq_plane_payloads(tensors, layer, count, "down", down_spec.format),
    )


def encode_iq_planes(args, source, reader, layer, keep, ids, part, codec, work, metadata):
    """Yield only one selected IQ plane per ID, using the sealed max-profile recipe.

    The caller owns the scratch directory (one batch per directory) and shared metadata file.
    An ID outside the collecting keep has zero observed rows and gets the pooled layer prior.
    """
    projections = PLANE_PROJECTIONS[part]
    importance = work / "importance.gguf"
    select_imatrix(
        reader, layer, keep, ids, importance, MAX_RECIPE, unobserved=True, projections=projections
    )
    try:
        path = convert_layer(
            args,
            source,
            layer,
            ids,
            work,
            False,
            metadata,
            imatrix=importance,
            routed_only=True,
            routed_codec=CODECS[codec].llama_type,
            projections=projections,
        )
    except subprocess.CalledProcessError as error:
        log = (work / f"layer-{layer:02d}.quant.log").read_text()
        raise ValueError(f"cal1 CPU quantizer failed for {layer}:{part}:{codec}: {log}") from error
    tensors = {t.name: t for t in gguf.GGUFReader(path).tensors}
    yield from iq_plane_payloads(tensors, layer, len(ids), part, CODECS[codec].format)


def source_mxfp4_words(source, layer, expert, matrix):
    """The checkpoint's E2M1 code bytes ``[N, K / 2]`` and E8M0 words ``[N, K / 32]``."""
    n, k = (HIDDEN, INTERMEDIATE) if matrix == "w2" else (INTERMEDIATE, HIDDEN)
    stem = f"layers.{layer}.ffn.experts.{expert}.{matrix}"
    arrays = []
    for part, dtype, columns in (("weight", "I8", k // 2), ("scale", "F8_E8M0", k // 32)):
        name = stem + "." + part
        descriptor = source.descriptor(name)
        if descriptor.dtype != dtype or tuple(descriptor.shape) != (n, columns):
            raise ValueError(f"{name}: invalid native MXFP4 plane")
        arrays.append(source.raw(name).view(np.uint8).reshape(n, columns))
    return arrays


def source_mxfp4(source, layer, expert, matrix):
    """Lossless layout change of the checkpoint E2M1 codes and E8M0 words."""
    return mxfp4_e2m1_segments(*source_mxfp4_words(source, layer, expert, matrix))


def mxfp4_values(codes, scales):
    """The FP32 values of `source_mxfp4_words`: E2M1 times 2^(scale - 127), exact."""
    values = np.array([decode_e2m1_word(word) for word in range(16)], dtype=np.float32)
    pairs = np.stack((np.tile(values, 16), np.repeat(values, 16)), axis=-1)  # by code byte
    power = np.ldexp(np.float32(1), scales.astype(np.int32) - 127)
    rows = pairs[codes].reshape(*scales.shape, 32) * power[..., None]
    return rows.reshape(len(codes), -1)


def encode_book_planes(source, reader, layer, keep, ids, part, format_name, encode, table=None):
    """Yield one plane per ID in a book-coded format: ``encode(codes, scales, importance)`` gives a
    matrix's row segments from the checkpoint's MXFP4 words, ``table`` ends each plane, with the importance rows and prior of
    the sealed max-profile recipe (those of `encode_iq_planes`)."""
    tensors = collected_tensors(reader, layer)
    projections = PLANE_PROJECTIONS[part]
    importance = {
        projection: routed_importance(
            tensors,
            f"blk.{layer}.ffn_{projection}_exps.weight",
            INTERMEDIATE if projection == "down" else HIDDEN,
            keep,
            ids,
            prior_rows=MAX_PRIOR_ROWS,
            unobserved=True,
        )[0]
        for projection in projections
    }
    for row, expert in enumerate(ids):
        segments = [
            encode(
                *source_mxfp4_words(source, layer, expert, PROJ[projection]),
                importance[projection][row],
            )
            for projection in projections
        ]
        if part == "gate_up":
            yield memoryview(gate_up_lane_plane(*segments, format_name, table))
        else:
            yield memoryview(encode_iq_lane_tiles_plane(*segments, format_name, table))


def encode_mxb3_planes(source, reader, layer, keep, ids, part):
    return encode_book_planes(
        source, reader, layer, keep, ids, part, "MXB3_BOOK64", mxb3_encode.encode
    )


def encode_vq4_planes(source, reader, layer, keep, ids, part, format_name, *, threads, factor=None):
    """``factor`` turns on the error feedback of `vq4_encode.encode` for inputs with that factor."""

    def encode(codes, scales, importance):
        values = mxfp4_values(codes, scales)
        return vq4_encode.encode(values, importance, format_name, threads=threads, factor=factor)

    books = vq4_encode.PRODUCERS[format_name].books
    return encode_book_planes(source, reader, layer, keep, ids, part, format_name, encode, books)


def native_plane(source, layer, expert, part):
    """Return source E2M1/UE8M0 bytes in lane tiles; only bit positions change."""
    if part == "gate_up":
        gate, up = (source_mxfp4(source, layer, expert, p) for p in ("w1", "w3"))
        plane = gate_up_lane_plane(gate, up, "MXFP4_E2M1")
    elif part == "down":
        plane = encode_iq_lane_tiles_plane(source_mxfp4(source, layer, expert, "w2"), "MXFP4_E2M1")
    else:
        raise ValueError(f"invalid routed plane: {part}")
    return memoryview(plane)


def native_payloads(source, layer, ids):
    def planes(part):
        for expert in ids:
            yield native_plane(source, layer, expert, part)

    return planes("gate_up"), planes("down")


def base_specs(artifact):
    companion = (
        [entry.spec for entry in dspark_inventory()]
        if any(obj.name.startswith("dspark/") for obj in artifact.objects)
        else []
    )
    return closed_base_specs(artifact, companion)


def chunks(payload):
    for start in range(0, len(payload), 16 << 20):
        # The writer can retain its current chunk in an exception traceback.
        yield payload[start : start + (16 << 20)].tobytes()


def sealed_importance(args, keep, profile, work):
    """Snapshot and audit the sealed collection; return its reader, order, recipe and overlay.

    `collected` is the collecting campaign's ordered keep, by which importance rows are read.
    The pinned CPU quantizer is checked here because every caller encodes with it.
    """
    # Verify the private snapshot the quantizer will use, not a caller-owned pathname.
    imatrix = work / "sealed-imatrix.gguf"
    shutil.copyfile(args.collection / IMATRIX, imatrix)
    recipe = RECIPE if profile == CODE else MAX_RECIPE
    native_path = None
    if profile == DECOMP:
        native_path = work / "sealed-native.json"
        native_path.write_bytes(args.native_keep.read_bytes())
    overlay = read_native_keep(native_path)
    collected = keep
    if args.collection_freeze is None:
        counted_rows = audited_row_count(args, keep, imatrix, native_path=native_path)
    else:
        # The sealed collection belongs to another frozen campaign. Verify it against that
        # campaign's private snapshots, then read importance rows by source ID in its order.
        frozen = work / "collection-freeze.json"
        frozen.write_bytes(args.collection_freeze.read_bytes())
        collected_native = work / "collection-native.json"
        collected_native.write_bytes(args.collection_native_keep.read_bytes())
        recipient = work / "recipient-freeze.json"
        recipient.write_bytes(args.freeze.read_bytes())
        adopted = json.loads(frozen.read_bytes())
        collected = adopted["ordered_keep"]
        check_adoption(
            json.loads(args.adopted_collection.read_bytes()) if args.adopted_collection else None,
            frozen,
            collected_native,
            imatrix,
            recipient,
            keep,
            native_path,
            args.hot_mirror_min_bytes,
        )
        counted_rows = audited_row_count(
            args,
            collected,
            imatrix,
            freeze=frozen,
            native_path=collected_native,
            hot_floor=adopted["hot_mirror_min_bytes"],
        )
    if args.weighted_importance is not None:
        imatrix, counted_rows = weighted_importance(
            args.weighted_importance, imatrix, counted_rows, work
        )
    reader = gguf.GGUFReader(imatrix)
    if (
        reader.fields["general.architecture"].contents() != "imatrix"
        or reader.fields["imatrix.datasets"].contents() != [recipe]
        or reader.fields["imatrix.chunk_count"].contents() != 1
        or reader.fields["imatrix.chunk_size"].contents() != counted_rows
    ):
        raise ValueError("imatrix metadata does not describe the audited collection")
    require_cal1_quantizer(args.quantizer)
    return reader, collected, recipe, overlay


def pack(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    profile = next(p for p in PROFILES if p.name == args.profile)
    if control := getattr(args, "iq2_control", None):
        control.mkdir(mode=0o700)
    keep = read_keep(args.keep, profile)
    with tempfile.TemporaryDirectory(prefix=f"1214-{profile.name}-", dir=args.out.parent) as tmp:
        work = Path(tmp)
        reader, collected, recipe, overlay = sealed_importance(args, keep, profile, work)
        torch.set_num_threads(args.threads)
        # The audit binds the canonical checkpoint; payload bytes may come from a verified copy.
        native = (
            VerifiedSource(args.payload_source_receipt, args.source, work / "source")
            if args.payload_source_receipt
            else Source(args.source)
        )
        output = work / "assembled.ninfer"
        with Artifact.open(args.base) as base:
            assemble(args, base, native, reader, keep, collected, output, profile, recipe, overlay)
        with Artifact.open(output) as assembled:
            validate_profile_directory(assembled)
            if profile == DECOMP:
                check_decomp_selection(assembled, keep, overlay, args.hot_mirror_min_bytes)
        if args.payload_source_receipt:
            native.close()  # Every copy file must still be the hashed instance.
        os.link(output, args.out)  # Atomic create-only publication, on the same filesystem.


def require_cal1_quantizer(quantizer):
    if (
        subprocess.check_output(["git", "-C", LLAMA, "rev-parse", "HEAD"], text=True).strip() != PIN
        or quantizer.resolve() != (LLAMA / "build-cpu/bin/llama-quantize").resolve()
    ):
        raise ValueError(f"profile extras require the cal1 CPU quantizer at {PIN}")


def weighted_importance(directory, sealed, sealed_rows, work):
    """Snapshot a reweighting of the audited sealed imatrix; return it and its row count.

    `turn_weighted_imatrix_1214.py` proved the recollected partitions reproduce `sealed` before
    writing O + w T. Its receipt must name the snapshot audited here, and its row count must be
    the audited count with the anchor weight changed from the sealed weight to w.
    """
    receipt = json.loads((directory / "turn-weighted.receipt.json").read_bytes())
    snapshot = work / "weighted-imatrix.gguf"
    shutil.copyfile(directory / "imatrix-turn-weighted.gguf", snapshot)
    rows = (
        sealed_rows
        + (receipt["turn_weight"] - receipt["sealed_turn_weight"]) * receipt["turn_rows"]
    )
    if (
        receipt["sealed_imatrix_sha256"] != file_sha256(sealed)
        or receipt["imatrix_sha256"] != file_sha256(snapshot)
        or receipt["imatrix_rows"] != rows
    ):
        raise ValueError("weighted importance does not derive from the audited collection")
    return snapshot, rows


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_adoption(record, donor_freeze, donor_native, imatrix, recipient, keep, native, floor):
    """Check an adopted collection against the recipient selection, pinned when sealed.

    A sealed campaign's step 1 record (`record`) binds the donor's freeze, overlay and imatrix
    digests together with the recipient freeze; the private snapshots audited and packed here
    must carry exactly those bytes. An unsealed experiment has no record. Either way, the packed
    keep, overlay and Hot floor must be the recipient freeze's, and every recipient IQ record
    must be an IQ record of the donor, so each has its own collected importance row.
    """
    frozen = json.loads(recipient.read_bytes())
    donor = json.loads(donor_freeze.read_bytes())
    donor_overlay = read_native_keep(donor_native)
    if record is not None and (
        file_sha256(donor_freeze) != record["freeze_sha256"]
        or file_sha256(donor_native) != record["native_sha256"]
        or file_sha256(imatrix) != record["imatrix_sha256"]
        or file_sha256(recipient) != record["recipient_freeze_sha256"]
    ):
        raise ValueError("adopted collection snapshots differ from the step 1 record")
    overlay = read_native_keep(native)
    if (
        keep != frozen["ordered_keep"]
        or file_sha256(native) != frozen["native_sha256"]
        or floor != frozen["hot_mirror_min_bytes"]
    ):
        raise ValueError("packed selection differs from the adopted recipient freeze")
    for layer, (ids, natives, observed, donor_natives) in enumerate(
        zip(keep, overlay, donor["ordered_keep"], donor_overlay, strict=True)
    ):
        if not set(ids) - set(natives) <= set(observed) - set(donor_natives):
            raise ValueError(f"layer {layer}: a recipient IQ record is not a donor IQ record")


def check_decomp_selection(artifact, keep, overlay, hot_floor):
    if int.from_bytes(artifact.payload(DECOMP_MIRROR_FLOOR), "little", signed=True) != hot_floor:
        raise ValueError("packed Hot mirror floor differs from the frozen campaign")
    for layer, ids in enumerate(keep):
        rows = np.frombuffer(
            bytes(artifact.payload(layer_prefix(layer) + "router/decomp/rows")), "<i4"
        )
        if (
            rows[::3].tolist() != ids
            or packed_native_ids(artifact, layer, DECOMP) != overlay[layer]
        ):
            raise ValueError(
                f"layer {layer}: packed router or MXFP4 overlay differs from the frozen campaign"
            )


def write_routers(writer, native, base, layer, ids, rows, specs):
    """Write the profile's router rows, gate and bias; `base` must carry the cal1 router."""
    writer.write(specs[0].name, rows.tobytes())
    for spec, name in zip(specs[1:3], ("gate", "bias"), strict=True):
        data = router_payload(native, layer, ids, name, router_stride(len(ids)))
        width = data.dtype.itemsize * (HIDDEN if name == "gate" else 1)
        with base.payload(layer_prefix(layer) + "router/" + name) as baseline:
            for source_id, slot, row in rows:
                if (
                    slot < EXPERTS
                    and data[row].tobytes() != baseline[slot * width : (slot + 1) * width]
                ):
                    raise ValueError(
                        f"layer {layer}: source router {name}[{source_id}] differs from cal1"
                    )
        writer.write(spec.name, data.tobytes())


def encode_iq(args, native, reader, layer, collected, iq, work, recipe, iq_specs):
    """Quantize `iq` (sorted source IDs) at the layer codec; return the GGUF and per-slot planes.

    llama-quantize encodes each expert slice of the 3D tensor from that expert's own source
    weights and imatrix row only, so a record's bytes do not depend on which other records are
    encoded with it. The caller unlinks the returned GGUF after consuming both planes.
    """
    importance = work / f"importance-{layer}.gguf"
    select_imatrix(reader, layer, collected, iq, importance, recipe)
    part = convert_layer(
        args,
        native,
        layer,
        iq,
        work,
        False,
        work / "metadata.gguf",
        imatrix=importance,
        routed_only=True,
    )
    importance.unlink()
    return part, layer_payloads(part, layer, len(iq), *iq_specs)


def write_iq2_control(args, native, reader, layer, collected, native_ids, work, recipe, control):
    """Write the diagnostic IQ2_XS copies of a layer's source MXFP4 overlay into `control`."""
    comparison = work / f"control-{layer}.gguf"
    # A protected record absent from an adopted collection has no observed rows; its
    # diagnostic control uses the collector's layer prior alone.
    select_imatrix(reader, layer, collected, native_ids, comparison, recipe, unobserved=True)
    convert_layer(
        args,
        native,
        layer,
        native_ids,
        control,
        False,
        work / "metadata.gguf",
        imatrix=comparison,
        routed_only=True,
        routed_codec="IQ2_XS",
    )
    comparison.unlink()


def assemble(args, base, native, reader, keep, collected, output, profile, recipe, native_keep):
    work = output.parent
    core = core_keep(base)
    existing = base_specs(base)
    embedding = None
    if args.source_bf16_embedding:
        embedding = source_embedding_descriptor(native)
        existing = [BF16_EMBEDDING if s.name == EMBEDDING_NAME else s for s in existing]
    existing_names = {spec.name for spec in existing}
    new = []
    if profile == DECOMP:
        new.append(TensorSpec(DECOMP_MIRROR_FLOOR, (2,), "I32", CONTIGUOUS))
    selections = []
    for layer, ids in enumerate(keep):
        extra, rows = directory_rows(core[layer], ids)
        native_ids = native_keep[layer]
        if not set(native_ids) <= set(ids):
            raise ValueError(f"layer {layer}: source MXFP4 IDs are not selected")
        iq = sorted(set(extra) - set(native_ids))
        layer_specs = profile_specs(layer, profile, len(ids), len(native_ids), len(extra) - len(iq))
        if any(spec.name in existing_names for spec in layer_specs):
            raise ValueError(f"base already contains the {profile.name} profile")
        new.extend(layer_specs)
        selections.append((extra, iq, native_ids, rows, layer_specs))
    with ArtifactWriter(output, base.identity, existing + new) as writer:
        for spec in existing:
            if embedding is not None and spec.name == EMBEDDING_NAME:
                writer.write(spec.name, chunks(memoryview(embedding.mmap_bytes()).cast("B")))
            else:
                with base.payload(spec.name) as payload:
                    writer.write(spec.name, chunks(payload))
        if profile == DECOMP:
            writer.write(DECOMP_MIRROR_FLOOR, args.hot_mirror_min_bytes.to_bytes(8, "little"))
        for layer, (ids, (extra, iq, native_ids, rows, layer_specs)) in enumerate(
            zip(keep, selections, strict=True)
        ):
            if extra:
                writer.write(layer_specs[0].name, np.asarray(extra, dtype="<i4").tobytes())
            specs = layer_specs[int(bool(extra)) :]
            write_routers(writer, native, base, layer, ids, rows, specs)
            if iq:
                part, planes = encode_iq(
                    args, native, reader, layer, collected[layer], iq, work, recipe, specs[3:5]
                )
                for spec, plane in zip(specs[3:5], planes, strict=True):
                    writer.write(spec.name, plane)
                part.unlink()
            if native_ids:
                if control := getattr(args, "iq2_control", None):
                    write_iq2_control(
                        args,
                        native,
                        reader,
                        layer,
                        collected[layer],
                        native_ids,
                        work,
                        recipe,
                        control,
                    )
                native_spec, *planes = specs[-3:]
                writer.write(native_spec.name, np.asarray(native_ids, dtype="<i4").tobytes())
                for spec, payload in zip(
                    planes, native_payloads(native, layer, native_ids), strict=True
                ):
                    writer.write(spec.name, payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("base", "source", "keep", "out"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--profile", choices=[p.name for p in PROFILES], default=CODE.name)
    for option in ("collection", "manifest", "audit-receipt"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--hot-mirror-min-bytes", type=int)
    parser.add_argument("--native-keep", type=Path, help="40-row selected source MXFP4 overlay")
    parser.add_argument("--freeze", type=Path, help="sealed decomp campaign inputs")
    parser.add_argument(
        "--collection-freeze",
        type=Path,
        help="frozen inputs of the decomp campaign whose sealed collection is adopted",
    )
    parser.add_argument(
        "--collection-native-keep", type=Path, help="that campaign's source MXFP4 overlay"
    )
    parser.add_argument(
        "--weighted-importance",
        type=Path,
        help="unsealed experiment: turn_weighted_imatrix_1214.py output over the collection",
    )
    parser.add_argument(
        "--unsealed-experiment",
        action="store_true",
        help="required with --weighted-importance or an adoption without a step 1 record",
    )
    parser.add_argument(
        "--adopted-collection",
        type=Path,
        help="step 1 record that pins the adopted donor snapshots and this freeze",
    )
    parser.add_argument(
        "--payload-source-receipt",
        type=Path,
        help="source_copy.py receipt; payloads are read from its proven copy of --source",
    )
    parser.add_argument(
        "--source-bf16-embedding", action="store_true", help="replace the shared token embedding"
    )
    parser.add_argument(
        "--iq2-control", type=Path, help="diagnostic-only IQ2_XS copies of the overlay"
    )
    parser.add_argument("--quantizer", type=Path, default=LLAMA / "build-cpu/bin/llama-quantize")
    parser.add_argument("--threads", type=int, choices=range(1, 17), default=8)
    args = parser.parse_args()
    if args.profile == CODE.name:
        if (
            args.hot_mirror_min_bytes is not None
            or args.native_keep is not None
            or args.iq2_control
            or args.freeze
            or args.source_bf16_embedding
            or args.collection_freeze
            or args.weighted_importance
        ):
            parser.error("code does not select a Hot mirror floor or source-precision tensors")
    elif (
        not (args.freeze and args.native_keep)
        or args.hot_mirror_min_bytes is None
        or not 0 <= args.hot_mirror_min_bytes < 1 << 63
    ):
        parser.error(
            "decomp requires --freeze, --native-keep and a nonnegative --hot-mirror-min-bytes"
        )
    if (args.collection_freeze is None) != (args.collection_native_keep is None):
        parser.error("an adopted collection needs its freeze and native overlay")
    if args.adopted_collection is not None and args.collection_freeze is None:
        parser.error("an adoption record needs the adopted freeze and native overlay")
    # Sealed campaigns pin adoption with a step 1 record and never reweight; an adoption
    # without a record, or any reweighting, is an unsealed experiment and must say so.
    unsealed = args.weighted_importance is not None or (
        args.collection_freeze is not None and args.adopted_collection is None
    )
    if unsealed != args.unsealed_experiment or (
        args.weighted_importance is not None and args.adopted_collection is not None
    ):
        parser.error(
            "reweighted importance or unrecorded adoption is an unsealed experiment, "
            "never a sealed campaign"
        )
    pack(args)


if __name__ == "__main__":
    main()
