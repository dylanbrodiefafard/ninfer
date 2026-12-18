"""Append a 1214 profile, quantizing only its candidate-calibrated extra records."""

from __future__ import annotations

import argparse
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
from tools.artifact.ggml_layouts import encode_iq_lane_tiles_plane
from tools.reference.deepseek_v4_1_flash.extras_audit_1214 import IMATRIX, RECIPE, digest

from .append_dspark import inventory as dspark_inventory
from .convert import check_block_scales, gate_up_lane_plane
from .inventory import EXPERTS, HIDDEN, INTERMEDIATE
from .pack_1214 import LLAMA, PIN, Q, Source, convert_layer, layer_spec, write
from .profiles import (
    CODE,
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
    router_stride,
    validate_profile_directory,
)

MIN_EXPERT_ROWS = 32
DECOMP_RECIPE = "1214-decomp-counted-llama-collector-unweighted-down-v1"


def audited_row_count(args, keep, imatrix):
    worker = (
        Path(__file__).resolve().parents[2] / "reference/deepseek_v4_1_flash/extras_audit_1214.py"
    )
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
            ],
            cwd=authority,
            env={**os.environ, "PYTHONPATH": str(authority)},
            input=json.dumps(keep),
            text=True,
        )
    )


def routed_importance(tensors, name, columns, keep, extras):
    """GGUF collector row order is the receipt's selected source IDs, not cal1 order."""
    sums, counts = (tensors[name + suffix] for suffix in (".in_sum2", ".counts"))
    if (
        sums.tensor_type != Q.F32
        or counts.tensor_type != Q.F32
        or sums.data.shape != (len(keep), columns)
        or counts.data.shape != (len(keep),)
    ):
        raise ValueError(f"{name}: incompatible candidate collector shape")
    slots = {source: row for row, source in enumerate(keep)}
    take = [slots[e] for e in extras]
    square, n = sums.data[take], counts.data[take]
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


def select_imatrix(reader, layer, keep, extras, path, recipe):
    tensors = {t.name: t for t in reader.tensors}
    writer = gguf.GGUFWriter(path=None, arch="imatrix")
    writer.add_array("imatrix.datasets", [recipe])
    writer.add_uint32("imatrix.chunk_count", 1)
    counted_rows = reader.fields["imatrix.chunk_size"].contents()
    writer.add_uint32("imatrix.chunk_size", counted_rows)
    support = None
    for name, (_, dims) in layer_spec(layer, len(extras), False).items():
        if name.endswith("_exps.weight"):
            square, counts = routed_importance(tensors, name, dims[0], keep, extras)
            full_counts = tensors[name + ".counts"].data
            if (
                not np.isfinite(full_counts).all()
                or (full_counts < 0).any()
                or np.any(full_counts != np.floor(full_counts))
                or full_counts.sum(dtype=np.float64) != 6 * counted_rows
                or (support is not None and not np.array_equal(full_counts, support))
            ):
                raise ValueError(f"{name}: support does not match the audited six-route population")
            support = full_counts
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


def layer_payloads(path, layer, count, gate_up_spec, down_spec):
    tensors = {t.name: t for t in gguf.GGUFReader(path).tensors}

    def blocks(part, slot, rows, cols, fmt):
        t = tensors[f"blk.{layer}.ffn_{part}_exps.weight"]
        q = Q[fmt.removeprefix("GGML_")]
        shape = tuple(int(n) for n in t.shape)
        if t.tensor_type != q or shape not in ((cols, rows, count), (cols, rows, count, 1)):
            raise ValueError(f"{t.name}: unexpected profile delta shape or codec")
        out = t.data.reshape(count, rows, cols // 256, -1)[slot]
        check_block_scales(out.reshape(-1, out.shape[-1]), q.name, t.name)
        return out

    def gate_up():
        fmt = gate_up_spec.format
        for slot in range(count):
            g = blocks("gate", slot, INTERMEDIATE, HIDDEN, fmt)
            u = blocks("up", slot, INTERMEDIATE, HIDDEN, fmt)
            yield memoryview(gate_up_lane_plane(g, u, fmt))

    def down():
        fmt = down_spec.format
        for slot in range(count):
            yield memoryview(
                encode_iq_lane_tiles_plane(blocks("down", slot, HIDDEN, INTERMEDIATE, fmt), fmt)
            )

    return gate_up(), down()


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


def decomp_row_count(args, keep, imatrix):
    # The calibration producer binds the actual shard inventory and the ordered keep used
    # for collection. The imatrix itself labels rows only by local ordinal.
    receipt = json.loads(args.imatrix_receipt.read_text())
    index_path = args.source / "model.safetensors.index.json"
    shards = sorted(set(json.loads(index_path.read_text())["weight_map"].values()))
    expected = {
        "checkpoint": "1214",
        "recipe": DECOMP_RECIPE,
        "index_sha256": digest(index_path),
        "shards": {name: shard_identity(args.source / name) for name in shards},
        "imatrix_sha256": digest(imatrix),
        "kept_experts": keep,
    }
    rows = receipt.pop("counted_rows", None)
    if type(rows) is not int or rows <= 0 or receipt != expected:
        raise ValueError("decomp imatrix receipt does not bind the source, keep, recipe and stats")
    return rows


def shard_identity(path):
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def pack(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    profile = next(p for p in PROFILES if p.name == args.profile)
    keep = read_keep(args.keep, profile)
    with tempfile.TemporaryDirectory(prefix=f"1214-{profile.name}-", dir=args.out.parent) as tmp:
        work = Path(tmp)
        # Verify the private snapshot the quantizer will use, not a caller-owned pathname.
        imatrix = work / "sealed-imatrix.gguf"
        if profile == CODE:
            shutil.copyfile(args.collection / IMATRIX, imatrix)
            recipe = RECIPE
            counted_rows = audited_row_count(args, keep, imatrix)
        else:
            shutil.copyfile(args.imatrix, imatrix)
            recipe = DECOMP_RECIPE
            counted_rows = decomp_row_count(args, keep, imatrix)
        reader = gguf.GGUFReader(imatrix)
        if (
            reader.fields["general.architecture"].contents() != "imatrix"
            or reader.fields["imatrix.datasets"].contents() != [recipe]
            or reader.fields["imatrix.chunk_count"].contents() != 1
            or reader.fields["imatrix.chunk_size"].contents() != counted_rows
        ):
            raise ValueError("imatrix metadata does not describe the audited collection")
        if (
            subprocess.check_output(["git", "-C", LLAMA, "rev-parse", "HEAD"], text=True).strip()
            != PIN
            or args.quantizer.resolve() != (LLAMA / "build-cpu/bin/llama-quantize").resolve()
        ):
            raise ValueError(f"profile extras require the cal1 CPU quantizer at {PIN}")
        torch.set_num_threads(args.threads)
        native = Source(args.source)
        output = work / "assembled.ninfer"
        with Artifact.open(args.base) as base:
            assemble(args, base, native, reader, keep, output, profile, recipe)
        with Artifact.open(output) as assembled:
            validate_profile_directory(assembled)
        os.link(output, args.out)  # Atomic create-only publication, on the same filesystem.


def assemble(args, base, native, reader, keep, output, profile, recipe):
    work = output.parent
    core = core_keep(base)
    existing = base_specs(base)
    existing_names = {spec.name for spec in existing}
    new = []
    if profile == DECOMP:
        new.append(TensorSpec(DECOMP_MIRROR_FLOOR, (2,), "I32", CONTIGUOUS))
    selections = []
    for layer, ids in enumerate(keep):
        extra, rows = directory_rows(core[layer], ids)
        layer_specs = profile_specs(layer, profile, len(ids))
        if any(spec.name in existing_names for spec in layer_specs):
            raise ValueError(f"base already contains the {profile.name} profile")
        new.extend(layer_specs)
        importance = None
        if extra:
            importance = work / f"importance-{layer}.gguf"
            select_imatrix(reader, layer, ids, extra, importance, recipe)
        selections.append((extra, rows, layer_specs, importance))
    with ArtifactWriter(output, base.identity, existing + new) as writer:
        for spec in existing:
            with base.payload(spec.name) as payload:
                writer.write(spec.name, chunks(payload))
        if profile == DECOMP:
            writer.write(DECOMP_MIRROR_FLOOR, args.hot_mirror_min_bytes.to_bytes(8, "little"))
        for layer, (ids, (extra, rows, layer_specs, importance)) in enumerate(
            zip(keep, selections, strict=True)
        ):
            if extra:
                writer.write(layer_specs[0].name, np.asarray(extra, dtype="<i4").tobytes())
            specs = layer_specs[int(bool(extra)) :]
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
            if importance is not None:
                part = convert_layer(
                    args,
                    native,
                    layer,
                    extra,
                    work,
                    False,
                    work / "metadata.gguf",
                    imatrix=importance,
                    routed_only=True,
                )
                importance.unlink()
                for spec, planes in zip(
                    specs[3:], layer_payloads(part, layer, len(extra), *specs[3:]), strict=True
                ):
                    writer.write(spec.name, planes)
                part.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("base", "source", "keep", "out"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--profile", choices=[p.name for p in PROFILES], default=CODE.name)
    for option in ("collection", "manifest", "audit-receipt", "imatrix", "imatrix-receipt"):
        parser.add_argument("--" + option, type=Path)
    parser.add_argument("--hot-mirror-min-bytes", type=int)
    parser.add_argument("--quantizer", type=Path, default=LLAMA / "build-cpu/bin/llama-quantize")
    parser.add_argument("--threads", type=int, choices=range(1, 17), default=8)
    args = parser.parse_args()
    code_inputs = (args.collection, args.manifest, args.audit_receipt)
    decomp_inputs = (args.imatrix, args.imatrix_receipt, args.hot_mirror_min_bytes)
    if args.profile == CODE.name:
        if not all(code_inputs) or any(value is not None for value in decomp_inputs):
            parser.error("code requires --collection, --manifest and --audit-receipt only")
    elif (
        any(code_inputs)
        or any(value is None for value in decomp_inputs)
        or not 0 <= args.hot_mirror_min_bytes < 1 << 63
    ):
        parser.error("decomp requires --imatrix, --imatrix-receipt and --hot-mirror-min-bytes")
    pack(args)


if __name__ == "__main__":
    main()
