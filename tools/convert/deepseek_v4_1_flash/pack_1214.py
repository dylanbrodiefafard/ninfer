"""Pack native 1214 into Coder-layout text GGUFs on CPU using pinned llama.cpp.

Put that checkout and its gguf-py directory on PYTHONPATH. A calibrated build requires the
collector GGUF and the actual keep list used to collect it; shape alone cannot establish order.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import gguf
import numpy as np
import torch
from conversion import deepseek41
from conversion.base import LazyTorchTensor
from gguf.utility import SafetensorsLocal

from . import iq_encode
from .convert import read_kept_experts
from .expert_inputs import LayerInputs
from .gguf import GgufModel, read_shard
from .inventory import (
    DATA_METADATA,
    EXPECTED_METADATA,
    EXPERTS,
    LAYERS,
    check_metadata,
    check_tensors,
    expected_gguf_tensors,
)

LLAMA = Path(deepseek41.__file__).resolve().parents[1]
PIN = "e2dd959dea2a65f86019e6e99ad0c593d58eded1"
STEM = "DeepSeek-V4.1-Flash-1214-Coder-layout-IQ2_XXS"
TABLE = "per_layer_token_embd.weight"
EXPECTED = expected_gguf_tensors()
Q = gguf.GGMLQuantizationType
ROUTER = ("ffn.gate.weight", "ffn.gate.bias", "ffn.gate.bias_vl")
PROJ = {"gate": "w1", "up": "w3", "down": "w2"}
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
ROOTS = ("embed.weight", "norm.weight", "head.weight")


class Source:
    def __init__(self, directory: Path):
        self.directory = directory
        self.index = json.loads((directory / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.headers = {}

    def descriptor(self, name):
        path = self.directory / self.index[name]
        if path not in self.headers:
            self.headers[path] = SafetensorsLocal(path).tensors
        return self.headers[path][name]

    def raw(self, name):
        desc = self.descriptor(name)
        return desc.mmap_bytes().reshape(*desc.shape, -1)


class LayerExport(deepseek41.DeepseekV41Model):
    """Use upstream tensor conversion; index only one selected text layer and optional roots."""

    model_arch = gguf.MODEL_ARCH.DEEPSEEK41

    def __init__(self, source, layer, keep, path, roots, *, routed_only, projections):
        self.source = source
        self.layer = layer
        self.keep = keep
        self.roots = roots
        self.routed_only = routed_only
        self.projections = projections
        super().__init__(source.directory, gguf.LlamaFileType.MOSTLY_BF16, path)
        if self.block_count != LAYERS or self.hparams["n_routed_experts"] != 384:
            raise ValueError("unexpected source geometry")
        self.hparams["n_routed_experts"] = EXPERTS

    def index_tensors(self, remote_hf_model_id=None):
        if remote_hf_model_id is not None:
            raise ValueError("only the local checkpoint is supported")
        prefix = f"layers.{self.layer}."
        names = list(ROOTS) if self.roots else []
        if not self.routed_only:
            names.extend(
                n
                for n in self.source.index
                if n.startswith(prefix)
                and not n.startswith((prefix + "ffn.experts.", prefix + "engram.embed."))
            )
        pairs = [(n, n) for n in names]
        pairs.extend(
            (f"{prefix}ffn.experts.{j}.{p}.{s}", f"{prefix}ffn.experts.{e}.{p}.{s}")
            for j, e in enumerate(self.keep)
            for p in (PROJ[projection] for projection in self.projections)
            for s in ("weight", "scale")
        )

        def loader(alias, original):
            desc = self.source.descriptor(original)
            if alias.removeprefix(prefix) in ROUTER:

                def gather():
                    tensor = LazyTorchTensor.to_eager(LazyTorchTensor.from_local_tensor(desc))
                    return tensor.index_select(0, torch.tensor(self.keep, dtype=torch.long))

                return gather
            return lambda: LazyTorchTensor.from_local_tensor(desc)

        return {alias: loader(alias, original) for alias, original in pairs}

    def generate_extra_tensors(self):
        for projection in self.projections:
            key = gguf.MODEL_TENSOR[f"FFN_{projection.upper()}_EXP"]
            self._write_mxfp4_experts(self.layer, PROJ[projection], key, n_expert=len(self.keep))
        return ()

    def tensor_force_quant(self, _name, new_name, _bid, _n_dims):
        codec = EXPECTED[new_name][0]
        return Q.F32 if codec == "F32" else Q.BF16


def stage(label, start, *paths):
    size = sum(p.stat().st_size for p in paths)
    print(f"{label}: {time.monotonic() - start:.2f} s, {size:,} file bytes", flush=True)


def write(writer, path):
    writer.write_header_to_file(path=path)
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=False)
    writer.close()


def split_keys(writer, index):
    writer.add_uint16("split.no", index)
    writer.add_uint16("split.count", 6)
    writer.add_int32("split.tensors.count", len(EXPECTED))


def compatible_metadata(writer, source_kv):
    # Preserve upstream wire types; only framing/file type are assigned by this packager.
    framing = {
        "split.no",
        "split.count",
        "split.tensors.count",
        "general.file_type",
        "general.name",
    }
    allowed = set(EXPECTED_METADATA) | DATA_METADATA | {"general.name", "tokenizer.chat_template"}
    writer.kv_data[0].update({k: v for k, v in source_kv.items() if k in allowed - framing})
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_IQ2_XXS)
    writer.add_name("DeepSeek-V4.1-Flash-1214 (Coder layout; llama.cpp quantization)")
    split_keys(writer, 0)


def flat_imatrix(path, spec):
    # GGUF imatrix input: one squared activation sum of 1 per column and retained expert.
    writer = gguf.GGUFWriter(path=None, arch="imatrix")
    writer.add_array("imatrix.datasets", ["uniform-dry-run-not-calibrated"])
    writer.add_uint32("imatrix.chunk_count", 1)
    writer.add_uint32("imatrix.chunk_size", 1)
    for name, (cols, experts) in imatrix_shapes(spec).items():
        writer.add_tensor(name + ".in_sum2", np.ones((experts, cols), dtype=np.float32))
        writer.add_tensor(name + ".counts", np.ones(experts, dtype=np.float32))
    write(writer, path)


def imatrix_shapes(spec):
    return {name: (ne[0], ne[2]) for name, (_, ne) in spec.items() if name.endswith("_exps.weight")}


def check_imatrix(path):
    """Check collector format and coverage; the GGUF does not encode source expert IDs."""
    reader = gguf.GGUFReader(path)
    if reader.fields["general.architecture"].contents() != "imatrix":
        raise ValueError(f"{path}: expected a llama.cpp GGUF imatrix")
    tensors = {t.name: t for t in reader.tensors}
    for name, (cols, experts) in imatrix_shapes(EXPECTED).items():
        for suffix, shape in ((".in_sum2", (experts, cols)), (".counts", (experts,))):
            t = tensors.get(name + suffix)
            if t is None or t.tensor_type != Q.F32 or t.data.shape != shape:
                raise ValueError(
                    f"{path}: missing or incompatible {name}{suffix}; expected F32 {shape}"
                )
            if not np.isfinite(t.data).all() or (t.data < 0).any():
                raise ValueError(f"{path}: invalid statistics in {name}{suffix}")


def layer_spec(layer, count, roots):
    spec = {}
    for name, (codec, full_ne) in EXPECTED.items():
        if name.startswith(f"blk.{layer}."):
            routed = name.endswith(
                ("_exps.weight", "ffn_gate_inp.weight", "exp_probs_b.bias", "exp_probs_b_vl.bias")
            )
            spec[name] = (codec, (*full_ne[:-1], count) if routed else full_ne)
        elif roots and not name.startswith("blk.") and name != TABLE:
            spec[name] = (codec, full_ne)
    return spec


def canonical_tensor(tensor, spec):
    codec, ne = spec[tensor.name]
    # The pinned C quantizer writes all four ggml dimensions even for vectors.
    if tensor.type_name != codec or tensor.ne not in (ne, ne + (1,) * (4 - len(ne))):
        raise ValueError(f"{tensor.name}: {(tensor.type_name, tensor.ne)} != {(codec, ne)}")
    return replace(tensor, ne=ne)


def require_inventory(path, spec):
    shard = read_shard(path, 0)
    if {t.name for t in shard.tensors} != spec.keys() or len(shard.tensors) != len(spec):
        raise ValueError(f"{path}: tensor names differ from the expected layer inventory")
    return replace(shard, tensors=tuple(canonical_tensor(t, spec) for t in shard.tensors))


def raw_tensor(path, offset, shape):
    return np.memmap(path, dtype=np.uint8, mode="r", offset=offset, shape=shape)


def spot(source, layer, keep, shard, packed_path):
    """Independent HF nibble/scale decode, exact check of the MXFP4 staging, then IQ error."""
    packed = {t.name: t for t in gguf.GGUFReader(packed_path).tensors}
    for tensor in shard.tensors:
        if tensor.name.endswith(("ffn_gate_inp.weight", "exp_probs_b.bias", "exp_probs_b_vl.bias")):
            suffix = (
                "ffn.gate.weight"
                if "gate_inp" in tensor.name
                else "ffn.gate.bias_vl"
                if "_vl" in tensor.name
                else "ffn.gate.bias"
            )
            original = source.raw(f"layers.{layer}.{suffix}")[np.asarray(keep)]
            got = raw_tensor(shard.path, tensor.file_offset, original.shape)
            np.testing.assert_array_equal(got, original)
    for projection, source_name in PROJ.items():
        name = f"blk.{layer}.ffn_{projection}_exps.weight"
        if name not in packed:
            continue
        tensor = next(t for t in shard.tensors if t.name == name)
        cols, rows, count = tensor.ne
        qt = Q[tensor.type_name]
        row_bytes = gguf.quant_shape_to_byte_shape((cols,), qt)[0]
        errors, reference, predictions = [], [], []
        for j in sorted({0, count // 2, count - 1}):
            base = f"layers.{layer}.ffn.experts.{keep[j]}.{source_name}"
            for r in (0, rows // 2, rows - 1):
                b = source.raw(base + ".weight")[r].reshape(-1)
                scale = source.raw(base + ".scale")[r].reshape(-1)
                codes = np.empty(cols, np.uint8)
                codes[::2], codes[1::2] = b & 15, b >> 4
                ref = np.ldexp(E2M1[codes], np.repeat(scale.astype(np.int32) - 127, 32))
                np.testing.assert_array_equal(
                    gguf.dequantize(packed[name].data[j, r], Q.MXFP4), ref
                )
                data = raw_tensor(
                    shard.path, tensor.file_offset + (j * rows + r) * row_bytes, (row_bytes,)
                )
                out = gguf.dequantize(data, qt)
                if not np.isfinite(out).all():
                    raise ValueError(f"{name}: non-finite IQ output at expert {j} row {r}")
                reference.append(ref.astype(np.float64))
                predictions.append(out.astype(np.float64))
                errors.append(predictions[-1] - reference[-1])
        a, b, err = map(np.concatenate, (reference, predictions, errors))
        cosine = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        rel_rmse = np.linalg.norm(err) / np.linalg.norm(a)
        print(
            f"{name} {qt.name}: {len(errors)} rows, MXFP4 exact; relative RMSE={rel_rmse:.4f}, cosine={cosine:.4f}",
            flush=True,
        )
        if not cosine > 0.5 or not rel_rmse < 1:
            raise ValueError(f"{name}: sampled IQ rows do not track selected source rows")


def verify_delta_staging(source, layer, keep, path, projections):
    """Invert the MXFP4 input bytes for every extra, independently of upstream repacking."""
    reader = gguf.GGUFReader(path)
    tensors = {t.name: t for t in reader.tensors}
    for name in projections:
        projection = PROJ[name]
        tensor = tensors[f"blk.{layer}.ffn_{name}_exps.weight"]
        for slot, expert in enumerate(keep):
            blocks = tensor.data[slot].reshape(tensor.data.shape[1], -1, 17)
            q = blocks[..., 1:]
            base = f"layers.{layer}.ffn.experts.{expert}.{projection}"
            want = source.raw(base + ".weight").reshape(*blocks.shape[:-1], 16).view(np.uint8)
            np.testing.assert_array_equal(q[..., :16:2] & 15 | (q[..., 1:16:2] << 4), want[..., :8])
            np.testing.assert_array_equal(
                q[..., :16:2] >> 4 | (q[..., 1:16:2] & 240), want[..., 8:]
            )
            np.testing.assert_array_equal(
                blocks[..., 0], source.raw(base + ".scale").reshape(blocks.shape[:-1])
            )


def importance_rows(tensors, name):
    """Mean squared input per slice and column, as llama-quantize reads its GGUF imatrix."""
    sums, counts = (tensors[name + suffix].data for suffix in (".in_sum2", ".counts"))
    sums, counts = np.atleast_2d(sums), counts.reshape(-1, 1)
    return np.divide(sums, counts, out=np.ones_like(sums), where=counts > 0)


def source_matrix(source, layer, expert, matrix):
    """FP32 weights of one MXFP4 expert matrix of the checkpoint."""
    base = f"layers.{layer}.ffn.experts.{expert}.{matrix}"
    packed = source.raw(base + ".weight").view(np.uint8)
    packed = packed.reshape(len(packed), -1)
    codes = np.stack((packed & 15, packed >> 4), axis=-1).reshape(len(packed), -1)
    scales = source.raw(base + ".scale").view(np.uint8).reshape(len(packed), -1)
    return np.ldexp(E2M1[codes], np.repeat(scales.astype(np.int32) - 127, 32, axis=1))


def feedback_blocks(source, layer, expert, projections, importance, inputs, threads):
    """Blocks of an expert's routed matrices, encoded for the least error of its output.

    `projections` maps "gate", "up" and "down" to their codecs and `importance` to the mean square
    of each input column.
    """
    gate, up = (source_matrix(source, layer, expert, PROJ[name]) for name in ("gate", "up"))
    for name, codec in projections.items():
        if name == "down":
            rows = source_matrix(source, layer, expert, PROJ[name])
            factor = inputs.down_factor(expert, gate, up)
        else:
            rows, factor = gate if name == "gate" else up, inputs.gate_up
        yield name, iq_encode.encode(codec, rows, importance[name], factor, threads=threads)


def replace_routed(source, layer, keep, copied, output, spec, imatrix, inputs, threads):
    """Write `copied` to `output` with its routed MXFP4 experts encoded with error feedback."""
    importance = {t.name: t for t in gguf.GGUFReader(imatrix).tensors}
    names = {
        projection: f"blk.{layer}.ffn_{projection}_exps.weight"
        for projection in PROJ
        if spec.get(f"blk.{layer}.ffn_{projection}_exps.weight", ("",))[0] in iq_encode.CODECS
    }
    codecs = {projection: spec[name][0] for projection, name in names.items()}
    weights = {projection: importance_rows(importance, name) for projection, name in names.items()}
    # The writer consumes all tensors at the end, so the planes wait on disk.
    with tempfile.TemporaryFile(dir=output.parent) as spool:
        planes, offset = {}, 0
        for projection, name in names.items():
            shape = gguf.quant_shape_to_byte_shape(spec[name][1][::-1], Q[codecs[projection]])
            planes[projection] = offset, shape
            offset += int(np.prod(shape))
        spool.truncate(offset)
        for slot, expert in enumerate(keep):
            own = {projection: rows[slot] for projection, rows in weights.items()}
            for projection, blocks in feedback_blocks(
                source, layer, expert, codecs, own, inputs, threads
            ):
                spool.seek(planes[projection][0] + slot * blocks.nbytes)
                spool.write(blocks)
        spool.flush()
        encoded = {
            names[projection]: np.memmap(spool, np.uint8, "r", start, shape)
            for projection, (start, shape) in planes.items()
        }
        writer = gguf.GGUFWriter(path=None, arch="deepseek41")
        for tensor in gguf.GGUFReader(copied).tensors:
            data, qt = tensor.data, tensor.tensor_type
            if tensor.name in encoded:
                data, qt = encoded[tensor.name], Q[spec[tensor.name][0]]
            writer.add_tensor(tensor.name, data, raw_dtype=qt)
        write(writer, output)


def convert_layer(
    args,
    source,
    layer,
    keep,
    folder,
    roots,
    metadata_path,
    *,
    imatrix,
    routed_only=False,
    routed_codec=None,
    projections=tuple(PROJ),
):
    """Quantize one layer, or just the requested routed projections with explicit importance."""
    final = folder / f"layer-{layer:02d}.gguf"
    spec = layer_spec(layer, len(keep), roots)
    if routed_only:
        if imatrix is None or roots:
            raise ValueError("routed-only packing requires explicit importance and no dense roots")
        names = {f"blk.{layer}.ffn_{projection}_exps.weight" for projection in projections}
        spec = {name: (routed_codec or spec[name][0], spec[name][1]) for name in sorted(names)}
    elif routed_codec is not None or projections != tuple(PROJ):
        raise ValueError("projection or codec overrides require routed-only packing")
    if final.exists():
        require_inventory(final, spec)
        return final
    with tempfile.TemporaryDirectory(prefix=f"stage-{layer:02d}-", dir=folder) as staging:
        work = Path(staging)
        inter, quantized = work / "pruned.gguf", work / "quantized.gguf"
        start = time.monotonic()
        model = LayerExport(
            source, layer, keep, inter, roots, routed_only=routed_only, projections=projections
        )
        model.prepare_tensors()
        writer = model.gguf_writer
        if not metadata_path.exists():
            model.prepare_metadata(vocab_only=False)
            header = gguf.GGUFWriter(path=None, arch="deepseek41")
            compatible_metadata(header, writer.kv_data[0])
            temporary = metadata_path.with_suffix(".partial")
            write(header, temporary)
            check_metadata([read_shard(temporary, 0).metadata])
            temporary.replace(metadata_path)
        # Reuse the checked 1214 hyperparameters (including Engram addressing constants).
        # llama-quantize does not need the tokenizer or any Engram rows.
        model_kv = gguf.GGUFReader(metadata_path).fields
        writer.kv_data[0].clear()
        for key, field in model_kv.items():
            if key.startswith("deepseek41.") or key == "general.architecture":
                writer.add_key_value(key, field.contents(), *field.types)
        writer.add_file_type(gguf.LlamaFileType.MOSTLY_MXFP4_MOE)
        write(writer, inter)
        del model, writer
        if routed_only:
            verify_delta_staging(source, layer, keep, inter, projections)
        stage(f"layer {layer} HF->GGUF", start, inter)
        if imatrix is None:
            imatrix = work / "uniform.gguf"
            start = time.monotonic()
            flat_imatrix(imatrix, spec)
            stage(f"layer {layer} uniform imatrix", start, imatrix)
        feedback = args.expert_inputs is not None
        # llama-quantize copies a tensor whose type does not change.
        types = {
            name: "MXFP4" if feedback and codec in iq_encode.CODECS else codec
            for name, (codec, _) in spec.items()
        }
        overrides = work / "types.txt"
        overrides.write_text("".join(f"^{re.escape(n)}$={t}\n" for n, t in types.items()))
        converted = work / "copied.gguf" if feedback else quantized
        start = time.monotonic()
        with (folder / f"layer-{layer:02d}.quant.log").open("w") as log:
            subprocess.run(
                [
                    "nice",
                    "-n",
                    "19",
                    str(args.quantizer),
                    "--pure",
                    "--allow-requantize",
                    "--max-buffer-size",
                    "512",
                    "--tensor-type-file",
                    str(overrides),
                    "--imatrix",
                    str(imatrix),
                    str(inter),
                    str(converted),
                    "IQ2_XXS",
                    str(args.threads),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        stage(f"layer {layer} llama-quantize", start, converted)
        if feedback:
            start = time.monotonic()
            inputs = LayerInputs(args.expert_inputs, layer)
            replace_routed(
                source, layer, keep, converted, quantized, spec, imatrix, inputs, args.threads
            )
            converted.unlink()
            stage(f"layer {layer} error-feedback encoder", start, quantized)
        shard = require_inventory(quantized, spec)
        start = time.monotonic()
        spot(source, layer, keep, shard, inter)
        stage(f"layer {layer} row checks", start)
        quantized.replace(final)
    return final


def add_expert_inputs(parser):
    parser.add_argument(
        "--expert-inputs",
        type=Path,
        help="expert_inputs.py directory; encodes the routed IQ experts with error feedback "
        "instead of llama-quantize",
    )


def output_shard(output, i):
    return output / f"{STEM}-{i + 1:05d}-of-00006.gguf"


def assemble(output, split, partials):
    writer = gguf.GGUFWriter(path=None, arch="deepseek41")
    split_keys(writer, split)
    start = time.monotonic()
    for path in partials:
        for raw in read_shard(path, split).tensors:
            tensor = canonical_tensor(raw, EXPECTED)
            qt = Q[tensor.type_name]
            shape = gguf.quant_shape_to_byte_shape(tensor.ne[::-1], qt)
            writer.add_tensor(
                tensor.name, raw_tensor(path, tensor.file_offset, shape), raw_dtype=qt
            )
    final = output_shard(output, split)
    temporary = final.with_suffix(".partial")
    write(writer, temporary)
    temporary.replace(final)
    stage(f"pack shard {split + 1}", start, final)
    for path in partials:
        path.unlink()


def validate(output, engram):
    paths = [output_shard(output, i) for i in range(5)]
    start = time.monotonic()
    if engram is not None:
        paths.append(engram)
    model = GgufModel(paths, split_count=6)
    check_metadata([s.metadata for s in model.shards])
    check_tensors(model.tensors, external_engram=engram is None)
    stage("NInfer GGUF inventory accepted", start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="Native 1214 safetensors directory"
    )
    parser.add_argument("--keep", type=Path, required=True, help="Main-model kept-experts JSON")
    parser.add_argument(
        "--output", type=Path, required=True, help="Text GGUF output (or spot scratch)"
    )
    parser.add_argument("--quantizer", type=Path, default=LLAMA / "build-cpu/bin/llama-quantize")
    add_expert_inputs(parser)
    parser.add_argument("--threads", type=int, choices=range(1, 17), default=8)
    parser.add_argument(
        "--imatrix", type=Path, help="Calibrated llama.cpp imatrix in retained expert order"
    )
    parser.add_argument("--imatrix-kept", type=Path, help="Keep JSON used by the calibration run")
    parser.add_argument(
        "--spot-layer",
        type=int,
        choices=range(LAYERS),
        help="Test first/middle/last retained experts of one layer with uniform weights. "
        "If supplied, --imatrix is checked for format only and not used.",
    )
    parser.add_argument(
        "--engram-shard",
        type=Path,
        help="Existing 1214 shard 6; never generated/read as weights here",
    )
    args = parser.parse_args()
    if args.spot_layer is not None and (args.imatrix_kept or args.engram_shard):
        parser.error("a spot check uses uniform weights and does not produce a split model")
    if args.spot_layer is None and bool(args.imatrix) != bool(args.imatrix_kept):
        parser.error("a calibrated build requires both --imatrix and --imatrix-kept")
    if args.spot_layer is None and args.imatrix is not None:
        receipt = os.environ.get("NINFER_MANIFEST_AUDIT_RECEIPT")
        if not receipt or not Path(receipt).is_absolute():
            parser.error("calibrated packing requires a private manifest-audit receipt")
        authority = Path(__file__).resolve().parents[4] / "deepseek-1214-measure"
        subprocess.run(
            [
                str(authority / "out/tmp-measure/.venv/bin/python3.11"),
                "-m",
                "tools.reference.deepseek_v4_1_flash.manifest_audit_1214",
                "verify-pack-fit",
                receipt,
                str(args.source),
                str(args.keep),
                str(args.imatrix),
                str(args.imatrix_kept),
                str(args.quantizer),
                str(args.output),
                str(args.threads),
            ],
            cwd=authority,
            check=True,
        )
    revision = subprocess.check_output(
        ["git", "-C", str(LLAMA), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != PIN:
        raise ValueError(f"llama.cpp must be at {PIN}; found {revision}")
    torch.set_num_threads(args.threads)
    keep = read_kept_experts(args.keep)
    if args.imatrix is not None:
        if args.imatrix_kept is not None and not np.array_equal(
            keep, read_kept_experts(args.imatrix_kept)
        ):
            raise ValueError("calibration and export keep lists differ")
        check_imatrix(args.imatrix)
        print(
            f"Collector GGUF format and routed tensor coverage accepted: {args.imatrix}", flush=True
        )
    source = Source(args.source)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.spot_layer is not None:
        layer = args.spot_layer
        ids = keep[layer, [0, EXPERTS // 2, EXPERTS - 1]].tolist()
        print(f"Spot layer {layer}, source expert IDs {ids}", flush=True)
        with tempfile.TemporaryDirectory(prefix="spot-", dir=args.output) as scratch:
            folder = Path(scratch)
            convert_layer(
                args,
                source,
                layer,
                ids,
                folder,
                roots=False,
                metadata_path=folder / "metadata.gguf",
                imatrix=None,
            )
        return
    folder = args.output / "parts"
    folder.mkdir(exist_ok=True)
    # Keep the lock open until exit so two invocations cannot write the same shards.
    lock = (args.output / ".lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = folder / "inputs.json"
    imatrix_id = "uniform"
    if args.imatrix:
        args.imatrix = args.imatrix.resolve()
        with args.imatrix.open("rb") as stream:
            imatrix_id = hashlib.file_digest(stream, "sha256").hexdigest()
    run_info = json.dumps(
        {
            "source": str(args.source.resolve()),
            "keep": keep.tolist(),
            "pin": PIN,
            "imatrix": imatrix_id,
            "expert_inputs": args.expert_inputs and str(args.expert_inputs.resolve()),
        }
    )
    if manifest.exists() and manifest.read_text() != run_info:
        raise ValueError(f"{args.output}: cannot resume with different input configuration")
    if not manifest.exists():
        if any(folder.iterdir()) or any(args.output.glob("*.gguf")):
            raise ValueError(f"{args.output}: output exists without matching run manifest")
        if shutil.disk_usage(args.output).free < 100 * 10**9:
            raise ValueError(f"insufficient disk at {args.output}")
        manifest.write_text(run_info)
    shutil.copyfile(args.keep, args.output / "kept-experts.json")
    metadata = output_shard(args.output, 0)
    for split, first in enumerate(range(0, LAYERS, 10), start=1):
        if output_shard(args.output, split).exists():
            continue
        parts = [
            convert_layer(
                args,
                source,
                layer,
                keep[layer].tolist(),
                folder,
                roots=layer == 0,
                metadata_path=metadata,
                imatrix=args.imatrix,
            )
            for layer in range(first, first + 10)
        ]
        assemble(args.output, split, parts)
    validate(args.output, args.engram_shard)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
