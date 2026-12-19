"""Convert Mistral 5 Nano into the `mistral5-nano/mxfp4-mxfp8` `.ninfer` artifact.

The input is the Mistral-format `NemoChonk-Nano-95B-A7B-Preview` checkpoint (`params.json`,
`tekken.json` and the `consolidated-*.safetensors` shards). The MXFP8 matrices are encoded from
their BF16 weights (`mxfp8.py`), the MXFP4 routed experts are the checkpoint's bytes rearranged
into `moe-expert-tiles-ungated-v1` records, the MTP draft head is an NVFP4 encoding of the output
head (`tools/convert/common/nvfp4_quantize.py`), and every other tensor is an exact copy of its
source words (BF16 logits and GDP gate parameters widened exactly to FP32). The contract is
`docs/maintainer/mistral5-nano-artifact.md`. Everything runs on the CPU.

    python3 -m tools.convert.mistral5_nano.convert \\
      --model /srv/bulk/ai-models/mistral5/NemoChonk-Nano-95B-A7B-Preview \\
      --out /srv/bulk/ai-models/mistral5/mistral5-nano-mxfp4-mxfp8.ninfer

The output must not exist. After writing, the converter re-reads the artifact and validates every
object against its sources (`validate.py`), then writes `<out>.conversion.json`.
`--validate-only` runs that validation on an existing artifact and writes
`<out>.validation.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import torch

from tools.artifact.container import ArtifactIdentity, ArtifactWriter, TensorSpec
from tools.artifact.layouts import (
    Mxfp4MatrixWords,
    UngatedExpertWords,
    encode_direct,
    encode_fp8_row_group_scaled,
    encode_ungated_expert_tiles_record,
)
from tools.convert.common.nvfp4_quantize import ENCODER_PROFILE as NVFP4_ENCODER_PROFILE
from tools.convert.common.nvfp4_quantize import encode_nvfp4_from_bf16
from tools.convert.common.safetensors import ShardReader
from tools.convert.qwen3_6.common import conversion as family_conversion
from tools.reference.mistral5_nano.checkpoint import Block

from . import mxfp8
from .inventory import (
    DIM,
    EXPERT_INTERMEDIATE,
    EXPERT_TENSORS,
    EXPERTS,
    INDEX_FILENAME,
    LATENT,
    MODEL_ID,
    MXFP8_TRANSFORMS,
    TOKENIZER_FILE,
    VOCAB,
    WEIGHTS_ID,
    ObjectPlan,
    Transform,
    build_inventory,
    checked_blocks,
    expert_tensor_names,
    routed_prefixes,
)
from .validate import validate_artifact

RECIPE_ID = "mistral5_nano_mxfp4_mxfp8-v3"
ENCODERS = {
    "mxfp8": "UE8M0 ceil-power-of-two scale per 1x32 block (stored qscale_weight checked equal), "
    "E4M3FN round-to-nearest-even codes from the BF16 weight",
    "routed_experts": "exact repack of the checkpoint MXFP4 codes and UE8M0 scales",
    "draft_head": NVFP4_ENCODER_PROFILE,
}
_THREADS = 16

_PARAMS = {
    "dim": DIM,
    "n_layers": 72,
    "head_dim": 256,
    "hidden_dim": 12288,
    "n_heads": 16,
    "n_kv_heads": 1,
    "vocab_size": VOCAB,
    "tied_embeddings": False,
}
_MOE_PARAMS = {
    "num_experts": EXPERTS,
    "num_experts_per_tok": 10,
    "expert_hidden_dim": EXPERT_INTERMEDIATE,
    "expert_latent_dim": LATENT,
    "num_shared_experts": 1,
    "experts_fake_quant": "mxfp4",
}
# Top-level checkpoint tensors of the text model and its MTP head outside `mtp_layers.`; every
# other top-level group belongs to vision, which this artifact does not hold.
_TEXT_TOP_LEVEL = frozenset(
    (
        "tok_embeddings.weight",
        "norm.weight",
        "output.weight",
        "wide_residual_readout.read_logit",
        "mtp_linear.weight",
        "mtp_linear.qscale_weight",
        "mtp_norm.weight",
        "mtp_norm_e.weight",
        "mtp_norm_h.weight",
    )
)
_TEXT_PREFIXES = ("layers.", "mtp_layers.")
_NON_TEXT_PREFIXES = (
    "vision_encoder.",
    "vision_language_adapter.",
    "patch_merger.",
    "pre_mm_projector_norm.",
)


def _log(message: str) -> None:
    print(message, flush=True)


def load_blocks(model_dir: Path) -> tuple[list[Block], dict[str, object]]:
    """The checked block structure and the target-selected `params.json` members."""

    params = family_conversion.load_json(model_dir / "params.json")
    family_conversion.check_members("params", params, _PARAMS)
    moe = params.get("moe")
    if not isinstance(moe, dict):
        raise ValueError("params.json has no moe member")
    family_conversion.check_members("params.moe", moe, _MOE_PARAMS)
    pattern = params.get("hybrid_layer_pattern")
    if not isinstance(pattern, str):
        raise ValueError("params.json has no hybrid_layer_pattern")
    blocks = checked_blocks(pattern)
    selected = {**_PARAMS, "moe": _MOE_PARAMS, "hybrid_layer_pattern": pattern}
    return blocks, selected


def _expected_sources(
    plans: tuple[ObjectPlan, ...], prefixes: tuple[str, ...]
) -> dict[str, tuple[str, tuple[int, ...] | None]]:
    """Every checkpoint input: name -> (dtype, shape, or None where only the row sum is fixed)."""

    expected: dict[str, tuple[str, tuple[int, ...] | None]] = {}
    for plan in plans:
        if plan.transform in (Transform.RESOURCE, Transform.ROUTED_RECORDS):
            continue
        assert isinstance(plan.spec, TensorSpec)
        dtype = "F32" if plan.transform is Transform.ROWS and plan.spec.format == "FP32" else "BF16"
        exact = len(plan.sources) == 1
        for name in plan.sources:
            expected[name] = (dtype, plan.spec.shape if exact else None)
        for name in plan.scales:
            expected[name] = ("F32", None)
    for prefix in prefixes:
        for expert in range(EXPERTS):
            names = expert_tensor_names(prefix, expert)
            for name, (_, shape) in zip(names, EXPERT_TENSORS, strict=True):
                expected[name] = ("U8", shape)
    return expected


def preflight(plans: tuple[ObjectPlan, ...], blocks: list[Block], reader: ShardReader) -> None:
    """Require every source with its dtype and shape, and that every text tensor is consumed."""

    expected = _expected_sources(plans, routed_prefixes(blocks))
    missing = sorted(name for name in expected if not reader.has(name))
    if missing:
        raise ValueError(
            f"source checkpoint lacks {len(missing)} tensors: " + ", ".join(missing[:8])
        )
    unused = sorted(
        name
        for name in reader.names
        if name not in expected and (name.startswith(_TEXT_PREFIXES) or name in _TEXT_TOP_LEVEL)
    )
    unknown = sorted(
        name
        for name in reader.names
        if not name.startswith((*_TEXT_PREFIXES, *_NON_TEXT_PREFIXES))
        and name not in _TEXT_TOP_LEVEL
    )
    if unused or unknown:
        raise ValueError(
            "checkpoint text tensors outside the inventory: " + ", ".join((unused + unknown)[:8])
        )
    metadata = reader.metadata(expected)
    wrong = [
        f"{name} {item.dtype}{list(item.shape)}"
        for name, item in metadata.items()
        if item.dtype != expected[name][0]
        or (expected[name][1] is not None and item.shape != expected[name][1])
    ]
    if wrong:
        raise ValueError("unexpected source dtypes or shapes: " + ", ".join(wrong[:8]))
    for plan in plans:
        if plan.transform in (Transform.RESOURCE, Transform.ROUTED_RECORDS):
            continue
        assert isinstance(plan.spec, TensorSpec)
        shapes = [metadata[name].shape for name in plan.sources]
        rows = sum(shape[0] for shape in shapes)
        stacked = plan.spec.shape
        if plan.transform is Transform.TAP_MAJOR:
            stacked = (plan.spec.shape[1], plan.spec.shape[0])
        if (rows, *shapes[0][1:]) != stacked or len({shape[1:] for shape in shapes}) != 1:
            raise ValueError(f"{plan.spec.name}: sources {shapes} do not form {plan.spec.shape}")
        for name, scale in zip(plan.sources, plan.scales, strict=False):
            rows, columns = metadata[name].shape
            if metadata[scale].shape != (rows, columns // mxfp8.GROUP):
                raise ValueError(f"{scale}: shape {metadata[scale].shape} does not match {name}")


def _direct_payload(tensor: torch.Tensor) -> memoryview:
    """The exact little-endian words of a contiguous direct tensor, without a copy."""

    if sys.byteorder != "little":
        raise RuntimeError("direct payloads are written from little-endian host memory")
    return memoryview(tensor.contiguous().view(torch.uint8).reshape(-1).numpy())


def _encode_mxfp8(plan: ObjectPlan, reader: ShardReader) -> bytes:
    assert isinstance(plan.spec, TensorSpec)
    codes, scales = [], []
    if plan.transform is Transform.MXFP8_STORED:
        pairs = zip(plan.sources, plan.scales, strict=True)
        parts = [(name, reader.get(scale)) for name, scale in pairs]
    else:
        parts = [(name, None) for name in plan.sources]
    for name, qscale in parts:
        part_codes, part_scales = mxfp8.encode(reader.get(name), qscale, name)
        codes.append(part_codes)
        scales.append(part_scales)
    return encode_fp8_row_group_scaled(torch.cat(codes), torch.cat(scales), plan.spec.shape)


def _expert_records(reader: ShardReader, prefixes: tuple[str, ...]) -> Iterator[memoryview]:
    """Yield the records in (MoE ordinal, expert) order, reading one expert at a time."""

    for ordinal, prefix in enumerate(prefixes):
        started = time.perf_counter()
        for expert in range(EXPERTS):
            up_codes, up_scales, down_codes, down_scales = (
                reader.get(name) for name in expert_tensor_names(prefix, expert)
            )
            words = UngatedExpertWords(
                Mxfp4MatrixWords(up_codes, up_scales), Mxfp4MatrixWords(down_codes, down_scales)
            )
            record = encode_ungated_expert_tiles_record(words, LATENT, EXPERT_INTERMEDIATE)
            yield memoryview(record.numpy())
        # Drop the shard mapping so its touched pages leave this process's resident set.
        reader.close()
        seconds = time.perf_counter() - started
        _log(f"  routed records: MoE {ordinal} ({prefix}) written ({seconds:.1f}s)")


def _payload(plan: ObjectPlan, reader: ShardReader, model_dir: Path, prefixes: tuple[str, ...]):
    if plan.transform is Transform.RESOURCE:
        return (model_dir / plan.sources[0]).read_bytes()
    if plan.transform is Transform.ROUTED_RECORDS:
        return _expert_records(reader, prefixes)
    if plan.transform in MXFP8_TRANSFORMS:
        return _encode_mxfp8(plan, reader)
    if plan.transform is Transform.WIDEN_FP32:
        (name,) = plan.sources
        return encode_direct(reader.get(name).float(), "FP32")
    if plan.transform is Transform.NVFP4_MAXABS:
        assert isinstance(plan.spec, TensorSpec)
        (name,) = plan.sources
        return encode_nvfp4_from_bf16(reader.get(name), plan.spec.shape)
    if plan.transform is Transform.TAP_MAJOR:
        stacked = torch.cat([reader.get(name) for name in plan.sources])
        return _direct_payload(stacked.t().contiguous())
    return (_direct_payload(reader.get(name)) for name in plan.sources)


def _inventory_summary(plans: tuple[ObjectPlan, ...], objects) -> dict[str, object]:
    by_format: Counter[str] = Counter()
    for plan, obj in zip(plans, objects, strict=True):
        key = plan.spec.format if isinstance(plan.spec, TensorSpec) else plan.spec.encoding
        by_format[key] += obj.bytes
    return {
        "objects": len(plans),
        "tensors": sum(isinstance(plan.spec, TensorSpec) for plan in plans),
        "resources": sum(not isinstance(plan.spec, TensorSpec) for plan in plans),
        "payload_bytes_by_format": dict(sorted(by_format.items())),
        "payload_bytes": sum(obj.bytes for obj in objects),
    }


def _peak_rss_bytes() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def _source_digest(model_dir: Path) -> dict[str, object]:
    return {
        "model": str(model_dir.resolve()),
        "safetensors_index_sha256": hashlib.sha256(
            (model_dir / INDEX_FILENAME).read_bytes()
        ).hexdigest(),
        "tekken_sha256": hashlib.sha256((model_dir / TOKENIZER_FILE).read_bytes()).hexdigest(),
    }


def convert(model_dir: Path, output: Path) -> Path:
    started = time.perf_counter()
    blocks, params = load_blocks(model_dir)
    tokenizer_bytes = (model_dir / TOKENIZER_FILE).stat().st_size
    plans = build_inventory(blocks, tokenizer_bytes)
    prefixes = routed_prefixes(blocks)
    with ShardReader(model_dir, INDEX_FILENAME) as reader:
        preflight(plans, blocks, reader)
        # Create-only: claim the path before the writer truncates it.
        os.close(os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644))
        _log(f"preflight complete: {len(plans)} objects")
        identity = ArtifactIdentity(MODEL_ID, WEIGHTS_ID)
        with ArtifactWriter(output, identity, [plan.spec for plan in plans]) as writer:
            for index, plan in enumerate(plans, start=1):
                name = plan.spec.name
                writer.write(name, _payload(plan, reader, model_dir, prefixes))
                # Drop the shard mapping so the pages this object touched leave the resident set.
                reader.close()
                _log(f"[{index}/{len(plans)}] {name}")
        objects = writer.objects
    write_seconds = time.perf_counter() - started
    _log(f"wrote {output} ({output.stat().st_size} bytes) in {write_seconds:.0f}s; validating")
    validation = validate_artifact(output, model_dir, blocks, tokenizer_bytes, _log)
    report = {
        "identity": {"model_id": MODEL_ID, "weights_id": WEIGHTS_ID},
        "target_key": "mistral5_nano",
        "recipe_id": RECIPE_ID,
        "encoders": ENCODERS,
        "source": _source_digest(model_dir),
        "source_params": params,
        "converter": {
            "revision": family_conversion.converter_revision(Path(__file__).resolve().parents[3]),
            "environment": family_conversion.environment(torch.device("cpu")),
            "torch_threads": torch.get_num_threads(),
        },
        "inventory": _inventory_summary(plans, objects),
        "write_seconds": round(write_seconds, 1),
        "validation": validation.to_json(),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "peak_rss_bytes": _peak_rss_bytes(),
        "artifact": {"path": str(output.resolve()), "bytes": output.stat().st_size},
    }
    report_path = Path(str(output) + ".conversion.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    _log(f"validated; receipt {report_path}")
    return report_path


def validate_only(model_dir: Path, artifact: Path) -> Path:
    blocks, _ = load_blocks(model_dir)
    tokenizer_bytes = (model_dir / TOKENIZER_FILE).stat().st_size
    validation = validate_artifact(artifact, model_dir, blocks, tokenizer_bytes, _log)
    report = {
        "artifact": str(artifact.resolve()),
        "source": _source_digest(model_dir),
        "validation": validation.to_json(),
        "peak_rss_bytes": _peak_rss_bytes(),
    }
    report_path = Path(str(artifact) + ".validation.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    _log(f"validated; report {report_path}")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", type=Path, required=True, help="Mistral-format checkpoint")
    parser.add_argument("--out", type=Path, required=True, help="artifact path (create-only)")
    parser.add_argument(
        "--validate-only", action="store_true", help="validate an existing --out artifact"
    )
    args = parser.parse_args()
    torch.set_num_threads(_THREADS)
    if args.validate_only:
        validate_only(args.model, args.out)
    else:
        convert(args.model, args.out)


if __name__ == "__main__":
    main()
