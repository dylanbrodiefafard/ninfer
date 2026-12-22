"""Convert the DeepSeek-V4.1-Flash GSQ-RCO Coder GGUF into `deepseek-v4.1-flash/gsq-rco-coder`.

Ingest is value-exact: Q5_K, BF16 and F32 tensors are copied unchanged, Q8_0 blocks become
`W8G32_F16S` codes and scales (canonicalized per `tensor-formats.md` Section 3.6), and the routed
experts are rearranged bit for bit into `iq-lane-tiles-v1` planes. The Engram table (shard 6) is
not part of the artifact; `engram_tier.py` writes it as the external tier file. The 1214 Coder-layout
input uses the same tensor and execution contract, with the Engram table supplied separately.

    python3 -m tools.convert.deepseek_v4_1_flash.convert \\
      --gguf-dir /home/battlefront/ai/deepseek-v4.1-flash-gsq-rco-coder-gguf \\
      --kept-experts /path/to/1017-coder-kept-experts.json \\
      --out /home/battlefront/ai/deepseek-v4.1-flash-ninfer/deepseek-v4.1-flash-gsq-rco-coder.ninfer

The output must not exist. Every source tensor, metadata key and scale is validated before or
while it is written; a value outside the contract stops the conversion. The exhaustive
value-exactness check against the GGUF is the independent
`tools.reference.deepseek_v4_1_flash.verify_artifact`. A descriptive receipt is written to
`<out>.conversion.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

from tools.artifact.container import ArtifactIdentity, ArtifactWriter, TensorSpec
from tools.artifact.ggml_layouts import encode_iq_lane_tiles_plane
from tools.artifact.layouts import encode_row_split

from .checkpoint import gguf_checkpoint
from .gguf import GGML_TYPES, GgufModel, coder_shard_paths
from .inventory import (
    EXPERTS,
    HIDDEN,
    INTERMEDIATE,
    LAYERS,
    MODEL_ID,
    WEIGHTS_ID,
    EngramData,
    ObjectPlan,
    Transform,
    build_plan,
    check_metadata,
    check_tensors,
)

BASE_EXPERTS = 384
_BLOCK = {name: (block_bytes, elems) for name, block_bytes, elems in GGML_TYPES.values()}


def _log(message: str) -> None:
    print(message, flush=True)


def vocabulary_json(metadata: dict) -> bytes:
    """The frontend vocabulary resource: one compact UTF-8 JSON object with the GGUF's
    `tokens` (strings by id), `token_types` (ggml token types by id) and `merges` (ranked)."""
    value = {
        "tokens": list(metadata["tokenizer.ggml.tokens"]),
        "token_types": [int(t) for t in metadata["tokenizer.ggml.token_type"]],
        "merges": list(metadata["tokenizer.ggml.merges"]),
    }
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def read_kept_experts(path: Path) -> np.ndarray:
    data = json.loads(path.read_text())
    table = data.get("kept_experts", data)
    if set(table) != {str(layer) for layer in range(LAYERS)}:
        raise ValueError("kept-experts JSON must list exactly layers 0..39")
    out = np.empty((LAYERS, EXPERTS), dtype=np.int32)
    for layer in range(LAYERS):
        ids = [int(v) for v in table[str(layer)]]
        if (
            len(ids) != EXPERTS
            or ids != sorted(set(ids))
            or not 0 <= ids[0] <= ids[-1] < BASE_EXPERTS
        ):
            raise ValueError(f"kept experts of layer {layer} are not 192 sorted distinct base ids")
        out[layer] = ids
    return out


def _fp16(blocks: np.ndarray, offset: int) -> np.ndarray:
    return blocks[:, offset : offset + 2].copy().view("<f2").reshape(-1)


def _require_finite(values: np.ndarray, label: str) -> None:
    if not np.isfinite(values).all():
        raise ValueError(f"{label}: non-finite scale")


def iq1_m_super_scales(blocks: np.ndarray) -> np.ndarray:
    """The FP16 super-block scale of IQ1_M blocks [n, 56]: bits 12..15 of the four little-endian
    scale words at byte 48, word w supplying bits 4 w .. 4 w + 3."""
    words = blocks[:, 48:56].copy().view("<u2").astype(np.uint32)
    bits = (
        (words[:, 0] >> 12)
        | ((words[:, 1] >> 12) << 4)
        | ((words[:, 2] >> 12) << 8)
        | ((words[:, 3] >> 12) << 12)
    )
    return bits.astype(np.uint16).view(np.float16)


def check_block_scales(blocks: np.ndarray, type_name: str, label: str) -> None:
    """Every scale field of whole blocks [n, block_bytes] must be finite."""
    if type_name == "IQ1_M":
        _require_finite(iq1_m_super_scales(blocks), label)
    elif type_name in ("IQ2_XXS", "IQ2_XS"):
        _require_finite(_fp16(blocks, 0), label)
    elif type_name == "Q5_K":
        _require_finite(_fp16(blocks, 0), label + " d")
        _require_finite(_fp16(blocks, 2), label + " dmin")
    else:
        raise ValueError(f"{label}: {type_name} has no block-scale check")


def canonical_w8_groups(blocks: np.ndarray, label: str) -> tuple[np.ndarray, np.ndarray]:
    """Q8_0 blocks [n, 34] ({f16 d; i8 q[32]}) as W8G32_F16S codes [n, 32] and scales [n].

    A ±0 scale becomes +0 with zero codes; a negative scale negates its codes and scale together
    when no code is -128; a code -128 left after that, or a non-finite scale, is an error."""
    scales = _fp16(blocks, 0).copy()
    codes = blocks[:, 2:34].copy().view(np.int8)
    _require_finite(scales, label)
    zero = scales == 0
    scales[zero] = 0.0
    codes[zero] = 0
    negative = scales < 0
    if negative.any():
        if (codes[negative] == -128).any():
            raise ValueError(f"{label}: negative scale with code -128 cannot be canonicalized")
        scales[negative] = -scales[negative]
        codes[negative] = -codes[negative]
    if (codes == -128).any():
        raise ValueError(f"{label}: code -128 is outside W8G32_F16S")
    return codes, scales


def _w8_payload(model: GgufModel, plan: ObjectPlan) -> bytes:
    assert isinstance(plan.spec, TensorSpec)
    rows, columns = plan.spec.shape
    if columns % 128:
        raise ValueError(f"{plan.spec.name}: K {columns} would need row-split padding groups")
    blocks = np.asarray(model.raw(plan.sources[0])).reshape(-1, 34)
    codes, scales = canonical_w8_groups(blocks, plan.spec.name)
    return encode_row_split(
        torch.from_numpy(codes.reshape(rows, columns // 32, 32)),
        torch.from_numpy(scales.reshape(rows, columns // 32)),
        plan.spec.format,
        plan.spec.shape,
    )


def _q5k_payload(model: GgufModel, plan: ObjectPlan) -> memoryview:
    raw = model.raw(plan.sources[0])
    check_block_scales(np.asarray(raw).reshape(-1, 176), "Q5_K", plan.spec.name)
    return memoryview(raw)


def _direct_payload(model: GgufModel, plan: ObjectPlan) -> memoryview:
    tensor = model.tensors[plan.sources[0]]
    raw = model.raw(tensor.name)
    if tensor.type_name == "F32":
        values = raw.view("<f4")
    else:  # BF16 words: finiteness is decided by the exponent field alone
        values = (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"{plan.spec.name}: non-finite direct word")
    return memoryview(raw)


def _expert_blocks(model: GgufModel, name: str, expert: int, rows: int) -> np.ndarray:
    tensor = model.tensors[name]
    block_bytes, block_elems = _BLOCK[tensor.type_name]
    expert_bytes = tensor.nbytes // EXPERTS
    raw = np.asarray(model.raw(name, expert * expert_bytes, expert_bytes))
    blocks = raw.reshape(rows, tensor.ne[0] // block_elems, block_bytes)
    check_block_scales(blocks.reshape(-1, block_bytes), tensor.type_name, f"{name} expert {expert}")
    return blocks


def gate_up_lane_plane(
    gate: np.ndarray, up: np.ndarray, codec: str, table: np.ndarray | None = None
) -> np.ndarray:
    """Interleave 8 gate rows and 8 up rows before lossless IQ plane encoding."""
    rows, kb, block_bytes = gate.shape
    tiles = rows // 8
    fused = np.stack(
        (gate.reshape(tiles, 8, kb, block_bytes), up.reshape(tiles, 8, kb, block_bytes)), axis=1
    ).reshape(2 * rows, kb, block_bytes)
    return encode_iq_lane_tiles_plane(fused, codec, table)


def _gate_up_planes(model: GgufModel, plan: ObjectPlan) -> Iterator[memoryview]:
    gate_name, up_name = plan.sources
    for expert in range(EXPERTS):
        gate = _expert_blocks(model, gate_name, expert, INTERMEDIATE)
        up = _expert_blocks(model, up_name, expert, INTERMEDIATE)
        yield memoryview(gate_up_lane_plane(gate, up, plan.spec.format))


def _down_planes(model: GgufModel, plan: ObjectPlan) -> Iterator[memoryview]:
    for expert in range(EXPERTS):
        blocks = _expert_blocks(model, plan.sources[0], expert, HIDDEN)
        yield memoryview(encode_iq_lane_tiles_plane(blocks, plan.spec.format))


def payload(
    model: GgufModel,
    plan: ObjectPlan,
    engram: EngramData,
    vocabulary: bytes,
    kept: np.ndarray,
):
    transform = plan.transform
    if transform is Transform.VOCABULARY:
        return vocabulary
    if transform is Transform.DIRECT:
        return _direct_payload(model, plan)
    if transform is Transform.Q5K_ROWS:
        return _q5k_payload(model, plan)
    if transform is Transform.Q8_0_TO_W8:
        return _w8_payload(model, plan)
    if transform is Transform.IQ_GATE_UP:
        return _gate_up_planes(model, plan)
    if transform is Transform.IQ_DOWN:
        return _down_planes(model, plan)
    if transform is Transform.TOKEN_MAP:
        return engram.token_map.astype("<i4").tobytes()
    if transform is Transform.INT64_WORDS:
        values = {
            "deepseek41.ple.layer_multipliers": engram.multipliers,
            "deepseek41.ple.head_vocab_sizes": engram.head_sizes,
            "deepseek41.ple.head_offsets": engram.head_offsets,
        }[plan.sources[0]]
        return values.astype("<i8").tobytes()  # each int64 is its (low, high) I32 word pair
    if transform is Transform.KEPT_EXPERTS:
        return kept.astype("<i4").tobytes()
    raise ValueError(f"{plan.spec.name}: unhandled transform {transform}")


def _revision(repo: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() or "unknown"


def convert(gguf_dir: Path, output: Path, *, kept_path: Path, source: str = "1017-coder") -> Path:
    started = time.perf_counter()
    if source == "1017-coder":
        paths = coder_shard_paths(gguf_dir)
        model = GgufModel(paths)
    elif source == "1214":
        stem = "DeepSeek-V4.1-Flash-1214-Coder-layout-IQ2_XXS-{:05d}-of-00006.gguf"
        paths = [gguf_dir / stem.format(i) for i in range(1, 6)]
        model = GgufModel(paths, split_count=6)
    else:
        raise ValueError(f"unknown text source: {source}")
    engram = check_metadata([shard.metadata for shard in model.shards])
    check_tensors(model.tensors, external_engram=source == "1214")
    checkpoint = gguf_checkpoint(memoryview(model.raw("output_norm.weight")))
    if checkpoint != source.split("-", 1)[0]:
        raise ValueError(f"GGUF checkpoint {checkpoint} does not match --source {source}")
    kept = read_kept_experts(kept_path)
    vocabulary = vocabulary_json(model.metadata(0))
    plans = build_plan(len(vocabulary))
    os.close(os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644))
    _log(f"source validated: {len(model.tensors)} tensors, {len(plans)} artifact objects")
    with ArtifactWriter(
        output, ArtifactIdentity(MODEL_ID, WEIGHTS_ID), [p.spec for p in plans]
    ) as writer:
        for index, plan in enumerate(plans, start=1):
            writer.write(plan.spec.name, payload(model, plan, engram, vocabulary, kept))
            if plan.transform in (Transform.IQ_GATE_UP, Transform.IQ_DOWN) or index % 50 == 0:
                _log(
                    f"[{index}/{len(plans)}] {plan.spec.name} ({time.perf_counter() - started:.0f} s)"
                )
        objects = writer.objects
    by_format: Counter[str] = Counter()
    for plan, obj in zip(plans, objects, strict=True):
        by_format[getattr(plan.spec, "format", "resource")] += obj.bytes
    receipt = {
        "identity": {"model_id": MODEL_ID, "weights_id": WEIGHTS_ID},
        "source": {
            "profile": source,
            "gguf_dir": str(gguf_dir.resolve()),
            "shards": [
                {"name": p.name, "bytes": s.file_bytes}
                for p, s in zip(paths, model.shards, strict=True)
            ],
            "kept_experts": str(kept_path.resolve()),
        },
        "converter_revision": _revision(Path(__file__).resolve().parents[3]),
        "objects": len(objects),
        "payload_bytes_by_format": dict(sorted(by_format.items())),
        "artifact": {"path": str(output.resolve()), "bytes": output.stat().st_size},
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }
    receipt_path = Path(str(output) + ".conversion.json")
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    _log(f"wrote {output} ({output.stat().st_size} bytes); receipt {receipt_path}")
    return receipt_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--gguf-dir", type=Path, required=True, help="the local split GGUF input directory"
    )
    parser.add_argument("--source", choices=("1017-coder", "1214"), default="1017-coder")
    parser.add_argument(
        "--kept-experts", type=Path, required=True, help="Source GGUF expert IDs in packed order"
    )
    parser.add_argument("--out", type=Path, required=True, help="artifact path (create-only)")
    args = parser.parse_args()
    torch.set_num_threads(8)
    convert(args.gguf_dir, args.out, kept_path=args.kept_experts, source=args.source)


if __name__ == "__main__":
    main()
