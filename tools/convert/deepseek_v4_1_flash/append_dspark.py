"""Append the DSpark drafter to a `deepseek-v4.1-flash/gsq-rco-coder` artifact.

The drafter is the base checkpoint's `mtp.*` namespace (shards 44 to 46 of the selected
DeepSeek-V4.1-Flash checkpoint, 1017 or 1214), in the form decision D4 selected
(plans/deepseek-v4.1-flash.md Section 3.2): the 64 routed experts per stage listed in
`dspark_kept_experts.json`, copied exactly as `MXFP4_E2M1` records with the router restricted to
their rows; every dense FP8 matrix requantized once to `W8G32_F16S` by the registered grouped
quantizer (`tools.convert.common.quantize`); BF16 norm vectors widened exactly to FP32; the
hyper-connection, sink, router-bias and Markov tensors copied. The objects and their names are
`docs/maintainer/deepseek-v4.1-flash-artifact.md` Section 10.

    python3 -m tools.convert.deepseek_v4_1_flash.append_dspark \\
      --base-artifact /home/battlefront/ai/deepseek-v4.1-flash-ninfer/deepseek-v4.1-flash-gsq-rco-coder.ninfer \\
      --dspark-dir /home/battlefront/ai/deepseek-v4.1-flash-dspark \\
      --kept-experts tools/convert/deepseek_v4_1_flash/dspark_kept_experts.json \\
      --out /home/battlefront/ai/deepseek-v4.1-flash-ninfer/deepseek-v4.1-flash-gsq-rco-coder-dspark.ninfer

Only config JSON and safetensors data are read from the checkpoint; its Python code is never
imported. The base artifact's objects are copied unchanged to the output, which must not exist.
The independent value check is `tools.reference.deepseek_v4_1_flash.verify_dspark`. A receipt is
written to `<out>.conversion.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from tools.artifact.container import (
    Artifact,
    ArtifactWriter,
    ResourceObject,
    ResourceSpec,
    TensorSpec,
)
from tools.artifact.ggml_layouts import encode_iq_lane_tiles_plane, mxfp4_e2m1_segments
from tools.artifact.layouts import encode_direct
from tools.convert.common.quantize import quantize_and_encode
from tools.convert.common.safetensors import ShardReader

from .checkpoint import artifact_checkpoint
from .inventory import HIDDEN, INTERMEDIATE, VOCAB
from .profiles import validate_profile_directory

STAGES = 3
BASE_EXPERTS = 128
KEPT_EXPERTS = 64
MARKOV_RANK = 256
HC_MIX = 24
HC_COLUMNS = 4 * HIDDEN

# The releases share geometry and lengths but have different published LFS SHA-256s.
SHARDS = (
    ("model-00044-of-00048.safetensors", 2_652_728_736),
    ("model-00045-of-00048.safetensors", 2_573_998_176),
    ("model-00046-of-00048.safetensors", 2_706_402_896),
)
SHARD_DIGESTS = {
    "1017": (
        "3e8ac315c2bcca3e83c5e6e25c5758a75c03732063a6ff0c1b0e24b9ff49f6e6",
        "9c73b27c4343236790008979d5e0b565f687aa64440031b9e096fed1ab8039c5",
        "1dccc19a3741972c661de734572dc7d4b899e6e99bfbdf3ae4e057c707e5b339",
    ),
    "1214": (
        "bcd15715bae3ddf00fd24d85e3291785a61de8bedaf987edc0ee44c7ca70baf1",
        "03776448a589f3c54040c13992d6861c9a97863c06f9e3e1e6594bc789b51d6e",
        "2e165d944b2cbec1792e8187f938c2e14fdb4e8e38c6361b989050702e1914d1",
    ),
}

# inference/config.json values the drafter's compiled geometry assumes.
CONFIG = {
    "vocab_size": VOCAB,
    "dim": HIDDEN,
    "moe_inter_dim": INTERMEDIATE,
    "n_layers": 40,
    "n_mtp_layers": STAGES,
    "dspark_block_size": 5,
    "dspark_noise_token_id": 128799,
    "dspark_target_layer_ids": [37, 38, 39],
    "dspark_markov_rank": MARKOV_RANK,
    "dspark_n_routed_experts": BASE_EXPERTS,
    "dspark_n_activated_experts": 3,
    "n_heads": 64,
    "n_shared_experts": 1,
    "score_func": "sqrtsoftplus",
    "route_scale": 1.5,
    "swiglu_limit": 10.0,
    "q_lora_rank": 1280,
    "head_dim": 512,
    "rope_head_dim": 64,
    "norm_eps": 1e-20,
    "o_groups": 8,
    "o_lora_rank": 1024,
    "window_size": 128,
    "rope_theta": 10000,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-06,
    "dtype": "fp8",
    "expert_dtype": "fp4",
}


class Kind:
    """How an object's payload is formed from its sources."""

    DENSE_FP8 = "fp8 block-scaled -> W8G32_F16S"
    WIDEN_BF16 = "BF16 -> FP32 (exact)"
    COPY = "unchanged words"
    ROUTER_ROWS = "BF16 kept rows"
    BIAS_ROWS = "FP32 kept entries"
    EXPERTS_GATE_UP = "kept experts w1|w3 -> MXFP4_E2M1 lane tiles"
    EXPERTS_DOWN = "kept experts w2 -> MXFP4_E2M1 lane tiles"
    KEPT_IDS = "kept expert ids"


@dataclass(frozen=True, slots=True)
class DrafterObject:
    spec: TensorSpec
    kind: str
    stage: int
    source: str  # checkpoint name stem (without the mtp.<stage>. prefix), or ""


def _w8(name: str, shape: tuple[int, int], stage: int, source: str) -> DrafterObject:
    return DrafterObject(
        TensorSpec(name, shape, "W8G32_F16S", "row-split-k128-v1"), Kind.DENSE_FP8, stage, source
    )


def _f32(name: str, shape: tuple[int, ...], stage: int, source: str, kind: str) -> DrafterObject:
    return DrafterObject(TensorSpec(name, shape, "FP32", "contiguous-le-v1"), kind, stage, source)


def inventory() -> tuple[DrafterObject, ...]:
    """Every `dspark/` object in artifact order."""
    out: list[DrafterObject] = [
        _w8("dspark/main_proj", (HIDDEN, 3 * HIDDEN), 0, "main_proj"),
        _f32("dspark/main_norm", (HIDDEN,), 0, "main_norm.weight", Kind.WIDEN_BF16),
    ]
    for s in range(STAGES):
        p = f"dspark/stages/{s}/"
        out.append(_f32(p + "attention_norm", (HIDDEN,), s, "attn_norm.weight", Kind.WIDEN_BF16))
        for site, src in (("hc_attention", "hc_attn"), ("hc_ffn", "hc_ffn")):
            out.append(_f32(p + site + "/fn", (HC_MIX, HC_COLUMNS), s, src + "_fn", Kind.COPY))
            out.append(_f32(p + site + "/scale", (3,), s, src + "_scale", Kind.COPY))
            out.append(_f32(p + site + "/base", (HC_MIX,), s, src + "_base", Kind.COPY))
        out += [
            _w8(p + "attention/q_a", (1280, HIDDEN), s, "attn.wq_a"),
            _f32(p + "attention/q_a_norm", (1280,), s, "attn.q_norm.weight", Kind.WIDEN_BF16),
            _w8(p + "attention/q_b", (64 * 512, 1280), s, "attn.wq_b"),
            _w8(p + "attention/kv", (512, HIDDEN), s, "attn.wkv"),
            _f32(p + "attention/kv_norm", (512,), s, "attn.kv_norm.weight", Kind.WIDEN_BF16),
            _f32(p + "attention/sinks", (64,), s, "attn.attn_sink", Kind.COPY),
            _w8(p + "attention/output_a", (8 * 1024, 4096), s, "attn.wo_a"),
            _w8(p + "attention/output_b", (HIDDEN, 8 * 1024), s, "attn.wo_b"),
            _f32(p + "ffn_norm", (HIDDEN,), s, "ffn_norm.weight", Kind.WIDEN_BF16),
            DrafterObject(
                TensorSpec(p + "router/gate", (KEPT_EXPERTS, HIDDEN), "BF16", "contiguous-le-v1"),
                Kind.ROUTER_ROWS,
                s,
                "ffn.gate.weight",
            ),
            _f32(p + "router/bias", (KEPT_EXPERTS,), s, "ffn.gate.bias", Kind.BIAS_ROWS),
            _w8(p + "shared_expert/gate", (INTERMEDIATE, HIDDEN), s, "ffn.shared_experts.w1"),
            _w8(p + "shared_expert/up", (INTERMEDIATE, HIDDEN), s, "ffn.shared_experts.w3"),
            _w8(p + "shared_expert/down", (HIDDEN, INTERMEDIATE), s, "ffn.shared_experts.w2"),
            DrafterObject(
                TensorSpec(
                    p + "routed_experts/gate_up",
                    (KEPT_EXPERTS, 2 * INTERMEDIATE, HIDDEN),
                    "MXFP4_E2M1",
                    "iq-lane-tiles-v1",
                ),
                Kind.EXPERTS_GATE_UP,
                s,
                "",
            ),
            DrafterObject(
                TensorSpec(
                    p + "routed_experts/down",
                    (KEPT_EXPERTS, HIDDEN, INTERMEDIATE),
                    "MXFP4_E2M1",
                    "iq-lane-tiles-v1",
                ),
                Kind.EXPERTS_DOWN,
                s,
                "",
            ),
            DrafterObject(
                TensorSpec(
                    p + "routed_experts/kept_experts", (KEPT_EXPERTS,), "I32", "contiguous-le-v1"
                ),
                Kind.KEPT_IDS,
                s,
                "",
            ),
        ]
    last = STAGES - 1
    out += [
        _f32("dspark/norm", (HIDDEN,), last, "norm.weight", Kind.WIDEN_BF16),
        DrafterObject(
            TensorSpec("dspark/markov_embed", (VOCAB, MARKOV_RANK), "BF16", "contiguous-le-v1"),
            Kind.COPY,
            last,
            "markov_head.embed.weight",
        ),
        DrafterObject(
            TensorSpec("dspark/markov_head", (VOCAB, MARKOV_RANK), "BF16", "contiguous-le-v1"),
            Kind.COPY,
            last,
            "markov_head.head.weight",
        ),
        _f32(
            "dspark/confidence",
            (HIDDEN + MARKOV_RANK,),
            last,
            "confidence_head.proj.weight",
            Kind.WIDEN_BF16,
        ),
    ]
    return tuple(out)


def read_kept_experts(path: Path) -> list[list[int]]:
    stages = json.loads(path.read_text())["stages"]
    if set(stages) != {str(s) for s in range(STAGES)}:
        raise ValueError("kept experts must list stages 0, 1 and 2")
    out = []
    for s in range(STAGES):
        ids = [int(v) for v in stages[str(s)]]
        if len(ids) != KEPT_EXPERTS or ids != sorted(set(ids)) or not 0 <= ids[0] <= ids[-1] < 128:
            raise ValueError(f"stage {s}: kept experts are not 64 sorted distinct ids below 128")
        out.append(ids)
    return out


def validate_config(path: Path) -> None:
    config = json.loads(path.read_text())
    for name, value in CONFIG.items():
        if config.get(name) != value:
            raise ValueError(f"DSpark config {name}: expected {value!r}, got {config.get(name)!r}")


def check_shards(root: Path, checkpoint: str) -> list[dict]:
    """Verify the three shard lengths and hashes for the selected official checkpoint."""
    receipt = []
    for (name, size), digest in zip(SHARDS, SHARD_DIGESTS[checkpoint], strict=True):
        path = root / name
        if path.stat().st_size != size:
            raise ValueError(f"{name}: {path.stat().st_size} bytes, expected {size}")
        sha = hashlib.sha256()
        with path.open("rb") as handle:
            while block := handle.read(64 << 20):
                sha.update(block)
        if sha.hexdigest() != digest:
            raise ValueError(f"{name}: SHA-256 {sha.hexdigest()} differs from {digest}")
        receipt.append({"name": name, "bytes": size, "sha256": digest})
    return receipt


def _uint8(tensor: torch.Tensor) -> np.ndarray:
    return tensor.contiguous().view(torch.uint8).numpy()


def dequantize_fp8_block(weight: torch.Tensor, scale: torch.Tensor, label: str) -> torch.Tensor:
    """F8_E4M3 [N, K] with UE8M0 32x32 block scales [N/32, K/32] -> the exact FP32 values
    e4m3 * 2^(e - 127) (exact in FP32)."""
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(f"{label}: expected F8_E4M3, got {weight.dtype}")
    n, k = weight.shape
    if n % 32 or k % 32 or tuple(scale.shape) != (n // 32, k // 32):
        raise ValueError(f"{label}: block scales {tuple(scale.shape)} do not tile [{n}, {k}]")
    codes = _uint8(weight)
    if ((codes & 0x7F) == 0x7F).any():
        raise ValueError(f"{label}: NaN E4M3 code")
    exponents = torch.from_numpy(_uint8(scale).astype(np.int32))
    if bool((exponents == 255).any()):
        raise ValueError(f"{label}: UE8M0 NaN scale")
    power = torch.ldexp(torch.ones_like(exponents, dtype=torch.float32), exponents - 127)
    power = power.repeat_interleave(32, 0).repeat_interleave(32, 1)
    return weight.to(torch.float32) * power


def _bf16_words(tensor: torch.Tensor, shape: tuple[int, ...], label: str) -> torch.Tensor:
    if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != shape:
        raise ValueError(
            f"{label}: expected BF16 {shape}, got {tensor.dtype} {tuple(tensor.shape)}"
        )
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{label}: nonfinite BF16 values")
    return tensor.contiguous()


def _f32_words(tensor: torch.Tensor, shape: tuple[int, ...], label: str) -> torch.Tensor:
    if tensor.dtype != torch.float32 or tuple(tensor.shape) != shape:
        raise ValueError(f"{label}: expected F32 {shape}, got {tensor.dtype} {tuple(tensor.shape)}")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{label}: nonfinite FP32 values")
    return tensor.contiguous()


def expert_segments(
    reader: ShardReader, stage: int, expert: int, matrix: str, shape: tuple[int, int]
) -> np.ndarray:
    """One routed matrix (w1, w2 or w3) as MXFP4_E2M1 row segments [N, K / 256, 136]."""
    stem = f"mtp.{stage}.ffn.experts.{expert}.{matrix}"
    weight, scale = reader.get(stem + ".weight"), reader.get(stem + ".scale")
    n, k = shape
    if weight.dtype != torch.int8 or tuple(weight.shape) != (n, k // 2):
        raise ValueError(f"{stem}: expected I8 {(n, k // 2)}, got {weight.dtype} {weight.shape}")
    if tuple(scale.shape) != (n, k // 32):
        raise ValueError(f"{stem}: expected scales {(n, k // 32)}, got {tuple(scale.shape)}")
    return mxfp4_e2m1_segments(_uint8(weight), _uint8(scale))


def gate_up_plane(reader: ShardReader, stage: int, expert: int) -> np.ndarray:
    """The gate|up plane: matrix row 16 m + rho is gate row 8 m + rho (rho < 8) or up row
    8 m + rho - 8 (storage-layouts.md Section 8.5)."""
    gate = expert_segments(reader, stage, expert, "w1", (INTERMEDIATE, HIDDEN))
    up = expert_segments(reader, stage, expert, "w3", (INTERMEDIATE, HIDDEN))
    joined = np.concatenate(
        (
            gate.reshape(INTERMEDIATE // 8, 8, *gate.shape[1:]),
            up.reshape(INTERMEDIATE // 8, 8, *up.shape[1:]),
        ),
        axis=1,
    ).reshape(2 * INTERMEDIATE, *gate.shape[1:])
    return encode_iq_lane_tiles_plane(joined, "MXFP4_E2M1")


def down_plane(reader: ShardReader, stage: int, expert: int) -> np.ndarray:
    down = expert_segments(reader, stage, expert, "w2", (HIDDEN, INTERMEDIATE))
    return encode_iq_lane_tiles_plane(down, "MXFP4_E2M1")


def payload(obj: DrafterObject, readers: list[ShardReader], kept: list[list[int]]) -> Iterator:
    """The object's payload, in chunks."""
    s = obj.stage
    reader = readers[s]
    name = f"mtp.{s}.{obj.source}"
    shape = obj.spec.shape
    if obj.kind == Kind.DENSE_FP8:
        weight = dequantize_fp8_block(
            reader.get(name + ".weight"), reader.get(name + ".scale"), name
        )
        if tuple(weight.shape) != shape:
            raise ValueError(f"{name}: shape {tuple(weight.shape)}, expected {shape}")
        yield quantize_and_encode(weight, "W8G32_F16S", device="cpu")
    elif obj.kind == Kind.WIDEN_BF16:
        source = reader.get(name)
        expected = (1, shape[0]) if obj.source == "confidence_head.proj.weight" else shape
        yield encode_direct(_bf16_words(source, expected, name).reshape(shape).float(), "FP32")
    elif obj.kind == Kind.COPY:
        source = reader.get(name)
        if obj.spec.format == "BF16":
            yield encode_direct(_bf16_words(source, shape, name), "BF16")
        else:
            yield encode_direct(_f32_words(source, shape, name), "FP32")
    elif obj.kind == Kind.ROUTER_ROWS:
        gate = _bf16_words(reader.get(name), (BASE_EXPERTS, HIDDEN), name)
        yield encode_direct(gate[torch.tensor(kept[s])].contiguous(), "BF16")
    elif obj.kind == Kind.BIAS_ROWS:
        bias = _f32_words(reader.get(name), (BASE_EXPERTS,), name)
        yield encode_direct(bias[torch.tensor(kept[s])].contiguous(), "FP32")
    elif obj.kind == Kind.EXPERTS_GATE_UP:
        for expert in kept[s]:
            yield gate_up_plane(reader, s, expert).tobytes()
    elif obj.kind == Kind.EXPERTS_DOWN:
        for expert in kept[s]:
            yield down_plane(reader, s, expert).tobytes()
    elif obj.kind == Kind.KEPT_IDS:
        yield encode_direct(torch.tensor(kept[s], dtype=torch.int32), "I32")
    else:
        raise AssertionError(obj.kind)


def consumed_sources(kept: list[list[int]]) -> set[str]:
    """Every checkpoint tensor the inventory reads; the others must be the excluded ones."""
    names: set[str] = set()
    for obj in inventory():
        stem = f"mtp.{obj.stage}.{obj.source}"
        if obj.kind == Kind.DENSE_FP8:
            names |= {stem + ".weight", stem + ".scale"}
        elif obj.kind in (Kind.EXPERTS_GATE_UP, Kind.EXPERTS_DOWN):
            matrices = ("w1", "w3") if obj.kind == Kind.EXPERTS_GATE_UP else ("w2",)
            for expert in kept[obj.stage]:
                for m in matrices:
                    base = f"mtp.{obj.stage}.ffn.experts.{expert}.{m}"
                    names |= {base + ".weight", base + ".scale"}
        elif obj.source:
            names.add(stem)
    return names


def check_inventory(readers: list[ShardReader], kept: list[list[int]]) -> None:
    """Every checkpoint tensor is consumed, a routed expert not kept, or the vision-span router
    bias `ffn.gate.bias_vl` (drafts are text, so the drafter never selects with it)."""
    used = consumed_sources(kept)
    for s, reader in enumerate(readers):
        for name in reader.names:
            if not name.startswith(f"mtp.{s}."):
                raise ValueError(f"shard of stage {s} holds {name}")
            if name in used or name == f"mtp.{s}.ffn.gate.bias_vl":
                continue
            parts = name.split(".")
            if parts[2:4] == ["ffn", "experts"] and int(parts[4]) not in kept[s]:
                continue
            raise ValueError(f"unaccounted checkpoint tensor {name}")
        missing = [n for n in used if n.startswith(f"mtp.{s}.") and not reader.has(n)]
        if missing:
            raise ValueError(f"stage {s} lacks {missing[:4]}")


def _chunks(data: memoryview) -> Iterator[memoryview]:
    raw = data.cast("B")
    for start in range(0, len(raw), 16 << 20):
        yield raw[start : start + (16 << 20)]


def append(base: Path, dspark_dir: Path, output: Path, *, kept_path: Path, checkpoint: str) -> None:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    with Artifact.open(base) as source:
        actual = artifact_checkpoint(source)
        if actual != checkpoint:
            raise ValueError(
                f"base artifact checkpoint {actual} does not match --checkpoint {checkpoint}"
            )
        validate_profile_directory(source)
        if any(obj.name.startswith("dspark/") for obj in source.objects):
            raise ValueError("the base already contains a DSpark drafter")
        _append(source, dspark_dir, output, checkpoint, read_kept_experts(kept_path))


def _append(
    source: Artifact, dspark_dir: Path, output: Path, checkpoint: str, kept: list[list[int]]
) -> None:
    torch.set_num_threads(8)
    validate_config(dspark_dir / "inference" / "config.json")
    shards = check_shards(dspark_dir, checkpoint)
    plans = inventory()
    readers = [ShardReader.from_file(dspark_dir / name) for name, _ in SHARDS]
    try:
        check_inventory(readers, kept)
        specs = [
            ResourceSpec(obj.name, obj.encoding, obj.bytes)
            if isinstance(obj, ResourceObject)
            else TensorSpec(obj.name, obj.shape, obj.format, obj.layout)
            for obj in source.objects
        ]
        specs.extend(plan.spec for plan in plans)
        output.parent.mkdir(parents=True, exist_ok=True)
        with ArtifactWriter(output, source.identity, specs) as writer:
            for obj in source.objects:
                writer.write(obj.name, _chunks(source.payload(obj)))
            for plan in plans:
                writer.write(plan.spec.name, payload(plan, readers, kept))
                print(plan.spec.name, flush=True)
    finally:
        for reader in readers:
            reader.close()
    report = {
        "base": str(source.path.resolve()),
        "checkpoint": checkpoint,
        "dspark_dir": str(dspark_dir.resolve()),
        "shards": shards,
        "kept_experts": {str(s): ids for s, ids in enumerate(kept)},
        "objects": len(plans),
        "dense": "W8G32_F16S by tools.convert.common.quantize from the exact FP8 block values",
        "routed_experts": "MXFP4_E2M1 copies in iq-lane-tiles-v1",
        "excluded": "ffn.gate.bias_vl; routed experts not kept",
    }
    output.with_suffix(output.suffix + ".conversion.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-artifact", required=True, type=Path)
    parser.add_argument("--dspark-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--checkpoint", choices=SHARD_DIGESTS, default="1017")
    parser.add_argument(
        "--kept-experts", type=Path, required=True, help="Independent DSpark stage keep JSON"
    )
    args = parser.parse_args()
    append(
        args.base_artifact,
        args.dspark_dir,
        args.out,
        kept_path=args.kept_experts,
        checkpoint=args.checkpoint,
    )


if __name__ == "__main__":
    main()
