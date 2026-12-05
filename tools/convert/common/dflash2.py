"""Append a fixed DFlash2 drafter companion to a base artifact: NVFP4 matrices, BF16 tensors.

The companion's object names, row order and direct layouts are shared by every target whose
drafter has the five-layer DFlash2 architecture (`docs/maintainer/qwen3.8-flash-next-artifact.md`,
Section 10, and `docs/maintainer/qwen4-35b-a3b-artifact.md`, Section 11); a target supplies its
geometry, its identity and its checkpoint-config check. Only config JSON and safetensors data are
read from the checkpoint; its Python code is never imported. The base artifact's object payloads
are copied unchanged to a distinct output file.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import torch

from tools.artifact.container import (
    Artifact,
    ArtifactIdentity,
    ArtifactWriter,
    ResourceObject,
    ResourceSpec,
    TensorSpec,
)
from tools.artifact.layouts import encode_direct
from tools.convert.common.nvfp4_quantize import ENCODER_PROFILE, encode_nvfp4_from_bf16
from tools.convert.common.safetensors import ShardReader

LAYERS = 5
HEAD_DIM = 128
SELECTOR_RANK = 256


@dataclass(frozen=True, slots=True)
class Dflash2Geometry:
    """The drafter widths that shape the companion's objects; vocab is the target head's rows,
    which the selector codebooks match."""

    hidden: int
    intermediate: int
    query_heads: int
    kv_heads: int
    vocab: int

    @property
    def query(self) -> int:
        return self.query_heads * HEAD_DIM

    @property
    def kv(self) -> int:
        return self.kv_heads * HEAD_DIM


@dataclass(frozen=True, slots=True)
class DrafterTensor:
    spec: TensorSpec
    sources: tuple[str, ...]
    source_shapes: tuple[tuple[int, ...], ...]


def inventory(geometry: Dflash2Geometry) -> tuple[DrafterTensor, ...]:
    """The companion objects in artifact order, each with its checkpoint sources."""
    hidden, intermediate = geometry.hidden, geometry.intermediate
    # The grouped dynamic convolution projects two taps by two phases per group of 16 channels.
    kernel_rows = hidden // 16 * 4
    tensors: list[DrafterTensor] = []

    def add(
        name: str,
        shape: tuple[int, ...],
        sources: tuple[str, ...],
        source_shapes: tuple[tuple[int, ...], ...],
        *,
        matrix: bool = False,
    ) -> None:
        tensors.append(
            DrafterTensor(
                TensorSpec(
                    "dflash/" + name,
                    shape,
                    "NVFP4" if matrix else "BF16",
                    "blockscale-k16-m128x4-v1" if matrix else "contiguous-le-v1",
                ),
                sources,
                source_shapes,
            )
        )

    add(
        "feature_projection",
        (hidden, LAYERS * hidden),
        ("fc.weight",),
        ((hidden, LAYERS * hidden),),
        matrix=True,
    )
    add("context_norm", (hidden,), ("hidden_norm.weight",), ((hidden,),))
    for layer in range(LAYERS):
        dst = f"layers/{layer}/"
        src = f"layers.{layer}."
        add(dst + "input_norm", (hidden,), (src + "input_layernorm.weight",), ((hidden,),))
        add(
            dst + "attention/query_key_value",
            (geometry.query + 2 * geometry.kv, hidden),
            tuple(src + f"self_attn.{kind}_proj.weight" for kind in ("q", "k", "v")),
            ((geometry.query, hidden), (geometry.kv, hidden), (geometry.kv, hidden)),
            matrix=True,
        )
        for kind in ("query", "key"):
            add(
                dst + f"attention/{kind}_norm",
                (HEAD_DIM,),
                (src + f"self_attn.{kind[0]}_norm.weight",),
                ((HEAD_DIM,),),
            )
        add(
            dst + "attention/output",
            (hidden, geometry.query),
            (src + "self_attn.o_proj.weight",),
            ((hidden, geometry.query),),
            matrix=True,
        )
        add(
            dst + "attention_conv/base_kernel",
            (hidden, 2, 2),
            (src + "attention_conv.base_kernel",),
            ((2, 2, hidden),),
        )
        add(
            dst + "attention_conv/kernel_projection",
            (kernel_rows, hidden),
            (src + "attention_conv.kernel_projection.weight",),
            ((kernel_rows, hidden),),
            matrix=True,
        )
        add(
            dst + "post_attention_norm",
            (hidden,),
            (src + "post_attention_layernorm.weight",),
            ((hidden,),),
        )
        add(
            dst + "mlp/gate_up",
            (2 * intermediate, hidden),
            (src + "mlp.gate_proj.weight", src + "mlp.up_proj.weight"),
            ((intermediate, hidden), (intermediate, hidden)),
            matrix=True,
        )
        add(
            dst + "mlp/down",
            (hidden, intermediate),
            (src + "mlp.down_proj.weight",),
            ((hidden, intermediate),),
            matrix=True,
        )
        add(
            dst + "mlp_conv/base_kernel",
            (hidden, 2, 2),
            (src + "mlp_conv.base_kernel",),
            ((2, 2, hidden),),
        )
        add(
            dst + "mlp_conv/kernel_projection",
            (kernel_rows, hidden),
            (src + "mlp_conv.kernel_projection.weight",),
            ((kernel_rows, hidden),),
            matrix=True,
        )
    add("final_norm", (hidden,), ("norm.weight",), ((hidden,),))
    add(
        "selector/hidden_projection",
        (SELECTOR_RANK, hidden),
        ("candidate_selector.hidden_projection.weight",),
        ((SELECTOR_RANK, hidden),),
        matrix=True,
    )
    for kind in ("predecessor", "successor"):
        add(
            f"selector/{kind}_codebook",
            (SELECTOR_RANK, geometry.vocab),
            (f"candidate_selector.{kind}_codebook",),
            ((geometry.vocab, SELECTOR_RANK),),
        )
    return tuple(tensors)


def require_config(path: Path, expected: dict[str, object]) -> None:
    """Raise ValueError unless every expected top-level config entry is present and equal."""
    config = json.loads(path.read_text())
    for name, value in expected.items():
        if config.get(name) != value:
            raise ValueError(f"DFlash2 config {name}: expected {value!r}, got {config.get(name)!r}")


def _chunks(data: memoryview) -> Iterator[memoryview]:
    raw = data.cast("B")
    for start in range(0, len(raw), 16 << 20):
        yield raw[start : start + (16 << 20)]


def append(
    base: Path,
    checkpoint: Path,
    output: Path,
    *,
    identity: ArtifactIdentity,
    plans: tuple[DrafterTensor, ...],
    validate_config: Callable[[Path], None],
) -> None:
    """Write `output`: every `base` object unchanged, then the companion objects of `plans`."""
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    torch.set_num_threads(8)
    validate_config(checkpoint / "config.json")
    with (
        Artifact.open(base) as source,
        ShardReader.from_file(checkpoint / "model.safetensors") as reader,
    ):
        if source.identity != identity:
            raise ValueError(f"the base must be {identity.model_id}/{identity.weights_id}")
        if any(obj.name.startswith("dflash/") for obj in source.objects):
            raise ValueError("the base already contains a DFlash2 companion")
        names = [name for plan in plans for name in plan.sources]
        metadata = reader.metadata(names)
        for plan in plans:
            for name, shape in zip(plan.sources, plan.source_shapes, strict=True):
                item = metadata[name]
                if item.dtype != "BF16" or tuple(item.shape) != shape:
                    raise ValueError(f"{name}: expected BF16 {shape}, got {item}")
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
                parts = [reader.get(name) for name in plan.sources]
                tensor = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
                if plan.spec.format == "NVFP4":
                    payload = encode_nvfp4_from_bf16(tensor, plan.spec.shape)
                else:
                    if not bool(torch.isfinite(tensor).all()):
                        raise ValueError(f"{plan.spec.name}: nonfinite checkpoint values")
                    payload = encode_direct(tensor, "BF16")
                writer.write(plan.spec.name, payload)
                print(plan.spec.name, flush=True)
    report = {
        "base": str(base.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "encoder": ENCODER_PROFILE,
        "companion_objects": len(plans),
        "matrices": "NVFP4",
        "selector_codebooks": "BF16",
    }
    output.with_suffix(output.suffix + ".conversion.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
