"""Convert Qwen4-35B-A3B into the `qwen4-35b-a3b/nvfp4-fp8` `.ninfer` artifact.

The input is the BF16 Hugging Face checkpoint (`Qwen/Qwen4-35B-A3B`). `--quant` selects how the
FP8 matrices and the NVFP4 routed experts are quantized
(`docs/maintainer/qwen4-35b-a3b-artifact.md`, Section 3):

- `rtn` (calibration-free): every FP8 matrix is row round-to-nearest and every routed expert is
  stored-scale MSE NVFP4, both encoded from the checkpoint; the expert search runs on `--device`
  (default `cuda`);
- `gptq`: the S2 quantization study's FP8 GPTQ records and NVFP4 expert records under `--study`
  are copied word for word, and the checkpoint's routed-expert tensors are never read.

In both modes the attention input's query and key rows are round-to-nearest, and every other
tensor, including the BF16 token embedding, is an exact copy of its source words.

    python3 -m tools.convert.qwen4_35b_a3b.convert --quant rtn \\
      --model $MODELS/qwen4-35b-a3b-bf16 --out models/qwen4-35b-a3b-nvfp4-fp8.ninfer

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
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

from tools.artifact.container import ArtifactIdentity, ArtifactWriter, TensorSpec
from tools.artifact.layouts import encode_direct, encode_expert_tiles_record
from tools.convert.common.safetensors import ShardReader
from tools.convert.qwen3_6.common import conversion as family_conversion

from .inventory import (
    E2M1,
    EXPERTS,
    FP8_TRANSFORMS,
    FRONTEND_RESOURCES,
    HIDDEN,
    INTERMEDIATE,
    LAYERS,
    MATRIX_SCALES,
    MODEL_ID,
    ROUTED_RECORDS,
    WEIGHTS_ID,
    ObjectPlan,
    Quantization,
    Transform,
    build_inventory,
)
from .materialize import encode_fp8_payload, encode_payload, materialize
from .rtn import EncodedExperts, RtnExperts, expert_checkpoint_names, expert_tensor_names
from .study import ExpertLayer, Study
from .validate import validate_artifact

RECIPE_IDS = {
    Quantization.RTN: "qwen4_35b_a3b_nvfp4_fp8-rtn-v1",
    Quantization.GPTQ: "qwen4_35b_a3b_nvfp4_fp8-v1",
}
ENCODERS = {
    Quantization.RTN: {
        "fp8": "FP8 row round-to-nearest of every FP8 matrix",
        "routed_experts": "stored-scale MSE NVFP4 (upstream stored_scale_mse selection, column-order "
        "error sums) from the checkpoint",
    },
    Quantization.GPTQ: {
        "fp8": "exact copy of the S2 study fp8_gptq records; attention q/k rows FP8 RTN",
        "routed_experts": "exact repack of the S2 study gptq_mse expert store",
    },
}
TOKEN_DOMAIN = 248077
_THREADS = 8

_TEXT_CONFIG = {
    "hidden_size": HIDDEN,
    "num_hidden_layers": LAYERS,
    "full_attention_interval": 4,
    "num_experts": EXPERTS,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": INTERMEDIATE,
    "shared_expert_intermediate_size": INTERMEDIATE,
    "hc_count": 4,
    "hc_lowrank": 256,
    "head_dim": 256,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "indexer_head_dim": 128,
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "ple_conv_kernel_size": 4,
    "ple_embed_dim": HIDDEN,
    "ple_layer_ids": [2],
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "split_ngram_parts": 128,
    "vocab_size": 248320,
    "tie_word_embeddings": False,
    "output_gate_type": "sigmoid",
}


def _log(message: str) -> None:
    print(message, flush=True)


def validate_config(model_dir: Path) -> dict[str, object]:
    config = family_conversion.load_json(model_dir / "config.json")
    text = config.get("text_config")
    if not isinstance(text, dict):
        raise ValueError("config.json has no text_config")
    family_conversion.check_members("text_config", text, _TEXT_CONFIG)
    expected_types = [
        "full_attention" if layer % 4 == 3 else "linear_attention" for layer in range(LAYERS)
    ]
    if text.get("layer_types") != expected_types:
        raise ValueError("text_config.layer_types is not three GDN layers per QSA layer")
    return {"model_type": config.get("model_type"), **{name: text[name] for name in _TEXT_CONFIG}}


def frontend_bytes(model_dir: Path) -> dict[str, int]:
    """Resource sizes; also requires the tokenizer's token domain to be the registered one."""

    tokenizer = json.loads((model_dir / FRONTEND_RESOURCES["tokenizer.json"]).read_text())
    ids = list(tokenizer["model"]["vocab"].values()) + [
        token["id"] for token in tokenizer.get("added_tokens", [])
    ]
    if max(ids) + 1 != TOKEN_DOMAIN or len(set(ids)) != TOKEN_DOMAIN:
        raise ValueError(f"the tokenizer's token domain is not [0, {TOKEN_DOMAIN})")
    return {name: (model_dir / path).stat().st_size for name, path in FRONTEND_RESOURCES.items()}


_CHECKPOINT_TRANSFORMS = frozenset(
    (
        Transform.ROWS,
        Transform.INDEX_QUERY,
        Transform.INDEX_KEY,
        Transform.MOE_CONTROL,
        Transform.CONV_TAP_MAJOR,
        Transform.CONV_TAPS_FASTEST,
        Transform.WIDEN_FP32,
        Transform.INT64_WORDS,
    )
)


def preflight(plans: tuple[ObjectPlan, ...], reader: ShardReader, study: Study | None) -> None:
    """Require every checkpoint tensor (with its dtype) and study record before any output.

    Without a study (`rtn` mode) the routed-expert tensors are checkpoint inputs too.
    """

    names = sorted(
        {
            name
            for plan in plans
            if plan.transform in _CHECKPOINT_TRANSFORMS
            for name in plan.sources
        }
        | {name for plan in plans for name in plan.reference}
        | (set(expert_checkpoint_names()) if study is None else set())
    )
    missing = [name for name in names if not reader.has(name)]
    if missing:
        raise ValueError("source checkpoint lacks: " + ", ".join(missing[:8]))
    wrong = [
        name
        for name, item in reader.metadata(names).items()
        if item.dtype
        != ("I64" if name.endswith(("multipliers", "offsets", "vocab_sizes")) else "BF16")
    ]
    if wrong:
        raise ValueError("unexpected source dtypes: " + ", ".join(wrong[:8]))
    if study is None:
        shapes = reader.metadata(expert_checkpoint_names())
        for layer in range(LAYERS):
            gate_up, down = expert_tensor_names(layer)
            if shapes[gate_up].shape != (EXPERTS, 2 * INTERMEDIATE, HIDDEN) or shapes[
                down
            ].shape != (EXPERTS, HIDDEN, INTERMEDIATE):
                raise ValueError(f"layer {layer}: routed-expert tensors have unexpected shapes")
        return
    for plan in plans:
        if plan.transform is Transform.FP8_ROWS:
            for key, name in zip(plan.sources, plan.reference, strict=True):
                study.fp8(key, tuple(reader.metadata([name])[name].shape))
        elif plan.transform is Transform.FP8_ATTENTION_INPUT:
            name = plan.reference[2]
            study.fp8(plan.sources[0], tuple(reader.metadata([name])[name].shape))


def _expert_records(experts: Study | RtnExperts, scale_words: np.ndarray) -> Iterator[memoryview]:
    """Yield the records in (layer, expert) order and fill their multiplier words."""

    for layer in range(LAYERS):
        started = time.perf_counter()
        source: ExpertLayer | EncodedExperts = experts.expert_layer(layer)
        for expert in range(EXPERTS):
            scale_words[layer, expert] = source.scale_words(expert)
            record = encode_expert_tiles_record(source.words(expert), E2M1, HIDDEN, INTERMEDIATE)
            yield memoryview(record.numpy())
        del source
        _log(f"  routed records: layer {layer} written ({time.perf_counter() - started:.1f}s)")


def _inventory_summary(plans: tuple[ObjectPlan, ...], objects) -> dict[str, object]:
    by_family: Counter[str] = Counter()
    by_format: Counter[str] = Counter()
    for plan, obj in zip(plans, objects, strict=True):
        by_family[plan.family.value] += obj.bytes
        key = plan.spec.format if isinstance(plan.spec, TensorSpec) else plan.spec.encoding
        by_format[key] += obj.bytes
    return {
        "objects": len(plans),
        "tensors": sum(isinstance(plan.spec, TensorSpec) for plan in plans),
        "resources": sum(not isinstance(plan.spec, TensorSpec) for plan in plans),
        "payload_bytes_by_family": dict(sorted(by_family.items())),
        "payload_bytes_by_format": dict(sorted(by_format.items())),
        "payload_bytes": sum(obj.bytes for obj in objects),
    }


def _peak_rss_bytes() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def convert(
    model: Path,
    quantization: Quantization,
    study_root: Path | None,
    device: torch.device,
    output: Path,
) -> Path:
    started = time.perf_counter()
    config = validate_config(model)
    frontend = frontend_bytes(model)
    study = Study(study_root) if study_root is not None else None
    plans = build_inventory(frontend)
    with ShardReader(model) as reader:
        preflight(plans, reader, study)
        experts = study if study is not None else RtnExperts(reader, device)
        # Create-only: claim the path before the writer truncates it.
        os.close(os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644))
        _log(f"preflight complete: {len(plans)} objects, quantization {quantization.value}")
        scale_words = np.zeros((LAYERS, EXPERTS, 3), dtype=np.uint32)
        identity = ArtifactIdentity(MODEL_ID, WEIGHTS_ID)
        with ArtifactWriter(output, identity, [plan.spec for plan in plans]) as writer:
            for index, plan in enumerate(plans, start=1):
                name = plan.spec.name
                if plan.transform is Transform.RESOURCE:
                    payload: object = (model / plan.sources[0]).read_bytes()
                elif name == ROUTED_RECORDS:
                    payload = _expert_records(experts, scale_words)
                elif name == MATRIX_SCALES:
                    # Written after the records, which filled every word.
                    payload = encode_direct(
                        torch.from_numpy(scale_words.view(np.float32).copy()), "FP32"
                    )
                elif plan.transform in FP8_TRANSFORMS:
                    payload = encode_fp8_payload(plan, reader, study)
                else:
                    assert isinstance(plan.spec, TensorSpec)
                    payload = encode_payload(plan.spec, materialize(plan, reader))
                writer.write(name, payload)
                del payload
                _log(f"[{index}/{len(plans)}] {name}")
        objects = writer.objects
    write_seconds = time.perf_counter() - started
    _log(f"wrote {output} ({output.stat().st_size} bytes) in {write_seconds:.0f}s; validating")
    validation = validate_artifact(
        output, model, Study(study_root) if study_root is not None else None, frontend, _log
    )
    source: dict[str, object] = {
        "model": str(model.resolve()),
        "safetensors_index_sha256": hashlib.sha256(
            (model / "model.safetensors.index.json").read_bytes()
        ).hexdigest(),
    }
    if study is not None and study_root is not None:
        source["study"] = str(study_root.resolve())
        source["study_files_sha256"] = dict(sorted(study.digests.items()))
    report = {
        "identity": {"model_id": MODEL_ID, "weights_id": WEIGHTS_ID},
        "target_key": "qwen4_35b_a3b",
        "quantization": quantization.value,
        "recipe_id": RECIPE_IDS[quantization],
        "encoders": ENCODERS[quantization],
        "source": source,
        "source_config": config,
        "converter": {
            "revision": family_conversion.converter_revision(Path(__file__).resolve().parents[3]),
            "environment": family_conversion.environment(device),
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


def validate_only(
    model: Path, quantization: Quantization, study_root: Path | None, artifact: Path
) -> Path:
    validate_config(model)
    study = Study(study_root) if study_root is not None else None
    validation = validate_artifact(artifact, model, study, frontend_bytes(model), _log)
    report = {
        "artifact": str(artifact.resolve()),
        "quantization": quantization.value,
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
    parser.add_argument("--model", type=Path, required=True, help="BF16 checkpoint directory")
    parser.add_argument(
        "--quant",
        choices=[mode.value for mode in Quantization],
        required=True,
        help="rtn (calibration-free) or gptq (S2 study payloads)",
    )
    parser.add_argument("--study", type=Path, help="S2 study root (required by --quant gptq)")
    parser.add_argument(
        "--device",
        type=torch.device,
        help="device of the rtn expert encoder (default cuda; cpu takes hours)",
    )
    parser.add_argument("--out", type=Path, required=True, help="artifact path (create-only)")
    parser.add_argument(
        "--validate-only", action="store_true", help="validate an existing --out artifact"
    )
    args = parser.parse_args()
    quantization = Quantization(args.quant)
    if (quantization is Quantization.GPTQ) != (args.study is not None):
        parser.error("--study is required by --quant gptq and rejected by --quant rtn")
    if quantization is Quantization.GPTQ and args.device is not None:
        parser.error("--device applies only to --quant rtn")
    # The gptq mode and validation encode nothing on a device.
    device = torch.device("cpu") if quantization is Quantization.GPTQ else args.device
    if device is None:
        device = torch.device("cuda")
    if not args.validate_only and device.type == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda: CUDA is not available to this PyTorch")
    torch.set_num_threads(_THREADS)
    if args.validate_only:
        validate_only(args.model, quantization, args.study, args.out)
    else:
        convert(args.model, quantization, args.study, device, args.out)


if __name__ == "__main__":
    main()
