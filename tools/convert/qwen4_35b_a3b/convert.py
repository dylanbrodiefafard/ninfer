"""Convert Qwen4-35B-A3B into the `qwen4-35b-a3b/nvfp4-fp8` `.ninfer` artifact.

Inputs are explicit paths: the BF16 Hugging Face checkpoint (dense tensors, config, frontend
files; its routed-expert tensors are never read) and the S2 quantization study root. The study's
FP8 GPTQ records and NVFP4 expert records are copied word for word; the attention input's query
and key rows are rounded to nearest from the checkpoint as the study's evaluation did; every other
tensor, including the BF16 token embedding, is an exact copy of its source words
(`docs/maintainer/qwen4-35b-a3b-artifact.md`).

    python3 -m tools.convert.qwen4_35b_a3b.convert \\
      --model /ssdpool2nvme/local_llm/models/qwen4-35b-a3b-bf16 \\
      --study /ssdpool2nvme/local_llm/qwen4-study \\
      --out models/qwen4-35b-a3b-nvfp4-fp8.ninfer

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
    FRONTEND_RESOURCES,
    HIDDEN,
    INTERMEDIATE,
    LAYERS,
    MATRIX_SCALES,
    MODEL_ID,
    ROUTED_RECORDS,
    STUDY_TRANSFORMS,
    WEIGHTS_ID,
    ObjectPlan,
    Transform,
    build_inventory,
)
from .materialize import encode_payload, encode_study_payload, materialize
from .study import Study
from .validate import validate_artifact

RECIPE_ID = "qwen4_35b_a3b_nvfp4_fp8-v1"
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


def preflight(plans: tuple[ObjectPlan, ...], reader: ShardReader, study: Study) -> None:
    """Require every checkpoint tensor (with its dtype) and study record before any output."""

    names = sorted(
        {
            name
            for plan in plans
            if plan.transform in _CHECKPOINT_TRANSFORMS
            for name in plan.sources
        }
        | {name for plan in plans for name in plan.reference}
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
    for plan in plans:
        if plan.transform is Transform.STUDY_FP8_ROWS:
            for key, name in zip(plan.sources, plan.reference, strict=True):
                study.fp8(key, tuple(reader.metadata([name])[name].shape))
        elif plan.transform is Transform.STUDY_ATTENTION_INPUT:
            name = plan.reference[2]
            study.fp8(plan.sources[0], tuple(reader.metadata([name])[name].shape))


def _expert_records(study: Study, scale_words: np.ndarray) -> Iterator[memoryview]:
    """Yield the records in (layer, expert) order and fill their multiplier words."""

    for layer in range(LAYERS):
        source = study.expert_layer(layer)
        for expert in range(EXPERTS):
            scale_words[layer, expert] = source.scale_words(expert)
            record = encode_expert_tiles_record(source.words(expert), E2M1, HIDDEN, INTERMEDIATE)
            yield memoryview(record.numpy())
        del source
        _log(f"  routed records: layer {layer} written")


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


def convert(model: Path, study_root: Path, output: Path) -> Path:
    started = time.perf_counter()
    config = validate_config(model)
    frontend = frontend_bytes(model)
    study = Study(study_root)
    plans = build_inventory(frontend)
    with ShardReader(model) as reader:
        preflight(plans, reader, study)
        # Create-only: claim the path before the writer truncates it.
        os.close(os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644))
        _log(f"preflight complete: {len(plans)} objects")
        scale_words = np.zeros((LAYERS, EXPERTS, 3), dtype=np.uint32)
        identity = ArtifactIdentity(MODEL_ID, WEIGHTS_ID)
        with ArtifactWriter(output, identity, [plan.spec for plan in plans]) as writer:
            for index, plan in enumerate(plans, start=1):
                name = plan.spec.name
                if plan.transform is Transform.RESOURCE:
                    payload: object = (model / plan.sources[0]).read_bytes()
                elif name == ROUTED_RECORDS:
                    payload = _expert_records(study, scale_words)
                elif name == MATRIX_SCALES:
                    # Written after the records, which filled every word.
                    payload = encode_direct(
                        torch.from_numpy(scale_words.view(np.float32).copy()), "FP32"
                    )
                elif plan.transform in STUDY_TRANSFORMS:
                    payload = encode_study_payload(plan, study, reader)
                else:
                    assert isinstance(plan.spec, TensorSpec)
                    payload = encode_payload(plan.spec, materialize(plan, reader))
                writer.write(name, payload)
                del payload
                _log(f"[{index}/{len(plans)}] {name}")
        objects = writer.objects
    write_seconds = time.perf_counter() - started
    _log(f"wrote {output} ({output.stat().st_size} bytes) in {write_seconds:.0f}s; validating")
    validation = validate_artifact(output, model, Study(study_root), frontend, _log)
    report = {
        "identity": {"model_id": MODEL_ID, "weights_id": WEIGHTS_ID},
        "target_key": "qwen4_35b_a3b",
        "recipe_id": RECIPE_ID,
        "encoders": {
            "fp8": "exact copy of the S2 study fp8_gptq records; attention q/k rows FP8 RTN",
            "routed_experts": "exact repack of the S2 study gptq_mse expert store",
        },
        "source": {
            "model": str(model.resolve()),
            "safetensors_index_sha256": hashlib.sha256(
                (model / "model.safetensors.index.json").read_bytes()
            ).hexdigest(),
            "study": str(study_root.resolve()),
            "study_files_sha256": dict(sorted(study.digests.items())),
        },
        "source_config": config,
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


def validate_only(model: Path, study_root: Path, artifact: Path) -> Path:
    validate_config(model)
    validation = validate_artifact(artifact, model, Study(study_root), frontend_bytes(model), _log)
    report = {
        "artifact": str(artifact.resolve()),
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
    parser.add_argument("--study", type=Path, required=True, help="S2 study root")
    parser.add_argument("--out", type=Path, required=True, help="artifact path (create-only)")
    parser.add_argument(
        "--validate-only", action="store_true", help="validate an existing --out artifact"
    )
    args = parser.parse_args()
    torch.set_num_threads(_THREADS)
    if args.validate_only:
        validate_only(args.model, args.study, args.out)
    else:
        convert(args.model, args.study, args.out)


if __name__ == "__main__":
    main()
