"""Append the causal Qwen4-35B-A3B DFlash2 companion: NVFP4 matrices and BF16 codebooks.

`docs/maintainer/qwen4-35b-a3b-artifact.md`, Section 11, is the authority for the companion's
objects. Only config JSON and safetensors data are read from the checkpoint; its Python code is
never imported. Run through Python 3.11 isolated mode with the trusted repository on sys.path.
The base artifact's object payloads are copied unchanged to a distinct output file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tools.artifact.container import ArtifactIdentity
from tools.convert.common import dflash2
from tools.convert.common.dflash2 import DrafterTensor

from .inventory import MODEL_ID, WEIGHTS_ID

__all__ = ["MODEL_ID", "WEIGHTS_ID", "DrafterTensor", "append", "inventory", "validate_config"]

GEOMETRY = dflash2.Dflash2Geometry(
    hidden=2048, intermediate=6144, query_heads=16, kv_heads=2, vocab=248320
)
FEATURE_LAYERS = (19, 23, 27, 31, 35)
ROPE = {
    "rope_theta": 10000000,
    "partial_rotary_factor": 1.0,
    "rope_type": "default",
    "use_fope": False,
}


def inventory() -> tuple[DrafterTensor, ...]:
    return dflash2.inventory(GEOMETRY)


def validate_config(path: Path) -> None:
    """The facts the family drafter (src/targets/qwen4) and the Qwen4 leaf geometry assume."""
    dflash2.require_config(
        path,
        {
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": GEOMETRY.hidden,
            "intermediate_size": GEOMETRY.intermediate,
            "num_hidden_layers": dflash2.LAYERS,
            "num_attention_heads": GEOMETRY.query_heads,
            "num_key_value_heads": GEOMETRY.kv_heads,
            "head_dim": dflash2.HEAD_DIM,
            "vocab_size": GEOMETRY.vocab,
            "draft_vocab_size": GEOMETRY.vocab,
            "sliding_window": 2048,
            "rms_norm_eps": 1e-6,
            "use_gemma_norm": False,
            "attention_bias": False,
            "attention_sink_bias": False,
            "is_causal": True,
            "has_embed_tokens": False,
            "hidden_act": "silu",
            "layer_types": ["sliding_attention"] * dflash2.LAYERS,
            "rope_is_neox_style": True,
            "rope_parameters": ROPE,
            "dflash_config": {
                "block_size": 8,
                "target_layer_ids": list(FEATURE_LAYERS),
                "num_target_layers": None,
                "mask_token_id": 248077,
                "mask_token": "<|MASK|>",
                "attention_mode": "gqa",
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": dflash2.SELECTOR_RANK,
                "selector_top_k": 16,
                "output_multiplier": 1.0,
                "final_logit_softcapping": None,
                "projector_type": None,
                "attention_sink_bias": False,
                "attention_value_scale": None,
            },
        },
    )


def append(base: Path, checkpoint: Path, output: Path) -> None:
    dflash2.append(
        base,
        checkpoint,
        output,
        identity=ArtifactIdentity(MODEL_ID, WEIGHTS_ID),
        plans=inventory(),
        validate_config=validate_config,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-artifact", required=True, type=Path)
    parser.add_argument("--dflash-model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    append(args.base_artifact, args.dflash_model, args.out)


if __name__ == "__main__":
    main()
