"""Append the fixed Flash-Next DFlash2 companion: NVFP4 matrices and BF16 codebooks.

Only config JSON and safetensors data are read from the checkpoint; its Python code is never
imported. Run through Python 3.11 isolated mode with the trusted repository on sys.path.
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
    hidden=2560, intermediate=7680, query_heads=32, kv_heads=8, vocab=248320
)
FEATURE_LAYERS = (5, 15, 25, 35, 45)


def inventory() -> tuple[DrafterTensor, ...]:
    return dflash2.inventory(GEOMETRY)


def validate_config(path: Path) -> None:
    dflash2.require_config(
        path,
        {
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": GEOMETRY.hidden,
            "intermediate_size": GEOMETRY.intermediate,
            "num_hidden_layers": dflash2.LAYERS,
            "num_target_layers": 48,
            "num_attention_heads": GEOMETRY.query_heads,
            "num_key_value_heads": GEOMETRY.kv_heads,
            "head_dim": dflash2.HEAD_DIM,
            "vocab_size": GEOMETRY.vocab,
            "sliding_window": 2048,
            "rms_norm_eps": 1e-6,
            "attention_bias": False,
            "layer_types": ["sliding_attention"] * dflash2.LAYERS,
            "rope_parameters": {"rope_theta": 10000, "rope_type": "default"},
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 248077,
                "selector_rank": dflash2.SELECTOR_RANK,
                "selector_top_k": 16,
                "target_layer_ids": list(FEATURE_LAYERS),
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
