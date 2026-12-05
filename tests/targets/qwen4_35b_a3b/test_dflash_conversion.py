"""The Qwen4-35B-A3B DFlash2 companion: checkpoint-config facts and fused object shapes (CPU only).

The append transport itself is shared with Flash-Next (tools/convert/common/dflash2.py) and
covered by tests/targets/qwen3_8_flash_next/test_dflash_conversion.py.
"""

from __future__ import annotations

import copy
import json

import pytest

from tools.convert.qwen4_35b_a3b import dflash


def _config():
    return {
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_hidden_layers": 5,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "vocab_size": 248320,
        "draft_vocab_size": 248320,
        "sliding_window": 2048,
        "rms_norm_eps": 1e-6,
        "use_gemma_norm": False,
        "attention_bias": False,
        "attention_sink_bias": False,
        "is_causal": True,
        "has_embed_tokens": False,
        "hidden_act": "silu",
        "layer_types": ["sliding_attention"] * 5,
        "rope_is_neox_style": True,
        "rope_parameters": {
            "rope_theta": 10000000,
            "partial_rotary_factor": 1.0,
            "rope_type": "default",
            "use_fope": False,
        },
        "dflash_config": {
            "block_size": 8,
            "target_layer_ids": [19, 23, 27, 31, 35],
            "num_target_layers": None,
            "mask_token_id": 248077,
            "mask_token": "<|MASK|>",
            "attention_mode": "gqa",
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
            "output_multiplier": 1.0,
            "final_logit_softcapping": None,
            "projector_type": None,
            "attention_sink_bias": False,
            "attention_value_scale": None,
        },
    }


def test_inventory_has_the_qwen4_drafter_shapes():
    plans = {plan.spec.name: plan for plan in dflash.inventory()}
    assert len(plans) == 66
    assert sum(plan.spec.format == "NVFP4" for plan in plans.values()) == 32
    qkv = plans["dflash/layers/0/attention/query_key_value"]
    assert qkv.spec.shape == (2560, 2048)
    assert qkv.source_shapes == ((2048, 2048), (256, 2048), (256, 2048))
    assert plans["dflash/feature_projection"].spec.shape == (2048, 10240)
    assert plans["dflash/layers/4/attention/output"].spec.shape == (2048, 2048)
    assert plans["dflash/layers/4/mlp/gate_up"].spec.shape == (12288, 2048)
    assert plans["dflash/layers/4/mlp/down"].spec.shape == (2048, 6144)
    assert plans["dflash/layers/2/mlp_conv/kernel_projection"].spec.shape == (512, 2048)
    assert plans["dflash/layers/2/attention_conv/base_kernel"].source_shapes == ((2, 2, 2048),)
    assert plans["dflash/selector/successor_codebook"].spec.shape == (256, 248320)


def _edit(config, path, value):
    target = config
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("is_causal",), False),
        (("rope_parameters", "rope_theta"), 10000),
        (("num_key_value_heads",), 8),
        (("dflash_config", "target_layer_ids"), [5, 15, 25, 35, 45]),
        (("dflash_config", "attention_value_scale"), 0.5),
    ],
)
def test_config_check_rejects_a_different_drafter(tmp_path, path, value):
    good = tmp_path / "good.json"
    good.write_text(json.dumps(_config()))
    dflash.validate_config(good)
    config = copy.deepcopy(_config())
    _edit(config, path, value)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        dflash.validate_config(bad)
