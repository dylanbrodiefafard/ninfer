"""Mistral 5 Nano conversion: the MXFP8 encoder against the validator's FP64 E4M3 oracle, its
stored-scale and range checks, and the inventory's block and routed-record mapping."""

from __future__ import annotations

import pytest
import torch

from tools.convert.mistral5_nano import inventory, mxfp8
from tools.convert.mistral5_nano.validate import e4m3_oracle


def _all_finite_bf16(columns: int) -> torch.Tensor:
    words = torch.arange(0, 1 << 16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    finite = words[torch.isfinite(words.float())]
    return finite[: finite.numel() // columns * columns].reshape(-1, columns)


def _oracle_codes(weight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    rows, columns = weight.shape
    exponent = scales.to(torch.float64) - 127.0
    scaled = weight.double().reshape(rows, columns // 32, 32) * torch.pow(2.0, -exponent).unsqueeze(
        -1
    )
    return e4m3_oracle(scaled.clamp(-448.0, 448.0)).reshape(rows, columns)


def test_rule_encoding_of_every_finite_bf16_value_matches_the_oracle() -> None:
    weight = _all_finite_bf16(256)
    for permutation in (
        None,
        torch.randperm(weight.numel(), generator=torch.Generator().manual_seed(1)),
    ):
        shuffled = (
            weight if permutation is None else weight.reshape(-1)[permutation].reshape(weight.shape)
        )
        rule = mxfp8.rule_scale_bytes(shuffled)
        shuffled = shuffled[((rule >= mxfp8.SCALE_MIN) & (rule <= mxfp8.SCALE_MAX)).all(dim=1)]
        codes, scales = mxfp8.encode(shuffled, None, "every_bf16")
        assert shuffled.shape[0] > 100
        amax = shuffled.double().abs().reshape(shuffled.shape[0], -1, 32).amax(dim=-1)
        upper = 448.0 * torch.pow(2.0, scales.double() - 127.0)
        assert bool(
            torch.where(amax > 0, (amax > upper / 2) & (amax <= upper), scales == 127).all()
        )
        assert torch.equal(codes, _oracle_codes(shuffled, scales))


def test_e4m3_oracle_rounds_midpoints_to_even_codes() -> None:
    words = torch.arange(0, 256, dtype=torch.int32).to(torch.uint8)
    values = words[(words & 0x7F) != 0x7F].view(torch.float8_e4m3fn).double()
    values = values[values >= 0].unique().sort().values
    midpoints = (values[1:] + values[:-1]) / 2
    codes = e4m3_oracle(midpoints).to(torch.int32)
    # Each midpoint sits between consecutive codes n and n + 1 and rounds to the even one.
    below = torch.arange(midpoints.numel(), dtype=torch.int32)
    assert torch.equal(codes, below + (below % 2))
    assert torch.equal(e4m3_oracle(-midpoints).to(torch.int32), codes | 0x80)
    assert int(e4m3_oracle(torch.tensor([-0.0], dtype=torch.float64))) == 0x80


def test_stored_scales_are_checked_against_the_rule() -> None:
    weight = torch.randn((4, 64), generator=torch.Generator().manual_seed(2)).to(torch.bfloat16)
    rule = mxfp8.rule_scale_bytes(weight)
    qscale = torch.pow(2.0, rule.float() - 127.0)
    codes, scales = mxfp8.encode(weight, qscale, "stored")
    assert torch.equal(scales.to(torch.int32), rule)
    assert torch.equal(codes, _oracle_codes(weight, scales))
    doubled = qscale.clone()
    doubled[2, 1] *= 2
    with pytest.raises(mxfp8.Mxfp8Error, match="row 2, group 1"):
        mxfp8.encode(weight, doubled, "stored")
    inexact = qscale.clone()
    inexact[0, 0] *= 1.5
    with pytest.raises(mxfp8.Mxfp8Error, match="power of two"):
        mxfp8.encode(weight, inexact, "stored")


def test_zero_blocks_and_out_of_range_scales() -> None:
    weight = torch.zeros((1, 64), dtype=torch.bfloat16)
    weight[0, 32] = -0.0
    weight[0, 40] = 3.0
    codes, scales = mxfp8.encode(weight, None, "zero")
    assert scales.tolist() == [[127, 127 - 7]]
    assert int(codes[0, 0]) == 0x00 and int(codes[0, 33]) == 0x00
    tiny = torch.full((1, 32), 2.0**-120, dtype=torch.bfloat16)
    with pytest.raises(mxfp8.Mxfp8Error, match=r"outside \[10, 246\]"):
        mxfp8.encode(tiny, None, "tiny")


def test_inventory_blocks_and_routed_record_mapping() -> None:
    blocks = inventory.checked_blocks(inventory.HYBRID_LAYER_PATTERN)
    prefixes = inventory.moe_prefixes(blocks)
    assert len(prefixes) == 28
    assert (prefixes[0], prefixes[-1]) == ("layers.5.", "layers.66.")
    plans = inventory.build_inventory(blocks, tokenizer_bytes=1)
    names = [plan.spec.name for plan in plans]
    assert len(names) == len(set(names)) == 850
    assert names[:2] == ["frontend/tekken.json", "text/token_embedding"]
    assert names[-1] == inventory.ROUTED_RECORDS
    assert plans[-1].spec.shape == (28 * 512, 768, 4096)
    dense_up = next(plan for plan in plans if plan.spec.name == "text/blocks/1/ffn/up")
    assert dense_up.sources == ("layers.3.ffn.ffn.w1.weight",)
    assert dense_up.scales == ("layers.3.ffn.ffn.w1.qscale_weight",)
    with pytest.raises(ValueError):
        inventory.checked_blocks(inventory.HYBRID_LAYER_PATTERN.replace("*E", "ME", 1))
