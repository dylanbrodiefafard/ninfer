"""The DeepSeek-V4.1-Flash converter's lossless transforms, ranking, closed inventory and
placement counts."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from tools.convert.deepseek_v4_1_flash import (
    append_dspark,
    convert,
    engram_tier,
    inventory,
    route_counts,
)
from tools.convert.deepseek_v4_1_flash.gguf import GgufModel, coder_shard_paths
from tools.reference.deepseek_v4_1_flash import codecs, ninfer_decode

GGUF_DIR = Path(
    os.environ.get(
        "NINFER_DS41_GGUF_DIR",
        "/mnt/mediapool/jared_things/local_llm/models/deepseek-v4.1-flash-1017-gguf",
    )
)


def _q8_0_blocks(scales, codes) -> np.ndarray:
    blocks = np.zeros((len(scales), 34), dtype=np.uint8)
    blocks[:, 0:2] = np.asarray(scales, dtype="<f2").view(np.uint8).reshape(-1, 2)
    blocks[:, 2:] = np.asarray(codes, dtype=np.int8).view(np.uint8)
    return blocks


def test_q8_0_canonicalization_preserves_values():
    rng = np.random.default_rng(3)
    codes = rng.integers(-127, 128, size=(4, 32))
    blocks = _q8_0_blocks([0.5, -0.25, 0.0, -0.0], codes)
    got_codes, got_scales = convert.canonical_w8_groups(blocks, "fixture")
    assert not np.signbit(got_scales).any() and (got_codes[2:] == 0).all()
    values = got_scales.astype(np.float64)[:, None] * got_codes
    assert np.array_equal(values, codecs.decode_q8_0(blocks).reshape(4, 32).astype(np.float64))
    for scale in (1.0, -1.0):  # -128 is outside W8 before and after negation
        with pytest.raises(ValueError, match="-128"):
            convert.canonical_w8_groups(_q8_0_blocks([scale], [[-128] + [0] * 31]), "fixture")
    with pytest.raises(ValueError, match="non-finite"):
        convert.canonical_w8_groups(_q8_0_blocks([np.inf], [[1] * 32]), "fixture")


def test_iq1_m_super_scale_matches_the_reference_decoder():
    blocks = np.random.default_rng(5).integers(0, 256, size=(4096, 56), dtype=np.uint8)
    ours = convert.iq1_m_super_scales(blocks).view(np.uint16)
    assert np.array_equal(ours, codecs.iq1m_scale(blocks).view(np.uint16))


@pytest.mark.parametrize("fmt", ["GGML_IQ2_XXS", "GGML_IQ2_XS", "GGML_IQ1_M"])
def test_reference_plane_decoder_is_the_gguf_value(fmt):
    """The `.ninfer` value decoder (written from storage-layouts.md) on an encoded plane equals the
    GGUF decoder on the source blocks, bit for bit."""
    from tools.artifact.ggml_layouts import encode_iq_lane_tiles_plane

    codec = fmt.removeprefix("GGML_")
    block_bytes = codecs.BLOCK[codec][0]
    rng = np.random.default_rng(11)
    blocks = rng.integers(0, 256, size=(64, 3, block_bytes), dtype=np.uint8)
    # Keep every FP16 d finite by clearing its exponent's top bit (bit 14): byte 1 of IQ2's d, and
    # bit 14 of IQ1_M's fourth scale word, which carries bits 12..15 of d.
    blocks[:, :, 55 if codec == "IQ1_M" else 1] &= 0xBF
    plane = encode_iq_lane_tiles_plane(blocks, fmt)
    stored = ninfer_decode.PLANE_DECODERS[fmt](plane, 64, 768)
    source = codecs.decode(codec, blocks).reshape(64, 768)
    assert np.array_equal(stored.view(np.uint32), source.view(np.uint32))


def test_hot_rows_rank_by_count_then_row():
    counts = np.array([0, 5, 2, 5, 2, 9, 2, 1], dtype=np.uint32)
    assert engram_tier.rank_hot_rows(counts, 5).tolist() == [5, 1, 3, 2, 4]
    with pytest.raises(ValueError):
        engram_tier.rank_hot_rows(counts, 8)


def test_plan_accounts_for_every_source_tensor_once():
    plans = inventory.build_plan(1)
    names = [plan.spec.name for plan in plans]
    assert len(names) == len(set(names)) == 968
    assert (
        sum(1 for p in plans if p.transform is inventory.Transform.IQ_GATE_UP) == inventory.LAYERS
    )
    assert len(inventory.expected_gguf_tensors()) == 1043


@pytest.mark.skipif(not GGUF_DIR.exists(), reason="the local Coder GGUF is not present")
def test_real_gguf_satisfies_the_closed_inventory():
    model = GgufModel(coder_shard_paths(GGUF_DIR))
    inventory.check_tensors(model.tensors)
    engram = inventory.check_metadata([shard.metadata for shard in model.shards])
    assert engram.head_offsets[1, 0] == inventory.ENGRAM_MODULE_ROWS[0]
    changed = [dict(shard.metadata) for shard in model.shards]
    changed[0]["deepseek41.expert_used_count"] = 8
    with pytest.raises(ValueError, match="expert_used_count"):
        inventory.check_metadata(changed)
    changed = [dict(shard.metadata) for shard in model.shards]
    changed[1]["deepseek41.unknown_key"] = 1
    with pytest.raises(ValueError, match="unknown metadata key"):
        inventory.check_metadata(changed)
    extra = dict(model.tensors)
    extra["blk.0.unexpected.weight"] = model.tensors["output_norm.weight"]
    with pytest.raises(ValueError, match="unknown"):
        inventory.check_tensors(extra)


def test_mxfp4_plane_decoder_is_the_segment_value():
    """The `.ninfer` MXFP4_E2M1 decoder on an encoded plane equals the segment formula of
    tensor-formats.md Section 3.7 (e2m1 * 2^(s - 127), even weight in the low nibble)."""
    from tools.artifact.ggml_layouts import encode_iq_lane_tiles_plane

    rng = np.random.default_rng(13)
    segments = rng.integers(0, 256, size=(32, 2, 136), dtype=np.uint8)
    segments[..., :8] = rng.integers(0, 253, size=(32, 2, 8), dtype=np.uint8)
    e2m1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
    codes = np.stack((segments[..., 8:] & 15, segments[..., 8:] >> 4), axis=-1).reshape(32, 2, 256)
    scale = np.repeat(np.ldexp(1.0, segments[..., :8].astype(np.int64) - 127), 32, axis=-1)
    expected = (e2m1[codes] * scale).reshape(32, 512)
    plane = encode_iq_lane_tiles_plane(segments, "MXFP4_E2M1")
    stored = ninfer_decode.PLANE_DECODERS["MXFP4_E2M1"](plane, 32, 512)
    assert np.array_equal(stored.astype(np.float64).view(np.uint64), expected.view(np.uint64))


@pytest.mark.parametrize(("base", "draft"), [("1017", "1214"), ("1214", "1017")])
def test_dspark_refuses_mixed_checkpoints(tmp_path, base, draft):
    variable = f"NINFER_DEEPSEEK_V4_1_FLASH_{base}_BASE"
    path = os.environ.get(variable)
    if not path:
        pytest.skip(f"set {variable} to the unappended checkpoint artifact")
    output = tmp_path / "mixed.ninfer"
    with pytest.raises(ValueError, match=f"checkpoint {base} does not match --checkpoint {draft}"):
        append_dspark.append(
            Path(path),
            tmp_path / "unused-draft-dir",
            output,
            kept_path=tmp_path / "unused-stage-keep.json",
            checkpoint=draft,
        )
    assert not output.exists()


def test_route_counts_of_dumps_or_served_profiles(tmp_path, monkeypatch, capsys):
    dump = tmp_path / "dump"
    dump.mkdir()
    (dump / "meta.json").write_text(json.dumps({"layers": 40, "topk": 6}))
    routes = np.zeros((2, 40, 6), dtype="<i2")
    routes[:, :, :] = np.arange(6, dtype="<i2")
    (dump / "routes.i16").write_bytes(routes.tobytes())
    start = tmp_path / "routes.json.1765000000-abc"
    start.mkdir()
    for sequence, count in ((0, 1), (1, 5)):
        matrix = [[0] * 192 for _ in range(40)]
        matrix[39][191] = count
        profile = {
            "version": 1,
            "identity": {"model_id": "deepseek-v4.1-flash", "weights_id": "gsq-rco-coder"},
            "rounds": count,
            "decode_lookups": matrix,
        }
        (start / f"routes-{sequence:06d}-1765000000.json").write_text(json.dumps(profile))
    output = tmp_path / "counts.h"

    def counts(*argv: str) -> tuple[list[int], str]:
        monkeypatch.setattr(sys, "argv", ["route_counts.py", *argv, "--output", str(output)])
        route_counts.main()
        text = output.read_text()
        body = text.split("= {")[1].split("};")[0].replace("ULL", "")
        return [int(v) for v in body.split(",") if v.strip()], text

    # Two dump tokens name experts 0..5 of every layer.
    values, _ = counts("--dump", str(dump))
    assert len(values) == 40 * 192 and values[0] == 2 and values[5] == 2 and values[6] == 0
    # The newest snapshot of the start holds five hits of the last record.
    values, text = counts("--profile", str(start))
    assert sum(values) == 5 and values[-1] == 5 and "5 served rounds" in text
    with pytest.raises(SystemExit):
        counts("--dump", str(dump), "--profile", str(start))

    flash_next = tmp_path / "routes-000000-1765000000.json"
    flash_next.write_text(
        json.dumps(
            {
                **profile,
                "identity": {"model_id": "qwen3.8-flash-next", "weights_id": "f3-fp8-nvfp4"},
            }
        )
    )
    monkeypatch.setattr(
        sys, "argv", ["route_counts.py", "--profile", str(flash_next), "--output", str(output)]
    )
    with pytest.raises(SystemExit) as exit_info:
        route_counts.main()
    assert exit_info.value.code == 2
    assert "route profile" in capsys.readouterr().err

    other = tmp_path / "other-start"
    other.mkdir()
    profile.update(checkpoint="1214", expert_profile="cal1", source_ids=[list(range(192))] * 40)
    (other / "routes-000000-1765000000.json").write_text(json.dumps(profile))
    with pytest.raises(ValueError, match="keep identities"):
        route_counts.merge_profiles([start, other], 24)
