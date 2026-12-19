"""`row-group-scale-v1` (`FP8_E4M3FN_G32_UE8M0`): exact placement, sizes and word checks."""

from __future__ import annotations

import pytest
import torch

from tools.artifact.layouts import (
    decode_fp8_row_group_scaled_words,
    encode_fp8_row_group_scaled,
    encoded_size,
    row_group_scale_geometry,
)


def _words(rows: int, columns: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 256, (rows, columns), generator=generator, dtype=torch.uint8)
    codes[(codes & 0x7F) == 0x7F] = 0x38
    scales = torch.randint(10, 247, (rows, columns // 32), generator=generator, dtype=torch.uint8)
    return codes, scales


def test_geometry_and_encoded_size():
    geometry = row_group_scale_geometry("FP8_E4M3FN_G32_UE8M0", (3, 256))
    assert (
        geometry.code_plane_bytes,
        geometry.scale_plane_offset,
        geometry.scale_plane_bytes,
        geometry.payload_bytes,
    ) == (768, 768, 24, 792)
    assert encoded_size("row-group-scale-v1", "FP8_E4M3FN_G32_UE8M0", (1632, 3072)) == (
        1632 * 3072 + 1632 * 96
    )


def test_payload_places_codes_then_scales():
    codes, scales = _words(3, 768, seed=2)
    payload = encode_fp8_row_group_scaled(codes, scales, (3, 768))
    assert len(payload) == 3 * 768 + 72
    assert payload[: 3 * 768] == bytes(codes.reshape(-1).tolist())
    assert payload[3 * 768 :] == bytes(scales.reshape(-1).tolist())
    decoded_codes, decoded_scales = decode_fp8_row_group_scaled_words(payload, (3, 768))
    assert torch.equal(decoded_codes, codes)
    assert torch.equal(decoded_scales, scales)


@pytest.mark.parametrize("word", [0, 9, 247, 255])
def test_out_of_range_scales_are_rejected(word):
    codes, scales = _words(2, 256, seed=5)
    scales[1, 3] = word
    with pytest.raises(ValueError, match="scale bytes"):
        encode_fp8_row_group_scaled(codes, scales, (2, 256))
    good_codes, good_scales = _words(2, 256, seed=5)
    payload = bytearray(encode_fp8_row_group_scaled(good_codes, good_scales, (2, 256)))
    payload[512 + 11] = word
    with pytest.raises(ValueError, match="scale bytes"):
        decode_fp8_row_group_scaled_words(payload, (2, 256))


@pytest.mark.parametrize("word", [0x7F, 0xFF])
def test_nan_codes_are_rejected(word):
    codes, scales = _words(1, 256, seed=6)
    codes[0, 17] = word
    with pytest.raises(ValueError, match="finite E4M3FN"):
        encode_fp8_row_group_scaled(codes, scales, (1, 256))


def test_geometry_rejects_other_formats_and_shapes():
    with pytest.raises(ValueError, match="divisible by 256"):
        row_group_scale_geometry("FP8_E4M3FN_G32_UE8M0", (4, 224))
    with pytest.raises(ValueError, match="does not accept"):
        encoded_size("row-group-scale-v1", "FP8_E4M3FN_ROW_BF16S", (4, 256))
    with pytest.raises(TypeError, match="uint8"):
        encode_fp8_row_group_scaled(
            torch.zeros((1, 256), dtype=torch.int8),
            torch.full((1, 8), 127, dtype=torch.uint8),
            (1, 256),
        )
