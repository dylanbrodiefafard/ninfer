"""Qwen4-35B-A3B conversion: the FP8 round-to-nearest codec against its table oracle, the
stored-scale MSE NVFP4 expert codec against its exhaustive search oracle, the attention-input row
map, MoE control packing, the inventory, study record checks on synthetic records in the study's
NPZ format, and routed-record round trips."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from tools.artifact.layouts import decode_expert_tiles_record, encode_expert_tiles_record
from tools.convert.qwen4_35b_a3b import inventory
from tools.convert.qwen4_35b_a3b.materialize import (
    attention_input_rows,
    fp8_rtn_rows,
    pack_moe_control,
)
from tools.convert.qwen4_35b_a3b.rtn import (
    EncodedExperts,
    matrix_divisors,
    mse_oracle,
    nvfp4_mse_bank,
    reference_divisor,
)
from tools.convert.qwen4_35b_a3b.study import ExpertLayer, Study, StudyError
from tools.convert.qwen4_35b_a3b.validate import rtn_oracle, source_row


def _words(scales: torch.Tensor) -> np.ndarray:
    return scales.view(torch.int16).numpy().view(np.uint16)


def test_fp8_round_to_nearest_matches_the_table_oracle_on_ties_and_edges() -> None:
    rows = torch.zeros((4, 64), dtype=torch.float32)
    # Row 0: amax 448 gives multiplier 1.0, so values are their own quotients. 1.0625 lies midway
    # between 1.0 (0x38, even) and 1.125; 1.1875 midway between 1.125 and 1.25 (0x3A, even).
    rows[0, :6] = torch.tensor([448.0, 1.0625, 1.1875, -1.0625, 2.0**-10, -(2.0**-11)])
    # Row 1 stays zero: multiplier 0 and every code +0.
    rows[2] = torch.linspace(-3.0e-3, 2.0e-3, 64)
    rows[3, 0] = 1.0e4  # saturating multiplier rounding
    rows[3, 1] = -7.0e3
    weight = rows.bfloat16()
    codes, scales = fp8_rtn_rows(weight)
    want_codes, want_scales = rtn_oracle(weight.float().numpy())
    assert np.array_equal(codes.numpy(), want_codes)
    assert np.array_equal(_words(scales), want_scales)
    assert codes[0, 1].item() == 0x38 and codes[0, 2].item() == 0x3A and codes[0, 3].item() == 0xB8
    assert codes[0, 5].item() == 0x80  # a negative value rounding to zero keeps its sign
    assert not codes[1].any() and _words(scales)[1] == 0


def test_fp8_round_to_nearest_matches_the_oracle_on_random_rows() -> None:
    generator = torch.Generator().manual_seed(7)
    magnitudes = torch.logspace(-9, 3, 128).unsqueeze(1)
    weight = (torch.randn((128, 512), generator=generator) * magnitudes).bfloat16()
    codes, scales = fp8_rtn_rows(weight)
    want_codes, want_scales = rtn_oracle(weight.float().numpy())
    assert np.array_equal(codes.numpy(), want_codes)
    assert np.array_equal(_words(scales), want_scales)


def _bank_against_oracle(bank: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    codes, scales, multipliers = nvfp4_mse_bank(bank, torch.device("cpu"))
    for expert in range(bank.shape[0]):
        maximum = float(bank[expert].float().abs().max())
        divisor, multiplier_word = reference_divisor(maximum)
        assert int(multipliers[expert : expert + 1].view(torch.int32)) & 0xFFFFFFFF == (
            multiplier_word
        )
        rows = bank[expert].float().numpy()
        want_codes, want_scales = mse_oracle(rows, np.full(rows.shape[0], divisor, np.float32))
        assert np.array_equal(codes[expert].numpy(), want_codes)
        assert np.array_equal(scales[expert].numpy(), want_scales)
    return codes, scales, multipliers


def test_nvfp4_mse_matches_the_search_oracle_on_exact_ties() -> None:
    # amax 2688 gives divisor 1, so the targets are the values themselves. Multiples of 1/8 sit
    # exactly on E2M1 midpoints for many scale words and give equal errors for several words.
    generator = torch.Generator().manual_seed(11)
    steps = torch.randint(-48, 49, (2, 8, 64), generator=generator).float() / 8
    steps[0, 0, 0] = 2688.0
    steps[1, 0, 0] = -2688.0
    steps[:, 1, :16] = 0.0  # an all-zero group
    steps[:, 2, :16] = -0.0  # an all-negative-zero group stores positive codes
    steps[:, 3, 16:32] = 1.0  # an equal-error tie between words; the smallest word wins
    steps[:, 4, 32] = -0.0  # a negative zero in a nonzero group keeps its sign bit
    codes, scales, multipliers = _bank_against_oracle(steps.bfloat16())
    assert not codes[:, 1:3, :16].any() and not scales[:, 1:3, 0].any()
    assert codes[0, 4, 32].item() == 8
    # 1.0 is exact at magnitude 4 with scale 0.25 (word 0x28) and at every larger exact scale.
    assert scales[0, 3, 1].item() == 0x28 and (codes[0, 3, 16:32] == 6).all()
    assert int(multipliers[0:1].view(torch.int32)) == 0x3F800000


def test_nvfp4_mse_matches_the_search_oracle_on_random_banks() -> None:
    generator = torch.Generator().manual_seed(5)
    magnitudes = torch.tensor([1e-3, 3e-2, 0.7, 40.0]).reshape(4, 1, 1)
    bank = torch.randn((4, 16, 128), generator=generator) * magnitudes
    bank[2] = torch.randn((16, 128), generator=generator).pow(3)  # heavy tails
    bank[3, 5] = 0.0
    _bank_against_oracle(bank.bfloat16())


def test_nvfp4_mse_chunks_spanning_matrices_equal_one_chunk() -> None:
    generator = torch.Generator().manual_seed(13)
    bank = (
        torch.randn((3, 4, 48), generator=generator) * torch.tensor([0.1, 5.0, 1e-4])[:, None, None]
    ).bfloat16()
    whole = nvfp4_mse_bank(bank, torch.device("cpu"))
    # 3 x 4 x 48 / 16 = 36 groups; chunks of 5 cross every matrix boundary.
    chunked = nvfp4_mse_bank(bank, torch.device("cpu"), chunk_groups=5)
    for have, want in zip(chunked, whole, strict=True):
        assert torch.equal(have, want)
    _bank_against_oracle(bank)


def test_nvfp4_mse_zero_matrix_has_unit_multiplier() -> None:
    codes, scales, multipliers = nvfp4_mse_bank(
        torch.zeros((1, 4, 32), dtype=torch.bfloat16), torch.device("cpu")
    )
    assert not codes.any() and not scales.any() and multipliers.item() == 1.0


def test_matrix_divisors_match_the_independent_derivation() -> None:
    generator = np.random.default_rng(9)
    maxima = np.concatenate(
        [np.exp(generator.uniform(-30, 30, 4000)), [0.0, 1.0, 2688.0, 3.0e38]]
    ).astype(np.float32)
    divisors, multipliers = matrix_divisors(torch.from_numpy(maxima))
    for index, maximum in enumerate(maxima.tolist()):
        divisor, multiplier_word = reference_divisor(maximum)
        assert divisors[index].item() == float(divisor)
        assert int(multipliers[index : index + 1].view(torch.int32)) & 0xFFFFFFFF == (
            multiplier_word
        )


def test_encoded_experts_split_gate_and_up_and_share_their_multiplier() -> None:
    gate_up = torch.arange(2 * 1024 * 4, dtype=torch.uint8).reshape(2, 1024, 4)
    down = torch.zeros((2, 2048, 1), dtype=torch.uint8)
    multipliers = torch.tensor([0.25, 0.5])
    experts = EncodedExperts(gate_up, gate_up, multipliers, down, down, multipliers * 2)
    words = experts.words(1)
    assert torch.equal(words.gate.codes, gate_up[1, :512])
    assert torch.equal(words.up.scales, gate_up[1, 512:])
    assert experts.scale_words(1) == (0x3F000000, 0x3F000000, 0x3F800000)


def test_attention_input_rows_de_interleave_query_and_gate() -> None:
    rows = attention_input_rows()
    assert rows.tolist() == [source_row(row) for row in range(9216)]
    assert sorted(rows.tolist()) == list(range(9216))
    assert rows[255].item() == 255 and rows[256].item() == 512  # query head 1 starts at 512
    assert rows[4096].item() == 8192  # key
    assert rows[4608].item() == 256  # gate head 0
    assert rows[8704].item() == 8704  # value


def test_moe_control_packs_router_shared_gate_and_zero_rows() -> None:
    router = torch.arange(256 * 4, dtype=torch.float32).reshape(256, 4).bfloat16()
    shared = torch.full((1, 4), -2.0).bfloat16()
    packed = pack_moe_control(router, shared)
    assert packed.shape == (288, 4)
    assert torch.equal(packed[:256], router) and torch.equal(packed[256], shared[0])
    assert not packed[257:].view(torch.int16).any()


def test_inventory_matches_the_contract_summary() -> None:
    sizes = dict.fromkeys(inventory.FRONTEND_RESOURCES, 1)
    plans = inventory.build_inventory(sizes)
    names = [plan.spec.name for plan in plans]
    assert len(plans) == 792 and len(set(names)) == 792
    specs = {plan.spec.name: plan.spec for plan in plans}
    assert specs["text/layers/3/attention/query_key_gate_value"].shape == (9216, 2048)
    assert specs["text/layers/0/gdn/query_key_value_z"].shape == (12288, 2048)
    assert specs["text/layers/39/moe/shared_down"].shape == (2048, 512)
    assert specs["text/routed_experts/records"].shape == (10240, 2048, 512)
    assert specs["text/routed_experts/matrix_scales"].shape == (40, 256, 3)
    assert names.index("text/layers/1/ple/key_projection") < names.index(
        "text/layers/1/mixer_hyper_connection/norm"
    )
    assert "text/final_hyper_connection/write" not in specs


class _StudyDir:
    """A study root holding the calibration manifest, the expert manifest and FP8 records."""

    def __init__(self, root) -> None:
        self.root = root
        self.matrices: dict[str, object] = {}
        (root / "quant" / "experts" / "gptq_mse").mkdir(parents=True)
        (root / "results").mkdir()
        manifest = {"calib_sha256": "abc", "completed_layers": list(range(40))}
        (root / "quant/experts/gptq_mse/manifest.json").write_text(json.dumps(manifest))
        self._write_calibration()

    def _write_calibration(self) -> None:
        calibration = {"status": "complete", "token_sha256": "abc", "matrices": self.matrices}
        (self.root / "results/calibration.json").write_text(json.dumps(calibration))

    def add(self, key: str, codes, scales, *, damping=0.1, selected=0.1, global_scale=1.0) -> None:
        layer, hf_key = key.split(":", 1)
        path = self.root / "quant" / "dense" / layer / hf_key
        path.mkdir(parents=True)
        np.savez(
            path / "fp8_gptq.npz",
            q=codes,
            scale=scales,
            global_scale=np.array(global_scale, np.float32),
            method="fp8_gptq",
            damping=damping,
        )
        self.matrices[key] = {
            "shape": list(codes.shape),
            "selected_damping": {"fp8_gptq": selected},
        }
        self._write_calibration()


def test_study_fp8_records_are_read_exactly_and_checked(tmp_path) -> None:
    study_dir = _StudyDir(tmp_path)
    codes = np.arange(24, dtype=np.uint8).reshape(4, 6)
    scales = np.array([[0x3F80], [0x0000], [0xBF00], [0x4000]], dtype=np.uint16)
    study_dir.add("0:a.weight", codes, scales)
    study_dir.add("0:b.weight", codes, scales, damping=0.3)
    study_dir.add("0:c.weight", codes, scales, global_scale=2.0)
    study = Study(tmp_path)
    got_codes, got_scales = study.fp8("0:a.weight", (4, 6))
    assert np.array_equal(got_codes.numpy(), codes)
    assert np.array_equal(_words(got_scales), scales.reshape(-1))
    assert "quant/dense/0/a.weight/fp8_gptq.npz" in study.digests
    with pytest.raises(StudyError, match="damping"):
        study.fp8("0:b.weight", (4, 6))
    with pytest.raises(StudyError, match="global_scale"):
        study.fp8("0:c.weight", (4, 6))
    with pytest.raises(StudyError, match="calibrated shape"):
        study.fp8("0:a.weight", (4, 7))
    with pytest.raises(StudyError, match="not in"):
        study.fp8("1:a.weight", (4, 6))


def test_expert_words_round_trip_through_the_record_layout() -> None:
    generator = np.random.default_rng(3)
    experts = 2

    def array(name, shape):
        return generator.integers(0, 256, size=shape, dtype=np.uint8)

    arrays = {
        "gu_q": array("gu_q", (experts, 1024, 1024)),
        "gu_s": generator.integers(0, 0x7F, size=(experts, 1024, 128), dtype=np.uint8),
        "gu_g": np.array([0.25, 0.5], np.float32),
        "dn_q": array("dn_q", (experts, 2048, 256)),
        "dn_s": generator.integers(0, 0x7F, size=(experts, 2048, 32), dtype=np.uint8),
        "dn_g": np.array([0.125, 1.5], np.float32),
    }
    layer = ExpertLayer(0, arrays)
    words = layer.words(1)
    record = encode_expert_tiles_record(words, "E2M1G16_E4M3FN", 2048, 512)
    assert record.numel() == 1769472
    decoded = decode_expert_tiles_record(record.numpy().tobytes(), "E2M1G16_E4M3FN", 2048, 512)
    packed_gate = arrays["gu_q"][1, :512]
    assert np.array_equal(decoded.gate.codes[:, 0::2].numpy(), packed_gate & 0x0F)
    assert np.array_equal(decoded.gate.codes[:, 1::2].numpy(), packed_gate >> 4)
    assert np.array_equal(decoded.up.scales.numpy(), arrays["gu_s"][1, 512:])
    assert np.array_equal(decoded.down.scales.numpy(), arrays["dn_s"][1])
    gate, up, down = layer.scale_words(1)
    assert gate == up == 0x3F000000 and down == 0x3FC00000
