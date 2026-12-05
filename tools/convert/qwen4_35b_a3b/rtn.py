"""Calibration-free routed-expert encoding of `qwen4-35b-a3b/nvfp4-fp8` from the BF16 checkpoint.

`nvfp4_mse_bank` is upstream ninfer's stored-scale MSE round-to-nearest NVFP4 encoder
(`tools/convert/quantization/stored_scale.py`, `quantize_nvfp4_bank`), the routed-expert encoder
of the converter's `--quant rtn` mode. Its exact definition is the artifact contract, Section 3.5:

- per matrix (one expert's fused gate|up, or its down), the divisor `d` is the FP64 quotient
  `2688 / amax` rounded to FP32 (1 for an all-zero matrix), and the stored multiplier is the FP64
  quotient `1 / d` rounded to FP32;
- per group of 16 consecutive columns, `t = |x * d|` in FP64 (exact for BF16 `x`); an all-zero
  group stores scale word 0 and codes 0; otherwise every positive finite E4M3FN word `w` in
  `1..126` with value `s` rounds each `t / s` to the nearest E2M1 magnitude (ties to the even
  code, decided by exact FP64 comparison of `t` with the midpoints times `s`) and scores the FP64
  squared reconstruction error `sum_j (t_j - e2m1[c_j] * s)^2`, accumulated in column order; the
  smallest error wins, the smallest word on ties;
- a code is the magnitude index with the sign bit (8) of `x`.

Upstream sums each group's squared errors in a different order (a butterfly on CUDA, NumPy's
pairwise sum on the CPU), so the two encodings can differ only where two scale words have nonzero
errors that are equal up to that summation's rounding.

The encoder is device-agnostic PyTorch: every operation is an IEEE FP64 elementwise operation, an
exact comparison or an index gather, issued one at a time in a fixed order, so the CPU and CUDA
results are identical. The production conversion runs it on CUDA, where the exhaustive 126-word
search over the 32G expert weights takes a few minutes; on the CPU it serves the tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from tools.artifact.layouts import ExpertMatrixWords, ExpertRecordWords
from tools.convert.common.safetensors import ShardReader

from .inventory import EXPERTS, HIDDEN, INTERMEDIATE, LAYERS

# E2M1 magnitudes by code 0..7 and the midpoints between neighbors. Midpoint `i` separates codes
# `i` and `i + 1`; the upper code is even for odd `i`, which therefore wins an exact tie.
E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_TIE_UP_MIDPOINTS = (0.75, 1.75, 3.5)
MATRIX_DIVIDEND = 2688.0  # 448 (largest E4M3FN) x 6 (largest E2M1)
GROUP = 16
SCALE_WORDS = range(1, 127)  # every positive finite E4M3FN word
# Groups per device chunk: about 2.5 GB of FP64 temporaries on CUDA.
CHUNK_GROUPS = 1 << 22


def _scale_values() -> list[float]:
    words = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn)
    return words.double().tolist()


_SCALE_VALUES = _scale_values()


def matrix_divisors(maxima: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 divisors `FP32(2688 / amax)` and multipliers `FP32(1 / divisor)`, both FP64 quotients.

    `maxima` holds the FP32 `amax` of each matrix; an all-zero matrix has divisor and multiplier 1.
    """

    maxima = maxima.double()
    divisors = torch.where(maxima == 0, 1.0, MATRIX_DIVIDEND / maxima).float()
    multipliers = (1.0 / divisors.double()).float()
    if not bool((torch.isfinite(divisors) & (divisors > 0) & torch.isfinite(multipliers)).all()):
        raise ValueError("a matrix has no finite positive FP32 divisor")
    return divisors, multipliers


def _magnitude_codes(target: torch.Tensor, scale: torch.Tensor | float) -> torch.Tensor:
    """Nearest E2M1 magnitude index (int32) of `target / scale`, ties to the even code.

    `scale` is a Python float or a tensor broadcastable to `target`; every product of a midpoint
    and a scale value is exact in FP64.
    """

    codes = torch.zeros(target.shape, dtype=torch.int32, device=target.device)
    for midpoint in _MIDPOINTS:
        threshold = midpoint * scale
        above = target >= threshold if midpoint in _TIE_UP_MIDPOINTS else target > threshold
        codes += above
    return codes


def _encode_groups(values: torch.Tensor, divisors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Encode groups `values` FP32 `[G,16]` with per-group FP32 `divisors` `[G]`.

    Returns signed codes uint8 `[G,16]` and scale words uint8 `[G]` on the input's device.
    """

    # Column-major [16, G], so each column's accumulation step reads contiguous memory.
    target = (values.double() * divisors.double()[:, None]).abs().t().contiguous()
    best_error = torch.full(target.shape[1:], torch.inf, dtype=torch.float64, device=values.device)
    best_word = torch.zeros(target.shape[1:], dtype=torch.int32, device=values.device)
    magnitudes = torch.tensor(E2M1_MAGNITUDES, dtype=torch.float64, device=values.device)
    for word in SCALE_WORDS:
        scale = _SCALE_VALUES[word]
        reconstruction = (magnitudes * scale)[_magnitude_codes(target, scale)]
        difference = target - reconstruction
        squared = difference * difference
        error = squared[0].clone()
        for column in range(1, GROUP):
            error += squared[column]
        better = error < best_error
        best_error = torch.where(better, error, best_error)
        best_word = torch.where(better, word, best_word)
    zero = target.amax(dim=0) == 0
    best_word = torch.where(zero, 0, best_word)
    scales = torch.tensor(_SCALE_VALUES, dtype=torch.float64, device=values.device)[
        best_word.long()
    ]
    codes = _magnitude_codes(target, scales[None, :]).t()
    codes = codes | (torch.signbit(values).to(torch.int32) << 3)
    codes = torch.where(zero[:, None], 0, codes)
    return codes.to(torch.uint8), best_word.to(torch.uint8)


def nvfp4_mse_bank(
    bank: torch.Tensor, device: torch.device, chunk_groups: int = CHUNK_GROUPS
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode a BF16 matrix bank `[E,N,K]` (one matrix per expert) with stored-scale MSE NVFP4.

    Returns natural-order signed E2M1 codes uint8 `[E,N,K]`, E4M3FN scale words uint8
    `[E,N,K/16]` and FP32 multipliers `[E]`, all on the CPU. Work runs on `device` in chunks of
    `chunk_groups` whole groups, which may span matrices.
    """

    if bank.dtype != torch.bfloat16 or bank.dim() != 3 or bank.shape[-1] % GROUP:
        raise ValueError("nvfp4_mse_bank takes a BF16 [E,N,K] bank with K divisible by 16")
    experts, rows, columns = bank.shape
    values = bank.float()
    if not bool(torch.isfinite(values).all()):
        raise ValueError("the bank contains NaN or infinity")
    divisors, multipliers = matrix_divisors(values.abs().amax(dim=(1, 2)))
    groups_per_matrix = rows * columns // GROUP
    flat = values.reshape(-1, GROUP)
    group_divisors = divisors.repeat_interleave(groups_per_matrix)
    codes = torch.empty(flat.shape, dtype=torch.uint8)
    scales = torch.empty(flat.shape[0], dtype=torch.uint8)
    for begin in range(0, flat.shape[0], chunk_groups):
        end = min(flat.shape[0], begin + chunk_groups)
        chunk_codes, chunk_scales = _encode_groups(
            flat[begin:end].to(device), group_divisors[begin:end].to(device)
        )
        codes[begin:end] = chunk_codes.cpu()
        scales[begin:end] = chunk_scales.cpu()
    return (
        codes.reshape(experts, rows, columns),
        scales.reshape(experts, rows, columns // GROUP),
        multipliers,
    )


GATE_UP = "mlp.experts.gate_up_proj"
DOWN = "mlp.experts.down_proj"


def expert_tensor_names(layer: int) -> tuple[str, str]:
    """Checkpoint names of a layer's fused gate|up `[256,1024,2048]` and down `[256,2048,512]`."""

    prefix = f"model.language_model.layers.{layer}."
    return prefix + GATE_UP, prefix + DOWN


@dataclass(frozen=True, slots=True)
class EncodedExperts:
    """One layer's routed experts encoded from the checkpoint; the study's `ExpertLayer` surface.

    Gate is fused rows `[0,512)` and up rows `[512,1024)` of `gate_up_proj`; they share one
    multiplier because the fused matrix has one divisor.
    """

    gate_up_codes: torch.Tensor
    gate_up_scales: torch.Tensor
    gate_up_multipliers: torch.Tensor
    down_codes: torch.Tensor
    down_scales: torch.Tensor
    down_multipliers: torch.Tensor

    def words(self, expert: int) -> ExpertRecordWords:
        gate_up, gate_up_scales = self.gate_up_codes[expert], self.gate_up_scales[expert]
        return ExpertRecordWords(
            ExpertMatrixWords(gate_up[:INTERMEDIATE], gate_up_scales[:INTERMEDIATE]),
            ExpertMatrixWords(gate_up[INTERMEDIATE:], gate_up_scales[INTERMEDIATE:]),
            ExpertMatrixWords(self.down_codes[expert], self.down_scales[expert]),
        )

    def scale_words(self, expert: int) -> tuple[int, int, int]:
        """The FP32 words of the gate, up and down multipliers."""

        gate_up = int(self.gate_up_multipliers[expert : expert + 1].view(torch.int32)) & 0xFFFFFFFF
        down = int(self.down_multipliers[expert : expert + 1].view(torch.int32)) & 0xFFFFFFFF
        return gate_up, gate_up, down


def read_expert_bank(reader: ShardReader, name: str, shape: tuple[int, int, int]) -> torch.Tensor:
    tensor = reader.get(name)
    if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != shape:
        raise ValueError(f"{name}: expected BF16 {shape}, got {tensor.dtype} {tuple(tensor.shape)}")
    return tensor


class RtnExperts:
    """Routed experts encoded layer by layer from the checkpoint on `device`."""

    def __init__(self, reader: ShardReader, device: torch.device) -> None:
        self.reader = reader
        self.device = device

    def expert_layer(self, layer: int) -> EncodedExperts:
        gate_up_name, down_name = expert_tensor_names(layer)
        gate_up = read_expert_bank(self.reader, gate_up_name, (EXPERTS, 2 * INTERMEDIATE, HIDDEN))
        down = read_expert_bank(self.reader, down_name, (EXPERTS, HIDDEN, INTERMEDIATE))
        return EncodedExperts(
            *nvfp4_mse_bank(gate_up, self.device), *nvfp4_mse_bank(down, self.device)
        )


def expert_checkpoint_names() -> list[str]:
    return [name for layer in range(LAYERS) for name in expert_tensor_names(layer)]


# ---------------------------------------------------------------------------- validation oracle


def _e4m3_positive_values() -> np.ndarray:
    """FP64 values of E4M3FN words 0..126 from their bit fields."""

    words = np.arange(127, dtype=np.int64)
    exponent, fraction = words >> 3, (words & 7).astype(np.float64)
    return np.where(
        exponent == 0, fraction * 2.0**-9, (1.0 + fraction / 8.0) * np.exp2(exponent - 7.0)
    )


_ORACLE_SCALES = _e4m3_positive_values()
# Candidate order for argmin: even codes first, so the first minimum of an exact tie is even.
_ORACLE_ORDER = np.array([0, 2, 4, 6, 1, 3, 5, 7])
_ORACLE_MAGNITUDES = np.array(E2M1_MAGNITUDES)[_ORACLE_ORDER]


def mse_oracle(rows: np.ndarray, divisors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Independent NumPy oracle of the group encoding of FP32 rows `[R,K]`, FP32 divisor per row.

    Each element picks its magnitude by argmin over all eight E2M1 magnitudes (even codes first),
    and the scale search compares FP64 errors summed in column order. Returns signed codes uint8
    `[R,K]` and scale words uint8 `[R,K/16]`.
    """

    per_row = rows.shape[1] // GROUP
    group_divisors = np.repeat(divisors.astype(np.float64), per_row)
    groups = rows.astype(np.float64).reshape(-1, GROUP) * group_divisors[:, None]
    target = np.abs(groups)
    best = np.full(len(groups), np.inf)
    best_codes = np.zeros(groups.shape, dtype=np.uint8)
    best_words = np.zeros(len(groups), dtype=np.uint8)
    for word in SCALE_WORDS:
        candidates = _ORACLE_MAGNITUDES * _ORACLE_SCALES[word]
        index = np.abs(target[..., None] - candidates).argmin(axis=-1)
        error = np.zeros(len(groups))
        for column in range(GROUP):
            delta = target[:, column] - candidates[index[:, column]]
            error = error + delta * delta
        better = error < best
        best[better] = error[better]
        best_codes[better] = _ORACLE_ORDER[index[better]]
        best_words[better] = word
    best_codes |= np.signbit(groups).astype(np.uint8) << 3
    zero = (target == 0).all(axis=1)
    best_codes[zero] = 0
    best_words[zero] = 0
    return best_codes.reshape(rows.shape), best_words.reshape(rows.shape[0], per_row)


def reference_divisor(amax: float) -> tuple[np.float32, int]:
    """Independent divisor and multiplier word for an FP32 matrix maximum (NumPy FP64 quotients)."""

    divisor = np.float32(1.0) if amax == 0 else np.float32(np.float64(MATRIX_DIVIDEND) / amax)
    multiplier = np.float32(np.float64(1.0) / np.float64(divisor))
    return divisor, int(np.array(multiplier, dtype=np.float32).view(np.uint32))
