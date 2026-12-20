"""Checked access to the Qwen4 S2 quantization study's payloads.

The payload layout is docs/maintainer/qwen4-35b-a3b-artifact.md, Section 3.4.

Used only by `--quant gptq`. The study root, produced by the private S2 calibration study whose
code is not in this repository (`scripts/q4_calibrate.py`), holds:

- `results/calibration.json`: status `complete`, the calibration token digest, and per matrix
  `{layer}:{hf_key}` its shape and `selected_damping` per method;
- `quant/dense/{layer}/{hf_key}/fp8_gptq.npz` (non-pickle NPZ, `fnstudy/dense.py` `save_record`):
  `q` uint8 E4M3FN codes `[M,N]`, `scale` the BF16 row multiplier words as uint16 `[M,1]`,
  `global_scale` FP32 1.0, `method` and `damping`;
- `quant/experts/gptq_mse/{layer:02d}.npz` with `manifest.json`: per layer `gu_q` `[256,1024,1024]`
  and `dn_q` `[256,2048,256]` packed E2M1 nibbles (column `2j` in the low nibble), `gu_s`
  `[256,1024,128]` and `dn_s` `[256,2048,32]` E4M3FN group scales, `gu_g` and `dn_g` FP32 `[256]`
  matrix multipliers (gate rows `[0,512)` of `gu`, then up).

Every consumed file's SHA-256 is recorded for the conversion receipt.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from tools.artifact.layouts import ExpertMatrixWords, ExpertRecordWords

from .inventory import EXPERTS, HIDDEN, INTERMEDIATE, LAYERS

FP8_METHOD = "fp8_gptq"
_FP32_ONE = 0x3F800000
_EXPERT_ARRAYS = {
    "gu_q": (np.uint8, (EXPERTS, 2 * INTERMEDIATE, HIDDEN // 2)),
    "gu_s": (np.uint8, (EXPERTS, 2 * INTERMEDIATE, HIDDEN // 16)),
    "gu_g": (np.float32, (EXPERTS,)),
    "dn_q": (np.uint8, (EXPERTS, HIDDEN, INTERMEDIATE // 2)),
    "dn_s": (np.uint8, (EXPERTS, HIDDEN, INTERMEDIATE // 16)),
    "dn_g": (np.float32, (EXPERTS,)),
}


class StudyError(ValueError):
    """A study payload is missing, incomplete, or inconsistent with its manifests."""


def _record_path(key: str) -> str:
    layer, hf_key = key.split(":", 1)
    return f"quant/dense/{layer}/{hf_key}/{FP8_METHOD}.npz"


def unpack_nibbles(packed: np.ndarray) -> np.ndarray:
    """Natural-order 4-bit codes of packed bytes (column `2j` in the low nibble of byte `j`)."""

    out = np.empty((*packed.shape[:-1], 2 * packed.shape[-1]), dtype=np.uint8)
    out[..., 0::2] = packed & 0x0F
    out[..., 1::2] = packed >> 4
    return out


@dataclass(frozen=True, slots=True)
class ExpertLayer:
    """One layer's routed experts: natural-order words and FP32 multiplier words."""

    layer: int
    arrays: dict[str, np.ndarray]

    def words(self, expert: int) -> ExpertRecordWords:
        """Gate `gu` rows `[0,512)`, up `[512,1024)`, down `dn`; codes are E2M1 nibbles."""

        gate_up = unpack_nibbles(self.arrays["gu_q"][expert])
        gate_up_scales = self.arrays["gu_s"][expert]
        down = unpack_nibbles(self.arrays["dn_q"][expert])
        return ExpertRecordWords(
            ExpertMatrixWords(
                torch.from_numpy(np.ascontiguousarray(gate_up[:INTERMEDIATE])),
                torch.from_numpy(np.ascontiguousarray(gate_up_scales[:INTERMEDIATE])),
            ),
            ExpertMatrixWords(
                torch.from_numpy(np.ascontiguousarray(gate_up[INTERMEDIATE:])),
                torch.from_numpy(np.ascontiguousarray(gate_up_scales[INTERMEDIATE:])),
            ),
            ExpertMatrixWords(
                torch.from_numpy(down),
                torch.from_numpy(np.ascontiguousarray(self.arrays["dn_s"][expert])),
            ),
        )

    def scale_words(self, expert: int) -> tuple[int, int, int]:
        """The FP32 words of the gate, up and down multipliers (gate and up share `gu_g`)."""

        gate_up = int(self.arrays["gu_g"][expert : expert + 1].view(np.uint32)[0])
        down = int(self.arrays["dn_g"][expert : expert + 1].view(np.uint32)[0])
        return gate_up, gate_up, down


class Study:
    """Validated reads of the study's dense records and expert store."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.digests: dict[str, str] = {}
        calibration = json.loads(self._read("results/calibration.json"))
        if calibration.get("status") != "complete":
            raise StudyError("results/calibration.json is not complete")
        self._matrices: dict[str, dict[str, object]] = calibration["matrices"]
        manifest = json.loads(self._read("quant/experts/gptq_mse/manifest.json"))
        if sorted(manifest.get("completed_layers", ())) != list(range(LAYERS)):
            raise StudyError("the expert store does not hold all 40 layers")
        if manifest.get("calib_sha256") != calibration.get("token_sha256"):
            raise StudyError("the expert store and the dense records used different calibration")
        self.expert_manifest = manifest

    def _read(self, relative: str) -> bytes:
        data = (self.root / relative).read_bytes()
        self.digests[relative] = hashlib.sha256(data).hexdigest()
        return data

    def fp8(self, key: str, shape: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact E4M3FN codes uint8 `shape` and BF16 row multipliers `[rows]` of record `key`.

        Requires the method, a unit global scale, the calibration's shape and its selected
        damping for `fp8_gptq`.
        """

        matrix = self._matrices.get(key)
        if matrix is None:
            raise StudyError(f"{key}: not in results/calibration.json")
        if tuple(matrix["shape"]) != shape:
            raise StudyError(f"{key}: calibrated shape {matrix['shape']}, expected {shape}")
        relative = _record_path(key)
        with np.load(io.BytesIO(self._read(relative)), allow_pickle=False) as record:
            if str(record["method"]) != FP8_METHOD:
                raise StudyError(f"{relative}: stores method {record['method']}")
            if float(record["damping"]) != float(matrix["selected_damping"][FP8_METHOD]):
                raise StudyError(f"{relative}: damping is not the calibration's selection")
            global_scale = record["global_scale"]
            if (
                global_scale.dtype != np.float32
                or global_scale.shape != ()
                or int(global_scale.view(np.uint32)) != _FP32_ONE
            ):
                raise StudyError(f"{relative}: global_scale is not the FP32 word 1.0")
            codes, scales = record["q"], record["scale"]
            if codes.dtype != np.uint8 or codes.shape != shape:
                raise StudyError(f"{relative}: codes are not uint8 {shape}")
            if scales.dtype != np.uint16 or scales.shape != (shape[0], 1):
                raise StudyError(f"{relative}: scales are not uint16 {(shape[0], 1)}")
            words = torch.from_numpy(scales.reshape(-1).view(np.int16).copy())
            return torch.from_numpy(codes.copy()), words.view(torch.bfloat16)

    def expert_layer(self, layer: int) -> ExpertLayer:
        """All arrays of one layer's expert store file, shape- and dtype-checked."""

        relative = f"quant/experts/gptq_mse/{layer:02d}.npz"
        with np.load(io.BytesIO(self._read(relative)), allow_pickle=False) as store:
            arrays = {}
            for name, (dtype, shape) in _EXPERT_ARRAYS.items():
                array = store[name]
                if array.dtype != dtype or array.shape != shape:
                    raise StudyError(f"{relative}: {name} is not {np.dtype(dtype)} {shape}")
                arrays[name] = array
        for name in ("gu_g", "dn_g"):
            if not (np.isfinite(arrays[name]).all() and (arrays[name] > 0).all()):
                raise StudyError(f"{relative}: {name} multipliers must be finite and positive")
        return ExpertLayer(layer, arrays)
