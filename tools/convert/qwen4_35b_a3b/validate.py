"""Re-read a `qwen4-35b-a3b/nvfp4-fp8` artifact and check every object against its sources.

The expected inventory is rebuilt and must match the directory exactly (names, order, kinds,
shapes, formats, layouts, lengths). Payload checks derive the expected values independently of the
converter:

- resources equal their source files byte for byte;
- checkpoint-derived direct tensors equal their source words bit for bit, with row partitions and
  transposes addressed by explicit index formulas;
- every FP8 study object decodes to exactly the words of its re-read records, and the attention
  input's rows are addressed through an explicit artifact-row to source-row formula; its query
  and key rows equal a NumPy round-to-nearest oracle that picks the nearest E4M3FN value from a
  table of all of them (ties to the even code);
- for three rows per FP8 object the decoded values also equal an independent FP64 bit-field
  decode, and their relative error against the BF16 checkpoint rows is reported;
- every routed record decodes through the layout's index-formula decoder to exactly the study's
  codes and scales, and the multiplier table equals the study's words.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from tools.artifact.container import Artifact, ResourceObject, ResourceSpec, TensorObject
from tools.artifact.layouts import (
    decode_direct,
    decode_expert_tiles_record,
    decode_fp8_row_scaled_words,
    expert_tiles_geometry,
)
from tools.convert.common.safetensors import ShardReader

from .inventory import (
    E2M1,
    EXPERTS,
    HIDDEN,
    INTERMEDIATE,
    LAYERS,
    MATRICES,
    MATRIX_SCALES,
    MODEL_ID,
    QSA_HEAD_DIM,
    QSA_KV,
    QSA_QUERY,
    ROUTED_RECORDS,
    ROUTED_TRANSFORMS,
    WEIGHTS_ID,
    ObjectPlan,
    Transform,
    build_inventory,
)
from .study import Study

_ROW_CHUNK = 4096


class ValidationError(ValueError):
    """The artifact disagrees with its sources."""


@dataclass
class ValidationReport:
    objects: int = 0
    study_cross_checks: list[dict[str, object]] = field(default_factory=list)
    rtn_rows_checked: int = 0
    routed_experts: int = 0
    seconds: float = 0.0

    def to_json(self) -> dict[str, object]:
        return {
            "objects_checked": self.objects,
            "study_cross_checks": self.study_cross_checks,
            "round_to_nearest_rows_checked": self.rtn_rows_checked,
            "routed_experts_checked": self.routed_experts,
            "seconds": round(self.seconds, 1),
            "passed": True,
        }


class _PayloadFile:
    """pread access to object payloads, so the validator never maps the whole artifact."""

    def __init__(self, artifact: Artifact) -> None:
        self._fd = os.open(artifact.path, os.O_RDONLY)
        self._base = artifact.payload_offset

    def read(self, obj: TensorObject | ResourceObject, begin: int = 0, length: int | None = None):
        length = obj.bytes - begin if length is None else length
        offset = self._base + obj.offset + begin
        data = bytearray(length)
        view = memoryview(data)
        done = 0
        while done < length:
            count = os.preadv(self._fd, [view[done:]], offset + done)
            if count <= 0:
                raise ValidationError(f"{obj.name}: short read")
            done += count
        os.posix_fadvise(self._fd, offset, length, os.POSIX_FADV_DONTNEED)
        return data

    def close(self) -> None:
        os.close(self._fd)


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    width = {2: torch.int16, 4: torch.int32}[tensor.element_size()]
    return tensor.contiguous().view(width)


def source_row(row: int) -> int:
    """`q_proj | k_proj | v_proj` row of attention-input row `row` (contract, Section 3.3)."""

    if row < QSA_QUERY:
        return (row // QSA_HEAD_DIM) * 2 * QSA_HEAD_DIM + row % QSA_HEAD_DIM
    if row < QSA_QUERY + QSA_KV:
        return 2 * QSA_QUERY + (row - QSA_QUERY)
    if row < 2 * QSA_QUERY + QSA_KV:
        gate = row - QSA_QUERY - QSA_KV
        return (gate // QSA_HEAD_DIM) * 2 * QSA_HEAD_DIM + QSA_HEAD_DIM + gate % QSA_HEAD_DIM
    return 2 * QSA_QUERY + QSA_KV + (row - 2 * QSA_QUERY - QSA_KV)


def _expected_rows(
    plan: ObjectPlan, loaded: list[torch.Tensor], begin: int, end: int
) -> torch.Tensor:
    """Expected logical rows [begin, end) of a checkpoint plan by explicit row indices."""

    transform = plan.transform
    if transform is Transform.ROWS:
        if loaded[0].dim() == 1:
            return torch.cat(loaded)[begin:end]
        out = []
        for row in range(begin, end):
            local = row
            for part in loaded:
                if local < part.shape[0]:
                    out.append(part[local])
                    break
                local -= part.shape[0]
        return torch.stack(out)
    if transform is Transform.QSA_QUERY_KEY_GATE_VALUE:
        stacked = torch.cat(loaded)
        return stacked[[source_row(row) for row in range(begin, end)]]
    first = loaded[0]
    if transform is Transform.INDEX_QUERY:
        return first[begin:end]
    if transform is Transform.INDEX_KEY:
        return first[512 + begin : 512 + end]
    if transform is Transform.MOE_CONTROL:
        out = torch.zeros((end - begin, first.shape[1]), dtype=first.dtype)
        for row in range(begin, end):
            if row < EXPERTS:
                out[row - begin] = first[row]
            elif row == EXPERTS:
                out[row - begin] = loaded[1][0]
        return out
    if transform is Transform.CONV_TAP_MAJOR:
        return torch.stack([first[:, 0, tap] for tap in range(4)])[begin:end]
    if transform is Transform.CONV_TAPS_FASTEST:
        return first[:, 0, :][begin:end]
    if transform is Transform.WIDEN_FP32:
        return torch.tensor([float(value) for value in first.tolist()], dtype=torch.float32)
    if transform is Transform.INT64_WORDS:
        words = [
            ((value & 0xFFFFFFFF) - ((value & 0x80000000) << 1), value >> 32)
            for value in first.tolist()
        ]
        return torch.tensor(words, dtype=torch.int32)
    raise ValidationError(f"{plan.spec.name}: unexpected transform {transform}")


def _check_direct(plan: ObjectPlan, obj: TensorObject, payload, loaded) -> None:
    stored = decode_direct(payload, obj.format, obj.shape)
    rows = obj.shape[0]
    if len(obj.shape) == 1 or plan.transform is not Transform.ROWS or rows <= _ROW_CHUNK:
        expected = _expected_rows(plan, loaded, 0, rows)
        if not torch.equal(_bits(stored), _bits(expected.to(stored.dtype))):
            raise ValidationError(f"{obj.name}: stored words differ from the source")
        return
    # Large row-copied tensors (the embedding): compare contiguous source slices.
    begin = 0
    for part in loaded:
        for start in range(0, part.shape[0], _ROW_CHUNK):
            end = min(part.shape[0], start + _ROW_CHUNK)
            have = stored[begin + start : begin + end]
            if not torch.equal(_bits(have), _bits(part[start:end])):
                raise ValidationError(f"{obj.name}: rows {begin + start}.. differ from the source")
        begin += part.shape[0]
    if begin != rows:
        raise ValidationError(f"{obj.name}: sources cover {begin} rows")


# Every finite E4M3FN value (words 0x00..0x7E and 0x80..0xFE) decoded in FP64 from bit fields.
def _e4m3_values(words: np.ndarray) -> np.ndarray:
    words = words.astype(np.int64)
    sign = np.where(words & 0x80, -1.0, 1.0)
    exponent = (words >> 3) & 0xF
    fraction = (words & 0x7).astype(np.float64)
    value = np.where(
        exponent == 0, fraction * 2.0**-9, (1.0 + fraction / 8.0) * np.exp2(exponent - 7.0)
    )
    return sign * np.where((words & 0x7F) == 0x7F, np.nan, value)


_E4M3_TABLE = _e4m3_values(np.arange(256))
_POSITIVE_WORDS = np.arange(0x7F)  # 0x00..0x7E, ascending values


def _bf16_rne(values: np.ndarray) -> np.ndarray:
    """FP32 -> BF16 words, round to nearest even (finite inputs)."""

    bits = values.astype(np.float32).view(np.uint32).astype(np.uint64)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return rounded.astype(np.uint16)


def rtn_oracle(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Round-to-nearest FP8 row words of BF16-valued FP32 rows, by table search.

    The multiplier word is `BF16_rne(FP32(amax) / 448)`; each code is the E4M3FN word whose value
    is nearest to `FP32(x / s)` clamped to +-448, ties to the even word, with the sign of x
    (negative zero for a negative value that rounds to zero).
    """

    rows = rows.astype(np.float32)
    amax = np.abs(rows).max(axis=1)
    scale_words = _bf16_rne(amax / np.float32(448))
    scales = (scale_words.astype(np.uint32) << 16).view(np.float32)
    divisor = np.where(scales > 0, scales, np.float32(1e-30)).astype(np.float32)
    quotient = np.clip(rows / divisor[:, None], np.float32(-448), np.float32(448))
    magnitude = np.abs(quotient).astype(np.float64)
    table = _E4M3_TABLE[_POSITIVE_WORDS]
    # upper: the first word whose value is at least the magnitude (the magnitude is at most 448,
    # the last word's value); lower: the word below it.
    upper = np.searchsorted(table, magnitude, side="left")
    lower = np.maximum(upper - 1, 0)
    to_upper = table[upper] - magnitude
    to_lower = magnitude - table[lower]
    pick_upper = (to_upper < to_lower) | ((to_upper == to_lower) & (upper % 2 == 0))
    word = np.where((to_upper == 0) | pick_upper, upper, lower)
    codes = (word | np.where(np.signbit(quotient), 0x80, 0)).astype(np.uint8)
    return codes, scale_words


def _cross_check(obj, plan, reader, rows, stored_codes, stored_scales) -> dict[str, object]:
    """Independent FP64 decode of sampled rows against the BF16 checkpoint reference rows."""

    scales = (stored_scales[rows].view(torch.int16).numpy().astype(np.uint32) & 0xFFFF) << 16
    values = _E4M3_TABLE[stored_codes[rows].numpy()] * scales.view(np.float32)[:, None]
    reference_plan = ObjectPlan(plan.spec, plan.family, plan.reference_transform, plan.reference)
    loaded = [reader.get(name) for name in plan.reference]
    reference = torch.stack(
        [_expected_rows(reference_plan, loaded, row, row + 1)[0] for row in rows]
    ).double()
    have = torch.from_numpy(values)
    if not torch.isfinite(have).all():
        raise ValidationError(f"{obj.name}: decoded rows are not finite")
    error = (have - reference).norm() / reference.norm().clamp_min(1e-300)
    return {
        "name": obj.name,
        "rows_cross_checked": len(rows),
        "relative_error_vs_bf16": float(error),
    }


def _check_study(plan, obj, payload, study: Study, reader: ShardReader, report) -> None:
    codes, scales = decode_fp8_row_scaled_words(payload, obj.shape)
    columns = obj.shape[1]
    if plan.transform is Transform.STUDY_FP8_ROWS:
        begin = 0
        for key, name in zip(plan.sources, plan.reference, strict=True):
            rows = reader.metadata([name])[name].shape[0]
            want_codes, want_scales = study.fp8(key, (rows, columns))
            if not (
                torch.equal(codes[begin : begin + rows], want_codes)
                and torch.equal(_bits(scales[begin : begin + rows]), _bits(want_scales))
            ):
                raise ValidationError(f"{obj.name}: rows {begin}.. differ from {key}")
            begin += rows
        if begin != obj.shape[0]:
            raise ValidationError(f"{obj.name}: records cover {begin} rows")
    else:
        q_name, k_name, _ = plan.reference
        qk = torch.cat([reader.get(q_name), reader.get(k_name)]).float().numpy()
        want_qk_codes, want_qk_scales = rtn_oracle(qk)
        want_v_codes, want_v_scales = study.fp8(plan.sources[0], (QSA_KV, columns))
        all_codes = np.concatenate([want_qk_codes, want_v_codes.numpy()])
        all_scales = np.concatenate(
            [want_qk_scales, want_v_scales.view(torch.int16).numpy().view(np.uint16)]
        )
        source = np.array([source_row(row) for row in range(obj.shape[0])])
        if sorted(source.tolist()) != list(range(obj.shape[0])):
            raise ValidationError(f"{obj.name}: row map is not a permutation")
        if not np.array_equal(codes.numpy(), all_codes[source]):
            raise ValidationError(f"{obj.name}: codes differ from the RTN oracle or the study")
        if not np.array_equal(scales.view(torch.int16).numpy().view(np.uint16), all_scales[source]):
            raise ValidationError(f"{obj.name}: row multipliers differ")
        report.rtn_rows_checked += qk.shape[0]
    rows = obj.shape[0]
    sampled = sorted({0, rows // 2, rows - 1})
    report.study_cross_checks.append(_cross_check(obj, plan, reader, sampled, codes, scales))


def _check_routed(artifact: Artifact, payloads: _PayloadFile, study: Study, log) -> int:
    table = decode_direct(payloads.read(artifact.find(MATRIX_SCALES)), "FP32", (LAYERS, EXPERTS, 3))
    table_words = table.view(torch.int32).numpy().view(np.uint32)
    records = artifact.find(ROUTED_RECORDS)
    geometry = expert_tiles_geometry(E2M1, records.shape)
    checked = 0
    started = time.perf_counter()
    for layer in range(LAYERS):
        source = study.expert_layer(layer)
        for expert in range(EXPERTS):
            index = layer * EXPERTS + expert
            raw = payloads.read(records, index * geometry.record_bytes, geometry.record_bytes)
            stored = decode_expert_tiles_record(raw, E2M1, HIDDEN, INTERMEDIATE)
            want = source.words(expert)
            for name in MATRICES:
                a, b = getattr(want, name), getattr(stored, name)
                if not (torch.equal(a.codes, b.codes) and torch.equal(a.scales, b.scales)):
                    raise ValidationError(f"expert {layer}/{expert} {name}: words differ")
            if tuple(int(word) for word in table_words[layer, expert]) != source.scale_words(
                expert
            ):
                raise ValidationError(f"expert {layer}/{expert}: matrix scales differ")
            checked += 1
        del source
        log(f"routed experts: layer {layer} exact ({time.perf_counter() - started:.0f}s)")
    return checked


def validate_artifact(
    path: Path, model_dir: Path, study: Study, frontend_bytes: dict[str, int], log=print
) -> ValidationReport:
    """Validate one artifact against its sources; raises ValidationError on any difference."""

    started = time.perf_counter()
    report = ValidationReport()
    with Artifact(path) as artifact:
        if (artifact.identity.model_id, artifact.identity.weights_id) != (MODEL_ID, WEIGHTS_ID):
            raise ValidationError(f"unexpected identity {artifact.identity}")
        plans = build_inventory(frontend_bytes)
        if len(plans) != len(artifact.objects):
            raise ValidationError(f"{len(artifact.objects)} objects, expected {len(plans)}")
        for plan, obj in zip(plans, artifact.objects, strict=True):
            spec = plan.spec
            if isinstance(spec, ResourceSpec):
                same = isinstance(obj, ResourceObject) and (obj.name, obj.encoding, obj.bytes) == (
                    spec.name,
                    spec.encoding,
                    spec.bytes,
                )
            else:
                same = isinstance(obj, TensorObject) and (
                    obj.name,
                    obj.shape,
                    obj.format,
                    obj.layout,
                ) == (spec.name, spec.shape, spec.format, spec.layout)
            if not same:
                raise ValidationError(f"directory entry {obj.name} differs from the inventory")
        payloads = _PayloadFile(artifact)
        try:
            with ShardReader(model_dir) as reader:
                for plan, obj in zip(plans, artifact.objects, strict=True):
                    if plan.transform in ROUTED_TRANSFORMS:
                        continue
                    payload = payloads.read(obj)
                    if plan.transform is Transform.RESOURCE:
                        if bytes(payload) != (model_dir / plan.sources[0]).read_bytes():
                            raise ValidationError(f"{obj.name}: resource bytes differ")
                    elif plan.transform in (
                        Transform.STUDY_FP8_ROWS,
                        Transform.STUDY_ATTENTION_INPUT,
                    ):
                        _check_study(plan, obj, payload, study, reader, report)
                    else:
                        loaded = [reader.get(name) for name in plan.sources]
                        _check_direct(plan, obj, payload, loaded)
                        del loaded
                    report.objects += 1
                    del payload
            log(f"dense and resource objects: {report.objects} checked")
            report.routed_experts = _check_routed(artifact, payloads, study, log)
            report.objects += len(ROUTED_TRANSFORMS)
        finally:
            payloads.close()
    if report.objects != len(plans):
        raise ValidationError("not every object was checked")
    report.seconds = time.perf_counter() - started
    return report
