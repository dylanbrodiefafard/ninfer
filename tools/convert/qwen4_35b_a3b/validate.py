"""Re-read a `qwen4-35b-a3b/nvfp4-fp8` artifact and check every object against its sources.

The expected inventory is rebuilt and must match the directory exactly (names, order, kinds,
shapes, formats, layouts, lengths). Payload checks derive the expected values independently of the
converter:

- resources equal their source files byte for byte;
- checkpoint-derived direct tensors equal their source words bit for bit, with row partitions and
  transposes addressed by explicit index formulas;
- every FP8 row equals a NumPy round-to-nearest oracle that picks the nearest E4M3FN value from
  a table of all of them (ties to the even code), except that in `gptq` mode only the attention
  input's query and key rows do and every other FP8 row decodes to exactly the words of its re-read
  study record; the attention input's rows are addressed through an explicit artifact-row to
  source-row formula;
- for three rows per FP8 object the decoded values also equal an independent FP64 bit-field
  decode, and their relative error against the BF16 checkpoint rows is reported;
- every routed record decodes through the layout's index-formula decoder (which rejects invalid
  scale words and nonzero padding). In `gptq` mode its codes and scales equal the study's and the
  multiplier table equals the study's words. In `rtn` mode every multiplier word equals an
  independent NumPy FP64 derivation from the checkpoint matrix maximum, and one sampled row of
  each of gate, up and down of every expert equals the exhaustive NumPy search oracle
  (`rtn.mse_oracle`) word for word; the sampled rows' relative error against the checkpoint is
  reported.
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
    FP8_TRANSFORMS,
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
from .rtn import (
    E2M1_MAGNITUDES,
    expert_tensor_names,
    mse_oracle,
    read_expert_bank,
    reference_divisor,
)
from .study import Study

_ROW_CHUNK = 4096


class ValidationError(ValueError):
    """The artifact disagrees with its sources."""


@dataclass
class ValidationReport:
    objects: int = 0
    fp8_cross_checks: list[dict[str, object]] = field(default_factory=list)
    rtn_rows_checked: int = 0
    routed_experts: int = 0
    routed_oracle_rows: int = 0
    routed_relative_error: float | None = None
    seconds: float = 0.0

    def to_json(self) -> dict[str, object]:
        return {
            "objects_checked": self.objects,
            "fp8_cross_checks": self.fp8_cross_checks,
            "round_to_nearest_rows_checked": self.rtn_rows_checked,
            "routed_experts_checked": self.routed_experts,
            "routed_oracle_rows_checked": self.routed_oracle_rows,
            "routed_sampled_relative_error_vs_bf16": self.routed_relative_error,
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


def _check_fp8(plan, obj, payload, study: Study | None, reader: ShardReader, report) -> None:
    codes, scales = decode_fp8_row_scaled_words(payload, obj.shape)
    rows, columns = obj.shape
    scale_words = scales.view(torch.int16).numpy().view(np.uint16)
    loaded = [reader.get(name) for name in plan.reference]
    stacked = loaded[0] if len(loaded) == 1 else torch.cat(loaded)
    if plan.transform is Transform.FP8_ATTENTION_INPUT:
        row_map = np.array([source_row(row) for row in range(rows)])
        if sorted(row_map.tolist()) != list(range(rows)):
            raise ValidationError(f"{obj.name}: row map is not a permutation")
    else:
        row_map = np.arange(rows)
    if study is None:
        # Every row is round-to-nearest.
        for begin in range(0, rows, _ROW_CHUNK):
            end = min(rows, begin + _ROW_CHUNK)
            source = stacked[torch.from_numpy(row_map[begin:end])].float().numpy()
            want_codes, want_scales = rtn_oracle(source)
            if not np.array_equal(codes[begin:end].numpy(), want_codes):
                raise ValidationError(f"{obj.name}: rows {begin}.. differ from the RTN oracle")
            if not np.array_equal(scale_words[begin:end], want_scales):
                raise ValidationError(f"{obj.name}: rows {begin}.. multipliers differ")
        report.rtn_rows_checked += rows
    elif plan.transform is Transform.FP8_ROWS:
        begin = 0
        for key, name in zip(plan.sources, plan.reference, strict=True):
            part_rows = reader.metadata([name])[name].shape[0]
            want_codes, want_scales = study.fp8(key, (part_rows, columns))
            if not (
                torch.equal(codes[begin : begin + part_rows], want_codes)
                and torch.equal(_bits(scales[begin : begin + part_rows]), _bits(want_scales))
            ):
                raise ValidationError(f"{obj.name}: rows {begin}.. differ from {key}")
            begin += part_rows
        if begin != rows:
            raise ValidationError(f"{obj.name}: records cover {begin} rows")
    else:
        query_key = 2 * QSA_QUERY + QSA_KV  # q_proj and k_proj rows of the stacked source
        want_qk_codes, want_qk_scales = rtn_oracle(stacked[:query_key].float().numpy())
        want_v_codes, want_v_scales = study.fp8(plan.sources[0], (QSA_KV, columns))
        all_codes = np.concatenate([want_qk_codes, want_v_codes.numpy()])
        all_scales = np.concatenate(
            [want_qk_scales, want_v_scales.view(torch.int16).numpy().view(np.uint16)]
        )
        if not np.array_equal(codes.numpy(), all_codes[row_map]):
            raise ValidationError(f"{obj.name}: codes differ from the RTN oracle or the study")
        if not np.array_equal(scale_words, all_scales[row_map]):
            raise ValidationError(f"{obj.name}: row multipliers differ")
        report.rtn_rows_checked += query_key
    del loaded, stacked
    sampled = sorted({0, rows // 2, rows - 1})
    report.fp8_cross_checks.append(_cross_check(obj, plan, reader, sampled, codes, scales))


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


_E2M1_SIGNED = np.array([*E2M1_MAGNITUDES, *(-value for value in E2M1_MAGNITUDES)])


def _sampled_rows(layer: int, expert: int) -> tuple[int, int, int]:
    """Deterministic gate, up and down rows of one expert checked against the search oracle."""

    return (
        (131 * expert + 17 * layer) % INTERMEDIATE,
        (137 * expert + 19 * layer + 5) % INTERMEDIATE,
        (139 * expert + 23 * layer + 11) % HIDDEN,
    )


def _check_routed_rtn(
    artifact: Artifact, payloads: _PayloadFile, reader: ShardReader, report, log
) -> None:
    table = decode_direct(payloads.read(artifact.find(MATRIX_SCALES)), "FP32", (LAYERS, EXPERTS, 3))
    table_words = table.view(torch.int32).numpy().view(np.uint32)
    records = artifact.find(ROUTED_RECORDS)
    geometry = expert_tiles_geometry(E2M1, records.shape)
    error_squares = reference_squares = 0.0
    started = time.perf_counter()
    for layer in range(LAYERS):
        gate_up_name, down_name = expert_tensor_names(layer)
        gate_up = read_expert_bank(reader, gate_up_name, (EXPERTS, 2 * INTERMEDIATE, HIDDEN))
        down = read_expert_bank(reader, down_name, (EXPERTS, HIDDEN, INTERMEDIATE))
        maxima = [bank.float().abs().amax(dim=(1, 2)).tolist() for bank in (gate_up, down)]
        # Sampled rows per expert: (gate|up source rows, divisors, stored words) and down alike.
        wide: list[list] = [[], [], [], [], []]
        narrow: list[list] = [[], [], [], [], []]
        for expert in range(EXPERTS):
            index = layer * EXPERTS + expert
            raw = payloads.read(records, index * geometry.record_bytes, geometry.record_bytes)
            stored = decode_expert_tiles_record(raw, E2M1, HIDDEN, INTERMEDIATE)
            gate_up_divisor, gate_up_word = reference_divisor(maxima[0][expert])
            down_divisor, down_word = reference_divisor(maxima[1][expert])
            if tuple(int(word) for word in table_words[layer, expert]) != (
                gate_up_word,
                gate_up_word,
                down_word,
            ):
                raise ValidationError(f"expert {layer}/{expert}: matrix scales differ")
            gate_row, up_row, down_row = _sampled_rows(layer, expert)
            for target, matrix, row, source_row_values, divisor, word in (
                (
                    wide,
                    stored.gate,
                    gate_row,
                    gate_up[expert, gate_row],
                    gate_up_divisor,
                    gate_up_word,
                ),
                (
                    wide,
                    stored.up,
                    up_row,
                    gate_up[expert, INTERMEDIATE + up_row],
                    gate_up_divisor,
                    gate_up_word,
                ),
                (narrow, stored.down, down_row, down[expert, down_row], down_divisor, down_word),
            ):
                target[0].append(source_row_values.float().numpy())
                target[1].append(divisor)
                target[2].append(matrix.codes[row].numpy())
                target[3].append(matrix.scales[row].numpy())
                target[4].append(word)
            report.routed_experts += 1
        for name, (sources, divisors, codes, scales, words) in (
            ("gate/up", wide),
            ("down", narrow),
        ):
            source = np.stack(sources)
            want_codes, want_scales = mse_oracle(source, np.array(divisors, dtype=np.float32))
            have_codes, have_scales = np.stack(codes), np.stack(scales)
            if not (
                np.array_equal(have_codes, want_codes) and np.array_equal(have_scales, want_scales)
            ):
                bad = int(
                    np.flatnonzero(
                        (have_codes != want_codes).any(1) | (have_scales != want_scales).any(1)
                    )[0]
                )
                raise ValidationError(
                    f"layer {layer} {name}: sampled row {bad} differs from the oracle"
                )
            multipliers = np.array(words, dtype=np.uint32).view(np.float32).astype(np.float64)
            decoded = (
                _E2M1_SIGNED[have_codes]
                * np.repeat(_E4M3_TABLE[have_scales], 16, axis=1)
                * multipliers[:, None]
            )
            reference = source.astype(np.float64)
            error_squares += float(np.square(decoded - reference).sum())
            reference_squares += float(np.square(reference).sum())
            report.routed_oracle_rows += len(sources)
        del gate_up, down
        log(f"routed experts: layer {layer} checked ({time.perf_counter() - started:.0f}s)")
    report.routed_relative_error = (error_squares / reference_squares) ** 0.5


def validate_artifact(
    path: Path, model_dir: Path, study: Study | None, frontend_bytes: dict[str, int], log=print
) -> ValidationReport:
    """Validate one artifact against its sources; raises ValidationError on any difference.

    Without a study the artifact is validated as a `rtn` conversion.
    """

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
                    elif plan.transform in FP8_TRANSFORMS:
                        _check_fp8(plan, obj, payload, study, reader, report)
                    else:
                        loaded = [reader.get(name) for name in plan.sources]
                        _check_direct(plan, obj, payload, loaded)
                        del loaded
                    report.objects += 1
                    del payload
                log(f"dense and resource objects: {report.objects} checked")
                if study is None:
                    _check_routed_rtn(artifact, payloads, reader, report, log)
                else:
                    report.routed_experts = _check_routed(artifact, payloads, study, log)
            report.objects += len(ROUTED_TRANSFORMS)
        finally:
            payloads.close()
    if report.objects != len(plans):
        raise ValidationError("not every object was checked")
    report.seconds = time.perf_counter() - started
    return report
