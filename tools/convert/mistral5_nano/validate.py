"""Re-read a `mistral5-nano/mxfp4-mxfp8` artifact and check every object against its sources.

The expected inventory is rebuilt and must match the directory exactly (names, order, kinds,
shapes, formats, layouts, lengths). Payload checks derive the expected values independently of the
converter:

- the tokenizer resource equals `tekken.json` byte for byte;
- BF16 and FP32 copies equal their source words bit for bit, and widened FP32 words equal the
  BF16 source words shifted left by 16 bits;
- every MXFP8 object decodes through the layout codec (zero gap, finite codes, scale bytes in
  range); each scale byte `s` satisfies the rule's defining inequality
  `448 * 2^(s - 128) < amax <= 448 * 2^(s - 127)` (`s = 127` for an all-zero block), a stored
  `qscale_weight` equals `2^(s - 127)` exactly, and every code equals an FP64 round-to-nearest-
  even oracle that rounds `W * 2^(127 - s)` on its binade's quantum and assembles the E4M3FN bit
  fields itself;
- every routed record decodes through the layout's index-formula decoder (which rejects nonzero
  padding and scale bytes outside `[2, 252]`) to exactly the checkpoint's code and scale bytes;
- the NVFP4 draft head decodes through the layout codec; its divisor is `6 * 448 / amax` of the
  BF16 source in FP32, each scale word is the E4M3FN round-to-nearest-even value of
  `group_amax * divisor / 6` (clamped to 448), and each code is a nearest E2M1 value to the FP32
  evaluation of `(W * divisor) / scale` (either of two equidistant values).
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from tools.artifact.container import (
    Artifact,
    ArtifactObject,
    ResourceObject,
    ResourceSpec,
    TensorObject,
)
from tools.artifact.layouts import (
    decode_direct,
    decode_fp8_row_group_scaled_words,
    decode_nvfp4_words,
    decode_ungated_expert_tiles_record,
    ungated_expert_tiles_geometry,
)
from tools.convert.common.safetensors import ShardReader
from tools.reference.mistral5_nano.checkpoint import Block

from .inventory import (
    EXPERT_INTERMEDIATE,
    EXPERTS,
    INDEX_FILENAME,
    LATENT,
    MODEL_ID,
    MXFP4,
    MXFP8_TRANSFORMS,
    ROUTED_RECORD_COUNT,
    WEIGHTS_ID,
    ObjectPlan,
    Transform,
    build_inventory,
    expert_tensor_names,
    routed_prefixes,
)

_ROW_CHUNK = 2048
_DIRECT_CHUNK_BYTES = 256 << 20


class ValidationError(ValueError):
    """The artifact disagrees with its sources."""


@dataclass
class ValidationReport:
    objects: int = 0
    mxfp8_objects: int = 0
    mxfp8_codes: int = 0
    stored_scale_objects: int = 0
    nvfp4_objects: int = 0
    routed_experts: int = 0
    seconds: float = 0.0

    def to_json(self) -> dict[str, object]:
        return {
            "objects_checked": self.objects,
            "mxfp8_objects_checked": self.mxfp8_objects,
            "mxfp8_codes_checked": self.mxfp8_codes,
            "mxfp8_stored_scale_objects": self.stored_scale_objects,
            "nvfp4_objects_checked": self.nvfp4_objects,
            "routed_experts_checked": self.routed_experts,
            "seconds": round(self.seconds, 1),
            "passed": True,
        }


class _PayloadFile:
    """pread access to object payloads, so validation never maps the whole artifact."""

    def __init__(self, artifact: Artifact) -> None:
        self._fd = os.open(artifact.path, os.O_RDONLY)
        self._base = artifact.payload_offset

    def read(self, obj: ArtifactObject, begin: int = 0, length: int | None = None) -> bytearray:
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


def _source(reader: ShardReader, name: str, dtype: torch.dtype) -> torch.Tensor:
    tensor = reader.get(name)
    if tensor.dtype != dtype:
        raise ValidationError(f"{name}: expected {dtype}, got {tensor.dtype}")
    return tensor


def _check_rows(obj: TensorObject, payloads: _PayloadFile, sources: list[torch.Tensor]) -> None:
    """The payload is the sources' words, rows concatenated, compared in bounded slices."""

    begin = 0
    for source in sources:
        raw = source.contiguous().view(torch.uint8).reshape(-1)
        for start in range(0, raw.numel(), _DIRECT_CHUNK_BYTES):
            stop = min(raw.numel(), start + _DIRECT_CHUNK_BYTES)
            stored = payloads.read(obj, begin + start, stop - start)
            if not torch.equal(torch.frombuffer(stored, dtype=torch.uint8), raw[start:stop]):
                raise ValidationError(f"{obj.name}: words differ from their source")
        begin += raw.numel()
    if begin != obj.bytes:
        raise ValidationError(f"{obj.name}: sources hold {begin} bytes, payload {obj.bytes}")


def _check_widened(obj: TensorObject, payload: bytearray, source: torch.Tensor) -> None:
    stored = decode_direct(payload, "FP32", obj.shape).view(torch.int32)
    expected = (source.view(torch.int16).to(torch.int32) & 0xFFFF) << 16
    if not torch.equal(stored, expected.reshape(obj.shape)):
        raise ValidationError(f"{obj.name}: FP32 words are not the widened BF16 source")


def _pow2_f64(exponent: torch.Tensor) -> torch.Tensor:
    """Exact FP64 `2^exponent` from its exponent field (|exponent| < 1023)."""

    return ((exponent.to(torch.int64) + 1023) << 52).view(torch.float64)


def e4m3_oracle(x: torch.Tensor) -> torch.Tensor:
    """E4M3FN code words of FP64 values with |x| <= 448, rounded to nearest, ties to even.

    A magnitude in binade `[2^e, 2^(e+1))` (e >= -6; subnormals share e = -6) is a multiple of
    the quantum `2^(e-3)`; the quotient is rounded half to even, and the rounded value's sign,
    exponent field and three fraction bits are assembled directly.
    """

    magnitude = x.abs()
    _, exponent = torch.frexp(magnitude)  # magnitude = m * 2^exponent, m in [0.5, 1)
    binade = torch.clamp(exponent - 1, min=-6)
    quantum = _pow2_f64(binade - 3)
    value = torch.round(magnitude / quantum) * quantum
    _, rounded_exponent = torch.frexp(value)
    normal = value >= 2.0**-6
    field = torch.where(normal, rounded_exponent - 1 + 7, torch.zeros_like(rounded_exponent))
    fraction = torch.where(
        normal, (value / _pow2_f64(rounded_exponent - 1) - 1.0) * 8.0, value * 2.0**9
    )
    words = (field.to(torch.int32) << 3) | fraction.to(torch.int32)
    words |= torch.signbit(x).to(torch.int32) << 7
    return words.to(torch.uint8)


def _check_mxfp8(
    plan: ObjectPlan,
    obj: TensorObject,
    payload: bytearray,
    reader: ShardReader,
    report: ValidationReport,
) -> None:
    codes, scales = decode_fp8_row_group_scaled_words(payload, obj.shape)
    weight = torch.cat([_source(reader, name, torch.bfloat16) for name in plan.sources])
    if plan.transform is Transform.MXFP8_STORED:
        qscale = torch.cat([_source(reader, name, torch.float32) for name in plan.scales])
        if not torch.equal(qscale.double(), _pow2_f64(scales.to(torch.int64) - 127)):
            raise ValidationError(f"{obj.name}: scale bytes differ from the stored qscale_weight")
        report.stored_scale_objects += 1
    rows, columns = obj.shape
    for begin in range(0, rows, _ROW_CHUNK):
        end = min(rows, begin + _ROW_CHUNK)
        block = weight[begin:end].double().reshape(end - begin, columns // 32, 32)
        exponent = scales[begin:end].to(torch.int64) - 127
        amax = block.abs().amax(dim=-1)
        upper = 448.0 * _pow2_f64(exponent)
        rule = torch.where(amax > 0, (amax > 0.5 * upper) & (amax <= upper), exponent == 0)
        if not bool(rule.all()):
            raise ValidationError(f"{obj.name}: a scale byte breaks the ceil-power-of-two rule")
        scaled = (block * _pow2_f64(-exponent).unsqueeze(-1)).clamp(-448.0, 448.0)
        expected = e4m3_oracle(scaled).reshape(end - begin, columns)
        if not torch.equal(codes[begin:end], expected):
            raise ValidationError(f"{obj.name}: rows {begin}..{end} differ from the E4M3 oracle")
    report.mxfp8_objects += 1
    report.mxfp8_codes += rows * columns


_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _check_nvfp4(
    plan: ObjectPlan,
    obj: TensorObject,
    payload: bytearray,
    reader: ShardReader,
    report: ValidationReport,
) -> None:
    packed, scales, divisor = decode_nvfp4_words(payload, obj.shape)
    (name,) = plan.sources
    weight = _source(reader, name, torch.bfloat16)
    rows, columns = obj.shape
    amax = weight.abs().amax().float()
    if not torch.equal(divisor, (torch.tensor(6.0 * 448.0) / amax).to(torch.float32)):
        raise ValidationError(f"{obj.name}: divisor {float(divisor)} is not 6 * 448 / amax")
    magnitudes = torch.tensor(_E2M1_MAGNITUDES, dtype=torch.float64)
    for begin in range(0, rows, _ROW_CHUNK):
        end = min(rows, begin + _ROW_CHUNK)
        block = weight[begin:end].float().reshape(end - begin, columns // 16, 16)
        group_scale = (block.abs().amax(dim=-1) * divisor / 6.0).clamp(max=448.0)
        expected_scales = group_scale.to(torch.float8_e4m3fn).view(torch.uint8)
        if not torch.equal(scales[begin:end], expected_scales):
            raise ValidationError(f"{obj.name}: rows {begin}..{end} scale words differ")
        scale = expected_scales.view(torch.float8_e4m3fn).float()
        # The rule's target is the FP32 evaluation of (W * d_w) / scale; FP64 distances to it
        # then admit either neighbour exactly at a midpoint.
        target = block * divisor / torch.where(scale > 0, scale, 1.0).unsqueeze(-1)
        target = target.double()
        words = packed[begin:end].to(torch.int64)
        codes = torch.stack((words & 0x0F, words >> 4), dim=-1).reshape(target.shape)
        values = magnitudes[codes & 0x07] * torch.where((codes & 0x08) != 0, -1.0, 1.0)
        nearest = (target.abs().unsqueeze(-1) - magnitudes).abs().amin(dim=-1)
        sign_ok = (values == 0) | (torch.sign(values) == torch.sign(target))
        if not bool(((values.abs() - target.abs()).abs() == nearest).all() and sign_ok.all()):
            raise ValidationError(
                f"{obj.name}: rows {begin}..{end} hold a code that is not nearest"
            )
    report.nvfp4_objects += 1


def _check_routed(
    obj: TensorObject,
    payloads: _PayloadFile,
    reader: ShardReader,
    prefixes: tuple[str, ...],
    log: Callable[[str], None],
) -> int:
    geometry = ungated_expert_tiles_geometry(MXFP4, obj.shape)
    if geometry.experts != ROUTED_RECORD_COUNT or len(prefixes) * EXPERTS != geometry.experts:
        raise ValidationError(
            f"{obj.name}: {geometry.experts} records for {len(prefixes)} MoE blocks"
        )
    checked = 0
    for ordinal, prefix in enumerate(prefixes):
        started = time.perf_counter()
        for expert in range(EXPERTS):
            record = payloads.read(
                obj, (ordinal * EXPERTS + expert) * geometry.record_bytes, geometry.record_bytes
            )
            words = decode_ungated_expert_tiles_record(record, LATENT, EXPERT_INTERMEDIATE)
            up_codes, up_scales, down_codes, down_scales = (
                _source(reader, name, torch.uint8) for name in expert_tensor_names(prefix, expert)
            )
            if not (
                torch.equal(words.up.codes, up_codes)
                and torch.equal(words.up.scales, up_scales)
                and torch.equal(words.down.codes, down_codes)
                and torch.equal(words.down.scales, down_scales)
            ):
                raise ValidationError(
                    f"{obj.name}: record {ordinal * EXPERTS + expert} ({prefix}experts.{expert}) "
                    "differs from the checkpoint bytes"
                )
            checked += 1
        reader.close()
        log(f"  routed records: MoE {ordinal} checked ({time.perf_counter() - started:.1f}s)")
    return checked


def _check_directory(artifact: Artifact, plans: tuple[ObjectPlan, ...]) -> None:
    if (artifact.identity.model_id, artifact.identity.weights_id) != (MODEL_ID, WEIGHTS_ID):
        raise ValidationError(f"unexpected identity {artifact.identity}")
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


def validate_artifact(
    path: Path,
    model_dir: Path,
    blocks: list[Block],
    tokenizer_bytes: int,
    log: Callable[[str], None] = print,
) -> ValidationReport:
    """Validate one artifact against its checkpoint; raises `ValidationError` on any difference."""

    started = time.perf_counter()
    report = ValidationReport()
    plans = build_inventory(blocks, tokenizer_bytes)
    with Artifact(path) as artifact:
        _check_directory(artifact, plans)
        payloads = _PayloadFile(artifact)
        try:
            with ShardReader(model_dir, INDEX_FILENAME) as reader:
                for index, (plan, obj) in enumerate(zip(plans, artifact.objects, strict=True), 1):
                    if plan.transform is Transform.RESOURCE:
                        source = (model_dir / plan.sources[0]).read_bytes()
                        if bytes(payloads.read(obj)) != source:
                            raise ValidationError(f"{obj.name}: resource bytes differ")
                    elif plan.transform is Transform.ROUTED_RECORDS:
                        assert isinstance(obj, TensorObject)
                        report.routed_experts = _check_routed(
                            obj, payloads, reader, routed_prefixes(blocks), log
                        )
                    else:
                        assert isinstance(obj, TensorObject)
                        if plan.transform in MXFP8_TRANSFORMS:
                            _check_mxfp8(plan, obj, payloads.read(obj), reader, report)
                        elif plan.transform is Transform.NVFP4_MAXABS:
                            _check_nvfp4(plan, obj, payloads.read(obj), reader, report)
                        elif plan.transform is Transform.WIDEN_FP32:
                            (name,) = plan.sources
                            source_bf16 = _source(reader, name, torch.bfloat16)
                            _check_widened(obj, payloads.read(obj), source_bf16)
                        elif plan.transform is Transform.TAP_MAJOR:
                            sources = [
                                _source(reader, name, torch.bfloat16) for name in plan.sources
                            ]
                            _check_rows(obj, payloads, [torch.cat(sources).t().contiguous()])
                        else:
                            dtype = torch.float32 if obj.format == "FP32" else torch.bfloat16
                            sources = [_source(reader, name, dtype) for name in plan.sources]
                            _check_rows(obj, payloads, sources)
                    report.objects += 1
                    if index % 50 == 0:
                        log(f"  validated {index}/{len(plans)} objects")
        finally:
            payloads.close()
    if report.objects != len(plans):
        raise ValidationError("not every object was checked")
    report.seconds = time.perf_counter() - started
    return report
