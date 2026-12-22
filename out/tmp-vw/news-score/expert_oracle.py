"""Startup checks of actual routed records at the weight representation boundaries."""

from types import SimpleNamespace

import numpy as np
import torch
from backend_policy import EXPERT_CHECKS, PARTS
from iq_bank_decode import decode_bank
from stage1_kl_weights import _gate_up_tiles

from tools.artifact.ggml_layouts import decode_iq_lane_tiles_plane
from tools.convert.deepseek_v4_1_flash.profiles import layer_prefix, native_ids
from tools.reference.deepseek_v4_1_flash import codecs
from tools.reference.deepseek_v4_1_flash import forward as ref
from tools.reference.deepseek_v4_1_flash.ninfer_decode import decode_mxfp4_e2m1_plane


def sample(artifact, obj):
    count, _, _ = obj.shape
    if not count:
        raise ValueError(f"{obj.name}: empty oracle sample")
    with artifact.payload(obj) as raw:
        return np.frombuffer(raw, np.uint8).reshape(count, -1)[:1].copy()


def check_bits(actual, expected, device, where):
    dtype = {torch.float32: torch.int32, torch.bfloat16: torch.int16}[expected.dtype]
    if (
        actual.device != device
        or actual.shape != expected.shape
        or actual.dtype != expected.dtype
        or not torch.isfinite(expected).all()
        or not torch.equal(actual.cpu().view(dtype), expected.view(dtype))
    ):
        raise ValueError(f"{where}: device {actual.dtype} weights differ from CPU oracle")


def check_iq(artifact, obj, part, device, decode):
    _, n, k = obj.shape
    host = sample(artifact, obj)
    actual = decode_bank(torch.from_numpy(host).to(device), obj.format, n, k)
    raw = np.stack([decode_iq_lane_tiles_plane(p, obj.format, n, k) for p in host])
    if actual.device != device or not np.array_equal(actual.cpu().numpy().reshape(raw.shape), raw):
        raise ValueError(f"{obj.name}: device unpack differs from CPU bytes")
    projections = _gate_up_tiles(actual).unbind(2) if part == "gate_up" else (actual,)
    kind = obj.format.removeprefix("GGML_")
    expected = codecs.decode(kind, raw).reshape(len(host), n, k)
    if part == "gate_up":
        # Serialized rows alternate eight gate and eight up rows in each tile.
        tiles = expected.reshape(len(host), -1, 16, k)
        oracle = (tiles[:, :, :8], tiles[:, :, 8:])
    else:
        oracle = (expected,)
    rows = n // len(projections)
    info = SimpleNamespace(type_name=kind, ne=(k, rows, len(host)))
    for device_rows, cpu_rows in zip(projections, oracle, strict=True):
        weight = decode.gguf(device_rows.flatten(1), info)
        wanted = torch.from_numpy(cpu_rows.copy().reshape(len(host), rows, k))
        check_bits(weight, wanted, device, obj.name)
        check_bits(weight.bfloat16(), wanted.bfloat16(), device, obj.name)
    return len(host)


def source_mxfp4(data, scales):
    # E2M1 nibbles alternate low/high in the source; each 32 values share a UE8M0 byte.
    levels = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=np.float32,
    )
    if (scales == 255).any():
        raise ValueError("source MXFP4 oracle saw a reserved UE8M0 scale")
    values = np.stack((levels[data & 15], levels[data >> 4]), axis=-1)
    return np.ldexp(
        values.reshape(*scales.shape, 32), scales.astype(np.int32)[..., None] - 127
    ).reshape(*data.shape[:-1], -1)


def check_experts(quant, device, decode):
    """Fail before the forward if any required bank or represented weight check fails."""
    artifact, profile = quant.artifact, quant.profile
    receipts = {}
    for layer in range(ref.N_LAYERS):
        prefix = layer_prefix(layer)
        for bank, path in (("core", "routed_experts/"), ("extra", profile.extra_path)):
            for part in PARTS:
                try:
                    obj = artifact.find(prefix + path + part)
                except KeyError:
                    if bank == "core":
                        raise
                    continue
                key = f"{bank}/{obj.format}/{part}"
                if key not in receipts:
                    receipts[key] = {
                        "layer": layer,
                        "records": check_iq(artifact, obj, part, device, decode),
                    }

    for layer in range(ref.N_LAYERS):
        ids = native_ids(artifact, layer, profile)
        if ids:
            break
    else:
        raise ValueError("expert oracle did not find a native MXFP4 record")

    # Exercise both the production native split and compiled MXFP4 dequantizer.
    index, native = quant.native(layer, device)
    slot = int(index[ids[0]])
    if slot != 0:
        raise ValueError("native MXFP4 oracle record has the wrong slot")
    prefix = layer_prefix(layer) + profile.extra_path + "native/"
    for part, projections in zip(PARTS, ((0, 1), (2,)), strict=True):
        obj = artifact.find(prefix + part)
        _, n, k = obj.shape
        expected = decode_mxfp4_e2m1_plane(sample(artifact, obj)[0], n, k)
        if part == "gate_up":
            tiles = expected.reshape(-1, 16, k)
            rows = (tiles[:, :8].reshape(n // 2, k), tiles[:, 8:].reshape(n // 2, k))
        else:
            rows = (expected,)
        for p, cpu_rows in zip(projections, rows, strict=True):
            actual = decode.mxfp4(*(plane[slot : slot + 1] for plane in native[p]))
            check_bits(actual, torch.from_numpy(cpu_rows[None]).bfloat16(), device, obj.name)
        receipts[f"native/MXFP4_E2M1/{part}"] = {"layer": layer, "records": 1}

    for projection in ("w1", "w3", "w2"):
        stem = f"layers.{layer}.ffn.experts.{ids[0]}.{projection}."
        cpu = [quant.source.raw(stem + suffix, "cpu")[None] for suffix in ("weight", "scale")]
        actual = decode.mxfp4(*(t.to(device) for t in cpu))
        expected = source_mxfp4(*(t.numpy() for t in cpu))
        check_bits(actual, torch.from_numpy(expected).bfloat16(), device, stem)
        receipts[f"source/MXFP4_E2M1/{projection}"] = {"layer": layer, "records": 1}
    if receipts.keys() != EXPERT_CHECKS:
        raise ValueError("incomplete or unexpected expert oracle coverage")
    return receipts
