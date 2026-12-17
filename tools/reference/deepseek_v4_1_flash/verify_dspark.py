"""P1 gate of the DSpark companion: every `dspark/` value of an artifact against the checkpoint.

Independent of `tools.convert.deepseek_v4_1_flash.append_dspark`: the object-to-source map is
restated from `docs/maintainer/deepseek-v4.1-flash-artifact.md` Section 10, the checkpoint is read
by a raw safetensors parser with FP8 E4M3 and E2M1 decoded from their bit definitions, and the
artifact side is decoded by `ninfer_decode.py` (written from `storage-layouts.md`). The checks are

- MXFP4_E2M1 routed experts: every stored weight equals the checkpoint's e2m1 * 2^(e - 127) bit
  for bit as float64, and the stored UE8M0 scale words equal the source words (decoding alone
  cannot see a shifted scale paired with a shifted code only where codes are zero);
- copied BF16/FP32 words and kept router rows/bias entries: word for word; widened BF16 norms:
  the FP32 word is the BF16 word shifted by 16;
- W8G32_F16S requantized matrices: the stored codes and binary16 scale words equal the
  registered quantizer law (tensor-formats.md Section 7.2) evaluated here from the exact FP8
  values: s = binary16(binary32(amax / 127)), raised to the least subnormal when it underflows a
  nonzero group, r = binary32(1 / s), q = clamp(round_half_even(binary32(w r)), -127, 127);
- the base objects: descriptors equal and payloads byte-identical to the base artifact's.

    python3 -m tools.reference.deepseek_v4_1_flash.verify_dspark \\
        --dspark-dir DIR --kept-experts STAGES.json --base-artifact PATH --artifact PATH [--workers 8]

Writes `<artifact>.dspark.p1.json` and exits non-zero on any difference.
"""

import argparse
import json
import mmap
import multiprocessing
import struct
import sys
import time
from pathlib import Path

import numpy as np

from .ninfer_decode import decode_mxfp4_e2m1_plane, iq_plane_bytes

HIDDEN, INTER, VOCAB, STAGES, KEPT, RANK = 5120, 2304, 129_280, 3, 64, 256
SHARDS = tuple(f"model-000{n}-of-00048.safetensors" for n in (44, 45, 46))


def expected_objects() -> list:
    """(name, shape, format, layout, kind, stage, source stem) in artifact order (Section 10)."""
    out = []

    def t(name, shape, fmt, kind, stage, source):
        layout = {"W8G32_F16S": "row-split-k128-v1", "MXFP4_E2M1": "iq-lane-tiles-v1"}.get(
            fmt, "contiguous-le-v1"
        )
        out.append((name, tuple(shape), fmt, layout, kind, stage, source))

    t("dspark/main_proj", (HIDDEN, 3 * HIDDEN), "W8G32_F16S", "w8", 0, "main_proj")
    t("dspark/main_norm", (HIDDEN,), "FP32", "widen", 0, "main_norm.weight")
    for s in range(STAGES):
        p = f"dspark/stages/{s}/"
        t(p + "attention_norm", (HIDDEN,), "FP32", "widen", s, "attn_norm.weight")
        for site, src in (("hc_attention", "hc_attn"), ("hc_ffn", "hc_ffn")):
            t(p + site + "/fn", (24, 4 * HIDDEN), "FP32", "copy", s, src + "_fn")
            t(p + site + "/scale", (3,), "FP32", "copy", s, src + "_scale")
            t(p + site + "/base", (24,), "FP32", "copy", s, src + "_base")
        t(p + "attention/q_a", (1280, HIDDEN), "W8G32_F16S", "w8", s, "attn.wq_a")
        t(p + "attention/q_a_norm", (1280,), "FP32", "widen", s, "attn.q_norm.weight")
        t(p + "attention/q_b", (32768, 1280), "W8G32_F16S", "w8", s, "attn.wq_b")
        t(p + "attention/kv", (512, HIDDEN), "W8G32_F16S", "w8", s, "attn.wkv")
        t(p + "attention/kv_norm", (512,), "FP32", "widen", s, "attn.kv_norm.weight")
        t(p + "attention/sinks", (64,), "FP32", "copy", s, "attn.attn_sink")
        t(p + "attention/output_a", (8192, 4096), "W8G32_F16S", "w8", s, "attn.wo_a")
        t(p + "attention/output_b", (HIDDEN, 8192), "W8G32_F16S", "w8", s, "attn.wo_b")
        t(p + "ffn_norm", (HIDDEN,), "FP32", "widen", s, "ffn_norm.weight")
        t(p + "router/gate", (KEPT, HIDDEN), "BF16", "rows", s, "ffn.gate.weight")
        t(p + "router/bias", (KEPT,), "FP32", "rows", s, "ffn.gate.bias")
        t(p + "shared_expert/gate", (INTER, HIDDEN), "W8G32_F16S", "w8", s, "ffn.shared_experts.w1")
        t(p + "shared_expert/up", (INTER, HIDDEN), "W8G32_F16S", "w8", s, "ffn.shared_experts.w3")
        t(p + "shared_expert/down", (HIDDEN, INTER), "W8G32_F16S", "w8", s, "ffn.shared_experts.w2")
        t(p + "routed_experts/gate_up", (KEPT, 2 * INTER, HIDDEN), "MXFP4_E2M1", "gate_up", s, "")
        t(p + "routed_experts/down", (KEPT, HIDDEN, INTER), "MXFP4_E2M1", "down", s, "")
        t(p + "routed_experts/kept_experts", (KEPT,), "I32", "kept", s, "")
    t("dspark/norm", (HIDDEN,), "FP32", "widen", 2, "norm.weight")
    t("dspark/markov_embed", (VOCAB, RANK), "BF16", "copy", 2, "markov_head.embed.weight")
    t("dspark/markov_head", (VOCAB, RANK), "BF16", "copy", 2, "markov_head.head.weight")
    t("dspark/confidence", (HIDDEN + RANK,), "FP32", "widen", 2, "confidence_head.proj.weight")
    return out


class Safetensors:
    """Raw little-endian tensors of the three shards, by name, through one mmap each."""

    def __init__(self, root: Path):
        self.index = {}
        self.maps = []
        for shard in SHARDS:
            handle = (root / shard).open("rb")
            (size,) = struct.unpack("<Q", handle.read(8))
            header = json.loads(handle.read(size))
            data = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
            self.maps.append(data)
            for name, entry in header.items():
                if name != "__metadata__":
                    begin, end = entry["data_offsets"]
                    self.index[name] = (
                        data,
                        8 + size + begin,
                        end - begin,
                        entry["dtype"],
                        tuple(entry["shape"]),
                    )

    def get(self, name: str, dtype: str, shape: tuple) -> np.ndarray:
        data, offset, size, stored, stored_shape = self.index[name]
        if (stored, stored_shape) != (dtype, tuple(shape)):
            raise ValueError(f"{name}: {stored} {stored_shape}, expected {dtype} {shape}")
        return np.frombuffer(data, dtype=np.uint8, count=size, offset=offset)


def _e4m3_table() -> np.ndarray:
    """OCP FP8 E4M3 (fn): bias 7, no infinities, S.1111.111 NaN."""
    out = np.empty(256, dtype=np.float64)
    for code in range(256):
        sign = -1.0 if code & 0x80 else 1.0
        exponent, mantissa = (code >> 3) & 0xF, code & 7
        if exponent == 0xF and mantissa == 7:
            out[code] = np.nan
        elif exponent == 0:
            out[code] = sign * mantissa / 8.0 * 2.0**-6
        else:
            out[code] = sign * (1.0 + mantissa / 8.0) * 2.0 ** (exponent - 7)
    return out


E4M3 = _e4m3_table()
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


def fp8_values(src: Safetensors, stem: str, shape: tuple) -> np.ndarray:
    """The exact float32 values e4m3 * 2^(e - 127) of a 32x32 block-scaled FP8 matrix."""
    n, k = shape
    codes = src.get(stem + ".weight", "F8_E4M3", shape).reshape(n, k)
    exps = src.get(stem + ".scale", "F8_E8M0", (n // 32, k // 32)).reshape(n // 32, k // 32)
    if (exps == 255).any():
        raise ValueError(f"{stem}: UE8M0 NaN scale")
    power = np.ldexp(1.0, exps.astype(np.int64) - 127)
    values = E4M3[codes].reshape(n // 32, 32, k // 32, 32) * power[:, None, :, None]
    if not np.isfinite(values).all():
        raise ValueError(f"{stem}: NaN E4M3 code")
    out = values.reshape(n, k).astype(np.float32)
    if not (out.astype(np.float64) == values.reshape(n, k)).all():
        raise ValueError(f"{stem}: FP8 values are not exact in float32")
    return out


def w8_law(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The registered W8G32_F16S quantizer (codes int8 [N, K], scale words u16 [N, K / 32])."""
    n, k = w.shape
    groups = w.reshape(n, k // 32, 32)
    amax = np.abs(groups).max(axis=2)
    with np.errstate(under="ignore"):
        s = (amax.astype(np.float64) / 127.0).astype(np.float32).astype(np.float16)
    s[(s == 0) & (amax > 0)] = np.float16(2.0**-24)
    r = np.zeros(s.shape, dtype=np.float32)
    positive = s > 0
    r[positive] = (1.0 / s[positive].astype(np.float64)).astype(np.float32)
    q = np.clip(np.rint(groups * r[..., None]), -127, 127).astype(np.int8)
    return q.reshape(n, k), s.view(np.uint16)


def w8_stored(payload: np.ndarray, n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """row-split-k128-v1 with K % 128 == 0: codes [N, K], then binary16 scales at 256 B."""
    base = n * k
    scale_offset = -(-base // 256) * 256
    if payload.size != scale_offset + n * (k // 32) * 2:
        raise ValueError("W8G32 payload size differs from the row-split geometry")
    return (
        payload[:base].view(np.int8).reshape(n, k),
        payload[scale_offset:].copy().view("<u2").reshape(n, k // 32),
    )


def mxfp4_source(src: Safetensors, stem: str, n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Checkpoint MXFP4: values [N, K] (code 2j in the low nibble of byte j) and scale words."""
    packed = src.get(stem + ".weight", "I8", (n, k // 2)).reshape(n, k // 2)
    exps = src.get(stem + ".scale", "F8_E8M0", (n, k // 32)).reshape(n, k // 32)
    codes = np.stack((packed & 0xF, packed >> 4), axis=-1).reshape(n, k)
    values = E2M1[codes] * np.repeat(np.ldexp(1.0, exps.astype(np.int64) - 127), 32, axis=1)
    return values, exps


def mxfp4_stored_scales(plane: np.ndarray, n: int, k: int) -> np.ndarray:
    """Scale bytes of an MXFP4 plane as [N, K / 32]: byte 2048 + 16 g + 8 r + ib of chunk (tile,
    k-block) is sub-block ib of row 16 tile + g + 8 r."""
    tiles, blocks = n // 16, k // 256
    chunk = plane.reshape(tiles, blocks, 2176)[..., 2048:].reshape(tiles, blocks, 8, 2, 8)
    return chunk.transpose(0, 3, 2, 1, 4).reshape(n, k // 32)


_STATE = {}


def _init(dspark_dir: str, artifact: str, base: str, kept: dict):
    from tools.artifact.container import Artifact

    _STATE["src"] = Safetensors(Path(dspark_dir))
    _STATE["artifact"] = Artifact(artifact)
    _STATE["base"] = Artifact(base)
    _STATE["kept"] = kept


def _payload(name: str, which: str = "artifact") -> np.ndarray:
    return np.frombuffer(_STATE[which].payload(name), dtype=np.uint8)


def _differ64(left: np.ndarray, right: np.ndarray) -> int:
    return int(
        np.count_nonzero(
            left.astype(np.float64).view(np.uint64) != right.astype(np.float64).view(np.uint64)
        )
    )


def _task(task):
    kind, name, fmt, shape, stage, source, part = task
    src, kept = _STATE["src"], [int(e) for e in _STATE["kept"][str(stage)]] if stage >= 0 else []
    prefix = f"mtp.{stage}."
    if kind == "base":
        left, right = _payload(name), _payload(name, "base")
        if left.size != right.size:
            return name, "base", left.size, 1
        step = 64 << 20
        differ = any(
            (left[i : i + step] != right[i : i + step]).any() for i in range(0, left.size, step)
        )
        return name, "base", left.size, int(differ)
    data = _payload(name)
    if kind == "w8":
        q, s = w8_law(fp8_values(src, prefix + source, shape))
        got_q, got_s = w8_stored(data, *shape)
        return (
            name,
            fmt,
            q.size,
            int(np.count_nonzero(q != got_q)) + int(np.count_nonzero(s != got_s)),
        )
    if kind in ("gate_up", "down"):
        expert = kept[part]
        rows, k = shape[1], shape[2]
        plane_bytes = iq_plane_bytes(fmt, rows, k)
        plane = data[part * plane_bytes : (part + 1) * plane_bytes]
        stem = f"{prefix}ffn.experts.{expert}."
        if kind == "down":
            values, exps = mxfp4_source(src, stem + "w2", rows, k)
        else:
            gate, gate_e = mxfp4_source(src, stem + "w1", INTER, k)
            up, up_e = mxfp4_source(src, stem + "w3", INTER, k)
            # Matrix row 16 m + rho is gate row 8 m + rho (rho < 8), else up row 8 m + rho - 8.
            values = np.concatenate((gate.reshape(-1, 8, k), up.reshape(-1, 8, k)), 1).reshape(
                rows, k
            )
            exps = np.concatenate(
                (gate_e.reshape(-1, 8, k // 32), up_e.reshape(-1, 8, k // 32)), 1
            ).reshape(rows, k // 32)
        got = decode_mxfp4_e2m1_plane(plane, rows, k)
        differ = _differ64(got, values) + int(
            np.count_nonzero(mxfp4_stored_scales(plane, rows, k) != exps)
        )
        return name, fmt, values.size, differ
    if kind == "kept":
        got = data.view("<i4")
        return name, fmt, got.size, int(np.count_nonzero(got != np.array(kept)))
    if kind == "widen":
        bf16 = src.get(prefix + source, "BF16", (1, shape[0]) if "confidence" in source else shape)
        want = bf16.view("<u2").astype(np.uint32) << 16
        got = data.view("<u4")
        return name, fmt, got.size, int(np.count_nonzero(got != want))
    if kind in ("copy", "rows"):
        dtype = {"FP32": "F32", "BF16": "BF16"}[fmt]
        word = {"FP32": "<u4", "BF16": "<u2"}[fmt]
        full = (128, HIDDEN) if source == "ffn.gate.weight" else (128,) if kind == "rows" else shape
        want = src.get(prefix + source, dtype, full).view(word).reshape(full)
        if kind == "rows":
            want = want[kept]
        got = data.view(word).reshape(want.shape)
        return name, fmt, got.size, int(np.count_nonzero(got != want))
    raise AssertionError(kind)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dspark-dir", required=True)
    parser.add_argument("--kept-experts", type=Path, required=True)
    parser.add_argument("--base-artifact", required=True)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    started = time.time()

    from tools.artifact.container import Artifact

    artifact, base = Artifact(args.artifact), Artifact(args.base_artifact)
    failures = []
    if artifact.identity != base.identity:
        failures.append("identity differs from the base artifact")
    objects = expected_objects()
    names = [obj.name for obj in artifact.objects]
    base_names = [obj.name for obj in base.objects]
    if names[: len(base_names)] != base_names:
        failures.append("the base objects are not the artifact's leading objects")
    if names[len(base_names) :] != [o[0] for o in objects]:
        failures.append("dspark/ objects differ from Section 10 in name or order")
    found = {obj.name: obj for obj in artifact.objects}
    for obj in base.objects:
        mine = found.get(obj.name)
        if (
            mine is None
            or mine.kind != obj.kind
            or (
                obj.kind == "tensor"
                and (tuple(mine.shape), mine.format, mine.layout)
                != (tuple(obj.shape), obj.format, obj.layout)
            )
        ):
            failures.append(f"{obj.name}: descriptor differs from the base artifact")
    for name, shape, fmt, layout, *_ in objects:
        obj = found.get(name)
        if (
            obj is None
            or obj.kind != "tensor"
            or (tuple(obj.shape), obj.format, obj.layout) != (shape, fmt, layout)
        ):
            failures.append(f"{name}: missing or descriptor differs from Section 10")

    tasks = [("base", obj.name, None, None, -1, "", 0) for obj in base.objects]
    for name, shape, fmt, _layout, kind, stage, source in objects:
        parts = range(KEPT) if kind in ("gate_up", "down") else (0,)
        tasks += [(kind, name, fmt, shape, stage, source, part) for part in parts]
    totals: dict[str, list[int]] = {}
    kept = json.loads(args.kept_experts.read_text())["stages"]
    with multiprocessing.get_context("fork").Pool(
        args.workers,
        initializer=_init,
        initargs=(args.dspark_dir, args.artifact, args.base_artifact, kept),
    ) as pool:
        for done, (name, fmt, values, differ) in enumerate(pool.imap_unordered(_task, tasks), 1):
            entry = totals.setdefault(fmt, [0, 0])
            entry[0] += values
            entry[1] += differ
            if differ:
                failures.append(f"{name}: {differ} values differ")
            if done % 100 == 0 or done == len(tasks):
                print(f"{done}/{len(tasks)} tasks, {time.time() - started:.0f} s", flush=True)
    report = {
        "artifact": str(Path(args.artifact).resolve()),
        "base_artifact": str(Path(args.base_artifact).resolve()),
        "dspark_objects": len(objects),
        "compared": {
            k: {"values_or_bytes": v[0], "differing": v[1]} for k, v in sorted(totals.items())
        },
        "failures": failures,
        "seconds": round(time.time() - started),
    }
    Path(args.artifact + ".dspark.p1.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
