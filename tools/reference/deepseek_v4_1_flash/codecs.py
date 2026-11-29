"""Exact decoders for the GGUF weight codecs of the DeepSeek-V4.1-Flash GSQ-RCO Coder.

Written from the format description in `out/sol/deepseek-v41/formats/README.md` §2 (the block
layouts of ggml-common.h and the formulas of ggml's CPU `dequantize_row_*`), not from ggml or
gguf-py code; the tests cross-check them bit-exactly against gguf-py's numpy dequantizers.

Every decoder takes the raw block bytes of one or more whole blocks and returns the normative
values as float32. All multi-byte fields are little-endian; `d` and `dmin` are IEEE binary16.

Exactness. For IQ1_M, IQ2_XXS, IQ2_XS, IQ4_NL and Q8_0 every value is a product of the FP16 scale
and small integers (at most 11 significant bits together with the FP16 mantissa), so it is exact in
FP32 and in FP64. Q5_K's two products (d*sc)*q and dmin*m are each exact in FP32, but their
difference is not in general; its normative value is the correctly rounded FP32 difference. The
difference is computed in FP64 and rounded once: when it is inexact in FP64 the subtrahend is
smaller than 2^-31 of the minuend, so the FP64 result lies within one FP64 ulp of an FP32 value
and the single FP32 rounding is still correct.
"""

import numpy as np

from .ggml_grids import IQ1S_GRID, IQ2XS_GRID, IQ2XXS_GRID, KVALUES_IQ4NL

QK_K = 256

# (block bytes, block elements) per codec.
BLOCK = {
    "IQ1_M": (56, 256),
    "IQ2_XXS": (66, 256),
    "IQ2_XS": (74, 256),
    "IQ4_NL": (18, 32),
    "Q5_K": (176, 256),
    "Q8_0": (34, 32),
}

IQ1M_DELTA = 0.125


def _grid_bytes(table, signed):
    raw = np.array(table, dtype=np.uint64).view(np.uint8).reshape(-1, 8)
    return raw.view(np.int8).astype(np.int32) if signed else raw.astype(np.int32)


_IQ2XXS = _grid_bytes(IQ2XXS_GRID, signed=False)  # [256, 8] in {8, 25, 43}
_IQ2XS = _grid_bytes(IQ2XS_GRID, signed=False)  # [512, 8] in {8, 25, 43}
_IQ1S = _grid_bytes(IQ1S_GRID, signed=True)  # [2048, 8] in {-1, 0, 1}
_KVALUES = np.array(KVALUES_IQ4NL, dtype=np.int32)


def ksigns() -> np.ndarray:
    """The 128 IQ2 sign bytes: bit 7 of entry i is the parity of i, so each 8-group has an even
    number of negative weights. Returns [128, 8] sign factors (+1 or -1) by weight j."""
    i = np.arange(128, dtype=np.uint32)
    parity = np.array([int(v).bit_count() & 1 for v in i], dtype=np.uint32)
    byte = i | (parity << 7)
    bits = (byte[:, None] >> np.arange(8, dtype=np.uint32)[None, :]) & 1
    return np.where(bits == 1, -1, 1).astype(np.int32)


_KSIGNS = ksigns()


def _blocks(raw, codec):
    nbytes, _ = BLOCK[codec]
    raw = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1)
    if raw.size % nbytes:
        raise ValueError(f"{codec}: {raw.size} bytes is not a whole number of {nbytes}-byte blocks")
    return raw.reshape(-1, nbytes)


def _f16(blocks, offset):
    return blocks[:, offset : offset + 2].copy().view(np.float16).reshape(-1).astype(np.float64)


def _u16(blocks, offset, count):
    return blocks[:, offset : offset + 2 * count].copy().view("<u2").astype(np.uint32)


def _u32(blocks, offset, count):
    return blocks[:, offset : offset + 4 * count].copy().view("<u4").astype(np.uint64)


def decode_iq2_xxs(raw) -> np.ndarray:
    """IQ2_XXS, 66 B per 256: {f16 d; u16 qs[32]}. Sub-block ib (32 weights) owns qs bytes
    8ib..8ib+7 as two u32 words: word 0 holds four 8-bit grid indices (one per 8 weights), word 1
    holds four 7-bit sign indices at bits 7l and the 4-bit scale ls at bits 28-31.
    w = d * (0.5 + ls) * 0.25 * grid * sign."""
    b = _blocks(raw, "IQ2_XXS")
    n = b.shape[0]
    d = _f16(b, 0)
    words = _u32(b, 2, 16).reshape(n, 8, 2)
    grid_idx = b[:, 2:66].reshape(n, 8, 8)[:, :, 0:4].astype(np.int64)  # [n, ib, l]
    aux1 = words[:, :, 1]
    sign_idx = (
        (aux1[:, :, None] >> (7 * np.arange(4, dtype=np.uint64))[None, None, :]) & 127
    ).astype(np.int64)
    ls = (aux1 >> 28).astype(np.float64)
    mag = _IQ2XXS[grid_idx]  # [n, 8, 4, 8]
    sgn = _KSIGNS[sign_idx]
    db = d[:, None] * (0.5 + ls) * 0.25  # [n, 8]
    w = db[:, :, None, None] * (mag * sgn)
    return w.reshape(n * QK_K).astype(np.float32)


def decode_iq2_xs(raw) -> np.ndarray:
    """IQ2_XS, 74 B per 256: {f16 d; u16 qs[32]; u8 scales[8]}. qs[k] (8 weights) holds a 9-bit
    grid index in bits 0-8 and a 7-bit sign index in bits 9-15. scales[ib] holds the 4-bit scale of
    qs[4ib..4ib+1] in its low nibble and of qs[4ib+2..4ib+3] in its high nibble.
    w = d * (0.5 + s) * 0.25 * grid * sign."""
    b = _blocks(raw, "IQ2_XS")
    n = b.shape[0]
    d = _f16(b, 0)
    qs = _u16(b, 2, 32).reshape(n, 8, 4)
    grid_idx = (qs & 511).astype(np.int64)
    sign_idx = (qs >> 9).astype(np.int64)
    sc = b[:, 66:74].astype(np.uint32)
    s4 = np.stack([sc & 15, sc & 15, sc >> 4, sc >> 4], axis=-1).astype(np.float64)  # [n, 8, 4]
    db = d[:, None, None] * (0.5 + s4) * 0.25
    w = db[..., None] * (_IQ2XS[grid_idx] * _KSIGNS[sign_idx])
    return w.reshape(n * QK_K).astype(np.float32)


def iq1m_scale(raw) -> np.ndarray:
    """The FP16 super-block scale of each IQ1_M block, scattered over the top nibbles of the four
    little-endian u16 words of `scales`: (w0 >> 12) | ((w1 >> 8) & 0xf0) | ((w2 >> 4) & 0xf00) |
    (w3 & 0xf000)."""
    b = _blocks(raw, "IQ1_M")
    sc = _u16(b, 48, 4)
    bits = (
        (sc[:, 0] >> 12)
        | ((sc[:, 1] >> 8) & 0xF0)
        | ((sc[:, 2] >> 4) & 0xF00)
        | (sc[:, 3] & 0xF000)
    )
    return bits.astype(np.uint16).view(np.float16)


def decode_iq1_m(raw) -> np.ndarray:
    """IQ1_M, 56 B per 256: {u8 qs[32]; u8 qh[16]; u8 scales[8]}, no explicit d (see iq1m_scale).
    Block ib (32 weights) has two 3-bit scales s1 = (w[ib/2] >> 6(ib%2)) & 7 for its first 16
    weights and s2 = (w[ib/2] >> (6(ib%2)+3)) & 7 for the second 16. Its four 8-weight groups take
    an 11-bit grid index qs[4ib+l] | (nibble & 7) << 8 from the nibbles qh[2ib] low, qh[2ib] high,
    qh[2ib+1] low, qh[2ib+1] high, whose bit 3 selects delta = -0.125 (set) or +0.125.
    w = d * (2s + 1) * (grid + delta)."""
    b = _blocks(raw, "IQ1_M")
    n = b.shape[0]
    d = iq1m_scale(b).astype(np.float64)
    sc = _u16(b, 48, 4)  # [n, 4]
    ib = np.arange(8)
    word = sc[:, ib // 2]  # [n, 8]
    shift = (6 * (ib % 2)).astype(np.uint32)
    s1 = (word >> shift[None, :]) & 7
    s2 = (word >> (shift[None, :] + 3)) & 7
    qh = b[:, 32:48].astype(np.uint32).reshape(n, 8, 2)
    nib = np.stack(
        [qh[:, :, 0] & 15, qh[:, :, 0] >> 4, qh[:, :, 1] & 15, qh[:, :, 1] >> 4], axis=-1
    )
    qs = b[:, 0:32].astype(np.uint32).reshape(n, 8, 4)
    idx = (qs | ((nib & 7) << 8)).astype(np.int64)
    delta = np.where((nib & 8) != 0, -IQ1M_DELTA, IQ1M_DELTA)  # [n, 8, 4]
    mult = np.stack([s1, s1, s2, s2], axis=-1).astype(np.float64) * 2 + 1  # [n, 8, 4]
    dl = d[:, None, None] * mult
    w = dl[..., None] * (_IQ1S[idx] + delta[..., None])
    return w.reshape(n * QK_K).astype(np.float32)


def decode_iq4_nl(raw) -> np.ndarray:
    """IQ4_NL, 18 B per 32: {f16 d; u8 qs[16]}. w[j] = d * kvalues[qs[j] & 15] and
    w[j + 16] = d * kvalues[qs[j] >> 4] for j = 0..15."""
    b = _blocks(raw, "IQ4_NL")
    n = b.shape[0]
    d = _f16(b, 0)
    qs = b[:, 2:18].astype(np.int64)
    codes = np.concatenate([qs & 15, qs >> 4], axis=1)  # [n, 32]
    return (d[:, None] * _KVALUES[codes]).reshape(n * 32).astype(np.float32)


def iq4_nl_codes(raw) -> tuple[np.ndarray, np.ndarray]:
    """The IQ4_NL blocks as exact (int8 kvalues [n, 32], FP16 d [n]): the value is d * code."""
    b = _blocks(raw, "IQ4_NL")
    qs = b[:, 2:18].astype(np.int64)
    codes = np.concatenate([qs & 15, qs >> 4], axis=1)
    return _KVALUES[codes].astype(np.int8), b[:, 0:2].copy().view(np.float16).reshape(-1)


def decode_q8_0(raw) -> np.ndarray:
    """Q8_0, 34 B per 32: {f16 d; i8 qs[32]}. w = d * q."""
    b = _blocks(raw, "Q8_0")
    n = b.shape[0]
    d = _f16(b, 0)
    q = b[:, 2:34].view(np.int8).astype(np.float64)
    return (d[:, None] * q).reshape(n * 32).astype(np.float32)


def q5_k_scale_min(scales) -> tuple[np.ndarray, np.ndarray]:
    """The eight 6-bit (scale, min) pairs of Q5_K's 12 scale bytes q: for j < 4, sc = q[j] & 63 and
    m = q[j+4] & 63; otherwise sc = (q[j+4] & 15) | (q[j-4] >> 6) << 4 and
    m = (q[j+4] >> 4) | (q[j] >> 6) << 4. Returns two [n, 8] arrays."""
    q = scales.astype(np.uint32)
    sc = np.empty((q.shape[0], 8), dtype=np.uint32)
    m = np.empty_like(sc)
    sc[:, 0:4] = q[:, 0:4] & 63
    m[:, 0:4] = q[:, 4:8] & 63
    sc[:, 4:8] = (q[:, 8:12] & 15) | ((q[:, 0:4] >> 6) << 4)
    m[:, 4:8] = (q[:, 8:12] >> 4) | ((q[:, 4:8] >> 6) << 4)
    return sc, m


def decode_q5_k(raw) -> np.ndarray:
    """Q5_K, 176 B per 256: {f16 d; f16 dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]}. Chunk
    c = 0..3 covers weights 64c..64c+63 with ql = qs[32c..32c+31]: weight 64c + l (l < 32) is
    q = (ql[l] & 15) + 16 * bit 2c of qh[l] in sub-block 2c, and weight 64c + 32 + l is
    q = (ql[l] >> 4) + 16 * bit 2c+1 of qh[l] in sub-block 2c+1. w = (d*sc)*q - (dmin*m), rounded
    once to FP32 (module docstring)."""
    b = _blocks(raw, "Q5_K")
    n = b.shape[0]
    d = _f16(b, 0)
    dmin = _f16(b, 2)
    sc, m = q5_k_scale_min(b[:, 4:16])
    qh = b[:, 16:48].astype(np.uint32)  # [n, 32]
    qs = b[:, 48:176].astype(np.uint32).reshape(n, 4, 32)
    q = np.empty((n, 8, 32), dtype=np.uint32)
    for c in range(4):
        q[:, 2 * c] = (qs[:, c] & 15) + 16 * ((qh >> (2 * c)) & 1)
        q[:, 2 * c + 1] = (qs[:, c] >> 4) + 16 * ((qh >> (2 * c + 1)) & 1)
    d1 = d[:, None] * sc  # exact: 11-bit mantissa times a 6-bit integer
    m1 = dmin[:, None] * m
    w = d1[:, :, None] * q - m1[:, :, None]
    return w.reshape(n * QK_K).astype(np.float32)


DECODERS = {
    "IQ1_M": decode_iq1_m,
    "IQ2_XXS": decode_iq2_xxs,
    "IQ2_XS": decode_iq2_xs,
    "IQ4_NL": decode_iq4_nl,
    "Q5_K": decode_q5_k,
    "Q8_0": decode_q8_0,
}


def decode(codec: str, raw) -> np.ndarray:
    """Decode whole blocks of `codec` (also BF16, F16 and F32 element arrays) to float32."""
    if codec == "F32":
        return np.ascontiguousarray(raw, dtype=np.uint8).view("<f4").astype(np.float32)
    if codec == "F16":
        return np.ascontiguousarray(raw, dtype=np.uint8).view("<f2").astype(np.float32)
    if codec == "BF16":
        bits = np.ascontiguousarray(raw, dtype=np.uint8).view("<u2").astype(np.uint32) << 16
        return bits.view(np.float32)
    return DECODERS[codec](raw)
