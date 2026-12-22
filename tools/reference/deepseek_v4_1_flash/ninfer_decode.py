"""Exact value decoders for the stored tensors of a `deepseek-v4.1-flash/gsq-rco-coder` artifact.

Written from `docs/maintainer/storage-layouts.md` (Sections 3, 7 and 8) and the format formulas
of `docs/maintainer/tensor-formats.md` (Sections 3.6 to 3.8 and 6.2), not from the converter or the
layout codec: each decoder reads the stored fields where the layout places them and evaluates the
normative weight formula. They return float32 values, exact for every format here (IQ values in
FP64 before the exact cast, Q5_K through `codecs.decode_q5_k` on the unchanged GGUF blocks,
MXFP4_E2M1 as an E2M1 value, MXB3_BOOK64 as a book entry times a power of two and the VQ4 formats as an
int8 value times its integer level and its row scale).
"""

import numpy as np

from tools.artifact.mxb3 import BOOKS

from .codecs import _IQ1S, _IQ2XS, _IQ2XXS, _KSIGNS, decode_q5_k

TILE_ROWS = 16
LANES = 32
VQ4_TABLE_BYTES = 4096
CHUNK_BYTES = {
    "GGML_IQ2_XXS": 1056,
    "GGML_IQ2_XS": 1184,
    "GGML_IQ1_M": 896,
    "MXFP4_E2M1": 2176,
    "MXB3_BOOK64": 1680,
    "VQ4B6_BOOK32": 912,
    "VQ4B7_BOOK16": 1040,
}
_E2M1 = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
)
Q5K_BLOCK = 176


def _f16(raw: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(raw).view("<f2").astype(np.float64)


def _assemble(w: np.ndarray, tiles: int, k_blocks: int) -> np.ndarray:
    """[tiles, k_blocks, r, g, ib, t, j] values -> [rows, K] with row 16 m + 8 r + g and
    K 256 q + 32 ib + 8 t + j."""
    return (
        w.transpose(0, 2, 3, 1, 4, 5, 6)
        .reshape(tiles * TILE_ROWS, k_blocks * 256)
        .astype(np.float32)
    )


def _by_lane(stream: np.ndarray, tiles: int, k_blocks: int, per_lane: int) -> np.ndarray:
    """A per-lane stream [tiles, k_blocks, 32 * per_lane] as [tiles, k_blocks, g, t, per_lane]."""
    return stream.reshape(tiles, k_blocks, 8, 4, per_lane)


def _entries(stream: np.ndarray) -> np.ndarray:
    """Per-lane entry values [..., g, t, e] (e = 2 ib + r) as [..., r, g, ib, t]."""
    lead = stream.shape[:-3]
    return stream.reshape(*lead, 8, 4, 8, 2).transpose(
        *range(len(lead)), len(lead) + 3, len(lead), len(lead) + 2, len(lead) + 1
    )


def _row_d(chunks: np.ndarray, offset: int) -> np.ndarray:
    """The FP16 d of rows g + 8 r (u16 at offset + 4 g + 2 r) as [tiles, k_blocks, r, g]."""
    d = _f16(chunks[..., offset : offset + 32]).reshape(*chunks.shape[:2], 8, 2)
    return d.transpose(0, 1, 3, 2)


def decode_iq2_xxs_plane(plane: np.ndarray, rows: int, k: int) -> np.ndarray:
    tiles, k_blocks = rows // TILE_ROWS, k // 256
    c = np.ascontiguousarray(plane).reshape(tiles, k_blocks, CHUNK_BYTES["GGML_IQ2_XXS"])
    idx = _entries(_by_lane(c[..., 0:512], tiles, k_blocks, 16)).astype(np.int64)
    words = _by_lane(c[..., 512:1024].copy().view("<u8"), tiles, k_blocks, 2)  # [..., g, t, h]
    ib = np.arange(8)
    r = np.arange(2)
    # sign index of (r, ib) in word ib // 4 at bit 7 (2 (ib % 4) + r): [..., r, g, ib, t]
    word_of_ib = words[..., ib // 4]  # [..., g, t, ib]
    shift = (7 * (2 * (ib % 4)[None, :] + r[:, None])).astype(np.uint64)  # [r, ib]
    signs = (word_of_ib[..., None, :] >> shift[None, None, None, :, :]) & np.uint64(127)
    signs = signs.transpose(0, 1, 4, 2, 5, 3).astype(np.int64)  # [..., r, g, ib, t]
    # ls of sub-block 2 t + h, row (g, r) in word h of lane (g, t) at bit 56 + 4 r
    ls = (words[..., None] >> (56 + 4 * r).astype(np.uint64)) & np.uint64(15)  # [..., g, t, h, r]
    ls = ls.reshape(tiles, k_blocks, 8, 8, 2).transpose(0, 1, 4, 2, 3).astype(np.float64)
    scale = _row_d(c, 1024)[..., None] * (2 * ls + 1) / 8  # [..., r, g, ib]
    values = _IQ2XXS[idx] * _KSIGNS[signs]  # [..., r, g, ib, t, j]
    return _assemble(scale[..., None, None] * values, tiles, k_blocks)


def decode_iq2_xs_plane(plane: np.ndarray, rows: int, k: int) -> np.ndarray:
    tiles, k_blocks = rows // TILE_ROWS, k // 256
    c = np.ascontiguousarray(plane).reshape(tiles, k_blocks, CHUNK_BYTES["GGML_IQ2_XS"])
    low = _by_lane(c[..., 0:512].copy().view("<u2"), tiles, k_blocks, 8)
    high = _by_lane(c[..., 512:1024].copy().view("<u2"), tiles, k_blocks, 8)
    codes = _entries(np.concatenate((low, high), axis=-1)).astype(np.int64)  # e = 2 ib + r
    # byte 2 h + r of lane (g, t): scales[2 t + h] of row (g, r); low nibble half 0, high half 1
    sc = _by_lane(c[..., 1024:1152], tiles, k_blocks, 4).reshape(tiles, k_blocks, 8, 4, 2, 2)
    sc = sc.reshape(tiles, k_blocks, 8, 8, 2).transpose(0, 1, 4, 2, 3).astype(np.int64)  # r, g, ib
    halves = np.stack((sc & 15, sc >> 4), axis=-1)  # [..., r, g, ib, half]
    s = halves[..., np.array([0, 0, 1, 1])].astype(np.float64)  # [..., r, g, ib, t]
    scale = _row_d(c, 1152)[..., None, None] * (2 * s + 1) / 8
    values = _IQ2XS[codes & 511] * _KSIGNS[codes >> 9]
    return _assemble(scale[..., None] * values, tiles, k_blocks)


def decode_iq1_m_plane(plane: np.ndarray, rows: int, k: int) -> np.ndarray:
    tiles, k_blocks = rows // TILE_ROWS, k // 256
    c = np.ascontiguousarray(plane).reshape(tiles, k_blocks, CHUNK_BYTES["GGML_IQ1_M"])
    qs = _entries(_by_lane(c[..., 0:512], tiles, k_blocks, 16)).astype(np.int64)
    qh_word = _by_lane(c[..., 512:768].copy().view("<u8"), tiles, k_blocks, 1)[..., 0]
    e = np.arange(16, dtype=np.uint64)
    nibbles = ((qh_word[..., None] >> (4 * e)) & np.uint64(15)).astype(np.int64)  # [..., g, t, e]
    nibbles = _entries(nibbles)
    grid_index = qs | ((nibbles & 7) << 8)
    delta = np.where((nibbles & 8) != 0, -0.125, 0.125)
    words = c[..., 768:864].copy().view("<u4").reshape(tiles, k_blocks, 8, 3).astype(np.uint64)
    low = words[..., 0] | (words[..., 1] << np.uint64(32))
    high = words[..., 2]
    s = np.empty((tiles, k_blocks, 2, 8, 8, 2), dtype=np.float64)  # [..., r, g, ib, h]
    for r in range(2):
        for ib in range(8):
            for h in range(2):
                p = 3 * (16 * r + 2 * ib + h)
                if p + 3 <= 64:
                    field = low >> np.uint64(p)
                elif p >= 64:
                    field = high >> np.uint64(p - 64)
                else:
                    field = (low >> np.uint64(p)) | (high << np.uint64(64 - p))
                s[:, :, r, :, ib, h] = field & np.uint64(7)
    s = s[..., np.array([0, 0, 1, 1])]  # [..., r, g, ib, t]: groups 0, 1 half 0, groups 2, 3 half 1
    scale = _row_d(c, 864)[..., None, None] * (2 * s + 1) / 8
    q8 = 8 * (_IQ1S[grid_index] + delta[..., None])  # exact: in {+-1, +-7, +-9}
    return _assemble(scale[..., None] * q8, tiles, k_blocks)


def decode_mxfp4_e2m1_plane(plane: np.ndarray, rows: int, k: int) -> np.ndarray:
    """`iq-lane-tiles-v1` MXFP4_E2M1 (storage-layouts.md Section 8.6): u32 at
    512 (e / 4) + 16 L + 4 (e % 4) holds the eight E2M1 codes of entry e = 2 ib + r of lane
    L = 4 g + t (code j in bits 4 j .. 4 j + 3), and byte 2048 + 16 g + 8 r + ib the UE8M0
    scale of sub-block ib of row g + 8 r; w = e2m1 * 2^(scale - 127)."""
    tiles, k_blocks = rows // TILE_ROWS, k // 256
    c = np.ascontiguousarray(plane).reshape(tiles, k_blocks, CHUNK_BYTES["MXFP4_E2M1"])
    # words[..., j, L, i] is entry 4 j + i of lane L; as [..., e, g, t].
    words = c[..., 0:2048].copy().view("<u4").reshape(tiles, k_blocks, 4, 8, 4, 4)
    words = words.transpose(0, 1, 2, 5, 3, 4).reshape(tiles, k_blocks, 16, 8, 4)
    j = np.arange(8, dtype=np.uint32)
    codes = (words[..., None] >> (4 * j)) & 0xF  # [..., e, g, t, j]
    values = _E2M1[codes]
    # e = 2 ib + r -> [..., r, g, ib, t, j]
    values = values.reshape(tiles, k_blocks, 8, 2, 8, 4, 8).transpose(0, 1, 3, 4, 2, 5, 6)
    scales = c[..., 2048:2176].reshape(tiles, k_blocks, 8, 2, 8)  # [..., g, r, ib]
    if (scales > 252).any():
        raise ValueError("MXFP4_E2M1 payload holds a scale word above 252")
    power = np.ldexp(1.0, scales.astype(np.int64) - 127).transpose(0, 1, 3, 2, 4)  # [r, g, ib]
    return _assemble(values * power[..., None, None], tiles, k_blocks)


def decode_mxb3_book64_plane(plane: np.ndarray, rows: int, k: int) -> np.ndarray:
    """`iq-lane-tiles-v1` MXB3_BOOK64 (storage-layouts.md Section 8.7): the u32 at
    512 s + 16 L + 4 (2 q + r) holds in nibble j the code of weight j of lane L = 4 g + t, row
    g + 8 r, sub-block 4 q + s (bits 0..2) and bit s of the code of sub-block 4 q + 3 (bit 3);
    byte 1536 + 16 g + 8 r + ib is the descriptor of sub-block ib and byte 1664 + 2 g + r the base
    word of row g + 8 r; w = BOOKS[descriptor & 63][code] * 2^(base - (descriptor >> 6) - 131)."""
    tiles, k_blocks = rows // TILE_ROWS, k // 256
    c = np.ascontiguousarray(plane).reshape(tiles, k_blocks, CHUNK_BYTES["MXB3_BOOK64"])
    words = c[..., 0:1536].copy().view("<u4").reshape(tiles, k_blocks, 3, 8, 4, 2, 2)
    nibbles = (words[..., None] >> (4 * np.arange(8, dtype=np.uint32))) & 0xF
    codes = np.empty((tiles, k_blocks, 2, 8, 8, 4, 8), dtype=np.int64)  # [..., r, g, ib, t, j]
    for q in range(2):
        for r in range(2):
            stream = nibbles[:, :, :, :, :, q, r]  # [..., s, g, t, j]
            for s in range(3):
                codes[:, :, r, :, 4 * q + s] = stream[:, :, s] & 7
            top = stream >> 3
            codes[:, :, r, :, 4 * q + 3] = top[:, :, 0] | top[:, :, 1] << 1 | top[:, :, 2] << 2
    descriptor = c[..., 1536:1664].reshape(tiles, k_blocks, 8, 2, 8).transpose(0, 1, 3, 2, 4)
    descriptor = descriptor.astype(np.int64)  # [..., r, g, ib]
    base = c[..., 1664:1680].reshape(tiles, k_blocks, 8, 2).transpose(0, 1, 3, 2).astype(np.int64)
    if (base < 8).any() or (base > 252).any():
        raise ValueError("MXB3_BOOK64 payload holds a base word outside [8, 252]")
    book = np.array(BOOKS, dtype=np.float64)[descriptor & 63]  # [..., r, g, ib, 8]
    values = np.take_along_axis(book[..., None, :], codes, axis=-1)
    power = np.ldexp(1.0, base[..., None] - (descriptor >> 6) - 131)
    return _assemble(values * power[..., None, None], tiles, k_blocks)


def decode_vq4b6_book32_plane(plane: np.ndarray, rows: int, k: int) -> np.ndarray:
    """`iq-lane-tiles-v1` VQ4B6_BOOK32 (storage-layouts.md Section 8.8): lane L = 4 g + t, row
    g + 8 r has three u32 words, at 16 L + 4 (2 u + r) for u < 2 and 512 + 8 L + 4 r for u = 2. Code
    n = 2 ib + h, the weights 8 t + 4 h .. + 3 of sub-block ib, is at bit 6 (n % 5) of word n // 5
    for n < 15; code 15 has bits 2 u, 2 u + 1 in the top bits of word u. Byte 768 + 16 g + 8 r + ib
    is the descriptor of sub-block ib and byte 896 + 2 g + r the base byte B;
    w = V[code] * (5 + (descriptor >> 6)) * (1 + (B % 8) / 8) * 2^(B // 8 - 32), V the four entries
    code % 32 of book descriptor % 32 in the int8 table [32, 32, 4] that ends the plane, or -1 - V when bit 5 of the code is set; bit 5 of
    the descriptor does the same to the last two of the four."""
    tiles, k_blocks = rows // TILE_ROWS, k // 256
    chunks, table = np.split(np.ascontiguousarray(plane).reshape(-1), [-VQ4_TABLE_BYTES])
    c = chunks.reshape(tiles, k_blocks, CHUNK_BYTES["VQ4B6_BOOK32"])
    low = c[..., 0:512].copy().view("<u4").reshape(tiles, k_blocks, 8, 4, 2, 2)
    high = c[..., 512:768].copy().view("<u4").reshape(tiles, k_blocks, 8, 4, 1, 2)
    words = np.concatenate((low, high), axis=4).astype(np.int64)  # [..., g, t, u, r]
    codes = np.empty((tiles, k_blocks, 2, 8, 8, 4, 2), dtype=np.int64)  # [..., r, g, ib, t, h]
    for r in range(2):
        for n in range(16):
            if n < 15:
                code = (words[..., n // 5, r] >> (6 * (n % 5))) & 63
            else:
                code = sum((words[..., u, r] >> 30) << (2 * u) for u in range(3))
            codes[:, :, r, :, n >> 1, :, n & 1] = code
    descriptor = c[..., 768:896].reshape(tiles, k_blocks, 8, 2, 8).transpose(0, 1, 3, 2, 4)
    descriptor = descriptor.astype(np.int64)[..., None, None]  # [..., r, g, ib, 1, 1]
    base = c[..., 896:912].reshape(tiles, k_blocks, 8, 2).transpose(0, 1, 3, 2).astype(np.int64)
    books = table.view(np.int8).reshape(32, 32, 4).astype(np.int64)
    entry = books[descriptor & 31, codes & 31]  # [..., t, h, 4]
    twin = (descriptor >> 5 & 1)[..., None] * np.array([0, 0, 1, 1])
    value = np.where((codes >> 5)[..., None] ^ twin == 1, -1 - entry, entry)
    scale = np.ldexp(1.0 + (base % 8) / 8.0, base // 8 - 32)[..., None, None, None, None]
    weights = value * (5 + (descriptor >> 6))[..., None] * scale
    return _assemble(weights.reshape(*codes.shape[:-1], 8), tiles, k_blocks)


def decode_vq4b7_book16_plane(plane: np.ndarray, rows: int, k: int) -> np.ndarray:
    """`iq-lane-tiles-v1` VQ4B7_BOOK16 (storage-layouts.md Section 8.9): lane L = 4 g + t, row g + 8 r
    has a 112-bit stream, its bits 32 u .. + 31 the u32 at 16 L + 4 (2 u + r) for u < 2 and at
    512 + 8 L + 4 r for u = 2, its last 16 the u16 at 768 + 4 L + 2 r. Bits 7 n .. + 6 are code
    n = 2 ib + h, the weights 8 t + 4 h .. + 3 of sub-block ib. Byte 896 + 16 g + 8 r + ib is the
    descriptor of sub-block ib and byte 1024 + 2 g + r the base byte B;
    w = V[code] * (5 + (descriptor >> 6)) * (1 + (B % 8) / 8) * 2^(B // 8 - 32), V the four entries
    code % 64 of book descriptor % 16 in the int8 table [16, 64, 4] that ends the plane, or -1 - V when
    bit 6 of the code is set; bit 4 of the descriptor does the same to the last two of the four and bit 5
    to the second and fourth, each on top of the others."""
    tiles, k_blocks = rows // TILE_ROWS, k // 256
    chunks, table = np.split(np.ascontiguousarray(plane).reshape(-1), [-VQ4_TABLE_BYTES])
    c = chunks.reshape(tiles, k_blocks, CHUNK_BYTES["VQ4B7_BOOK16"])
    low = c[..., 0:512].reshape(tiles, k_blocks, 8, 4, 2, 2, 4)  # [..., g, t, u, r, byte]
    high = c[..., 512:768].reshape(tiles, k_blocks, 8, 4, 2, 4)
    last = c[..., 768:896].reshape(tiles, k_blocks, 8, 4, 2, 2)
    stream = np.concatenate((low[..., 0, :, :], low[..., 1, :, :], high, last), axis=-1)
    bits = np.unpackbits(stream, axis=-1, bitorder="little").reshape(*stream.shape[:-1], 8, 2, 7)
    codes = (bits.astype(np.int64) << np.arange(7)).sum(-1)  # [..., g, t, r, ib, h]
    codes = codes.transpose(0, 1, 4, 2, 5, 3, 6)  # [..., r, g, ib, t, h]
    descriptor = c[..., 896:1024].reshape(tiles, k_blocks, 8, 2, 8).transpose(0, 1, 3, 2, 4)
    descriptor = descriptor.astype(np.int64)[..., None, None]  # [..., r, g, ib, 1, 1]
    base = c[..., 1024:1040].reshape(tiles, k_blocks, 8, 2).transpose(0, 1, 3, 2).astype(np.int64)
    books = table.view(np.int8).reshape(16, 64, 4).astype(np.int64)
    entry = books[descriptor & 15, codes & 63]  # [..., t, h, 4]
    twin = (descriptor >> 4 & 1)[..., None] * np.array([0, 0, 1, 1])
    twin = twin ^ (descriptor >> 5 & 1)[..., None] * np.array([0, 1, 0, 1])
    value = np.where((codes >> 6)[..., None] ^ twin == 1, -1 - entry, entry)
    scale = np.ldexp(1.0 + (base % 8) / 8.0, base // 8 - 32)[..., None, None, None, None]
    weights = value * (5 + (descriptor >> 6))[..., None] * scale
    return _assemble(weights.reshape(*codes.shape[:-1], 8), tiles, k_blocks)


PLANE_DECODERS = {
    "GGML_IQ2_XXS": decode_iq2_xxs_plane,
    "GGML_IQ2_XS": decode_iq2_xs_plane,
    "GGML_IQ1_M": decode_iq1_m_plane,
    "MXFP4_E2M1": decode_mxfp4_e2m1_plane,
    "MXB3_BOOK64": decode_mxb3_book64_plane,
    "VQ4B6_BOOK32": decode_vq4b6_book32_plane,
    "VQ4B7_BOOK16": decode_vq4b7_book16_plane,
}


def iq_plane_bytes(format_name: str, rows: int, k: int) -> int:
    table = VQ4_TABLE_BYTES if format_name in ("VQ4B6_BOOK32", "VQ4B7_BOOK16") else 0
    return rows // TILE_ROWS * (k // 256) * CHUNK_BYTES[format_name] + table


def decode_q5k_rows(payload: np.ndarray, rows: int, k: int) -> np.ndarray:
    """`ggml-block-rows-v1`: the unchanged Q5_K blocks of each row, decoded to [rows, K]."""
    return decode_q5_k(payload).reshape(rows, k)


def decode_w8_row_split(payload: np.ndarray, rows: int, k: int) -> np.ndarray:
    """`row-split-k128-v1` W8G32_F16S with K % 128 == 0 (no physical padding): the int8 code plane
    [rows, K], then the binary16 scale plane [rows, K / 32] at the next 256-byte boundary;
    w = binary32(s) * q."""
    if k % 128:
        raise ValueError("this decoder covers unpadded K only")
    base = rows * k
    scale_offset = -(-base // 256) * 256
    payload = np.ascontiguousarray(payload).reshape(-1)
    if payload.size != scale_offset + rows * (k // 32) * 2:
        raise ValueError("W8G32 payload size differs from the row-split geometry")
    codes = payload[:base].view(np.int8).reshape(rows, k // 32, 32)
    scale_words = payload[scale_offset:].copy().view("<u2").reshape(rows, k // 32)
    scales = _f16(payload[scale_offset:]).reshape(rows, k // 32, 1)
    # W8G32_F16S validity (tensor-formats.md Sections 5.2, 6.1): codes in [-127, 127]; scales
    # finite and nonnegative without negative zero; a +0 scale only with zero codes.
    zero_scale = scale_words == 0
    if (
        (codes == -128).any()
        or (scale_words & 0x8000).any()
        or not np.isfinite(scales).all()
        or codes[zero_scale].any()
    ):
        raise ValueError("W8G32_F16S payload violates the code or scale domain")
    return (scales * codes.astype(np.float64)).reshape(rows, k).astype(np.float32)
