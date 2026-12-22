"""Encoder from the checkpoint's MXFP4 experts to `MXB3_BOOK64`
(`docs/maintainer/tensor-formats.md` Section 3.8).

Every source weight is `e2m1 * 2^(s - 127)` with one exponent word `s` per 32 weights. The encoder
keeps `s` and, for each such sub-block, chooses the book with the least importance-weighted squared
error and then the nearest entry for each weight (the lower book and the lower entry on a tie). It
only reads source codes; it never decodes another lossy codec.

Results do not depend on the thread count or the BLAS build: importances are scaled to integers per
sub-block, so every error is an exact integer below 2^53 in binary64.
"""

from __future__ import annotations

import numpy as np

from tools.artifact.mxb3 import (
    BOOKS,
    ENTRY_SHIFT,
    MAX_BASE,
    MAX_OFFSET,
    MIN_BASE,
    SUB_BLOCK_WEIGHTS,
    SUB_BLOCKS,
    pack_segments,
)

# E2M1 magnitudes in half units, so that every value is an integer; the entry unit is 1/16.
_HALVES = np.array([0, 1, 2, 3, 4, 6, 8, 12], dtype=np.int64)
_VALUES = np.concatenate((_HALVES, -_HALVES)) << (ENTRY_SHIFT - 1)  # by 4-bit E2M1 word
_BOOKS = np.array(BOOKS, dtype=np.int64)

# Importances become integers of at most this many bits.
_IMPORTANCE_BITS = 24

# A sub-block whose exponent lies below the smallest one its segment can store keeps the stored one
# and has its values divided by 2^x, x the excess. From an excess of 8 every value is nearer to zero
# than to any other entry, so larger ones are treated as 8.
_MAX_EXCESS = 8


def _nearest_entries() -> tuple[np.ndarray, np.ndarray]:
    """The nearest entry and its squared error by ``[excess, book, E2M1 word]``.

    Values and entries are multiplied by 2^x, which keeps both integers; errors are only compared
    within one sub-block, so their unit does not matter.
    """
    excess = np.arange(_MAX_EXCESS + 1)
    entries = _BOOKS[None, :, None, :] << excess[:, None, None, None]
    distance = np.abs(_VALUES[None, None, :, None] - entries)
    code = distance.argmin(axis=-1)
    error = np.take_along_axis(distance, code[..., None], axis=-1)[..., 0] ** 2
    if int(error.max()) * SUB_BLOCK_WEIGHTS << _IMPORTANCE_BITS >= 1 << 53:
        raise AssertionError("a sub-block's error is not exact in binary64")
    return code.astype(np.uint8), error.astype(np.float64)


_CODE, _ERROR = _nearest_entries()


def _exponents(words: np.ndarray, scales: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Base word, exponent offset and excess of each segment's sub-blocks.

    A sub-block of zeros has no exponent of its own and takes the largest offset.
    """
    empty = ~(words & 7).any(axis=-1)
    if ((scales < MIN_BASE) | (scales > MAX_BASE))[~empty].any():
        raise ValueError(f"MXB3_BOOK64 needs source exponent words in [{MIN_BASE}, {MAX_BASE}]")
    word = np.where(empty, 0, scales.astype(np.int64))
    base = np.maximum(word.max(axis=-1), MIN_BASE)
    below = base[..., None] - word
    offset = np.minimum(below, MAX_OFFSET)
    excess = np.where(empty, 0, np.minimum(below - offset, _MAX_EXCESS))
    return base, offset, excess


def _integer_importance(importance: np.ndarray) -> np.ndarray:
    groups = importance.astype(np.float64).reshape(-1, SUB_BLOCK_WEIGHTS)
    if not np.isfinite(groups).all() or (groups < 0).any():
        raise ValueError("importance must be finite and nonnegative")
    peak = groups.max(axis=1, keepdims=True)
    # Columns that carry no importance at all weigh alike.
    scaled = np.divide(groups, peak, out=np.ones_like(groups), where=peak > 0)
    return np.rint(scaled * (1 << _IMPORTANCE_BITS))


def encode(codes: np.ndarray, scales: np.ndarray, importance: np.ndarray) -> np.ndarray:
    """The `MXB3_BOOK64` row segments ``[rows, K / 256, 105]`` of one source matrix.

    ``codes`` is uint8 ``[rows, K / 2]`` (weight 2 j in the low nibble of byte j, weight 2 j + 1 in
    its high nibble), ``scales`` uint8 ``[rows, K / 32]`` and ``importance`` ``[K]``, the weight of
    each column's squared error up to a common factor.
    """
    if codes.dtype != np.uint8 or scales.dtype != np.uint8 or codes.ndim != 2 or scales.ndim != 2:
        raise TypeError("codes and scales must be uint8 matrices")
    rows, half_k = codes.shape
    k = 2 * half_k
    segment = SUB_BLOCKS * SUB_BLOCK_WEIGHTS
    if k % segment or scales.shape != (rows, k // SUB_BLOCK_WEIGHTS) or importance.shape != (k,):
        raise ValueError("MXB3_BOOK64 needs K divisible by 256, a scale per 32 and K importances")
    words = np.stack((codes & 15, codes >> 4), axis=-1)
    words = words.reshape(rows, k // segment, SUB_BLOCKS, SUB_BLOCK_WEIGHTS)
    base, offset, excess = _exponents(words, scales.reshape(rows, k // segment, SUB_BLOCKS))

    # The importance of each E2M1 word per sub-block, then every book's error on it.
    flat = words.reshape(-1, SUB_BLOCK_WEIGHTS)
    weight = np.broadcast_to(_integer_importance(importance), (rows, *(k // 32, 32)))
    index = np.arange(flat.shape[0])[:, None] * 16 + flat
    mass = np.bincount(index.ravel(), weights=weight.ravel(), minlength=16 * flat.shape[0])
    mass = mass.reshape(-1, 16)
    level = excess.reshape(-1)
    book = (mass @ _ERROR[0].T).argmin(axis=1)
    for x in np.unique(level[level > 0]):
        rare = level == x
        book[rare] = (mass[rare] @ _ERROR[x].T).argmin(axis=1)
    entry = _CODE[level[:, None], book[:, None], flat]
    return pack_segments(
        base, offset, book.reshape(offset.shape), entry.reshape(words.shape).astype(np.int64)
    )
