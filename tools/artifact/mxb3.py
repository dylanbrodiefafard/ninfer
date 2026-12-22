"""The `MXB3_BOOK64` numeric format (`docs/maintainer/tensor-formats.md` Section 3.8).

`BOOKS` is normative: book `b` maps the 3-bit code `c` to the int8 entry `BOOKS[b][c]`, a weight in
units of 1/16 of its sub-block's power of two. The kernels' copy is `kMxb3Books` in
`src/ops/kernel/iq_grids.h`; `tests/artifact/test_mxb3.py` checks that both are equal.
"""

from __future__ import annotations

import numpy as np

SEGMENT_BYTES = 105
SUB_BLOCKS = 8  # 32-weight sub-blocks per 256-weight row segment
SUB_BLOCK_WEIGHTS = 32
BOOK_BITS = 6
MAX_OFFSET = 3  # largest exponent offset of a sub-block below its segment's base

# The admitted base words: 2^(base - 134), the kernels' row scale, is a normal binary32 value, and
# the upper bound is that of MXFP4_E2M1.
MIN_BASE = 8
MAX_BASE = 252

# Entry unit: a weight is BOOKS[b][c] * 2^(base - offset - 127 - ENTRY_SHIFT).
ENTRY_SHIFT = 4

BOOKS = (
    (-96, -64, -48, -31, -14, 7, 33, 96),
    (-96, -64, -48, -30, -13, 2, 24, 61),
    (-96, -64, -48, -30, -12, 3, 24, 50),
    (-96, -64, -48, -30, -8, 16, 44, 64),
    (-96, -64, -48, -29, -12, 9, 29, 57),
    (-96, -64, -48, -26, 0, 25, 55, 96),
    (-96, -64, -48, -24, -2, 14, 30, 52),
    (-96, -64, -48, -19, 10, 31, 55, 96),
    (-96, -61, -29, -12, 8, 29, 48, 64),
    (-96, -60, -32, -16, 0, 16, 32, 54),
    (-96, -60, -22, 0, 24, 48, 64, 96),
    (-96, -59, -32, -16, 0, 25, 59, 96),
    (-96, -59, -24, -1, 15, 32, 52, 96),
    (-96, -58, -32, -16, 0, 16, 36, 96),
    (-96, -57, -32, -16, 0, 20, 52, 96),
    (-96, -57, -19, -1, 15, 31, 48, 64),
    (-96, -55, -31, -8, 15, 31, 59, 96),
    (-96, -54, -32, -16, 0, 16, 32, 60),
    (-96, -53, -31, -16, 1, 19, 48, 64),
    (-96, -53, -31, -14, 8, 30, 52, 96),
    (-96, -53, -20, 0, 16, 32, 57, 96),
    (-96, -52, -32, -16, 0, 21, 59, 96),
    (-96, -52, -30, -13, 3, 26, 48, 64),
    (-96, -51, -32, -19, -4, 8, 19, 32),
    (-96, -51, -32, -16, 0, 16, 32, 51),
    (-96, -51, -32, -16, 0, 16, 40, 96),
    (-96, -51, -25, -4, 12, 29, 48, 64),
    (-96, -51, -25, 0, 24, 48, 64, 96),
    (-96, -49, -32, -19, -4, 12, 29, 62),
    (-96, -49, -27, -16, -4, 12, 27, 49),
    (-96, -49, -19, -8, 0, 9, 27, 50),
    (-96, -29, -11, 0, 12, 28, 48, 64),
    (-64, -48, -32, -16, 0, 20, 56, 96),
    (-64, -48, -30, -9, 15, 44, 64, 96),
    (-64, -48, -29, -13, 8, 29, 60, 96),
    (-64, -48, -29, -12, 3, 27, 48, 64),
    (-64, -48, -29, -8, 12, 29, 48, 64),
    (-64, -48, -29, -7, 13, 30, 52, 96),
    (-64, -48, -28, -16, -4, 12, 28, 62),
    (-64, -48, -28, -13, 4, 24, 50, 96),
    (-64, -48, -28, -12, 0, 8, 16, 28),
    (-64, -48, -28, -12, 0, 12, 28, 48),
    (-64, -48, -28, -12, 4, 21, 48, 64),
    (-64, -48, -27, -11, 0, 8, 19, 49),
    (-64, -48, -24, 0, 25, 48, 64, 96),
    (-64, -8, 0, 8, 16, 31, 64, 96),
    (-63, -29, -11, 0, 8, 16, 28, 49),
    (-63, -28, -10, 0, 8, 22, 32, 96),
    (-63, -27, -16, -8, 0, 11, 27, 49),
    (-63, -27, -16, -8, 5, 18, 32, 96),
    (-61, -29, -12, 4, 24, 48, 64, 96),
    (-60, -32, -16, 0, 16, 32, 58, 96),
    (-55, -32, -16, 0, 16, 32, 51, 96),
    (-54, -24, -3, 13, 30, 48, 64, 96),
    (-51, -32, -16, 0, 16, 32, 58, 96),
    (-50, -30, -13, 4, 24, 48, 64, 96),
    (-49, -28, -12, 0, 12, 28, 50, 96),
    (-48, -28, -12, 4, 16, 28, 48, 64),
    (-48, -27, -16, -8, 0, 11, 28, 62),
    (-33, -24, -11, 0, 8, 19, 32, 62),
    (-32, -19, -8, 0, 8, 16, 27, 64),
    (-32, -19, -8, 0, 11, 26, 49, 96),
    (-28, -16, -8, 0, 12, 28, 48, 64),
    (-25, -10, 0, 8, 18, 48, 64, 96),
)


def pack_segments(
    base: np.ndarray, offsets: np.ndarray, books: np.ndarray, codes: np.ndarray
) -> np.ndarray:
    """The row segments ``[rows, K / 256, 105]`` of a matrix's fields.

    ``base`` is ``[rows, K / 256]``, ``offsets`` and ``books`` ``[rows, K / 256, 8]`` and ``codes``
    ``[rows, K / 256, 8, 32]``, all integers. Byte 0 is the base word, byte 1 + ib the descriptor
    ``book | offset << 6`` of sub-block ib and bytes 9 + 12 ib .. + 11 its codes, weight k in bits
    3 k .. 3 k + 2 of the little-endian field.
    """
    for name, field, low, high in (
        ("base word", base, MIN_BASE, MAX_BASE),
        ("exponent offset", offsets, 0, MAX_OFFSET),
        ("book", books, 0, len(BOOKS) - 1),
        ("code", codes, 0, 7),
    ):
        if field.size and (field.min() < low or field.max() > high):
            raise ValueError(f"MXB3_BOOK64 {name} must be in [{low}, {high}]")
    bits = ((codes[..., None] >> np.arange(3)) & 1).astype(np.uint8)
    packed = np.packbits(bits.reshape(*codes.shape[:2], -1), axis=-1, bitorder="little")
    head = np.concatenate((base[..., None], books | (offsets << BOOK_BITS)), axis=-1)
    return np.concatenate((head.astype(np.uint8), packed), axis=-1)
