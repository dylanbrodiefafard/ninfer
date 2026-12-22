"""Search encoder for `VQ4B6_BOOK32` and `VQ4B7_BOOK16` (`docs/maintainer/tensor-formats.md`
Sections 3.9 and 3.10).

`vq4_encoder.cpp` describes the search; this module compiles it for a format with the host C++
compiler on first use. It reads the represented source values, never another lossy codec's.
"""

from __future__ import annotations

import ctypes
import hashlib
import subprocess
import tempfile
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from tools.artifact import vq4b6, vq4b7
from tools.artifact.geometry import VQ4B6_SEGMENT_BYTES, VQ4B7_SEGMENT_BYTES

SEGMENT_WEIGHTS = 256

# Raise it with every change of the search or the rounding that changes encoded bytes.
ENCODER_VERSION = 1

# Without contraction every operation is a correctly rounded IEEE one, so the encoded bytes do not
# depend on the host's instruction set.
_FLAGS = ("-std=c++20", "-O3", "-march=native", "-mprefer-vector-width=512", "-ffp-contract=off")


class Producer(NamedTuple):
    """What the encoder of one format needs besides the search: the books it stores in every plane and
    the starting scale of a segment over the weighted RMS of its source."""

    code_bits: int
    segment_bytes: int
    books: np.ndarray
    scale_per_rms: float


PRODUCERS = {
    "VQ4B6_BOOK32": Producer(6, VQ4B6_SEGMENT_BYTES, vq4b6.BOOKS, vq4b6.SCALE_PER_RMS),
    "VQ4B7_BOOK16": Producer(7, VQ4B7_SEGMENT_BYTES, vq4b7.BOOKS, vq4b7.SCALE_PER_RMS),
}


def recipe(format_name: str, factor: np.ndarray | None = None) -> str:
    """Names everything here that determines the encoded bytes, for a cache of encoded planes.

    ``factor`` is the argument of `encode`.
    """
    producer = PRODUCERS[format_name]
    books = hashlib.sha256(producer.books.tobytes()).hexdigest()
    name = f"encoder-{ENCODER_VERSION}:scale-{producer.scale_per_rms!r}:books-{books}"
    if factor is None:
        return name
    return f"{name}:feedback-{hashlib.sha256(np.ascontiguousarray(factor)).hexdigest()}"


@cache
def _library(code_bits: int) -> ctypes.CDLL:
    source = Path(__file__).with_name("vq4_encoder.cpp")
    with tempfile.TemporaryDirectory(prefix="ninfer-vq4-encoder-") as folder:
        library = Path(folder) / "vq4_encoder.so"
        flags = (*_FLAGS, f"-DNINFER_VQ4_CODE_BITS={code_bits}", "-shared", "-fPIC", "-pthread")
        subprocess.run(["c++", *flags, str(source), "-o", str(library)], check=True)
        loaded = ctypes.CDLL(str(library))  # The mapping outlives the file.
    pointer, int64 = ctypes.c_void_p, ctypes.c_int64
    loaded.ninfer_vq4_encode.restype = ctypes.c_int
    loaded.ninfer_vq4_encode.argtypes = [
        pointer,
        ctypes.c_float,
        pointer,
        pointer,
        pointer,
        int64,
        int64,
        ctypes.c_int,
        pointer,
    ]
    return loaded


def encode(
    rows: np.ndarray,
    importance: np.ndarray,
    format_name: str,
    *,
    threads: int,
    factor: np.ndarray | None = None,
) -> np.ndarray:
    """The row segments ``[N, K / 256, segment bytes]`` of FP32 ``rows`` ``[N, K]``.

    ``importance`` ``[K]`` is the mean square of each input column, up to a common factor.

    With ``factor`` the encoder feeds the error of each segment back into the ones it encodes after
    it. The factor is FP32 ``[K, K]`` and holds, for the correlation R = L D L^T of the input columns,
    the unit lower triangular L with D on its diagonal; what is above the diagonal is not read.
    """
    producer = PRODUCERS[format_name]
    if rows.dtype != np.float32 or importance.dtype != np.float32 or rows.ndim != 2:
        raise TypeError("rows must be an FP32 matrix and importance FP32")
    count, columns = rows.shape
    if columns % SEGMENT_WEIGHTS or importance.shape != (columns,):
        raise ValueError(f"{format_name} needs K divisible by {SEGMENT_WEIGHTS} and K importances")
    if not np.isfinite(rows).all():
        raise ValueError("source weights must be finite")
    if not np.isfinite(importance).all() or (importance < 0).any():
        raise ValueError("importance must be finite and nonnegative")
    if factor is not None:
        if factor.dtype != np.float32 or factor.shape != (columns, columns):
            raise ValueError("the factor must be FP32 [K, K]")
        if not np.isfinite(factor).all() or (np.diagonal(factor) <= 0).any():
            raise ValueError("the factor must be finite with a positive diagonal")
        factor = np.ascontiguousarray(factor)
    books = np.ascontiguousarray(producer.books)
    rows, importance = np.ascontiguousarray(rows), np.ascontiguousarray(importance)
    segments = np.empty((count, columns // SEGMENT_WEIGHTS, producer.segment_bytes), dtype=np.uint8)
    status = _library(producer.code_bits).ninfer_vq4_encode(
        books.ctypes.data,
        producer.scale_per_rms,
        rows.ctypes.data,
        importance.ctypes.data,
        None if factor is None else factor.ctypes.data,
        count,
        columns,
        threads,
        segments.ctypes.data,
    )
    if status == 1:
        raise MemoryError(f"the {format_name} encoder could not allocate its threads or memory")
    if status != 0:
        raise ValueError(f"a source row is too large for {format_name}")
    return segments
