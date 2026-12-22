"""Search encoder for `VQ4B6_BOOK32` (`docs/maintainer/tensor-formats.md` Section 3.9).

`vq4_encoder.cpp` describes the search; this module compiles it with the host C++ compiler on first
use. It reads the represented source values, never another lossy codec's.
"""

from __future__ import annotations

import ctypes
import hashlib
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import numpy as np

from tools.artifact.geometry import VQ4B6_SEGMENT_BYTES
from tools.artifact.vq4b6 import BOOKS, SCALE_PER_RMS, SEGMENT_WEIGHTS

# Raise it with every change of the search or the rounding that changes encoded bytes.
ENCODER_VERSION = 1

# Without contraction every operation is a correctly rounded IEEE one, so the encoded bytes do not
# depend on the host's instruction set.
_FLAGS = ("-std=c++20", "-O3", "-march=native", "-mprefer-vector-width=512", "-ffp-contract=off")


def recipe(factor: np.ndarray | None = None) -> str:
    """Names everything here that determines the encoded bytes, for a cache of encoded planes.

    ``factor`` is the argument of `encode`.
    """
    books = hashlib.sha256(BOOKS.tobytes()).hexdigest()
    name = f"encoder-{ENCODER_VERSION}:scale-{SCALE_PER_RMS!r}:books-{books}"
    if factor is None:
        return name
    return f"{name}:feedback-{hashlib.sha256(np.ascontiguousarray(factor)).hexdigest()}"


@cache
def _library() -> ctypes.CDLL:
    source = Path(__file__).with_name("vq4_encoder.cpp")
    with tempfile.TemporaryDirectory(prefix="ninfer-vq4-encoder-") as folder:
        library = Path(folder) / "vq4_encoder.so"
        command = ["c++", *_FLAGS, "-shared", "-fPIC", "-pthread", str(source), "-o", str(library)]
        subprocess.run(command, check=True)
        loaded = ctypes.CDLL(str(library))  # The mapping outlives the file.
    pointer, int64 = ctypes.c_void_p, ctypes.c_int64
    loaded.ninfer_vq4b6_encode.restype = ctypes.c_int
    loaded.ninfer_vq4b6_encode.argtypes = [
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
    rows: np.ndarray, importance: np.ndarray, *, threads: int, factor: np.ndarray | None = None
) -> np.ndarray:
    """The row segments ``[N, K / 256, 57]`` of FP32 ``rows`` ``[N, K]``.

    ``importance`` ``[K]`` is the mean square of each input column, up to a common factor.

    With ``factor`` the encoder feeds the error of each segment back into the ones it encodes after
    it. The factor is FP32 ``[K, K]`` and holds, for the correlation R = L D L^T of the input columns,
    the unit lower triangular L with D on its diagonal; what is above the diagonal is not read.
    """
    if rows.dtype != np.float32 or importance.dtype != np.float32 or rows.ndim != 2:
        raise TypeError("rows must be an FP32 matrix and importance FP32")
    count, columns = rows.shape
    if columns % SEGMENT_WEIGHTS or importance.shape != (columns,):
        raise ValueError(f"VQ4B6_BOOK32 needs K divisible by {SEGMENT_WEIGHTS} and K importances")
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
    books = np.ascontiguousarray(BOOKS)
    rows, importance = np.ascontiguousarray(rows), np.ascontiguousarray(importance)
    segments = np.empty((count, columns // SEGMENT_WEIGHTS, VQ4B6_SEGMENT_BYTES), dtype=np.uint8)
    status = _library().ninfer_vq4b6_encode(
        books.ctypes.data,
        SCALE_PER_RMS,
        rows.ctypes.data,
        importance.ctypes.data,
        None if factor is None else factor.ctypes.data,
        count,
        columns,
        threads,
        segments.ctypes.data,
    )
    if status == 1:
        raise MemoryError("the VQ4B6_BOOK32 encoder could not allocate its threads or memory")
    if status != 0:
        raise ValueError("a source row is too large for VQ4B6_BOOK32")
    return segments
