"""Search encoder for `IQ1_M`, `IQ2_XXS` and `IQ2_XS` blocks.

It writes the same GGUF blocks as llama.cpp's encoder for the same formats, but searches every
codebook entry at every scale it considers, and it knows how the input columns correlate: it
carries the error of each group of eight weights into the groups that follow, so that the errors
cancel in the matrix's output. `iq_encoder.cpp` describes the search; this module compiles it with
the host C++ compiler on first use. `input_correlation.cpp` prepares the correlations.
"""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tools.reference.deepseek_v4_1_flash.ggml_grids import IQ1S_GRID, IQ2XS_GRID, IQ2XXS_GRID

BLOCK_WEIGHTS = 256
_GRID_ALIGNMENT = 64
# codec: (format number of `ninfer_iq_encode`, bytes per block, codebook, entry type)
_CODECS = {
    "IQ1_M": (0, 56, IQ1S_GRID, np.int8),
    "IQ2_XXS": (1, 66, IQ2XXS_GRID, np.uint8),
    "IQ2_XS": (2, 74, IQ2XS_GRID, np.uint8),
}
CODECS = frozenset(_CODECS)
# Without contraction every operation is a correctly rounded IEEE one, so the encoded bytes do not
# depend on the host's instruction set.
_FLAGS = ("-std=c++20", "-O3", "-march=native", "-mprefer-vector-width=512", "-ffp-contract=off")


def _compile(source: str, folder: str) -> ctypes.CDLL:
    path = Path(__file__).with_name(source)
    library = Path(folder) / path.with_suffix(".so").name
    command = ["c++", *_FLAGS, "-shared", "-fPIC", "-pthread", str(path), "-o", str(library)]
    subprocess.run(command, check=True)
    return ctypes.CDLL(str(library))  # The mapping outlives the file.


@cache
def _library() -> SimpleNamespace:
    pointer, int64 = ctypes.c_void_p, ctypes.c_int64
    with tempfile.TemporaryDirectory(prefix="ninfer-iq-encoder-") as folder:
        encoder = _compile("iq_encoder.cpp", folder)
        correlation = _compile("input_correlation.cpp", folder)
    library = SimpleNamespace(
        encode=encoder.ninfer_iq_encode,
        input_moment=correlation.ninfer_input_moment,
        down_moment=correlation.ninfer_down_moment,
        factor=correlation.ninfer_correlation_factor,
    )
    library.encode.argtypes = [ctypes.c_int, *[pointer] * 4, *[int64] * 2, ctypes.c_int, pointer]
    library.input_moment.argtypes = [*[pointer] * 2, *[int64] * 2, pointer]
    library.down_moment.argtypes = [*[pointer] * 2, int64, *[pointer] * 2, *[int64] * 2, pointer]
    library.factor.argtypes = [pointer, int64, ctypes.c_double, pointer]
    for function in vars(library).values():
        function.restype = ctypes.c_int
    return library


@cache
def _grid(codec: str) -> np.ndarray:
    """The codebook as aligned FP32 `[8, entries]`, one row per weight position."""
    _, _, table, entry_type = _CODECS[codec]
    values = np.array(table, dtype="<u8").view(entry_type).reshape(-1, 8).T
    raw = np.empty(values.size * 4 + _GRID_ALIGNMENT, dtype=np.uint8)
    start = -raw.ctypes.data % _GRID_ALIGNMENT
    grid = raw[start : start + values.size * 4].view(np.float32).reshape(values.shape)
    grid[:] = values
    return grid


def _bf16_rows(rows: np.ndarray) -> np.ndarray:
    if rows.dtype != np.uint16 or rows.ndim != 2 or rows.shape[1] % 64:
        raise ValueError("inputs must be BF16 words [rows, K] with K divisible by 64")
    return np.ascontiguousarray(rows)


def _row_weights(row_weight: np.ndarray, count: int) -> np.ndarray:
    if row_weight.dtype != np.float32 or row_weight.shape != (count,) or (row_weight < 0).any():
        raise ValueError("one nonnegative FP32 weight per row is required")
    return np.ascontiguousarray(row_weight)


def input_moment(rows: np.ndarray, row_weight: np.ndarray) -> np.ndarray:
    """Lower triangle `[K, K]` of the weighted sum of x^T x over BF16 rows x."""
    rows, row_weight = _bf16_rows(rows), _row_weights(row_weight, len(rows))
    moment = np.zeros((rows.shape[1], rows.shape[1]))
    if _library().input_moment(
        rows.ctypes.data, row_weight.ctypes.data, *rows.shape, moment.ctypes.data
    ):
        raise MemoryError("input moment")
    return moment


def down_moment(
    rows: np.ndarray, row_weight: np.ndarray, gate: np.ndarray, up: np.ndarray
) -> np.ndarray:
    """Lower triangle `[M, M]` of the weighted sum of h^T h over the expert's down inputs
    h = swiglu(gate x, up x), for BF16 rows x and FP32 `gate` and `up` `[M, K]`."""
    rows, row_weight = _bf16_rows(rows), _row_weights(row_weight, len(rows))
    if gate.shape != up.shape or gate.shape[1] != rows.shape[1] or gate.shape[0] % 64:
        raise ValueError("gate and up must be [M, K] with M divisible by 64")
    gate, up = (np.ascontiguousarray(m, dtype=np.float32) for m in (gate, up))
    moment = np.zeros((len(gate), len(gate)))
    if _library().down_moment(
        rows.ctypes.data,
        row_weight.ctypes.data,
        len(rows),
        gate.ctypes.data,
        up.ctypes.data,
        *gate.shape,
        moment.ctypes.data,
    ):
        raise MemoryError("down moment")
    return moment


def correlation_factor(moment: np.ndarray, damping: float) -> np.ndarray:
    """The `factor` argument of `encode` for inputs with this second moment (lower triangle).

    The moment is scaled to a correlation R with unit diagonal and damped to
    `(1 - damping) R + damping I`, which bounds how far a column is predicted from the others. The
    FP32 result `[K, K]` holds, for R = L D L^T, the unit lower triangular L with D on its diagonal.
    """
    if not 0 < damping <= 1:
        raise ValueError("damping must be in (0, 1]")
    if moment.dtype != np.float64 or moment.shape != (len(moment),) * 2 or len(moment) % 64:
        raise ValueError("the moment must be FP64 [K, K] with K divisible by 64")
    scratch = np.array(moment, order="C")
    factor = np.empty(moment.shape, dtype=np.float32)
    if _library().factor(scratch.ctypes.data, len(moment), damping, factor.ctypes.data):
        raise ValueError("the second moment is not finite and positive definite after damping")
    return factor


def encode(
    codec: str,
    rows: np.ndarray,
    importance: np.ndarray,
    factor: np.ndarray,
    *,
    threads: int,
) -> np.ndarray:
    """The GGUF blocks `[N, K / 256, block bytes]` of FP32 `rows` `[N, K]`.

    `importance` `[K]` is the mean square of each input column, up to a common factor, and `factor`
    the `correlation_factor` of the columns. Each row's scales are set so that its output has no
    systematic loss: the projection of the encoded row's output on the source row's is the latter.
    """
    number, block_bytes, _, _ = _CODECS[codec]
    if rows.dtype != np.float32 or importance.dtype != np.float32 or rows.ndim != 2:
        raise TypeError("rows must be an FP32 matrix and importance FP32")
    count, columns = rows.shape
    if columns % BLOCK_WEIGHTS or importance.shape != (columns,):
        raise ValueError(f"{codec} needs K divisible by {BLOCK_WEIGHTS} and K importances")
    if not np.isfinite(rows).all():
        raise ValueError("source weights must be finite")
    if not np.isfinite(importance).all() or (importance < 0).any():
        raise ValueError("importance must be finite and nonnegative")
    if (
        factor.dtype != np.float32
        or factor.shape != (columns, columns)
        or not factor.flags.c_contiguous
        or not (np.diagonal(factor) > 0).all()
    ):
        raise ValueError("factor must come from correlation_factor for the same columns")
    rows, importance = np.ascontiguousarray(rows), np.ascontiguousarray(importance)
    blocks = np.empty((count, columns // BLOCK_WEIGHTS, block_bytes), dtype=np.uint8)
    pointers = (
        _grid(codec).ctypes.data,
        rows.ctypes.data,
        importance.ctypes.data,
        factor.ctypes.data,
    )
    if _library().encode(number, *pointers, count, columns, threads, blocks.ctypes.data):
        raise MemoryError(f"{codec} encoder could not allocate its threads or memory")
    return blocks
