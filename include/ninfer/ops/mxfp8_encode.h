#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

// Device bytes of an MXFP8 matrix of `rows` x `columns`: the codes, then one scale byte for every
// 32 columns of a row. columns is a positive multiple of 256; throws std::invalid_argument
// otherwise.
[[nodiscard]] std::size_t mxfp8_encoded_bytes(std::int32_t rows, std::int32_t columns);

/**
 * Op: mxfp8_encode
 *
 * The MXFP8 (FP8_E4M3FN_G32_UE8M0) copy of a BF16 matrix W, by the rule of the Mistral 5 Nano
 * converter (docs/maintainer/mistral5-nano-artifact.md, Section 3). For each block of 32
 * consecutive columns of a row, with a = max |W|:
 *
 *   s       = 127 + ceil(log2(a / 448)), or 127 when a = 0
 *   code_i  = E4M3FN(W_i / 2^(s - 127)), rounded to nearest, ties to even
 *
 * Exact: codes and scale bytes equal the converter's bit for bit.
 *
 * `weight` is BF16, row-major, ne {columns, rows}, contiguous; `storage` holds at least
 * mxfp8_encoded_bytes(rows, columns), is 256-byte aligned and does not overlap it. Returns the
 * RowGroupScale Weight that views `storage`, for ops::linear. Synchronizes `stream` and throws
 * std::invalid_argument for invalid operands and for a matrix with an infinite or NaN element or
 * a scale byte outside [10, 246], which no registered artifact stores. No workspace.
 */
[[nodiscard]] Weight mxfp8_encode(const Tensor& weight, DeviceSpan storage, cudaStream_t stream);

} // namespace ninfer::ops
