#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

/**
 * Elementwise residual update:
 *
 *   ideal[i] = x[i] + y[i].
 *
 * `y` and `x` are non-overlapping, same-shaped contiguous tensors, both BF16 or both FP32. The
 * Op updates all of x in place and leaves y unchanged. The oracle evaluates `ideal` in FP64 from
 * the represented inputs. The updated BF16 x is promoted and compared directly with that result;
 * output storage rounding belongs to the Op's numerical criterion, not the oracle. The FP32 sum is
 * one IEEE FP32 addition per element (round to nearest even), so FP32 results compare exactly
 * with the FP32 rounding of the oracle. Private BF16 kernel arithmetic is implementation-defined.
 * The Op uses no workspace or other persistent state.
 */
void residual_add(const Tensor& y, Tensor& x, cudaStream_t stream);

} // namespace ninfer::ops
