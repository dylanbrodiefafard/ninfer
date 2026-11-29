#pragma once

// ninfer::ops - the clamped SwiGLU of DeepSeek-V4.1-Flash's shared expert, published as the I8G32
// activation of its down projection.

#include "ninfer/ops/i8g32_activation.h"

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops {

/**
 * Op: clamped_swiglu_i8g32
 *
 *   h[i,t] = SiLU(min(gate[i,t], 10)) * clamp(up[i,t], -10, 10),   SiLU(z) = z / (1 + e^-z)
 *
 * the intermediate of the routed experts (iq_clamped_experts) applied to the projections of the
 * shared expert, written to `out` as the I8G32 codec (ninfer/ops/i8g32_activation.h) of the FP32
 * h. gate and up are contiguous, non-null, 16-byte-aligned, mutually non-overlapping FP32 [I,T]
 * with I a positive multiple of 32 and T positive, every value finite; `out` is an activation of I
 * rows and T columns disjoint from both.
 *
 * Numeric: h is FP32 (expf in the SiLU, one FP32 product); the codec is exact on the FP32 h. The
 * oracle evaluates h in FP64 and applies the codec; codes may differ by one where the FP64 and
 * FP32 quotients round differently, and scales follow the FP32 amax. Workspace: none. Execution:
 * asynchronous on `stream`, graph-capturable; invalid arguments throw std::invalid_argument
 * before any work is queued.
 */
void clamped_swiglu_i8g32(const Tensor& gate, const Tensor& up, I8G32Activation& out,
                          cudaStream_t stream);

} // namespace ninfer::ops
