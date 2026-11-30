#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

// Registered stream-mean geometries: four residual streams of a 2560-wide BF16 hidden state
// (Qwen3.8-Flash-Next) or of a 5120-wide FP32 one (the DeepSeek-V4.1-Flash residual, whose layers
// 37..39 inputs feed the DSpark drafter).
inline constexpr std::int32_t kStreamMeanHidden     = 2560;
inline constexpr std::int32_t kStreamMeanWideHidden = 5120;
inline constexpr std::int32_t kStreamMeanStreams    = 4;

/**
 * Op: stream_mean
 *
 * Math / indexing:
 *   out[d,t] = (1/4) * sum_{i=0}^{3} residual[d,i,t]   for d in [0,D), t in [0,T).
 *
 * Logical shapes:
 *   residual is [D,4,T] (channel fastest, then stream, then token), contiguous; out is [D,T] of
 *   the same dtype with contiguous rows and any column stride nb[1] >= D * element bytes that is a
 *   multiple of 16, so it may be a D-row slice of a wider feature matrix. T >= 1.
 *
 * Supported domain:
 *   BF16 at D = 2560 and FP32 at D = 5120. residual.data and out.data are 16-byte aligned.
 *
 * Numeric:
 *   The oracle evaluates the mean in FP64 from the represented inputs. BF16: out holds one BF16
 *   rounding of the mean; private accumulation precision is implementation-defined and covered
 *   by the suite criterion. FP32: the sum accumulates in FP32 in stream order 0..3 and is scaled
 *   by the exact 1/4 (three roundings, relative error below 2^-22 of the sum of magnitudes).
 *   Non-finite inputs propagate as IEEE arithmetic gives.
 *
 * Effects:
 *   Writes out[0:D, 0:T] only; bytes between columns of a strided out are unchanged.
 *   residual is unchanged and must not overlap the byte span of out.
 *
 * Workspace:
 *   None.
 *
 * Execution:
 *   Asynchronous on stream and graph-capturable for fixed T and addresses. Invalid operands throw
 *   std::invalid_argument before any work is submitted.
 */
void stream_mean(const Tensor& residual, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops
