#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

// Registered stream-mean geometries: four residual streams of a hidden state of width
// kFlashNextStreamMeanHidden (Qwen3.8-Flash-Next) or kQwen4StreamMeanHidden (Qwen4-35B-A3B).
inline constexpr std::int32_t kStreamMeanStreams         = 4;
inline constexpr std::int32_t kFlashNextStreamMeanHidden = 2560;
inline constexpr std::int32_t kQwen4StreamMeanHidden     = 2048;

[[nodiscard]] constexpr bool stream_mean_hidden_registered(std::int32_t hidden) noexcept {
    return hidden == kFlashNextStreamMeanHidden || hidden == kQwen4StreamMeanHidden;
}

/**
 * Op: stream_mean
 *
 * Math / indexing:
 *   out[d,t] = (1/4) * sum_{i=0}^{3} residual[d,i,t]   for d in [0,D), t in [0,T).
 *
 * Logical shapes:
 *   D = residual.ne[0] is a registered hidden width (stream_mean_hidden_registered: 2560 or
 *   2048). residual is BF16 [D,4,T] (channel fastest, then stream, then token), contiguous. out
 *   is BF16 [D,T] with contiguous rows (nb[0] = 2) and any column stride nb[1] >= 2D bytes that is
 *   a multiple of 16, so it may be a D-row slice of a wider feature matrix. T >= 1.
 *
 * Supported domain:
 *   BF16 only, at a registered geometry. residual.data and out.data are 16-byte aligned.
 *
 * Numeric:
 *   The oracle evaluates the mean in FP64 from the represented BF16 inputs. out holds one BF16
 *   rounding of the mean; private accumulation precision is implementation-defined and covered
 *   by the suite criterion. Non-finite inputs propagate as IEEE arithmetic gives.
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
