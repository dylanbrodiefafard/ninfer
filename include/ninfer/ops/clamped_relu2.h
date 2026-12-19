#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

/**
 * Op: clamped_relu2
 *
 * Mistral 5's clamped squared ReLU, in place, the activation between the two linears of its dense
 * and shared-expert FFNs (the routed experts apply the same function inside moe_experts):
 *
 *   ideal[i] = max(0, 16 tanh(x[i] / 16))^2                (range [0, 256))
 *
 * x is a contiguous, 16-byte-aligned BF16 tensor whose element count is a positive multiple of 8.
 * The oracle evaluates `ideal` in FP64 from the represented input; the implementation uses FP32
 * tanh, and the updated BF16 x is compared directly with the oracle. The Op mutates only x and
 * uses no workspace. Invalid arguments throw std::invalid_argument before any work is queued.
 * Asynchronous on stream and graph-capturable for a fixed shape and address.
 */
void clamped_relu2(Tensor& x, cudaStream_t stream);

} // namespace ninfer::ops
