#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstdint>

namespace ninfer::ops {

// Value-head counts of the registered packed control projections: Qwen3.8-Flash-Next (a|b rows
// [96,T]) and Qwen4-35B-A3B ([64,T]).
inline constexpr std::int32_t kFlashNextGdnGatingHeads = 48;
inline constexpr std::int32_t kQwen4GdnGatingHeads     = 32;

/**
 * Prepares Gated DeltaNet decay and update gates:
 *
 *   g[h,t]    = -exp(A_log[h]) * softplus(a[h,t] + dt_bias[h])
 *   beta[h,t] = sigmoid(b[h,t]).
 *
 * `a` and `b` are contiguous BF16 [48,T], `A_log` and `dt_bias` are contiguous FP32 [48], and
 * `g` and `beta` are contiguous FP32 [48,T]. The oracle evaluates the formula naively in FP64;
 * transcendental implementation and intermediate precision are private kernel choices. Inputs and
 * the two outputs must be mutually non-overlapping. There is no workspace or persistent state side
 * effect.
 */
void gdn_gating(const Tensor& a, const Tensor& b, const Tensor& A_log, const Tensor& dt_bias,
                Tensor& g, Tensor& beta, cudaStream_t stream);

/**
 * gdn_gating over a packed FP32 control projection of H registered value heads, H =
 * kFlashNextGdnGatingHeads (the [96,2560] Flash-Next bf16_projection) or kQwen4GdnGatingHeads
 * (the [64,2048] Qwen4 projection): `ab` is contiguous FP32 [2H,T] whose rows 0..H-1 are a and
 * rows H..2H-1 are b for each token; A_log and dt_bias are contiguous FP32 [H]; g and beta are
 * contiguous FP32 [H,T]. The formula, oracle and non-overlap rule are those of gdn_gating; T >= 1.
 * Other head counts and invalid arguments throw std::invalid_argument.
 */
void gdn_gating_packed(const Tensor& ab, const Tensor& A_log, const Tensor& dt_bias, Tensor& g,
                       Tensor& beta, cudaStream_t stream);

} // namespace ninfer::ops
