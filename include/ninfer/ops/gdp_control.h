#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstdint>

namespace ninfer::ops {

// Mistral 5 Nano's GDP control rows. The fused projection P = [z | a | b] is BF16 [1632,T]: the
// output gate z in rows [0,1536) (head-major, 64 values per head), the decay input a in rows
// [1536,1560) (one per head) and the update strengths b in rows [1560,1632), row 1560 + 3h + j for
// update j of head h.
inline constexpr std::int32_t kGdpControlHeads    = 24;
inline constexpr std::int32_t kGdpControlValueDim = 64;
inline constexpr std::int32_t kGdpControlUpdates  = 3;
inline constexpr std::int32_t kGdpControlGateRows = kGdpControlHeads * kGdpControlValueDim;
inline constexpr std::int32_t kGdpControlDecayRow = kGdpControlGateRows;
inline constexpr std::int32_t kGdpControlBetaRow  = kGdpControlDecayRow + kGdpControlHeads;
inline constexpr std::int32_t kGdpControlProjectionRows =
    kGdpControlBetaRow + kGdpControlUpdates * kGdpControlHeads;
// The checkpoint's RMSNorm epsilon (params norm_eps).
inline constexpr float kGdpControlNormEps = 1.0e-5F;

/**
 * Op: gdp_gating
 *
 * The decay and update strengths of gated_delta_product from the projection P [1632,T]:
 *
 *   g[h,t]      = -exp(a_log[h]) * softplus(P[1536 + h, t] + dt_bias[h])     FP32 [24,T]
 *   beta[j,h,t] = sigmoid(P[1560 + 3h + j, t])                               FP32 [3,24,T]
 *
 * softplus(x) = log(1 + exp(x)). a_log and dt_bias are the checkpoint's FP32 [24] decay
 * parameters. The oracle evaluates both formulas in FP64 from the represented inputs; the
 * implementation uses FP32 transcendental functions (softplus(x) = x above 20, where log(1 +
 * exp(x)) equals x in FP32). beta's element order is the order of P's b rows, which is
 * gated_delta_product's [3,H,T]. Tokens are independent.
 *
 * projection is contiguous BF16 [1632,T], T >= 1; a_log and dt_bias contiguous FP32 [24]; g
 * contiguous FP32 [24,T] and beta contiguous FP32 [3,24,T] (Tensor ne {3, 24, T}). Outputs are
 * disjoint from each other and from every input. No workspace. Invalid arguments throw
 * std::invalid_argument before any work is queued. Asynchronous on stream and graph-capturable
 * for a fixed T and fixed addresses.
 */
void gdp_gating(const Tensor& projection, const Tensor& a_log, const Tensor& dt_bias, Tensor& g,
                Tensor& beta, cudaStream_t stream);

/**
 * Op: gdp_gated_norm
 *
 * The GDP output stage, gate then norm: for each token t and head h, with z = P[64h + d, t] from
 * the projection P [1632,T] and o the recurrence output BF16 [64,24,T]:
 *
 *   y[d]      = o[d,h,t] * SiLU(z[d])
 *   inv       = 1 / sqrt((1/64) sum_d y[d]^2 + 1e-5)
 *   out[64h + d, t] = y[d] * inv * weight[64h + d]                           BF16 [1536,T]
 *
 * weight is the checkpoint's plain (not zero-centered) BF16 [1536] output norm. The oracle
 * evaluates the formula in FP64 from the represented inputs with no intermediate rounding; the
 * implementation computes y and the norm in FP32, and the BF16 output rounds once.
 *
 * o is contiguous BF16 [64,24,T] (or [1536,T]), projection contiguous BF16 [1632,T], weight
 * contiguous BF16 [1536] and out contiguous BF16 [1536,T], T >= 1, each 4-byte aligned. out is
 * disjoint from every input. No workspace. Invalid arguments throw std::invalid_argument before
 * any work is queued. Asynchronous on stream and graph-capturable for a fixed T and fixed
 * addresses.
 */
void gdp_gated_norm(const Tensor& o, const Tensor& projection, const Tensor& weight, Tensor& out,
                    cudaStream_t stream);

} // namespace ninfer::ops
