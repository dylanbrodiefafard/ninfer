#pragma once

// ninfer::ops - mixture-of-experts routing by square-root-softplus scores with selection-only
// expert biases (DeepSeek-V4.1-Flash).

#include "core/tensor.h"
#include "ninfer/ops/expert_route.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr std::int32_t kSqrtSoftplusMaxExperts = 320;
inline constexpr std::int32_t kSqrtSoftplusMaxTopK    = 8;

/**
 * Op: sqrt_softplus_route
 *
 * For column t of the router logits l FP32 [E, T]:
 *
 *   s_e     = sqrt(softplus(l[e, t]))            softplus(x) = ln(1 + e^x)
 *   ids     = the K experts with the largest s_e + bias[e], in descending order of that value
 *             (a tie goes to the lower expert)
 *   weights = s_{ids[k]} / (sum_k s_{ids[k]} + 1e-20) * route_scale
 *
 * The bias selects only: it does not enter the weights. Logits and bias have physical extent
 * S (logits [S,T], bias [S]); only the first E entries participate, where E is `true_width`
 * or S if `true_width` is zero. 1 <= E <= S <= 320, 1 <= K <= min(E, 8).
 * ids I32 [K,T]; weights FP32 [K,T]; 1 <= T <= 2^20; every tensor contiguous and
 * 16-byte aligned, outputs disjoint from the inputs. DeepSeek-V4.1-Flash uses K = 6 and
 * route_scale = 1.5, with 192 packed rows or a true width in a 224- or 320-row bucket.
 *
 * `positions` is empty (all columns live) or device I32 [T], contiguous and 16-byte aligned.
 * For a negative position, the column's logits are not read and all K entries are
 * (kInactiveExpertRoute, +0). Positions must be disjoint from both outputs.
 *
 * Numeric: FP32 softplus (max(x, 0) + log1p(exp(-|x|))), square root and normalization; the
 * selection is exact on the FP32 biased scores. Finite logits, bias and route_scale are required
 * for numerical results. NaN ranks sort below -infinity and tie by lower expert ID; padding is
 * never a candidate. The oracle is the FP64 formula; ids compare
 * exactly except where the oracle's K-th and (K+1)-th biased scores are within the FP32 profile,
 * weights pointwise. Workspace: none. Execution: asynchronous on `stream`, graph-capturable;
 * invalid arguments throw std::invalid_argument before any work is queued.
 */
void sqrt_softplus_route(const Tensor& logits, const Tensor& bias, float route_scale, Tensor& ids,
                         Tensor& weights, cudaStream_t stream, const Tensor& positions = {},
                         std::int32_t true_width = 0);

} // namespace ninfer::ops
