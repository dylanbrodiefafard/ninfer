#pragma once

#include "core/tensor.h"
#include "ninfer/ops/moe_expert_record.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstdint>

namespace ninfer::ops {

// The Flash-Next routing geometry (kFlashNextMoe) as flat constants, the spelling of the R9700
// expert helper (HIP), which is Flash-Next only: 512 routed experts, ten per token, and the 544-row
// control projection (the 512 router rows, the shared-expert gate row 512, and 31 zero rows of
// padding).
inline constexpr std::int32_t kMoeExperts       = kFlashNextMoe.experts;
inline constexpr std::int32_t kMoeTopK          = kFlashNextMoe.top_k;
inline constexpr std::int32_t kMoeSharedGateRow = kFlashNextMoe.shared_gate_row();
inline constexpr std::int32_t kMoeControlRows   = kFlashNextMoe.control_rows;

/**
 * Op: moe_route
 *
 * For a registered MoeGeometry with E experts, k per token and R control rows, and for each token
 * t with r = logits[0..E-1, t] (router logits), the geometry's MoeRoutingRule:
 *
 * Softmax (Flash-Next: E = 512, k = 10, R = 544; Qwen4: E = 256, k = 8, R = 288), with s =
 * logits[E, t] the shared-expert gate logit:
 *
 *   p             = softmax(r)                                   over all E experts
 *   expert_ids    = the k experts of largest p in descending order; equal FP32 logits keep
 *                   the lower expert id first (a stable descending sort)
 *   route_weights = p[expert_ids] / sum(p[expert_ids])           (renormalized over the k)
 *   shared_scale  = sigmoid(s)
 *
 * BiasedSigmoid (Nano: E = 512, k = 10, R = 512, routed_scale = 3.16F), with b = router_bias:
 *
 *   q             = sigmoid(r)                                   elementwise
 *   key           = q + b
 *   expert_ids    = the k experts of largest key in descending order; equal keys keep the
 *                   lower expert id first
 *   route_weights = routed_scale * q[expert_ids] / sum(q[expert_ids])
 *
 * The bias selects only: the weights use the unbiased scores. There is no shared scale.
 *
 * logits is FP32 [R,T] (rows past the router's and any shared gate row are ignored); expert_ids
 * is I32 [k,T]; route_weights is FP32 [k,T]; shared_scale is FP32 [T] with a shared expert and
 * empty (null data) without one; router_bias is FP32 [E] under BiasedSigmoid and empty under
 * Softmax. The geometry is selected by logits.ne[0] (R) and must agree with the outputs' k; any
 * other shape throws. All are contiguous, 16-byte aligned and pairwise disjoint; T >= 1; logits
 * and biases are finite. The oracle evaluates p, q and key in FP64 from the represented FP32
 * inputs. Softmax ids are exact. The implementation evaluates the softmax weights as exp(r_i -
 * r_max) normalized over the selected k in FP32, which equals the renormalized full softmax
 * mathematically. BiasedSigmoid ranks the FP32 keys fl(fl(sigmoid(r)) + b), sigmoid evaluated as
 * 1 / (1 + exp(-r)) within a few ulp, so two experts whose keys are within about 1e-6 of each other
 * (|key| < 2) may rank in either order; equal (r, b) pairs give equal keys and the lower id. No
 * workspace.
 *
 * With nonempty valid_columns, tokens are packed as t = b * packed_width + c, T = B *
 * packed_width. valid_columns is device I32 [B], contiguous, 16-byte aligned, disjoint from
 * every other tensor; the caller guarantees 1 <= valid_columns[b] <= packed_width. For each
 * padding column c >= valid_columns[b], evaluate the formula from logits at
 * b * packed_width + valid_columns[b] - 1 instead. Valid columns are unchanged, including
 * their implementation's output bits. Empty valid_columns means all T columns are valid
 * and requires packed_width == 1. All inputs and outputs live until stream completes.
 * Invalid host-visible arguments throw std::invalid_argument. Asynchronous on stream and
 * graph-capturable for fixed T and packed_width, with device counts allowed to vary on replay.
 */
void moe_route(const Tensor& logits, const Tensor& router_bias, Tensor& expert_ids,
               Tensor& route_weights, Tensor& shared_scale, const Tensor& valid_columns,
               std::int32_t packed_width, cudaStream_t stream);

/**
 * Op: moe_route_count
 *
 * Counts one layer call's routed set: with R = { expert_ids[j,t] : 0 <= j < k, 0 <= t < T },
 *
 *   route_counts[e, layer] += 1   for every e in R,
 *
 * wrapping modulo 2^64, and leaves every other entry unchanged. An expert routed by several
 * (token, j) pairs counts once, the one record read a routed-expert call makes for it. Packed
 * padding columns of moe_route repeat their row's last valid column, so they leave R unchanged.
 *
 * expert_ids is I32 [k,T] as moe_route writes it, every id in [0,E); route_counts is I64 [E,L],
 * contiguous, with E and k those of one registered MoeGeometry (Flash-Next and Nano: E = 512, k =
 * 10; Qwen4: E = 256, k = 8), L >= 1 and 0 <= layer < L; T >= 1 with k T < 2^31. Both are 16-byte
 * aligned and disjoint. Ids outside [0,E) are undefined behavior. Calls sharing route_counts run
 * in stream order. Exact integer arithmetic; no workspace. Asynchronous on stream and
 * graph-capturable for fixed T and layer. Invalid host-visible arguments throw
 * std::invalid_argument.
 */
void moe_route_count(const Tensor& expert_ids, Tensor& route_counts, std::int32_t layer,
                     cudaStream_t stream);

} // namespace ninfer::ops
