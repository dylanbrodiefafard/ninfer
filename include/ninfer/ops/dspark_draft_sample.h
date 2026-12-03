#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/sampling.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

// The DSpark drafter's sampler geometry (DeepSeek-V4.1-Flash, plans/deepseek-v4.1-flash.md
// Section 3.3): a block of five hops over the 129,280-token vocabulary, a rank-256 Markov bias,
// 16 recorded candidates per hop, and the confidence head over the 5120-wide hidden state and the
// Markov embedding.
inline constexpr std::int32_t kDsparkBlock           = 5;
inline constexpr std::int32_t kDsparkVocab           = 129280;
inline constexpr std::int32_t kDsparkMarkovRank      = 256;
inline constexpr std::int32_t kDsparkCandidates      = 16;
inline constexpr std::int32_t kDsparkHidden          = 5120;
inline constexpr std::int32_t kDsparkConfidenceWidth = kDsparkHidden + kDsparkMarkovRank;
inline constexpr std::int32_t kDsparkMaxBatch        = 16;
// The RNG purpose of the draft draws (distinct from every SamplePurpose and from DFlash2's 16).
inline constexpr int kDsparkDraftSamplePurpose = 17;

/**
 * Op: dspark_draft_sample
 *
 * Math / indexing:
 *   For each row b in [0, B), with y_0 = anchors[b], and for hops i = 0 .. hops - 1 in order:
 *
 *     z_i[v] = U[v, i, b] + sum_{r<256} W2[r, v] * W1[r, y_i]          (v in [0, 129280))
 *
 *   in FP32, with U = head_logits, W1 = markov_embed and W2 = markov_head. The candidates
 *   cand[0..15] are the 16 largest z_i, value descending, the lower id first among equal values;
 *   NaN is never a candidate and -0 equals +0. The draft temperature is T_d =
 *   configs[b].draft_temperature when configs[b].p_less != 0, else configs[b].temperature.
 *     - T_d > 0: q[c] = exp((z_i[cand[c]] - z_i[cand[0]]) / T_d) / sum_c' (same), and the draft
 *       is cand[c*] for the least c* with u * S < sum_{c<=c*} e[c] (S the unnormalized sum, e the
 *       unnormalized terms; c* = 15 when no c qualifies), where
 *       u = sampling_uniform(configs[b].seed, positions[b] + 1, kDsparkDraftSamplePurpose, i).
 *     - T_d <= 0: the draft is cand[0] and q is one-hot at c = 0.
 *   drafts[i, b] = y_{i+1} = the draft; selector_ids[c, i, b] = cand[c]; selector_q[c, i, b] =
 *   q[c] (the accept Op's recorded proposal law, include/ninfer/ops/speculative_round.h);
 *   confidence_logits[i, b] = sum_{k<5120} w_c[k] h[k] + sum_{r<256} w_c[5120 + r] W1[r, y_i]
 *   with h[k] = sum_{j<4} pre[j, c] residual[k, j, c] at block column c = i + 5 b, the un-normed
 *   final collapse of the drafter (the DSpark confidence logit c_i, logged by the caller; no
 *   sigmoid). A degenerate law (T_d whose inverse overflows, or no finite candidate) draws
 *   greedily.
 *   positions[b] (below 2^31 - 1) is the anchor's position: the uniform is keyed by the round's
 * first draft position and the hop, so no later round reuses it.
 *
 * Logical shapes:
 *   head_logits FP32 [129280, 5, B], residual FP32 [5120, 4, 5 B] (the drafter's four residual
 *   copies) and pre FP32 [4, 5 B] (its last FFN pre mix), block column i of row b at column
 *   i + 5 b, contiguous; markov_embed and markov_head BF16 ne {256, 129280} (one
 *   contiguous 256-row per token), contiguous; confidence FP32 [5376]; anchors and positions I32
 *   [B]; drafts I32 [hops, B]; selector_ids I32 [16, hops, B]; selector_q FP32 [16, hops, B];
 *   confidence_logits FP32 [hops, B]. 1 <= B <= kDsparkMaxBatch, 1 <= hops <= kDsparkBlock.
 *   configs points to a device-resident SamplingConfig[B]. Every anchor is in [0, 129280).
 *   Every tensor is 16-byte aligned; outputs do not overlap each other or any input.
 *
 * Numeric:
 *   The oracle evaluates z_i in FP64 from the represented inputs. The kernel's z_i is an FP32 sum
 *   of 256 products plus U, so candidate membership and order follow the oracle outside FP32
 *   near-ties; q is the FP32 softmax of the kernel's candidate values and the draft is the
 *   inverse-CDF draw from exactly those terms. The confidence logit is an FP32 reduction.
 *
 * Effects:
 *   Writes every element of the four outputs; inputs are unchanged. Every launch reads only
 *   device data, so a captured graph replays with new rounds.
 *
 * Workspace:
 *   dspark_draft_sample_workspace_bytes(B) bytes of caller-owned transient storage (the per-chunk
 *   candidate lists of one hop).
 *
 * Execution: asynchronous on `stream`, graph-capturable (two launches per hop); invalid arguments
 * throw std::invalid_argument before any work is queued.
 */
[[nodiscard]] std::size_t dspark_draft_sample_workspace_bytes(std::int32_t batch);

void dspark_draft_sample(const Tensor& head_logits, const Tensor& residual, const Tensor& pre,
                         const Tensor& markov_embed, const Tensor& markov_head,
                         const Tensor& confidence, const Tensor& anchors, const Tensor& positions,
                         const SamplingConfig* configs, std::int32_t hops, Tensor& drafts,
                         Tensor& selector_ids, Tensor& selector_q, Tensor& confidence_logits,
                         WorkspaceArena& workspace, cudaStream_t stream);

} // namespace ninfer::ops
