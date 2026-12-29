#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/sampling.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

// The most logits of one column that rescore_logits replaces.
inline constexpr std::int32_t kRescoreMaxTokens = 192;

[[nodiscard]] std::size_t rescore_logits_workspace_bytes(std::int32_t token_domain,
                                                         std::int32_t columns);

/**
 * Op: rescore_logits
 *
 * Replaces the largest logits of every column, which come from an approximate output head, by those
 * of the exact one. For column t let E_t be the eligible tokens of [0, token_domain) and c_t the
 * (kRescoreMaxTokens + 1)-th largest logits[v,t] over v in E_t, equal values counted separately, or
 * minus infinity when E_t has at most kRescoreMaxTokens tokens. Then
 *
 *   logits[v,t] <- BF16(sum_k weight[v,k] * x[k,t])   for v in E_t with logits[v,t] > c_t
 *
 * and every other logit keeps its value. The set is a function of the logits alone: it takes all
 * tokens of one logit value or none, and at most kRescoreMaxTokens in all.
 *
 * Without configs every token is eligible. With configs, config b owns `columns_per_config`
 * consecutive columns, and only the columns whose config has an eligibility bitset
 * (SamplingConfig::allowed_token_words, with its column stride) are treated, with the tokens that
 * the bitset allows; suppressed tokens count as eligible. A second call with configs after one
 * without them thus adds the best allowed tokens of the masked columns.
 *
 * `logits` is BF16 [physical_rows,T], contiguous and 16-byte aligned, physical_rows a multiple of 8
 * and at least token_domain, all of its values in the domain finite; x is BF16 [K,T] and weight
 * BF16, row-major, ne {K, physical_rows}, both contiguous and 16-byte aligned, K a positive
 * multiple of 256. token_domain is a positive multiple of 32 and T >= 1. logits overlaps neither
 * input. The sum is accumulated in FP32 and rounded once to nearest even. The workspace is
 * rescore_logits_workspace_bytes(token_domain, T). Invalid operands throw std::invalid_argument
 * before any work is queued; asynchronous on `stream`.
 */
void rescore_logits(const Tensor& x, const Tensor& weight, std::int32_t token_domain,
                    const SamplingConfig* configs, std::int32_t columns_per_config, Tensor& logits,
                    WorkspaceArena& workspace, cudaStream_t stream);

} // namespace ninfer::ops
