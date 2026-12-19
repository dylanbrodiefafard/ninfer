#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

// Mistral 5 Nano's sparse-MQA geometry: 16 query heads of width 256 over one shared key/value
// head, no rotary embedding, softmax scale 1/16.
inline constexpr std::int32_t kMqaHeads    = 16;
inline constexpr std::int32_t kMqaHeadDim  = 256;
inline constexpr std::int32_t kMqaKvGroup  = 128;
inline constexpr std::int32_t kMqaKvGroups = kMqaHeadDim / kMqaKvGroup;

/**
 * One sequence's FP8 key/value cache of one attention layer, in the model's trained KV format:
 * each 128-value group of a key or value row is E4M3FN codes with one UE8M0 power-of-two scale.
 * k_codes and v_codes are U8 [256, C] (position p's row at bytes [256p, 256p + 256)); k_scales and
 * v_scales are U8 [2, C] (group g of position p at byte 2p + g). C >= 1 is the capacity in
 * positions. The four planes are contiguous, 16-byte aligned, pairwise disjoint device tensors
 * owned by the caller. The cache holds no frontier: which positions are populated is the
 * caller's state.
 */
struct MqaFp8Cache {
    Tensor k_codes;
    Tensor v_codes;
    Tensor k_scales;
    Tensor v_scales;
};

/**
 * Op: mqa_fp8_kv_append
 *
 * Quantizes the key and value rows of T tokens into positions [first_position, first_position +
 * T) of the cache. kv is BF16 [512,T]: column t holds the key row in rows [0,256) and the value row
 * in rows [256,512), the attention key_value projection's output. For each 128-value group x of a
 * row (the model's FP8 KV rule):
 *
 *   ratio = FP32(max_i |x[i]|) / 448                  (an FP32 quotient)
 *   e     = max(ceil(log2(ratio)), -127), the logarithm taken exactly; e = 0 for an all-zero group
 *   scale byte = e + 127;  code[i] = E4M3FN_RNE_SATFINITE(x[i] / 2^e)
 *
 * The clamp keeps the scale inside UE8M0; it changes only groups whose maximum is below 2^-127 *
 * 448 (about 2.6e-36), where the model's FP32 scale is subnormal. Finite BF16 inputs give e <=
 * 120, so the scale byte is in [0, 247]. The codes and scale bytes are an exact codec of the
 * represented BF16 inputs and are verified exactly.
 *
 * kv is contiguous and 16-byte aligned, T >= 1, 0 <= first_position and first_position + T <= C.
 * The cache planes are disjoint from kv. Only the T positions' code rows and scale bytes are
 * written. No workspace. Invalid arguments throw std::invalid_argument before any work is
 * queued. Asynchronous on stream; graph capture fixes first_position.
 */
void mqa_fp8_kv_append(const Tensor& kv, std::int32_t first_position, MqaFp8Cache& cache,
                       cudaStream_t stream);

/**
 * Op: mqa_fp8_attention
 *
 * Dense causal attention of T query tokens at positions first_position + t over the cache. For
 * query column t, head h, with K[p] and V[p] the decoded cache rows (code times 2^(byte - 127)):
 *
 *   score[p]  = dot(q[:,h,t], K[p]) / 16,        0 <= p <= first_position + t
 *   out[:,h,t] = sum_p softmax(score)[p] * V[p]                    BF16 [256,16,T]
 *
 * This is the model's sparse MQA whenever every query sees at most the indexer's top-k (2048)
 * positions, when the selection is the whole causal prefix. q is BF16 [256,16,T]. Positions
 * [0, first_position + T) must be populated. The oracle evaluates the scores, a stable softmax
 * and the value sum in FP64 from the represented BF16 queries and the exactly decoded cache; the
 * implementation computes in FP32 with an online softmax over 32-position tiles. With few query
 * tokens (decode and verification) each token's causal prefix is split into spans of whole tiles
 * whose FP32 partials (maximum, sum, unnormalized values) are merged in a second step; the split
 * is a fixed function of (first_position, T).
 *
 * q and out are contiguous and 16-byte aligned, T >= 1, 0 <= first_position and first_position +
 * T <= C. out is disjoint from q and the cache. Workspace: at most
 * mqa_fp8_attention_workspace_bytes() from `workspace`, released on return. Invalid arguments
 * throw std::invalid_argument before any work is queued. Asynchronous on stream; graph capture
 * fixes first_position.
 */
void mqa_fp8_attention(const Tensor& q, const MqaFp8Cache& cache, std::int32_t first_position,
                       Tensor& out, WorkspaceArena& workspace, cudaStream_t stream);

// Workspace bytes of mqa_fp8_attention for every shape, from a 256-byte aligned arena cursor.
[[nodiscard]] std::size_t mqa_fp8_attention_workspace_bytes();

} // namespace ninfer::ops
