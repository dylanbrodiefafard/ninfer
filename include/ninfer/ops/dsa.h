#pragma once

#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::ops {

// Mistral 5 Nano's DeepSeek-style sparse attention (DSA): sparse multi-query attention of 16 query
// heads of width 256 over one shared key/value head (no rotary embedding, softmax scale 1/16),
// whose key positions a lightning indexer selects per query token: four 128-wide FP8 query heads
// against one 128-wide FP8 key per token, the top 2048 tokens of the causal prefix.
inline constexpr std::int32_t kDsaHeadDim       = 256;
inline constexpr std::int32_t kDsaQueryHeads    = 16;
inline constexpr std::int32_t kDsaKvGroup       = 128;
inline constexpr std::int32_t kDsaKvGroups      = kDsaHeadDim / kDsaKvGroup;
inline constexpr std::int32_t kDsaIndexHeadDim  = 128;
inline constexpr std::int32_t kDsaIndexHeads    = 4;
inline constexpr std::int32_t kDsaIndexInputDim = 3072;
inline constexpr std::int32_t kDsaTopK          = 2048;

// DSA state pages: a page holds 64 consecutive logical token slots of one lane. Equal to the paged
// KV pool's page size.
inline constexpr std::int32_t kDsaPageTokens = 64;
// The largest lane capacity the DSA Ops accept, in tokens.
inline constexpr std::int32_t kDsaMaximumCapacity = std::int32_t{1} << 20;
// The most physical pages a state may hold, so every physical token row page * 64 + slot stays
// below 2^30 and the kernels address rows in 32 bits.
inline constexpr std::int32_t kDsaMaximumPages = std::int32_t{1} << 24;

/**
 * Persistent paged DSA state of one layer for every lane: the planes of a PageMajor paged pool (one
 * physical page id addresses the same page of every plane) plus its block-table matrix. With
 * P <= kDsaMaximumPages physical pages, every plane is a contiguous, 16-byte aligned [lead, 64, P]
 * tensor (lead fastest, then the token's slot within the page, then the page), written by
 * dsa_state_append:
 *
 *   k_codes, v_codes      U8 [256,64,P]: the token's key and value rows as E4M3FN codes;
 *   k_scales, v_scales    U8 [2,64,P]: the UE8M0 scale byte of each row's 128-value group g;
 *   index_codes           U8 [128,64,P]: the token's normalized indexer key as E4M3FN codes;
 *   index_scales          U8 [1,64,P]: the indexer key's UE8M0 scale byte.
 *
 * A row's value is code times 2^(byte - 127) (the FP8 rule of dsa_state_append). block_tables is
 * contiguous I32 [L, rows]: lane (table row) r maps its logical page p, i.e. its logical slots
 * [64p, 64p+64), to physical page block_tables[p, r]. A lane's capacity is C = 64 L <=
 * kDsaMaximumCapacity. A physical page outside [0,P) is treated as unmapped: nothing is written to
 * it, selection scores its slots below every mapped slot, and attention skips them (the caller maps
 * every page holding a slot some query sees).
 *
 * The view owns no frontier: which slots hold committed tokens and which pages a lane maps are the
 * caller's state. Planes and the block tables are pairwise disjoint.
 */
struct DsaPagedState {
    Tensor k_codes;
    Tensor v_codes;
    Tensor k_scales;
    Tensor v_scales;
    Tensor index_codes;
    Tensor index_scales;
    Tensor block_tables;
};

/**
 * The paged-pool plane specs of one DSA layer, in DsaPagedState order: k_codes, v_codes, k_scales,
 * v_scales, index_codes, index_scales. Building a PageMajor PagedKVPool from them (as the planes of
 * one layer, possibly among other layers' planes) yields planes the DSA Ops accept.
 */
[[nodiscard]] std::vector<PagedKVPlaneSpec> dsa_paged_plane_specs();

/*
 * Lane-batched calls. B rows of W columns each are packed column-major by row: column j of row b
 * is packed index t = b*W + j. lanes is device I32 [B]: row b reads and writes the state of
 * block-table row lanes[b]. slots is device I32 [W,B]: the logical slot of each column in its
 * lane, or -1 for a padding column. A row whose lane lies outside [0, rows) behaves as if every
 * one of its slots were -1. Every row is independent: the result of each column depends only on
 * its own inputs and its lane's state, so a batched call equals one call per row.
 *
 * The FP8 rule. A group x of 128 values is stored as
 *
 *   ratio = FP32(max_i |x[i]|) / 448                  (an FP32 quotient)
 *   e     = max(ceil(log2(ratio)), -127), the logarithm taken exactly; e = 0 for an all-zero group
 *   scale byte = e + 127;  code[i] = E4M3FN_RNE_SATFINITE(x[i] / 2^e)
 *
 * the model's power-of-two rule with the clamp that keeps 2^e inside UE8M0 (it changes only groups
 * whose maximum is below 2^-127 * 448). Finite BF16 inputs give scale bytes in [0, 247]. The codes
 * and bytes are an exact codec of the represented inputs.
 */

/**
 * Op: dsa_state_append
 *
 * For every column t (row b, lane r = lanes[b]) with slots[t] >= 0, writes slot s = slots[t] of
 * lane r:
 *
 *   kv         BF16 [512,W,B]: rows [0,256) are the key row and [256,512) the value row, each
 *              stored with the FP8 rule per 128-value group.
 *   index_key  BF16 [128,W,B]: the indexer's raw key projection k. Its normalized key
 *                  n = BF16_rn((k - mean(k)) / sqrt(var(k) + 1e-6) * key_norm_weight
 *                              + key_norm_bias)
 *              (biased variance; a semantic cast: the model rounds the FP32 LayerNorm to BF16) is
 *              stored with the FP8 rule as one 128-value group.
 *   slots      I32 [W,B], lanes I32 [B], on the device.
 *
 * key_norm_weight and key_norm_bias are the checkpoint's BF16 [128] k_norm weight and bias.
 * Implementation profile: the LayerNorm runs in FP32 with a two-pass mean and variance; its BF16
 * result may differ from the FP64 oracle's by one rounding step where the FP32 value lies within
 * FP32 error of a BF16 midpoint, and the codes are then those of the produced BF16 row.
 *
 * The caller promises that the written (lane, slot) pairs are unique; a slot outside [0,C) or in an
 * unmapped page writes nothing. Every other slot is left unchanged and no frontier is advanced.
 * 1 <= W*B <= 65535; every tensor is contiguous and 16-byte aligned, and inputs and state are
 * pairwise disjoint. No workspace. Invalid arguments throw std::invalid_argument before any work is
 * queued. Asynchronous on stream and graph-capturable for fixed W, B and addresses.
 */
void dsa_state_append(const Tensor& kv, const Tensor& index_key, const Tensor& key_norm_weight,
                      const Tensor& key_norm_bias, const Tensor& slots, const Tensor& lanes,
                      DsaPagedState& state, cudaStream_t stream);

/**
 * Workspace bytes of dsa_index_select for `queries` = W*B packed query columns whose visible
 * prefixes are at most max_visible_tokens long. Zero when no query can see more than kDsaTopK
 * tokens.
 */
[[nodiscard]] std::size_t dsa_index_select_workspace_bytes(std::int32_t queries,
                                                           std::int32_t max_visible_tokens);

/**
 * Op: dsa_index_select
 *
 * Query column t (row b, lane r = lanes[b]) occupies slot s = slots[t] of lane r and sees the
 * causal prefix of that lane's logical slots [0,s], n = s + 1 tokens, all already appended. With
 * index_query BF16 [128,4,W,B] (q[:,h,t], the indexer query projection), index_input BF16
 * [3072,W,B] (x[:,t], the indexer input) and head_weight BF16 [4,3072] (the checkpoint's
 * weights_proj rows, row-major), and for each slot p of the prefix its stored key code row kc[p]
 * and scale exponent ek[p] (DsaPagedState):
 *
 *   w[h]      = BF16_rn(sum_k head_weight[h,k] * x[k,t])        (the model's BF16 projection)
 *   qc[:,h]   = the FP8 rule's codes of q[:,h,t], exponent eq[h] (one group per head)
 *   score[p]  = sum_{h<4} w[h] * 2^eq[h] * ReLU(dot(qc[:,h], kc[p])) * 2^ek[p] / sqrt(512)
 *
 * (1/sqrt(512) is the model's 1/sqrt(128) * 1/sqrt(4); ReLU applies per head before the weighting,
 * and commutes with the nonnegative scales.) If n <= 2048 every visible slot is selected.
 * Otherwise the 2048 highest-scoring slots win, an exact score tie going to the lower slot.
 * selected_ids[:, t] (I32 [2048,W,B]) lists the selected slots in ascending order; the remaining
 * entries are -1 and selected_count[t] (I32 [W,B]) is the number of listed slots.
 *
 * Implementation profile: w accumulates its products in FP32 and rounds once to BF16 as the
 * model's projection does; the code dots are FP32 sums of exact E4M3 products; the head factors
 * w[h] * 2^eq[h] / sqrt(512) and the key scale are applied in FP32. Slots are ranked by that FP32
 * score, so slots whose FP64 scores lie within FP32 error of the 2048th may trade places. The
 * scores of long rows of many columns (prefill) are computed on tensor cores first and in scalar
 * FP32 again wherever their error could change the selection, so a query's selection does not
 * depend on the other columns of the call, nor on their number.
 *
 * Only the columns of ranking queries (n > 2048) are read from index_query and index_input, and
 * head_weight only when one exists: a caller whose call cannot rank (max_visible_tokens <= 2048)
 * may pass them unwritten.
 *
 * A padding column (slot -1) has count zero. max_visible_tokens, a host bound in [1,C], bounds
 * every query's prefix (s < max_visible_tokens); it sizes the launch, not the visibility. A slot
 * outside [0,max_visible_tokens) yields an empty column instead of an out-of-bounds read. workspace
 * must hold dsa_index_select_workspace_bytes(W*B, max_visible_tokens) and its allocations are
 * released on return. 1 <= W*B <= 65535. Every tensor is contiguous and 16-byte aligned; inputs,
 * state and outputs are pairwise disjoint and state is not mutated. Invalid arguments throw
 * std::invalid_argument before any work is queued. Asynchronous on stream and graph-capturable for
 * fixed W, B, max_visible_tokens and addresses.
 */
void dsa_index_select(const Tensor& index_query, const Tensor& index_input,
                      const Tensor& head_weight, const DsaPagedState& state, const Tensor& slots,
                      const Tensor& lanes, std::int32_t max_visible_tokens, Tensor& selected_ids,
                      Tensor& selected_count, WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Workspace bytes of dsa_selected_attention for `queries` = W*B packed query columns and S
 * selected-id slots per query.
 */
[[nodiscard]] std::size_t dsa_selected_attention_workspace_bytes(std::int32_t queries,
                                                                 std::int32_t selected_slots);

/**
 * Op: dsa_selected_attention
 *
 * For query column t (row b, lane r = lanes[b]) and query head h, with the selected logical slots
 * J = selected_ids[0 .. selected_count[t]-1, t] of lane r and K, V their stored rows decoded
 * exactly (code times 2^(byte - 127)):
 *
 *   logit[j]     = dot(q[:, h, t], K[:, j]) / 16                    (1/sqrt(256))
 *   out[:, h, t] = sum_{j in J} softmax(logit)[j] * V[:, j]
 *
 * q and out are BF16 [256,16,W,B]; selected_ids is I32 [S,W,B] with 1 <= S <= kDsaTopK,
 * selected_count I32 [W,B]. The caller promises that each listed prefix holds distinct slots; a
 * listed slot outside [0,C) or in an unmapped page is skipped rather than read. A count of zero, a
 * count outside [0,S], or a row whose lane is out of range produces an exact-zero output column.
 *
 * Implementation profile: the shared selected-attention kernel of qsa_selected_attention (logits
 * from BF16 tensor-core MMA over the K rows decoded to BF16, FP32 softmax, the value sum over V
 * rows decoded to BF16 with each weight entering as two BF16 values, one BF16 output rounding;
 * short query batches split the listed slots across CTAs and merge FP32 partial states, with a
 * split count that depends only on W*B and S). A stored value decodes exactly to BF16 unless it is
 * below 2^-133, the smallest BF16 subnormal, which only codes under the clamped scale 2^-127 reach.
 *
 * workspace must hold dsa_selected_attention_workspace_bytes(W*B, S); its allocations are released
 * on return. 1 <= W*B <= 65535. Every tensor is contiguous and 16-byte aligned; inputs, state and
 * out are pairwise disjoint and state is not mutated. Invalid arguments throw std::invalid_argument
 * before any work is queued. Asynchronous on stream and graph-capturable for fixed W, B, S and
 * addresses.
 */
void dsa_selected_attention(const Tensor& q, const Tensor& selected_ids,
                            const Tensor& selected_count, const Tensor& lanes,
                            const DsaPagedState& state, Tensor& out, WorkspaceArena& workspace,
                            cudaStream_t stream);

} // namespace ninfer::ops
