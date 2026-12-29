#pragma once

#include "ninfer/ops/dsa.h"
#include "ops/launcher/sparse_attention.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

// The launchers trust the wrapper's validation (shapes, dtypes, 16-byte alignment, disjointness,
// 1 <= width <= 65535). Device pointers address the planes documented in ninfer/ops/dsa.h.

// Raw device planes of a DsaPagedState. physical_pages is at most kDsaMaximumPages, so physical
// token rows page * 64 + slot fit in 32 bits.
struct DsaStatePlanes {
    std::uint8_t* k_codes            = nullptr;
    std::uint8_t* v_codes            = nullptr;
    std::uint8_t* k_scales           = nullptr;
    std::uint8_t* v_scales           = nullptr;
    std::uint8_t* index_codes        = nullptr;
    std::uint8_t* index_scales       = nullptr;
    const std::int32_t* block_tables = nullptr; // I32 [logical_pages, table_rows]
    std::int32_t logical_pages       = 0;       // a lane's capacity is 64 * logical_pages
    std::int32_t table_rows          = 0;
    std::int32_t physical_pages      = 0;
};

// The packed [W, B] column layout of a lane-batched call: column t belongs to row t / width,
// whose block-table row is lanes[row]; slots[t] is its logical slot (-1 for padding).
struct DsaColumns {
    const std::int32_t* slots = nullptr;
    const std::int32_t* lanes = nullptr;
    std::int32_t width        = 0;
    std::int32_t rows         = 0;
};

void dsa_state_append_launch(const std::uint16_t* kv, const std::uint16_t* index_key,
                             const std::uint16_t* key_norm_weight,
                             const std::uint16_t* key_norm_bias, const DsaColumns& columns,
                             const DsaStatePlanes& state, cudaStream_t stream);

// --- dsa_index_select --------------------------------------------------------------------------

// Upper bound of the FP32 token-score rows held at once; the queries are scored in chunks of at
// most max(1, kDsaScoreBytes / (4 * dsa_score_stride)) so the workspace stays independent of W
// at long context.
inline constexpr std::size_t kDsaScoreBytes = std::size_t{32} << 20;

// How far a score from tensor cores may lie from the scalar FP32 score of the same query and key,
// as a fraction of
//
//   sum_h |head[h]| * |query codes of h| * kDsaKeyNormBound * key scale,
//
// which bounds sum_h |head[h]| * sum_i |query code * key code| * key scale (Cauchy-Schwarz, with
// codes of at most 448). Any order of at most 128 additions of exact products at single precision,
// rounded or truncated, errs by at most 128 * 2^-23 = 2^-16 of that sum. The scalar dot and the two
// equal epilogues add less than 2^-19, so 2^-15 leaves almost a factor of two. That the tensor
// cores compute that precisely, subnormal codes included, is a property of the hardware that the
// PTX ISA does not fully specify; tests/ops/test_dsa_dot_error.cu measures it.
inline constexpr float kDsaDotErrorBound = 0x1p-15F;
inline constexpr float kDsaKeyNormBound  = 5069.0F; // above 448 * sqrt(128)

// Whether a call scores its rows on tensor cores and rescores near the cut-off, or in scalar FP32.
// Both select the same slots, so this only chooses the faster one. Measured on the RTX 5090 from
// 8,192 to 409,600 tokens: the tensor cores win at 128 and more columns for every prefix, and at 16
// and 48 columns from 32,768 tokens on, but not at 16,384.
[[nodiscard]] constexpr bool dsa_scores_on_tensor_cores(std::int32_t width,
                                                        std::int32_t max_visible_tokens) {
    return width >= 128 || (width >= 16 && max_visible_tokens >= 32768);
}

// Scores from one query's row to the next: whole 32-byte sectors, so eight consecutive tokens that
// start at a multiple of eight are one aligned store.
[[nodiscard]] __host__ __device__ constexpr std::int32_t
dsa_score_stride(std::int32_t max_visible_tokens) {
    return (max_visible_tokens + 7) / 8 * 8;
}

[[nodiscard]] constexpr std::int32_t dsa_score_chunk_queries(std::int32_t width,
                                                             std::int32_t max_visible_tokens) {
    const auto rows = static_cast<std::int64_t>(
        kDsaScoreBytes / (sizeof(float) * dsa_score_stride(max_visible_tokens)));
    return static_cast<std::int32_t>(std::clamp<std::int64_t>(rows, 1, width));
}

// Workspace of one selection, outermost dimension first: query FP32 [W*B][4][128] (the index query
// codes as exact floats; a call that scores on tensor cores stores the E4M3 codes themselves,
// [W*B][4][128] bytes, at its start and what bounds the scores' error behind them), head FP32
// [W*B][4] (the head factors w[h] * 2^eq[h] / sqrt(512)) and scores FP32 [chunk][dsa_score_stride]
// (the scores of one query chunk). The size does not depend on the route, which only the columns
// per row decide. Every pointer is null when max_visible_tokens <= kDsaTopK.
struct DsaSelectWorkspace {
    float* query  = nullptr;
    float* head   = nullptr;
    float* scores = nullptr;
};

void dsa_index_select_launch(const std::uint16_t* index_query, const std::uint16_t* index_input,
                             const std::uint16_t* head_weight, const DsaStatePlanes& state,
                             const DsaColumns& columns, std::int32_t max_visible_tokens,
                             std::int32_t* selected_ids, std::int32_t* selected_count,
                             const DsaSelectWorkspace& workspace, cudaStream_t stream);

// --- dsa_selected_attention --------------------------------------------------------------------

// The attention of one KV head: the split policy of sparse_attention_split_slots at kv_heads 1.
void dsa_selected_attention_launch(const std::uint16_t* q, const std::int32_t* selected_ids,
                                   const std::int32_t* selected_count, const DsaColumns& columns,
                                   const DsaStatePlanes& state, std::int32_t selected_slots,
                                   std::uint16_t* out, const SparseAttentionWorkspace& workspace,
                                   cudaStream_t stream);

} // namespace ninfer::ops::detail
