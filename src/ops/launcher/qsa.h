#pragma once

#include "ninfer/ops/qsa.h"
#include "ops/launcher/sparse_attention.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

// The launchers trust the wrapper's validation (shapes, dtypes, 16-byte alignment, disjointness,
// 1 <= width <= 65535). Device pointers address the planes documented in ninfer/ops/qsa.h.

// Raw device planes of a QsaPagedState. Scale planes are null for BF16 state. physical_pages is at
// most kQsaMaximumPages, so physical K/V row indices fit in 32 bits.
struct QsaStatePlanes {
    void* k                          = nullptr;
    void* v                          = nullptr;
    std::uint8_t* k_scales           = nullptr;
    std::uint8_t* v_scales           = nullptr;
    std::uint16_t* index_keys        = nullptr;
    std::int32_t* positions          = nullptr;
    float* block_keys                = nullptr;
    const std::int32_t* block_tables = nullptr; // I32 [logical_pages, table_rows]
    std::int32_t logical_pages       = 0;       // a lane's capacity is 64 * logical_pages
    std::int32_t table_rows          = 0;
    std::int32_t physical_pages      = 0;
};

// The packed [W, B] column layout of a lane-batched call: column t belongs to row t / width,
// whose block-table row is lanes[row]; slots[t] is its logical slot (-1 for padding).
struct QsaColumns {
    const std::int32_t* slots = nullptr;
    const std::int32_t* lanes = nullptr;
    std::int32_t width        = 0;
    std::int32_t rows         = 0;
};

void qsa_state_append_launch(QsaKvFormat format, const std::uint16_t* k, const std::uint16_t* v,
                             const std::uint16_t* index_keys, const std::int32_t* positions,
                             const QsaColumns& columns, const std::uint16_t* key_norm_weight,
                             const QsaStatePlanes& state, cudaStream_t stream);

// --- qsa_index_select --------------------------------------------------------------------------

// Upper bound of the FP32 block-score rows held at once; the queries are scored in chunks of at
// most max(1, kQsaScoreBytes / (4 * blocks)) so the workspace stays independent of W at long
// context. A chunk is a run of whole rows or a column range of one row (see the launcher).
inline constexpr std::size_t kQsaScoreBytes = std::size_t{32} << 20;

[[nodiscard]] constexpr std::int32_t qsa_score_chunk_queries(std::int32_t width,
                                                             std::int32_t blocks) {
    const auto rows = static_cast<std::int64_t>(kQsaScoreBytes / (sizeof(float) * blocks));
    return static_cast<std::int32_t>(std::clamp<std::int64_t>(rows, 1, width));
}

// Workspace of one selection, outermost dimension first: query FP32 [W*B][4][128] (normalized,
// rotated index queries) and scores FP32 [chunk][blocks] (unscaled ReLU sums of one query chunk).
// blocks is floor(max_visible_tokens / 4) > budget; with blocks <= budget every pointer is null.
struct QsaSelectWorkspace {
    float* query  = nullptr;
    float* scores = nullptr;
};

void qsa_index_select_launch(const std::uint16_t* index_query, const QsaStatePlanes& state,
                             const QsaColumns& columns, const std::uint16_t* query_norm_weight,
                             std::int32_t budget_blocks, std::int32_t max_visible_tokens,
                             std::int32_t* selected_ids, std::int32_t* selected_count,
                             const QsaSelectWorkspace& workspace, cudaStream_t stream);

// --- qsa_selected_attention --------------------------------------------------------------------

// width is the packed column count W*B; geometry is kFlashNextQsa or kQwen4Qsa.
void qsa_selected_attention_launch(const QsaGeometry& geometry, const std::uint16_t* q,
                                   const std::int32_t* selected_ids,
                                   const std::int32_t* selected_count, const QsaColumns& columns,
                                   QsaKvFormat format, const QsaStatePlanes& state,
                                   std::int32_t selected_slots, std::uint16_t* out,
                                   const SparseAttentionWorkspace& workspace, cudaStream_t stream);

} // namespace ninfer::ops::detail
