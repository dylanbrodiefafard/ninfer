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
    std::uint8_t* kv_codes           = nullptr; // mapped pinned host memory
    std::uint8_t* kv_scales          = nullptr;
    std::uint8_t* index_codes        = nullptr;
    std::uint8_t* index_scales       = nullptr;
    const std::int32_t* block_tables = nullptr; // I32 [logical_pages, table_rows]
    std::int32_t logical_pages       = 0;       // a lane's capacity is 64 * logical_pages
    std::int32_t table_rows          = 0;
    std::int32_t physical_pages      = 0;
};

// Raw device planes of a DsaRows. rows_per_lane * lanes fits in 32 bits.
struct DsaRowPlanes {
    std::uint8_t* codes        = nullptr;
    std::uint8_t* scales       = nullptr;
    std::uint16_t* map         = nullptr; // null for a one-lane window: row = slot
    std::int32_t rows_per_lane = 0;
    std::int32_t lanes         = 0;
    std::int32_t capacity      = 0; // logical slots of one lane
};

// Raw device planes of a DsaRowCache.
struct DsaRowCachePlanes {
    DsaRowPlanes rows;
    std::int32_t* owners = nullptr;
    std::int32_t* stamps = nullptr;
    std::int32_t* clocks = nullptr;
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
                             const DsaStatePlanes& state, const DsaRowCachePlanes& cache,
                             cudaStream_t stream);

// --- dsa_index_select --------------------------------------------------------------------------

// Upper bound of the FP32 token-score rows held at once; the queries are scored in chunks of at
// most max(1, kDsaScoreBytes / (4 * max_visible_tokens)) so the workspace stays independent of W
// at long context.
inline constexpr std::size_t kDsaScoreBytes = std::size_t{32} << 20;

[[nodiscard]] constexpr std::int32_t dsa_score_chunk_queries(std::int32_t width,
                                                             std::int32_t max_visible_tokens) {
    const auto rows =
        static_cast<std::int64_t>(kDsaScoreBytes / (sizeof(float) * max_visible_tokens));
    return static_cast<std::int32_t>(std::clamp<std::int64_t>(rows, 1, width));
}

// Workspace of one selection, outermost dimension first: query U8 [W*B][4][128] (the index query's
// E4M3 codes), head FP32 [W*B][4] (the head factors w[h] * 2^eq[h] / sqrt(512)) and
// scores FP32 [chunk][max_visible_tokens] (the scores of one query chunk). Every pointer is null
// when max_visible_tokens <= kDsaTopK.
struct DsaSelectWorkspace {
    std::uint8_t* query = nullptr;
    float* head         = nullptr;
    float* scores       = nullptr;
};

void dsa_index_select_launch(const std::uint16_t* index_query, const std::uint16_t* index_input,
                             const std::uint16_t* head_weight, const DsaStatePlanes& state,
                             const DsaColumns& columns, std::int32_t max_visible_tokens,
                             std::int32_t* selected_ids, std::int32_t* selected_count,
                             const DsaSelectWorkspace& workspace, cudaStream_t stream);

// --- dsa_row_fetch -----------------------------------------------------------------------------

// One absent row: its physical token row in the state and its row in the lane's cache.
struct DsaRowMove {
    std::int32_t source      = 0;
    std::int32_t destination = 0;
};

// Workspace of one fetch: row b's moves [b * selected_slots * width, + counts[b]).
struct DsaRowFetchWorkspace {
    DsaRowMove* moves    = nullptr;
    std::int32_t* counts = nullptr;
};

void dsa_row_fetch_launch(const std::int32_t* selected_ids, const std::int32_t* selected_count,
                          std::int32_t selected_slots, const DsaColumns& columns,
                          const DsaStatePlanes& state, const DsaRowCachePlanes& cache,
                          const DsaRowFetchWorkspace& workspace, cudaStream_t stream);

// --- dsa_selected_attention --------------------------------------------------------------------

// The attention of one KV head: the split policy of sparse_attention_split_slots at kv_heads 1.
void dsa_selected_attention_launch(const std::uint16_t* q, const std::int32_t* selected_ids,
                                   const std::int32_t* selected_count, const DsaColumns& columns,
                                   const DsaRowPlanes& rows, std::int32_t selected_slots,
                                   std::uint16_t* out, const SparseAttentionWorkspace& workspace,
                                   cudaStream_t stream);

} // namespace ninfer::ops::detail
