#pragma once

// Host-visible launch policy of the selected-slot attention kernel that qsa_selected_attention
// and dsa_selected_attention share (src/ops/kernel/sparse_selected_attention.cuh).

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {

// Selected ranks one attention CTA processes per tile (16 per warp), and the fewest ranks a split
// is given.
inline constexpr std::int32_t kSparseAttentionKeyTile       = 64;
inline constexpr std::int32_t kSparseAttentionMinSplitSlots = 128;
// CTAs a launch aims for: two per SM of the 170-SM RTX 5090. Queries are split across CTAs only
// while W * kv_heads falls short of it.
inline constexpr std::int32_t kSparseAttentionTargetCtas = 340;
// The most selected-id slots per query either family lists; it bounds the split count by
// sparse_attention_max_splits.
inline constexpr std::int32_t kSparseAttentionMaxSelectedSlots = 8195;

// Selected-slot ranks each CTA owns: a multiple of the key tile.
[[nodiscard]] constexpr std::int32_t sparse_attention_split_slots(std::int32_t kv_heads,
                                                                  std::int32_t width,
                                                                  std::int32_t selected_slots) {
    const std::int32_t wanted =
        (kSparseAttentionTargetCtas + kv_heads * width - 1) / (kv_heads * width);
    const std::int32_t most =
        (selected_slots + kSparseAttentionMinSplitSlots - 1) / kSparseAttentionMinSplitSlots;
    const std::int32_t splits = std::clamp(wanted, 1, most);
    const std::int32_t slots  = (selected_slots + splits - 1) / splits;
    return (slots + kSparseAttentionKeyTile - 1) / kSparseAttentionKeyTile *
           kSparseAttentionKeyTile;
}

[[nodiscard]] constexpr std::int32_t
sparse_attention_splits(std::int32_t kv_heads, std::int32_t width, std::int32_t selected_slots) {
    const std::int32_t slots = sparse_attention_split_slots(kv_heads, width, selected_slots);
    return (selected_slots + slots - 1) / slots;
}

// Workspace of a split launch (splits > 1), outermost dimension first: accumulators FP32
// [width][H][splits][256] (unnormalized weighted value sums) and stats FP32
// [width][H][splits][2], with H the query heads (running maximum of the base-2 logits
// dot / 16 * log2(e), softmax denominator). Null for one split.
struct SparseAttentionWorkspace {
    float* accumulators = nullptr;
    float* stats        = nullptr;
};

} // namespace ninfer::ops::detail
