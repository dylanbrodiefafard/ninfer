#pragma once

#include "ninfer/ops/moe_expert_record.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::targets::qwen3_8_flash_next {
inline constexpr std::size_t kHelperUploadStagingBytes = std::size_t{16} << 20;

enum class ExpertPlacementTier : std::uint8_t { Primary, Helper, Tail };

// The order in which the R9700 bank admits the complement of P: by count / record_bytes, or with
// every NVFP4 record ahead of every F3 record (plan_expert_helper).
enum class ExpertBankOrder : std::uint8_t { Ratio, Nvfp4First };

struct ExpertHelperPlacement {
    // Layer-major U32[48,16] bitsets, bit e%32 of word e/32: primary_mask marks P and
    // local_eligibility marks P union T, that is everything outside H, and admission_mask marks the
    // records the 5090 cache may admit: the F3 records of T. P is never admitted (it is pinned) and
    // NVFP4 records of T are only read through mapped host memory, because flex slots are F3-only.
    // mirror_mask marks the F3 records of H, the records the 5090's flex slots may hold as mirrors
    // of the helper's copy (NVFP4 records of H cannot be mirrored, for the same reason).
    std::vector<std::uint32_t> primary_mask, local_eligibility, admission_mask, mirror_mask;
    // [48*512]: the fixed slot of each P record in its codec's pool (P records of one codec take
    // slots 0, 1, ... in ascending layer-major order), -1 for every other record.
    std::vector<std::int32_t> primary_slot;
    std::int32_t admission_count = 0; // set bits of admission_mask
    std::int32_t mirror_count    = 0; // set bits of mirror_mask
    std::array<std::int32_t, 2> primary_counts{}, tail_counts{};
    std::array<std::size_t, 2> primary_bytes{}, tail_bytes{};
    std::uint64_t primary_routes = 0, tail_routes = 0;
    std::array<std::int32_t, 2> helper_counts{}, remaining_counts{};
    std::array<std::size_t, 2> helper_bytes{};
    std::array<std::size_t, 48> layer_bytes{};
    std::array<std::array<std::int32_t, 2>, 48> layer_counts{};
    std::size_t budget_bytes    = 0;
    std::uint64_t helper_routes = 0, total_routes = 0;
    bool full_coverage         = false;                  // T is empty: P and H hold every record
    ExpertBankOrder bank_order = ExpertBankOrder::Ratio; // the order H was admitted in
    [[nodiscard]] ExpertPlacementTier tier(std::size_t index) const;
    [[nodiscard]] bool helper_owns(std::size_t index) const;
    // Checks the invariant every consumer of the tiers rests on, for the codec map the placement
    // was planned from: P, H and T are disjoint and cover all 24,576 records (P inside the 5090's
    // local set), primary_slot names each P record's slot of its codec exactly once and no other
    // record's, the admission mask is exactly the F3 records of T, and the per-tier counts match.
    // Throws std::logic_error naming the first violation.
    void validate(std::span<const ops::MoeExpertCodec> codecs) const;
};

// Exact three-tier static placement from fixed (never flex) capacity. Counts and codecs are
// [48,512]. P: each codec's global hottest `fixed` pairs, including zeros, ties by lower
// layer-major index. H: the complement of P, whole if it fits the budget, otherwise admitted in
// bank order, skipping records that do not fit. The bank order puts every NVFP4 record of the
// complement ahead of every F3 record, each codec by decreasing count/record_bytes (ties lower
// index), as long as the F3 records it leaves outside H number at most flex_f3_slots, the 5090's
// F3 flex slots; otherwise it is decreasing count/record_bytes over both codecs. An NVFP4 record
// of T is read from mapped host memory on every lookup, an F3 record of T is cached by the flex
// slots. T: every other record; the F3 records of T form the admission mask and those of H the
// mirror mask. Ratios use widened integer products.
// free_bytes is the helper's free VRAM before non-record allocations; reserve_bytes covers those
// allocations and headroom. Invalid shapes, codecs or capacities throw.
[[nodiscard]] ExpertHelperPlacement
plan_expert_helper(std::span<const ops::MoeExpertCodec> codecs,
                   std::span<const std::uint64_t> counts, std::array<std::int32_t, 2> fixed,
                   std::size_t free_bytes, std::size_t reserve_bytes, std::size_t flex_f3_slots);

// Position-sensitive modular U64 checksum of an exact immutable record span, matching the raw
// HIP checksum kernel. Host loads use memcpy, not potentially unaligned typed dereferences.
[[nodiscard]] std::uint64_t expert_record_checksum(std::span<const std::byte> bytes);
} // namespace ninfer::targets::qwen3_8_flash_next
