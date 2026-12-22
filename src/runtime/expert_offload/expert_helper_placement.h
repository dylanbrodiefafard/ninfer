#pragma once

#include "ninfer/ops/moe_expert_record.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::runtime::expert_offload {
// Helper is the hot or only helper's bank; ColdHelper is the second helper's bank, which exists
// only in a two-helper placement (plan_expert_helper_pair).
enum class ExpertPlacementTier : std::uint8_t { Primary, Helper, ColdHelper, Tail };

// A helper bank's capacity inputs: free_bytes is the helper's free VRAM before its non-record
// allocations, reserve_bytes covers those allocations and headroom.
struct ExpertBankBudget {
    std::size_t free_bytes    = 0;
    std::size_t reserve_bytes = 0;
};

// A mixed IQ helper frees its provisional graphs and captures the final ones after placement has
// spent the measured free VRAM. The final graphs request no more memory, but the driver may still
// hold freed pages when the bank is allocated, so the reserve of such a helper includes this many
// bytes for that difference.
inline constexpr std::size_t kGraphRebuildReserveBytes = std::size_t{16} << 20;

// Whether the bank still fits after the rebuild. `free_before` and `free_after` are the free VRAM
// with the provisional and the final graphs; `pending_bytes` is the part of the reserve not yet
// allocated, which includes kGraphRebuildReserveBytes. A shortfall may use only that allowance.
[[nodiscard]] constexpr bool graph_rebuild_fits(std::size_t free_before, std::size_t free_after,
                                                std::size_t pending_bytes, std::size_t bank_bytes) {
    const std::size_t shortfall = free_before > free_after ? free_before - free_after : 0;
    if (shortfall > kGraphRebuildReserveBytes || pending_bytes < kGraphRebuildReserveBytes) {
        return false;
    }
    const std::size_t remaining = pending_bytes - shortfall;
    return remaining <= free_after && bank_bytes <= free_after - remaining;
}

// The cold helper's bank in a two-helper placement: every record of the complement of P that the
// hot bank leaves out. Per-layer figures follow the hot bank's layer_bytes/layer_counts.
struct ExpertColdBank {
    std::vector<std::uint32_t> mask; // layer-major U32[48,16], bit e%32 of word e/32
    std::array<std::int32_t, 2> counts{};
    std::array<std::size_t, 2> bytes{};
    std::array<std::size_t, 48> layer_bytes{};
    std::array<std::array<std::int32_t, 2>, 48> layer_counts{};
    std::size_t budget_bytes = 0;
    std::uint64_t routes     = 0;
};

// Two helpers would leave the cold helper no record: the complement of P fits the hot bank. The
// second card would only add SKIP traffic, so startup refuses. Carries the figures the startup
// message reports.
class ExpertColdBankEmpty : public std::invalid_argument {
public:
    ExpertColdBankEmpty(std::size_t primary_bytes, std::size_t complement_bytes,
                        std::size_t hot_budget_bytes, std::size_t total_bytes);

    // P must hold fewer bytes than this for the cold helper to receive a record; 0 when the hot
    // budget alone covers every record, so that no P does.
    [[nodiscard]] std::size_t primary_bound_bytes() const noexcept { return primary_bound_bytes_; }

private:
    std::size_t primary_bound_bytes_;
};

// The order in which the R9700 bank admits the complement of P: by count / record_bytes, or with
// every NVFP4 record ahead of every F3 record (plan_expert_helper).
enum class ExpertBankOrder : std::uint8_t { Ratio, Nvfp4First };

struct ExpertHelperPlacement {
    // Layer-major U32[48,16] bitsets, bit e%32 of word e/32: primary_mask marks P and
    // local_eligibility marks P union T, that is everything outside the helper banks, and
    // admission_mask marks the records the 5090 cache may admit: the F3 records of T. P is never
    // admitted (it is pinned) and NVFP4 records of T are only read through mapped host memory,
    // because flex slots are F3-only. mirror_mask marks the F3 records of the helper banks, the
    // records the 5090's flex slots may hold as mirrors of a helper's copy (NVFP4 records of a bank
    // cannot be mirrored, for the same reason). H, and every helper_* and layer_* field, is the hot
    // or only helper's bank.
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
    bool full_coverage         = false;                  // T is empty: P and the banks hold all
    ExpertBankOrder bank_order = ExpertBankOrder::Ratio; // the order H was admitted in
    // The second helper's bank; absent in a one-helper placement. remaining_counts excludes it.
    std::optional<ExpertColdBank> cold;
    [[nodiscard]] ExpertPlacementTier tier(std::size_t index) const;
    [[nodiscard]] bool helper_owns(std::size_t index) const;
    // Checks the invariant every consumer of the tiers rests on, for the codec map the placement
    // was planned from: P, H, the cold bank and T are disjoint and cover all 24,576 records (P
    // inside the 5090's local set, the cold bank outside it), primary_slot names each P record's
    // slot of its codec exactly once and no other record's, the admission mask is exactly the F3
    // records of T, the mirror mask exactly the F3 records of the banks, and the per-tier counts
    // match.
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

// Two-helper placement. P and the hot bank are exactly plan_expert_helper's P and H for the hot
// budget (its bank order rule unchanged, with the records it leaves outside counted against
// flex_f3_slots), so the hot helper holds the bank one helper would hold at the same P. The cold
// bank takes every record that leaves, so T is empty. The order rule's flex test therefore no
// longer measures an F3 tail here; keeping it is deliberate, since it makes the hot bank the
// one-helper bank record for record. Throws ExpertColdBankEmpty when the
// complement of P fits the hot bank, std::invalid_argument when the leftover exceeds the cold
// budget, and plan_expert_helper's errors for invalid inputs.
[[nodiscard]] ExpertHelperPlacement
plan_expert_helper_pair(std::span<const ops::MoeExpertCodec> codecs,
                        std::span<const std::uint64_t> counts, std::array<std::int32_t, 2> fixed,
                        ExpertBankBudget hot, ExpertBankBudget cold, std::size_t flex_f3_slots);

// Position-sensitive modular U64 checksum of an exact immutable record span, matching the raw
// HIP checksum kernel. Host loads use memcpy, not potentially unaligned typed dereferences. The
// span's U64 word w is mixed at position first_word + w, and the checksum is a wrapping sum over
// words, so the checksums of a record's consecutive parts, each at its first word, add up to the
// record's (first_word 0).
[[nodiscard]] std::uint64_t expert_record_checksum(std::span<const std::byte> bytes,
                                                   std::size_t first_word = 0);
} // namespace ninfer::runtime::expert_offload
