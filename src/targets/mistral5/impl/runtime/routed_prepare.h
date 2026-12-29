#pragma once

#include "targets/mistral5/impl/runtime/expert_placement_planner.h"

#include "ninfer/types.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

struct RoutedPrepareChoice {
    RoutedPrepare mode;
    std::string_view reason;
};

// Use finalized homes only: host-backed mirror sources are not tail records.
[[nodiscard]] inline RoutedPrepareChoice
choose_routed_prepare(std::optional<RoutedPrepare> requested, std::size_t helpers,
                      std::span<const mistral5::ExpertHome> homes, MtpExecution mtp) {
    if (!requested) { return {RoutedPrepare::Host, "qualification default"}; }
    if (*requested == RoutedPrepare::Host) { return {RoutedPrepare::Host, "explicit selection"}; }
    const std::string_view unavailable = [&]() -> std::string_view {
        using mistral5::ExpertHome;
        if (helpers == 0) { return "no expert-helper backend"; }
        if (homes.size() != kRoutedRecords) { return "incomplete finalized placement"; }
        const auto trunk = homes.first(kTrunkRecords);
        if (std::ranges::find(trunk, ExpertHome::Host) != trunk.end()) {
            return "finalized placement has host-home records";
        }
        if (mtp == MtpExecution::Enabled &&
            std::ranges::any_of(homes.subspan(kTrunkRecords),
                                [](ExpertHome home) { return home != ExpertHome::Primary; })) {
            return "enabled MTP experts are not all primary-resident";
        }
        return {};
    }();
    if (!unavailable.empty()) {
        throw std::invalid_argument("--routed-prepare published: " + std::string(unavailable));
    }
    return {RoutedPrepare::Published, "finalized placement has no host tail"};
}

// One count per distinct expert and layer/step, including zero-weight routes and padding.
struct ExpertCacheUses {
    std::uint64_t homes         = 0;
    std::uint64_t tail_copies   = 0;
    std::uint64_t demand_copies = 0;
    std::uint64_t mapped_reads  = 0;
    std::uint64_t mirrors       = 0;
    std::array<std::uint64_t, kMaxExpertHelpers> helpers{};

    bool operator==(const ExpertCacheUses&) const = default;
};

// Fixed-home experts are classified against the executed generation, including resting mirrors.
// A set bit in a helper's residency mask selects its bank rather than the primary mirror.
inline void count_fixed_home(ExpertCacheUses& uses, std::size_t record, mistral5::ExpertHome home,
                             std::span<const std::uint32_t> mask) {
    if (const auto helper = helper_of(home)) {
        if ((mask[record / 32] & (std::uint32_t{1} << (record % 32))) != 0) {
            ++uses.helpers[*helper];
        } else {
            ++uses.mirrors;
        }
    } else {
        ++uses.homes;
    }
}

// A failed round makes no contribution to saved placement advice or history.
// Host preparation adds each histogram as it is used; published preparation validates the entire
// retained slab, then reduces each trunk layer and each actual MTP invocation separately.
class RoundExpertCounts {
public:
    static constexpr std::size_t kExperts = Geometry::moe.experts;
    static constexpr std::size_t kTopK    = Geometry::moe.top_k;

    RoundExpertCounts() {
        pending_.reserve(kTopK * (std::size_t{Geometry::moe_blocks} * kMaxRoundColumns +
                                  std::size_t{kMaxDrafts} * kMaxLanes));
    }

    void add(std::size_t record, std::uint32_t occurrences) {
        static_assert(kRoutedRecords <= UINT32_MAX);
        pending_.push_back({static_cast<std::uint32_t>(record), occurrences});
    }

    // Classify each distinct record against the still-live generation. No token publication
    // count is used: all these routes executed even if the caller discards every output token.
    template <class Classify>
    void collect_published(std::int32_t columns, std::span<const std::int32_t> trunk,
                           std::int32_t draft_columns, std::span<const std::int32_t> drafts,
                           Classify&& classify) {
        if (columns < 1 || columns > kMaxRoundColumns ||
            trunk.size() != Geometry::moe_blocks * kTopK * static_cast<std::size_t>(columns) ||
            draft_columns < 0 || draft_columns > kMaxLanes ||
            (draft_columns == 0) != drafts.empty()) {
            throw std::invalid_argument("mistral5 published routes: invalid round geometry");
        }
        const auto trunk_stride = kTopK * static_cast<std::size_t>(columns);
        const auto draft_stride = kTopK * static_cast<std::size_t>(draft_columns);
        if (!drafts.empty() && (drafts.size() % draft_stride != 0 ||
                                drafts.size() / draft_stride >
                                    static_cast<std::size_t>(round_draft_limit(draft_columns)))) {
            throw std::invalid_argument("mistral5 published routes: invalid draft geometry");
        }
        const auto valid = [](std::int32_t id) {
            return id >= 0 && static_cast<std::size_t>(id) < kExperts;
        };
        if (!std::ranges::all_of(trunk, valid) || !std::ranges::all_of(drafts, valid)) {
            throw std::invalid_argument("mistral5 published routes: expert ID out of range");
        }
        std::array<std::uint32_t, kExperts> histogram{};
        std::array<std::size_t, kExperts> touched;
        const auto count = [&](std::size_t base, std::span<const std::int32_t> ids) {
            std::size_t unique = 0;
            for (const auto id : ids) {
                const auto expert = static_cast<std::size_t>(id);
                if (histogram[expert]++ == 0) { touched[unique++] = expert; }
            }
            for (const auto expert : std::span(touched).first(unique)) {
                const auto record = base + expert;
                classify(record, pending_uses_);
                add(record, histogram[expert]);
                histogram[expert] = 0;
            }
        };
        for (std::size_t layer = 0; layer < Geometry::moe_blocks; ++layer) {
            count(layer * kExperts, trunk.subspan(layer * trunk_stride, trunk_stride));
        }
        for (std::size_t first = 0; first < drafts.size(); first += draft_stride) {
            count(kTrunkRecords, drafts.subspan(first, draft_stride));
        }
    }

    // Price the accounting with the round, but retain its delta until settlement succeeds.
    // Discard can undo an applied delta without copying the cumulative counters.
    void apply() noexcept {
        if (applied_) { return; }
        adjust<true>();
        applied_ = true;
    }

    void commit() noexcept { clear(); }

    void discard() noexcept {
        if (applied_) { adjust<false>(); }
        clear();
    }

    [[nodiscard]] ExpertCacheUses& pending_uses() noexcept { return pending_uses_; }

    [[nodiscard]] ExpertCacheUses uses() const noexcept { return uses_; }

    [[nodiscard]] std::span<const std::uint64_t> trunk() const noexcept { return trunk_; }

    [[nodiscard]] std::span<const std::uint64_t> draft_routes() const noexcept {
        return draft_routes_;
    }

    [[nodiscard]] std::span<const std::uint64_t> draft_uses() const noexcept { return draft_uses_; }

private:
    template <bool Apply>
    void adjust() noexcept {
        const auto update = [](std::uint64_t& total, std::uint64_t delta) {
            if constexpr (Apply) {
                total += delta;
            } else {
                total -= delta;
            }
        };
        for (const auto& [record, count] : pending_) {
            if (record < kTrunkRecords) {
                update(trunk_[record], count);
            } else {
                const auto expert = record - kTrunkRecords;
                update(draft_routes_[expert], count);
                update(draft_uses_[expert], 1);
            }
        }
        update(uses_.homes, pending_uses_.homes);
        update(uses_.tail_copies, pending_uses_.tail_copies);
        update(uses_.demand_copies, pending_uses_.demand_copies);
        update(uses_.mapped_reads, pending_uses_.mapped_reads);
        update(uses_.mirrors, pending_uses_.mirrors);
        for (std::size_t h = 0; h < kMaxExpertHelpers; ++h) {
            update(uses_.helpers[h], pending_uses_.helpers[h]);
        }
    }

    void clear() noexcept {
        pending_.clear();
        pending_uses_ = {};
        applied_      = false;
    }

    struct Lookup {
        std::uint32_t record;
        std::uint32_t count;
    };

    std::vector<Lookup> pending_;
    ExpertCacheUses pending_uses_;
    ExpertCacheUses uses_;
    bool applied_ = false;
    std::array<std::uint64_t, kTrunkRecords> trunk_{};
    std::array<std::uint64_t, kExperts> draft_routes_{};
    std::array<std::uint64_t, kExperts> draft_uses_{};
};

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
