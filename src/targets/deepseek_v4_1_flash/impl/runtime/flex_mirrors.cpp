#include "targets/deepseek_v4_1_flash/impl/runtime/flex_mirrors.h"

#include "targets/deepseek_v4_1_flash/impl/runtime/expert_placement.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/kv_page_inventory.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <ranges>
#include <stdexcept>

namespace ninfer::targets::deepseek_v4_1_flash {
namespace {

namespace eo                      = runtime::expert_offload;
constexpr auto kClasses           = kExpertClassPairs.size();
constexpr double kHalfLifeLookups = 1048576.0;
constexpr double kReplaceRatio    = 1.25;
constexpr double kReplaceMargin   = 16.0;

} // namespace

FlexMirrors::FlexMirrors(std::span<const FlexExtentRanges> extents,
                         std::span<const FlexMirrorRecord> records,
                         std::span<const std::uint64_t> prior)
    : records_(records.begin(), records.end()), slot_of_(records.size()), extents_(extents.size()),
      counts_(records.size()), scores_(records.size()) {
    if (prior.size() != records.size()) { throw std::invalid_argument("IQ flex: count shape"); }
    const double total = std::accumulate(prior.begin(), prior.end(), 0.0);
    if (total > 0) {
        for (std::size_t r = 0; r < records.size(); ++r) {
            scores_[r] = static_cast<double>(prior[r]) * kHalfLifeLookups / total;
        }
    }
    std::array<std::vector<std::size_t>, kClasses> ranked;
    std::array<std::size_t, kClasses> next{};
    for (std::size_t r = 0; r < records.size(); ++r) {
        if (records[r].bytes != 0) {
            ranked.at(eo::index_of(records[r].record_class)).push_back(r);
        }
    }
    for (auto& ids : ranked) {
        std::ranges::sort(ids, [&](std::size_t a, std::size_t b) {
            return prior[a] != prior[b] ? prior[a] > prior[b] : a < b;
        });
    }
    // Least reclaimable extents get first pick. Pack each extent's smallest spans first;
    // larger spans can fit classes that could not use them.
    for (std::size_t x = extents.size(); x-- > 0;) {
        auto ranges = extents[x];
        std::ranges::stable_sort(ranges, std::less<>{}, &DeviceSpan::bytes);
        Extent& extent    = extents_[x];
        extent.first_slot = slots_.size();
        for (const auto& range : ranges) {
            const auto padding = (0U - reinterpret_cast<std::uintptr_t>(range.data)) &
                                 (ops::kIqRecordAlignment - 1U);
            if (padding >= range.bytes) { continue; }
            auto* address = static_cast<std::byte*>(range.data) + padding;
            auto room     = range.bytes - padding;
            for (;;) {
                std::optional<std::size_t> best;
                for (std::size_t c = 0; c < kClasses; ++c) {
                    if (next[c] == ranked[c].size()) { continue; }
                    const auto r = ranked[c][next[c]];
                    if (records[r].bytes <= room && (!best || prior[r] > prior[*best] ||
                                                     (prior[r] == prior[*best] && r < *best))) {
                        best = r;
                    }
                }
                if (!best) { break; }
                const auto r       = *best;
                const auto& record = records[r];
                ++next[eo::index_of(record.record_class)];
                slot_of_[r] = slots_.size();
                slots_.push_back({address, record.record_class, r});
                address += record.bytes;
                room -= record.bytes;
            }
        }
        extent.end_slot = slots_.size();
    }
    published_ = slots_.size();
}

std::byte* FlexMirrors::address(std::size_t record) const {
    const auto slot = slot_of_.at(record);
    return slot ? slots_[*slot].address : nullptr;
}

void FlexMirrors::rebind_unmirrored(std::size_t record, FlexMirrorRecord replacement) {
    if (refill_ || slot_of_.at(record)) {
        throw std::logic_error("IQ flex: cannot change an active record's owner");
    }
    records_[record] = replacement;
    request_search();
}

void FlexMirrors::observe(std::span<const std::int64_t> counts) {
    if (counts.size() != counts_.size()) { throw std::invalid_argument("IQ flex: count shape"); }
    double lookups = 0;
    for (std::size_t r = 0; r < counts.size(); ++r) {
        if (counts[r] < counts_[r]) { throw std::logic_error("IQ flex: counts regressed"); }
        lookups += static_cast<double>(counts[r] - counts_[r]);
    }
    if (lookups == 0) { return; }
    const double decay = std::exp2(-lookups / kHalfLifeLookups);
    for (std::size_t r = 0; r < counts.size(); ++r) {
        scores_[r] = decay * scores_[r] + static_cast<double>(counts[r] - counts_[r]);
        counts_[r] = counts[r];
    }
    request_search();
}

void FlexMirrors::observe_scores(std::span<const double> scores) {
    if (scores.size() != scores_.size()) { throw std::invalid_argument("IQ flex: score shape"); }
    std::ranges::copy(scores, scores_.begin());
    request_search();
}

std::optional<FlexMirrors::Refill> FlexMirrors::select(FlexRefillPhase phase) const {
    struct Victim {
        std::size_t slot;
        double score;
    };

    std::array<std::optional<std::size_t>, kClasses> vacant;
    std::array<std::optional<Victim>, kClasses> victims;
    // Scan from the highest extents, keeping the first vacancy. For equally cold incumbents,
    // put the new record in the higher extent so it survives more KV pressure.
    for (const auto& extent : std::views::reverse(extents_)) {
        if (!extent.lent) { continue; }
        for (std::size_t s = extent.first_slot; s < extent.end_slot; ++s) {
            const Slot& slot = slots_[s];
            const auto c     = eo::index_of(slot.record_class);
            if (!slot.record) {
                if (!vacant[c]) { vacant[c] = s; }
            } else {
                const auto score = scores_[*slot.record];
                auto& victim     = victims[c];
                if (!victim || score < victim->score) { victim = Victim{s, score}; }
            }
        }
    }
    std::optional<Refill> best;
    double best_gain = 0;
    for (std::size_t r = 0; r < records_.size(); ++r) {
        const auto& record = records_[r];
        if (record.bytes == 0 || slot_of_[r] ||
            (record.cold_bank && phase == FlexRefillPhase::Decode)) {
            continue;
        }
        const auto c       = eo::index_of(record.record_class);
        const auto free    = vacant[c];
        const auto victim  = victims[c];
        const double score = scores_[r];
        if (!free && (!victim || score < kReplaceRatio * victim->score + kReplaceMargin)) {
            continue;
        }
        const double gain = score - (!free && victim ? victim->score : 0.0);
        if (!best || gain > best_gain) {
            best      = Refill{.slot = free ? *free : victim.value().slot, .record = r};
            best_gain = gain;
        }
    }
    return best;
}

void FlexMirrors::remove(std::size_t slot) {
    auto& record = slots_[slot].record;
    slot_of_[record.value()].reset();
    record.reset();
    --published_;
}

void FlexMirrors::check_failure() const {
    if (failure_) { std::rethrow_exception(failure_); }
}

void FlexMirrors::settle_slice(Refill& refill) noexcept {
    refill.offset += refill.slice_bytes;
    refill.slice_bytes = 0;
}

bool FlexMirrors::service(FlexMirrorIo& io, FlexRefillPhase phase, bool credit) {
    check_failure();
    try {
        if (phase == FlexRefillPhase::Decode && refill_ && records_[refill_->record].cold_bank) {
            // Decode can resume on an existing lane without entering prefill. Join just the
            // issued slice so the idle-only record cannot hold the live refill's staging.
            if (refill_->slice_bytes != 0) { io.wait(); }
            refill_.reset();
            request_search();
        }
        const auto phase_index = static_cast<std::size_t>(phase);
        if (!refill_) {
            if (!credit || !search_[phase_index]) { return false; }
            refill_ = select(phase);
            if (!refill_) {
                search_[phase_index] = false;
                if (phase == FlexRefillPhase::Idle) { search_.fill(false); }
                return false;
            }
        }
        Refill& refill     = *refill_;
        const auto& record = records_[refill.record];
        if (refill.slice_bytes != 0) {
            if (!io.poll()) { return true; }
            settle_slice(refill);
        }
        Slot& slot = slots_[refill.slot];
        if (refill.writing && refill.offset == record.bytes) {
            const PrimaryMirrorEdit edit{refill.record, nullptr, slot.address};
            io.publish(std::span(&edit, 1));
            slot.record             = refill.record;
            slot_of_[refill.record] = refill.slot;
            ++published_;
            refill_.reset();
            request_search();
            return true;
        }
        if (!credit) { return true; }
        if (!refill.writing && refill.offset == record.bytes) {
            io.verify_staging(refill.record);
            // Keep the old record serving while the replacement is on the read leg. Only the
            // write leg needs an unpublished slot, and it cannot start before the retire lands.
            if (slot.record) {
                const PrimaryMirrorEdit edit{*slot.record, slot.address, nullptr};
                io.publish(std::span(&edit, 1));
                remove(refill.slot);
            }
            refill.offset  = 0;
            refill.writing = true;
        }
        const auto slice_bytes = std::min(kSliceBytes, record.bytes - refill.offset);
        if (refill.writing) {
            io.write(slot.address, refill.offset, slice_bytes);
        } else {
            io.read(refill.record, refill.offset, slice_bytes);
        }
        refill.slice_bytes = slice_bytes;
        return true;
    } catch (...) {
        failure_ = std::current_exception();
        throw;
    }
}

void FlexMirrors::pause_for_prefill(FlexMirrorIo& io) {
    check_failure();
    try {
        if (!refill_) { return; }
        Refill& refill = *refill_;
        if (refill.slice_bytes != 0) {
            io.wait();
            settle_slice(refill);
        }
        if (records_[refill.record].cold_bank) {
            refill_.reset();
            request_search();
        }
    } catch (...) {
        failure_ = std::current_exception();
        throw;
    }
}

void FlexMirrors::reclaim_through(std::size_t highest, FlexMirrorIo& io) {
    check_failure();
    try {
        std::vector<PrimaryMirrorEdit> edits;
        for (std::size_t x = 0; x <= highest; ++x) {
            const Extent& extent = extents_.at(x);
            if (!extent.lent) { continue; }
            if (refill_ && refill_->slot >= extent.first_slot && refill_->slot < extent.end_slot) {
                if (refill_->slice_bytes != 0) { io.wait(); }
                refill_.reset();
            }
            for (std::size_t s = extent.first_slot; s < extent.end_slot; ++s) {
                const auto& slot = slots_[s];
                if (slot.record) { edits.push_back({*slot.record, slot.address, nullptr}); }
            }
        }
        if (!edits.empty()) { io.publish(edits); }
        for (const auto& edit : edits) { remove(slot_of_[edit.record].value()); }
        for (std::size_t x = 0; x <= highest; ++x) { extents_[x].lent = false; }
        if (!edits.empty()) { request_search(); }
    } catch (...) {
        failure_ = std::current_exception();
        throw;
    }
}

void FlexMirrors::lend_free(std::span<const std::int32_t> extent_free_pages) noexcept {
    for (std::size_t x = 0; x < extents_.size(); ++x) {
        Extent& extent = extents_[x];
        if (!extent.lent && extent_free_pages[x] == kFlexExtentPages) {
            extent.lent = true;
            request_search();
        }
    }
}

} // namespace ninfer::targets::deepseek_v4_1_flash
