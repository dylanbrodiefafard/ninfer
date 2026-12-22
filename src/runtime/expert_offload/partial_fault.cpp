#include "runtime/expert_offload/partial_fault.h"

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <vector>

namespace ninfer::runtime::expert_offload {

std::optional<PartialFaultReport>
attribute_partial_faults(std::span<const ops::PartialFaultCounts> counts, std::size_t helpers) {
    if (helpers == 0 || helpers > kMaxExpertHelpers || counts.size() % helpers != 0) {
        throw std::invalid_argument("partial faults: the counts must cover one or two helpers");
    }
    const std::size_t layers = counts.size() / helpers;
    PartialFaultReport report;
    std::optional<std::uint32_t> first;
    for (std::size_t helper = 0; helper < helpers; ++helper) {
        PartialFaultReport::Card& card = report.cards.at(helper);
        for (std::size_t layer = 0; layer < layers; ++layer) {
            const ops::PartialFaultCounts& found = counts[helper * layers + layer];
            if (found.nonfinite == 0 && found.out_of_range == 0) { continue; }
            if (!card.first_layer) { card.first_layer = static_cast<std::uint32_t>(layer); }
            card.nonfinite += found.nonfinite;
            card.out_of_range += found.out_of_range;
        }
        if (card.first_layer) {
            first = std::min(first.value_or(*card.first_layer), *card.first_layer);
        }
    }
    if (!first) { return std::nullopt; }
    report.first_layer = *first;
    for (std::size_t helper = 0; helper < helpers; ++helper) {
        PartialFaultReport::Card& card = report.cards.at(helper);
        card.origin                    = card.first_layer == first;
        if (card.origin) { card.at_origin = counts[helper * layers + *first]; }
    }
    return report;
}

std::string partial_fault_message(const PartialFaultReport& report,
                                  const PartialFaultRound& round) {
    std::string text = "expert helper data fault in a ";
    text += round.phase;
    text += " round, first at layer " + std::to_string(report.first_layer);
    for (std::size_t helper = 0; helper < report.cards.size(); ++helper) {
        const PartialFaultReport::Card& card = report.cards.at(helper);
        if (!card.first_layer) { continue; }
        text += "; card ";
        text += round.pcis.at(helper);
        text += helper == 0 ? " (hot)" : " (cold)";
        text += " round=" + std::to_string(round.sequences.at(helper));
        if (card.origin) {
            text += " layer=" + std::to_string(report.first_layer) +
                    " nonfinite=" + std::to_string(card.at_origin.nonfinite) +
                    " out_of_range=" + std::to_string(card.at_origin.out_of_range);
        } else {
            text += " only later, from layer " + std::to_string(*card.first_layer);
        }
        text += " (whole round: nonfinite=" + std::to_string(card.nonfinite) +
                " out_of_range=" + std::to_string(card.out_of_range) + ")";
    }
    if (std::ranges::all_of(report.cards, &PartialFaultReport::Card::origin)) {
        text += "; both cards at once, so their common input from the primary may be the cause";
    }
    return text;
}

PartialFaultMonitor::PartialFaultMonitor(std::size_t helpers, std::size_t layers,
                                         std::uint16_t magnitude_limit)
    : helpers_(helpers), layers_(layers), magnitude_limit_(magnitude_limit),
      counts_(helpers * layers * sizeof(ops::PartialFaultCounts)), raised_(sizeof(std::uint32_t)) {
    clear();
}

ops::PartialCheck PartialFaultMonitor::check(std::size_t helper, std::size_t layer) const {
    if (helper >= helpers_ || layer >= layers_) {
        throw std::out_of_range("partial faults: no such helper or layer");
    }
    return {.counts = static_cast<ops::PartialFaultCounts*>(counts_.p) + helper * layers_ + layer,
            .raised = raised_word(),
            .magnitude_limit = magnitude_limit_};
}

bool PartialFaultMonitor::raised() const noexcept {
    return std::atomic_ref(*raised_word()).load(std::memory_order_acquire) != 0;
}

std::optional<PartialFaultReport> PartialFaultMonitor::report() const {
    std::vector<ops::PartialFaultCounts> counts(helpers_ * layers_);
    counts_.copy_to_host(counts.data(), counts_.bytes);
    return attribute_partial_faults(counts, helpers_);
}

void PartialFaultMonitor::clear() {
    counts_.fill();
    std::atomic_ref(*raised_word()).store(0, std::memory_order_release);
}

} // namespace ninfer::runtime::expert_offload
