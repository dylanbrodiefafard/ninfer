#pragma once

#include "core/arena.h"
#include "ninfer/ops/partial_check.h"
#include "core/expert_helper_pci.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace ninfer::runtime::expert_offload {

// What one round's joins found in the partials of each card, by helper role index (0 hot, 1 cold).
struct PartialFaultReport {
    struct Card {
        // The first layer whose partial of this card had a finding; empty for a clean card.
        std::optional<std::uint32_t> first_layer;
        std::uint64_t nonfinite    = 0;
        std::uint64_t out_of_range = 0;
        // Whether the card had a finding in the round's first damaged layer. The findings of
        // later layers can be consequences: their inputs already hold the damaged sum.
        bool origin = false;
        // The findings of the first damaged layer, zero unless `origin`.
        ops::PartialFaultCounts at_origin{};
    };

    std::uint32_t first_layer = 0;
    std::array<Card, kMaxExpertHelpers> cards{};
};

// Attributes `counts`, one entry per layer for each of `helpers` cards in role order. Empty when
// every count is zero.
[[nodiscard]] std::optional<PartialFaultReport>
attribute_partial_faults(std::span<const ops::PartialFaultCounts> counts, std::size_t helpers);

// The round a report belongs to, for its message.
struct PartialFaultRound {
    std::string_view phase; // "decode" or "prefill"
    std::array<std::string_view, kMaxExpertHelpers> pcis;
    // Each helper's mailbox sequence of the round; zero for one that took no part in it.
    std::array<std::uint64_t, kMaxExpertHelpers> sequences;
};

// One line naming the phase, the first damaged layer, and each card with findings: its role,
// address, round sequence and counts. It says so when both cards are origins, since the primary
// sends both the same activations and route weights.
[[nodiscard]] std::string partial_fault_message(const PartialFaultReport& report,
                                                const PartialFaultRound& round);

// Reads of a resident record that failed its checksum once and passed it when repeated from memory,
// at which one card's reads are no longer trusted.
inline constexpr std::uint64_t kMaxTransientReads = 3;

enum class RecheckVerdict : std::uint8_t {
    Continue,   // one wrong read: count it
    Unreliable, // the card's kMaxTransientReads-th wrong read: poison
    Damaged,    // the stored bytes are wrong: poison
};

// After a mismatch: `second_matches` is the outcome of the repeated read, `transient_reads` the
// card's earlier transient reads in this process.
[[nodiscard]] constexpr RecheckVerdict recheck_verdict(bool second_matches,
                                                       std::uint64_t transient_reads) noexcept {
    if (!second_matches) { return RecheckVerdict::Damaged; }
    return transient_reads + 1 >= kMaxTransientReads ? RecheckVerdict::Unreliable
                                                     : RecheckVerdict::Continue;
}

/**
 * The storage behind the PartialCheck of every helper and layer: device counters, which only a
 * finding touches, and one mapped host word, which tells the host of a finding without any device
 * call. Findings accumulate for the monitor's lifetime, since the first one is final for its
 * owner. One host thread calls raised() and report() at a boundary where the stream of every join
 * has been joined, which makes the kernels' stores visible.
 */
class PartialFaultMonitor {
public:
    PartialFaultMonitor(std::size_t helpers, std::size_t layers, std::uint16_t magnitude_limit);

    // The check of `helper`'s partial at `layer`; valid for the monitor's lifetime.
    // std::out_of_range outside the table.
    [[nodiscard]] ops::PartialCheck check(std::size_t helper, std::size_t layer) const;

    [[nodiscard]] bool raised() const noexcept;
    // The report of every finding.
    [[nodiscard]] std::optional<PartialFaultReport> report() const;

private:
    [[nodiscard]] std::uint32_t* raised_word() const noexcept {
        return static_cast<std::uint32_t*>(raised_.data());
    }

    std::size_t helpers_, layers_;
    std::uint16_t magnitude_limit_;
    DeviceBuffer counts_;
    PinnedHostBuffer raised_;
};

} // namespace ninfer::runtime::expert_offload
