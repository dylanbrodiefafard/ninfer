#pragma once

// Target-neutral host rules of committing one chain-verification round: the request statistics a
// published round records, the trim of a round published short of its licensed prefix, the
// sampling-count rollback rule and the proposal-calibration entries a token-mask clamp withholds.
// No CUDA; targets own their device commit and state transaction.

#include "ninfer/ops/sampling.h"
#include "ninfer/ops/speculative_round.h"
#include "ninfer/types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace ninfer::runtime::speculation {

// Records one published chain round of a request: a round that drafted nothing (extent 0) is a
// fallback step; otherwise extent drafted tokens of which the first `accepted` were accepted (each
// counted at its hop). accepted is at most extent and the stats' per-position size; the caller
// counts the round's width (rounds_per_draft) by its own rule. Throws std::logic_error otherwise.
inline void record_chain_round(SpeculativeStats& stats, std::uint32_t extent,
                               std::uint32_t accepted) {
    if (extent == 0) {
        ++stats.fallback_steps;
        return;
    }
    if (accepted > extent || accepted > stats.accepted_per_position.size()) {
        throw std::logic_error("chain round accepted more tokens than it drafted or counts");
    }
    ++stats.rounds;
    stats.drafted_tokens += extent;
    stats.accepted_tokens += accepted;
    for (std::uint32_t hop = 0; hop < accepted; ++hop) { ++stats.accepted_per_position[hop]; }
}

// Trims a recorded round whose licensed prefix of `produced` tokens (accepted drafts plus one
// correction or bonus) was published only up to `committed` tokens: a shorter prefix has not
// reached the last token, so all `committed` tokens are drafts and the accepted count drops to
// it. A no-op for a fallback round (drafted 0) or a fully published one. Throws std::logic_error
// when the stats do not hold the round.
inline void trim_chain_round_to_commit(SpeculativeStats& stats, std::uint32_t drafted,
                                       std::uint32_t produced, std::uint32_t committed) {
    if (committed == produced || drafted == 0) { return; }
    const std::uint32_t counted_accepted = produced - 1U;
    if (committed >= counted_accepted) { return; }
    const std::uint32_t drop = counted_accepted - committed;
    if (stats.accepted_tokens < drop || counted_accepted > stats.accepted_per_position.size()) {
        throw std::logic_error("partial speculative commit stats do not match pending round");
    }
    stats.accepted_tokens -= drop;
    for (std::uint32_t index = committed; index < counted_accepted; ++index) {
        if (stats.accepted_per_position[index] == 0) {
            throw std::logic_error("partial speculative position stats underflow");
        }
        --stats.accepted_per_position[index];
    }
}

// Whether tokens a round produced but did not publish must have their sampling counts undone:
// only a sampled row (temperature above zero) with a token-count column counted them.
[[nodiscard]] inline bool sampling_counts_roll_back(const ops::SamplingConfig& config) noexcept {
    return config.temperature > 0.0F && config.token_counts != nullptr;
}

// Withholds the proposal-calibration evidence of the hops from first_hop on of one row's [K][G]
// calibration slice (hop-major, grid fastest), which a token-mask clamp did not license: the
// fallback all-ones mask may have let device acceptance visit them. Withheld entries are -1,
// which PLessRequestCalibration skips.
inline void withhold_chain_calibration(std::span<float> row_alphas, std::size_t first_hop) {
    constexpr auto grid = static_cast<std::size_t>(ops::kPLessProposalCalibrationTemperatureCount);
    if (first_hop * grid >= row_alphas.size()) { return; }
    std::fill(row_alphas.begin() + static_cast<std::ptrdiff_t>(first_hop * grid), row_alphas.end(),
              -1.0F);
}

} // namespace ninfer::runtime::speculation
