#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::runtime::speculation {

// K1..MaxArms round latency in units of a K0 round, for one batch size and placement.
// This policy requires all arms to be measured; the target can restrict the candidates by capping
// the rows' extents. The costs apply to a rectangular verification batch, not independently to
// each row.
template <std::int32_t MaxArms>
using SpeculativeRootCosts = std::array<double, MaxArms>;

// Request-local acceptance evidence for rectangular chain verification. The caller supplies only
// fully published, unclamped walks, with 1 <= arm <= MaxArms and 0 <= accepted <= arm. A walk
// observes one success per accepted hop and one failure if it stopped short of the end.
template <std::int32_t MaxArms>
class ChainAcceptance {
public:
    // Once per published round, including K0. Age the weight, not the aggregate rate, so
    // evidence still prices a stationary K0 stretch but an accepting probe can supersede it.
    void age() noexcept {
        for (Estimate& estimate : arms_) { estimate.age(); }
        for (Estimate& estimate : hops_) { estimate.age(); }
    }

    void observe(std::int32_t arm, std::int32_t accepted) noexcept {
        const auto hits    = static_cast<std::size_t>(accepted);
        const auto reached = hits + (accepted < arm ? 1U : 0U);
        for (std::size_t hop = 0; hop < reached; ++hop) {
            hops_[hop].sum += hop < hits ? 1.0 : 0.0;
            hops_[hop].weight += 1.0;
        }
        Estimate& estimate = arms_[static_cast<std::size_t>(arm - 1)];
        estimate.sum += accepted;
        estimate.weight += 1.0;
    }

    // Mean accepted length for each candidate. The prefix model conditions each hop on having
    // reached it and backs off to the nearer hop when deeper evidence is sparse. Exact-width
    // means take over with evidence: block verification also depends on the end of the chain.
    [[nodiscard]] std::array<double, MaxArms> expected_lengths() const noexcept {
        const Estimate& first = hops_.front();
        double rate           = first.weight > 0.0 ? first.sum / first.weight : kInitialAcceptance;
        double prefix         = 1.0;
        double length         = 0.0;
        std::array<double, MaxArms> lengths{};
        for (std::size_t i = 0; i < lengths.size(); ++i) {
            if (i != 0) { rate = hops_[i].mean_with_prior(rate, 1.0); }
            prefix *= rate;
            length += prefix;
            lengths[i] = arms_[i].mean_with_prior(length, kPriorWeight);
        }
        return lengths;
    }

private:
    // About 16 rounds of memory, short enough to follow changes within a response.
    static constexpr double kDiscount          = 15.0 / 16.0;
    static constexpr double kInitialAcceptance = 0.65;
    static constexpr double kPriorWeight       = 4.0;

    struct Estimate {
        double sum    = 0.0;
        double weight = 0.0;

        void age() noexcept {
            sum *= kDiscount;
            weight *= kDiscount;
        }

        [[nodiscard]] double mean_with_prior(double prior, double prior_weight) const noexcept {
            return (sum + prior_weight * prior) / (weight + prior_weight);
        }
    };

    std::array<Estimate, MaxArms> arms_{};
    std::array<Estimate, MaxArms> hops_{{{kInitialAcceptance * kPriorWeight, kPriorWeight}}};
};

// The batch-wide gate for chain programs that pay for their widest row. A K0 step still produces
// one token per row. Choose a common width by maximizing (roots + expected accepted) / round
// cost, counting only the drafts each row can use. Probe after a stable stretch: K1 from K0 to
// detect content shifts, or the next wider arm when the predicted gap is small. Use one throttle
// for the batch so staggered requests cannot independently force expensive rounds.
template <std::int32_t MaxArms>
class ChainRootCostPolicy {
public:
    struct Row {
        const ChainAcceptance<MaxArms>* acceptance;
        std::int32_t limit;
    };

    // `rows` is the compact batch. Each limit is in [0, MaxArms]; a row with a positive limit
    // points to its request's acceptance estimate. `costs` is the measured row for this size.
    [[nodiscard]] std::int32_t select(const SpeculativeRootCosts<MaxArms>& costs,
                                      std::span<const Row> rows) const noexcept {
        std::array<double, MaxArms> accepted{};
        std::int32_t max_arm = 0;
        for (const Row& row : rows) {
            if (row.limit == 0) { continue; }
            max_arm            = std::max(max_arm, row.limit);
            const auto lengths = row.acceptance->expected_lengths();
            for (std::int32_t i = 0; i < MaxArms; ++i) {
                accepted[static_cast<std::size_t>(i)] +=
                    lengths[static_cast<std::size_t>(std::min(i, row.limit - 1))];
            }
        }
        if (max_arm == 0) { return 0; }
        const double roots = static_cast<double>(rows.size());
        const auto rate    = [&](std::int32_t arm) {
            const auto i = static_cast<std::size_t>(arm - 1);
            return (1.0 + accepted[i] / roots) / costs[i];
        };
        // Require more headroom to start than to keep drafting, so marginal evidence does not
        // toggle between K0 and drafting every round.
        double best_rate  = last_arm_ == 0 ? 1.06 : 1.02;
        std::int32_t best = 0;
        for (std::int32_t arm = 1; arm <= max_arm; ++arm) {
            const double predicted = rate(arm);
            if (predicted > best_rate) {
                best      = arm;
                best_rate = predicted;
            }
        }
        if (best == last_arm_ && best < max_arm && held_ == kProbeInterval &&
            (best == 0 || rate(best + 1) >= 0.95 * best_rate)) {
            return best + 1;
        }
        return best;
    }

    // Once per settled batch that had a choice, not per row. Even a cancelled walk spent the
    // cost of the dispatched width. The caller must not observe it as acceptance evidence.
    void settle(std::int32_t arm) noexcept {
        held_     = arm == last_arm_ ? std::min(kProbeInterval, held_ + 1) : 1;
        last_arm_ = arm;
    }

private:
    static constexpr std::uint32_t kProbeInterval = 32;
    std::uint32_t held_                           = kProbeInterval;
    std::int32_t last_arm_                        = 0;
};

} // namespace ninfer::runtime::speculation
