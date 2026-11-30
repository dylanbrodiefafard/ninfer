#pragma once

// Target-neutral host policy for the p-less proposal temperature of a chain drafter whose accept
// Op scores the proposal calibration grid (ops::speculative_accept_greedy_drafts). No CUDA. Two
// calibrations share the grid: PLessDraftCalibration, an Engine-wide prefix-acceptance model per
// p-less target temperature and draft length (the Qwen3.6 family), and PLessRequestCalibration,
// a request-local mean overlap per grid temperature that travels with the request's continuation
// (Flash-Next).
//
// PLessDraftCalibration. A p-less chain round draws hop j from q_j = softmax(score_j / T_d) over
// the 16 selector candidates and verifies against the p-less target law p'_j. Re-tempering the
// recorded q_j to any T' needs no drafter work (q_j^(T_d/T') renormalized), so the accept op scores
// every grid temperature on every round: alpha_j(T') = sum_c min(p'_j(c), q'_j(c)), the per-hop
// acceptance T' would have had on the same verify columns (ops::speculative_accept_greedy_drafts,
// proposal calibration). Every temperature is evaluated on the same content, so choosing among them
// needs no exploration and carries no selection bias.
//
// Per p-less target temperature T, the policy keeps discounted sums of the prefix acceptance
// S_j(T') = prod_{i<=j} alpha_i(T') over rounds that drafted hop j, and predicts the accepted
// length of a k-draft chain as 1 + sum_{j<k} mean S_j(T'). The round's draft temperature is the
// grid temperature with the greatest prediction for the round's k. The estimate scores token
// verification of the drafted prefix; block verification accepts at least as much, and offline
// replay ranked proposal laws identically under both. Until a temperature has kWarmRounds of
// evidence, the caller's prior applies, and grid temperatures the evidence does not separate
// resolve to the one nearest that prior.
//
// The product of per-hop overlaps is a deliberately low-variance estimate. The exact
// block-verification acceptance P(tau >= j) = E[W_{j-1} * sum_c min(q'_j(c), p_{j-1} p'_j(c))],
// with p the verifier's carried weight and W the importance weight of the realized prefix under
// T', is unbiased for every T' but its per-round spread is about ten times larger on recorded
// rounds, and inside this memory it selects worse than the product does.

#include "ninfer/ops/speculative_round.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace ninfer::runtime::speculation {

inline constexpr std::size_t kPLessCalibrationGrid =
    static_cast<std::size_t>(ops::kPLessProposalCalibrationTemperatureCount);
// Distinct p-less target temperatures tracked at once; the least recently observed is replaced.
inline constexpr std::size_t kPLessCalibrationBuckets = 8;
// Per-round discount: an effective memory of 256 rounds (a few seconds of decode) follows
// content shifts such as thinking to answer while averaging the per-round noise of alpha.
inline constexpr double kPLessCalibrationDiscount = 1.0 - 1.0 / 256.0;
// Discounted hop-0 rounds before the calibration replaces the prior.
inline constexpr double kPLessCalibrationWarmRounds = 8.0;
// The kernel's FP32 overlap may exceed 1 by rounding.
inline constexpr float kPLessCalibrationRoundingSlack = 1.0e-3f;
// Predicted lengths within this relative distance of the best are not separated by the evidence.
inline constexpr double kPLessCalibrationTieTolerance = 1.0e-6;

// Hops is the drafter's widest chain: the most hops one round can record.
template <std::size_t Hops>
struct PLessDraftCalibrationBucket {
    float temperature       = 0.0f;
    std::uint64_t last_used = 0; // 0: empty
    // weight[j]: discounted rounds that drafted hop j; prefix[j][g]: discounted sum of S_j(g).
    std::array<double, Hops> weight{};
    std::array<std::array<double, kPLessCalibrationGrid>, Hops> prefix{};
};

template <std::size_t Hops>
struct PLessDraftCalibration {
    static_assert(Hops >= 1);
    static constexpr std::size_t kHops = Hops;
    std::array<PLessDraftCalibrationBucket<Hops>, kPLessCalibrationBuckets> buckets{};
    std::uint64_t clock = 0;
};

template <std::size_t Hops>
[[nodiscard]] const PLessDraftCalibrationBucket<Hops>*
p_less_calibration_find(const PLessDraftCalibration<Hops>& calibration, float temperature) {
    for (const PLessDraftCalibrationBucket<Hops>& bucket : calibration.buckets) {
        if (bucket.last_used != 0 && bucket.temperature == temperature) { return &bucket; }
    }
    return nullptr;
}

// The draft temperature for a k-draft chain round of a request at p-less temperature T.
template <std::size_t Hops>
[[nodiscard]] float
p_less_calibrated_draft_temperature(const PLessDraftCalibration<Hops>& calibration,
                                    float temperature, std::uint32_t k, float prior) {
    const PLessDraftCalibrationBucket<Hops>* bucket =
        p_less_calibration_find(calibration, temperature);
    if (bucket == nullptr || bucket->weight[0] < kPLessCalibrationWarmRounds || k == 0) {
        return prior;
    }
    const std::size_t hops = std::min<std::size_t>(k, Hops);
    std::array<double, kPLessCalibrationGrid> lengths{};
    double best_length = 0.0;
    for (std::size_t g = 0; g < kPLessCalibrationGrid; ++g) {
        lengths[g] = 1.0;
        for (std::size_t j = 0; j < hops; ++j) {
            // A hop no round has drafted adds nothing to any grid temperature.
            if (bucket->weight[j] > 0.0) { lengths[g] += bucket->prefix[j][g] / bucket->weight[j]; }
        }
        best_length = std::max(best_length, lengths[g]);
    }
    // Among the temperatures tied with the best, the nearest to the prior in log temperature.
    std::size_t best     = 0;
    double best_distance = std::numeric_limits<double>::infinity();
    for (std::size_t g = 0; g < kPLessCalibrationGrid; ++g) {
        if (lengths[g] < best_length * (1.0 - kPLessCalibrationTieTolerance)) { continue; }
        const double distance =
            std::abs(std::log(static_cast<double>(ops::kPLessProposalCalibrationTemperatures[g])) -
                     std::log(static_cast<double>(prior)));
        if (distance < best_distance) {
            best_distance = distance;
            best          = g;
        }
    }
    return ops::kPLessProposalCalibrationTemperatures[best];
}

// Records one row of a calibrated chain round: alphas is the row's [K][G] slice of the accept op's
// proposal calibration (hop-major, grid fastest) and extent the row's drafted hop count.
// Throws std::runtime_error when a drafted hop's entry is not a probability.
template <std::size_t Hops>
void p_less_calibration_observe(PLessDraftCalibration<Hops>& calibration, float temperature,
                                std::span<const float> alphas, std::uint32_t extent) {
    if (extent == 0) { return; }
    if (extent > Hops || alphas.size() < extent * kPLessCalibrationGrid) {
        throw std::invalid_argument("p-less draft calibration row is shorter than its extent");
    }
    PLessDraftCalibrationBucket<Hops>* bucket = nullptr;
    for (PLessDraftCalibrationBucket<Hops>& candidate : calibration.buckets) {
        if (candidate.last_used != 0 && candidate.temperature == temperature) {
            bucket = &candidate;
            break;
        }
        if (bucket == nullptr || candidate.last_used < bucket->last_used) { bucket = &candidate; }
    }
    if (bucket->last_used == 0 || bucket->temperature != temperature) {
        *bucket             = PLessDraftCalibrationBucket<Hops>{};
        bucket->temperature = temperature;
    }
    bucket->last_used = ++calibration.clock;
    for (std::size_t j = 0; j < Hops; ++j) {
        bucket->weight[j] *= kPLessCalibrationDiscount;
        for (double& sum : bucket->prefix[j]) { sum *= kPLessCalibrationDiscount; }
    }
    std::array<double, kPLessCalibrationGrid> running{};
    running.fill(1.0);
    for (std::size_t j = 0; j < extent; ++j) {
        bucket->weight[j] += 1.0;
        for (std::size_t g = 0; g < kPLessCalibrationGrid; ++g) {
            const float alpha = alphas[j * kPLessCalibrationGrid + g];
            if (!std::isfinite(alpha) || alpha < 0.0f ||
                alpha > 1.0f + kPLessCalibrationRoundingSlack) {
                throw std::runtime_error("p-less proposal calibration is not a probability");
            }
            running[g] *= std::min(static_cast<double>(alpha), 1.0);
            bucket->prefix[j][g] += running[g];
        }
    }
}

// PLessRequestCalibration. One request's draft temperature, chosen from the mean proposal overlap
// alpha(T') of every hop its chain rounds drafted, pooled over hops and draft lengths: the grid
// temperature with the greatest shrunk mean (sum + 16 * 0.65) / (count + 16), the 0.4 prior until
// the evidence separates another. Each grid entry keeps at most 256 observations by halving its
// sum and count, so it follows content shifts within a request. The state is plain data: a
// target persists it with the request's continuation.
inline constexpr std::uint64_t kPLessRequestCalibrationMemory = 256;
inline constexpr double kPLessRequestCalibrationPriorRounds   = 16.0;
inline constexpr double kPLessRequestCalibrationPriorOverlap  = 0.65;
// The grid index of the prior temperature 0.4.
inline constexpr std::size_t kPLessRequestCalibrationPrior = 2;
static_assert(ops::kPLessProposalCalibrationTemperatures[kPLessRequestCalibrationPrior] == 0.4f);
// The kernel's FP32 overlap may exceed 1 by rounding.
inline constexpr float kPLessRequestCalibrationRoundingSlack = 1.0e-6f;

struct PLessRequestCalibration {
    float draft_temperature =
        ops::kPLessProposalCalibrationTemperatures[kPLessRequestCalibrationPrior];
    std::array<double, kPLessCalibrationGrid> sums{};
    std::array<std::uint64_t, kPLessCalibrationGrid> counts{};

    // Records one row of a calibrated chain round and reselects draft_temperature. alphas is the
    // row's [K][G] slice of the accept Op's proposal calibration (hop-major, grid fastest) and
    // extent (at most K) its drafted hop count. A negative entry marks a column the caller did not
    // license (its token-mask clamp) and carries no evidence. Throws std::invalid_argument when
    // alphas is shorter than extent hops and std::logic_error when an entry is neither negative
    // nor a probability.
    void observe(std::span<const float> alphas, std::size_t extent) {
        if (alphas.size() < extent * kPLessCalibrationGrid) {
            throw std::invalid_argument(
                "p-less request calibration row is shorter than its extent");
        }
        for (std::size_t hop = 0; hop < extent; ++hop) {
            for (std::size_t g = 0; g < kPLessCalibrationGrid; ++g) {
                const float value = alphas[hop * kPLessCalibrationGrid + g];
                if (value < 0.0F) { continue; }
                if (!std::isfinite(value) || value > 1.0F + kPLessRequestCalibrationRoundingSlack) {
                    throw std::logic_error("p-less request proposal calibration is invalid");
                }
                if (counts[g] >= kPLessRequestCalibrationMemory) {
                    counts[g] /= 2;
                    sums[g] *= 0.5;
                }
                ++counts[g];
                sums[g] += value;
            }
        }
        std::size_t best = kPLessRequestCalibrationPrior;
        const auto score = [&](std::size_t g) {
            return (sums[g] +
                    kPLessRequestCalibrationPriorRounds * kPLessRequestCalibrationPriorOverlap) /
                   (static_cast<double>(counts[g]) + kPLessRequestCalibrationPriorRounds);
        };
        for (std::size_t g = 0; g < kPLessCalibrationGrid; ++g) {
            if (score(g) > score(best)) { best = g; }
        }
        draft_temperature = ops::kPLessProposalCalibrationTemperatures[best];
    }
};

} // namespace ninfer::runtime::speculation
