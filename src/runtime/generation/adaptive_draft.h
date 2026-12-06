#pragma once

// Host policy for adaptive draft length, shared by the Qwen3.6-family Program (DFlash2 and MTP)
// and the Qwen4-family Program (DFlash2). No CUDA.
//
// Objective: match the best captured constant-k policy. Mixing k forks the
// greedy DFlash/MTP path, so this is not a mixing bandit.
//
// Y(k) = 1 + sum_{i<k} q_i with q_i = prod_{j<=i} r_j and
// r_i = P(accepted > i | accepted > i-1).
//
// DFlash hop model. DFlash2 block attention makes r depend on the block length k:
//   r_{k,i} = clamp(1 - c_i * H[law][k][i], 0, kAdaptiveMaxHopRate).
// H is an engine-global rejection hazard per draft law, block length and hop, learned online
// only from exploration rounds. A causal drafter, whose hop i does not depend on k, is the case
// rho_k = 1, which the shrinkage below converges to without a separate model. An exploration round
// (a hash of a Program-wide counter, so independent of request content) runs a uniformly drawn
// captured k as a one-round override; only full-extent rows count. Randomizing k gives every k the
// same content mix, so H carries no selection bias. Measured per-k differences are at most about a
// tenth of the hazard while request content moves it several-fold, so the shrinkage is heavy: H
// starts as the pooled hazard and leaves it only on substantial evidence. Three levels:
//   P_i      pooled hazard of hop i over every k (prior 0.35);
//   rho_k    the block length's hazard ratio, failures over expected failures sum(P_i) across
//            all of its hops (prior ratio 1);
//   H_{k,i}  = (failures + b * rho_k * P_i) / (trials + b).
// Exploration runs one round in kAdaptiveExploreEvery.
// c_i is the request's content factor on H: discounted failures over discounted expected
// failures sum(H) at hop i, using H in force before each round. Every round the request takes
// part in decays all hops, including a round in which it drafts nothing (arm 0, or no budget),
// so a hop the picker stops reaching relaxes to its prior, and that prior inherits half of
// c_{i-1}'s departure from 1; otherwise a run of rejections that makes arm 0 win would hold the
// request there, since arm 0 produces no observation. c only predicts; it never feeds H.
//
// MTP pooled model. MTP drafts autoregressively, so hop i does not depend on k: r_i is a
// discounted Beta, updated only when the prefix reached i, and E[Y] truncates at the first
// unseen hop (the truncation lands on MTP's cheapest arm k=3; counting unseen hops as accepted
// measured 5% slower there at C=1).
//
// Arms. A DFlash arm is a draft window k verified as a chain (arm id k; arm 0 drafts nothing and
// verifies only the root) or, for the packed
// best-first draft tree, arm id kAdaptiveTreeArmBase + k. A tree round accepts the deepest
// target-licensed root path, so its depth hazard H_tree[law][i] is learned from exploration rounds
// like the chain cells and shrinks toward the chain hazard of the same block length. Chain and
// tree arms share the request's content factor c. Which arm wins at a batch size is learned:
// round time differs by batch size and the tree's extra verify tokens are cheap only while the
// packed verify stays memory-bound.
//
// T(arm,C,L) = a_{C,arm} + c_C L from exponentially forgetting least squares (shared slope,
// per-arm intercept), one table per batch size. Every round at a batch size discounts every arm's
// statistics in its table by kAdaptiveTimeDiscount, so an arm's weight says how recent its
// evidence is, and round time tracks drift in load, context and expert-cache state. An arm whose
// weight is below kAdaptiveTimeFreshWeight counts as unmeasured: its evidence has expired, and
// its next observation replaces it. Before exploitation each captured arm within the cap without
// fresh evidence gets one measurement round, which runs it without making it the incumbent; then
// argmax E[Y]/T, where E[Y] sums every row's expected published tokens (a row
// whose cap allows no draft still publishes its root). Every arm but the incumbent has the
// Program's switch margin added to its T, a hysteresis against changing arms on a coin-flip lead
// that each Program sizes to what changing arms costs it and to its round times. Ties keep the
// smaller arm id.

#include "ninfer/types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>

namespace ninfer::runtime {

inline constexpr float kAdaptiveEwma      = 32.0f;
inline constexpr float kAdaptiveEwmaAlpha = 2.0f / (kAdaptiveEwma + 1.0f);
inline constexpr float kAdaptiveDiscount  = 1.0f - kAdaptiveEwmaAlpha;
inline constexpr float kAdaptiveBetaPrior = 1.0f;
// Arm ids: chain k in [0,16) (arm 0 drafts nothing), tree k at kAdaptiveTreeArmBase + k.
inline constexpr std::uint32_t kAdaptiveTreeArmBase = 16;
inline constexpr std::uint32_t kAdaptiveTBins       = 2 * kAdaptiveTreeArmBase;
inline constexpr std::uint32_t kAdaptiveMaxHops     = 16;
// The live arm before the first selection. Arm 0 is a real arm (no drafts), so it cannot mark
// "none".
inline constexpr std::uint32_t kAdaptiveNoArm        = ~0U;
inline constexpr std::uint32_t kAdaptiveHopTableMaxK = 8;
inline constexpr float kAdaptiveHazardPrior          = 1.0f;
inline constexpr float kAdaptiveHazardInherit        = 0.5f;
inline constexpr float kAdaptiveMaxHopRate           = 0.995f;
inline constexpr std::uint32_t kAdaptiveExploreEvery = 32;
inline constexpr float kAdaptivePooledHazardPrior    = 0.35f;
inline constexpr float kAdaptivePooledHazardTrials   = 4.0f;
inline constexpr float kAdaptiveBlockRatioPrior      = 64.0f; // expected failures
inline constexpr float kAdaptiveCellPriorTrials      = 256.0f;
inline constexpr float kAdaptiveCellDiscount         = 1.0f - 1.0f / 8192.0f;
inline constexpr float kAdaptivePooledDiscount       = 1.0f - 1.0f / 1024.0f;
// The tree arm has one depth cell per hop and no cross-k pooling, so it leaves the chain prior
// on less evidence than a chain cell.
inline constexpr float kAdaptiveTreePriorTrials = 16.0f;
// Per round at a batch size; one observation expires after about 710 further rounds there.
inline constexpr double kAdaptiveTimeDiscount    = 1.0 - 1.0 / 512.0;
inline constexpr double kAdaptiveTimeFreshWeight = 0.25;

[[nodiscard]] constexpr std::uint32_t adaptive_tree_arm(std::uint32_t k) noexcept {
    return kAdaptiveTreeArmBase + k;
}

[[nodiscard]] constexpr bool adaptive_arm_is_tree(std::uint32_t arm) noexcept {
    return arm >= kAdaptiveTreeArmBase;
}

[[nodiscard]] constexpr std::uint32_t adaptive_arm_k(std::uint32_t arm) noexcept {
    return adaptive_arm_is_tree(arm) ? arm - kAdaptiveTreeArmBase : arm;
}

// The drafter draws argmax for a greedy target, at the scaled draft temperature for a p-less
// target, and at the target temperature otherwise; each law has its own hop table.
enum class AdaptiveDraftLaw : std::uint8_t { Greedy, PLess, Sampled };
inline constexpr std::uint32_t kAdaptiveDraftLaws = 3;

// Engine-global DFlash hop hazards learned from exploration rounds (see the header).
// Block lengths above kAdaptiveHopTableMaxK share its row.
struct AdaptiveHopRates {
    float failures[kAdaptiveDraftLaws][kAdaptiveHopTableMaxK + 1][kAdaptiveHopTableMaxK] = {};
    float trials[kAdaptiveDraftLaws][kAdaptiveHopTableMaxK + 1][kAdaptiveHopTableMaxK]   = {};
    float pooled_failures[kAdaptiveDraftLaws][kAdaptiveHopTableMaxK]                     = {};
    float pooled_trials[kAdaptiveDraftLaws][kAdaptiveHopTableMaxK]                       = {};
    float tree_failures[kAdaptiveDraftLaws][kAdaptiveHopTableMaxK]                       = {};
    float tree_trials[kAdaptiveDraftLaws][kAdaptiveHopTableMaxK]                         = {};
    std::uint64_t decisions                                                              = 0;
};

struct AdaptiveDraftState {
    std::uint32_t live_k = kAdaptiveNoArm;
    // live_k runs as a measurement round, so it is not the incumbent of the next selection.
    bool measuring                          = false;
    std::uint32_t rounds_at_k               = 0;
    std::uint32_t observed                  = 0;
    float alpha[kAdaptiveMaxHops]           = {};
    float beta[kAdaptiveMaxHops]            = {};
    std::uint16_t r_seen                    = 0;
    std::uint64_t rounds_hist[16]           = {};
    AdaptiveDraftLaw law                    = AdaptiveDraftLaw::Greedy;
    float hazard_failures[kAdaptiveMaxHops] = {};
    float hazard_expected[kAdaptiveMaxHops] = {};
};

// Exponentially forgetting least-squares statistics per arm: n is the discounted observation
// weight, Sxx/Sxy the discounted centred sums. Double keeps L^2 at long contexts exact enough.
struct AdaptiveRoundTimeState {
    double n[kAdaptiveTBins]      = {};
    double mean_L[kAdaptiveTBins] = {};
    double mean_T[kAdaptiveTBins] = {};
    double Sxx[kAdaptiveTBins]    = {};
    double Sxy[kAdaptiveTBins]    = {};
};

struct AdaptiveBatchKState {
    std::uint32_t live_k = kAdaptiveNoArm;
    // live_k runs as a measurement round, so it is not the incumbent of the next selection.
    bool measuring            = false;
    std::uint32_t rounds_at_k = 0;
};

struct AdaptiveDraftConfig {
    std::span<const std::uint32_t> captured_ks;
    const AdaptiveRoundTimeState* round_time = nullptr;
    std::uint32_t length_tokens              = 0;
    // Added to the T of every arm but the incumbent (see the header).
    float switch_seconds        = 0.0f;
    AdaptiveHopRates* hop_rates = nullptr; // DFlash hop model; null: MTP pooled
};

// Smallest captured chain arm of at least k drafts (else the largest chain arm). Tree arms are
// chosen only by the picker.
[[nodiscard]] inline std::uint32_t
adaptive_snap_captured_k(std::span<const std::uint32_t> captured_ks, std::uint32_t k) {
    std::optional<std::uint32_t> largest;
    for (std::uint32_t c : captured_ks) {
        if (adaptive_arm_is_tree(c)) { continue; }
        if (c >= k) { return c; }
        largest = c;
    }
    return largest.value_or(k);
}

[[nodiscard]] inline std::uint32_t adaptive_batch_k(std::span<const std::uint32_t> row_k,
                                                    std::span<const std::uint32_t> captured_ks) {
    std::uint32_t batch_k = 0;
    for (std::uint32_t k : row_k) { batch_k = std::max(batch_k, k); }
    return adaptive_snap_captured_k(captured_ks, batch_k);
}

// The live arm a request reports (SpeculativeStats::live_draft_tokens): 0 before the first
// selection.
[[nodiscard]] constexpr std::uint32_t
adaptive_reported_k(const AdaptiveDraftState& state) noexcept {
    return state.live_k == kAdaptiveNoArm ? 0U : state.live_k;
}

inline void seed_adaptive_draft_state(AdaptiveDraftState& state, std::uint32_t live_k,
                                      AdaptiveDraftLaw law) {
    state        = {};
    state.live_k = live_k;
    state.law    = law;
}

[[nodiscard]] inline float adaptive_pooled_hazard(const AdaptiveHopRates& rates,
                                                  AdaptiveDraftLaw law, std::uint32_t hop) {
    const auto l          = static_cast<std::uint32_t>(law);
    const std::uint32_t i = std::min(hop, kAdaptiveHopTableMaxK - 1U);
    return (rates.pooled_failures[l][i] +
            kAdaptivePooledHazardTrials * kAdaptivePooledHazardPrior) /
           (rates.pooled_trials[l][i] + kAdaptivePooledHazardTrials);
}

// Hazard ratio of block length k against the pooled hazard, over all of its hops.
[[nodiscard]] inline float adaptive_block_ratio(const AdaptiveHopRates& rates, AdaptiveDraftLaw law,
                                                std::uint32_t k) {
    const auto l           = static_cast<std::uint32_t>(law);
    const std::uint32_t kk = std::clamp(k, 1U, kAdaptiveHopTableMaxK);
    float failures         = 0.0f;
    float expected         = 0.0f;
    for (std::uint32_t i = 0; i < kk; ++i) {
        failures += rates.failures[l][kk][i];
        expected += rates.trials[l][kk][i] * adaptive_pooled_hazard(rates, law, i);
    }
    return (failures + kAdaptiveBlockRatioPrior) / (expected + kAdaptiveBlockRatioPrior);
}

// Rejection hazard of hop i in a chain block of length k.
[[nodiscard]] inline float adaptive_chain_hop_hazard(const AdaptiveHopRates& rates,
                                                     AdaptiveDraftLaw law, std::uint32_t k,
                                                     std::uint32_t hop) {
    const auto l           = static_cast<std::uint32_t>(law);
    const std::uint32_t kk = std::clamp(k, 1U, kAdaptiveHopTableMaxK);
    const std::uint32_t i  = std::min(hop, kk - 1U);
    const float prior =
        adaptive_block_ratio(rates, law, kk) * adaptive_pooled_hazard(rates, law, i);
    const float h = (rates.failures[l][kk][i] + kAdaptiveCellPriorTrials * prior) /
                    (rates.trials[l][kk][i] + kAdaptiveCellPriorTrials);
    return std::min(h, 1.0f);
}

// Rejection hazard of hop i (depth i+1) for an arm: a chain cell, or the tree depth cell shrunk
// toward the chain hazard of the same block length.
[[nodiscard]] inline float adaptive_hop_hazard(const AdaptiveHopRates& rates, AdaptiveDraftLaw law,
                                               std::uint32_t arm, std::uint32_t hop) {
    const std::uint32_t k = adaptive_arm_k(arm);
    if (!adaptive_arm_is_tree(arm)) { return adaptive_chain_hop_hazard(rates, law, k, hop); }
    const auto l          = static_cast<std::uint32_t>(law);
    const std::uint32_t i = std::min(hop, kAdaptiveHopTableMaxK - 1U);
    const float prior     = adaptive_chain_hop_hazard(rates, law, k, hop);
    const float h         = (rates.tree_failures[l][i] + kAdaptiveTreePriorTrials * prior) /
                            (rates.tree_trials[l][i] + kAdaptiveTreePriorTrials);
    return std::min(h, 1.0f);
}

[[nodiscard]] inline std::uint64_t adaptive_explore_hash(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Records one round of `arm` at this table's batch size: every arm's evidence decays by one round,
// then the round joins its arm's statistics, or replaces them when they have expired.
inline void adaptive_observe_round_time(AdaptiveRoundTimeState& st, std::uint32_t arm,
                                        float seconds, std::uint32_t length_tokens) {
    if (arm >= kAdaptiveTBins || !(seconds > 0.0f)) { return; }
    for (std::uint32_t bin = 0; bin < kAdaptiveTBins; ++bin) {
        st.n[bin] *= kAdaptiveTimeDiscount;
        st.Sxx[bin] *= kAdaptiveTimeDiscount;
        st.Sxy[bin] *= kAdaptiveTimeDiscount;
    }
    const double L = static_cast<double>(length_tokens);
    const double T = static_cast<double>(seconds);
    if (!(st.n[arm] >= kAdaptiveTimeFreshWeight)) {
        st.n[arm]      = 1.0;
        st.mean_L[arm] = L;
        st.mean_T[arm] = T;
        st.Sxx[arm]    = 0.0;
        st.Sxy[arm]    = 0.0;
        return;
    }
    // Exponentially weighted Welford update on the discounted weight.
    st.n[arm] += 1.0;
    const double dL = L - st.mean_L[arm];
    const double dT = T - st.mean_T[arm];
    st.mean_L[arm] += dL / st.n[arm];
    st.mean_T[arm] += dT / st.n[arm];
    st.Sxx[arm] += dL * (L - st.mean_L[arm]);
    st.Sxy[arm] += dL * (T - st.mean_T[arm]);
}

namespace detail {

[[nodiscard]] inline bool captured_contains(std::span<const std::uint32_t> ks, std::uint32_t k) {
    return std::find(ks.begin(), ks.end(), k) != ks.end();
}

[[nodiscard]] inline bool r_seen_at(const AdaptiveDraftState& state, std::uint32_t i) {
    return i < kAdaptiveMaxHops && ((state.r_seen >> i) & 1U) != 0;
}

[[nodiscard]] inline float r_mean(const AdaptiveDraftState& state, std::uint32_t i) {
    if (!r_seen_at(state, i)) { return 0.0f; }
    const float den = state.alpha[i] + state.beta[i];
    if (!(den > 0.0f)) { return 0.0f; }
    return state.alpha[i] / den;
}

// Content factor on hop i's rejection hazard; the prior inherits half of c_{i-1}'s departure.
[[nodiscard]] inline float hazard_factor(const AdaptiveDraftState& state, std::uint32_t i,
                                         float prior) {
    return (state.hazard_failures[i] + kAdaptiveHazardPrior * prior) /
           (state.hazard_expected[i] + kAdaptiveHazardPrior);
}

// Arm of block length k, of which the row uses the first `extent` hops (tree depths).
[[nodiscard]] inline float hop_expected_tokens(const AdaptiveDraftState& state,
                                               const AdaptiveHopRates& rates, std::uint32_t arm,
                                               std::uint32_t extent) {
    float e               = 1.0f;
    float run             = 1.0f;
    float prior           = 1.0f;
    const std::uint32_t n = std::min(extent, kAdaptiveMaxHops);
    for (std::uint32_t i = 0; i < n; ++i) {
        const float c = hazard_factor(state, i, prior);
        const float h = adaptive_hop_hazard(rates, state.law, arm, i);
        run *= std::clamp(1.0f - c * h, 0.0f, kAdaptiveMaxHopRate);
        e += run;
        prior = 1.0f + kAdaptiveHazardInherit * (c - 1.0f);
    }
    return e;
}

// MTP pooled model: E[Y] truncates at the first hop the request has not observed.
[[nodiscard]] inline float expected_tokens(const AdaptiveDraftState& state, std::uint32_t k) {
    float e               = 1.0f;
    float run             = 1.0f;
    const std::uint32_t n = std::min(k, kAdaptiveMaxHops);
    for (std::uint32_t i = 0; i < n; ++i) {
        if (!r_seen_at(state, i)) { return e; }
        run *= r_mean(state, i);
        e += run;
    }
    return e;
}

[[nodiscard]] inline double pooled_slope(const AdaptiveRoundTimeState& st) {
    double sxx = 0.0;
    double sxy = 0.0;
    // An arm contributes once it has two observations; forgetting keeps n just below 2 there.
    for (std::uint32_t arm = 0; arm < kAdaptiveTBins; ++arm) {
        if (st.n[arm] > 1.5) {
            sxx += st.Sxx[arm];
            sxy += st.Sxy[arm];
        }
    }
    if (!(sxx > 1.0)) { return 0.0; }
    return sxy / sxx;
}

inline void t_lookup(const AdaptiveRoundTimeState* st, std::uint32_t arm, std::uint32_t L, float& t,
                     bool& measured) {
    t        = 0.0f;
    measured = false;
    if (st == nullptr || arm >= kAdaptiveTBins || !(st->n[arm] > 0.0)) { return; }
    const double c = pooled_slope(*st);
    double tt      = st->mean_T[arm] + c * (static_cast<double>(L) - st->mean_L[arm]);
    if (!(tt > 0.0)) { tt = st->mean_T[arm]; }
    t        = static_cast<float>(tt);
    measured = t > 0.0f;
}

// The arm itself when its draft window fits the budget, else the largest captured chain arm that
// fits (the smallest chain arm when none does). A chain arm this batch size does not capture
// (a Program's arm set may differ by batch size) first snaps to the nearest captured chain arm
// above it.
[[nodiscard]] inline std::uint32_t clamp_to_budget(std::span<const std::uint32_t> captured,
                                                   std::uint32_t arm, std::uint32_t budget) {
    if (captured.empty()) { return std::min(arm, budget); }
    if (!adaptive_arm_is_tree(arm) && !captured_contains(captured, arm)) {
        arm = adaptive_snap_captured_k(captured, arm);
    }
    if (captured_contains(captured, arm) && adaptive_arm_k(arm) <= budget) { return arm; }
    std::optional<std::uint32_t> down;
    std::optional<std::uint32_t> smallest;
    for (std::uint32_t c : captured) {
        if (adaptive_arm_is_tree(c)) { continue; }
        if (!smallest || c < *smallest) { smallest = c; }
        if (c <= budget && (!down || c > *down)) { down = c; }
    }
    return down.value_or(smallest.value_or(captured.front()));
}

[[nodiscard]] inline float row_sum_e(std::span<const AdaptiveDraftState* const> states,
                                     std::span<const std::uint32_t> row_cap, std::uint32_t arm,
                                     const AdaptiveHopRates* rates) {
    const std::uint32_t k = adaptive_arm_k(arm);
    float sum_e           = 0.0f;
    for (std::size_t r = 0; r < states.size(); ++r) {
        const AdaptiveDraftState* st = states[r];
        if (st == nullptr) { continue; }
        const std::uint32_t kr = r < row_cap.size() ? std::min(k, row_cap[r]) : k;
        // The batch drafts a block of length k; a capped row uses its first kr hops, and a row
        // that drafts nothing still publishes its root.
        sum_e +=
            rates != nullptr ? hop_expected_tokens(*st, *rates, arm, kr) : expected_tokens(*st, kr);
    }
    return sum_e;
}

} // namespace detail

[[nodiscard]] inline float adaptive_t_hat(const AdaptiveRoundTimeState& st, std::uint32_t k,
                                          std::uint32_t length_tokens) {
    float t       = 0.0f;
    bool measured = false;
    detail::t_lookup(&st, k, length_tokens, t, measured);
    (void)measured;
    return t;
}

// Whether the arm has unexpired round-time evidence at this batch size.
[[nodiscard]] inline bool adaptive_t_measured(const AdaptiveRoundTimeState& st, std::uint32_t arm) {
    return arm < kAdaptiveTBins && st.n[arm] >= kAdaptiveTimeFreshWeight;
}

// The first captured arm within cap_k without unexpired round-time evidence, which the next
// round measures; nullopt when every such arm is measured.
[[nodiscard]] inline std::optional<std::uint32_t>
adaptive_unmeasured_arm(const AdaptiveRoundTimeState* round_time,
                        std::span<const std::uint32_t> captured_ks, std::uint32_t cap_k) {
    for (const std::uint32_t arm : captured_ks) {
        if (adaptive_arm_k(arm) <= cap_k &&
            (round_time == nullptr || !adaptive_t_measured(*round_time, arm))) {
            return arm;
        }
    }
    return std::nullopt;
}

inline void adaptive_observe_hops(AdaptiveDraftState& state, std::uint32_t accepted,
                                  std::uint32_t drafted, float discount = kAdaptiveDiscount) {
    const std::uint32_t n = std::min(drafted, kAdaptiveMaxHops);
    for (std::uint32_t i = 0; i < n; ++i) {
        if (i > 0 && accepted <= i - 1U) { break; }
        const float x = accepted > i ? 1.0f : 0.0f;
        if (!detail::r_seen_at(state, i)) {
            state.alpha[i] = kAdaptiveBetaPrior;
            state.beta[i]  = kAdaptiveBetaPrior;
            state.r_seen |= static_cast<std::uint16_t>(1U << i);
        }
        state.alpha[i] = discount * state.alpha[i] + x;
        state.beta[i]  = discount * state.beta[i] + (1.0f - x);
    }
}

// Hop i is a trial only when hops < i were accepted. The request's content sums decay every
// round and accumulate the hazard in force before the round. An exploration round whose row
// drafted the full block also counts its trials in the global table.
inline void adaptive_observe_hazards(AdaptiveDraftState& state, AdaptiveHopRates& rates,
                                     std::uint32_t accepted, std::uint32_t drafted,
                                     std::uint32_t round_arm, bool explored,
                                     float discount = kAdaptiveDiscount) {
    const std::uint32_t round_k    = adaptive_arm_k(round_arm);
    const std::uint32_t n          = std::min({drafted, accepted + 1U, kAdaptiveMaxHops});
    float hazard[kAdaptiveMaxHops] = {};
    for (std::uint32_t i = 0; i < n; ++i) {
        hazard[i] = adaptive_hop_hazard(rates, state.law, round_arm, i);
    }
    const auto l = static_cast<std::uint32_t>(state.law);
    if (adaptive_arm_is_tree(round_arm) && drafted == round_k && round_k <= kAdaptiveHopTableMaxK) {
        // Tree depth cells learn from every full-depth tree round, not only exploration rounds:
        // a single arm has no cross-k selection effect to remove, and once the tree wins at a
        // batch size it runs on nearly all content there. They decay like the chain cells.
        for (std::uint32_t i = 0; i < kAdaptiveHopTableMaxK; ++i) {
            rates.tree_failures[l][i] *= kAdaptiveCellDiscount;
            rates.tree_trials[l][i] *= kAdaptiveCellDiscount;
        }
        for (std::uint32_t i = 0; i < n; ++i) {
            rates.tree_failures[l][i] += accepted > i ? 0.0f : 1.0f;
            rates.tree_trials[l][i] += 1.0f;
        }
    }
    if (explored && !adaptive_arm_is_tree(round_arm) && round_k != 0 && drafted == round_k &&
        round_k <= kAdaptiveHopTableMaxK) {
        for (std::uint32_t k = 0; k <= kAdaptiveHopTableMaxK; ++k) {
            for (std::uint32_t i = 0; i < kAdaptiveHopTableMaxK; ++i) {
                rates.failures[l][k][i] *= kAdaptiveCellDiscount;
                rates.trials[l][k][i] *= kAdaptiveCellDiscount;
            }
        }
        for (std::uint32_t i = 0; i < kAdaptiveHopTableMaxK; ++i) {
            rates.pooled_failures[l][i] *= kAdaptivePooledDiscount;
            rates.pooled_trials[l][i] *= kAdaptivePooledDiscount;
        }
        for (std::uint32_t i = 0; i < n; ++i) {
            const float x = accepted > i ? 0.0f : 1.0f;
            rates.failures[l][round_k][i] += x;
            rates.trials[l][round_k][i] += 1.0f;
            rates.pooled_failures[l][i] += x;
            rates.pooled_trials[l][i] += 1.0f;
        }
    }
    for (std::uint32_t i = 0; i < kAdaptiveMaxHops; ++i) {
        state.hazard_failures[i] *= discount;
        state.hazard_expected[i] *= discount;
    }
    for (std::uint32_t i = 0; i < n; ++i) {
        state.hazard_failures[i] += accepted > i ? 0.0f : 1.0f;
        state.hazard_expected[i] += hazard[i];
    }
}

inline void adaptive_record_round(AdaptiveDraftState& state, std::uint32_t accepted,
                                  std::uint32_t drafted, std::uint32_t round_k,
                                  AdaptiveHopRates* rates, bool explored) {
    if (rates != nullptr) {
        adaptive_observe_hazards(state, *rates, accepted, drafted, round_k, explored);
    } else {
        adaptive_observe_hops(state, accepted, drafted);
    }
    state.observed += 1;
    if (!explored) { state.rounds_at_k += 1; } // an exploration override is not the live k
    if (round_k < 16) { state.rounds_hist[round_k] += 1; }
}

// One round in kAdaptiveExploreEvery draws a uniform captured arm within cap_k, once every such
// arm has T measured for this batch size, and runs it as a one-round override. Returns nullopt
// for an ordinary round.
//
// A drawn arm whose content-neutral predicted rate is below kAdaptiveExploreBand of the best
// arm's runs only one draw in kAdaptiveDominatedExploreDivisor. The rate is the sum over rows of
// E[Y] from the engine-global hazards with every content factor at 1 (each row keeps its
// sampling law and budget cap), divided by T(arm,C,L). A dominated arm's round costs up to twice
// a short round at C>=8 for k=7; thinning it keeps its T and hazards refreshed, so a bad estimate
// still recovers, at an eighth of the cost. The trigger and the draw depend only on the decision
// counter; the thinning depends on engine-global hazards, round time, sampling laws, budgets and
// length, never on a request's content factors.
inline constexpr float kAdaptiveExploreBand                     = 0.75f;
inline constexpr std::uint32_t kAdaptiveDominatedExploreDivisor = 8;

[[nodiscard]] inline std::optional<std::uint32_t>
adaptive_explore_k(AdaptiveHopRates& rates, std::span<const std::uint32_t> captured_ks,
                   const AdaptiveRoundTimeState& round_time, std::uint32_t cap_k,
                   std::span<const AdaptiveDraftLaw> row_laws,
                   std::span<const std::uint32_t> row_cap, std::uint32_t length_tokens) {
    std::uint32_t candidates[kAdaptiveTBins] = {};
    float rate[kAdaptiveTBins]               = {};
    std::uint32_t count                      = 0;
    float best_rate                          = 0.0f;
    for (std::uint32_t arm : captured_ks) {
        if (adaptive_arm_k(arm) > cap_k || arm >= kAdaptiveTBins) { continue; }
        if (!adaptive_t_measured(round_time, arm)) { return std::nullopt; }
        float t       = 0.0f;
        bool measured = false;
        detail::t_lookup(&round_time, arm, length_tokens, t, measured);
        float e = 0.0f;
        for (std::size_t row = 0; row < row_laws.size(); ++row) {
            const std::uint32_t extent = row < row_cap.size()
                                             ? std::min(adaptive_arm_k(arm), row_cap[row])
                                             : adaptive_arm_k(arm);
            AdaptiveDraftState neutral;
            seed_adaptive_draft_state(neutral, kAdaptiveNoArm, row_laws[row]);
            e += detail::hop_expected_tokens(neutral, rates, arm, extent);
        }
        rate[count]       = measured && t > 0.0f ? e / t : 0.0f;
        best_rate         = std::max(best_rate, rate[count]);
        candidates[count] = arm;
        ++count;
    }
    if (count < 2) { return std::nullopt; }
    const std::uint64_t h = adaptive_explore_hash(rates.decisions++);
    if ((h % kAdaptiveExploreEvery) != 0) { return std::nullopt; }
    const std::uint64_t pick = (h >> 32) % count;
    if (rate[pick] < kAdaptiveExploreBand * best_rate &&
        ((h >> 16) % kAdaptiveDominatedExploreDivisor) != 0) {
        return std::nullopt;
    }
    return candidates[pick];
}

// The arm when its draft window fits cap_k, else the largest captured chain arm that does.
[[nodiscard]] inline std::uint32_t adaptive_clamp_arm(std::span<const std::uint32_t> captured,
                                                      std::uint32_t arm, std::uint32_t cap_k) {
    return detail::clamp_to_budget(captured, arm, cap_k);
}

// Writes the batch's live arm, and whether it is a measurement round, onto every row.
inline void adaptive_assign_live_k(std::span<AdaptiveDraftState*> states,
                                   const AdaptiveBatchKState& batch) {
    for (AdaptiveDraftState* state : states) {
        if (state == nullptr) { continue; }
        if (state->live_k != batch.live_k) { state->rounds_at_k = 0; }
        state->live_k    = batch.live_k;
        state->measuring = batch.measuring;
    }
}

// Round time need not grow smoothly with k: verify routes and tiles change with T=W*C (a C=4
// k=4 round is cheaper than k=3 or k=5). Shorter arms therefore bound nothing about an
// unmeasured arm. Returns the first arm within the cap without fresh evidence (T is
// engine-global per batch size), else argmax E[Y]/T with the switch margin on every arm but
// live_k (kAdaptiveNoArm: no incumbent).
[[nodiscard]] inline std::uint32_t
adaptive_select_k(const AdaptiveDraftConfig& cfg, std::span<const AdaptiveDraftState* const> states,
                  std::span<const std::uint32_t> row_cap, std::uint32_t cap_k,
                  std::uint32_t live_k) {
    if (cfg.captured_ks.empty() || states.empty()) { return cap_k; }
    if (const auto measure = adaptive_unmeasured_arm(cfg.round_time, cfg.captured_ks, cap_k)) {
        return *measure;
    }

    std::optional<std::uint32_t> best;
    float best_s = -1.0f;
    for (std::uint32_t k : cfg.captured_ks) {
        if (adaptive_arm_k(k) > cap_k) { continue; }
        float t       = 0.0f;
        bool measured = false;
        detail::t_lookup(cfg.round_time, k, cfg.length_tokens, t, measured);
        if (!measured) { continue; }
        const float e = detail::row_sum_e(states, row_cap, k, cfg.hop_rates);
        if (!(e > 0.0f)) { continue; }
        const float t_eff =
            t + ((live_k != kAdaptiveNoArm && k != live_k) ? cfg.switch_seconds : 0.0f);
        const float sc = e / t_eff;
        if (sc > best_s) {
            best_s = sc;
            best   = k;
        }
    }
    return best.value_or(cfg.captured_ks.front());
}

[[nodiscard]] inline std::uint32_t
adaptive_select_batch_k(std::span<const AdaptiveDraftState* const> states,
                        std::span<const std::uint32_t> row_k,
                        std::span<const std::uint32_t> captured_ks,
                        const AdaptiveRoundTimeState* round_time, std::uint32_t length_tokens,
                        std::uint32_t live_k, AdaptiveHopRates* rates, float switch_seconds) {
    AdaptiveDraftConfig cfg;
    cfg.captured_ks           = captured_ks;
    cfg.round_time            = round_time;
    cfg.length_tokens         = length_tokens;
    cfg.switch_seconds        = switch_seconds;
    cfg.hop_rates             = rates;
    const std::uint32_t cap_k = adaptive_batch_k(row_k, captured_ks);
    return adaptive_select_k(cfg, states, row_k, cap_k, live_k);
}

// The batch's arm for its next round: a measurement round while an arm within the cap lacks fresh
// evidence, else the selection against the incumbent (none after a measurement round).
[[nodiscard]] inline std::uint32_t
adaptive_batch_next(AdaptiveBatchKState& batch, std::span<const AdaptiveDraftState* const> states,
                    std::span<const std::uint32_t> row_k,
                    std::span<const std::uint32_t> captured_ks,
                    const AdaptiveRoundTimeState* round_time, std::uint32_t length_tokens,
                    AdaptiveHopRates* rates, float switch_seconds) {
    if (const auto measure = adaptive_unmeasured_arm(round_time, captured_ks,
                                                     adaptive_batch_k(row_k, captured_ks))) {
        batch.live_k      = *measure;
        batch.measuring   = true;
        batch.rounds_at_k = 0;
        return batch.live_k;
    }
    const std::uint32_t incumbent = batch.measuring ? kAdaptiveNoArm : batch.live_k;
    const std::uint32_t next      = adaptive_select_batch_k(
        states, row_k, captured_ks, round_time, length_tokens, incumbent, rates, switch_seconds);
    if (incumbent != kAdaptiveNoArm && next == incumbent) {
        batch.rounds_at_k += 1;
    } else {
        batch.live_k      = next;
        batch.rounds_at_k = 0;
    }
    batch.measuring = false;
    return batch.live_k;
}

// A request's first live arm at C=1: a measurement round while an arm within `cap` lacks fresh
// evidence, else the selection with no incumbent.
inline void adaptive_seed_live_k(const AdaptiveDraftConfig& cfg, AdaptiveDraftState& state,
                                 std::uint32_t cap) {
    const auto measure = adaptive_unmeasured_arm(cfg.round_time, cfg.captured_ks, cap);
    if (measure) {
        state.live_k = *measure;
    } else {
        const AdaptiveDraftState* ptr = &state;
        const std::uint32_t row_cap[] = {cap};
        state.live_k =
            adaptive_select_k(cfg, std::span<const AdaptiveDraftState* const>(&ptr, 1),
                              std::span<const std::uint32_t>(row_cap, 1), cap, kAdaptiveNoArm);
    }
    state.measuring   = measure.has_value();
    state.rounds_at_k = 0;
}

inline std::uint32_t adaptive_draft_next(const AdaptiveDraftConfig& cfg, AdaptiveDraftState& state,
                                         std::uint32_t accepted, std::uint32_t drafted,
                                         std::uint32_t budget_extent, std::uint32_t round_k,
                                         bool explored) {
    if (cfg.captured_ks.empty()) { return state.live_k; }
    if (drafted == 0) {
        // A DFlash row that drafts nothing still ages its content factors; the MTP model changes
        // only on observed hops.
        if (cfg.hop_rates != nullptr) {
            adaptive_record_round(state, 0, 0, round_k, cfg.hop_rates, explored);
        }
        return state.live_k == kAdaptiveNoArm ? kAdaptiveNoArm
                                              : std::min(state.live_k, budget_extent);
    }

    adaptive_record_round(state, accepted, drafted, round_k, cfg.hop_rates, explored);

    const AdaptiveDraftState* ptr = &state;
    const std::uint32_t row_cap[] = {budget_extent};
    const std::uint32_t cap_k =
        detail::clamp_to_budget(cfg.captured_ks, budget_extent, budget_extent);
    // A measurement round runs its arm without making it the incumbent of the next selection.
    const auto measure = adaptive_unmeasured_arm(cfg.round_time, cfg.captured_ks, cap_k);
    const std::uint32_t picked =
        measure ? *measure
                : adaptive_select_k(cfg, std::span<const AdaptiveDraftState* const>(&ptr, 1),
                                    std::span<const std::uint32_t>(row_cap, 1), cap_k,
                                    state.measuring ? kAdaptiveNoArm : state.live_k);
    const std::uint32_t next = detail::clamp_to_budget(cfg.captured_ks, picked, budget_extent);
    if (next != state.live_k) {
        state.live_k      = next;
        state.rounds_at_k = 0;
    }
    state.measuring = measure.has_value();
    return state.live_k;
}

} // namespace ninfer::runtime
