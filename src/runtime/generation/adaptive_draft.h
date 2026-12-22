#pragma once

// Host policy for adaptive draft length, with width-dependent DFlash2 and causal DSpark
// chain hazards, tree depths, and the legacy MTP model. No CUDA.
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
// only from exploration rounds. Causal chains use the same model with rho = 1 exactly, learning
// only the pool P_i rather than separate width cells. An exploration round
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
// A request predicts its own hazard of hop i in absolute units: theta_i = (F_i + p_i) /
// (X_i + 1/P_i), and the hazard of an arm's hop i is theta_i * rho, where rho = H/P is that
// arm's hazard ratio to the pooled hazard at the hop. F_i is the request's discounted failures
// and X_i its discounted exposure, the sum of rho over its trials at the ratio in force before
// each round; the prior, one expected failure at P_i, has weight 1/P_i trials and factor p_i, which
// inherits half of the previous hop's departure theta_{i-1}/P_{i-1} - 1. With a constant table
// this equals a content factor of failures over expected failures sum(H) applied to H; keeping
// exposure instead means a move of the engine-global table changes a request's prediction only
// through its prior and rho, never by rescaling the evidence it has accumulated (a move of P after
// one exploration round would otherwise rescale every request at once and could make arm 0 win
// everywhere). Every round the request takes part in decays all hops, including a round in which
// it drafts nothing (arm 0, or no budget), so a hop the picker stops reaching relaxes to its prior;
// otherwise a run of rejections that makes arm 0 win would hold the request there, since arm 0
// produces no observation. A request's evidence only predicts; it never feeds H.
//
// MTP pooled model. MTP drafts autoregressively, so hop i does not depend on k: r_i is a
// discounted Beta, updated only when the prefix reached i, and E[Y] truncates at the first
// unseen hop (the truncation lands on MTP's cheapest arm k=3; counting unseen hops as accepted
// measured 5% slower there at C=1).
//
// Arms. A DFlash arm is a draft window k verified as a chain (arm id k; arm 0 drafts nothing and
// verifies only the root) or, for the packed
// best-first draft tree, arm id kAdaptiveTreeArmBase + k. A tree round accepts the deepest
// target-licensed root path, so its depth hazard H_tree[law][i] is learned from full tree rounds
// and shrinks toward the chain hazard of the same block length. Chain and
// tree arms share the request's hazard evidence. Which arm wins at a batch size is learned:
// round time differs by batch size and the tree's extra verify tokens are cheap only while the
// packed verify stays memory-bound.
//
// Round time. Each batch size C keeps an exponentially forgetting least-squares table, a cell per
// arm: T(arm,C,L) = a_{C,arm} + c_C L (shared slope over context length L, per-arm intercept).
// Every round at a batch size discounts every cell of its table by kAdaptiveTimeDiscount, so a
// cell's weight says how recent its evidence is; a cell below kAdaptiveTimeFreshWeight has
// expired. A cell with weight at least kAdaptiveTimeMeasuredWeight is Measured. A fresh cell
// below it (one sample's worth) is Provisional and may not exclude an arm that the batch size's
// own line through its other cells predicts faster. By default its second sample keeps the
// smaller of the two (delays are one-sided). A target that filters those delays can retain
// both samples and use a bounded context fit: require enough within-arm evidence for a slope
// and interpolate only within each cell's observed lengths. An arm without a fresh cell uses
// its offline Prior if available. Priors
// are constant fallbacks, never samples in either live regression. Otherwise the arm is Modelled
// from the evidence of every batch size: an unweighted least-squares line T = alpha + beta v
// through the batch size's fresh drafting chain cells, v = k + 1 verify tokens per row (round time
// is close to linear in verify tokens at a fixed batch size); without two such cells, the nearest
// batch size with a line (ties to the larger) evaluated at the same total verify tokens C v / C',
// shifted by the residual of this batch size's one fresh drafting chain cell when it has one.
// Arm 0 takes the line at v = 1 minus the tracked drafter pass that it skips. Selection divides by
// a Modelled value times (1 - kAdaptiveTimeOptimismSigmas sigma), sigma the root mean square of
// the model's recent relative errors against the rounds that followed its predictions, so an arm
// runs without measurement exactly when the model cannot exclude that it is the best, and its
// measurement then replaces the prediction. A target whose round time is not smooth in k keeps a
// large sigma and measures every competitive arm. An arm nothing models (no batch size has a line
// yet, or a tree arm without a fresh cell) is Unknown and runs first, in bootstrap order: the
// smallest drafting chain arm within the cap, then the largest (two cells that bracket the
// others), then the rest in arm order. A cold engine therefore runs two forced rounds, a new batch
// size none, and an expired cell falls back to its prior or the model. Then argmax E[Y]/T, where
// E[Y] sums every row's expected published tokens (a row whose cap allows no draft still publishes
// its root). An arm chosen with a Prior or Measured time can be the next incumbent. Every arm but
// the incumbent has the Program's switch margin added to its T, a hysteresis against changing arms
// on a coin-flip lead that each Program sizes to what changing arms costs it and to its round
// times. Ties keep the smaller arm id.

#include "ninfer/types.h"

#include <algorithm>
#include <array>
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
// More than one full batch (twelve rows), so a single exploration round cannot outweigh the prior.
inline constexpr float kAdaptivePooledHazardTrials = 16.0f;
inline constexpr float kAdaptiveBlockRatioPrior    = 64.0f; // expected failures
inline constexpr float kAdaptiveCellPriorTrials    = 256.0f;
inline constexpr float kAdaptiveCellDiscount       = 1.0f - 1.0f / 8192.0f;
inline constexpr float kAdaptivePooledDiscount     = 1.0f - 1.0f / 1024.0f;
// The tree arm has one depth cell per hop and no cross-k pooling, so it leaves the chain prior
// on less evidence than a chain cell.
inline constexpr float kAdaptiveTreePriorTrials = 16.0f;
// Per round at a batch size; one observation expires after about 710 further rounds there.
inline constexpr double kAdaptiveTimeDiscount    = 1.0 - 1.0 / 512.0;
inline constexpr double kAdaptiveTimeFreshWeight = 0.25;
// Round-time model (see the header). The prior error, one pseudo-residual of 10%, lies above the
// worst leave-one-out error measured on Qwen4-35B-A3B (6-8%), so a cold engine starts with a
// +-20% band; the decay keeps a memory of about ten residuals.
inline constexpr double kAdaptiveTimeMeasuredWeight  = 1.5;
inline constexpr double kAdaptiveTimeModelPriorError = 0.10;
inline constexpr double kAdaptiveTimeModelErrorDecay = 0.9;
inline constexpr double kAdaptiveTimeOptimismSigmas  = 2.0;
inline constexpr double kAdaptiveTimeOptimismFloor   = 0.5;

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

enum class AdaptiveChainHazards : std::uint8_t { WidthDependent, Causal };

// Engine-global hop hazards learned from exploration rounds (see the header). Width-dependent
// blocks above kAdaptiveHopTableMaxK share its row. Causal chains use only the pooled cells.
struct AdaptiveHopRates {
    AdaptiveChainHazards chain = AdaptiveChainHazards::WidthDependent;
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
    // live_k still needs timing confirmation, so it is not the incumbent of the next selection.
    bool measuring                = false;
    std::uint32_t rounds_at_k     = 0;
    std::uint32_t observed        = 0;
    float alpha[kAdaptiveMaxHops] = {};
    float beta[kAdaptiveMaxHops]  = {};
    std::uint16_t r_seen          = 0;
    std::uint64_t rounds_hist[16] = {};
    AdaptiveDraftLaw law          = AdaptiveDraftLaw::Greedy;
    // Discounted failures and exposure (sum of the hazard ratio rho) per hop (see the header).
    float hazard_failures[kAdaptiveMaxHops] = {};
    float hazard_exposure[kAdaptiveMaxHops] = {};
};

enum class AdaptiveContextFit : std::uint8_t { Extrapolating, Bounded };

// Exponentially forgetting least-squares statistics per arm: n is the discounted observation
// weight, Sxx/Sxy the discounted centred sums. Double keeps L^2 at long contexts exact enough.
struct AdaptiveRoundTimeState {
    struct ContextRange {
        std::uint32_t min_tokens = 0;
        std::uint32_t max_tokens = 0;
    };

    AdaptiveContextFit context_fit = AdaptiveContextFit::Extrapolating;
    // Bounded fits track the lengths observed since each live cell last restarted.
    std::array<ContextRange, kAdaptiveTBins> context_ranges{};
    double n[kAdaptiveTBins]      = {};
    double mean_L[kAdaptiveTBins] = {};
    double mean_T[kAdaptiveTBins] = {};
    double Sxx[kAdaptiveTBins]    = {};
    double Sxy[kAdaptiveTBins]    = {};
    // Offline timings are fallbacks only, never observations in either live regression.
    double prior_seconds[kAdaptiveTBins] = {};
};

// Round-time evidence of one Program: one table per batch size (index rows - 1), the model's
// tracked relative error and the drafter pass that arm 0 skips. Engine state, never request or
// continuation state.
struct AdaptiveRoundTimeModel {
    std::array<AdaptiveRoundTimeState, kMaximumConcurrency> by_batch{};
    // Exponentially weighted squared relative error of Modelled estimates against the rounds that
    // followed them, and its weight.
    double residual_sq_sum = kAdaptiveTimeModelPriorError * kAdaptiveTimeModelPriorError;
    double residual_weight = 1.0;
    // Exponentially weighted (own line at one verify token per row) - (arm-0 round), seconds,
    // and its weight.
    double drafter_seconds_sum = 0.0;
    double drafter_weight      = 0.0;
};

enum class AdaptiveTimeSource : std::uint8_t { Unknown, Prior, Modelled, Provisional, Measured };

struct AdaptiveTimeEstimate {
    float seconds             = 0.0f; // point estimate
    float optimistic_seconds  = 0.0f; // what selection divides by
    AdaptiveTimeSource source = AdaptiveTimeSource::Unknown;
};

struct AdaptiveBatchKState {
    std::uint32_t live_k = kAdaptiveNoArm;
    // live_k still needs timing confirmation, so it is not the incumbent of the next selection.
    bool measuring            = false;
    std::uint32_t rounds_at_k = 0;
};

struct AdaptiveDraftConfig {
    std::span<const std::uint32_t> captured_ks;
    // The Program's round-time model; the batch size is the number of rows selected over.
    const AdaptiveRoundTimeModel* round_time = nullptr;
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
    if (rates.chain == AdaptiveChainHazards::Causal) {
        return adaptive_pooled_hazard(rates, law, hop);
    }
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

// rho: an arm's hop-i hazard over the pooled hazard of the hop its block length reads.
[[nodiscard]] inline float adaptive_hop_ratio(const AdaptiveHopRates& rates, AdaptiveDraftLaw law,
                                              std::uint32_t arm, std::uint32_t hop) {
    if (rates.chain == AdaptiveChainHazards::Causal && !adaptive_arm_is_tree(arm)) { return 1.0F; }
    const std::uint32_t kk = std::clamp(adaptive_arm_k(arm), 1U, kAdaptiveHopTableMaxK);
    return adaptive_hop_hazard(rates, law, arm, hop) /
           adaptive_pooled_hazard(rates, law, std::min(hop, kk - 1U));
}

[[nodiscard]] inline std::uint64_t adaptive_explore_hash(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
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

// The request's hop-i hazard at ratio 1 (theta_i in the header), given the pooled hazard P of
// that hop and the inherited prior factor.
[[nodiscard]] inline float request_hazard(const AdaptiveDraftState& state, std::uint32_t i,
                                          float pooled, float prior) {
    return (state.hazard_failures[i] + kAdaptiveHazardPrior * prior) /
           (state.hazard_exposure[i] + kAdaptiveHazardPrior / pooled);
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
        const float pooled = adaptive_pooled_hazard(rates, state.law, i);
        const float theta  = request_hazard(state, i, pooled, prior);
        run *= std::clamp(1.0f - theta * adaptive_hop_ratio(rates, state.law, arm, i), 0.0f,
                          kAdaptiveMaxHopRate);
        e += run;
        prior = 1.0f + kAdaptiveHazardInherit * (theta / pooled - 1.0f);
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
    // Require at least four recent observations and a weighted RMS length spread of 128
    // tokens for a bounded fit. Nearby decode steps mostly distinguish timing noise, not
    // the cost of a longer context. Use within-arm spread so width changes cannot qualify.
    constexpr double kMinWeight       = 3.5;
    constexpr double kMinSpreadTokens = 128.0;
    const bool bounded                = st.context_fit == AdaptiveContextFit::Bounded;
    double sxx                        = 0.0;
    double sxy                        = 0.0;
    for (std::uint32_t arm = 0; arm < kAdaptiveTBins; ++arm) {
        const double weight = st.n[arm];
        if (bounded ? weight >= kMinWeight &&
                          st.Sxx[arm] >= weight * kMinSpreadTokens * kMinSpreadTokens
                    : weight > kAdaptiveTimeMeasuredWeight) {
            sxx += st.Sxx[arm];
            sxy += st.Sxy[arm];
        }
    }
    if (!(sxx > 1.0)) { return 0.0; }
    return sxy / sxx;
}

[[nodiscard]] inline bool cell_fresh(const AdaptiveRoundTimeState& st, std::uint32_t arm) {
    return arm < kAdaptiveTBins && st.n[arm] >= kAdaptiveTimeFreshWeight;
}

[[nodiscard]] inline bool cell_measured(const AdaptiveRoundTimeState& st, std::uint32_t arm) {
    return arm < kAdaptiveTBins && st.n[arm] >= kAdaptiveTimeMeasuredWeight;
}

// Move the cell mean along the supported shared slope; a bounded fit only interpolates over
// lengths this arm observed. Keep the mean if the prediction is nonpositive.
[[nodiscard]] inline double cell_seconds(const AdaptiveRoundTimeState& st, std::uint32_t arm,
                                         std::uint32_t length_tokens) {
    if (arm >= kAdaptiveTBins || !(st.n[arm] > 0.0)) { return 0.0; }
    if (st.context_fit == AdaptiveContextFit::Bounded) {
        const auto& range = st.context_ranges[arm];
        if (range.min_tokens == range.max_tokens) { return st.mean_T[arm]; }
        length_tokens = std::clamp(length_tokens, range.min_tokens, range.max_tokens);
    }
    const double t =
        st.mean_T[arm] + pooled_slope(st) * (static_cast<double>(length_tokens) - st.mean_L[arm]);
    return t > 0.0 ? t : st.mean_T[arm];
}

// Verify tokens per row of chain arm k.
[[nodiscard]] constexpr double verify_tokens(std::uint32_t k) noexcept {
    return static_cast<double>(k) + 1.0;
}

struct TimeLine {
    double intercept = 0.0;
    double slope     = 0.0;

    [[nodiscard]] double at(double v) const noexcept { return intercept + slope * v; }
};

// Unweighted least squares T = alpha + beta v through a table's fresh drafting chain cells at
// length L, without `exclude`; nullopt below two cells. Unweighted: the line's misfit (2-3% on
// Qwen4-35B-A3B) dominates a cell's sampling error, so cells are about equally informative.
[[nodiscard]] inline std::optional<TimeLine> own_line(const AdaptiveRoundTimeState& st,
                                                      std::uint32_t length_tokens,
                                                      std::uint32_t exclude = kAdaptiveNoArm) {
    double sum_v  = 0.0;
    double sum_t  = 0.0;
    double sum_vv = 0.0;
    double sum_vt = 0.0;
    double cells  = 0.0;
    for (std::uint32_t arm = 1; arm < kAdaptiveTreeArmBase; ++arm) {
        if (arm == exclude || !cell_fresh(st, arm)) { continue; }
        const double t = cell_seconds(st, arm, length_tokens);
        if (!(t > 0.0)) { continue; }
        const double v = verify_tokens(arm);
        sum_v += v;
        sum_t += t;
        sum_vv += v * v;
        sum_vt += v * t;
        cells += 1.0;
    }
    if (cells < 2.0) { return std::nullopt; }
    const double sxx = sum_vv - sum_v * sum_v / cells;
    if (!(sxx > 0.0)) { return std::nullopt; }
    const double slope = (sum_vt - sum_v * sum_t / cells) / sxx;
    return TimeLine{.intercept = (sum_t - slope * sum_v) / cells, .slope = slope};
}

// The Modelled seconds of a chain arm at `rows` rows (see the header); 0 when nothing models it.
[[nodiscard]] inline double modelled_seconds(const AdaptiveRoundTimeModel& model,
                                             std::uint32_t rows, std::uint32_t arm,
                                             std::uint32_t length_tokens) {
    if (adaptive_arm_is_tree(arm)) { return 0.0; }
    const AdaptiveRoundTimeState& own = model.by_batch[rows - 1];
    const double v                    = verify_tokens(arm);
    double t                          = 0.0;
    if (const auto line = own_line(own, length_tokens)) {
        t = line->at(v);
    } else {
        std::optional<TimeLine> near;
        double scale = 0.0;
        for (std::uint32_t d = 1; d < kMaximumConcurrency && !near; ++d) {
            for (const std::uint32_t other : {rows + d, rows > d ? rows - d : 0U}) {
                if (other == 0 || other > kMaximumConcurrency) { continue; }
                near = own_line(model.by_batch[other - 1], length_tokens);
                if (near) {
                    scale = static_cast<double>(rows) / static_cast<double>(other);
                    break;
                }
            }
        }
        if (!near) { return 0.0; }
        t = near->at(v * scale);
        // Without its own line the batch size has at most one fresh drafting chain cell: anchor
        // the transferred line on it.
        for (std::uint32_t cell = 1; cell < kAdaptiveTreeArmBase; ++cell) {
            if (cell_fresh(own, cell)) {
                t += cell_seconds(own, cell, length_tokens) - near->at(verify_tokens(cell) * scale);
                break;
            }
        }
    }
    if (arm == 0 && model.drafter_weight > 0.0) {
        t -= model.drafter_seconds_sum / model.drafter_weight;
    }
    return t > 0.0 ? t : 0.0;
}

// Records one round in a table: every cell decays by one round, then the round joins its cell;
// an expired cell restarts from it. An extrapolating fit keeps the faster confirmation sample
// (at its own length); a bounded fit retains both live samples.
inline void observe_cell(AdaptiveRoundTimeState& st, std::uint32_t arm, double seconds,
                         std::uint32_t length_tokens) {
    for (std::uint32_t bin = 0; bin < kAdaptiveTBins; ++bin) {
        st.n[bin] *= kAdaptiveTimeDiscount;
        st.Sxx[bin] *= kAdaptiveTimeDiscount;
        st.Sxy[bin] *= kAdaptiveTimeDiscount;
    }
    const double L = static_cast<double>(length_tokens);
    if (!(st.n[arm] >= kAdaptiveTimeFreshWeight)) {
        st.n[arm]      = 1.0;
        st.mean_L[arm] = L;
        st.mean_T[arm] = seconds;
        st.Sxx[arm]    = 0.0;
        st.Sxy[arm]    = 0.0;
        if (st.context_fit == AdaptiveContextFit::Bounded) {
            st.context_ranges[arm] = {length_tokens, length_tokens};
        }
        return;
    }
    if (st.context_fit == AdaptiveContextFit::Bounded) {
        auto& range      = st.context_ranges[arm];
        range.min_tokens = std::min(range.min_tokens, length_tokens);
        range.max_tokens = std::max(range.max_tokens, length_tokens);
    } else if (st.n[arm] < kAdaptiveTimeMeasuredWeight) {
        if (seconds < cell_seconds(st, arm, length_tokens)) {
            st.mean_L[arm] = L;
            st.mean_T[arm] = seconds;
        }
        st.n[arm]   = 2.0;
        st.Sxx[arm] = 0.0;
        st.Sxy[arm] = 0.0;
        return;
    }
    // Exponentially weighted Welford update on the discounted weight.
    st.n[arm] += 1.0;
    const double dL = L - st.mean_L[arm];
    const double dT = seconds - st.mean_T[arm];
    st.mean_L[arm] += dL / st.n[arm];
    st.mean_T[arm] += dT / st.n[arm];
    st.Sxx[arm] += dL * (L - st.mean_L[arm]);
    st.Sxy[arm] += dL * (seconds - st.mean_T[arm]);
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

// A measured time in seconds from a bounded fit whose live observations cover the queried
// context. Point ranges support only their observed length; do not use clamped endpoints.
[[nodiscard]] inline std::optional<double>
adaptive_measured_time_at_context(const AdaptiveRoundTimeModel& model, std::uint32_t rows,
                                  std::uint32_t arm, std::uint32_t length_tokens) {
    if (rows == 0 || rows > kMaximumConcurrency) { return std::nullopt; }
    const auto& table = model.by_batch[rows - 1];
    if (table.context_fit != AdaptiveContextFit::Bounded || !detail::cell_measured(table, arm)) {
        return std::nullopt;
    }
    const auto& range = table.context_ranges[arm];
    if (length_tokens < range.min_tokens || length_tokens > range.max_tokens) {
        return std::nullopt;
    }
    return detail::cell_seconds(table, arm, length_tokens);
}

// The round-time estimate of `arm` at `rows` rows and context length L (see the header).
[[nodiscard]] inline AdaptiveTimeEstimate adaptive_round_time(const AdaptiveRoundTimeModel& model,
                                                              std::uint32_t rows, std::uint32_t arm,
                                                              std::uint32_t length_tokens) {
    AdaptiveTimeEstimate estimate;
    if (rows == 0 || rows > kMaximumConcurrency || arm >= kAdaptiveTBins) { return estimate; }
    const AdaptiveRoundTimeState& table = model.by_batch[rows - 1];
    if (detail::cell_fresh(table, arm)) {
        const double t = detail::cell_seconds(table, arm, length_tokens);
        if (t > 0.0) {
            estimate.seconds            = static_cast<float>(t);
            estimate.optimistic_seconds = estimate.seconds;
            if (detail::cell_measured(table, arm)) {
                estimate.source = AdaptiveTimeSource::Measured;
                return estimate;
            }
            estimate.source = AdaptiveTimeSource::Provisional;
            if (arm > 0 && !adaptive_arm_is_tree(arm)) {
                if (const auto line = detail::own_line(table, length_tokens, arm)) {
                    const double modelled = line->at(detail::verify_tokens(arm));
                    if (modelled > 0.0 && modelled < t) {
                        estimate.optimistic_seconds = static_cast<float>(modelled);
                    }
                }
            }
            return estimate;
        }
    }
    if (table.prior_seconds[arm] > 0.0) {
        estimate.seconds            = static_cast<float>(table.prior_seconds[arm]);
        estimate.optimistic_seconds = estimate.seconds;
        estimate.source             = AdaptiveTimeSource::Prior;
        return estimate;
    }
    const double t = detail::modelled_seconds(model, rows, arm, length_tokens);
    if (!(t > 0.0)) { return estimate; }
    const double sigma          = std::sqrt(model.residual_sq_sum / model.residual_weight);
    estimate.seconds            = static_cast<float>(t);
    estimate.optimistic_seconds = static_cast<float>(
        t * std::max(1.0 - kAdaptiveTimeOptimismSigmas * sigma, kAdaptiveTimeOptimismFloor));
    estimate.source = AdaptiveTimeSource::Modelled;
    return estimate;
}

// Keep each batch size on a common cache profile. Only incumbent observations can establish
// it, so a speculative probe cannot set its own comparison baseline.
struct AdaptiveTailTiming {
    std::optional<double> baseline_misses_per_column;

    [[nodiscard]] float normalize(float seconds, std::uint32_t columns, std::uint64_t misses,
                                  float seconds_per_miss, bool incumbent) noexcept {
        const auto width = static_cast<double>(columns);
        const auto count = static_cast<double>(misses);
        if (columns == 0) { return seconds; }
        if (!baseline_misses_per_column && incumbent) {
            baseline_misses_per_column = count / width;
        }
        if (!baseline_misses_per_column) { return seconds; }
        const auto correction = (count - *baseline_misses_per_column * width) * seconds_per_miss;
        const double bound    = 0.25 * static_cast<double>(seconds);
        return seconds - static_cast<float>(std::clamp(correction, -bound, bound));
    }
};

// Use the offline timing until the arm has a fresh live sample. In particular, an
// unobserved arm has no live context-length intercept to which a pooled slope could apply.
inline void adaptive_seed_time(AdaptiveRoundTimeState& table, std::uint32_t arm,
                               double seconds) noexcept {
    table.prior_seconds[arm] = seconds;
}

// A new turn keeps only a fraction of the preceding turn's content evidence, not its sampling
// statistics. A sampler change starts with the law's own pool instead.
[[nodiscard]] inline AdaptiveDraftState adaptive_turn_prior(const AdaptiveDraftState& previous,
                                                            AdaptiveDraftLaw law) noexcept {
    AdaptiveDraftState next;
    next.law = law;
    if (previous.law == law) {
        for (std::uint32_t hop = 0; hop < kAdaptiveMaxHops; ++hop) {
            next.hazard_failures[hop] = 0.25F * previous.hazard_failures[hop];
            next.hazard_exposure[hop] = 0.25F * previous.hazard_exposure[hop];
        }
    }
    return next;
}

enum class AdaptiveTimingSample : std::uint8_t {
    Clean,
    KvCopyOverlap,
    GraphPreparation,
    Clamped,
    DiskStall
};

// Only clean replays fit the round-time model. Keep arm 0 eligible: against the batch's own
// line its replay can also measure the cost of the drafter pass.
inline void adaptive_observe_round_time(AdaptiveRoundTimeModel& model, std::uint32_t rows,
                                        std::uint32_t arm, float seconds,
                                        std::uint32_t length_tokens,
                                        AdaptiveTimingSample sample = AdaptiveTimingSample::Clean) {
    if (sample != AdaptiveTimingSample::Clean || rows == 0 || rows > kMaximumConcurrency ||
        arm >= kAdaptiveTBins || !(seconds > 0.0f)) {
        return;
    }
    const double measured = static_cast<double>(seconds);
    const auto before     = adaptive_round_time(model, rows, arm, length_tokens);
    if (before.source == AdaptiveTimeSource::Modelled) {
        const double residual = measured / static_cast<double>(before.seconds) - 1.0;
        model.residual_sq_sum =
            kAdaptiveTimeModelErrorDecay * model.residual_sq_sum + residual * residual;
        model.residual_weight = kAdaptiveTimeModelErrorDecay * model.residual_weight + 1.0;
    }
    AdaptiveRoundTimeState& table = model.by_batch[rows - 1];
    if (arm == 0) {
        if (const auto line = detail::own_line(table, length_tokens)) {
            model.drafter_seconds_sum = kAdaptiveTimeModelErrorDecay * model.drafter_seconds_sum +
                                        line->at(detail::verify_tokens(0)) - measured;
            model.drafter_weight      = kAdaptiveTimeModelErrorDecay * model.drafter_weight + 1.0;
        }
    }
    detail::observe_cell(table, arm, measured, length_tokens);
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

// Hop i is a trial only when hops < i were accepted. The request's sums decay every round and
// accumulate failures and the hazard ratio rho in force before the round. An exploration round
// whose row drafted the full block also counts its trials in the global table.
inline void adaptive_observe_hazards(AdaptiveDraftState& state, AdaptiveHopRates& rates,
                                     std::uint32_t accepted, std::uint32_t drafted,
                                     std::uint32_t round_arm, bool explored,
                                     float discount = kAdaptiveDiscount) {
    const std::uint32_t round_k   = adaptive_arm_k(round_arm);
    const std::uint32_t n         = std::min({drafted, accepted + 1U, kAdaptiveMaxHops});
    float ratio[kAdaptiveMaxHops] = {};
    for (std::uint32_t i = 0; i < n; ++i) {
        ratio[i] = adaptive_hop_ratio(rates, state.law, round_arm, i);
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
        if (rates.chain == AdaptiveChainHazards::WidthDependent) {
            for (std::uint32_t k = 0; k <= kAdaptiveHopTableMaxK; ++k) {
                for (std::uint32_t i = 0; i < kAdaptiveHopTableMaxK; ++i) {
                    rates.failures[l][k][i] *= kAdaptiveCellDiscount;
                    rates.trials[l][k][i] *= kAdaptiveCellDiscount;
                }
            }
        }
        for (std::uint32_t i = 0; i < kAdaptiveHopTableMaxK; ++i) {
            rates.pooled_failures[l][i] *= kAdaptivePooledDiscount;
            rates.pooled_trials[l][i] *= kAdaptivePooledDiscount;
        }
        for (std::uint32_t i = 0; i < n; ++i) {
            const float x = accepted > i ? 0.0f : 1.0f;
            if (rates.chain == AdaptiveChainHazards::WidthDependent) {
                rates.failures[l][round_k][i] += x;
                rates.trials[l][round_k][i] += 1.0f;
            }
            rates.pooled_failures[l][i] += x;
            rates.pooled_trials[l][i] += 1.0f;
        }
    }
    for (std::uint32_t i = 0; i < kAdaptiveMaxHops; ++i) {
        state.hazard_failures[i] *= discount;
        state.hazard_exposure[i] *= discount;
    }
    for (std::uint32_t i = 0; i < n; ++i) {
        state.hazard_failures[i] += accepted > i ? 0.0f : 1.0f;
        state.hazard_exposure[i] += ratio[i];
    }
}

enum class AdaptiveRoundRole : std::uint8_t { Selected, PoolProbe, TimingProbe };

inline void adaptive_record_round(AdaptiveDraftState& state, std::uint32_t accepted,
                                  std::uint32_t drafted, std::uint32_t round_k,
                                  AdaptiveHopRates* rates, AdaptiveRoundRole role) {
    if (rates != nullptr) {
        adaptive_observe_hazards(state, *rates, accepted, drafted, round_k,
                                 role == AdaptiveRoundRole::PoolProbe);
    } else {
        adaptive_observe_hops(state, accepted, drafted);
    }
    state.observed += 1;
    if (role == AdaptiveRoundRole::Selected) { state.rounds_at_k += 1; }
    if (round_k < 16) { state.rounds_hist[round_k] += 1; }
}

inline void adaptive_record_round(AdaptiveDraftState& state, std::uint32_t accepted,
                                  std::uint32_t drafted, std::uint32_t round_k,
                                  AdaptiveHopRates* rates, bool explored) {
    adaptive_record_round(state, accepted, drafted, round_k, rates,
                          explored ? AdaptiveRoundRole::PoolProbe : AdaptiveRoundRole::Selected);
}

// One round in kAdaptiveExploreEvery draws a uniform captured arm within cap_k and runs it as a
// one-round override. Returns nullopt for an ordinary round.
//
// A drawn arm whose content-neutral predicted rate is below kAdaptiveExploreBand of the best
// arm's runs only one draw in kAdaptiveDominatedExploreDivisor. The rate is the sum over rows of
// E[Y] from the engine-global hazards with no request evidence (each row keeps its
// sampling law and budget cap), divided by the point estimate of T(arm,C,L); an Unknown arm is
// never thinned. The batch size is the number of rows. A dominated arm's round costs up to twice
// a short round at C>=8 for k=7; thinning it keeps its T and hazards refreshed, so a bad estimate
// still recovers, at an eighth of the cost. The trigger and the draw depend only on the decision
// counter; the thinning depends on engine-global hazards, round time, sampling laws, budgets and
// length, never on a request's evidence.
inline constexpr float kAdaptiveExploreBand                     = 0.75f;
inline constexpr std::uint32_t kAdaptiveDominatedExploreDivisor = 8;

[[nodiscard]] inline std::optional<std::uint32_t>
adaptive_explore_k(AdaptiveHopRates& rates, std::span<const std::uint32_t> captured_ks,
                   const AdaptiveRoundTimeModel& round_time, std::uint32_t cap_k,
                   std::span<const AdaptiveDraftLaw> row_laws,
                   std::span<const std::uint32_t> row_cap, std::uint32_t length_tokens) {
    std::uint32_t candidates[kAdaptiveTBins] = {};
    float rate[kAdaptiveTBins]               = {};
    bool timed[kAdaptiveTBins]               = {};
    std::uint32_t count                      = 0;
    float best_rate                          = 0.0f;
    const auto rows                          = static_cast<std::uint32_t>(row_laws.size());
    for (std::uint32_t arm : captured_ks) {
        if (adaptive_arm_k(arm) > cap_k || arm >= kAdaptiveTBins) { continue; }
        const auto t = adaptive_round_time(round_time, rows, arm, length_tokens);
        float e      = 0.0f;
        for (std::size_t row = 0; row < row_laws.size(); ++row) {
            const std::uint32_t extent = row < row_cap.size()
                                             ? std::min(adaptive_arm_k(arm), row_cap[row])
                                             : adaptive_arm_k(arm);
            AdaptiveDraftState neutral;
            seed_adaptive_draft_state(neutral, kAdaptiveNoArm, row_laws[row]);
            e += detail::hop_expected_tokens(neutral, rates, arm, extent);
        }
        timed[count] = t.source != AdaptiveTimeSource::Unknown;
        rate[count]  = timed[count] ? e / t.seconds : 0.0f;
        if (timed[count]) { best_rate = std::max(best_rate, rate[count]); }
        candidates[count] = arm;
        ++count;
    }
    if (count < 2) { return std::nullopt; }
    const std::uint64_t h = adaptive_explore_hash(rates.decisions++);
    if ((h % kAdaptiveExploreEvery) != 0) { return std::nullopt; }
    const auto pick = (h >> 32) % count;
    if (timed[pick] && rate[pick] < kAdaptiveExploreBand * best_rate &&
        ((h >> 16) % kAdaptiveDominatedExploreDivisor) != 0) {
        return std::nullopt;
    }
    return candidates[pick];
}

struct AdaptiveChainProbe {
    std::uint32_t arm;
    AdaptiveRoundRole role;
};

// Split the probe opportunities between uniform calibration and adjacent timing probes. The
// calibration draw does not use the incumbent, request evidence, or online time estimates.
// Chain arms are distinct and ordered; if no neighbor fits, skip the timing probe.
[[nodiscard]] inline std::optional<AdaptiveChainProbe>
adaptive_probe_chain(AdaptiveHopRates& rates, std::span<const std::uint32_t> arms,
                     std::uint32_t cap_k, std::uint32_t incumbent) {
    const auto h = adaptive_explore_hash(rates.decisions++);
    if (h % kAdaptiveExploreEvery != 0) { return std::nullopt; }
    const bool train_pool = ((h >> 16) & 1U) == 0;
    std::array<std::uint32_t, kAdaptiveTBins> candidates{};
    std::size_t n = 0;
    for (const auto arm : arms) {
        if (arm > cap_k ||
            (train_pool ? arm == 0 : (arm + 1U != incumbent && arm != incumbent + 1U))) {
            continue;
        }
        candidates.at(n++) = arm;
    }
    if (n == 0) { return std::nullopt; }
    return AdaptiveChainProbe{.arm  = candidates.at((h >> 32) % n),
                              .role = train_pool ? AdaptiveRoundRole::PoolProbe
                                                 : AdaptiveRoundRole::TimingProbe};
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

namespace detail {

struct ArmChoice {
    std::uint32_t arm = 0;
    // The round has no incumbency in the next selection while its timing needs confirmation.
    bool measuring = false;
};

// The decision rule of the header over the captured arms within cap_k, at states.size() rows:
// the first Unknown arm in bootstrap order, else argmax E[Y] / (optimistic T + the switch margin
// for every arm but live_k; kAdaptiveNoArm: no incumbent).
[[nodiscard]] inline ArmChoice choose_arm(const AdaptiveDraftConfig& cfg,
                                          std::span<const AdaptiveDraftState* const> states,
                                          std::span<const std::uint32_t> row_cap,
                                          std::uint32_t cap_k, std::uint32_t live_k) {
    if (cfg.captured_ks.empty() || states.empty()) { return {.arm = cap_k}; }
    const auto rows = static_cast<std::uint32_t>(states.size());
    AdaptiveTimeEstimate times[kAdaptiveTBins];
    std::optional<std::uint32_t> smallest_chain;
    std::optional<std::uint32_t> largest_chain;
    std::optional<std::uint32_t> first_unknown;
    for (const std::uint32_t arm : cfg.captured_ks) {
        if (adaptive_arm_k(arm) > cap_k || arm >= kAdaptiveTBins) { continue; }
        if (cfg.round_time != nullptr) {
            times[arm] = adaptive_round_time(*cfg.round_time, rows, arm, cfg.length_tokens);
        }
        if (arm > 0 && !adaptive_arm_is_tree(arm)) {
            if (!smallest_chain || arm < *smallest_chain) { smallest_chain = arm; }
            if (!largest_chain || arm > *largest_chain) { largest_chain = arm; }
        }
        if (times[arm].source == AdaptiveTimeSource::Unknown && !first_unknown) {
            first_unknown = arm;
        }
    }
    if (first_unknown) {
        for (const auto bracket : {smallest_chain, largest_chain}) {
            if (bracket && times[*bracket].source == AdaptiveTimeSource::Unknown) {
                return {.arm = *bracket, .measuring = true};
            }
        }
        return {.arm = *first_unknown, .measuring = true};
    }

    std::optional<std::uint32_t> best;
    float best_s = -1.0f;
    for (const std::uint32_t arm : cfg.captured_ks) {
        if (adaptive_arm_k(arm) > cap_k || arm >= kAdaptiveTBins) { continue; }
        const float e = row_sum_e(states, row_cap, arm, cfg.hop_rates);
        if (!(e > 0.0f)) { continue; }
        const float t_eff =
            times[arm].optimistic_seconds +
            ((live_k != kAdaptiveNoArm && arm != live_k) ? cfg.switch_seconds : 0.0f);
        const float sc = e / t_eff;
        if (sc > best_s) {
            best_s = sc;
            best   = arm;
        }
    }
    if (!best) { return {.arm = cfg.captured_ks.front()}; }
    const auto source = times[*best].source;
    return {.arm = *best,
            .measuring =
                source != AdaptiveTimeSource::Measured && source != AdaptiveTimeSource::Prior};
}

} // namespace detail

// Round time need not grow smoothly with k: verify routes and tiles change with T=W*C (a C=4
// k=4 round is cheaper than k=3 or k=5), which the model's error band and Provisional cells
// absorb (see the header). Returns the arm the decision rule selects at states.size() rows.
[[nodiscard]] inline std::uint32_t
adaptive_select_k(const AdaptiveDraftConfig& cfg, std::span<const AdaptiveDraftState* const> states,
                  std::span<const std::uint32_t> row_cap, std::uint32_t cap_k,
                  std::uint32_t live_k) {
    return detail::choose_arm(cfg, states, row_cap, cap_k, live_k).arm;
}

[[nodiscard]] inline std::uint32_t
adaptive_select_batch_k(std::span<const AdaptiveDraftState* const> states,
                        std::span<const std::uint32_t> row_k,
                        std::span<const std::uint32_t> captured_ks,
                        const AdaptiveRoundTimeModel* round_time, std::uint32_t length_tokens,
                        std::uint32_t live_k, AdaptiveHopRates* rates, float switch_seconds) {
    AdaptiveDraftConfig cfg;
    cfg.captured_ks    = captured_ks;
    cfg.round_time     = round_time;
    cfg.length_tokens  = length_tokens;
    cfg.switch_seconds = switch_seconds;
    cfg.hop_rates      = rates;
    return adaptive_select_k(cfg, states, row_k, adaptive_batch_k(row_k, captured_ks), live_k);
}

// The batch's arm for its next round: the selection against the incumbent (none after a round
// whose arm needed timing confirmation).
[[nodiscard]] inline std::uint32_t
adaptive_batch_next(AdaptiveBatchKState& batch, std::span<const AdaptiveDraftState* const> states,
                    std::span<const std::uint32_t> row_k,
                    std::span<const std::uint32_t> captured_ks,
                    const AdaptiveRoundTimeModel* round_time, std::uint32_t length_tokens,
                    AdaptiveHopRates* rates, float switch_seconds) {
    AdaptiveDraftConfig cfg;
    cfg.captured_ks               = captured_ks;
    cfg.round_time                = round_time;
    cfg.length_tokens             = length_tokens;
    cfg.switch_seconds            = switch_seconds;
    cfg.hop_rates                 = rates;
    const std::uint32_t incumbent = batch.measuring ? kAdaptiveNoArm : batch.live_k;
    const auto choice =
        detail::choose_arm(cfg, states, row_k, adaptive_batch_k(row_k, captured_ks), incumbent);
    if (incumbent != kAdaptiveNoArm && choice.arm == incumbent) {
        batch.rounds_at_k += 1;
    } else {
        batch.live_k      = choice.arm;
        batch.rounds_at_k = 0;
    }
    batch.measuring = choice.measuring;
    return batch.live_k;
}

// A request's first live arm at C=1: the selection with no incumbent.
inline void adaptive_seed_live_k(const AdaptiveDraftConfig& cfg, AdaptiveDraftState& state,
                                 std::uint32_t cap) {
    const AdaptiveDraftState* ptr = &state;
    const std::uint32_t row_cap[] = {cap};
    const auto choice =
        detail::choose_arm(cfg, std::span<const AdaptiveDraftState* const>(&ptr, 1),
                           std::span<const std::uint32_t>(row_cap, 1), cap, kAdaptiveNoArm);
    state.live_k      = choice.arm;
    state.measuring   = choice.measuring;
    state.rounds_at_k = 0;
}

inline std::uint32_t adaptive_draft_next(const AdaptiveDraftConfig& cfg, AdaptiveDraftState& state,
                                         std::uint32_t accepted, std::uint32_t drafted,
                                         std::uint32_t budget_extent, std::uint32_t round_k,
                                         bool explored) {
    if (cfg.captured_ks.empty()) { return state.live_k; }
    if (drafted == 0) {
        // A DFlash row that drafts nothing still ages its hazard evidence; the MTP model changes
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
    const auto choice = detail::choose_arm(cfg, std::span<const AdaptiveDraftState* const>(&ptr, 1),
                                           std::span<const std::uint32_t>(row_cap, 1), cap_k,
                                           state.measuring ? kAdaptiveNoArm : state.live_k);
    const std::uint32_t next = detail::clamp_to_budget(cfg.captured_ks, choice.arm, budget_extent);
    if (next != state.live_k) {
        state.live_k      = next;
        state.rounds_at_k = 0;
    }
    state.measuring = choice.measuring;
    return state.live_k;
}

} // namespace ninfer::runtime
