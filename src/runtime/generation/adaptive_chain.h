#pragma once

// Host controller for 35B DFlash2 and Nano MTP. The Program supplies executable
// shapes and row limits. Rank each shape by the sum of request prefix survival
// yields divided by its own measured seconds per round. Untested shapes can
// borrow a price for ranking. Only their own observations establish a price.
// Repeated-arm blocks end on scheduling interruptions. Independent time credit
// revisits the oldest eligible shape even if its estimate is unfavorable.
// Resolve once after publication counts are known. Age committed zero-draft
// rows without inventing trials. Keep timing and credit out of continuations.
//
// Vocabulary. A Program runs one compact batch of C rows per round and verifies one shared chain
// width K for all of them: K draft tokens plus the root, K + 1 columns per row. Arm K is legal
// for K in [0, Z], Z the smaller of the configured ceiling and the largest row room. A row's
// extent is min(K, its room); a row whose room is zero still publishes its root.
//
// Acceptance. Each logical request carries ChainEvidence: discounted (success, trial) counts per
// hop for the common chain and for each executed width's prefix (triangular storage). A completely
// observed walk of depth d over extent e adds (S_i, S_{i-1}) to hop i for i <= e, with S_i = 1
// for i <= d and 0 beyond, so the first rejection is one failure, deeper hops are untried, and a
// fully accepted extent records no rejection. Before each committed row's update its counts decay:
// the common pairs by 1 - 1/H after a drafting row and 1 - 1/(4H) after a zero-extent row, the
// width pairs by 1 - 1/(4H) always. Prediction shrinks the common estimate toward the preceding
// hop and each width's estimate toward the common one:
//
//     p_0 = (B - 1) / B,  p_i = (common_success_i + B p_{i-1}) / (common_trials_i + B)
//     r_i = (width_success_i + H p_i) / (width_trials_i + H),  q_i = r_1 ... r_i
//     y   = 1 + sum_{i <= extent} q_i,  v = 1 + sum (2i + 1) q_i - y^2
//
// y is the expected published prefix of an uncensored walk with those conditional rates; v orders
// exploration only. A bounded-sum change detector on first hops clears the counts of the rows that
// took part when the round's first-hop outcomes depart from their predictions by more than
// independent rows would allow at level beta.
//
// Prices. The controller owns one cell per (C, exchange path, length band). A cell's price for an
// arm is the running mean of the tails of repeated-arm blocks, equal weights over its first
// kChainPriceWeight blocks and exponentially weighted (1 / kChainPriceWeight) after: a block of m
// clean rounds discards its first floor(m / 2) durations, which absorbs one round of carried work
// at the base length of two. Missing prices are suggested for ranking only, from the nearest donor
// cell with both chain anchors, by linear interpolation in K + 1 between priced chains, or for K0
// at t_1 / sqrt(2). A suggestion never counts as a measurement and is discarded once the arm has
// its own observation. One-round blocks (constant membership churn) leave a provisional singleton
// mean that ranks only where no block measurement exists. Round times share a level (under a
// host-backed expert cache, misses move every width together), so the panel scales each drafting
// arm's price by K0's price move since that price last changed, shrunk by the share K0's own price
// noise explains (level_scale): comparisons with a stale price happen at one level.
//
// Decisions happen at block boundaries in priority order: a funded audit of the oldest arm (by
// coverage stamp), a requested confirmation, the anchors (the geometric midpoint M, then K1, then
// K0 when it could win), a requested reference check at K0 (dropped when K0 was measured within
// the last 4H clean rounds, whose price is then current), the K0 hold with its funded one-round
// acceptance probe and its funded K1 challenge, a block for a winner known only by suggestion, a
// funded optimistic challenge, and otherwise use of the best arm with 1 + epsilon hysteresis. The
// hold's K1 challenge covers the region the probe's price gate excludes: K1 priced within one
// shock above that gate on weak (at most two blocks) or stale (4H clean rounds old) evidence,
// which an unlucky measurement would otherwise keep from being measured again until an audit.
// Each cell earns beta seconds of audit credit and beta seconds of challenge credit per clean
// second of service W; audits debit their elapsed time and challenges and acceptance probes the
// fraction f >= sqrt(epsilon) of their elapsed time they are predicted to lose. Balances carry debt
// and never reset, so audit seconds are at most beta W + D and funded challenge debits at most
// beta W + D, which bounds funded challenge time by beta W / sqrt(epsilon) + D, D the costliest
// block. Neither bound covers alarm blocks (confirmations and reference checks).
//
// Shock handling compares each block's tail mean T with the arm's price t. The cell keeps one
// discounted relative spread of clean durations around their arm's price, pooled over arms (a
// heuristic: expert-load noise scales with the round); a departure must exceed both delta and
// the two-sided beta-level interval of a mean of that many rounds under this spread, so noisy
// rounds (demand expert loads under a host-backed cache) average into the price instead of
// replacing it. A departure replaces a price, requests a confirmation block (which defers the
// sample) or schedules a reference check at K0, by the rules in end_block; a block whose head and
// tail differ by more than delta / 2 and the spread's interval for that difference raises the
// cell's base block to four rounds once, and an alarm block that is still moving doubles up to 4H
// rounds. A shock in one arm can trigger the measurement of others but never changes their prices
// arithmetically; invalidation only removes prices.
//
// Continuity. Changes of membership, cell, Z or timing eligibility end the block (its clean
// prefix still counts) and clear the previous arm. So does a round with a partial or missing
// publication: its work is charged, but only rounds whose every row published a complete walk earn
// credit or price. An ineligible round runs the incumbent (or M) without a price observation;
// Z = 0 runs compulsory K0 without any timing, credit or hold effect. Acceptance is learned on
// every committed round regardless, from each completely observed row.
//
// The controller is host only, single threaded, allocation free after construction and
// deterministic: it never reads a clock. The Program measures each round's host service time
// from just before choose through settlement and passes it to resolve.

#include "ninfer/types.h"
#include "runtime/generation/adaptive_draft.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::runtime {

// H: the memory of the common acceptance evidence in rounds, the width evidence's shrinkage weight
// and the longest block divided by four.
inline constexpr std::uint32_t kChainMemory = 16;
// B: the prior's weight in trials; its first-hop rate is (B - 1) / B.
inline constexpr double kChainPriorTrials = 3.0;
// beta: the share of eligible service time each credit balance earns, and the change detector's
// level.
inline constexpr double kChainCreditShare = 0.01;
// epsilon: the relative rate lead that switches the incumbent.
inline constexpr double kChainHysteresis = 0.01;
// delta: the relative price departure treated as a shock, and the optimism of an unobserved price.
inline constexpr double kChainShock = 0.25;
// The two-sided standard normal quantile at level beta. A mean of n clean durations departs its
// price only beyond delta and beyond this many standard errors of the cell's pooled spread,
// so isolated slow rounds (a demand expert load, a cache promotion) are averaged into the price
// rather than read as a change of regime.
inline constexpr double kChainDepartureZ = 2.5758293035489004;
// The base block length, raised once per cell to kChainSlowBaseRounds by a moving block.
inline constexpr std::uint32_t kChainBaseRounds     = 2;
inline constexpr std::uint32_t kChainSlowBaseRounds = 4;
// The longest block: audits, K0 confirmations and extended alarms.
inline constexpr std::uint32_t kChainLongRounds = 4 * kChainMemory;
// The price mean's largest weight in blocks.
inline constexpr std::uint32_t kChainPriceWeight = kChainMemory / 2;
inline constexpr std::uint8_t kChainNoArm        = 0xFF;

// Discounted Bernoulli evidence of one hop.
struct ChainHopCount {
    float success = 0.0F;
    float trials  = 0.0F;
};

/**
 * One logical request's acceptance evidence for chains of at most MaxK drafts. Trivially
 * copyable: continuation images store its counts. width holds hop i of width k at
 * (k - 1) k / 2 + i - 1 for 1 <= i <= k <= MaxK (width-major, increasing hop order).
 */
template <std::uint32_t MaxK>
struct ChainEvidence {
    static constexpr std::size_t kWidthPairs = static_cast<std::size_t>(MaxK) * (MaxK + 1) / 2;

    std::array<ChainHopCount, MaxK> common{};
    std::array<ChainHopCount, kWidthPairs> width{};
    AdaptiveDraftLaw law = AdaptiveDraftLaw::Greedy;
    // The arm of the request's last committed round, for statistics; kChainNoArm before one.
    std::uint8_t last_arm = kChainNoArm;
};

[[nodiscard]] constexpr std::size_t chain_width_offset(std::uint32_t k) noexcept {
    return static_cast<std::size_t>(k - 1) * k / 2;
}

// Starts a request's evidence under `law`.
template <std::uint32_t MaxK>
void chain_reset(ChainEvidence<MaxK>& evidence, AdaptiveDraftLaw law) noexcept {
    evidence     = ChainEvidence<MaxK>{};
    evidence.law = law;
}

// Clears the draft counts and keeps the law and last arm.
template <std::uint32_t MaxK>
void chain_clear_counts(ChainEvidence<MaxK>& evidence) noexcept {
    evidence.common = {};
    evidence.width  = {};
}

// Whether every count is finite with 0 <= success <= trials (a continuation image's check).
template <std::uint32_t MaxK>
[[nodiscard]] bool chain_counts_valid(const ChainEvidence<MaxK>& evidence) noexcept {
    const auto valid = [](const ChainHopCount& count) {
        return std::isfinite(count.success) && std::isfinite(count.trials) &&
               count.success >= 0.0F && count.success <= count.trials;
    };
    return std::ranges::all_of(evidence.common, valid) &&
           std::ranges::all_of(evidence.width, valid);
}

struct ChainYield {
    double tokens   = 1.0; // expected published tokens of the row, root included
    double variance = 0.0; // variance of that count under the same rates
};

// The conditional acceptance rates r_1 .. r_extent of `arm` for one request, written to `rates`.
template <std::uint32_t MaxK>
void chain_hop_rates(const ChainEvidence<MaxK>& evidence, std::uint32_t arm, std::uint32_t extent,
                     std::span<double> rates) noexcept {
    double p                 = (kChainPriorTrials - 1.0) / kChainPriorTrials;
    const std::size_t offset = arm == 0 ? 0 : chain_width_offset(arm);
    for (std::uint32_t i = 0; i < extent; ++i) {
        const ChainHopCount& common = evidence.common[i];
        p = (common.success + kChainPriorTrials * p) / (common.trials + kChainPriorTrials);
        const ChainHopCount& width = evidence.width[offset + i];
        rates[i] = (width.success + kChainMemory * p) / (width.trials + kChainMemory);
    }
}

// The common first-hop estimate p_1 of one request, the change detector's prediction.
template <std::uint32_t MaxK>
[[nodiscard]] double chain_first_hop(const ChainEvidence<MaxK>& evidence) noexcept {
    const ChainHopCount& first = evidence.common[0];
    return (first.success + (kChainPriorTrials - 1.0)) / (first.trials + kChainPriorTrials);
}

// The expected yield of one row at `arm` with its extent min(arm, cap).
template <std::uint32_t MaxK>
[[nodiscard]] ChainYield chain_row_yield(const ChainEvidence<MaxK>& evidence, std::uint32_t arm,
                                         std::uint32_t cap) noexcept {
    const std::uint32_t extent = std::min(arm, cap);
    std::array<double, MaxK> rates{};
    chain_hop_rates(evidence, arm, extent, rates);
    double survival = 1.0;
    double tokens   = 1.0;
    double square   = 1.0;
    for (std::uint32_t i = 1; i <= extent; ++i) {
        survival *= rates[i - 1];
        tokens += survival;
        square += (2.0 * i + 1.0) * survival;
    }
    return ChainYield{.tokens = tokens, .variance = std::max(0.0, square - tokens * tokens)};
}

/**
 * Ages a committed row's evidence and, for a completely observed walk, adds its trials.
 * `arm` is the executed width, extent = min(arm, row room) the verified drafts and depth the
 * accepted drafts (nullopt for a clipped, truncated or otherwise unobservable walk, which only
 * ages the evidence).
 */
template <std::uint32_t MaxK>
void chain_observe(ChainEvidence<MaxK>& evidence, std::uint32_t arm, std::uint32_t extent,
                   std::optional<std::uint32_t> depth) noexcept {
    constexpr auto kFast     = static_cast<float>(1.0 - 1.0 / kChainMemory);
    constexpr auto kSlow     = static_cast<float>(1.0 - 1.0 / (4.0 * kChainMemory));
    const float common_decay = extent > 0 ? kFast : kSlow;
    for (ChainHopCount& count : evidence.common) {
        count.success *= common_decay;
        count.trials *= common_decay;
    }
    for (ChainHopCount& count : evidence.width) {
        count.success *= kSlow;
        count.trials *= kSlow;
    }
    evidence.last_arm = static_cast<std::uint8_t>(arm);
    if (!depth || extent == 0) { return; }
    const std::size_t offset = chain_width_offset(arm);
    for (std::uint32_t i = 1; i <= extent; ++i) {
        const float survived = i <= *depth ? 1.0F : 0.0F;
        const float reached  = i - 1 <= *depth ? 1.0F : 0.0F;
        evidence.common[i - 1].success += survived;
        evidence.common[i - 1].trials += reached;
        evidence.width[offset + i - 1].success += survived;
        evidence.width[offset + i - 1].trials += reached;
    }
}

// Why a round ran its arm.
enum class ChainRole : std::uint8_t {
    Use,             // the incumbent or the best ranked arm
    Anchor,          // the initial M, K1 and K0 measurements
    Learn,           // a ranked winner known only by suggestion
    Challenge,       // a funded optimistic alternative
    Audit,           // a funded refresh of the oldest arm
    Confirm,         // an alarm block confirming a departed price
    Reference,       // an alarm block measuring K0 after a drafting slowdown
    AcceptanceProbe, // one funded K1 round of a long K0 hold, for acceptance only
    Excluded,        // a round known to be ineligible for timing
    Compulsory,      // K0 because no row has room
};

enum class ChainPriceSource : std::uint8_t {
    Missing,      // nothing; K0 ranks at the K1 price / sqrt(2)
    Interpolated, // linear in K + 1 between priced chains
    Transferred,  // a donor cell's price scaled by the chains' minimum ratio
    Singleton,    // the provisional mean of one-round blocks
    Measured,     // the mean of repeated-arm block tails
};

// Controller events of a resolve, for diagnostics.
enum ChainEvent : std::uint16_t {
    kChainEventBlockCompleted  = 1U << 0,
    kChainEventBlockCut        = 1U << 1,
    kChainEventPriceReplaced   = 1U << 2,
    kChainEventPriceUpdated    = 1U << 3,
    kChainEventSampleDeferred  = 1U << 4,
    kChainEventConfirmation    = 1U << 5,
    kChainEventReferenceCheck  = 1U << 6,
    kChainEventInvalidated     = 1U << 7,
    kChainEventSlowBase        = 1U << 8,
    kChainEventAlarmExtended   = 1U << 9,
    kChainEventAcceptanceReset = 1U << 10,
    kChainEventProvisional     = 1U << 11,
};

// One row of a decision: its request evidence and the drafts it may verify.
template <std::uint32_t MaxK>
struct ChainRow {
    const ChainEvidence<MaxK>* evidence = nullptr;
    std::uint32_t cap                   = 0;
};

// One row of a resolution. committed: the row published at least one token (a discarded or
// failed row is false and keeps its evidence unchanged). complete: the walk was fully observed
// (device count = depth + 1, licensed and published counts equal to it, every required column
// valid), so depth is a trial. A round prices its shape only when every row is complete.
template <std::uint32_t MaxK>
struct ChainOutcome {
    ChainEvidence<MaxK>* evidence = nullptr;
    std::uint32_t extent          = 0;
    std::uint32_t depth           = 0;
    bool committed                = false;
    bool complete                 = false;
};

struct ChainDecision {
    std::uint32_t arm = 0;
    ChainRole role    = ChainRole::Compulsory;
};

// The last decision and resolution, for the Program's numeric trace.
template <std::uint32_t MaxK>
struct ChainTrace {
    std::uint32_t cell      = 0;
    std::uint32_t legal_max = 0;
    std::uint32_t geometric = 0;
    std::uint8_t incumbent  = kChainNoArm;
    std::uint32_t arm       = 0;
    ChainRole role          = ChainRole::Compulsory;
    std::uint64_t block     = 0; // 0 for a round outside any block
    std::uint32_t position  = 0; // the round's index within its block
    std::uint32_t length    = 0;
    double audit_credit     = 0.0;
    double challenge_credit = 0.0;
    std::array<double, MaxK + 1> tokens{};
    std::array<double, MaxK + 1> seconds{};
    std::array<ChainPriceSource, MaxK + 1> sources{};
    std::uint16_t events       = 0; // ChainEvent bits of the last resolve
    std::uint16_t prior_events = 0; // ChainEvent bits of ending the preceding block at the choice
    std::uint32_t head_tail    = 0; // the completed block's clean rounds, 0 otherwise
    double head_seconds        = 0.0;
    double tail_seconds        = 0.0;
    // The arm ordinary ranking (step 5 of decide, with hysteresis) would run at this choice, also
    // while a block or hold runs another; kChainNoArm for compulsory K0.
    std::uint8_t ranked = kChainNoArm;
    // Clean rounds of the cell since the executed arm's last block measurement (the cell's whole
    // clock when it has none).
    std::uint64_t age = 0;
    // The price change a block end made in this round, at the choice (prior_events) or at resolve
    // (events): the arm, its price before and after, and the departure band it was judged by.
    std::uint8_t update_arm = kChainNoArm;
    double update_before    = 0.0;
    double update_after     = 0.0;
    double update_band      = 0.0;
};

/**
 * The Program-owned controller for chains of at most MaxK drafts over at most max_rows rows and
 * contexts of at most context_tokens. Calls alternate choose and resolve (one pending round at a
 * time); interrupt may come between rounds. choose and resolve throw std::logic_error when called
 * out of order and std::invalid_argument for invalid arguments; neither leaves partial updates on
 * a throw.
 */
template <std::uint32_t MaxK>
class ChainController {
public:
    static constexpr std::uint32_t kArms      = MaxK + 1;
    static constexpr std::uint32_t kExchanges = 2;

    ChainController(std::uint32_t max_rows, std::int64_t context_tokens)
        : max_rows_(max_rows),
          bands_(static_cast<std::uint32_t>(std::bit_width(
              static_cast<std::uint64_t>(std::max<std::int64_t>(context_tokens, 1))))) {
        if (max_rows == 0 || max_rows > kMaximumConcurrency) {
            throw std::invalid_argument("chain controller rows must be in [1, 12]");
        }
        cells_.resize(static_cast<std::size_t>(max_rows_) * kExchanges * bands_);
    }

    /**
     * The arm of the next round over rows (1 to max_rows, in compact order), legal_max = Z in
     * [0, MaxK], the batch's longest committed frontier, whether rows use the mask-exchange path,
     * the Program's membership generation (advanced on every lifecycle change of a row's lane or
     * request) and the round's known timing eligibility.
     */
    [[nodiscard]] ChainDecision choose(std::span<const ChainRow<MaxK>> rows,
                                       std::uint32_t legal_max, std::int64_t max_frontier,
                                       bool exchange, std::uint64_t membership,
                                       AdaptiveTimingSample timing) {
        if (pending_) { throw std::logic_error("chain controller round is unresolved"); }
        if (rows.empty() || rows.size() > max_rows_ || legal_max > MaxK) {
            throw std::invalid_argument("chain controller decision has invalid rows or ceiling");
        }
        for (const ChainRow<MaxK>& row : rows) {
            if (row.evidence == nullptr || row.cap > legal_max) {
                throw std::invalid_argument("chain controller row has no evidence or room");
            }
        }
        const auto c                  = static_cast<std::uint32_t>(rows.size());
        const std::uint32_t k         = cell_index(c, exchange, max_frontier);
        const bool membership_changed = membership != membership_;
        if (k != cell_ || membership_changed || legal_max != legal_max_ ||
            timing != AdaptiveTimingSample::Clean) {
            if (block_.active) { end_block(false); }
            previous_arm_ = kChainNoArm;
        }
        // Events since the last resolve belong to the preceding block (this cut, or interrupt).
        const auto prior_events = static_cast<std::uint16_t>(events_);
        events_                 = 0;
        if (cells_[k].hold_membership != membership) { cells_[k].zero_run = 0; }
        cell_       = k;
        membership_ = membership;
        legal_max_  = legal_max;
        Cell& cell  = cells_[k];
        ChainDecision decision;
        std::uint8_t ranked = kChainNoArm;
        if (legal_max == 0) {
            trace_   = ChainTrace<MaxK>{.cell = k};
            decision = ChainDecision{.arm = 0, .role = ChainRole::Compulsory};
        } else {
            const Panel panel     = price_panel(k, rows, legal_max);
            const std::uint32_t m = geometric_arm(legal_max);
            ranked                = static_cast<std::uint8_t>(rank(cell, panel, legal_max, m));
            if (block_.active) {
                // A continuing block keeps its decision's panel in the trace.
                decision = ChainDecision{.arm = block_.arm, .role = block_.role};
            } else {
                trace_        = ChainTrace<MaxK>{.cell = k, .legal_max = legal_max, .geometric = m};
                trace_.tokens = panel.tokens;
                trace_.seconds = panel.seconds;
                trace_.sources = panel.sources;
                decision =
                    timing != AdaptiveTimingSample::Clean
                        ? ChainDecision{.arm  = cell.incumbent <= legal_max ? cell.incumbent : m,
                                        .role = ChainRole::Excluded}
                        : decide(k, c, legal_max, m, panel, ranked);
            }
        }
        trace_.prior_events     = prior_events;
        trace_.ranked           = ranked;
        trace_.age              = cell.clock - std::min(cell.clock, cell.arms[decision.arm].stamp);
        trace_.incumbent        = cell.incumbent;
        trace_.arm              = decision.arm;
        trace_.role             = decision.role;
        trace_.audit_credit     = cell.audit_credit;
        trace_.challenge_credit = cell.challenge_credit;
        trace_.block            = block_.active ? block_.id : 0;
        trace_.position         = block_.active ? block_.executed : 0;
        trace_.length           = block_.active ? block_.length : 0;
        pending_                = true;
        pending_cell_           = k;
        pending_rows_           = c;
        pending_arm_            = decision.arm;
        pending_role_           = decision.role;
        return decision;
    }

    /**
     * Settles the pending round: seconds is its measured host service time, timing its
     * eligibility as known at settlement and rows its outcomes in decision order. Applies every
     * committed row's evidence, then the timing and credit accounting.
     */
    void resolve(double seconds, AdaptiveTimingSample timing,
                 std::span<const ChainOutcome<MaxK>> rows) {
        if (!pending_) { throw std::logic_error("chain controller has no pending round"); }
        if (rows.size() != pending_rows_) {
            throw std::invalid_argument("chain controller resolution has the wrong rows");
        }
        for (const ChainOutcome<MaxK>& row : rows) {
            if (row.evidence == nullptr || row.extent > pending_arm_ ||
                (row.complete && (!row.committed || row.depth > row.extent))) {
                throw std::invalid_argument("chain controller resolution has an invalid row");
            }
        }
        pending_            = false;
        trace_.head_tail    = 0;
        trace_.head_seconds = 0.0;
        trace_.tail_seconds = 0.0;
        learn_acceptance(rows, pending_arm_);
        if (pending_role_ == ChainRole::Compulsory) {
            publish_events();
            return;
        }
        Cell& cell = cells_[pending_cell_];
        // Only a round whose every row published its complete walk prices the executed shape: a
        // partial publication (a stop or licensing cut inside the walk) did different work. Its
        // exploration is still charged above and its complete rows still teach acceptance.
        const bool all_complete = std::ranges::all_of(
            rows, [](const ChainOutcome<MaxK>& row) { return row.committed && row.complete; });
        const bool clean     = timing == AdaptiveTimingSample::Clean && all_complete &&
                               std::isfinite(seconds) && seconds > 0.0 &&
                               pending_role_ != ChainRole::Excluded;
        const double charged = std::isfinite(seconds) ? std::max(seconds, 0.0) : 0.0;
        if (pending_role_ == ChainRole::Audit) { cell.audit_credit -= charged; }
        if (pending_role_ == ChainRole::Challenge || pending_role_ == ChainRole::AcceptanceProbe) {
            cell.challenge_credit -= block_.fraction * charged;
        }
        if (clean) {
            cell.audit_credit += kChainCreditShare * seconds;
            cell.challenge_credit += kChainCreditShare * seconds;
            cell.clock = std::min(cell.clock + 1, std::numeric_limits<std::uint64_t>::max() - 1);
            cell.last_seconds = seconds;
        }
        if (pending_arm_ == 0) {
            if (clean) {
                cell.zero_run        = std::min(cell.zero_run + 1, kChainMemory);
                cell.hold_membership = membership_;
            }
        } else {
            cell.zero_run = 0;
        }
        if (pending_role_ != ChainRole::Excluded && block_.active) {
            ++block_.executed;
            if (!clean) {
                end_block(false);
                previous_arm_ = kChainNoArm;
            } else {
                block_.durations[block_.clean++] = seconds;
                if (block_.executed >= block_.length) { end_block(true); }
            }
        }
        publish_events();
    }

    /**
     * Applies the acceptance evidence of a round whose arm the controller did not choose (a
     * qualification-forced width), exactly as resolve would, without any timing, credit or block
     * effect. Not valid with a round pending; throws std::invalid_argument for invalid rows.
     */
    void learn(std::uint32_t arm, std::span<const ChainOutcome<MaxK>> rows) {
        if (pending_) { throw std::logic_error("chain controller round is unresolved"); }
        if (arm > MaxK) { throw std::invalid_argument("chain controller arm is out of range"); }
        for (const ChainOutcome<MaxK>& row : rows) {
            if (row.evidence == nullptr || row.extent > arm ||
                (row.complete && (!row.committed || row.depth > row.extent))) {
                throw std::invalid_argument("chain controller resolution has an invalid row");
            }
        }
        learn_acceptance(rows, arm);
        publish_events();
    }

    /**
     * The arm ordinary ranking would run for these rows, with choose's arguments, from the prices
     * known now: kChainNoArm when the batch's shape has none, its own or a donor's. It changes no
     * state, so a caller that must run K0 for its own reasons (choose with legal_max = 0) can still
     * learn whether the batch would rather draft. legal_max is in [1, MaxK]; throws
     * std::invalid_argument for invalid rows or ceiling.
     */
    [[nodiscard]] std::uint32_t preferred(std::span<const ChainRow<MaxK>> rows,
                                          std::uint32_t legal_max, std::int64_t max_frontier,
                                          bool exchange) const {
        if (rows.empty() || rows.size() > max_rows_ || legal_max == 0 || legal_max > MaxK) {
            throw std::invalid_argument("chain controller ranking has invalid rows or ceiling");
        }
        for (const ChainRow<MaxK>& row : rows) {
            if (row.evidence == nullptr || row.cap > legal_max) {
                throw std::invalid_argument("chain controller row has no evidence or room");
            }
        }
        const std::uint32_t k =
            cell_index(static_cast<std::uint32_t>(rows.size()), exchange, max_frontier);
        return rank(cells_[k], price_panel(k, rows, legal_max), legal_max,
                    geometric_arm(legal_max));
    }

    /**
     * Drops the drafting prices of the shape decided last and its K0 hold, so its next decisions
     * run the anchors: for a caller that ran K0 for its own reasons (choose with legal_max = 0)
     * long enough for those prices to have aged without the cell's clock noticing. Acceptance
     * evidence and credits are unchanged. Not valid with a round pending; no effect before the
     * first decision.
     */
    void remeasure() {
        if (pending_) { throw std::logic_error("chain controller round is unresolved"); }
        if (cell_ >= cells_.size()) { return; }
        if (block_.active) { end_block(false); }
        previous_arm_ = kChainNoArm;
        invalidate(cells_[cell_], 0);
        release_hold(cells_[cell_]);
    }

    // Ends the current block at a scheduling discontinuity (prefill, restore, suspension, lane
    // replacement or an excluded round) and clears the previous arm. Not valid with a round
    // pending.
    void interrupt() {
        if (pending_) { throw std::logic_error("chain controller round is unresolved"); }
        if (block_.active) { end_block(false); }
        previous_arm_ = kChainNoArm;
    }

    // The last decision; after resolve, also the events since the previous resolve.
    [[nodiscard]] const ChainTrace<MaxK>& trace() const noexcept { return trace_; }

    [[nodiscard]] bool pending() const noexcept { return pending_; }

private:
    struct ArmPrice {
        double seconds                  = 0.0; // block-tail mean
        double reference                = 0.0; // the first price after the last replacement
        double provisional              = 0.0; // singleton mean
        std::uint32_t weight            = 0;   // blocks in the mean, at most kChainPriceWeight
        std::uint32_t provisionals      = 0;
        std::uint32_t rows              = 0; // contributing row rounds, at most C H
        std::uint64_t stamp             = 0; // cell clock of the last block measurement; 0 never
        std::uint64_t provisional_stamp = 0;
        std::uint32_t audits            = 0; // completed audits
        double paired = 0.0; // K0's price when this price last changed (0: K0 had none)
    };

    struct Cell {
        std::array<ArmPrice, kArms> arms{};
        std::uint8_t incumbent = kChainNoArm;
        std::uint8_t confirm   = kChainNoArm;
        bool reference_check   = false;
        std::uint32_t zero_run = 0;
        // The membership generation whose clean K0 rounds built zero_run: a hold never carries
        // over to another set of requests, in this cell or one entered later.
        std::uint64_t hold_membership = 0;
        std::uint32_t base_rounds     = kChainBaseRounds;
        // Set when a block is cut to at most one clean round, cleared when a block completes:
        // while set, singleton churn is all the cell gets, and audits rotate by any observation.
        bool churn              = false;
        std::uint64_t clock     = 0; // clean rounds observed: the coverage clock
        double last_seconds     = 0.0;
        double audit_credit     = 0.0;
        double challenge_credit = 0.0;
        // Discounted mean squared relative deviation of clean tail durations from their arm's price
        // at the time, pooled over arms over the last spread_rounds (at most kChainLongRounds)
        // rounds. Timing noise from expert loads scales with the round, so one dimensionless
        // estimate serves every arm, including arms measured too rarely to estimate their own.
        double spread               = 0.0;
        std::uint32_t spread_rounds = 0;
    };

    struct Block {
        bool active            = false;
        std::uint32_t cell     = 0;
        std::uint32_t arm      = 0;
        ChainRole role         = ChainRole::Use;
        std::uint32_t length   = 0;
        double fraction        = 0.0; // the challenge debit per elapsed second
        std::uint32_t executed = 0;
        std::uint32_t clean    = 0;
        std::uint32_t rows     = 0;
        std::uint8_t previous  = kChainNoArm; // the arm of the uninterrupted block before it
        std::uint64_t id       = 0;
        std::array<double, kChainLongRounds> durations{};
    };

    struct Panel {
        std::array<double, kArms> tokens{};
        std::array<double, kArms> variance{};
        std::array<double, kArms> seconds{};
        std::array<ChainPriceSource, kArms> sources{};

        // Expected tokens per second, or 0 for an arm with no positive finite price yet (a cold
        // cell without a donor), which then never outranks a priced arm.
        [[nodiscard]] double rate(std::uint32_t arm) const noexcept {
            const double t = seconds[arm];
            return t > 0.0 && std::isfinite(t) ? tokens[arm] / t : 0.0;
        }
    };

    void publish_events() noexcept {
        trace_.events        = events_;
        events_              = 0;
        trace_.update_arm    = update_.arm;
        trace_.update_before = update_.before;
        trace_.update_after  = update_.after;
        trace_.update_band   = update_.band;
        update_              = PriceUpdate{};
    }

    [[nodiscard]] std::uint32_t cell_index(std::uint32_t c, bool exchange,
                                           std::int64_t frontier) const noexcept {
        const auto length = static_cast<std::uint64_t>(std::max<std::int64_t>(frontier, 1));
        const auto band =
            std::min(static_cast<std::uint32_t>(std::bit_width(length) - 1), bands_ - 1);
        return ((c - 1) * kExchanges + (exchange ? 1U : 0U)) * bands_ + band;
    }

    // M: the positive arm nearest sqrt(2 (Z + 1)) - 1, lower on ties, or Z when that is K1.
    [[nodiscard]] static std::uint32_t geometric_arm(std::uint32_t legal_max) noexcept {
        const double target = std::sqrt(2.0 * (legal_max + 1.0)) - 1.0;
        std::uint32_t best  = 1;
        for (std::uint32_t k = 2; k <= legal_max; ++k) {
            if (std::abs(k - target) < std::abs(best - target)) { best = k; }
        }
        return best == 1 ? legal_max : best;
    }

    [[nodiscard]] static bool observed(const ArmPrice& price) noexcept {
        return price.weight > 0 || price.provisionals > 0;
    }

    [[nodiscard]] static std::uint32_t min_measured_chain(const Cell& cell, std::uint32_t z,
                                                          double& seconds) noexcept {
        std::uint32_t found = 0;
        for (std::uint32_t k = 1; k <= z; ++k) {
            const ArmPrice& price = cell.arms[k];
            if (price.weight > 0 && (found == 0 || price.seconds < seconds)) {
                seconds = price.seconds;
                found   = k;
            }
        }
        return found;
    }

    // A donor cell's price for `arm`: the nearest length band at this C, then the nearest C at
    // this band (ties to the smaller index), among cells of the same exchange path that measured
    // K1, M and the arm.
    [[nodiscard]] std::optional<double> transferred(std::uint32_t k, std::uint32_t arm,
                                                    std::uint32_t z, std::uint32_t m) const {
        const std::uint32_t band     = k % bands_;
        const std::uint32_t exchange = (k / bands_) % kExchanges;
        const std::uint32_t c        = k / bands_ / kExchanges;
        const auto donor_price       = [&](std::uint32_t index) -> std::optional<double> {
            const Cell& donor = cells_[index];
            if (donor.arms[1].weight == 0 || donor.arms[m].weight == 0 ||
                donor.arms[arm].weight == 0) {
                return std::nullopt;
            }
            double donor_min = 0.0;
            double local_min = 0.0;
            static_cast<void>(min_measured_chain(donor, MaxK, donor_min));
            const double scale = min_measured_chain(cells_[k], z, local_min) != 0 && donor_min > 0.0
                                     ? local_min / donor_min
                                     : 1.0;
            return donor.arms[arm].seconds * scale;
        };
        for (std::uint32_t distance = 1; distance < bands_; ++distance) {
            for (const std::int64_t other : {static_cast<std::int64_t>(band) - distance,
                                             static_cast<std::int64_t>(band) + distance}) {
                if (other < 0 || other >= bands_) { continue; }
                const auto index =
                    (c * kExchanges + exchange) * bands_ + static_cast<std::uint32_t>(other);
                if (auto price = donor_price(index)) { return price; }
            }
        }
        for (std::uint32_t distance = 1; distance < max_rows_; ++distance) {
            for (const std::int64_t other : {static_cast<std::int64_t>(c) - distance,
                                             static_cast<std::int64_t>(c) + distance}) {
                if (other < 0 || other >= max_rows_) { continue; }
                const auto index =
                    (static_cast<std::uint32_t>(other) * kExchanges + exchange) * bands_ + band;
                if (auto price = donor_price(index)) { return price; }
            }
        }
        return std::nullopt;
    }

    // The factor that puts a drafting arm's measured price on K0's current level: K0's price now
    // over K0's price when the arm's price last changed, its log shrunk toward zero by the share
    // that the noise of a difference of two K0 price means explains (positive-part shrinkage with
    // the cell's relative spread over K0's contributing rounds). 1 without both K0 prices. Round
    // times share a level (host expert misses move every width together), so a price measured in a
    // fast phase must not look cheap against K0 in a slow one, nor a price measured in a slow phase
    // stay dear; the stored price never changes.
    [[nodiscard]] static double level_scale(const Cell& cell, const ArmPrice& price,
                                            std::uint32_t c) noexcept {
        const ArmPrice& k0 = cell.arms[0];
        if (k0.weight == 0 || price.paired <= 0.0) { return 1.0; }
        const double move = std::log(k0.seconds / price.paired);
        if (move == 0.0 || cell.spread_rounds < kChainPriceWeight) { return std::exp(move); }
        const double k0_rounds = std::max(1.0, static_cast<double>(k0.rows) / c);
        const double noise     = 2.0 * cell.spread / k0_rounds;
        return std::exp(move * std::max(0.0, 1.0 - noise / (move * move)));
    }

    [[nodiscard]] Panel price_panel(std::uint32_t k, std::span<const ChainRow<MaxK>> rows,
                                    std::uint32_t z) const {
        Panel panel;
        const Cell& cell      = cells_[k];
        const auto c          = static_cast<std::uint32_t>(rows.size());
        const std::uint32_t m = geometric_arm(z);
        for (std::uint32_t arm = 0; arm <= z; ++arm) {
            double tokens   = 0.0;
            double variance = 0.0;
            for (const ChainRow<MaxK>& row : rows) {
                const ChainYield yield = chain_row_yield(*row.evidence, arm, row.cap);
                tokens += yield.tokens;
                variance += yield.variance;
            }
            panel.tokens[arm]     = tokens;
            panel.variance[arm]   = variance;
            const ArmPrice& price = cell.arms[arm];
            if (price.weight > 0) {
                panel.seconds[arm] = price.seconds * (arm == 0 ? 1.0 : level_scale(cell, price, c));
                panel.sources[arm] = ChainPriceSource::Measured;
            } else if (price.provisionals > 0) {
                panel.seconds[arm] = price.provisional;
                panel.sources[arm] = ChainPriceSource::Singleton;
            } else if (const auto donor = transferred(k, arm, z, m)) {
                panel.seconds[arm] = *donor;
                panel.sources[arm] = ChainPriceSource::Transferred;
            }
        }
        // Positive chains still missing: interpolate between the bracketing priced chains (linear
        // in K + 1, floored at the lower one); beyond the last, extend the secant from K1 (flat
        // with one point); below the first, flat.
        std::array<std::uint32_t, kArms> priced{};
        std::size_t count = 0;
        for (std::uint32_t arm = 1; arm <= z; ++arm) {
            if (panel.sources[arm] != ChainPriceSource::Missing) { priced[count++] = arm; }
        }
        if (count != 0) {
            for (std::uint32_t arm = 1; arm <= z; ++arm) {
                if (panel.sources[arm] != ChainPriceSource::Missing) { continue; }
                const auto upper = std::find_if(priced.begin(), priced.begin() + count,
                                                [arm](std::uint32_t p) { return p > arm; });
                double seconds   = 0.0;
                if (upper == priced.begin()) {
                    seconds = panel.seconds[*upper];
                } else if (upper == priced.begin() + count) {
                    const std::uint32_t last  = priced[count - 1];
                    const std::uint32_t first = priced[0];
                    seconds                   = panel.seconds[last];
                    if (first == 1 && last > 1) {
                        const double slope = (panel.seconds[last] - panel.seconds[1]) /
                                             static_cast<double>(last - 1);
                        seconds = std::max(seconds, panel.seconds[last] + slope * (arm - last));
                    }
                } else {
                    const std::uint32_t hi = *upper;
                    const std::uint32_t lo = *(upper - 1);
                    const double t = panel.seconds[lo] + (panel.seconds[hi] - panel.seconds[lo]) *
                                                             static_cast<double>(arm - lo) /
                                                             (hi - lo);
                    seconds        = std::max(t, panel.seconds[lo]);
                }
                panel.seconds[arm] = seconds;
                panel.sources[arm] = ChainPriceSource::Interpolated;
            }
        }
        if (panel.sources[0] == ChainPriceSource::Missing &&
            panel.sources[1] != ChainPriceSource::Missing) {
            panel.seconds[0] = panel.seconds[1] / std::sqrt(2.0);
        }
        return panel;
    }

    ChainDecision start(std::uint32_t k, std::uint32_t c, std::uint32_t arm, ChainRole role,
                        std::uint32_t length, double fraction = 0.0) {
        block_ = Block{.active   = true,
                       .cell     = k,
                       .arm      = arm,
                       .role     = role,
                       .length   = length,
                       .fraction = fraction,
                       .rows     = c,
                       .previous = previous_arm_,
                       .id       = ++blocks_};
        if (role == ChainRole::Use) { cells_[k].incumbent = static_cast<std::uint8_t>(arm); }
        return ChainDecision{.arm = arm, .role = role};
    }

    // Step 5's ordinary ranking: the best rate, keeping the incumbent (or M) unless another arm
    // leads it by more than epsilon. kChainNoArm while no arm has a price.
    [[nodiscard]] static std::uint32_t rank(const Cell& cell, const Panel& panel, std::uint32_t z,
                                            std::uint32_t m) noexcept {
        const auto rate       = [&](std::uint32_t arm) { return panel.rate(arm); };
        const std::uint32_t j = cell.incumbent <= z ? cell.incumbent : m;
        std::uint32_t h       = j;
        for (std::uint32_t arm = 0; arm <= z; ++arm) {
            if (arm == j) { continue; }
            if (rate(arm) > (1.0 + kChainHysteresis) * rate(j) && (h == j || rate(arm) > rate(h))) {
                h = arm;
            }
        }
        return rate(h) > 0.0 ? h : kChainNoArm;
    }

    // ranked: rank()'s result for this panel. The anchors run before any use of it, and every
    // arm has a positive price once they are done.
    ChainDecision decide(std::uint32_t k, std::uint32_t c, std::uint32_t z, std::uint32_t m,
                         const Panel& panel, std::uint32_t ranked) {
        Cell& cell            = cells_[k];
        const std::uint32_t b = cell.base_rounds;
        // 1. Audit the oldest arm when its credit covers the block. Age is the last block
        // measurement's stamp (never measured first), a provisional singleton breaking ties, so an
        // owed repeated audit that a cut reduced to one round stays first once blocks complete
        // again. During singleton churn (cell.churn) age is the newer of both stamps instead, so
        // coverage rotates over every arm rather than repeating the owed one, which keeps its
        // completed count and stays owed.
        if (cell.last_seconds > 0.0) {
            const auto age = [&](const ArmPrice& price) {
                return cell.churn ? std::max(price.stamp, price.provisional_stamp) : price.stamp;
            };
            std::uint32_t oldest = 0;
            for (std::uint32_t arm = 1; arm <= z; ++arm) {
                const ArmPrice& price = cell.arms[arm];
                const ArmPrice& best  = cell.arms[oldest];
                if (age(price) < age(best) ||
                    (age(price) == age(best) && price.provisional_stamp < best.provisional_stamp)) {
                    oldest = arm;
                }
            }
            const std::uint32_t audits = cell.arms[oldest].audits;
            const auto shift           = static_cast<std::uint32_t>(std::countr_zero(
                audits == std::numeric_limits<std::uint32_t>::max() ? 1U : audits + 1U));
            const std::uint32_t length =
                shift >= 6 ? kChainLongRounds : std::min(kChainLongRounds, b << shift);
            if (cell.audit_credit >= length * cell.last_seconds) {
                return start(k, c, oldest, ChainRole::Audit, length);
            }
        }
        // 2. A requested confirmation.
        if (cell.confirm != kChainNoArm) {
            const std::uint32_t arm = cell.confirm;
            cell.confirm            = kChainNoArm;
            if (arm <= z) {
                const std::uint32_t length =
                    arm == 0 ? kChainLongRounds : std::max(b, kChainMemory / 2);
                return start(k, c, arm, ChainRole::Confirm, length);
            }
        }
        // 3. Anchors: M, then K1, then K0 when it could beat both.
        const auto rate = [&](std::uint32_t arm) { return panel.rate(arm); };
        if (panel.sources[m] == ChainPriceSource::Missing ||
            panel.sources[m] == ChainPriceSource::Interpolated) {
            return start(k, c, m, ChainRole::Anchor, b);
        }
        if (!observed(cell.arms[1])) { return start(k, c, 1, ChainRole::Anchor, b); }
        if (!observed(cell.arms[0]) && rate(m) < (1.0 + 3.0 * kChainHysteresis) * rate(1)) {
            return start(k, c, 0, ChainRole::Anchor, b);
        }
        // 4. A requested reference check at K0, unless K0's price is fresh.
        if (cell.reference_check && cell.arms[0].weight > 0 &&
            cell.clock - cell.arms[0].stamp < kChainLongRounds) {
            cell.reference_check = false;
        }
        if (cell.reference_check) {
            cell.reference_check     = false;
            const std::uint64_t half = cell.clock / 2;
            const std::uint64_t floor =
                std::bit_floor(std::max<std::uint64_t>(kChainMemory / 2, half));
            const auto length =
                static_cast<std::uint32_t>(std::min<std::uint64_t>(kChainLongRounds, floor));
            return start(k, c, 0, ChainRole::Reference, length);
        }
        // 5. Rank, keeping the incumbent within the hysteresis.
        const std::uint32_t h = ranked;
        // A K0 run holds for H rounds, then buys one funded K1 round for acceptance only when K1
        // could pay for itself at the prior first-hop rate, or one funded K1 block for timing when
        // K1's price is within one shock above that gate on weak or stale evidence.
        if (cell.incumbent == 0 && cell.zero_run > 0) {
            if (cell.zero_run < kChainMemory) { return start(k, c, 0, ChainRole::Use, b); }
            constexpr double kPriorFirstHop = (kChainPriorTrials - 1.0) / kChainPriorTrials;
            if (panel.seconds[1] < panel.seconds[0] * (1.0 + kPriorFirstHop)) {
                const double fraction =
                    std::max(std::sqrt(kChainHysteresis), 1.0 - rate(1) / rate(0));
                if (cell.challenge_credit >= fraction * panel.seconds[1]) {
                    return start(k, c, 1, ChainRole::AcceptanceProbe, 1, fraction);
                }
            }
            const ArmPrice& k1 = cell.arms[1];
            const bool weak    = k1.weight <= 2 || cell.clock - k1.stamp >= kChainLongRounds;
            if (h == 0 && weak && panel.sources[1] == ChainPriceSource::Measured &&
                panel.seconds[1] >= panel.seconds[0] * (1.0 + kPriorFirstHop) &&
                panel.seconds[1] <
                    panel.seconds[0] * (1.0 + kPriorFirstHop) * (1.0 + kChainShock)) {
                const double fraction =
                    std::max(std::sqrt(kChainHysteresis), 1.0 - rate(1) / rate(0));
                if (cell.challenge_credit >= fraction * b * panel.seconds[1]) {
                    return start(k, c, 1, ChainRole::Challenge, b, fraction);
                }
            }
            if (h == 0) { return start(k, c, 0, ChainRole::Use, b); }
        }
        // 6. Learn: measure a winner known only by suggestion, else fund the best optimistic
        // challenger.
        if (panel.sources[h] != ChainPriceSource::Measured &&
            panel.sources[h] != ChainPriceSource::Singleton) {
            return start(k, c, h, ChainRole::Learn, b);
        }
        std::uint32_t challenger = h;
        double best              = 0.0;
        for (std::uint32_t arm = 0; arm <= z; ++arm) {
            if (arm == h) { continue; }
            double score = rate(arm);
            if (panel.sources[arm] == ChainPriceSource::Measured ||
                panel.sources[arm] == ChainPriceSource::Singleton) {
                const double rows =
                    std::min<double>(cell.arms[arm].rows, static_cast<double>(c) * kChainMemory);
                const double u =
                    std::sqrt(panel.variance[arm] * c / (rows + kChainMemory)) / panel.tokens[arm];
                score *= 1.0 + u / 2.0;
            } else {
                score *= 1.0 + kChainShock;
            }
            if (score > best) {
                best       = score;
                challenger = arm;
            }
        }
        if (challenger != h && best > (1.0 + kChainHysteresis) * rate(h)) {
            const double fraction =
                std::max(std::sqrt(kChainHysteresis), 1.0 - rate(challenger) / rate(h));
            if (cell.challenge_credit >= fraction * b * panel.seconds[challenger]) {
                return start(k, c, challenger, ChainRole::Challenge, b, fraction);
            }
        }
        // 7. Use.
        return start(k, c, h, ChainRole::Use, b);
    }

    void learn_acceptance(std::span<const ChainOutcome<MaxK>> rows, std::uint32_t arm) {
        // The bounded-sum change detector over rows that tried their first hop.
        double departure    = 0.0;
        std::uint32_t tried = 0;
        for (const ChainOutcome<MaxK>& row : rows) {
            if (!row.complete || row.extent == 0) { continue; }
            departure += (row.depth >= 1 ? 1.0 : 0.0) - chain_first_hop(*row.evidence);
            ++tried;
        }
        if (tried != 0 && 2.0 * departure * departure > tried * std::log(2.0 / kChainCreditShare)) {
            for (const ChainOutcome<MaxK>& row : rows) {
                if (row.complete && row.extent != 0) { chain_clear_counts(*row.evidence); }
            }
            events_ |= kChainEventAcceptanceReset;
        }
        for (const ChainOutcome<MaxK>& row : rows) {
            if (!row.committed) { continue; }
            chain_observe(*row.evidence, arm, row.extent,
                          row.complete ? std::optional<std::uint32_t>(row.depth) : std::nullopt);
        }
    }

    void add_provisional(Cell& cell, std::uint32_t arm, double seconds) {
        ArmPrice& price    = cell.arms[arm];
        price.provisionals = std::min(price.provisionals + 1, kChainPriceWeight);
        price.provisional += (seconds - price.provisional) / price.provisionals;
        price.provisional_stamp = cell.clock;
        events_ |= kChainEventProvisional;
    }

    void invalidate(Cell& cell, std::uint32_t keep) {
        for (std::uint32_t arm = 1; arm < kArms; ++arm) {
            if (arm == keep) { continue; }
            ArmPrice& price    = cell.arms[arm];
            price.seconds      = 0.0;
            price.reference    = 0.0;
            price.provisional  = 0.0;
            price.weight       = 0;
            price.provisionals = 0;
            price.rows         = 0;
        }
        events_ |= kChainEventInvalidated;
    }

    // Moves a drafting arm's stored price (and its drift reference) to K0's current level, the
    // level its quote uses, before a new block is compared with and averaged into it, so the mean
    // never mixes two levels. A price measured before K0 had one is paired at its next update.
    static void rebase(Cell& cell, ArmPrice& price, std::uint32_t c) noexcept {
        if (price.weight == 0 || cell.arms[0].weight == 0 || price.paired <= 0.0) { return; }
        const double scale = level_scale(cell, price, c);
        price.seconds *= scale;
        price.reference *= scale;
        price.paired = cell.arms[0].seconds;
    }

    // Ends the current K0 run, so the next decision ranks freely.
    static void release_hold(Cell& cell) noexcept { cell.zero_run = 0; }

    void update_price(Cell& cell, std::uint32_t arm, double seconds, std::uint32_t clean,
                      std::uint32_t c, bool replace, double departure) {
        ArmPrice& price = cell.arms[arm];
        update_         = PriceUpdate{.arm    = static_cast<std::uint8_t>(arm),
                                      .before = price.weight > 0 ? price.seconds : 0.0,
                                      .band   = departure};
        if (replace) { price.weight = 0; }
        price.weight = std::min(price.weight + 1, kChainPriceWeight);
        price.seconds += (seconds - price.seconds) / price.weight;
        price.paired            = cell.arms[0].seconds;
        price.stamp             = std::max<std::uint64_t>(cell.clock, 1);
        price.rows              = std::min(price.rows + clean * c, c * kChainMemory);
        price.provisional       = 0.0;
        price.provisionals      = 0;
        price.provisional_stamp = 0;
        update_.after           = price.seconds;
        events_ |= replace ? kChainEventPriceReplaced : kChainEventPriceUpdated;
        if (replace) {
            price.reference = price.seconds;
            return;
        }
        // Gradual drift against the first price since the last replacement, beyond delta and the
        // spread's interval for a mean of at least one round per block in the price.
        const double drift = band(cell, price.weight);
        if (price.seconds > price.reference * (1.0 + drift)) {
            if (arm == 0) {
                cell.confirm = 0;
                events_ |= kChainEventConfirmation;
            } else {
                cell.reference_check = true;
                events_ |= kChainEventReferenceCheck;
            }
            price.reference = price.seconds;
        } else if (arm == 0 && price.seconds < price.reference * (1.0 - drift)) {
            invalidate(cell, 0);
            release_hold(cell);
            price.reference = price.seconds;
        }
    }

    // The beta-level interval of a mean of `rounds` durations under the cell's relative spread, or
    // 0 until a price weight's worth of rounds estimates the spread.
    [[nodiscard]] static double spread_band(const Cell& cell, double rounds) noexcept {
        if (cell.spread_rounds < kChainPriceWeight) { return 0.0; }
        return kChainDepartureZ * std::sqrt(cell.spread / rounds);
    }

    // The relative half-width within which a mean of `rounds` clean durations agrees with a price:
    // delta, or the spread's interval when wider. Deterministic timing keeps delta exactly.
    [[nodiscard]] static double band(const Cell& cell, double rounds) noexcept {
        return std::max(kChainShock, spread_band(cell, rounds));
    }

    // Adds the block's tail durations to the cell's spread, as deviations relative to the arm's
    // current price.
    void observe_spread(Cell& cell, const ArmPrice& price, std::uint32_t head,
                        std::uint32_t m) const noexcept {
        if (price.weight == 0 || price.seconds <= 0.0) { return; }
        for (std::uint32_t i = head; i < m; ++i) {
            const double deviation = block_.durations[i] / price.seconds - 1.0;
            cell.spread_rounds     = std::min(cell.spread_rounds + 1, kChainLongRounds);
            cell.spread += (deviation * deviation - cell.spread) / cell.spread_rounds;
        }
    }

    // Ends the block, completed or cut, and applies its measurement.
    void end_block(bool completed) {
        Cell& cell            = cells_[block_.cell];
        const std::uint32_t a = block_.arm;
        const std::uint32_t m = block_.clean;
        const ChainRole role  = block_.role;
        const bool alarm      = role == ChainRole::Confirm || role == ChainRole::Reference;
        events_ |= completed ? kChainEventBlockCompleted : kChainEventBlockCut;
        block_.active = false;
        if (!completed && m <= 1) { cell.churn = true; }
        if (completed && m >= 2) { cell.churn = false; }
        if (m == 0) {
            previous_arm_ = kChainNoArm;
            return;
        }
        if (role == ChainRole::AcceptanceProbe) {
            previous_arm_ = completed ? static_cast<std::uint8_t>(a) : kChainNoArm;
            return;
        }
        const std::uint32_t head = m / 2;
        double tail_sum          = 0.0;
        double head_sum          = 0.0;
        for (std::uint32_t i = 0; i < m; ++i) {
            (i < head ? head_sum : tail_sum) += block_.durations[i];
        }
        const double tail = tail_sum / (m - head);
        if (m == 1 || (!completed && alarm)) {
            // A singleton, or a cut alarm, stays provisional until confirmed.
            add_provisional(cell, a, tail);
            previous_arm_ = completed ? static_cast<std::uint8_t>(a) : kChainNoArm;
            return;
        }
        const double head_mean = head_sum / head;
        trace_.head_tail       = m;
        trace_.head_seconds    = head_mean;
        trace_.tail_seconds    = tail;
        // Head and tail disagree beyond half of delta and beyond the spread's interval for the
        // difference of their means: the block is still settling.
        const double tail_rounds = static_cast<double>(m - head);
        const double settle_band =
            std::max(kChainShock / 2.0, spread_band(cell, 1.0 / (1.0 / head + 1.0 / tail_rounds)));
        const bool moving = std::abs(head_mean - tail) > settle_band * std::max(head_mean, tail);
        if (moving && cell.base_rounds == kChainBaseRounds) {
            cell.base_rounds = kChainSlowBaseRounds;
            events_ |= kChainEventSlowBase;
        }
        if (completed && alarm && moving && block_.length < kChainLongRounds) {
            block_.length = std::min(2 * block_.length, kChainLongRounds);
            block_.active = true;
            events_ |= kChainEventAlarmExtended;
            return;
        }
        const double departure = band(cell, tail_rounds);
        if (a > 0) { rebase(cell, cell.arms[a], block_.rows); }
        observe_spread(cell, cell.arms[a], head, m);
        apply_rules(cell, a, tail, departure, role, block_.previous == a, completed, m,
                    block_.rows);
        if (completed && role == ChainRole::Audit) {
            cell.arms[a].audits =
                std::min(cell.arms[a].audits + 1, std::numeric_limits<std::uint32_t>::max() - 1);
        }
        previous_arm_ = completed ? static_cast<std::uint8_t>(a) : kChainNoArm;
    }

    // departure: the relative band within which the tail agrees with the arm's price (band()).
    void apply_rules(Cell& cell, std::uint32_t a, double tail, double departure, ChainRole role,
                     bool same, bool completed, std::uint32_t clean, std::uint32_t c) {
        const ArmPrice& price = cell.arms[a];
        const bool alarm      = role == ChainRole::Confirm || role == ChainRole::Reference;
        if (price.weight == 0) {
            update_price(cell, a, tail, clean, c, true, departure);
            return;
        }
        const double t = price.seconds;
        if (alarm) {
            if (same && a > 0 && tail > (1.0 + departure) * t) {
                cell.reference_check = true;
                events_ |= kChainEventReferenceCheck;
            }
            if (same && a == 0 && tail < (1.0 - departure) * t) {
                invalidate(cell, 0);
                release_hold(cell);
            }
            update_price(cell, a, tail, clean, c, true, departure);
            return;
        }
        if (role == ChainRole::Audit && completed && clean >= kChainMemory) {
            update_price(cell, a, tail, clean, c, true, departure);
            return;
        }
        if (std::abs(tail / t - 1.0) <= departure) {
            update_price(cell, a, tail, clean, c, false, departure);
            return;
        }
        if (cell.incumbent == 0 && a > 0 && tail < t) {
            invalidate(cell, a);
            release_hold(cell);
        }
        const auto defer = [&](std::uint32_t arm) {
            cell.confirm = static_cast<std::uint8_t>(arm);
            events_ |= kChainEventConfirmation | kChainEventSampleDeferred;
        };
        // A tail outside the band is confirmed by an alarm block of the same arm before its price
        // moves: K0 slower while used or faster right after another K0 block, a drafting arm
        // slower right after itself, and a used arm departing after another arm. A short tail can
        // hold several slow rounds by chance; the alarm's longer tail replaces the price, and a
        // confirmed drafting slowdown schedules the K0 reference check (the alarm rules above).
        const bool k0_alarm =
            a == 0 && ((tail > t && role == ChainRole::Use) || (same && tail < t));
        const bool drafting_slowdown = same && a > 0 && tail > t;
        if (k0_alarm || drafting_slowdown || (role == ChainRole::Use && !same)) {
            defer(a);
        } else {
            update_price(cell, a, tail, clean, c, true, departure);
        }
    }

    std::uint32_t max_rows_;
    std::uint32_t bands_;
    std::vector<Cell> cells_;
    Block block_;
    std::uint64_t blocks_ = 0;

    // The price change of the current round, for the trace.
    struct PriceUpdate {
        std::uint8_t arm = kChainNoArm;
        double before    = 0.0;
        double after     = 0.0;
        double band      = 0.0;
    } update_;

    // The cell, membership and legal ceiling of the last decision: a change of any is a
    // discontinuity.
    std::uint32_t cell_         = std::numeric_limits<std::uint32_t>::max();
    std::uint64_t membership_   = 0;
    std::uint32_t legal_max_    = 0;
    std::uint8_t previous_arm_  = kChainNoArm;
    bool pending_               = false;
    std::uint32_t pending_cell_ = 0;
    std::uint32_t pending_rows_ = 0;
    std::uint32_t pending_arm_  = 0;
    ChainRole pending_role_     = ChainRole::Compulsory;
    ChainTrace<MaxK> trace_;
    // ChainEvent bits accumulated since the last resolve (interrupts included).
    std::uint16_t events_ = 0;
};

} // namespace ninfer::runtime
