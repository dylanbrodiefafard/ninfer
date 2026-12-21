#pragma once

// The numeric speculation log of the adaptive chain controller's Programs (Qwen4-35B-A3B DFlash2
// and Mistral 5 Nano MTP), schema version 3: one start record per Program, one batch record per
// settled or discarded speculative round with its row records, and one record per finished
// request. No text or token ids. tools/debug/adaptive_chain/analyze_chain_log.py reads it.

#include "runtime/generation/adaptive_chain.h"
#include "runtime/generation/adaptive_draft.h"
#include "runtime/generation/record_log.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <variant>

namespace ninfer::runtime {

// The largest chain the log describes: arms 0 .. kChainLogMaxK.
inline constexpr std::uint32_t kChainLogMaxK = 7;

enum class ChainLogBackend : std::uint8_t { DFlash, Mtp };
// How the round's arm was selected: by the controller, the startup width, or the qualification
// override.
enum class ChainLogSelection : std::uint8_t { Adaptive, Fixed, Forced };
enum class ChainLogOutcome : std::uint8_t { Completed, Cancelled, Failed };

struct ChainLogStart {
    ChainLogBackend backend     = ChainLogBackend::DFlash;
    ChainLogSelection selection = ChainLogSelection::Adaptive;
    std::uint32_t ceiling       = 0;
    std::uint32_t lanes         = 0;
    std::int64_t context_tokens = 0;
};

/**
 * One speculative round. seconds is the host service time the controller was given (choice through
 * settlement), device_ms the round's device replay time where the Program measures one (0
 * otherwise). The decision fields are the controller trace of the round (adaptive_chain.h); a
 * fixed or forced round leaves them at their defaults apart from arm and c.
 */
struct ChainLogBatch {
    std::uint64_t batch         = 0;
    std::uint64_t start_us      = 0; // steady-clock microseconds at the choice
    std::uint32_t c             = 0;
    std::uint64_t membership    = 0;
    std::uint32_t cell          = 0;
    std::int64_t frontier       = 0;
    std::uint32_t legal_max     = 0;
    std::uint32_t arm           = 0;
    ChainLogSelection selection = ChainLogSelection::Adaptive;
    ChainRole role              = ChainRole::Use;
    std::uint8_t incumbent      = kChainNoArm;
    std::uint64_t block         = 0;
    std::uint32_t position      = 0;
    std::uint32_t length        = 0;
    AdaptiveTimingSample timing = AdaptiveTimingSample::Clean;
    bool exchange               = false;
    bool discarded              = false; // no row published
    double seconds              = 0.0;
    double device_ms            = 0.0;
    std::uint16_t events        = 0;
    std::uint32_t head_tail     = 0;
    double head_seconds         = 0.0;
    double tail_seconds         = 0.0;
    double audit_credit         = 0.0;
    double challenge_credit     = 0.0;
    std::uint16_t prior_events  = 0;
    std::uint8_t ranked         = kChainNoArm;
    std::uint64_t age           = 0;
    std::uint8_t update_arm     = kChainNoArm;
    double update_before        = 0.0;
    double update_after         = 0.0;
    double update_band          = 0.0;
    std::array<double, kChainLogMaxK + 1> tokens{};
    std::array<double, kChainLogMaxK + 1> arm_seconds{};
    std::array<ChainPriceSource, kChainLogMaxK + 1> sources{};
    // Routed-expert records the round read from host memory (0 where the Program has none).
    std::uint64_t host_reads = 0;
};

/**
 * One row of a round. depth is the device's accepted drafts, raw_count its device count before
 * licensing, licensed the count after mask exchange and published the count resolve published;
 * complete marks a trial (adaptive_chain.h ChainOutcome). predicted is the row's expected yield at
 * the executed arm before the round's update and first_hop its common first-hop estimate.
 */
struct ChainLogRow {
    std::uint64_t batch     = 0;
    std::uint64_t request   = 0;
    std::uint32_t row       = 0;
    AdaptiveDraftLaw law    = AdaptiveDraftLaw::Greedy;
    float temperature       = 0.0F;
    float draft_temperature = 0.0F;
    std::uint32_t cap       = 0;
    std::uint32_t extent    = 0;
    std::uint32_t depth     = 0;
    std::uint32_t raw_count = 0;
    std::uint32_t licensed  = 0;
    std::uint32_t published = 0;
    bool mask_valid         = true;
    bool complete           = false;
    double predicted        = 0.0;
    double first_hop        = 0.0;
};

struct ChainLogRequest {
    std::uint64_t request       = 0;
    std::uint32_t prompt_tokens = 0;
    std::uint64_t output_tokens = 0;
    AdaptiveDraftLaw law        = AdaptiveDraftLaw::Greedy;
    float temperature           = 0.0F;
    ChainLogOutcome outcome     = ChainLogOutcome::Completed;
};

using ChainLogRecord = std::variant<ChainLogStart, ChainLogBatch, ChainLogRow, ChainLogRequest>;

[[nodiscard]] std::string encode_chain_log_record(const ChainLogRecord& record);

using ChainLog = RecordLog<ChainLogRecord, encode_chain_log_record, 3>;

// Copies an adaptive round's controller trace into its batch record.
template <std::uint32_t MaxK>
void chain_log_trace(ChainLogBatch& batch, const ChainTrace<MaxK>& trace) noexcept {
    static_assert(kChainLogMaxK >= MaxK);
    batch.cell             = trace.cell;
    batch.role             = trace.role;
    batch.incumbent        = trace.incumbent;
    batch.block            = trace.block;
    batch.position         = trace.position;
    batch.length           = trace.length;
    batch.events           = trace.events;
    batch.prior_events     = trace.prior_events;
    batch.head_tail        = trace.head_tail;
    batch.head_seconds     = trace.head_seconds;
    batch.tail_seconds     = trace.tail_seconds;
    batch.audit_credit     = trace.audit_credit;
    batch.challenge_credit = trace.challenge_credit;
    batch.ranked           = trace.ranked;
    batch.age              = trace.age;
    batch.update_arm       = trace.update_arm;
    batch.update_before    = trace.update_before;
    batch.update_after     = trace.update_after;
    batch.update_band      = trace.update_band;
    std::ranges::copy(trace.tokens, batch.tokens.begin());
    std::ranges::copy(trace.seconds, batch.arm_seconds.begin());
    std::ranges::copy(trace.sources, batch.sources.begin());
}

} // namespace ninfer::runtime
