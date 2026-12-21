#pragma once

#include "runtime/generation/adaptive_draft.h"
#include "runtime/generation/record_log.h"
#include "targets/qwen4/impl/config.h"

#include <array>
#include <cstdint>
#include <string>
#include <variant>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

enum class LoggedSampler : std::uint8_t { Greedy, PLess, Filtered };
enum class LoggedOutcome : std::uint8_t { Completed, Cancelled, Failed };

[[nodiscard]] inline LoggedSampler logged_sampler(float temperature, bool p_less) noexcept {
    if (temperature <= 0.0F) { return LoggedSampler::Greedy; }
    return p_less ? LoggedSampler::PLess : LoggedSampler::Filtered;
}

struct LoggedSpeculationRound {
    std::uint64_t request   = 0;
    std::uint64_t batch     = 0;
    std::size_t concurrency = 0;
    bool helper             = false;
    std::size_t k           = 0;
    std::int32_t extent     = 0;
    std::int32_t accepted   = 0;
    std::int32_t published  = 0;
    bool full_walk          = false;
    LoggedSampler sampler   = LoggedSampler::Greedy;
    // First-hop evidence available when the picker chose this round's arm.
    float prior_hazard_exposure = 0.0F;
    std::array<float, kDflashMaxK> top1{};
};

struct LoggedSpeculationRequest {
    std::uint64_t request       = 0;
    std::uint32_t prompt_tokens = 0;
    std::size_t output_tokens   = 0;
    LoggedSampler sampler       = LoggedSampler::Greedy;
    float temperature           = 0.0F;
    LoggedOutcome outcome       = LoggedOutcome::Completed;
};

// The per-card timing and exchange volume of one settled batch (round_timing.h, RoundSides):
// times in milliseconds, link payloads in megabytes. The helper fields are meaningful only with
// `helper`, its times only when `valid`.
struct LoggedRoundTiming {
    std::uint64_t batch     = 0;
    std::size_t concurrency = 0;
    std::size_t k           = 0;
    bool helper             = false;
    bool split              = false;
    // False when the round's device stamps were not in stream order: its per-card times are 0.
    bool valid = true;
    // Adaptive rounds: whether the arm was an exploration override, and the source of its
    // round-time estimate when the picker chose it (Unknown for fixed and forced arms).
    bool explored                           = false;
    runtime::AdaptiveTimeSource time_source = runtime::AdaptiveTimeSource::Unknown;
    double replay_ms                        = 0.0;
    std::uint64_t tail_misses               = 0;
    double link_5090_mb                     = 0.0;
    double wait_5090_ms = 0.0, busy_r9700_ms = 0.0, wait_r9700_ms = 0.0, lead_r9700_ms = 0.0;
    std::uint64_t helper_routes = 0;
    double link_r9700_mb        = 0.0;
};

using SpeculationLogRecord =
    std::variant<LoggedSpeculationRound, LoggedSpeculationRequest, LoggedRoundTiming>;

// One JSON line per record, schema version 1 (tools/debug/qwen3_8_flash_next/
// analyze_speculation_log.py reads it).
[[nodiscard]] std::string encode_speculation_record(const SpeculationLogRecord& record);

using SpeculationLogQueue = runtime::RecordQueue<SpeculationLogRecord>;
using SpeculationLog      = runtime::RecordLog<SpeculationLogRecord, encode_speculation_record, 1>;

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
