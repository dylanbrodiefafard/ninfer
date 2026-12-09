#pragma once

#include "runtime/generation/adaptive_draft.h"
#include "targets/qwen4/impl/config.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <span>
#include <thread>
#include <variant>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

enum class LoggedSampler : std::uint8_t { Greedy, PLess, Filtered };
enum class LoggedOutcome : std::uint8_t { Completed, Cancelled, Failed };

[[nodiscard]] inline LoggedSampler logged_sampler(float temperature, bool p_less) noexcept {
    if (temperature <= 0.0F) { return LoggedSampler::Greedy; }
    return p_less ? LoggedSampler::PLess : LoggedSampler::Filtered;
}

struct LoggedSpeculationRound {
    std::uint64_t request     = 0;
    std::uint64_t batch       = 0;
    std::size_t concurrency   = 0;
    bool helper               = false;
    std::size_t k             = 0; // verification arm
    std::size_t draft_k       = 0;
    std::int32_t draft_extent = 0; // room before gating
    std::int32_t extent       = 0;
    std::int32_t accepted     = 0;
    std::int32_t published    = 0;
    bool full_walk            = false;
    LoggedSampler sampler     = LoggedSampler::Greedy;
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
    std::size_t k           = 0; // verification arm
    std::size_t draft_k     = 0;
    bool helper             = false;
    bool split              = false;
    // False when the round's device stamps were not in stream order: its per-card times are 0.
    bool valid = true;
    // Adaptive rounds: whether the arm was an exploration override, and the source of its
    // round-time estimate when the picker chose it (Unknown for fixed and forced arms).
    bool explored                           = false;
    runtime::AdaptiveTimeSource time_source = runtime::AdaptiveTimeSource::Unknown;
    double replay_ms                        = 0.0;
    double wall_ms                          = 0.0; // decode_round entry through Forward resolution
    std::uint64_t tail_misses               = 0;
    double link_5090_mb                     = 0.0;
    double wait_5090_ms = 0.0, busy_r9700_ms = 0.0, wait_r9700_ms = 0.0, lead_r9700_ms = 0.0;
    std::uint64_t helper_routes = 0;
    double link_r9700_mb        = 0.0;
};

using SpeculationLogRecord =
    std::variant<LoggedSpeculationRound, LoggedSpeculationRequest, LoggedRoundTiming>;

// SPSC ring: the Engine executor is the sole producer; the I/O thread is the sole consumer.
// An entire batch fits or drops together. Producer never allocates, locks, or waits for I/O.
class SpeculationLogQueue {
public:
    static constexpr std::size_t capacity = 4096;
    [[nodiscard]] bool try_push(std::span<const SpeculationLogRecord> batch) noexcept;
    [[nodiscard]] bool try_pop(SpeculationLogRecord& record) noexcept;

private:
    std::array<SpeculationLogRecord, capacity> records_{};
    alignas(64) std::atomic<std::uint64_t> written_{0};
    alignas(64) std::atomic<std::uint64_t> read_{0};
};

// Owns one exclusive append session on a regular file. Construction performs I/O; submit is
// executor-thread-only and never waits for I/O. The owner must stop the producer before
// destroying the log. Destruction joins the writer after it drains the at most one ringful still
// queued, appends the final drops record, flushes, and closes; these writes cannot be
// interrupted, so a stalled filesystem stalls destruction until its writes return.
class SpeculationLog {
public:
    explicit SpeculationLog(const std::filesystem::path& path);
    ~SpeculationLog();
    SpeculationLog(const SpeculationLog&)            = delete;
    SpeculationLog& operator=(const SpeculationLog&) = delete;

    void submit(std::span<const SpeculationLogRecord> batch) noexcept;
    [[nodiscard]] std::uint64_t dropped() const noexcept;

private:
    struct CloseFile {
        void operator()(std::FILE* file) const noexcept;
    };

    using File = std::unique_ptr<std::FILE, CloseFile>;
    static File open(const std::filesystem::path& path);
    void run(const std::stop_token& stop) noexcept;

    File file_;
    SpeculationLogQueue queue_;
    std::atomic<std::uint64_t> dropped_{0};
    std::atomic<bool> failed_{false};
    std::jthread writer_;
};

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
