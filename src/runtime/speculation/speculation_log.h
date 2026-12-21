#pragma once

// The speculation log (--speculation-log): numeric lane-round, batch-timing and request records of
// a speculative Engine, appended as JSONL by a host writer thread (docs/serving.md, "Speculation
// and route telemetry"). Targets fill the records; this file owns the queue, the file session and
// the wire format.

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <thread>
#include <variant>

namespace ninfer::runtime::speculation {

// Draft columns a round record carries at most: the widest chain any target drafts (Flash-Next's
// DFlash2 K7; DeepSeek's DSpark drafts at most five).
inline constexpr std::size_t kLoggedMaxDraftTokens = 7;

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
    std::array<float, kLoggedMaxDraftTokens> top1{};
    // Request-local first-hop exposure entering the round (adaptive DSpark only).
    std::optional<float> draft_hop0_exposure = std::nullopt;
};

struct LoggedSpeculationRequest {
    std::uint64_t request       = 0;
    std::uint32_t prompt_tokens = 0;
    std::size_t output_tokens   = 0;
    LoggedSampler sampler       = LoggedSampler::Greedy;
    float temperature           = 0.0F;
    LoggedOutcome outcome       = LoggedOutcome::Completed;
};

struct LoggedDraftTiming {
    double draft_ms                  = 0.0;
    double settlement_ms             = 0.0;
    std::uint64_t graph_preparations = 0;
    std::uint64_t graph_evictions    = 0;
    std::uint64_t graph_recaptures   = 0;
    // Static label for the policy decision, shared by the whole batch.
    std::string_view role;
};

// The timing and exchange volume of one settled batch: times in milliseconds, link payloads in
// megabytes. `replay_ms` is the target's round time (Flash-Next: the 5090 stream time of the round,
// round_timing.h RoundSides; DeepSeek: the wall time of the settled Program transaction). The
// transfer fields (tail_misses, link_5090_mb and, with `helper`, the per-card helper fields) are
// meaningful only with `transfers`, the per-card times only when `valid`.
struct LoggedRoundTiming {
    std::uint64_t batch     = 0;
    std::size_t concurrency = 0;
    std::size_t k           = 0;
    bool helper             = false;
    bool split              = false;
    // False when the round's device stamps were not in stream order: its per-card times are 0.
    bool valid       = true;
    double replay_ms = 0.0;
    // Whether the target measured the transfer fields below; without them the record omits them.
    bool transfers            = true;
    std::uint64_t tail_misses = 0;
    double link_5090_mb       = 0.0;
    double wait_5090_ms = 0.0, busy_r9700_ms = 0.0, wait_r9700_ms = 0.0, lead_r9700_ms = 0.0;
    std::uint64_t helper_routes            = 0;
    double link_r9700_mb                   = 0.0;
    std::optional<LoggedDraftTiming> draft = std::nullopt;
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

} // namespace ninfer::runtime::speculation
