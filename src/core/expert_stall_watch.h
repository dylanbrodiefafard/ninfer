#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <stop_token>
#include <thread>

namespace ninfer {

inline constexpr std::chrono::seconds kExpertStallBound{15};

enum class ExpertStallPhase : std::uint8_t {
    Idle,
    DecodeResponses,
    PrefillResponses,
    RouteIds,
    ForwardStaging,
    CudaDraftSubmit,
    CudaStatus,
    HipComputeJoin,
    HipResponseJoin,
    PrefillAnswerJoin,
    CudaComputeJoin,
    CudaPublishJoin,
    CudaMaskJoin,
    CudaAuxiliaryJoin,
    MailboxClose,
    PrefillOrder,
    PrefillWorkerJoin,
};

enum class ExpertStallHelper : std::uint8_t { First = 1, Second = 2 };

struct ExpertStallActivity {
    std::uint64_t progress = 0;
    std::uint8_t helpers   = 0; // ExpertStallHelper bits in startup order.
};

// Host-only decision logic; one observer supplies the clock and independent completion counters.
// A phase change without a completion is not progress.
class ExpertStallProgress {
public:
    using Clock = std::chrono::steady_clock;

    struct Sample {
        ExpertStallPhase phase;
        std::uint64_t completions;
        std::uint64_t publications;
        std::uint8_t helpers = 0;

        [[nodiscard]] bool operator==(const Sample&) const noexcept = default;
    };

    [[nodiscard]] std::optional<Clock::duration> observe(Sample sample,
                                                         Clock::time_point now) noexcept;

private:
    Sample last_{.phase = ExpertStallPhase::Idle, .completions = 0, .publications = 0};
    Clock::time_point progressed_at_{};
};

// One owner publishes outstanding work and phase changes; the independent observer never calls a
// runtime or takes a lock. The progress source samples monotonic counters with lock-free atomic
// loads only and must not throw. Its backing must outlive this watch.
class ExpertStallWatch {
public:
    explicit ExpertStallWatch(std::function<ExpertStallActivity()> source = {});

    // One round per helper, all of the same traffic kind. Open rounds keep the response phase
    // armed even after the last publication or HIP join, until CUDA joins and mailbox close.
    void begin(ExpertStallHelper helper, ExpertStallPhase phase) noexcept;
    void helper_joined(ExpertStallHelper helper) noexcept;
    void settled(ExpertStallHelper helper) noexcept;

    // A dependent host join may sample completions and helper attribution even while idle.
    [[nodiscard]] ExpertStallActivity activity() const noexcept;

    // Marks one blocking call on the owner thread and restores the enclosing phase on return.
    // Call completed() only after a dependency retired, not on a query that found it pending.
    // With no watch the call is unmonitored.
    class Wait {
    public:
        Wait(ExpertStallWatch* watch, ExpertStallPhase phase) noexcept;
        ~Wait();
        Wait(const Wait&)            = delete;
        Wait& operator=(const Wait&) = delete;

        void completed() noexcept { completed_ = true; }

        // A successful mailbox begin has replaced this phase with its response watch. Do not
        // restore the pre-submission phase on exit. No helper is marked outstanding by the wait.
        void handoff_to_round() noexcept { watch_ = nullptr; }

    private:
        ExpertStallWatch* watch_;
        ExpertStallPhase previous_ = ExpertStallPhase::Idle;
        bool completed_            = false;
    };

private:
    [[nodiscard]] ExpertStallProgress::Sample sample() const noexcept;
    ExpertStallPhase publish(ExpertStallPhase phase, bool completed) noexcept;
    void run(std::stop_token stop) const;

    // Publish the phase and outstanding HIP obligations with the start/completion counter so
    // an observer can confirm that the same work is still outstanding before reporting expiry.
    std::uint8_t rounds_  = 0;
    std::uint8_t helpers_ = 0;
    std::atomic<std::uint64_t> state_{0};
    std::function<ExpertStallActivity()> source_;
    std::jthread thread_;
};

} // namespace ninfer
