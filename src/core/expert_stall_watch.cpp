#include "core/expert_stall_watch.h"

#include "core/unrecoverable_failure.h"

#include <array>
#include <cstdio>
#include <string_view>
#include <utility>

namespace ninfer {
namespace {

constexpr unsigned kPhaseBits       = 8;
constexpr unsigned kStateBits       = kPhaseBits + 2;
constexpr std::uint64_t kPhaseMask  = (std::uint64_t{1} << kPhaseBits) - 1;
constexpr std::uint64_t kHelperMask = 3;
constexpr std::chrono::milliseconds kPollInterval{50};
static_assert(std::atomic<std::uint64_t>::is_always_lock_free);

const char* helper_names(std::uint8_t helpers) noexcept {
    switch (helpers) {
    case 1:
        return "0";
    case 2:
        return "1";
    case 3:
        return "0, 1";
    default:
        return "none (host wait)";
    }
}

const char* phase_name(ExpertStallPhase phase) noexcept {
    switch (phase) {
    case ExpertStallPhase::Idle:
        return "idle";
    case ExpertStallPhase::DecodeResponses:
        return "decode response publication";
    case ExpertStallPhase::PrefillResponses:
        return "prefill response publication";
    case ExpertStallPhase::RouteIds:
        return "CUDA route-ID event";
    case ExpertStallPhase::ForwardStaging:
        return "CUDA forward staging event";
    case ExpertStallPhase::CudaDraftSubmit:
        return "CUDA draft submission";
    case ExpertStallPhase::CudaStatus:
        return "CUDA round status query";
    case ExpertStallPhase::HipComputeJoin:
        return "HIP compute stream join";
    case ExpertStallPhase::HipResponseJoin:
        return "HIP response stream join";
    case ExpertStallPhase::PrefillAnswerJoin:
        return "CUDA prefill answer stream join";
    case ExpertStallPhase::CudaComputeJoin:
        return "CUDA compute stream join";
    case ExpertStallPhase::CudaPublishJoin:
        return "CUDA publish stream join";
    case ExpertStallPhase::CudaMaskJoin:
        return "CUDA token-mask stream join";
    case ExpertStallPhase::CudaAuxiliaryJoin:
        return "CUDA forward auxiliary stream join";
    case ExpertStallPhase::MailboxClose:
        return "mailbox round close";
    case ExpertStallPhase::PrefillOrder:
        return "CUDA prefill stream ordering";
    case ExpertStallPhase::PrefillWorkerJoin:
        return "prefill worker join";
    }
    return "unknown";
}

} // namespace

std::optional<ExpertStallProgress::Clock::duration>
ExpertStallProgress::observe(Sample sample, Clock::time_point now) noexcept {
    if (last_.phase == ExpertStallPhase::Idle || sample.completions != last_.completions ||
        sample.publications != last_.publications) {
        progressed_at_ = now;
    }
    last_              = sample;
    const auto elapsed = now - progressed_at_;
    if (sample.phase != ExpertStallPhase::Idle && elapsed >= kExpertStallBound) { return elapsed; }
    return std::nullopt;
}

ExpertStallWatch::ExpertStallWatch(std::function<ExpertStallActivity()> source)
    : source_(std::move(source)), thread_([this](std::stop_token stop) { run(stop); }) {}

ExpertStallPhase ExpertStallWatch::publish(ExpertStallPhase phase, bool completed) noexcept {
    const auto state    = state_.load(std::memory_order_relaxed);
    const auto previous = static_cast<ExpertStallPhase>(state & kPhaseMask);
    const bool advance  = completed || (previous == ExpertStallPhase::Idle && phase != previous);
    const auto count    = (state >> kStateBits) + static_cast<std::uint64_t>(advance);
    state_.store((count << kStateBits) | (std::uint64_t{helpers_} << kPhaseBits) |
                     static_cast<std::uint64_t>(phase),
                 std::memory_order_release);
    return previous;
}

void ExpertStallWatch::begin(ExpertStallHelper helper, ExpertStallPhase phase) noexcept {
    const auto bit = static_cast<std::uint8_t>(helper);
    rounds_ |= bit;
    helpers_ |= bit;
    publish(phase, false);
}

void ExpertStallWatch::helper_joined(ExpertStallHelper helper) noexcept {
    helpers_ &= static_cast<std::uint8_t>(~static_cast<std::uint8_t>(helper));
    const auto phase =
        static_cast<ExpertStallPhase>(state_.load(std::memory_order_relaxed) & kPhaseMask);
    publish(phase, false);
}

void ExpertStallWatch::settled(ExpertStallHelper helper) noexcept {
    const auto others = static_cast<std::uint8_t>(~static_cast<std::uint8_t>(helper));
    rounds_ &= others;
    helpers_ &= others;
    const auto phase =
        static_cast<ExpertStallPhase>(state_.load(std::memory_order_relaxed) & kPhaseMask);
    publish(rounds_ == 0 ? ExpertStallPhase::Idle : phase, true);
}

ExpertStallProgress::Sample ExpertStallWatch::sample() const noexcept {
    const auto state = state_.load(std::memory_order_acquire);
    const auto phase = static_cast<ExpertStallPhase>(state & kPhaseMask);
    const auto upstream =
        phase != ExpertStallPhase::Idle && source_ ? source_() : ExpertStallActivity{};
    return {.phase        = phase,
            .completions  = state >> kStateBits,
            .publications = upstream.progress,
            .helpers      = static_cast<std::uint8_t>(((state >> kPhaseBits) & kHelperMask) |
                                                      upstream.helpers)};
}

ExpertStallActivity ExpertStallWatch::activity() const noexcept {
    const auto state    = state_.load(std::memory_order_acquire);
    const auto upstream = source_ ? source_() : ExpertStallActivity{};
    return {.progress = (state >> kStateBits) + upstream.progress,
            .helpers  = static_cast<std::uint8_t>(((state >> kPhaseBits) & kHelperMask) |
                                                  upstream.helpers)};
}

void ExpertStallWatch::run(std::stop_token stop) const {
    ExpertStallProgress progress;
    while (!stop.stop_requested()) {
        const auto observed = sample();
        const auto stalled  = progress.observe(observed, ExpertStallProgress::Clock::now());
        // Reject a completion or a phase transition racing the expiry check.
        if (stalled && sample() == observed) {
            std::array<char, 160> message{};
            std::snprintf(message.data(), message.size(),
                          "expert helper stalled in %s: no progress for %.2f s; "
                          "outstanding helpers: %s",
                          phase_name(observed.phase),
                          std::chrono::duration<double>(*stalled).count(),
                          helper_names(observed.helpers));
            unrecoverable_failure(std::string_view(message.data()));
        }
        std::this_thread::sleep_for(kPollInterval);
    }
}

ExpertStallWatch::Wait::Wait(ExpertStallWatch* watch, ExpertStallPhase phase) noexcept
    : watch_(watch) {
    if (watch_ != nullptr) { previous_ = watch_->publish(phase, false); }
}

ExpertStallWatch::Wait::~Wait() {
    if (watch_ != nullptr) { static_cast<void>(watch_->publish(previous_, completed_)); }
}

} // namespace ninfer
