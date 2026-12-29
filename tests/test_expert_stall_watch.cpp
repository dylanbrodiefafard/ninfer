#include "core/expert_stall_watch.h"
#include "core/unrecoverable_failure.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string_view>
#include <thread>

namespace {
using ninfer::ExpertStallPhase;
using ninfer::ExpertStallProgress;
using ninfer::kExpertStallBound;
using namespace std::chrono_literals;

void require(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(EXIT_FAILURE);
    }
}

void progressing_prefill_then_stalled_join() {
    ExpertStallProgress progress;
    ExpertStallProgress::Clock::time_point now{};
    ExpertStallProgress::Sample sample{
        .phase = ExpertStallPhase::PrefillResponses, .completions = 1, .publications = 0};
    require(!progress.observe(sample, now), "new work already stalled");
    constexpr std::uint64_t kResponses = 4;
    for (std::uint64_t response = 1; response <= kResponses; ++response) {
        now += kExpertStallBound - 1ms;
        require(!progress.observe(sample, now), "healthy response interval expired early");
        now += 1ms;
        // The owner entered the HIP join before the final response. The publication extends
        // the bound, but does not discharge the outstanding join.
        if (response == kResponses) { sample.phase = ExpertStallPhase::HipComputeJoin; }
        sample.publications = response;
        require(!progress.observe(sample, now), "a new response did not extend the bound");
    }
    require(!progress.observe(sample, now + kExpertStallBound - 1ms), "join expired early");
    sample.phase = ExpertStallPhase::CudaStatus;
    require(progress.observe(sample, now + kExpertStallBound) == kExpertStallBound,
            "a phase change hid a stall after the last publication");

    // CUDA joins can outlast the last response if intervening HIP/answer joins did retire.
    now += kExpertStallBound;
    ++sample.completions;
    sample.phase = ExpertStallPhase::CudaComputeJoin;
    require(!progress.observe(sample, now), "a completed join did not extend the bound");
    require(progress.observe(sample, now + kExpertStallBound) == kExpertStallBound,
            "stalled CUDA join did not expire at the bound");
}

void idle_and_rearm() {
    ExpertStallProgress progress;
    ExpertStallProgress::Clock::time_point now{};
    ExpertStallProgress::Sample sample{
        .phase = ExpertStallPhase::Idle, .completions = 0, .publications = 0};
    require(!progress.observe(sample, now), "idle watch expired");
    now += 1h;
    require(!progress.observe(sample, now), "time spent idle counted against the bound");
    sample.phase = ExpertStallPhase::RouteIds;
    ++sample.completions;
    require(!progress.observe(sample, now), "new out-of-round wait inherited idle time");

    // The owner can return to idle and begin another wait before the next observation.
    now += kExpertStallBound;
    ++sample.completions;
    require(!progress.observe(sample, now), "an unobserved rearm inherited the old wait's age");
    require(progress.observe(sample, now + kExpertStallBound) == kExpertStallBound,
            "out-of-round wait did not expire at the bound");
    sample.phase = ExpertStallPhase::Idle;
    require(!progress.observe(sample, now + 1h), "settled work still kept the watch armed");
}

void progressing_mask_cleanup() {
    std::atomic<std::uint64_t> completed_rows{0};
    ninfer::ExpertStallWatch watch([&]() noexcept -> ninfer::ExpertStallActivity {
        return {.progress = completed_rows.load(std::memory_order_relaxed)};
    });
    const ninfer::ExpertStallWatch::Wait wait(&watch, ExpertStallPhase::CudaMaskJoin);
    // The join blocks longer than the full stall bound, but no individual row does.
    std::jthread callback([&] {
        for (int row = 0; row < 3; ++row) {
            std::this_thread::sleep_for(2 * kExpertStallBound / 5);
            completed_rows.fetch_add(1, std::memory_order_relaxed);
        }
    });
    callback.join();
}

void stalled_mask_cleanup() {
    ninfer::set_unrecoverable_failure_handler(+[](std::string_view message) noexcept {
        if (message.starts_with("expert helper stalled in CUDA token-mask stream join:") &&
            message.ends_with("outstanding helpers: none (host wait)")) {
            std::_Exit(EXIT_SUCCESS);
        }
        std::fputs("FAIL: wrong fatal diagnostic for standalone mask join\n", stderr);
        std::_Exit(EXIT_FAILURE);
    });
    // No helper round or external progress source remains during exception cleanup.
    ninfer::ExpertStallWatch watch;
    const ninfer::ExpertStallWatch::Wait wait(&watch, ExpertStallPhase::CudaMaskJoin);
    std::this_thread::sleep_for(kExpertStallBound + 5s);
    require(false, "standalone mask join did not take the fatal exit path");
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "mask-cleanup") { stalled_mask_cleanup(); }
    if (argc == 2 && std::string_view(argv[1]) == "progressing-mask-cleanup") {
        progressing_mask_cleanup();
        return EXIT_SUCCESS;
    }
    require(argc == 1, "unknown stall-watch test argument");
    progressing_prefill_then_stalled_join();
    idle_and_rearm();
    return EXIT_SUCCESS;
}
