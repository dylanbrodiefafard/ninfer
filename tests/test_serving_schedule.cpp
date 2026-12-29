#include "runtime/engine/prefill_control.h"
#include "runtime/engine/serving_latency.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>

namespace {

using namespace ninfer::runtime;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

int check_chunk_switch() {
    constexpr std::uint32_t startup = 16384;
    int failures                    = check(
        valid_prefill_chunk(128, startup) && valid_prefill_chunk(4096, startup) &&
            valid_prefill_chunk(startup, startup) && !valid_prefill_chunk(0, startup) &&
            !valid_prefill_chunk(129, startup) && !valid_prefill_chunk(startup + 128, startup),
        "chunk control accepted an invalid width or rejected a supported width");

    // A reused, unaligned context does not affect the work budget or dispatch units for its suffix.
    constexpr std::uint32_t suffix = startup + 4096 + 128 + 7;
    constexpr std::array<std::uint32_t, 4> chunks{startup, 4096, 128, startup};
    constexpr std::array<std::uint32_t, 4> expected{startup, 4096, 128, 7};
    std::uint32_t consumed = 0;
    auto work              = planned_prefill_work(suffix, startup);
    for (std::size_t i = 0; i < chunks.size(); ++i) {
        const auto dispatched = prefill_dispatch_tokens(suffix - consumed, chunks[i]);
        const auto charge     = prefill_dispatch_work(suffix, consumed, dispatched, startup);
        failures += check(dispatched == expected[i] && charge > 0 && charge <= work,
                          "a switched dispatch exceeded its chunk or admission budget");
        if (charge > work) { return failures; }
        work -= charge;
        consumed += dispatched;
    }
    failures +=
        check(consumed == suffix && work == 0 &&
                  prefill_dispatch_work(0, 0, 0, startup) == prefill_work_scale(startup) &&
                  prefill_dispatch_work(suffix, 0, startup, startup) == prefill_work_scale(startup),
              "step accounting failed to settle the plan or changed startup-width work");
    return failures;
}

int check_latency_intervals() {
    using namespace std::chrono_literals;
    using Histogram  = ServingLatencyHistogram;
    using Percentile = Histogram::Percentile;
    Histogram histogram;
    histogram.observe(0us, 51);
    histogram.observe(1ms, 47);
    histogram.observe(10ms);
    histogram.observe(100ms);
    const auto interval = histogram.take();
    const double p99    = Histogram::estimate_seconds(interval, Percentile::P99);
    return check(
        Histogram::estimate_seconds(interval, Percentile::Median) == 0.0 && p99 >= 0.01 &&
            p99 <= 0.01125 && Histogram::estimate_seconds(histogram.take(), Percentile::P99) == 0.0,
        "latency percentiles lost commit-batch gaps, selected the wrong rank or leaked intervals");
}

} // namespace

int main() { return check_chunk_switch() + check_latency_intervals(); }
