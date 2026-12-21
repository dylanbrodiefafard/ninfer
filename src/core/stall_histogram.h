#pragma once

#include "ninfer/stall_histogram_snapshot.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>

namespace ninfer {

// Observations must be serialized by the owning store or round, with no scrape-side writes.
// The single writer touches only one bin and the sum, without an atomic read-modify-write.
class StallHistogram {
public:
    void observe(std::chrono::nanoseconds elapsed) noexcept {
        const auto ns      = static_cast<std::uint64_t>(elapsed.count());
        const auto& bounds = StallHistogramSnapshot::bounds_ns;
        const auto bin     = std::lower_bound(bounds.begin(), bounds.end(), ns) - bounds.begin();
        auto& count        = bins_[static_cast<std::size_t>(bin)];
        count.store(count.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        sum_ns_.store(sum_ns_.load(std::memory_order_relaxed) + ns, std::memory_order_relaxed);
    }

    [[nodiscard]] StallHistogramSnapshot snapshot() const noexcept {
        StallHistogramSnapshot out;
        for (std::size_t i = 0; i < bins_.size(); ++i) {
            out.bins[i] = bins_[i].load(std::memory_order_relaxed);
        }
        out.sum_ns = sum_ns_.load(std::memory_order_relaxed);
        return out;
    }

private:
    std::array<std::atomic<std::uint64_t>, StallHistogramSnapshot::bounds_ns.size() + 1> bins_{};
    std::atomic<std::uint64_t> sum_ns_{0};
};

} // namespace ninfer
