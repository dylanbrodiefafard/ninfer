#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace ninfer::runtime {

// One writer records host durations; one consumer drains them. Eight buckets per octave keep
// the estimate within 12.5% without allocating, sorting or taking a lock in a decode round.
class ServingLatencyHistogram {
public:
    static constexpr std::size_t kBins = 240;
    using Counts                       = std::array<std::uint64_t, kBins>;

    void observe(std::chrono::steady_clock::duration duration, std::uint64_t count = 1) noexcept {
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(duration).count();
        const auto bounded = static_cast<std::uint32_t>(
            std::clamp<std::int64_t>(us, 0, std::numeric_limits<std::uint32_t>::max()));
        const auto shift = static_cast<std::uint32_t>(std::bit_width(bounded | 15U)) - 4U;
        const auto bin   = (8U * shift) + (bounded >> shift);
        counts_[bin].fetch_add(count, std::memory_order_relaxed);
    }

    [[nodiscard]] Counts take() noexcept {
        Counts counts;
        for (std::size_t i = 0; i < counts.size(); ++i) {
            counts[i] = counts_[i].exchange(0, std::memory_order_relaxed);
        }
        return counts;
    }

    enum class Percentile : std::uint8_t { Median, P99 };

    [[nodiscard]] static double estimate_seconds(const Counts& counts, Percentile p) noexcept {
        std::uint64_t count = 0;
        for (const auto n : counts) { count += n; }
        if (count == 0) { return 0.0; }
        auto rank = p == Percentile::Median ? count - count / 2 : count - count / 100;
        for (std::size_t bin = 0; bin < counts.size(); ++bin) {
            if (rank <= counts[bin]) {
                const auto upper_us =
                    bin < 8 ? bin : (((std::uint64_t{9} + bin % 8) << (bin / 8 - 1)) - 1);
                return static_cast<double>(upper_us) * 1.0e-6;
            }
            rank -= counts[bin];
        }
        return 0.0;
    }

private:
    std::array<std::atomic<std::uint64_t>, kBins> counts_{};
};

} // namespace ninfer::runtime
