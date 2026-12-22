// The helper kernels' BF16 rounding over all 2^32 FP32 patterns, against the definition of round to
// nearest even evaluated in FP64.

#include "ops/common/bf16_round.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <thread>

namespace {

// The BF16 magnitude nearest to a finite FP32 magnitude, ties to the even encoding. Overflow rounds
// as if the exponent range went on: the encoding after the largest finite value stands for 2^128.
std::uint32_t nearest(std::uint32_t magnitude) {
    const std::uint32_t lower = magnitude >> 16;
    const auto decode         = [](std::uint32_t bf16) {
        return bf16 == 0x7F80U ? 0x1p128 : static_cast<double>(std::bit_cast<float>(bf16 << 16));
    };
    const double value = std::bit_cast<float>(magnitude);
    const double below = value - decode(lower);
    const double above = decode(lower + 1) - value;
    if (below != above) { return below < above ? lower : lower + 1; }
    return lower + (lower & 1U);
}

std::uint64_t mismatches(std::uint32_t first, std::uint64_t count) {
    std::uint64_t wrong = 0;
    for (std::uint64_t i = 0; i < count; ++i) {
        const auto bits      = first + static_cast<std::uint32_t>(i);
        const auto magnitude = bits & 0x7FFFFFFFU;
        const std::uint32_t result =
            ninfer::ops::detail::bf16_round_nan(std::bit_cast<float>(bits));
        if (magnitude > 0x7F800000U) {
            wrong += (result & 0x7FFFU) <= 0x7F80U;
        } else {
            const std::uint32_t expected = magnitude == 0x7F800000U ? 0x7F80U : nearest(magnitude);
            wrong += result != (((bits >> 16) & 0x8000U) | expected);
        }
    }
    return wrong;
}

} // namespace

int main() {
    constexpr std::size_t kThreads   = 8;
    constexpr std::uint64_t kPerPart = (std::uint64_t{1} << 32) / kThreads;
    std::array<std::uint64_t, kThreads> wrong{};
    {
        std::array<std::jthread, kThreads> parts;
        for (std::size_t i = 0; i < kThreads; ++i) {
            parts[i] = std::jthread([&wrong, i] {
                wrong[i] = mismatches(static_cast<std::uint32_t>(i * kPerPart), kPerPart);
            });
        }
    }
    std::uint64_t total = 0;
    for (const std::uint64_t part : wrong) { total += part; }
    std::printf("bf16_round: 4294967296 patterns, %llu wrong\n",
                static_cast<unsigned long long>(total));
    return total == 0 ? 0 : 1;
}
