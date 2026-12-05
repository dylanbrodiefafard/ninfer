#pragma once

#include "ninfer/ops/iq_expert_partition.h"
#include "ninfer/ops/iq_expert_record.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace ninfer::ops::detail::iq_pair {

#ifdef __CUDACC__
#    define NINFER_IQ_PAIR_HD __host__ __device__
#else
#    define NINFER_IQ_PAIR_HD
#endif

inline constexpr int kColumnWords        = kIqPartitionMaxTokens / 32;
inline constexpr int kStride             = kIqPairMaskStrideWords;
inline constexpr auto kUnusedKey         = std::numeric_limits<std::uint32_t>::max();
inline constexpr int kSortBits           = 31;
inline constexpr std::uint32_t kColdKey  = std::uint32_t{1} << (kSortBits - 1);
inline constexpr std::int32_t kDeltaBias = kIqPartitionMaxTokens * kIqPairMaxColumnNs;
static_assert((2U * kDeltaBias << 8) < kColdKey && kIqExpertsPerLayer <= 256);
// No valid key uses bit 31 and the sentinel's low 31 bits exceed the largest valid key.
static_assert((kColdKey | (2U * kDeltaBias << 8) | (kIqExpertsPerLayer - 1U)) <
              (kUnusedKey & ((std::uint32_t{1} << kSortBits) - 1U)));

// Column incidence is exact even when the same expert occurs twice in a single column.
struct Round {
    std::uint32_t columns[kIqExpertsPerLayer][kColumnWords];
    std::uint32_t reached[2][kColumnWords];
    std::uint32_t single[2][kColumnWords];
    std::uint8_t degree[2][kIqPartitionMaxTokens];
    std::uint32_t active[3];
};

struct Prefix {
    int begin;
    int count;
};

[[nodiscard]] NINFER_IQ_PAIR_HD inline int pop(std::uint32_t word) {
#ifdef __CUDA_ARCH__
    return __popc(word);
#else
    return std::popcount(word);
#endif
}

[[nodiscard]] NINFER_IQ_PAIR_HD inline int first_bit(std::uint32_t word) {
#ifdef __CUDA_ARCH__
    return __ffs(static_cast<int>(word)) - 1;
#else
    return std::countr_zero(word);
#endif
}

// Whether any column of the round routes to `expert`.
[[nodiscard]] NINFER_IQ_PAIR_HD inline bool any_column(const Round& round, int expert) {
    std::uint32_t columns = 0;
    for (int word = 0; word < kColumnWords; ++word) { columns |= round.columns[expert][word]; }
    return columns != 0;
}

[[nodiscard]] NINFER_IQ_PAIR_HD inline int clamp_id(int id) {
    return id < 0 ? 0 : (id >= kIqExpertsPerLayer ? kIqExpertsPerLayer - 1 : id);
}

[[nodiscard]] NINFER_IQ_PAIR_HD inline bool contains(const std::uint32_t* bits, int expert) {
    return ((bits[expert / 32] >> (expert % 32)) & 1U) != 0;
}

[[nodiscard]] NINFER_IQ_PAIR_HD inline int owner(const std::uint32_t* eligibility, int expert) {
    if (contains(eligibility, expert)) { return 1; }
    return contains(eligibility + kStride, expert) ? 2 : 0;
}

[[nodiscard]] NINFER_IQ_PAIR_HD inline const IqPairRoundCost::Side&
helper_cost(const IqPairRoundCost& cost, int bank) {
    return bank == 0 ? cost.hot : cost.cold;
}

// One key per distinct active mirrored expert. The high bit of the used key range groups
// directions, and the low byte breaks equal wire deltas by expert ID.
[[nodiscard]] NINFER_IQ_PAIR_HD inline std::uint32_t candidate(const Round& round,
                                                               const std::uint32_t* eligibility,
                                                               const IqPairRoundCost& cost,
                                                               int expert, int side) {
    if (side == 0) { return kUnusedKey; }
    const int src = side - 1;
    const int dst = 1 - src;
    if (!contains(eligibility + (2 + std::ptrdiff_t{dst}) * kStride, expert)) { return kUnusedKey; }
    int added   = 0;
    int removed = 0;
    for (int word = 0; word < kColumnWords; ++word) {
        const auto columns = round.columns[expert][word];
        added += pop(columns & ~round.reached[dst][word]);
        removed += pop(columns & round.single[src][word]);
    }
    const auto delta = added * static_cast<int>(helper_cost(cost, dst).column_ns) -
                       removed * static_cast<int>(helper_cost(cost, src).column_ns);
    return (src == 1 ? kColdKey : 0U) | (static_cast<std::uint32_t>(delta + kDeltaBias) << 8) |
           static_cast<std::uint32_t>(expert);
}

[[nodiscard]] NINFER_IQ_PAIR_HD inline std::uint32_t
score(const IqPairRoundCost& cost, const std::uint32_t* active, const std::uint32_t* reach) {
    std::uint32_t time = cost.primary.record_ns * active[0] + cost.primary.fixed_ns +
                         cost.primary.column_ns * (reach[0] + reach[1]);
    for (int bank = 0; bank < 2; ++bank) {
        const auto& h = helper_cost(cost, bank);
        const auto ns = h.record_ns * active[bank + 1] + h.column_ns * reach[bank] +
                        (reach[bank] == 0 ? 0U : h.fixed_ns);
        if (ns > time) { time = ns; }
    }
    return time;
}

// Walk the sorted prefixes of the two directions. Each removed incidence decrements one
// column's remaining source degree; destination columns need only a union. Each incidence is
// visited at most once after sorting. The caller supplies scratch for the source degrees.
[[nodiscard]] NINFER_IQ_PAIR_HD inline Prefix choose(const Round& round, const std::uint32_t* keys,
                                                     int key_count, const IqPairRoundCost& cost,
                                                     std::uint8_t* remaining, int tokens) {
    std::uint32_t original[2]{};
    for (int bank = 0; bank < 2; ++bank) {
        for (int word = 0; word < kColumnWords; ++word) {
            original[bank] += static_cast<std::uint32_t>(pop(round.reached[bank][word]));
        }
    }
    auto best_ns = score(cost, round.active, original);
    Prefix best{};
    int next = 0;
    while (next < key_count && keys[next] != kUnusedKey) {
        const int begin        = next;
        const auto direction   = keys[next] & kColdKey;
        const int src          = direction != 0 ? 1 : 0;
        const int dst          = 1 - src;
        std::uint32_t active[] = {round.active[0], round.active[1], round.active[2]};
        std::uint32_t reach[]  = {original[0], original[1]};
        std::uint32_t destination[kColumnWords];
        for (int word = 0; word < kColumnWords; ++word) {
            destination[word] = round.reached[dst][word];
        }
        for (int col = 0; col < tokens; ++col) { remaining[col] = round.degree[src][col]; }
        do {
            const auto expert = keys[next] & 255U;
            --active[src + 1];
            ++active[dst + 1];
            for (int word = 0; word < kColumnWords; ++word) {
                auto columns = round.columns[expert][word];
                reach[dst] += static_cast<std::uint32_t>(pop(columns & ~destination[word]));
                destination[word] |= columns;
                for (; columns != 0; columns &= columns - 1U) {
                    const int col = 32 * word + first_bit(columns);
                    if (--remaining[col] == 0) { --reach[src]; }
                }
            }
            const auto ns = score(cost, active, reach);
            ++next;
            if (ns < best_ns) {
                best_ns = ns;
                best    = {begin, next - begin};
            }
        } while (next < key_count && keys[next] != kUnusedKey &&
                 (keys[next] & kColdKey) == direction);
    }
    return best;
}

NINFER_IQ_PAIR_HD inline void write_partition(const std::uint32_t* eligibility,
                                              const std::uint32_t* keys, Prefix best,
                                              std::uint32_t* partition) {
    for (int word = 0; word < kStride; ++word) {
        const bool valid              = word < kIqExpertsPerLayer / 32;
        const auto hot                = valid ? ~eligibility[word] : 0U;
        const auto cold               = valid ? ~eligibility[kStride + word] : 0U;
        partition[word]               = hot & cold;
        partition[kStride + word]     = hot;
        partition[2 * kStride + word] = cold;
    }
    for (int k = best.begin; k < best.begin + best.count; ++k) {
        const auto key    = keys[k];
        const auto expert = key & 255U;
        const auto word   = expert / 32;
        const auto bit    = std::uint32_t{1} << (expert % 32);
        const auto src    = (key & kColdKey) != 0 ? 2 : 1;
        const auto dst    = 3 - src;
        partition[static_cast<unsigned>(src * kStride) + word] |= bit;
        partition[static_cast<unsigned>(dst * kStride) + word] &= ~bit;
    }
}

#undef NINFER_IQ_PAIR_HD

} // namespace ninfer::ops::detail::iq_pair
