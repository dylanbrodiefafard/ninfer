#pragma once

#include "ninfer/ops/iq_expert_partition.h"
#include "ninfer/ops/iq_expert_record.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace ninfer::ops::detail::iq_pair {

#ifdef __CUDACC__
#    define NINFER_IQ_PAIR_HD __host__ __device__
#else
#    define NINFER_IQ_PAIR_HD
#endif

inline constexpr int kColumnWords = kIqPartitionMaxTokens / 32;
inline constexpr int kStride      = kIqPairMaskStrideWords;
using Key                         = std::uint64_t;
inline constexpr int kIdBits      = 9;
inline constexpr Key kIdMask      = (Key{1} << kIdBits) - 1;
inline constexpr int kKeyBits     = 33;
inline constexpr Key kUnusedKey   = (Key{1} << kKeyBits) - 1;
// Each mirror move adds or removes at most T columns. Helper-to-helper deltas are
// signed; directions involving Primary are one-sided. Two buckets per signed direction
// and one per one-sided direction preserve exact deltas and leave the sentinel last.
inline constexpr int kDeltaSpan = 1 + kIqPartitionMaxTokens * kIqPairMaxColumnNs;
static_assert(kIqExpertsPerLayer <= (Key{1} << kIdBits));
static_assert((Key{8} * kDeltaSpan << kIdBits) <= kUnusedKey);
// Primary bounds either helper: at most E reads, E mapped surcharges, one fixed
// cost, and both banks reaching every column. Even this bound fits in uint32_t.
static_assert((2ULL * kIqExpertsPerLayer + 1) * kIqPairMaxServiceNs +
                  2ULL * kIqPartitionMaxTokens * kIqPairMaxColumnNs <=
              std::numeric_limits<std::uint32_t>::max());

// Column incidence is exact even when the same expert occurs twice in a single column.
template <bool Mixed>
inline constexpr int kSortBits = Mixed ? 52 : kKeyBits;
template <bool Mixed>
inline constexpr Key kSentinel = (Key{1} << kSortBits<Mixed>)-1;
template <bool Mixed>
inline constexpr Key kWireSpan =
    Mixed ? 1 + Key{kIqPartitionMaxTokens} * std::numeric_limits<std::uint32_t>::max()
          : static_cast<Key>(kDeltaSpan);
static_assert((8 * kWireSpan<true> << kIdBits) <= kSentinel<true>);

struct Round {
    std::uint32_t columns[kIqExpertsPerLayer][kColumnWords];
    std::uint32_t reached[2][kColumnWords];
    std::uint32_t single[2][kColumnWords];
    std::uint8_t degree[2][kIqPartitionMaxTokens];
    std::uint32_t active[3];
    std::uint32_t mapped;
    unsigned long long mixed_reads[3]; // exact ns of distinct reads per durable side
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
    if (id == kInactiveExpertRoute) { return kInactiveExpertRoute; }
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

// Directions in tie order: Hot→Cold, Cold→Hot, Hot→Primary, Cold→Primary,
// Primary→Hot, Primary→Cold. Primary has no packet of its own.
[[nodiscard]] NINFER_IQ_PAIR_HD inline int source(int direction) {
    return direction < 4 ? 1 + (direction & 1) : 0;
}

[[nodiscard]] NINFER_IQ_PAIR_HD inline int destination(int direction) {
    if (direction < 2) { return 2 - direction; }
    return direction < 4 ? 0 : direction - 3;
}

template <bool Mixed = false>
[[nodiscard]] NINFER_IQ_PAIR_HD inline Key direction_begin(int direction) {
    const int bucket = direction < 2 ? 2 * direction : direction + 2;
    return (static_cast<Key>(bucket) * kWireSpan<Mixed>) << kIdBits;
}

template <bool Mixed = false>
[[nodiscard]] NINFER_IQ_PAIR_HD inline int direction_of(Key key) {
    const int bucket = static_cast<int>((key >> kIdBits) / kWireSpan<Mixed>);
    return bucket < 4 ? bucket / 2 : bucket - 2;
}

// At most two keys per active expert. The high bits group the directions; the low nine
// resolve equal wire deltas by ID.
template <bool Mixed = false>
[[nodiscard]] NINFER_IQ_PAIR_HD inline Key
candidate(const Round& round, const std::uint32_t* eligibility, const IqPairRoundCost& cost,
          int expert, int side, bool second) {
    const int dir   = side == 0 ? 4 + static_cast<int>(second) : side - 1 + 2 * second;
    const int dst   = destination(dir) - 1;
    const int src   = side - 1;
    const int plane = dst < 0 ? kIqPairPrimaryCopyPlane : 2 + dst;
    if (!contains(eligibility + std::ptrdiff_t{plane} * kStride, expert)) {
        return kSentinel<Mixed>;
    }
    int added   = 0;
    int removed = 0;
    for (int word = 0; word < kColumnWords; ++word) {
        const auto columns = round.columns[expert][word];
        if (dst >= 0) { added += pop(columns & ~round.reached[dst][word]); }
        if (src >= 0) { removed += pop(columns & round.single[src][word]); }
    }
    using Delta = std::conditional_t<Mixed, std::int64_t, int>;
    const Delta delta =
        (dst >= 0 ? added * static_cast<Delta>(helper_cost(cost, dst).column_ns) : 0) -
        (src >= 0 ? removed * static_cast<Delta>(helper_cost(cost, src).column_ns) : 0);
    const Delta rank = (dir < 4 ? static_cast<Delta>(kWireSpan<Mixed> - 1) : 0) + delta;
    return (direction_begin<Mixed>(dir) + (static_cast<Key>(rank) << kIdBits)) |
           static_cast<Key>(expert);
}

[[nodiscard]] NINFER_IQ_PAIR_HD inline std::uint32_t score(const IqPairRoundCost& cost,
                                                           const std::uint32_t* active,
                                                           const std::uint32_t* reach,
                                                           std::uint32_t mapped) {
    std::uint32_t time = cost.primary.record_ns * active[0] + cost.primary.fixed_ns +
                         cost.primary.column_ns * (reach[0] + reach[1]) +
                         cost.host_extra_record_ns * mapped;
    for (int bank = 0; bank < 2; ++bank) {
        const auto& h = helper_cost(cost, bank);
        const auto ns = h.record_ns * active[bank + 1] + h.column_ns * reach[bank] +
                        (reach[bank] == 0 ? 0U : h.fixed_ns);
        if (ns > time) { time = ns; }
    }
    return time;
}

// A side pays at most 320 records, 8192 columns and two fixed terms, all individually U32.
[[nodiscard]] NINFER_IQ_PAIR_HD inline std::uint64_t mixed_score(const IqPairRoundCost& cost,
                                                                 const unsigned long long* reads,
                                                                 const std::uint32_t* reach) {
    auto time = reads[0] + cost.primary.fixed_ns + cost.launch_ns[0] +
                std::uint64_t{cost.primary.column_ns} * (reach[0] + reach[1]);
    for (int bank = 0; bank < 2; ++bank) {
        const auto& h = helper_cost(cost, bank);
        const auto ns = reads[bank + 1] + cost.launch_ns[bank + 1] +
                        std::uint64_t{h.column_ns} * reach[bank] +
                        (reach[bank] == 0 ? 0U : h.fixed_ns);
        if (ns > time) { time = ns; }
    }
    return time;
}

// Walk each sorted direction from the durable baseline. Each removed incidence decrements one
// column's remaining source degree; destination columns need only a union. Each incidence is
// visited at most once after sorting. The caller supplies scratch for the source degrees.
template <bool Mixed = false>
[[nodiscard]] NINFER_IQ_PAIR_HD inline Prefix choose(const Round& round, const Key* keys,
                                                     int key_count, const IqPairRoundCost& cost,
                                                     std::uint8_t* remaining, int tokens) {
    std::uint32_t original[2]{};
    for (int bank = 0; bank < 2; ++bank) {
        for (int word = 0; word < kColumnWords; ++word) {
            original[bank] += static_cast<std::uint32_t>(pop(round.reached[bank][word]));
        }
    }
    const auto busy = [&](const auto* service, const auto* reach) {
        if constexpr (Mixed) {
            return mixed_score(cost, service, reach);
        } else {
            return score(cost, service, reach, round.mapped);
        }
    };
    const auto* initial = [&] {
        if constexpr (Mixed) {
            return round.mixed_reads;
        } else {
            return round.active;
        }
    }();
    auto best_ns = busy(initial, original);
    Prefix best{};
    int next = 0;
    while (next < key_count && keys[next] != kSentinel<Mixed>) {
        const int begin     = next;
        const int direction = direction_of<Mixed>(keys[next]);
        const auto end_key  = direction_begin<Mixed>(direction + 1);
        const int src       = source(direction);
        const int dst       = destination(direction);
        using Service       = std::remove_cv_t<std::remove_pointer_t<decltype(initial)>>;
        Service service[]{initial[0], initial[1], initial[2]};
        std::uint32_t reach[] = {original[0], original[1]};
        std::uint32_t reached[kColumnWords];
        if (dst != 0) {
            for (int word = 0; word < kColumnWords; ++word) {
                reached[word] = round.reached[dst - 1][word];
            }
        }
        if (src != 0) {
            for (int col = 0; col < tokens; ++col) { remaining[col] = round.degree[src - 1][col]; }
        }
        do {
            const auto expert = keys[next] & kIdMask;
            if constexpr (Mixed) {
                service[src] -= cost.mixed_record_ns[expert * 3 + src];
                service[dst] += cost.mixed_record_ns[expert * 3 + dst];
            } else {
                --service[src];
                ++service[dst];
            }
            for (int word = 0; word < kColumnWords; ++word) {
                auto columns = round.columns[expert][word];
                if (dst != 0) {
                    reach[dst - 1] += static_cast<std::uint32_t>(pop(columns & ~reached[word]));
                    reached[word] |= columns;
                }
                if (src != 0) {
                    for (; columns != 0; columns &= columns - 1U) {
                        const int col = 32 * word + first_bit(columns);
                        if (--remaining[col] == 0) { --reach[src - 1]; }
                    }
                }
            }
            const auto ns = busy(service, reach);
            ++next;
            if (ns < best_ns) {
                best_ns = ns;
                best    = {begin, next - begin};
            }
        } while (next < key_count && keys[next] < end_key);
    }
    return best;
}

template <bool Mixed = false>
NINFER_IQ_PAIR_HD inline void write_partition(const std::uint32_t* eligibility, const Key* keys,
                                              Prefix best, std::uint32_t* partition) {
    for (int word = 0; word < kStride; ++word) {
        const bool valid              = word < kIqExpertsPerLayer / 32;
        const auto hot                = valid ? ~eligibility[word] : 0U;
        const auto cold               = valid ? ~eligibility[kStride + word] : 0U;
        partition[word]               = hot & cold;
        partition[kStride + word]     = hot;
        partition[2 * kStride + word] = cold;
    }
    if (best.count == 0) { return; }
    const auto dir = direction_of<Mixed>(keys[best.begin]);
    const auto src = source(dir);
    const auto dst = destination(dir);
    for (int k = best.begin; k < best.begin + best.count; ++k) {
        const auto expert = keys[k] & kIdMask;
        const auto word   = expert / 32;
        const auto bit    = std::uint32_t{1} << (expert % 32);
        // The primary plane is inclusion; helper planes are exclusion.
        if (src == 0) {
            partition[word] &= ~bit;
        } else {
            partition[static_cast<unsigned>(src) * kStride + word] |= bit;
        }
        if (dst == 0) {
            partition[word] |= bit;
        } else {
            partition[static_cast<unsigned>(dst) * kStride + word] &= ~bit;
        }
    }
}

#undef NINFER_IQ_PAIR_HD

} // namespace ninfer::ops::detail::iq_pair
