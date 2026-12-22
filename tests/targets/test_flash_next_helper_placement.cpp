#include "runtime/expert_offload/expert_helper_placement.h"
#include "runtime/expert_helper_profile.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer::runtime::expert_offload;
using ninfer::targets::qwen3_8_flash_next::kExpertHelperCalibCounts;
using ninfer::ops::MoeExpertCodec;

namespace {
// Independent rational comparison by continued fractions: no cross product, floating point or
// production comparator. True iff a/b > c/d, including 64-bit numerators near the range limit.
bool ratio_greater(std::uint64_t a, std::uint64_t b, std::uint64_t c, std::uint64_t d) {
    bool reverse = false;
    while (true) {
        if (a / b != c / d) { return reverse ? a / b < c / d : a / b > c / d; }
        a %= b;
        c %= d;
        if (a == 0 || c == 0) { return reverse ? (a == 0 && c != 0) : (a != 0 && c == 0); }
        std::swap(a, b);
        std::swap(c, d);
        reverse = !reverse;
    }
}

void require(bool condition) {
    if (!condition) { throw std::runtime_error("placement independent model mismatch"); }
}

// Use a non-aligned sample reserve so the subtraction precedes budget rounding.
constexpr std::size_t kSampleReserveBytes = (std::size_t{820} << 20) + 192;

// No flex bound: the NVFP4-first bank order always stands.
constexpr std::size_t kUnboundedFlex = std::numeric_limits<std::size_t>::max();

// Checks the planned placement against the independent model and returns the bank order used.
ExpertBankOrder check(std::span<const MoeExpertCodec> codecs, std::span<const std::uint64_t> counts,
                      std::array<std::int32_t, 2> fixed, std::size_t budget, bool expect_full,
                      std::size_t flex = kUnboundedFlex) {
    const auto actual = plan_expert_helper(
        codecs, counts, fixed, budget + kSampleReserveBytes + 127, kSampleReserveBytes, flex);
    require(actual.budget_bytes == budget);
    std::vector<bool> protected_core(counts.size(), false), helper(counts.size(), false);
    for (std::size_t codec = 0; codec < 2; ++codec) {
        std::set<std::pair<std::uint64_t, std::size_t>> ranked;
        for (std::size_t i = 0; i < counts.size(); ++i) {
            if (static_cast<std::size_t>(codecs[i]) == codec) {
                ranked.emplace(counts[i], counts.size() - i);
            }
        }
        for (std::int32_t slot = 0; slot < fixed[codec]; ++slot) {
            const auto it                              = std::prev(ranked.end());
            protected_core[counts.size() - it->second] = true;
            ranked.erase(it);
        }
    }
    const auto bytes = [&](std::size_t i) {
        return static_cast<std::uint64_t>(codecs[i] == MoeExpertCodec::F3G32 ? 1996800 : 2764800);
    };
    // The bank admits records in this order, each whole record that still fits: count / bytes
    // descending, ties to the lower index, and with nvfp4_first every NVFP4 record first.
    const auto fill = [&](bool nvfp4_first) {
        const auto ranking = [&](std::size_t a, std::size_t b) {
            if (nvfp4_first && codecs[a] != codecs[b]) {
                return codecs[a] == MoeExpertCodec::Nvfp4G16;
            }
            if (ratio_greater(counts[a], bytes(a), counts[b], bytes(b))) { return true; }
            if (ratio_greater(counts[b], bytes(b), counts[a], bytes(a))) { return false; }
            return a < b;
        };
        std::set<std::size_t, decltype(ranking)> candidates(ranking);
        for (std::size_t i = 0; i < counts.size(); ++i) {
            if (!protected_core[i]) { candidates.insert(i); }
        }
        std::vector<bool> bank(counts.size(), false);
        std::size_t available = budget / 256 * 256;
        for (const auto i : candidates) {
            if (bytes(i) <= available) {
                bank[i] = true;
                available -= bytes(i);
            }
        }
        return bank;
    };
    const auto outside = [&](const std::vector<bool>& bank, MoeExpertCodec codec) {
        std::size_t n = 0;
        for (std::size_t i = 0; i < counts.size(); ++i) {
            n += !protected_core[i] && !bank[i] && codecs[i] == codec ? 1 : 0;
        }
        return n;
    };
    const std::vector<bool> by_ratio = fill(false), nvfp4_first = fill(true);
    // Where the ratio order leaves no NVFP4 record outside P and H, both orders admit one set.
    require(outside(by_ratio, MoeExpertCodec::Nvfp4G16) != 0 || by_ratio == nvfp4_first);
    const bool first = outside(nvfp4_first, MoeExpertCodec::F3G32) <= flex;
    require(actual.bank_order == (first ? ExpertBankOrder::Nvfp4First : ExpertBankOrder::Ratio));
    helper           = first ? nvfp4_first : by_ratio;
    std::size_t used = 0;
    std::array<std::int32_t, 2> helper_counts{}, local_counts{};
    std::array<std::size_t, 2> helper_bytes{};
    std::array<std::size_t, 48> layer_bytes{};
    std::array<std::array<std::int32_t, 2>, 48> layer_counts{};
    std::array<std::int32_t, 2> primary_counts{}, tail_counts{};
    std::array<std::size_t, 2> primary_bytes{}, tail_bytes{};
    std::uint64_t helper_routes = 0, total_routes = 0, primary_routes = 0, tail_routes = 0;
    for (std::size_t i = 0; i < counts.size(); ++i) {
        require(actual.helper_owns(i) == helper[i]);
        require(!helper[i] || !protected_core[i]);
        const auto tag = static_cast<std::size_t>(codecs[i]);
        total_routes += counts[i];
        if (helper[i]) {
            used += bytes(i);
            helper_bytes[tag] += bytes(i);
            layer_bytes[i / 512] += bytes(i);
            ++helper_counts[tag];
            ++layer_counts[i / 512][tag];
            helper_routes += counts[i];
        } else {
            ++local_counts[tag];
        }
        require((actual.tier(i) == ExpertPlacementTier::Primary) == protected_core[i]);
        require((actual.tier(i) == ExpertPlacementTier::Helper) == helper[i]);
        if (protected_core[i]) {
            ++primary_counts[tag];
            primary_bytes[tag] += bytes(i);
            primary_routes += counts[i];
        } else if (!helper[i]) {
            ++tail_counts[tag];
            tail_bytes[tag] += bytes(i);
            tail_routes += counts[i];
        }
    }
    // Admission covers exactly the F3 records of T; every P record owns the next fixed slot of its
    // codec in ascending index order, and no other record has a slot.
    // The mirror mask covers exactly the F3 records of H, disjoint from the admission mask.
    std::array<std::int32_t, 2> next_slot{};
    std::int32_t admitted = 0, mirrored = 0;
    require(actual.admission_mask.size() == counts.size() / 32 &&
            actual.mirror_mask.size() == counts.size() / 32 &&
            actual.primary_slot.size() == counts.size());
    for (std::size_t i = 0; i < counts.size(); ++i) {
        const bool tail_f3 = !protected_core[i] && !helper[i] && codecs[i] == MoeExpertCodec::F3G32;
        const bool helper_f3 = helper[i] && codecs[i] == MoeExpertCodec::F3G32;
        require(((actual.admission_mask[i / 32] >> (i % 32)) & 1U) == (tail_f3 ? 1U : 0U));
        require(((actual.mirror_mask[i / 32] >> (i % 32)) & 1U) == (helper_f3 ? 1U : 0U));
        admitted += tail_f3 ? 1 : 0;
        mirrored += helper_f3 ? 1 : 0;
        require(actual.primary_slot[i] ==
                (protected_core[i] ? next_slot[static_cast<std::size_t>(codecs[i])]++ : -1));
    }
    require(actual.admission_count == admitted && actual.mirror_count == mirrored);
    require(actual.primary_counts == primary_counts && actual.tail_counts == tail_counts);
    require(actual.primary_bytes == primary_bytes && actual.tail_bytes == tail_bytes);
    require(actual.primary_routes == primary_routes && actual.tail_routes == tail_routes);
    require(primary_routes + helper_routes + tail_routes == total_routes);
    for (std::size_t tag = 0; tag < 2; ++tag) {
        require(primary_counts[tag] == fixed[tag]);
        require(primary_counts[tag] + helper_counts[tag] + tail_counts[tag] ==
                static_cast<std::int32_t>(std::ranges::count_if(
                    codecs, [&](MoeExpertCodec c) { return static_cast<std::size_t>(c) == tag; })));
    }
    require(actual.helper_counts == helper_counts && actual.remaining_counts == local_counts);
    require(actual.helper_bytes == helper_bytes && actual.layer_bytes == layer_bytes &&
            actual.layer_counts == layer_counts);
    require(actual.helper_routes == helper_routes && actual.total_routes == total_routes);
    require(actual.full_coverage == expect_full &&
            (tail_counts == std::array<std::int32_t, 2>{}) == expect_full && used <= budget);
    // The startup invariant check accepts every planned placement and rejects a corrupted one.
    actual.validate(codecs);
    {
        auto bad = actual;
        bad.admission_mask[0] ^= 1U; // flips the admission of record 0
        bool rejected = false;
        try {
            bad.validate(codecs);
        } catch (const std::logic_error&) { rejected = true; }
        require(rejected);
        bad               = actual;
        const auto pinned = std::find_if(bad.primary_slot.begin(), bad.primary_slot.end(),
                                         [](std::int32_t slot) { return slot >= 0; });
        rejected          = pinned == bad.primary_slot.end();
        if (!rejected) {
            *pinned = bad.primary_counts[0] + bad.primary_counts[1]; // out of any pool
            try {
                bad.validate(codecs);
            } catch (const std::logic_error&) { rejected = true; }
        }
        require(rejected);
    }
    std::printf(
        "placement budget=%zu fixed=%d/%d helper=%d/%d bytes=%zu full=%d order=%s exact=ok\n",
        budget, fixed[0], fixed[1], helper_counts[0], helper_counts[1], used, expect_full,
        first ? "nvfp4-first" : "ratio");
    return actual.bank_order;
}

// Checks a two-helper placement. P and the hot bank must be the one-helper placement for the hot
// budget, which check() has just compared with the independent model at the same inputs; every
// record that placement leaves in T must move to the cold bank, and every per-tier figure and
// mask is recomputed here from the tiers. Returns the cold bank's bytes.
std::size_t check_pair(std::span<const MoeExpertCodec> codecs,
                       std::span<const std::uint64_t> counts, std::array<std::int32_t, 2> fixed,
                       std::size_t hot_budget, std::size_t cold_budget,
                       std::size_t flex = kUnboundedFlex) {
    check(codecs, counts, fixed, hot_budget, false, flex);
    const auto single = plan_expert_helper(codecs, counts, fixed, hot_budget + kSampleReserveBytes,
                                           kSampleReserveBytes, flex);
    const auto pair   = plan_expert_helper_pair(
        codecs, counts, fixed, {hot_budget + kSampleReserveBytes, kSampleReserveBytes},
        {cold_budget + kSampleReserveBytes + 255, kSampleReserveBytes}, flex);
    require(pair.cold.has_value());
    const ExpertColdBank& bank = pair.cold.value();
    require(bank.budget_bytes == cold_budget / 256 * 256);
    require(pair.bank_order == single.bank_order && pair.budget_bytes == single.budget_bytes);
    std::array<std::int32_t, 2> cold_counts{}, remaining{};
    std::array<std::size_t, 2> cold_bytes{};
    std::array<std::size_t, 48> layer_bytes{};
    std::array<std::array<std::int32_t, 2>, 48> layer_counts{};
    std::uint64_t cold_routes = 0;
    std::int32_t mirrors      = 0;
    const auto bit            = [](const std::vector<std::uint32_t>& mask, std::size_t i) {
        return ((mask[i / 32] >> (i % 32)) & 1U) != 0;
    };
    for (std::size_t i = 0; i < counts.size(); ++i) {
        const auto before = single.tier(i);
        const auto after  = pair.tier(i);
        const auto tag    = static_cast<std::size_t>(codecs[i]);
        const bool f3     = codecs[i] == MoeExpertCodec::F3G32;
        require(after ==
                (before == ExpertPlacementTier::Tail ? ExpertPlacementTier::ColdHelper : before));
        require(bit(pair.primary_mask, i) == bit(single.primary_mask, i) &&
                pair.primary_slot[i] == single.primary_slot[i]);
        require(bit(pair.local_eligibility, i) == (after == ExpertPlacementTier::Primary));
        require(!bit(pair.admission_mask, i));
        require(bit(pair.mirror_mask, i) == (f3 && after != ExpertPlacementTier::Primary));
        require(bit(bank.mask, i) == (after == ExpertPlacementTier::ColdHelper));
        mirrors += bit(pair.mirror_mask, i) ? 1 : 0;
        if (after == ExpertPlacementTier::ColdHelper) {
            const auto bytes = static_cast<std::size_t>(f3 ? 1996800 : 2764800);
            ++cold_counts[tag];
            cold_bytes[tag] += bytes;
            layer_bytes[i / 512] += bytes;
            ++layer_counts[i / 512][tag];
            cold_routes += counts[i];
        } else if (after == ExpertPlacementTier::Primary) {
            ++remaining[tag];
        }
    }
    require(bank.counts == cold_counts && bank.bytes == cold_bytes &&
            bank.layer_bytes == layer_bytes && bank.layer_counts == layer_counts &&
            bank.routes == cold_routes);
    require(pair.remaining_counts == remaining && pair.mirror_count == mirrors &&
            pair.admission_count == 0 && pair.full_coverage);
    require(pair.tail_counts == std::array<std::int32_t, 2>{} &&
            pair.tail_bytes == std::array<std::size_t, 2>{} && pair.tail_routes == 0);
    require(pair.helper_counts == single.helper_counts &&
            pair.helper_bytes == single.helper_bytes && pair.layer_bytes == single.layer_bytes &&
            pair.helper_routes == single.helper_routes &&
            pair.primary_routes == single.primary_routes);
    require(pair.primary_routes + pair.helper_routes + bank.routes == pair.total_routes);
    pair.validate(codecs);
    {
        auto bad = pair;
        bad.cold.value().mask.assign(bank.mask.size(), 0); // the cold records lose their bank
        bool rejected = false;
        try {
            bad.validate(codecs);
        } catch (const std::logic_error&) { rejected = true; }
        require(rejected);
    }
    const std::size_t bytes = cold_bytes[0] + cold_bytes[1];
    std::printf("pair hot=%d/%d cold=%d/%d cold-bytes=%zu exact=ok\n", pair.helper_counts[0],
                pair.helper_counts[1], cold_counts[0], cold_counts[1], bytes);
    return bytes;
}

// Independent restatement of the documented slot split: 11% of the budget to NVFP4 slots, F3 slots
// take the rest, NVFP4 slots grow into what F3 cannot use; no pool exceeds its codec count.
std::array<std::int32_t, 2> fixed_slots(std::uint64_t budget) {
    const std::uint64_t nvfp4_record = 2764800, f3_record = 1996800, nvfp4_total = 1583,
                        f3_total = 22993;
    auto fit = [](std::uint64_t bytes, std::uint64_t record, std::uint64_t total) {
        return std::min(bytes / record, total);
    };
    const auto nvfp4 = fit(budget / 100 * 11, nvfp4_record, nvfp4_total);
    const auto f3    = fit(budget - nvfp4 * nvfp4_record, f3_record, f3_total);
    return {static_cast<std::int32_t>(fit(budget - f3 * f3_record, nvfp4_record, nvfp4_total)),
            static_cast<std::int32_t>(f3)};
}
} // namespace

int main() {
    try {
        std::vector<MoeExpertCodec> codecs(48 * 512, MoeExpertCodec::F3G32);
        // A codec inventory with the production counts but deliberately not the production map;
        // placement must use the actual map, not infer it from CALIB rank.
        for (std::size_t i = 0; i < 1583; ++i) {
            codecs[(i * 13) % codecs.size()] = MoeExpertCodec::Nvfp4G16;
        }
        check(codecs, kExpertHelperCalibCounts, {700, 8000}, std::size_t{31} << 30, true);
        check(codecs, kExpertHelperCalibCounts, {500, 6000}, std::size_t{31} << 30, false);
        check(codecs, kExpertHelperCalibCounts, {700, 8000}, 0, false);
        check(codecs, kExpertHelperCalibCounts, {0, 0}, 2764800 - 256,
              false); // skip a larger record and keep looking
        check(codecs, kExpertHelperCalibCounts, {1583, 22993}, 0,
              true); // no flex, full fixed coverage
        // Small KV: the fixed pools hold at least 17.0 GB, so P plus a 31 GiB H leaves T empty.
        // 1M-token KV with 8 lanes: a fixed budget near 12 GB leaves a nonempty T.
        for (const std::uint64_t budget :
             {std::uint64_t{24'600'000'000}, std::uint64_t{19'950'000'000},
              std::uint64_t{17'100'000'000}}) {
            check(codecs, kExpertHelperCalibCounts, fixed_slots(budget), std::size_t{31} << 30,
                  true);
        }
        for (const std::uint64_t budget :
             {std::uint64_t{12'000'000'000}, std::uint64_t{15'000'000'000}}) {
            check(codecs, kExpertHelperCalibCounts, fixed_slots(budget), std::size_t{31} << 30,
                  false);
        }
        // The NVFP4-first bank order holds while the F3 records it leaves in T fit the 5090's flex
        // slots, and the ratio order stands one slot below that bound. At this 1M-KV-like fixed
        // budget the ratio order leaves NVFP4 records in T, so the two placements differ.
        {
            const auto fixed       = fixed_slots(12'000'000'000);
            const std::size_t bank = std::size_t{31} << 30;
            const auto first =
                plan_expert_helper(codecs, kExpertHelperCalibCounts, fixed,
                                   bank + kSampleReserveBytes, kSampleReserveBytes, kUnboundedFlex);
            const auto f3_tail = static_cast<std::size_t>(first.tail_counts[1]);
            require(first.tail_counts[0] == 0 && f3_tail > 0);
            require(check(codecs, kExpertHelperCalibCounts, fixed, bank, false, f3_tail) ==
                    ExpertBankOrder::Nvfp4First);
            require(check(codecs, kExpertHelperCalibCounts, fixed, bank, false, f3_tail - 1) ==
                    ExpertBankOrder::Ratio);
            const auto ratio =
                plan_expert_helper(codecs, kExpertHelperCalibCounts, fixed,
                                   bank + kSampleReserveBytes, kSampleReserveBytes, f3_tail - 1);
            require(ratio.tail_counts[0] > 0 && ratio.tail_counts[1] < first.tail_counts[1]);
            // A bank below the NVFP4 complement would leave most F3 records in T: ratio order.
            require(check(codecs, kExpertHelperCalibCounts, fixed, std::size_t{2} << 30, false,
                          5376) == ExpertBankOrder::Ratio);
        }
        // Two helpers. 1M-token KV with 8 lanes: P near 12 GB, the hot bank at the R9700 bound,
        // the cold bank holds the rest (today's T and more). Maximum KV: a small P. The
        // two-instance test mode: 14 GB banks at the 64K shape.
        constexpr std::size_t kRealBank = std::size_t{33'250'000'000} / 256 * 256;
        {
            const auto cold = check_pair(codecs, kExpertHelperCalibCounts,
                                         fixed_slots(12'000'000'000), kRealBank, kRealBank, 5376);
            require(cold > 0 && cold < kRealBank);
            require(check_pair(codecs, kExpertHelperCalibCounts, fixed_slots(2'000'000'000),
                               kRealBank, kRealBank, 5376) > cold);
            require(check_pair(codecs, kExpertHelperCalibCounts, fixed_slots(24'200'000'000),
                               14'000'000'000, 14'000'000'000) > 0);
        }
        {
            // Small KV: the complement of P fits the hot bank, so the cold helper would get no
            // record. The refusal names the P bound at which it would.
            const auto fixed = fixed_slots(24'200'000'000);
            const auto single =
                plan_expert_helper(codecs, kExpertHelperCalibCounts, fixed,
                                   kRealBank + kSampleReserveBytes, kSampleReserveBytes, 5376);
            require(single.full_coverage);
            bool refused = false;
            try {
                (void)plan_expert_helper_pair(
                    codecs, kExpertHelperCalibCounts, fixed,
                    {kRealBank + kSampleReserveBytes, kSampleReserveBytes},
                    {kRealBank + kSampleReserveBytes, kSampleReserveBytes}, 5376);
            } catch (const ExpertColdBankEmpty& error) {
                const std::size_t all = 1583 * std::size_t{2764800} + 22993 * std::size_t{1996800};
                refused = error.primary_bound_bytes() == all - single.budget_bytes &&
                          std::string(error.what()).find("--kv-capacity") != std::string::npos;
            }
            require(refused);
            // A cold bank too small for the leftover is a different error.
            bool overflow = false;
            try {
                (void)plan_expert_helper_pair(
                    codecs, kExpertHelperCalibCounts, fixed,
                    {std::size_t{14'000'000'000} + kSampleReserveBytes, kSampleReserveBytes},
                    {std::size_t{1'000'000'000} + kSampleReserveBytes, kSampleReserveBytes},
                    kUnboundedFlex);
            } catch (const ExpertColdBankEmpty&) {
                throw std::runtime_error("an overflowing cold bank was reported as empty");
            } catch (const std::invalid_argument&) { overflow = true; }
            require(overflow);
        }
        std::vector<std::uint64_t> zeros(codecs.size(), 0);
        // H budget edge: exactly every record fits; 256 bytes less leaves a nonempty T.
        constexpr std::size_t kAll = 1583 * std::size_t{2764800} + 22993 * std::size_t{1996800};
        check(codecs, zeros, {0, 0}, kAll, true);
        check(codecs, zeros, {0, 0}, kAll - 256, false);
        check(codecs, zeros, {1, 1}, std::size_t{60} << 30, true); // zeros included, stable ties
        zeros[0] = 100;
        zeros[1] = 1;
        check(codecs, zeros, {0, 0}, 2764800 - 256, false); // highest ratio NVFP4 cannot fit
        zeros[1] = 0;
        zeros[0] = std::numeric_limits<std::uint64_t>::max();
        check(codecs, zeros, {0, 0}, 2764800, false); // cross products exceed U64
        bool invalid = false;
        try {
            static_cast<void>(plan_expert_helper(codecs, zeros, {0, 0}, kSampleReserveBytes - 1,
                                                 kSampleReserveBytes, kUnboundedFlex));
        } catch (const std::invalid_argument&) { invalid = true; }
        require(invalid);
        const auto zero = plan_expert_helper(codecs, zeros, {0, 0}, kSampleReserveBytes,
                                             kSampleReserveBytes, kUnboundedFlex);
        require(zero.budget_bytes == 0 && zero.helper_counts == std::array<std::int32_t, 2>{});
        // With the same card and fixed pools, reclaiming one record of reserve moves it from T
        // to H. None can fit with the old reserve.
        constexpr std::size_t record = 1996800;
        const auto trimmed = plan_expert_helper(codecs, zeros, {0, 0}, kSampleReserveBytes,
                                                kSampleReserveBytes - record, kUnboundedFlex);
        require(trimmed.budget_bytes == record && trimmed.helper_counts[1] == 1 &&
                trimmed.tail_counts[1] + 1 == zero.tail_counts[1]);
        // A bank that fills its budget survives a graph rebuild that loses the allowance, but
        // not one byte more.
        constexpr std::size_t free    = std::size_t{31} << 30;
        constexpr std::size_t pending = kGraphRebuildReserveBytes + (std::size_t{32} << 20);
        constexpr std::size_t bank    = free - pending;
        static_assert(graph_rebuild_fits(free, free, pending, bank));
        static_assert(graph_rebuild_fits(free, free + 4096, pending, bank));
        static_assert(graph_rebuild_fits(free, free - kGraphRebuildReserveBytes, pending, bank));
        static_assert(!graph_rebuild_fits(free, free - kGraphRebuildReserveBytes - 1, pending, 0));
        static_assert(!graph_rebuild_fits(free, free, pending, bank + 1));
        static_assert(!graph_rebuild_fits(free, free, kGraphRebuildReserveBytes - 1, 0));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
