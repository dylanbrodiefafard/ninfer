// Exact oracle for IQ pair dispatch. The CPU mode exercises the production prefix walker and
// mocks all three consumers; the GPU mode also checks the actual one-pass gather/sort/emit Op.
#include "core/arena.h"
#include "core/device.h"
#include "ninfer/ops/iq_expert_partition.h"
#include "ops/kernel/iq_pair_round_partition.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace ops  = ninfer::ops;
namespace impl = ops::detail::iq_pair;

namespace {
constexpr int kExperts = ops::kIqExpertsPerLayer;
constexpr int kRoutes  = ops::kIqExpertRoutesPerToken;
constexpr int kStride  = ops::kIqPairMaskStrideWords;
using Owners           = std::array<int, kExperts>;

struct Copies {
    std::array<bool, kExperts> peer{}, primary{}, mapped{};
    std::array<std::array<bool, kExperts>, 2> from_primary{};

    [[nodiscard]] bool has(std::size_t expert, int src, int dst) const {
        if (src == dst) { return false; }
        if (src == 0) { return from_primary.at(static_cast<std::size_t>(dst - 1))[expert]; }
        return dst == 0 ? primary[expert] : peer[expert];
    }
};

using Eligibility = std::array<std::uint32_t, kStride * ops::kIqPairEligibilityPlanes>;
using Partition   = std::array<std::uint32_t, kStride * ops::kIqPairPartitionPlanes>;
using Column      = std::array<std::int32_t, kRoutes>;

void require(bool condition, const char* what) {
    if (!condition) { throw std::runtime_error(what); }
}

struct Usage {
    std::array<std::uint32_t, 3> distinct{};
    std::array<std::uint64_t, 3> read_ns{};
    std::array<std::uint32_t, 3> reached{};
    std::uint32_t mapped = 0;
};

Usage usage(std::span<const Column> routes, const Owners& serving, const Copies& copies,
            const ops::IqPairRoundCost& cost) {
    Usage out;
    std::array<bool, kExperts> seen{};
    for (const auto& column : routes) {
        std::array<bool, 3> sides{};
        for (const int id : column) {
            if (id == ops::kInactiveExpertRoute) { continue; }
            const auto e    = static_cast<std::size_t>(std::clamp(id, 0, kExperts - 1));
            const auto side = static_cast<std::size_t>(serving[e]);
            if (!seen[e]) {
                ++out.distinct[side];
                if (cost.mixed_record_ns != nullptr) {
                    out.read_ns[side] += cost.mixed_record_ns[3 * e + side];
                }
                if (copies.mapped[e]) { ++out.mapped; }
            }
            sides[side] = true;
            seen[e]     = true;
        }
        for (std::size_t side = 0; side < sides.size(); ++side) {
            if (sides[side]) { ++out.reached[side]; }
        }
    }
    return out;
}

// Independently evaluate every prefix by re-reading the routes and collecting the sets the
// three sides actually see. Rank by simulating just one move against the original assignment.
Owners oracle(std::span<const Column> routes, const Owners& durable, const Copies& mirror,
              const ops::IqPairRoundCost& cost) {
    const auto score = [&](const Usage& u) {
        if (cost.mixed_record_ns != nullptr) {
            const auto primary =
                u.read_ns[0] + cost.primary.fixed_ns + cost.launch_ns[0] +
                std::uint64_t{cost.primary.column_ns} * (u.reached[1] + u.reached[2]);
            const auto hot  = u.read_ns[1] + cost.launch_ns[1] +
                              std::uint64_t{cost.hot.column_ns} * u.reached[1] +
                              (u.reached[1] != 0 ? cost.hot.fixed_ns : 0);
            const auto cold = u.read_ns[2] + cost.launch_ns[2] +
                              std::uint64_t{cost.cold.column_ns} * u.reached[2] +
                              (u.reached[2] != 0 ? cost.cold.fixed_ns : 0);
            return std::max({primary, hot, cold});
        }
        const auto time = [&](std::size_t s, const ops::IqPairRoundCost::Side& price) {
            return std::uint64_t{price.record_ns} * u.distinct[s] +
                   std::uint64_t{price.column_ns} * u.reached[s] +
                   (u.reached[s] == 0 ? 0U : price.fixed_ns);
        };
        return std::max({std::uint64_t{cost.primary.record_ns} * u.distinct[0] +
                             cost.primary.fixed_ns +
                             std::uint64_t{cost.primary.column_ns} * (u.reached[1] + u.reached[2]) +
                             std::uint64_t{cost.host_extra_record_ns} * u.mapped,
                         time(1, cost.hot), time(2, cost.cold)});
    };
    const auto base = usage(routes, durable, mirror, cost);
    auto best_ns    = score(base);
    auto best       = durable;
    const std::array rates{0U, cost.hot.column_ns, cost.cold.column_ns};
    constexpr std::array directions{
        std::array<std::size_t, 2>{1, 2}, std::array<std::size_t, 2>{2, 1},
        std::array<std::size_t, 2>{1, 0}, std::array<std::size_t, 2>{2, 0},
        std::array<std::size_t, 2>{0, 1}, std::array<std::size_t, 2>{0, 2}};
    for (const auto& [src, dst] : directions) {
        std::vector<std::pair<std::int64_t, std::size_t>> ranked;
        for (std::size_t e = 0; e < durable.size(); ++e) {
            if (durable[e] != static_cast<int>(src) ||
                !mirror.has(e, static_cast<int>(src), static_cast<int>(dst))) {
                continue;
            }
            auto moved       = durable;
            moved[e]         = static_cast<int>(dst);
            const auto trial = usage(routes, moved, mirror, cost);
            if (trial.distinct[src] == base.distinct[src]) { continue; }
            const auto delta = (std::int64_t{trial.reached[dst]} - base.reached[dst]) * rates[dst] -
                               (std::int64_t{base.reached[src]} - trial.reached[src]) * rates[src];
            ranked.emplace_back(delta, e);
        }
        std::ranges::sort(ranked);
        auto serving = durable;
        for (const auto& entry : ranked) {
            serving[entry.second] = static_cast<int>(dst);
            const auto ns         = score(usage(routes, serving, mirror, cost));
            if (ns < best_ns) {
                best_ns = ns;
                best    = serving;
            }
        }
    }
    return best;
}

Eligibility pack(const Owners& durable, const Copies& mirror) {
    Eligibility out{};
    for (std::size_t e = 0; e < durable.size(); ++e) {
        const auto bit = std::uint32_t{1} << (e % 32);
        if (mirror.mapped[e]) { out[ops::kIqPairHostOwnerPlane * kStride + e / 32] |= bit; }
        for (int dst = 0; dst < 3; ++dst) {
            if (dst == durable[e] && dst != 0) {
                out[static_cast<std::size_t>(dst - 1) * kStride + e / 32] |= bit;
            }
            if (mirror.has(e, durable[e], dst)) {
                const auto plane =
                    static_cast<std::size_t>(dst == 0 ? ops::kIqPairPrimaryCopyPlane : 1 + dst);
                out[plane * kStride + e / 32] |= bit;
            }
        }
    }
    return out;
}

template <bool Mixed>
Partition run_host(std::span<const Column> routes, const Eligibility& eligibility,
                   const ops::IqPairRoundCost& cost) {
    impl::Round round{};
    for (std::size_t c = 0; c < routes.size(); ++c) {
        const auto bit = std::uint32_t{1} << (c % 32);
        for (const int id : routes[c]) {
            const auto e = impl::clamp_id(id);
            if (e == ops::kInactiveExpertRoute) { continue; }
            auto& columns = round.columns[e][c / 32];
            if ((columns & bit) != 0) { continue; }
            columns |= bit;
            const int side = impl::owner(eligibility.data(), e);
            if (side != 0) { ++round.degree[side - 1][c]; }
        }
        for (int bank = 0; bank < 2; ++bank) {
            if (round.degree[bank][c] > 0) { round.reached[bank][c / 32] |= bit; }
            if (round.degree[bank][c] == 1) { round.single[bank][c / 32] |= bit; }
        }
    }
    std::vector<impl::Key> keys;
    for (int e = 0; e < kExperts; ++e) {
        const auto& columns = round.columns[e];
        if (std::ranges::all_of(columns, [](auto word) { return word == 0; })) { continue; }
        const int side = impl::owner(eligibility.data(), e);
        ++round.active[side];
        if constexpr (Mixed) { round.mixed_reads[side] += cost.mixed_record_ns[3 * e + side]; }
        if (impl::contains(eligibility.data() +
                               static_cast<std::ptrdiff_t>(ops::kIqPairHostOwnerPlane) * kStride,
                           e)) {
            ++round.mapped;
        }
        for (const bool second : {false, true}) {
            const auto key =
                impl::candidate<Mixed>(round, eligibility.data(), cost, e, side, second);
            if (key != impl::kSentinel<Mixed>) { keys.push_back(key); }
        }
    }
    std::ranges::sort(keys);
    std::array<std::uint8_t, ops::kIqPartitionMaxTokens> remaining{};
    const auto best = impl::choose<Mixed>(round, keys.data(), static_cast<int>(keys.size()), cost,
                                          remaining.data(), static_cast<int>(routes.size()));
    Partition partition{};
    impl::write_partition<Mixed>(eligibility.data(), keys.data(), best, partition.data());
    return partition;
}

void check_consumers(std::span<const Column> routes, const Partition& partition,
                     const Owners& expected, const Owners& durable, const Copies& mirror) {
    const auto selected = [&](std::size_t expert) {
        const auto mask = std::uint32_t{1} << (expert % 32);
        const auto word = expert / 32;
        return std::array{(partition[word] & mask) != 0, (partition[kStride + word] & mask) == 0,
                          (partition[2 * kStride + word] & mask) == 0};
    };
    for (std::size_t e = 0; e < expected.size(); ++e) {
        const auto sides = selected(e);
        require(std::ranges::count(sides, true) == 1 &&
                    sides[static_cast<std::size_t>(expected[e])],
                "partition differs from exact prefix oracle");
        require(expected[e] == durable[e] || mirror.has(e, durable[e], expected[e]),
                "routed record dispatched without an eligible copy");
    }
    for (const auto& column : routes) {
        std::array<bool, 2> mock_join{}, want_join{};
        for (const int id : column) {
            if (id == ops::kInactiveExpertRoute) { continue; }
            const auto e     = static_cast<std::size_t>(std::clamp(id, 0, kExperts - 1));
            const auto sides = selected(e);
            require(std::ranges::count(sides, true) == 1, "packet/local double or omitted route");
            for (std::size_t bank = 0; bank < mock_join.size(); ++bank) {
                mock_join[bank] |= sides[bank + 1];
                want_join[bank] |= expected[e] == static_cast<int>(bank + 1);
            }
        }
        require(mock_join == want_join, "absent add differs from packet column presence");
    }
    for (std::size_t i = 0; i < ops::kIqPairPartitionPlanes; ++i) {
        for (int word = kExperts / 32; word < kStride; ++word) {
            require(partition[kStride * i + word] == 0, "mask padding must be zero");
        }
    }
}

Partition run_device(std::span<const Column> routes, const Eligibility& eligibility,
                     const ops::IqPairRoundCost& cost) {
    ninfer::DeviceBuffer ids(routes.size_bytes());
    ninfer::DeviceBuffer eligible(sizeof(eligibility));
    Partition result{};
    const ninfer::DeviceBuffer output(sizeof(result));
    ids.copy_from_host(routes.data(), routes.size_bytes());
    eligible.copy_from_host(eligibility.data(), sizeof(eligibility));
    const ninfer::Tensor ids_tensor(ids.p, ninfer::DType::I32,
                                    {kRoutes, static_cast<int>(routes.size())});
    const ninfer::Tensor elig_tensor(eligible.p, ninfer::DType::I32,
                                     {kStride, ops::kIqPairEligibilityPlanes});
    ninfer::Tensor out_tensor(output.p, ninfer::DType::I32, {kStride, ops::kIqPairPartitionPlanes});
    ninfer::DeviceBuffer reads;
    auto device_cost = cost;
    if (cost.mixed_record_ns != nullptr) {
        constexpr auto bytes = 3 * kExperts * sizeof(std::uint32_t);
        reads                = ninfer::DeviceBuffer(bytes);
        reads.copy_from_host(cost.mixed_record_ns, bytes);
        device_cost.mixed_record_ns = static_cast<const std::uint32_t*>(reads.p);
    }
    ops::iq_pair_round_partition(ids_tensor, elig_tensor, device_cost, out_tensor, nullptr);
    CUDA_CHECK(cudaMemcpy(result.data(), output.p, sizeof(result), cudaMemcpyDeviceToHost));
    return result;
}

template <class Run>
void check_mixed(const Run& run) {
    // These two same-column mirrors share their wire rank. Moving both removes Cold's
    // last packet. Increasing one distinct read at Hot makes the shorter prefix win.
    std::array<std::uint32_t, 3 * kExperts> reads{};
    reads[3 * 1 + 1] = 2'000'000'000U;
    reads[3 * 2 + 1] = 1;
    reads[3 * 1 + 2] = 3'000'000'000U;
    reads[3 * 2 + 2] = 2'000'000'000U;
    const ops::IqPairRoundCost mixed{
        .primary         = {0, 1, 0},
        .hot             = {0, 1, 0},
        .cold            = {0, 1, 1'000'000},
        .mixed_record_ns = reads.data(),
        .launch_ns       = {0, 2000, 3000},
    };
    Copies copies{};
    copies.peer[1] = copies.peer[2] = true;
    const std::array<Column, 1> mixed_column{{{2, 1, 1, 2, 0, 0}}};
    const Owners cold_only{0, 2, 2};
    auto wanted = cold_only;
    wanted[1] = wanted[2] = 1;
    require(run(mixed_column, cold_only, copies, mixed) == wanted,
            "mixed prefix must remove the last occupied column when both records pay");
    reads[3 * 2 + 1] = 3'000'000'000U;
    wanted[2]        = 2;
    require(run(mixed_column, cold_only, copies, mixed) == wanted,
            "distinct record sizes must change the winner without overflowing U32");

    std::array<Column, ops::kIqPartitionMaxTokens> wide{};
    wide.fill(mixed_column.front());
    require(run(wide, cold_only, copies, mixed) == wanted,
            "mixed wide prefix must preserve the winner across duplicate columns");
}

void check(bool cpu, bool sanitizer) {
    std::mt19937 rng(412);
    std::array<std::array<bool, 3>, 3> coverage{};
    bool kept_durable = false;
    const auto run    = [&](std::span<const Column> routes, const Owners& durable,
                            const Copies& mirror, const ops::IqPairRoundCost& cost) {
        const auto expected    = oracle(routes, durable, mirror, cost);
        const auto eligibility = pack(durable, mirror);
        const auto partition   = !cpu ? run_device(routes, eligibility, cost)
                                 : cost.mixed_record_ns != nullptr
                                     ? run_host<true>(routes, eligibility, cost)
                                     : run_host<false>(routes, eligibility, cost);
        check_consumers(routes, partition, expected, durable, mirror);
        bool moved = false;
        for (std::size_t e = 0; e < durable.size(); ++e) {
            if (expected[e] == durable[e]) { continue; }
            coverage[static_cast<std::size_t>(durable[e])][static_cast<std::size_t>(expected[e])] =
                true;
            moved = true;
        }
        kept_durable |= !moved;
        return expected;
    };
    check_mixed(run);
    if (sanitizer) { return; }
    // Identical helper costs: either direction can remove one packet column. A second
    // H1->H2 move leaves the same score, so the one-record H1->H2 prefix must win.
    constexpr ops::IqPairRoundCost::Side equal_helper{1000, 600, 200};
    const ops::IqPairRoundCost primary_limited{
        .primary = {100, 10'000, 100'000}, .hot = equal_helper, .cold = equal_helper};
    const Owners split{1, 2, 2, 1, 1, 2};
    const std::array columns{Column{0, 1, 2, 12, 13, 14}, Column{3, 4, 5, 12, 13, 14}};
    Copies copies{};
    copies.peer[0] = copies.peer[3] = copies.peer[5] = true;
    auto wanted                                      = split;
    wanted[0]                                        = 2;
    require(run(columns, split, copies, primary_limited) == wanted,
            "equal improvement must prefer H1 to H2 and the shorter prefix");

    // With every helper record mirrored, either helper could serve both columns alone.
    for (std::size_t e = 0; e < copies.peer.size(); ++e) { copies.peer[e] = split[e] != 0; }
    wanted[3] = wanted[4] = 2;
    require(run(columns, split, copies, primary_limited) == wanted,
            "the fully mirrored tie must choose the H1 to H2 prefix");

    // H1 is the only mirror destination. Equal first-move costs rank the lower expert ID
    // first, regardless of route slot order. With one active copy, the durable tie wins.
    const ops::IqPairRoundCost helper_limited{
        .primary = {100, 200, 100}, .hot = equal_helper, .cold = equal_helper};
    const Owners cold_only{0, 2, 2};
    copies         = {};
    copies.peer[1] = copies.peer[2] = true;
    wanted                          = cold_only;
    wanted[1]                       = 1;
    const std::array<Column, 1> repeated_rank{{{2, 1, 0, 12, 13, 14}}};
    require(run(repeated_rank, cold_only, copies, helper_limited) == wanted,
            "one-way mirrors must break equal wire ranks by expert ID");
    const std::array<Column, 1> baseline_tie{{{1, 0, 12, 13, 14, 15}}};
    require(run(baseline_tie, cold_only, copies, helper_limited) == cold_only,
            "identical cost must retain the durable assignment");

    // The same all-local prefix may drop H1's whole packet, or not pay for itself when
    // a distinct mapped read makes the primary critical. H2 is absent in both cases.
    const Owners one_helper{1, 1, 0};
    copies            = {};
    copies.primary[0] = copies.primary[1] = copies.mapped[2] = true;
    const std::array<Column, 1> single_column{{{0, 1, 2, 2, 2, 2}}};
    ops::IqPairRoundCost one_cost{
        .primary = {1000, 100, 10'000}, .hot = {10'000, 600, 30'000}, .cold = equal_helper};
    require(run(single_column, one_helper, copies, one_cost) == Owners{},
            "primary-only flex prefix should be able to suppress the helper packet");
    one_cost.host_extra_record_ns = 90'000;
    require(run(single_column, one_helper, copies, one_cost) == one_helper,
            "a mapped host read can make the primary critical");

    // Both helpers have identical copies. The link cost alone decides which card may
    // relieve the saturated primary, and the primary must not also serve the moved record.
    copies                    = {};
    copies.from_primary[0][0] = copies.from_primary[1][0] = true;
    const std::array<Column, 1> local_column{{{0, 1, 2, 3, 4, 5}}};
    ops::IqPairRoundCost offload_cost{
        .primary = {5'000, 200, 0}, .hot = {20'000, 10'000, 0}, .cold = {20'000, 600, 0}};
    wanted    = {};
    wanted[0] = 2;
    require(run(local_column, Owners{}, copies, offload_cost) == wanted,
            "primary copy should go to the faster packet path");
    std::swap(offload_cost.hot, offload_cost.cold);
    wanted[0] = 1;
    require(run(local_column, Owners{}, copies, offload_cost) == wanted,
            "dispatch must use link cost rather than a preferred helper label");

    // Equal high-ID moves need all nine tie bits; both reach 128 new columns at the
    // maximum wire cost. Primary→Cold keys exceed 32 bits and must precede sentinels.
    copies                      = {};
    copies.from_primary[1][255] = copies.from_primary[1][319] = true;
    std::array<Column, ops::kIqPartitionMaxTokens> wide{};
    wide.fill({319, 255, 256, 257, 258, ops::kInactiveExpertRoute});
    constexpr ops::IqPairRoundCost max_wire{
        .primary = {ops::kIqPairMaxServiceNs, 1, ops::kIqPairMaxServiceNs},
        .hot     = {1, 1, 0},
        .cold    = {2'000'000 / 4, ops::kIqPairMaxColumnNs, 0}};
    wanted      = {};
    wanted[255] = wanted[319] = 2;
    require(run(wide, Owners{}, copies, max_wire) == wanted,
            "wide keys must survive the maximum-column-cost prefix walk");
    auto tie_cost             = max_wire;
    tie_cost.cold.record_ns   = ops::kIqPairMaxServiceNs;
    tie_cost.primary.fixed_ns = 0;
    wanted[319]               = 0;
    require(run(wide, Owners{}, copies, tie_cost) == wanted,
            "equal wire deltas must prefer 255 over 319 without truncating either ID");

    for (const int width : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 47, 48, 96, 128}) {
        std::vector<Column> routes(static_cast<std::size_t>(width));
        for (int trial = 0; trial < 16; ++trial) {
            Owners durable{};
            Copies mirror{};
            for (std::size_t e = 0; e < durable.size(); ++e) {
                durable[e]        = static_cast<int>(rng() % (trial % 4 == 0 ? 2U : 3U));
                mirror.peer[e]    = trial % 4 != 0 && durable[e] != 0 && rng() % 3U != 0;
                mirror.primary[e] = trial != 0 && durable[e] != 0 && rng() % 3U != 0;
                mirror.mapped[e]  = trial % 4 == 0 && durable[e] == 0 && rng() % 8U == 0;
                for (auto& bank : mirror.from_primary) {
                    bank[e] = trial % 4 != 0 && durable[e] == 0 && rng() % 3U != 0;
                }
            }
            for (auto& column : routes) {
                for (int& e : column) {
                    // Mix wide incidence, duplicates and clamped expert IDs.
                    e = static_cast<int>(
                            rng() % (trial % 2 == 0 ? 36U : static_cast<unsigned>(kExperts + 8))) -
                        4;
                }
            }
            const ops::IqPairRoundCost cost{.primary = {6500, 617, 17'000},
                                            .hot  = {19'000, trial % 2 == 0 ? 617U : 2469U, 30'000},
                                            .cold = {19'000, trial % 2 == 0 ? 2469U : 617U, 30'000},
                                            .host_extra_record_ns = trial % 4 == 0 ? 150'000U : 0U};
            static_cast<void>(run(routes, durable, mirror, cost));
        }
    }
    require(kept_durable, "fixtures must include a kept durable assignment");
    for (std::size_t src = 0; src < coverage.size(); ++src) {
        for (std::size_t dst = 0; dst < coverage[src].size(); ++dst) {
            require(src == dst || coverage[src][dst], "fixtures must exercise every direction");
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        const bool cpu       = argc == 2 && std::string_view(argv[1]) == "--cpu";
        const bool sanitizer = argc == 2 && std::string_view(argv[1]) == "--sanitizer";
        require(argc == 1 || cpu || sanitizer,
                "usage: ninfer_iq_pair_round_partition_test [--cpu | --sanitizer]");
        check(cpu, sanitizer);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "IQ pair round partition: %s\n", error.what());
        return 1;
    }
    return 0;
}
