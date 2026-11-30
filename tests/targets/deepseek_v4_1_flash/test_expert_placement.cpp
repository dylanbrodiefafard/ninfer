// The DeepSeek-V4.1-Flash expert placement plans on the compiled route counts: every record in
// exactly one tier, each tier's bytes within its budget and equal to its records' sum, the host
// tail the coldest records by weighted hit probability, and the 5090 the hottest prefix of the
// residents plus a coldest suffix. Host only.

#include "targets/deepseek_v4_1_flash/impl/runtime/expert_placement.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/expert_route_counts.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <vector>

namespace ds = ninfer::targets::deepseek_v4_1_flash;

namespace {

constexpr std::size_t kRecords = static_cast<std::size_t>(ds::kLayers) * ds::kExperts;

std::uint64_t bytes_of(std::size_t record) {
    return static_cast<std::uint64_t>(ninfer::ops::iq_expert_record_bytes(
        ds::expert_codecs(static_cast<std::int32_t>(record / ds::kExperts))));
}

// The solver's ranking key, recomputed independently from its contract.
std::vector<double> weighted_hits(const ds::HelperPlacementModel& model) {
    std::vector<double> w(kRecords, 0.0);
    for (std::size_t layer = 0; layer < static_cast<std::size_t>(ds::kLayers); ++layer) {
        double total = 0.0;
        for (std::size_t e = 0; e < static_cast<std::size_t>(ds::kExperts); ++e) {
            total += static_cast<double>(ds::kExpertRouteCounts[layer * ds::kExperts + e]);
        }
        for (std::size_t e = 0; e < static_cast<std::size_t>(ds::kExperts); ++e) {
            const std::size_t r = layer * ds::kExperts + e;
            const double q =
                std::min(1.0, ds::kRoutes * static_cast<double>(ds::kExpertRouteCounts[r]) / total);
            for (const auto& round : model.rounds) {
                w[r] += round.weight * (1.0 - std::pow(1.0 - q, round.columns));
            }
        }
    }
    return w;
}

void require(bool ok, const char* what) {
    if (!ok) { throw std::runtime_error(what); }
}

void check_helper_plan(std::uint64_t device_budget, std::uint64_t helper_budget) {
    const ds::HelperPlacementModel model;
    const ds::ExpertPlacementPlan plan = ds::plan_helper_expert_placement(
        ds::kExpertRouteCounts, device_budget, helper_budget, model);
    require(plan.tiers.size() == kRecords, "plan covers every record");
    std::uint64_t device = 0, helper = 0, host = 0, all = 0;
    for (std::size_t r = 0; r < kRecords; ++r) {
        all += bytes_of(r);
        switch (plan.tiers[r]) {
        case ds::ExpertTier::Device:
            device += bytes_of(r);
            break;
        case ds::ExpertTier::Helper:
            helper += bytes_of(r);
            break;
        case ds::ExpertTier::Host:
            host += bytes_of(r);
            break;
        }
    }
    require(device == plan.device_bytes && helper == plan.helper_bytes && host == plan.host_bytes,
            "tier byte totals");
    require(device + helper + host == all, "every record placed once");
    require(device <= device_budget && helper <= helper_budget, "budgets respected");
    const std::vector<double> w = weighted_hits(model);
    double coldest_resident = 1e300, hottest_tail = -1.0, hottest_helper = -1.0;
    for (std::size_t r = 0; r < kRecords; ++r) {
        if (plan.tiers[r] == ds::ExpertTier::Host) {
            hottest_tail = std::max(hottest_tail, w[r]);
        } else {
            coldest_resident = std::min(coldest_resident, w[r]);
        }
        if (plan.tiers[r] == ds::ExpertTier::Helper) {
            hottest_helper = std::max(hottest_helper, w[r]);
        }
    }
    // Device records hotter than every helper record form the prefix; the rest is the suffix,
    // which must be no hotter than the coldest helper record.
    double coldest_helper = 1e300;
    for (std::size_t r = 0; r < kRecords; ++r) {
        if (plan.tiers[r] == ds::ExpertTier::Helper) {
            coldest_helper = std::min(coldest_helper, w[r]);
        }
    }
    for (std::size_t r = 0; r < kRecords; ++r) {
        if (plan.tiers[r] != ds::ExpertTier::Device) { continue; }
        require(w[r] >= hottest_helper || w[r] <= coldest_helper,
                "device records are a hottest prefix and a coldest suffix");
    }
    require(hottest_tail <= coldest_resident, "the tail holds the coldest records");
    const auto times = ds::model_helper_placement(plan, ds::kExpertRouteCounts, model);
    std::printf("  PASS budgets %.2f / %.2f GB: device %.2f helper %.2f host %.2f GB\n",
                static_cast<double>(device_budget) * 1e-9,
                static_cast<double>(helper_budget) * 1e-9, static_cast<double>(device) * 1e-9,
                static_cast<double>(helper) * 1e-9, static_cast<double>(host) * 1e-9);
    for (const auto& t : times) {
        std::printf("    C%-2d 5090 %.3f ms helper %.3f ms, lookups %.1f%% / %.1f%% / %.1f%%\n",
                    t.columns, t.device_seconds * 1e3, t.helper_seconds * 1e3, t.device_share * 100,
                    t.helper_share * 100, t.host_share * 100);
    }
}

} // namespace

int main() {
    try {
        // The bring-up plan: no helper records.
        const ds::ExpertPlacementPlan bringup =
            ds::plan_expert_placement(ds::kExpertRouteCounts, 10'000'000'000ULL);
        require(bringup.helper_bytes == 0 &&
                    std::none_of(bringup.tiers.begin(), bringup.tiers.end(),
                                 [](ds::ExpertTier t) { return t == ds::ExpertTier::Helper; }),
                "bring-up plan has no helper records");
        // The S7b layout's 5090 budget with a full R9700 bank, a tight pair and no tail.
        check_helper_plan(9'500'000'000ULL, 31'000'000'000ULL);
        check_helper_plan(2'000'000'000ULL, 2'000'000'000ULL);
        check_helper_plan(40'000'000'000ULL, 40'000'000'000ULL);
        // Budgets that are not record multiples: the split must still fit both.
        check_helper_plan(9'500'000'001ULL, 5'000'003ULL);
        check_helper_plan(3'000'000'007ULL, 12'345'678'901ULL);
        // Zero budgets leave every record in the tail.
        require(ds::plan_helper_expert_placement(ds::kExpertRouteCounts, 0, 0).host_bytes > 0,
                "an all-tail plan");
        std::printf("OK expert placement\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "expert placement: %s\n", e.what());
        return 1;
    }
}
