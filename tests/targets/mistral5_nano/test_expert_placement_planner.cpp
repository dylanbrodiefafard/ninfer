// The placement planner of the expert helper (runtime/expert_placement_planner.h) on the CPU:
// counts per home, the balance over the layers and between two helpers, the ranking of banks and
// host copies, the MTP head's records and the rejected inputs, with the use from the compiled
// counts and from synthetic counts with one heavy layer; and the split masks built from a placement
// (runtime/expert_helper_masks.h).
#include "targets/mistral5/impl/runtime/expert_placement_planner.h"
#include "targets/mistral5/impl/runtime/expert_helper_masks.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer::targets::mistral5_nano;

constexpr auto kLayers       = static_cast<std::size_t>(Geometry::moe_blocks);
constexpr auto kExperts      = static_cast<std::size_t>(Geometry::moe.experts);
constexpr auto kTrunk        = static_cast<std::size_t>(kTrunkRecords);
constexpr auto kDraftRecords = kRoutedRecords - kTrunkRecords;

int check(bool condition, const std::string& what) {
    if (condition) { return 0; }
    std::cerr << "FAIL " << what << '\n';
    return 1;
}

std::vector<double> compiled_use() {
    const auto prior = Geometry::expert_placement_prior;
    return expert_use(std::vector<std::uint64_t>(prior.begin(), prior.end()));
}

// Layer 5 spreads its routes evenly, every other layer concentrates them.
std::vector<double> uneven_use() {
    std::vector<std::uint64_t> counts(kTrunk);
    for (std::size_t r = 0; r < kTrunk; ++r) {
        const std::size_t e = r % kExperts;
        counts[r]           = r / kExperts == 5 ? 1000 : 1'000'000 / (1 + e * e);
    }
    return expert_use(counts);
}

std::int64_t count(const ExpertPlacement& placement, ExpertHome home) {
    return std::ranges::count(placement.home, home);
}

// The summed use of layer `layer`'s records for which `counted` holds.
template <class Counted>
double layer_use(const std::vector<double>& use, std::size_t layer, Counted&& counted) {
    double sum = 0.0;
    for (std::size_t r = layer * kExperts; r < (layer + 1) * kExperts; ++r) {
        if (counted(r)) { sum += use[r]; }
    }
    return sum;
}

int use_cases() {
    int failures = 0;
    for (const std::vector<double>& use : {compiled_use(), uneven_use()}) {
        for (std::size_t l = 0; l < kLayers; ++l) {
            const double total = layer_use(use, l, [](std::size_t) { return true; });
            failures += check(total > 10.0 - 1e-9 && total < 10.0 + 1e-9,
                              "a column routes ten times per layer");
        }
    }
    const std::vector<double> empty = expert_use(std::vector<std::uint64_t>(kTrunk, 0));
    failures += check(std::ranges::all_of(empty, [&](double u) { return u == 10.0 / 512.0; }),
                      "a layer without counts has equal shares");
    return failures;
}

int one_helper_case(const std::string& name, const std::vector<double>& use, MtpExecution mtp) {
    constexpr std::int64_t kPrimary = 2494;
    constexpr std::int64_t kBank    = 9637;
    constexpr std::int64_t kCopies  = 2570;
    const std::array<ExpertHelperShare, 1> helpers{{{.records = kBank, .work = 1.0}}};
    const ExpertPlacementInputs inputs{.use             = use,
                                       .mtp             = mtp,
                                       .primary_records = kPrimary,
                                       .helpers         = helpers,
                                       .host_copies     = kCopies};
    const ExpertPlacement placement = plan_expert_placement(inputs);
    int failures                    = 0;
    failures += check(placement.home.size() == static_cast<std::size_t>(kRoutedRecords) &&
                          placement.host_copy.size() == placement.home.size(),
                      name + ": every record has a home");
    failures += check(count(placement, ExpertHome::Primary) == kPrimary &&
                          count(placement, ExpertHome::Helper0) == kBank &&
                          count(placement, ExpertHome::Helper1) == 0,
                      name + ": the primary slots and the bank are full");
    const ExpertHome draft = mtp == MtpExecution::Enabled ? ExpertHome::Primary : ExpertHome::Host;
    failures += check(std::all_of(placement.home.begin() + static_cast<std::ptrdiff_t>(kTrunk),
                                  placement.home.end(), [&](ExpertHome h) { return h == draft; }),
                      name + ": the MTP head's home");

    // The layers' use outside the primary differs by less than one record's use, unless a layer
    // had less than the others to begin with. The last slot of the heaviest layer went to it, so no
    // layer stands above another by more than the record it took last.
    double most = 0.0;
    for (std::size_t l = 0; l < kLayers; ++l) {
        most = std::max(most, layer_use(use, l, [&](std::size_t r) {
                            return placement.home[r] != ExpertHome::Primary;
                        }));
    }
    for (std::size_t l = 0; l < kLayers; ++l) {
        double last       = std::numeric_limits<double>::infinity();
        double hottest    = 0.0;
        double outside    = 0.0;
        std::size_t taken = 0;
        for (std::size_t r = l * kExperts; r < (l + 1) * kExperts; ++r) {
            if (placement.home[r] == ExpertHome::Primary) {
                last = std::min(last, use[r]);
                ++taken;
            } else {
                hottest = std::max(hottest, use[r]);
                outside += use[r];
            }
        }
        failures += check(taken == 0 || last >= hottest,
                          name + ": a layer's primary records are its most used");
        failures += check(taken == 0 || outside + last >= most - 1e-9,
                          name + ": no slot went to a layer that needed it less");
    }

    double coldest_bank = std::numeric_limits<double>::infinity();
    double hottest_tail = 0.0;
    double coldest_copy = coldest_bank;
    double hottest_rest = 0.0;
    std::int64_t copies = 0;
    for (std::size_t r = 0; r < kTrunk; ++r) {
        const bool helper = placement.home[r] == ExpertHome::Helper0;
        if (helper) { coldest_bank = std::min(coldest_bank, use[r]); }
        if (placement.home[r] == ExpertHome::Host) {
            hottest_tail = std::max(hottest_tail, use[r]);
        }
        if (placement.host_copy[r]) {
            failures += check(helper, name + ": only a helper record has a host copy");
            coldest_copy = std::min(coldest_copy, use[r]);
            ++copies;
        } else if (helper) {
            hottest_rest = std::max(hottest_rest, use[r]);
        }
    }
    failures += check(coldest_bank >= hottest_tail, name + ": the tail is the least used");
    failures += check(copies == kCopies && coldest_copy >= hottest_rest,
                      name + ": the most used helper records have the host copies");
    const ExpertPlacement again = plan_expert_placement(inputs);
    failures += check(again.home == placement.home && again.host_copy == placement.host_copy,
                      name + ": the same inputs give the same placement");
    return failures;
}

int two_helper_case(const std::vector<double>& use) {
    const std::array<ExpertHelperShare, 2> helpers{
        {{.records = 9637, .work = 0.55}, {.records = 9637, .work = 0.45}}};
    const ExpertPlacement placement = plan_expert_placement({.use = use,
                                                             .mtp = MtpExecution::Enabled,
                                                             .primary_records = 2494,
                                                             .helpers         = helpers,
                                                             .host_copies     = 2048});
    int failures                    = check(count(placement, ExpertHome::Host) == 0,
                                            "two helpers: nothing is left for host memory");
    std::array<std::size_t, 2> copies{};
    for (std::size_t r = 0; r < placement.home.size(); ++r) {
        if (placement.host_copy[r]) { ++copies.at(helper_of(placement.home[r]).value()); }
    }
    failures += check(copies[0] > 0 && copies[1] > 0 && copies[0] + copies[1] == 2048,
                      "the shared host-copy budget covers both banks");
    for (std::size_t l = 0; l < kLayers; ++l) {
        std::array<double, 2> work{};
        double hottest = 0.0;
        for (std::size_t r = l * kExperts; r < (l + 1) * kExperts; ++r) {
            const auto helper = helper_of(placement.home[r]);
            if (!helper) { continue; }
            work.at(*helper) += use[r];
            hottest = std::max(hottest, use[r]);
        }
        // Relative to their shares the two differ by at most one record's use.
        failures += check(work[0] > 0 && work[1] > 0 &&
                              std::abs(work[0] / 0.55 - work[1] / 0.45) <= hottest / 0.45 + 1e-9,
                          "two helpers: the work of layer " + std::to_string(l) + " is shared");
    }
    return failures;
}

int bound_cases(const std::vector<double>& use) {
    // No helper: the tail takes the rest. Every record on the primary: nothing remains.
    const ExpertPlacement alone = plan_expert_placement(
        {.use = use, .primary_records = kDraftRecords, .helpers = {}, .host_copies = 5});
    int failures = check(count(alone, ExpertHome::Primary) == kDraftRecords &&
                             count(alone, ExpertHome::Host) == kTrunkRecords &&
                             std::ranges::none_of(alone.host_copy, [](bool copy) { return copy; }),
                         "without a helper the trunk is the tail");
    const std::array<ExpertHelperShare, 1> helpers{{{.records = 100, .work = 1.0}}};
    const ExpertPlacement full = plan_expert_placement(
        {.use = use, .primary_records = kRoutedRecords, .helpers = helpers, .host_copies = 5});
    failures +=
        check(count(full, ExpertHome::Primary) == kRoutedRecords, "every record fits the primary");
    return failures;
}

int rejected_cases(const std::vector<double>& use) {
    const auto rejects = [](const ExpertPlacementInputs& inputs, const std::string& what) {
        try {
            static_cast<void>(plan_expert_placement(inputs));
        } catch (const std::invalid_argument&) { return 0; }
        return check(false, "accepted " + what);
    };
    const std::array<ExpertHelperShare, 3> three{};
    const std::array<ExpertHelperShare, 1> idle{{{.records = 1, .work = 0.0}}};
    const std::array<ExpertHelperShare, 1> negative{{{.records = -1, .work = 1.0}}};
    std::vector<double> broken(use);
    broken[7] = std::numeric_limits<double>::quiet_NaN();
    const std::vector<double> narrow(use.begin(), use.end() - 1);
    int failures = 0;
    failures += rejects({.use = narrow, .primary_records = 600}, "a use of another size");
    failures += rejects({.use = broken, .primary_records = 600}, "a NaN use");
    failures += rejects({.use = use, .primary_records = kDraftRecords - 1},
                        "fewer primary records than the MTP head");
    failures += rejects({.use = use, .primary_records = kRoutedRecords + 1},
                        "more primary records than exist");
    failures +=
        rejects({.use = use, .mtp = MtpExecution::Disabled, .primary_records = kTrunkRecords + 1},
                "primary slots for the disabled MTP head");
    failures += rejects({.use = use, .primary_records = 600, .helpers = three}, "three helpers");
    failures += rejects({.use = use, .primary_records = 600, .helpers = idle}, "a share of 0");
    failures +=
        rejects({.use = use, .primary_records = 600, .helpers = negative}, "a negative bank");
    failures += rejects({.use = use, .primary_records = 600, .helpers = {}, .host_copies = -1},
                        "a negative number of copies");
    return failures;
}

bool has(std::span<const std::uint32_t> table, std::size_t record) {
    return ((table[record / 32] >> (record % 32)) & 1U) != 0;
}

// Every trunk record is computed exactly once: on the primary, or on the one helper whose
// "elsewhere" table leaves it out.
int mask_cases(const std::vector<double>& use) {
    const std::array<ExpertHelperShare, 2> shares{
        {{.records = 5000, .work = 0.55}, {.records = 4000, .work = 0.45}}};
    const ExpertPlacement placement = plan_expert_placement(
        {.use = use, .primary_records = 2494, .helpers = shares, .host_copies = 0});
    std::array<std::vector<std::uint32_t>, 2> tables{home_mask(placement, ExpertHome::Helper0),
                                                     home_mask(placement, ExpertHome::Helper1)};
    // One record of each helper has a mirror: it leaves that helper's table and becomes local.
    std::array<std::size_t, 2> mirrored{};
    for (std::size_t h = 0; h < tables.size(); ++h) {
        const auto record = static_cast<std::size_t>(
            std::ranges::find(placement.home, helper_home(h)) - placement.home.begin());
        mirrored[h] = record;
        tables[h][record / 32] &= ~(std::uint32_t{1} << (record % 32));
    }

    int failures = 0;
    for (std::size_t helpers = 0; helpers <= tables.size(); ++helpers) {
        const std::vector<std::span<const std::uint32_t>> inputs(
            tables.begin(), tables.begin() + static_cast<std::ptrdiff_t>(helpers));
        std::vector<std::uint32_t> out((helpers + 1) * kExpertMaskTableWords);
        build_split_masks(inputs, out);
        const auto table = [&](std::size_t t) {
            return std::span<const std::uint32_t>(out).subspan(t * kExpertMaskTableWords,
                                                               kExpertMaskTableWords);
        };
        bool right = true;
        for (std::size_t r = 0; r < kTrunk; ++r) {
            bool local = true;
            for (std::size_t h = 0; h < helpers; ++h) {
                const bool computes = placement.home[r] == helper_home(h) && r != mirrored[h];
                right &= has(table(1 + h), r) == !computes;
                local &= !computes;
            }
            right &= has(table(0), r) == local;
        }
        failures += check(right, "split masks with " + std::to_string(helpers) + " helpers");
    }
    tables[0][3] = tables[1][3] = 1U;
    const std::array<std::span<const std::uint32_t>, 2> shared{tables[0], tables[1]};
    std::vector<std::uint32_t> out(3 * kExpertMaskTableWords);
    bool refused = false;
    try {
        build_split_masks(shared, out);
    } catch (const std::logic_error&) { refused = true; }
    return failures + check(refused, "an expert of two helpers is refused");
}

} // namespace

int main() {
    try {
        const std::vector<double> compiled = compiled_use();
        const std::vector<double> uneven   = uneven_use();
        int failures                       = use_cases();
        for (const MtpExecution mtp : {MtpExecution::Enabled, MtpExecution::Disabled}) {
            const std::string suffix = mtp == MtpExecution::Enabled ? " with MTP" : " without MTP";
            failures += one_helper_case("compiled counts" + suffix, compiled, mtp);
            failures += one_helper_case("uneven counts" + suffix, uneven, mtp);
        }
        failures += two_helper_case(compiled) + two_helper_case(uneven);
        failures += bound_cases(compiled) + rejected_cases(compiled) + mask_cases(compiled);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " mistral5 expert placement planner\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "mistral5 expert placement planner: " << error.what() << '\n';
        return 1;
    }
}
