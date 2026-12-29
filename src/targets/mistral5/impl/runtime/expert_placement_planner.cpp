#include "targets/mistral5/impl/runtime/expert_placement_planner.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {
namespace {

constexpr std::size_t kLayers  = Geometry::moe_blocks;
constexpr std::size_t kExperts = Geometry::moe.experts;
constexpr std::size_t kTrunk   = kLayers * kExperts;

void require(bool condition, const char* what) {
    if (!condition) { throw std::invalid_argument(std::string("expert placement: ") + what); }
}

void validate(const ExpertPlacementInputs& inputs) {
    require(inputs.use.size() == kTrunk, "the use needs one value per trunk record");
    require(std::ranges::all_of(inputs.use, [](double u) { return std::isfinite(u) && u >= 0.0; }),
            "the use of a record must be finite and not negative");
    require(inputs.helpers.size() <= kMaxExpertHelpers, "too many helpers");
    for (const ExpertHelperShare& helper : inputs.helpers) {
        require(helper.records >= 0, "a helper's bank cannot hold a negative number of records");
        require(std::isfinite(helper.work) && helper.work > 0.0,
                "a helper's share of the work must be positive");
    }
    require(inputs.host_copies >= 0, "the number of host copies cannot be negative");
    const std::int64_t draft =
        inputs.mtp == MtpExecution::Enabled ? kRoutedRecords - kTrunkRecords : 0;
    require(inputs.primary_records >= draft && inputs.primary_records <= draft + kTrunkRecords,
            "the primary records must hold the enabled MTP head and at most every routed record");
}

// The trunk's records by falling use, equal ones by their number.
std::vector<std::size_t> ranked(std::span<const double> use, std::size_t first, std::size_t count) {
    std::vector<std::size_t> order(count);
    std::iota(order.begin(), order.end(), first);
    std::ranges::stable_sort(order, [&](std::size_t a, std::size_t b) { return use[a] > use[b]; });
    return order;
}

// Gives `slots` trunk records the home Primary, layer by layer as plan_expert_placement describes.
void place_primary(std::span<const double> use, std::int64_t slots, std::vector<ExpertHome>& home) {
    std::array<std::vector<std::size_t>, kLayers> order;
    // outside[l][k]: the use of layer l's records from rank k on. Summed from the least used one,
    // so it carries no residue of the large values taken away.
    std::array<std::vector<double>, kLayers> outside;

    struct Layer {
        double outside;
        std::size_t layer;
        std::size_t taken;
    };

    const auto later = [](const Layer& a, const Layer& b) {
        return a.outside != b.outside ? a.outside < b.outside : a.layer > b.layer;
    };
    std::priority_queue<Layer, std::vector<Layer>, decltype(later)> queue(later);
    for (std::size_t l = 0; l < kLayers; ++l) {
        order.at(l)               = ranked(use, l * kExperts, kExperts);
        std::vector<double>& sums = outside.at(l);
        sums.assign(kExperts + 1, 0.0);
        for (std::size_t k = kExperts; k > 0; --k) {
            sums[k - 1] = sums[k] + use[order.at(l)[k - 1]];
        }
        queue.push({.outside = sums[0], .layer = l, .taken = 0});
    }
    for (std::int64_t slot = 0; slot < slots; ++slot) {
        Layer next = queue.top();
        queue.pop();
        home[order.at(next.layer)[next.taken]] = ExpertHome::Primary;
        ++next.taken;
        next.outside = outside.at(next.layer)[next.taken];
        if (next.taken < kExperts) { queue.push(next); }
    }
}

} // namespace

std::vector<double> expert_use(std::span<const std::uint64_t> counts) {
    require(counts.size() == kTrunk, "the counts need one value per trunk record");
    std::vector<double> use(kTrunk);
    for (std::size_t l = 0; l < kLayers; ++l) {
        const auto layer = counts.subspan(l * kExperts, kExperts);
        const double total =
            std::accumulate(layer.begin(), layer.end(), 0.0, [](double sum, std::uint64_t count) {
                return sum + static_cast<double>(count);
            });
        for (std::size_t e = 0; e < kExperts; ++e) {
            use[l * kExperts + e] =
                Geometry::moe.top_k *
                (total > 0.0 ? static_cast<double>(layer[e]) / total : 1.0 / double{kExperts});
        }
    }
    return use;
}

ExpertPlacement plan_expert_placement(const ExpertPlacementInputs& inputs) {
    validate(inputs);
    ExpertPlacement placement{
        .home = std::vector<ExpertHome>(static_cast<std::size_t>(kRoutedRecords), ExpertHome::Host),
        .host_copy = std::vector<bool>(static_cast<std::size_t>(kRoutedRecords), false)};
    std::int64_t trunk_slots = inputs.primary_records;
    if (inputs.mtp == MtpExecution::Enabled) {
        std::fill(placement.home.begin() + static_cast<std::ptrdiff_t>(kTrunk),
                  placement.home.end(), ExpertHome::Primary);
        trunk_slots -= kRoutedRecords - kTrunkRecords;
    }
    place_primary(inputs.use, trunk_slots, placement.home);

    std::array<std::int64_t, kMaxExpertHelpers> space{};
    for (std::size_t h = 0; h < inputs.helpers.size(); ++h) {
        space.at(h) = inputs.helpers[h].records;
    }
    std::array<std::array<double, kMaxExpertHelpers>, kLayers> work{};
    std::int64_t copies = inputs.host_copies;
    for (const std::size_t record : ranked(inputs.use, 0, kTrunk)) {
        if (placement.home[record] == ExpertHome::Primary) { continue; }
        std::array<double, kMaxExpertHelpers>& layer = work.at(record / kExperts);
        std::optional<std::size_t> chosen;
        double least = 0.0;
        for (std::size_t h = 0; h < inputs.helpers.size(); ++h) {
            if (space.at(h) == 0) { continue; }
            const double relative = (layer.at(h) + inputs.use[record]) / inputs.helpers[h].work;
            if (!chosen || relative < least) {
                chosen = h;
                least  = relative;
            }
        }
        if (!chosen) { break; } // Every bank is full: the rest is the tail.
        placement.home[record] = helper_home(*chosen);
        layer.at(*chosen) += inputs.use[record];
        --space.at(*chosen);
        if (copies > 0) {
            placement.host_copy[record] = true;
            --copies;
        }
    }
    return placement;
}

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
