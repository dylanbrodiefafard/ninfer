#include "targets/deepseek_v4_1_flash/impl/runtime/pair_balance.h"

#include "targets/deepseek_v4_1_flash/impl/runtime/expert_placement.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace ninfer::targets::deepseek_v4_1_flash {
namespace {

constexpr auto kRecords                      = static_cast<std::size_t>(kLayers) * kExperts;
constexpr double kMarginNs                   = 2500;
constexpr double kFractionalMargin           = 0.05;
constexpr double kReplaceRatio               = 1.25;
constexpr double kReplaceMargin              = 16.0;
constexpr std::uint64_t kMinimumTimingRounds = 4;
constexpr double kPaybackRounds              = 2048;

std::size_t index(PairSide side) noexcept { return static_cast<std::size_t>(side); }

bool unmirrored(const PairRecord& record) {
    return !record.flex &&
           std::ranges::count_if(record.addresses, [](auto addr) { return addr != 0; }) == 1;
}

struct Branch {
    double busy_ns, record_ns, create_ns, remove_ns;

    [[nodiscard]] double at(double delta) const noexcept {
        // A record appears at most once per round. First-packet credit is bounded by
        // the estimated reach change; large differences still pay the marginal bytes.
        const double first = delta < 0 ? remove_ns : create_ns;
        return std::max(0.0, busy_ns + delta * record_ns + std::clamp(delta, -1.0, 1.0) * first);
    }
};

struct Edge {
    Branch a, b;
    double other_ns, before_ns, margin_ns;

    [[nodiscard]] double gain(double peak) const noexcept { return before_ns - peak - margin_ns; }

    [[nodiscard]] double exchange_gain(double delta) const noexcept {
        return gain(std::max({a.at(-delta), b.at(delta), other_ns}));
    }
};

Edge edge(const PairLayerBusyNs& busy, const PairPacketModel& packets,
          const ops::IqPairRoundCost& cost, std::size_t layer, std::size_t i, std::size_t j,
          double bytes) {
    const std::array sides{cost.primary, cost.hot, cost.cold};
    const auto branch = [&](std::size_t side) {
        const double fixed = side == 0 ? 0 : packets.fixed_ns[side].value_or(sides[side].fixed_ns);
        const auto& reach  = packets.layers[layer][side];
        return Branch{busy[layer][side], static_cast<double>(sides[side].record_ns),
                      fixed * reach.create_fraction, fixed * reach.remove_fraction};
    };
    const double before = std::ranges::max(busy[layer]);
    // A swap traverses both links in both directions. Pacing caps live contention separately.
    const double payback = 2 * bytes * (sides[i].column_ns + sides[j].column_ns) /
                           (kIqHelperColumnWireBytes * kPaybackRounds);
    // The three side indices sum to kPairSides; the third side's service is unchanged.
    return {branch(i), branch(j), busy[layer][kPairSides - i - j], before,
            std::max({kMarginNs, kFractionalMargin * before, payback})};
}

struct RankedSide {
    std::array<std::size_t, kExperts> codes;
    std::size_t size = 0;
};

std::pair<double, PairExchange> balance_edge(const Edge& cost, const RankedSide& a,
                                             const RankedSide& b, std::span<const double> scores,
                                             double hits_per_score) {
    const auto delta = [&](std::size_t i, std::size_t j) {
        return (scores[a.codes[i]] - scores[b.codes[j]]) * hits_per_score;
    };
    // Both rankings ascend by score. Along a row, increasing j makes A slower and B
    // faster; along a column, increasing i does the opposite. Walk their crossing.
    double peak = cost.before_ns;
    for (std::size_t i = 0, j = 0; i < a.size && j < b.size;) {
        const double hits = delta(i, j);
        const double left = cost.a.at(-hits), right = cost.b.at(hits);
        peak = std::min(peak, std::max({left, right, cost.other_ns}));
        if (left > right) {
            ++i;
        } else {
            ++j;
        }
    }
    const double gain = cost.gain(peak);
    if (gain <= 0) { return {gain, {0, 0}}; }

    // The unaffected side can make an interval of deltas tie for the best peak. Walk
    // both ends of that interval and keep the minimum record code in a monotone deque.
    PairExchange best{kRecords, kRecords};
    std::array<std::size_t, kExperts> queue;
    std::size_t low = 0, high = 0, first = 0, end = 0;
    for (std::size_t i = 0; i < a.size; ++i) {
        while (low < b.size && cost.gain(cost.b.at(delta(i, low))) < gain) { ++low; }
        while (first < end && queue[first] < low) { ++first; }
        high = std::max(high, low);
        while (high < b.size && cost.gain(cost.a.at(-delta(i, high))) >= gain) {
            while (first < end && b.codes[queue[end - 1]] > b.codes[high]) { --end; }
            queue[end++] = high++;
        }
        if (first == end) { continue; }
        const auto [lo, hi] = std::minmax(a.codes[i], b.codes[queue[first]]);
        if (std::pair{lo, hi} < std::pair{best.first, best.second}) { best = {lo, hi}; }
    }
    return {gain, best};
}

} // namespace

PairBalance::PairBalance(std::span<const std::uint64_t> prior, double half_life_lookups)
    : counts_(prior.size()), scores_(prior.size()), cooldown_until_(prior.size()),
      half_life_lookups_(half_life_lookups) {
    if (prior.size() != kRecords || !std::isfinite(half_life_lookups_) || half_life_lookups_ <= 0) {
        throw std::invalid_argument("IQ pair balance: invalid count shape or half-life");
    }
    const auto total = std::accumulate(prior.begin(), prior.end(), 0.0);
    if (total > 0) {
        for (std::size_t r = 0; r < kRecords; ++r) {
            scores_[r] = static_cast<double>(prior[r]) * half_life_lookups_ / total;
        }
    }
}

void PairBalance::observe(std::span<const std::int64_t> counts, const PairLayerBusyNs& busy_ns,
                          std::uint64_t measured_rounds, std::uint64_t routes_rounds,
                          const PairPacketModel& packets) {
    if (counts.size() != kRecords || routes_rounds == 0 || measured_rounds > routes_rounds) {
        throw std::invalid_argument("IQ pair balance: invalid epoch counts");
    }
    double lookups = 0;
    for (std::size_t r = 0; r < kRecords; ++r) {
        if (counts[r] < counts_[r]) { throw std::logic_error("IQ pair balance: counts regressed"); }
        lookups += static_cast<double>(counts[r] - counts_[r]);
    }
    packets_ = packets;
    volume_ += lookups;
    const double decay = std::exp2(-lookups / half_life_lookups_);
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        double hits = 0, weight = 0;
        for (std::size_t r = layer * kExperts; r < (layer + 1) * kExperts; ++r) {
            const auto delta = static_cast<double>(counts[r] - counts_[r]);
            hits += delta;
            scores_[r] = decay * scores_[r] + delta;
            weight += scores_[r];
            counts_[r] = counts[r];
        }
        hits_per_score_[layer] = measured_rounds < kMinimumTimingRounds || weight == 0
                                     ? 0
                                     : hits / (weight * static_cast<double>(routes_rounds));
        for (std::size_t side = 0; side < kPairSides; ++side) {
            const double sum = busy_ns[layer][side];
            if (sum < 0 || !std::isfinite(sum)) {
                throw std::invalid_argument("IQ pair balance: invalid branch duration");
            }
            busy_ns_[layer][side] =
                measured_rounds == 0 ? 0 : sum / static_cast<double>(measured_rounds);
        }
    }
}

double PairBalance::exchange_gain(PairExchange plan, std::span<const PairRecord> records,
                                  std::span<const ops::IqPairRoundCost> costs) const {
    const auto [a, b] = plan;
    const auto layer  = a / kExperts;
    if (a >= b || b >= records.size() || b / kExperts != layer || hits_per_score_[layer] == 0 ||
        cooldown_until_[a] > volume_ || cooldown_until_[b] > volume_) {
        return 0;
    }
    const auto& first  = records[a];
    const auto& second = records[b];
    if (first.owner == second.owner || !unmirrored(first) || !unmirrored(second)) { return 0; }
    const auto i = index(first.owner), j = index(second.owner);
    const auto bytes = static_cast<double>(
        ops::iq_expert_record_bytes(expert_codecs(static_cast<std::int32_t>(layer))));
    const auto cost   = edge(busy_ns_, packets_, costs[layer], layer, i, j, bytes);
    const double hits = (scores_[a] - scores_[b]) * hits_per_score_[layer];
    return cost.exchange_gain(hits);
}

std::optional<PairExchange> PairBalance::exchange(std::span<const PairRecord> records,
                                                  std::span<const ops::IqPairRoundCost> costs,
                                                  bool allow_cold) const {
    if (records.size() != kRecords || costs.size() != kLayers) {
        throw std::invalid_argument("IQ pair balance: invalid placement shape");
    }
    std::optional<PairExchange> best;
    double gain = 0;
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        if (hits_per_score_[layer] == 0) { continue; }
        std::array<RankedSide, kPairSides> ranked;
        for (std::size_t r = layer * kExperts; r < (layer + 1) * kExperts; ++r) {
            if (cooldown_until_[r] <= volume_ && unmirrored(records[r]) &&
                (allow_cold || records[r].owner != PairSide::Cold)) {
                auto& side              = ranked[index(records[r].owner)];
                side.codes[side.size++] = r;
            }
        }
        const auto critical = static_cast<std::size_t>(std::ranges::max_element(busy_ns_[layer]) -
                                                       busy_ns_[layer].begin());
        if (ranked[critical].size == 0) { continue; }
        for (auto& side : ranked) {
            std::ranges::sort(std::span(side.codes).first(side.size), std::less<>{},
                              [this](std::size_t r) { return scores_[r]; });
        }
        const auto bytes = static_cast<double>(
            ops::iq_expert_record_bytes(expert_codecs(static_cast<std::int32_t>(layer))));
        for (std::size_t receiver = 0; receiver < kPairSides; ++receiver) {
            if (receiver == critical || ranked[receiver].size == 0) { continue; }
            const auto cost =
                edge(busy_ns_, packets_, costs[layer], layer, critical, receiver, bytes);
            const auto [improvement, candidate] = balance_edge(
                cost, ranked[critical], ranked[receiver], scores_, hits_per_score_[layer]);
            if (improvement > gain || (improvement == gain && best &&
                                       std::pair{candidate.first, candidate.second} <
                                           std::pair{best->first, best->second})) {
                best = candidate;
                gain = improvement;
            }
        }
    }
    return best;
}

bool PairBalance::worth_refill(PairMirrorRefill plan, std::span<const PairRecord> records) const {
    const auto [from, victim, destination] = plan;
    const auto dest                        = index(destination);
    // Both records must have the same peer owner; the victim's fixed slot becomes the spare.
    return destination != PairSide::Primary && records[from].owner != PairSide::Primary &&
           records[from].owner != destination && records[victim].owner == records[from].owner &&
           records[from].addresses[dest] == 0 && records[victim].addresses[dest] != 0 &&
           scores_[from] > kReplaceRatio * scores_[victim] + kReplaceMargin;
}

std::optional<PairMirrorRefill> PairBalance::mirror(std::span<const PairRecord> records) const {
    if (records.size() != kRecords) {
        throw std::invalid_argument("IQ pair balance: invalid copy map");
    }
    namespace eo = runtime::expert_offload;
    std::array<std::size_t, kLayers> classes{};
    for (std::int32_t layer = 0; layer < kLayers; ++layer) {
        classes[static_cast<std::size_t>(layer)] = eo::index_of(expert_record_class(layer));
    }
    std::array<std::array<std::optional<std::size_t>, kExpertClassPairs.size()>, kPairSides>
        victims{};
    for (std::size_t r = 0; r < records.size(); ++r) {
        const auto owner = records[r].owner;
        if (owner == PairSide::Primary) { continue; }
        const auto destination = owner == PairSide::Hot ? PairSide::Cold : PairSide::Hot;
        if (records[r].addresses[index(destination)] == 0) { continue; }
        auto& victim = victims[index(destination)][classes[r / kExperts]];
        if (!victim || scores_[r] < scores_[*victim]) { victim = r; }
    }
    std::optional<PairMirrorRefill> best;
    double gain = 0;
    for (std::size_t r = 0; r < records.size(); ++r) {
        const auto owner = records[r].owner;
        if (owner == PairSide::Primary) { continue; }
        const auto destination = owner == PairSide::Hot ? PairSide::Cold : PairSide::Hot;
        const auto victim      = victims[index(destination)][classes[r / kExperts]];
        if (!victim) { continue; }
        const PairMirrorRefill candidate{r, *victim, destination};
        if (worth_refill(candidate, records) && scores_[r] - scores_[*victim] > gain) {
            best = candidate;
            gain = scores_[r] - scores_[*victim];
        }
    }
    return best;
}

void PairBalance::published(PairExchange plan) {
    cooldown_until_[plan.first] = cooldown_until_[plan.second] = volume_ + half_life_lookups_ / 4;
}

} // namespace ninfer::targets::deepseek_v4_1_flash
