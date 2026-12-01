#include "runtime/expert_offload/expert_movement_policy.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace ninfer::runtime::expert_offload {
namespace {

constexpr std::size_t index_of(ExpertLocation location) {
    return static_cast<std::size_t>(location);
}

struct Pair {
    ExpertLocation hi;
    ExpertLocation lo;
    ExpertExchangeKind kind;
};

// The pairs in zip order; P <-> RAM alone runs on the Gen5 queue.
constexpr std::array<Pair, 3> kPairs{{
    {ExpertLocation::Primary, ExpertLocation::Ram, ExpertExchangeKind::PrimaryRam},
    {ExpertLocation::Helper, ExpertLocation::Ram, ExpertExchangeKind::HelperRam},
    {ExpertLocation::Primary, ExpertLocation::Helper, ExpertExchangeKind::PrimaryHelper},
}};

} // namespace

void ExpertMovementParams::validate() const {
    const bool costs_rising =
        cost_us[index_of(ExpertLocation::Primary)] < cost_us[index_of(ExpertLocation::Helper)] &&
        cost_us[index_of(ExpertLocation::Helper)] < cost_us[index_of(ExpertLocation::Ram)];
    const bool finite =
        std::isfinite(half_life_lookups) && std::isfinite(hysteresis) &&
        std::isfinite(margin_lookups) && std::isfinite(guard_lookups) &&
        std::isfinite(criticality_margin) &&
        std::ranges::all_of(cost_us, [](double cost) { return std::isfinite(cost); });
    if (!finite || !(half_life_lookups > 0.0) || !(hysteresis >= 1.0) || !(margin_lookups >= 0.0) ||
        !(guard_lookups >= 0.0) || epoch_rounds < 1 || epoch_exchanges < 0 || gen5_starts < 0 ||
        x4_starts < 0 || gen5_in_flight < 1 || x4_in_flight < 1 || !(criticality_margin >= 0.0) ||
        reader_delay_us > 1000000 || !costs_rising) {
        throw std::invalid_argument(
            "expert movement: parameters must be finite, half-life and "
            "epoch positive, hysteresis at "
            "least 1, margin, guard, gate margin and limits nonnegative, "
            "in-flight limits positive, the reader delay at most 1 s, and costs "
            "increasing from P to H to RAM");
    }
}

ExpertMovementPolicy::ExpertMovementPolicy(const ExpertMovementParams& params,
                                           std::span<const std::uint64_t> prior,
                                           std::size_t classes)
    : params_(params), rate_(prior.size(), 0.0),
      last_move_(prior.size(), -std::numeric_limits<double>::infinity()), flex_ram_(classes, 0.0),
      mapped_ram_(classes, 0.0) {
    params_.validate();
    if (prior.empty() || classes == 0) {
        throw std::invalid_argument("expert movement: the prior needs a count per record and at "
                                    "least one class");
    }
    const double total =
        std::accumulate(prior.begin(), prior.end(), 0.0, [](double sum, std::uint64_t count) {
            return sum + static_cast<double>(count);
        });
    if (total > 0.0) {
        const double scale = params_.half_life_lookups / total;
        for (std::size_t code = 0; code < prior.size(); ++code) {
            rate_[code] = static_cast<double>(prior[code]) * scale;
        }
    }
}

void ExpertMovementPolicy::observe(std::span<const std::int64_t> counts,
                                   const ExpertRamLookups& ram) {
    if (counts.size() != rate_.size()) {
        throw std::invalid_argument("expert movement: epoch counts must hold one per record");
    }
    double total = 0.0;
    for (const std::int64_t count : counts) {
        if (count < 0) { throw std::invalid_argument("expert movement: negative epoch count"); }
        total += static_cast<double>(count);
    }
    if (ram.flex.size() != classes() || ram.mapped.size() != classes()) {
        throw std::invalid_argument("expert movement: RAM lookups must hold one per class");
    }
    for (std::size_t c = 0; c < classes(); ++c) {
        if (ram.flex[c] < 0 || ram.mapped[c] < 0) {
            throw std::invalid_argument("expert movement: negative RAM lookup count");
        }
    }
    const double decay = std::exp2(-total / params_.half_life_lookups);
    for (std::size_t c = 0; c < classes(); ++c) {
        flex_ram_[c]   = flex_ram_[c] * decay + static_cast<double>(ram.flex[c]);
        mapped_ram_[c] = mapped_ram_[c] * decay + static_cast<double>(ram.mapped[c]);
    }
    for (std::size_t code = 0; code < rate_.size(); ++code) {
        rate_[code] = rate_[code] * decay + static_cast<double>(counts[code]);
    }
    volume_ += total;
}

double ExpertMovementPolicy::cost_us(ExpertLocation location,
                                     ExpertRecordClass record_class) const {
    const std::size_t c = index_of(record_class);
    const double table  = params_.cost_us[index_of(location)];
    const double total  = flex_ram_.at(c) + mapped_ram_[c];
    if (location != ExpertLocation::Ram || !(total > 0.0)) { return table; }
    const double hit = flex_ram_[c] / total;
    return hit * params_.cost_us[index_of(ExpertLocation::Primary)] + (1.0 - hit) * table;
}

double ExpertMovementPolicy::rate(std::int32_t code) const {
    return rate_.at(static_cast<std::size_t>(code));
}

void ExpertMovementPolicy::note_moved(std::int32_t code) {
    last_move_.at(static_cast<std::size_t>(code)) = volume_;
}

ExpertMovementPlan ExpertMovementPolicy::plan(const ExpertDirectory& directory,
                                              bool gate_open) const {
    if (static_cast<std::size_t>(directory.records()) != rate_.size() ||
        directory.classes() != classes()) {
        throw std::invalid_argument("expert movement: the directory's records or classes differ "
                                    "from the policy's");
    }
    ExpertMovementPlan result;
    result.gate_closed = !gate_open;
    std::vector<ExpertExchange> candidates;
    // Members of each (location, class) that may take part: not busy and not guarded.
    std::array<std::vector<std::vector<std::int32_t>>, kExpertLocations> members;
    for (auto& location : members) { location.resize(classes()); }
    for (std::int32_t code = 0; code < directory.records(); ++code) {
        if (directory.busy(code)) { continue; }
        if (volume_ - last_move_[static_cast<std::size_t>(code)] < params_.guard_lookups) {
            ++result.guarded;
            continue;
        }
        members[index_of(directory.location(code))][index_of(directory.record_class(code))]
            .push_back(code);
    }
    const auto rate_of = [this](std::int32_t code) {
        return rate_[static_cast<std::size_t>(code)];
    };
    for (std::size_t c = 0; c < classes(); ++c) {
        const auto record_class = static_cast<ExpertRecordClass>(c);
        for (const Pair& pair : kPairs) {
            if (pair.kind == ExpertExchangeKind::PrimaryHelper &&
                (!gate_open || !params_.primary_helper_exchanges)) {
                continue;
            }
            // `up` leaves lo at lo's current cost and takes hi's; `down` takes lo's cost on
            // arrival, which for RAM is the mapped read.
            const double cost_hi    = cost_us(pair.hi, record_class);
            const double leave_gap  = cost_us(pair.lo, record_class) - cost_hi;
            const double enter_cost = pair.lo == ExpertLocation::Ram
                                          ? params_.cost_us[index_of(ExpertLocation::Ram)]
                                          : cost_us(pair.lo, record_class);
            const double enter_gap  = enter_cost - cost_hi;
            if (!(leave_gap > 0.0)) {
                ++result.cost_stops;
                continue;
            }
            std::vector<std::int32_t> hot  = members[index_of(pair.lo)][c];
            std::vector<std::int32_t> cold = members[index_of(pair.hi)][c];
            std::ranges::sort(hot, [&](std::int32_t a, std::int32_t b) {
                return std::tuple(-rate_of(a), a) < std::tuple(-rate_of(b), b);
            });
            std::ranges::sort(cold, [&](std::int32_t a, std::int32_t b) {
                return std::tuple(rate_of(a), -a) < std::tuple(rate_of(b), -b);
            });
            const std::size_t pairs = std::min(hot.size(), cold.size());
            for (std::size_t i = 0; i < pairs; ++i) {
                const double up   = rate_of(hot[i]);
                const double down = rate_of(cold[i]);
                // A swap of equal rates gains nothing, whatever the parameters.
                if (!(up > down && up >= params_.hysteresis * down + params_.margin_lookups)) {
                    ++result.hysteresis_stops;
                    break;
                }
                const double gain = up * leave_gap - down * enter_gap;
                if (!(gain > 0.0)) {
                    ++result.cost_stops;
                    break;
                }
                candidates.push_back(
                    {.kind = pair.kind, .up = hot[i], .down = cold[i], .gain = gain});
            }
        }
    }
    std::ranges::sort(candidates, [](const ExpertExchange& a, const ExpertExchange& b) {
        return std::tuple(-a.gain, a.up, a.down) < std::tuple(-b.gain, b.up, b.down);
    });
    std::vector<bool> taken(rate_.size(), false);
    for (const ExpertExchange& candidate : candidates) {
        std::vector<ExpertExchange>& queue =
            candidate.kind == ExpertExchangeKind::PrimaryRam ? result.gen5 : result.x4;
        const auto up   = static_cast<std::size_t>(candidate.up);
        const auto down = static_cast<std::size_t>(candidate.down);
        if (taken[up] || taken[down]) {
            ++result.claimed;
            continue;
        }
        if (queue.size() >= static_cast<std::size_t>(params_.epoch_exchanges)) { continue; }
        taken[up]   = true;
        taken[down] = true;
        queue.push_back(candidate);
    }
    return result;
}

} // namespace ninfer::runtime::expert_offload
