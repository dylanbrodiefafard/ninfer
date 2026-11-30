// The adaptive-residency policy (runtime/expert_offload/expert_movement_policy.h) against an
// independent naive oracle and hand-computed cases: the prior's scale, volume decay (exact powers
// of two), the startup fixed point (a placement ranked by the prior plans nothing), random
// placements and rates and RAM flex-hit ratios whose plans must equal the oracle's exactly (queues,
// order and gains) with busy records, guarded records and a closed gate, the per-codec RAM cost (a
// codec whose RAM lookups a flex slot serves is not promoted over H, a swap that loses is not
// planned, NVFP4 is), the decay of the flex/mapped totals, and parameter validation.

#include "runtime/expert_offload_names.h"
#include "runtime/expert_offload/expert_movement_policy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::targets::qwen3_8_flash_next;
using ops::MoeExpertCodec;

constexpr std::int32_t kRecords = 2 * ops::kMoeExperts;

void check(bool ok, const std::string& message) {
    if (!ok) { throw std::runtime_error(message); }
}

constexpr std::size_t at(ExpertLocation location) { return static_cast<std::size_t>(location); }

// An epoch without RAM lookups.
ExpertRamLookups no_ram() {
    return {.flex   = std::vector<std::int64_t>(kMoeExpertClasses, 0),
            .mapped = std::vector<std::int64_t>(kMoeExpertClasses, 0)};
}

// A directory placing record `code` at locations[code], with no slack.
ExpertDirectory make_directory(const std::vector<MoeExpertCodec>& codecs,
                               const std::vector<ExpertLocation>& locations) {
    ExpertDirectory::Pools pools;
    for (auto& location : pools) { location.resize(kMoeExpertClasses); }
    static std::vector<std::byte> host(kRecords);
    std::vector<ExpertRecordClass> classes;
    for (std::int32_t code = 0; code < kRecords; ++code) {
        const auto c = static_cast<std::size_t>(code);
        classes.push_back(moe_record_class(codecs[c]));
        auto& pool = pools[at(locations[c])][static_cast<std::size_t>(codecs[c])];
        ExpertSlot slot{.address = (c + 1) * 256, .record = code};
        if (locations[c] == ExpertLocation::Ram) { slot.host = &host[c]; }
        pool.push_back(slot);
    }
    return ExpertDirectory(classes, kMoeClassBytes, std::move(pools));
}

// The oracle: for each codec and pair, repeatedly take the hottest remaining lo record and the
// coldest remaining hi record by linear scans, stop at the first failing pair; then accept
// candidates by repeated argmax of the (gain, -up, -down) key.
ExpertMovementPlan oracle(const ExpertMovementParams& params, const std::vector<double>& rate,
                          const std::vector<MoeExpertCodec>& codecs,
                          const std::vector<ExpertLocation>& locations,
                          const std::vector<bool>& excluded, bool gate_open,
                          const std::array<double, 2>& ram_hit) {
    struct Pair {
        ExpertLocation hi, lo;
        ExpertExchangeKind kind;
    };

    const Pair pairs[] = {
        {ExpertLocation::Primary, ExpertLocation::Ram, ExpertExchangeKind::PrimaryRam},
        {ExpertLocation::Helper, ExpertLocation::Ram, ExpertExchangeKind::HelperRam},
        {ExpertLocation::Primary, ExpertLocation::Helper, ExpertExchangeKind::PrimaryHelper}};
    std::vector<ExpertExchange> candidates;
    for (int codec = 0; codec < 2; ++codec) {
        for (const Pair& pair : pairs) {
            if (pair.kind == ExpertExchangeKind::PrimaryHelper &&
                (!gate_open || !params.primary_helper_exchanges)) {
                continue;
            }
            std::vector<bool> used(kRecords, false);
            for (;;) {
                int hot = -1, cold = -1;
                for (int code = 0; code < kRecords; ++code) {
                    const auto c = static_cast<std::size_t>(code);
                    if (excluded[c] || used[c] || static_cast<int>(codecs[c]) != codec) {
                        continue;
                    }
                    if (locations[c] == pair.lo &&
                        (hot < 0 || rate[c] > rate[static_cast<std::size_t>(hot)])) {
                        hot = code;
                    }
                    if (locations[c] == pair.hi &&
                        (cold < 0 || rate[c] <= rate[static_cast<std::size_t>(cold)])) {
                        cold = code;
                    }
                }
                if (hot < 0 || cold < 0) { break; }
                // The naive formula: a RAM record costs hit * P + (1 - hit) * RAM.
                const auto cost = [&](ExpertLocation location) {
                    return location == ExpertLocation::Ram
                               ? ram_hit[static_cast<std::size_t>(codec)] *
                                         params.cost_us[at(ExpertLocation::Primary)] +
                                     (1.0 - ram_hit[static_cast<std::size_t>(codec)]) *
                                         params.cost_us[at(ExpertLocation::Ram)]
                               : params.cost_us[at(location)];
                };
                const double up   = rate[static_cast<std::size_t>(hot)];
                const double down = rate[static_cast<std::size_t>(cold)];
                if (!(up > down && up >= params.hysteresis * down + params.margin_lookups)) {
                    break;
                }
                // The swap's modelled saving: `up` leaves lo at lo's cost, `down` enters it at the
                // mapped cost (RAM) or lo's table cost (H).
                const double leave = cost(pair.lo) - cost(pair.hi);
                const double enter =
                    (pair.lo == ExpertLocation::Ram ? params.cost_us[at(ExpertLocation::Ram)]
                                                    : cost(pair.lo)) -
                    cost(pair.hi);
                const double gain = up * leave - down * enter;
                if (!(leave > 0.0) || !(gain > 0.0)) { break; }
                used[static_cast<std::size_t>(hot)]  = true;
                used[static_cast<std::size_t>(cold)] = true;
                candidates.push_back({pair.kind, hot, cold, gain});
            }
        }
    }
    ExpertMovementPlan plan;
    std::vector<bool> taken(kRecords, false), spent(candidates.size(), false);
    for (std::size_t round = 0; round < candidates.size(); ++round) {
        std::size_t best = candidates.size();
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            if (spent[i]) { continue; }
            const auto key = [&](std::size_t j) {
                return std::tuple(candidates[j].gain, -candidates[j].up, -candidates[j].down);
            };
            if (best == candidates.size() || key(i) > key(best)) { best = i; }
        }
        spent[best]                    = true;
        const ExpertExchange& exchange = candidates[best];
        auto& queue = exchange.kind == ExpertExchangeKind::PrimaryRam ? plan.gen5 : plan.x4;
        if (taken[static_cast<std::size_t>(exchange.up)] ||
            taken[static_cast<std::size_t>(exchange.down)] ||
            queue.size() >= static_cast<std::size_t>(params.epoch_exchanges)) {
            continue;
        }
        taken[static_cast<std::size_t>(exchange.up)]   = true;
        taken[static_cast<std::size_t>(exchange.down)] = true;
        queue.push_back(exchange);
    }
    return plan;
}

void check_prior_and_decay() {
    ExpertMovementParams params;
    params.half_life_lookups = 1024.0;
    std::vector<std::uint64_t> prior(kRecords, 0);
    prior[3] = 3;
    prior[7] = 1;
    ExpertMovementPolicy policy(params, prior, kMoeExpertClasses);
    check(policy.rate(3) == 768.0 && policy.rate(7) == 256.0 && policy.rate(0) == 0.0, "prior");
    std::vector<std::int64_t> counts(kRecords, 0);
    counts[0] = 1024; // one half-life of volume in total
    policy.observe(counts, no_ram());
    check(policy.rate(3) == 384.0 && policy.rate(7) == 128.0 && policy.rate(0) == 1024.0, "decay");
    check(policy.volume() == 1024.0, "volume");
    counts.assign(kRecords, 0);
    counts[1] = 2048;
    policy.observe(counts, no_ram());
    check(policy.rate(3) == 96.0 && policy.rate(0) == 256.0 && policy.rate(1) == 2048.0,
          "two half-lives");
}

void check_fixed_point(std::mt19937& rng) {
    std::vector<std::uint64_t> prior(kRecords);
    std::vector<MoeExpertCodec> codecs(kRecords);
    for (std::int32_t code = 0; code < kRecords; ++code) {
        prior[static_cast<std::size_t>(code)] = std::uniform_int_distribution<int>(0, 50)(rng);
        codecs[static_cast<std::size_t>(code)] =
            code % 9 == 0 ? MoeExpertCodec::Nvfp4G16 : MoeExpertCodec::F3G32;
    }
    // The planner's rule: per codec, ranked by count with ties to the lower code: P then H then
    // RAM, except that the NVFP4-first bank order leaves no NVFP4 record in RAM.
    std::vector<ExpertLocation> locations(kRecords, ExpertLocation::Ram);
    for (int codec = 0; codec < 2; ++codec) {
        std::vector<std::int32_t> order;
        for (std::int32_t code = 0; code < kRecords; ++code) {
            if (static_cast<int>(codecs[static_cast<std::size_t>(code)]) == codec) {
                order.push_back(code);
            }
        }
        std::ranges::stable_sort(order, [&](std::int32_t a, std::int32_t b) {
            return prior[static_cast<std::size_t>(a)] > prior[static_cast<std::size_t>(b)];
        });
        for (std::size_t rank = 0; rank < order.size(); ++rank) {
            const std::size_t helper_end = codec == 0 ? order.size() : order.size() / 2;
            locations[static_cast<std::size_t>(order[rank])] =
                rank < order.size() / 4 ? ExpertLocation::Primary
                : rank < helper_end     ? ExpertLocation::Helper
                                        : ExpertLocation::Ram;
        }
    }
    const ExpertDirectory directory = make_directory(codecs, locations);
    const ExpertMovementPolicy policy(ExpertMovementParams{}, prior, kMoeExpertClasses);
    const ExpertMovementPlan plan = policy.plan(directory, true);
    check(plan.gen5.empty() && plan.x4.empty(), "the startup placement must be a fixed point");
}

void check_random(std::mt19937& rng, int trial) {
    ExpertMovementParams params;
    params.half_life_lookups        = 4096.0;
    params.guard_lookups            = 1000.0;
    params.margin_lookups           = static_cast<double>(trial % 3) * 4.0;
    params.hysteresis               = 1.0 + 0.125 * (trial % 4);
    params.epoch_exchanges          = trial % 5 == 0 ? 3 : 64;
    params.primary_helper_exchanges = trial % 2 == 0;
    std::vector<MoeExpertCodec> codecs(kRecords);
    std::vector<ExpertLocation> locations(kRecords);
    std::vector<std::uint64_t> prior(kRecords);
    for (std::size_t c = 0; c < static_cast<std::size_t>(kRecords); ++c) {
        codecs[c]    = std::uniform_int_distribution<int>(0, 7)(rng) == 0 ? MoeExpertCodec::Nvfp4G16
                                                                          : MoeExpertCodec::F3G32;
        locations[c] = static_cast<ExpertLocation>(std::uniform_int_distribution<int>(0, 2)(rng));
        prior[c]     = std::uniform_int_distribution<int>(0, 200)(rng);
    }
    ExpertDirectory directory = make_directory(codecs, locations);
    ExpertMovementPolicy policy(params, prior, kMoeExpertClasses);
    std::vector<std::int64_t> counts(kRecords);
    for (auto& count : counts) {
        count = std::uniform_int_distribution<int>(0, 3)(rng) == 0 ? 40 : 0;
    }
    // Per codec, flex-served and mapped RAM lookups (the F3 ratio varies by trial; NVFP4 has none).
    ExpertRamLookups ram{.flex   = std::vector<std::int64_t>(kMoeExpertClasses, 0),
                         .mapped = std::vector<std::int64_t>(kMoeExpertClasses, 0)};
    ram.flex[1]   = std::int64_t{40} * (trial % 4) * 3;
    ram.mapped[1] = trial % 6 == 5 ? 0 : 120;
    ram.mapped[0] = 90;
    policy.observe(counts, ram);
    std::array<double, 2> ram_hit{};
    for (std::size_t codec = 0; codec < 2; ++codec) {
        const double total = static_cast<double>(ram.flex[codec] + ram.mapped[codec]);
        ram_hit[codec]     = total > 0.0 ? static_cast<double>(ram.flex[codec]) / total : 0.0;
    }
    // Guard a few records, then move the volume on by less than the guard for half of them.
    std::vector<bool> excluded(kRecords, false);
    for (int i = 0; i < 40; ++i) {
        const auto code = std::uniform_int_distribution<std::int32_t>(0, kRecords - 1)(rng);
        policy.note_moved(code);
        excluded[static_cast<std::size_t>(code)] = true;
    }
    for (int i = 0; i < 30; ++i) {
        const auto code = std::uniform_int_distribution<std::int32_t>(0, kRecords - 1)(rng);
        directory.set_busy(code, true);
        excluded[static_cast<std::size_t>(code)] = true;
    }
    std::vector<double> rate(kRecords);
    for (std::int32_t code = 0; code < kRecords; ++code) {
        rate[static_cast<std::size_t>(code)] = policy.rate(code);
    }
    for (const bool gate : {true, false}) {
        const ExpertMovementPlan got = policy.plan(directory, gate);
        const ExpertMovementPlan want =
            oracle(params, rate, codecs, locations, excluded, gate, ram_hit);
        check(got.gen5 == want.gen5 && got.x4 == want.x4, "trial " + std::to_string(trial) +
                                                              (gate ? " open" : " closed") +
                                                              ": the plan differs from the oracle");
        check((gate && params.primary_helper_exchanges) ||
                  std::ranges::none_of(got.x4,
                                       [](const ExpertExchange& x) {
                                           return x.kind == ExpertExchangeKind::PrimaryHelper;
                                       }),
              "a closed or disabled P <-> H path must not plan P <-> H exchanges");
        check(got.gen5.size() + got.x4.size() > 0 || trial % 4 == 3, "a random plan is empty");
    }
}

// Identical RAM records of both codecs under identical P and H records: when a flex slot serves
// nearly all of the F3 lookups, F3 pays about the P cost for a RAM lookup, so no F3 record is
// promoted over H (the pair would lose) and the P <-> RAM gain shrinks to the small residual cost
// gap; NVFP4 keeps the mapped-read cost and plans both exchanges at the full weights.
void check_ram_cost_per_codec() {
    ExpertMovementParams params;
    params.half_life_lookups = 1024.0;
    std::vector<MoeExpertCodec> codecs(kRecords, MoeExpertCodec::F3G32);
    std::vector<ExpertLocation> locations(kRecords, ExpertLocation::Ram);
    std::vector<std::uint64_t> prior(kRecords, 0);
    // Records 0-3 are NVFP4, 4-7 F3: per codec one P, one H and two RAM records.
    for (std::size_t c = 0; c < 8; ++c) {
        codecs[c]    = c < 4 ? MoeExpertCodec::Nvfp4G16 : MoeExpertCodec::F3G32;
        locations[c] = c % 4 == 0   ? ExpertLocation::Primary
                       : c % 4 == 1 ? ExpertLocation::Helper
                                    : ExpertLocation::Ram;
    }
    const ExpertDirectory directory = make_directory(codecs, locations);
    const auto run                  = [&](std::int64_t p_count, std::int64_t h_count) {
        ExpertMovementPolicy policy(params, prior, kMoeExpertClasses);
        std::vector<std::int64_t> counts(kRecords, 0);
        counts[3] = counts[7] = 1000; // hot RAM records
        counts[2] = counts[6] = 100;  // warm RAM records
        counts[0] = counts[4] = p_count;
        counts[1] = counts[5] = h_count;
        ExpertRamLookups ram{.flex   = std::vector<std::int64_t>(kMoeExpertClasses, 0),
                             .mapped = std::vector<std::int64_t>(kMoeExpertClasses, 0)};
        ram.flex[1]   = 990;
        ram.mapped[1] = 10;
        ram.mapped[0] = 1100;
        policy.observe(counts, ram);
        return policy;
    };
    const auto of_codec = [&](const std::vector<ExpertExchange>& queue, int codec) {
        return std::ranges::count_if(queue, [&](const ExpertExchange& x) {
            return static_cast<int>(codecs[static_cast<std::size_t>(x.up)]) == codec;
        });
    };
    // Hot P and H records leave only the cold ones of the other boundary to trade.
    const ExpertMovementPolicy over_p = run(0, 100000);
    const double f3_ram               = over_p.cost_us(ExpertLocation::Ram, ExpertRecordClass{1});
    check(std::abs(f3_ram - (0.99 * 1.7 + 0.01 * 42.0)) < 1e-9 &&
              over_p.cost_us(ExpertLocation::Ram, ExpertRecordClass{0}) == 42.0 &&
              over_p.cost_us(ExpertLocation::Helper, ExpertRecordClass{1}) == 4.5,
          "per-codec costs");
    const ExpertMovementPlan to_p = over_p.plan(directory, false); // gate closed: no P <-> H
    check(of_codec(to_p.gen5, 0) == 1 && of_codec(to_p.gen5, 1) == 1 && to_p.x4.empty(),
          "P <-> RAM stays positive for both codecs");
    for (const ExpertExchange& x : to_p.gen5) {
        // `up` leaves RAM at the codec's current cost and `down` enters it at the mapped cost.
        const bool f3     = codecs[static_cast<std::size_t>(x.up)] == MoeExpertCodec::F3G32;
        const double ram  = f3 ? f3_ram : 42.0;
        const double want = over_p.rate(x.up) * (ram - 1.7) - over_p.rate(x.down) * (42.0 - 1.7);
        check(std::abs(x.gain - want) < 1e-6, "an exchange's gain prices its two ends");
    }
    // A warm P record (300 against 1000) makes the F3 swap lose: the arriving record is not
    // flex-held, so it costs 42 us per lookup while the leaving one saves only 0.4 us. NVFP4
    // still gains. The zip stops at the cost test, which the plan counts.
    const ExpertMovementPlan warm = run(300, 100000).plan(directory, false);
    check(of_codec(warm.gen5, 0) == 1 && of_codec(warm.gen5, 1) == 0 && warm.cost_stops >= 1,
          "a swap of negative modelled gain is not planned");
    const ExpertMovementPlan to_h = run(100000, 0).plan(directory, true);
    check(to_h.gen5.empty() && of_codec(to_h.x4, 0) == 1 && of_codec(to_h.x4, 1) == 0,
          "an F3 record whose RAM lookups are flex hits is not promoted over H; NVFP4 is");
}

// F and M decay with the rates: after one half-life of volume they halve before the next epoch's
// lookups are added, and an epoch without lookups keeps them.
void check_ram_ratio_decay() {
    ExpertMovementParams params;
    params.half_life_lookups = 1024.0;
    ExpertMovementPolicy policy(params, std::vector<std::uint64_t>(kRecords, 0), kMoeExpertClasses);
    std::vector<std::int64_t> counts(kRecords, 0);
    counts[0] = 1024; // one half-life of volume
    ExpertRamLookups ram{.flex   = std::vector<std::int64_t>(kMoeExpertClasses, 0),
                         .mapped = std::vector<std::int64_t>(kMoeExpertClasses, 0)};
    ram.flex[1]   = 300;
    ram.mapped[1] = 100;
    policy.observe(counts, ram);
    check(policy.ram_flex_lookups(ExpertRecordClass{1}) == 300.0 &&
              policy.ram_mapped_lookups(ExpertRecordClass{1}) == 100.0 &&
              policy.ram_flex_lookups(ExpertRecordClass{0}) == 0.0 &&
              policy.cost_us(ExpertLocation::Ram, ExpertRecordClass{0}) == 42.0,
          "first epoch");
    ram.flex[1]   = 0;
    ram.mapped[1] = 100;
    policy.observe(counts, ram);
    check(policy.ram_flex_lookups(ExpertRecordClass{1}) == 150.0 &&
              policy.ram_mapped_lookups(ExpertRecordClass{1}) == 150.0,
          "decay by half a half-life of volume");
    check(std::abs(policy.cost_us(ExpertLocation::Ram, ExpertRecordClass{1}) -
                   (0.5 * 1.7 + 0.5 * 42.0)) < 1e-12,
          "cost at h = 0.5");
    counts.assign(kRecords, 0);
    policy.observe(counts, no_ram());
    check(policy.ram_flex_lookups(ExpertRecordClass{1}) == 150.0 &&
              policy.ram_mapped_lookups(ExpertRecordClass{1}) == 150.0,
          "an epoch without lookups keeps the ratio's mass");
}

void check_validation() {
    const auto refused = [](auto mutate) {
        ExpertMovementParams params;
        mutate(params);
        try {
            params.validate();
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    check(refused([](ExpertMovementParams& p) { p.half_life_lookups = 0; }), "half-life");
    check(refused([](ExpertMovementParams& p) { p.hysteresis = 0.5; }), "hysteresis");
    check(refused([](ExpertMovementParams& p) { p.x4_in_flight = 0; }), "in flight");
    check(refused([](ExpertMovementParams& p) {
              p.half_life_lookups = std::numeric_limits<double>::infinity();
          }),
          "infinite half-life");
    check(refused([](ExpertMovementParams& p) { p.cost_us = {5, 4, 42}; }), "costs");
    ExpertMovementParams{}.validate();
}

} // namespace

int main() {
    try {
        std::mt19937 rng(17);
        check_validation();
        check_prior_and_decay();
        check_ram_cost_per_codec();
        check_ram_ratio_decay();
        for (int i = 0; i < 4; ++i) { check_fixed_point(rng); }
        for (int trial = 0; trial < 24; ++trial) { check_random(rng, trial); }
        std::cout << "expert movement policy: ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
