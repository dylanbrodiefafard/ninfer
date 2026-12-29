// The expert cache's policy (src/targets/mistral5/impl/runtime/expert_cache_policy.h):
// hand-computed values, decay and payback; two records of nearly equal use that do not swap;
// traffic that moves and changes its width; a pool that fills in one call; staging; and a random
// walk over every call that checks the invariants against an independent model of the slots,
// including that a reclaim loses exactly the least valuable copies.

#include "targets/mistral5/impl/runtime/expert_cache_policy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <map>
#include <numbers>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ninfer::targets::mistral5;

void check(bool ok, const std::string& message) {
    if (!ok) { throw std::runtime_error(message); }
}

void check_near(double got, double want, const std::string& message) {
    check(std::abs(got - want) <= 1e-9 * std::max(1.0, std::abs(want)),
          message + ": " + std::to_string(got) + " is not " + std::to_string(want));
}

template <class Exception, class Call>
void check_throws(Call&& call, const std::string& message) {
    try {
        call();
    } catch (const Exception&) { return; }
    throw std::runtime_error(message + " did not throw");
}

std::vector<std::int32_t> extents(std::int32_t first, std::int32_t count) {
    std::vector<std::int32_t> result;
    for (std::int32_t x = first; x < first + count; ++x) { result.push_back(x); }
    return result;
}

ExpertPlacement placement(std::vector<ExpertHome> homes) {
    ExpertPlacement result;
    result.host_copy.assign(homes.size(), true);
    result.home = std::move(homes);
    return result;
}

ExpertCachePolicy make(const ExpertCacheConfig& config, std::vector<ExpertHome> homes,
                       const std::vector<double>& rates = {}) {
    return {config, placement(std::move(homes)), ExpertSavings{}, rates};
}

ExpertCacheConfig one_layer(std::int32_t experts, std::int32_t slots, std::int32_t ready) {
    return {.layers        = 1,
            .experts       = experts,
            .fixed_slots   = slots,
            .ready_slots   = ready,
            .staging_slots = 0};
}

void finish_fills(ExpertCachePolicy& cache, const CachePlan& plan) {
    for (const CacheFill& fill : plan.fills) { cache.fill_done(fill.slot); }
}

std::set<std::int32_t> residents(const ExpertCachePolicy& cache) {
    std::set<std::int32_t> held;
    for (std::int32_t slot = 0; slot < cache.slots(); ++slot) {
        if (cache.record_of(slot) >= 0) { held.insert(cache.record_of(slot)); }
    }
    return held;
}

// Opens a round of the single layer that routes `routed` and claims those records in turn.
std::vector<CacheClaim> claim(ExpertCachePolicy& cache, const std::vector<std::int32_t>& routed) {
    cache.begin_layer(0, routed);
    std::vector<CacheClaim> claims;
    for (const std::int32_t record : routed) { claims.push_back(cache.claim_demand(record)); }
    return claims;
}

// A round of the single layer: claims every routed tail record that is not resident, settles and
// completes the background copies at once.
CachePlan round(ExpertCachePolicy& cache, std::int32_t columns,
                const std::vector<std::int32_t>& routed, const std::vector<ExpertHome>& homes,
                std::int32_t max_fills = 4) {
    cache.begin_layer(0, routed);
    for (const std::int32_t e : std::set<std::int32_t>(routed.begin(), routed.end())) {
        if (homes[static_cast<std::size_t>(e)] == ExpertHome::Host && cache.slot_of(e) < 0) {
            static_cast<void>(cache.claim_demand(e));
        }
    }
    CachePlan plan = cache.settle({.columns = columns, .expert_ids = routed}, max_fills);
    finish_fills(cache, plan);
    return plan;
}

void test_published_round() {
    ExpertCacheConfig config = one_layer(4, 2, 0);
    config.extents           = 2;
    config.slots_per_extent  = 1;
    config.staging_slots     = 1;
    config.balance_layers    = true;
    const std::vector<ExpertHome> homes{ExpertHome::Primary, ExpertHome::Helper0,
                                        ExpertHome::Helper1, ExpertHome::Helper0};
    const std::vector<double> rates{0.2, 0.3, 0.4, 0.1};
    auto host      = make(config, homes, rates);
    auto published = make(config, homes, rates);
    const std::array<std::int32_t, 1> extent{0};
    const std::array<std::int32_t, 1> lent{1};
    for (auto* cache : {&host, &published}) {
        static_cast<void>(cache->reclaim(lent));
        finish_fills(*cache, cache->plan_fills(3));
    }
    const std::array<std::int32_t, 4> routes{1, 2, 1, 2};
    const std::array<float, 1> waits{30.0F};
    const RoundUse round_use{.columns = 4, .expert_ids = routes, .waits_us = waits};
    for (int i = 0; i < 8; ++i) {
        host.begin_layer(0, routes);
        published.begin_published_round();
        check_throws<std::logic_error>([&] { published.require_settled(); }, "republish");
        check_throws<std::logic_error>([&] { static_cast<void>(published.reclaim(extent)); },
                                       "reclaim of a live generation");
        check_throws<std::logic_error>([&] { static_cast<void>(published.plan_fills(3)); },
                                       "idle refill of a live generation");
        check_throws<std::logic_error>([&] { published.give_back(lent); }, "live extent return");
        check_throws<std::logic_error>([&] { published.end_staging(); }, "live staging release");
        check_throws<std::logic_error>(
            [&] {
                std::vector<std::int32_t> slots;
                static_cast<void>(published.begin_staging(1, slots));
            },
            "live staging reservation");
        const auto demand = host.settle(round_use, 3);
        published.count_round(round_use);
        const auto direct = published.settle_counted(round_use.waits_us, 3, 0);
        check(demand.fills == direct.fills && demand.dropped == direct.dropped &&
                  demand.cancelled == direct.cancelled && demand.moves.empty() &&
                  direct.moves.empty(),
              "identical policy inputs produced different fill decisions");
        finish_fills(host, demand);
        finish_fills(published, direct);
        published.require_settled();
        check(residents(host) == residents(published) &&
                  host.mirror_share(0) == published.mirror_share(0),
              "identical policy inputs changed residency or the mirror share");
    }
    check(host.reclaim(extent).dropped == published.reclaim(extent).dropped,
          "published round changed the eviction ranking");
}

void test_bands() {
    constexpr std::array<std::int32_t, 12> columns{1, 2, 3, 4, 8, 9, 16, 17, 32, 33, 48, 64};
    constexpr std::array<std::size_t, 12> bands{0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 5};
    for (std::size_t i = 0; i < columns.size(); ++i) {
        check(expert_band(columns[i]) == bands[i], "band of " + std::to_string(columns[i]));
    }
}

void test_values() {
    const std::vector<ExpertHome> homes{ExpertHome::Host, ExpertHome::Helper0, ExpertHome::Primary,
                                        ExpertHome::Helper1};
    ExpertCacheConfig config = one_layer(4, 2, 1);
    config.half_life_columns = 4.0;
    ExpertCachePolicy cache  = make(config, homes, {0.5, 0.0, 0.0, 0.0});
    // As after a long run at three columns per round.
    const double start_rounds = 4.0 / (3.0 * std::numbers::ln2);
    check_near(cache.uses(0), 1.0 - 0.125, "the starting estimate");
    check_near(cache.value_us(0), 200.0 * 0.875, "a tail record's value");
    const std::vector<std::int32_t> first{0, 1, 1, 2}, second{1, 1, 1, 1};
    static_cast<void>(cache.settle({.columns = 4, .expert_ids = first}, 0));
    static_cast<void>(cache.settle({.columns = 4, .expert_ids = second}, 0));
    // Each round of four columns halves what came before it.
    const double rounds = start_rounds / 4 + 1.0 / 2 + 1.0;
    check_near(cache.uses(0), (0.875 * start_rounds / 4 + 1.0 / 2) / rounds, "decayed uses");
    check_near(cache.uses(1), (1.0 / 2 + 1.0) / rounds, "several columns are one use");
    check_near(cache.value_us(1), 4.0 * cache.uses(1), "a mirror's value at four columns");
    check(cache.value_us(2) == 0.0, "a record at home on the primary has no value as a copy");
}

void test_payback() {
    // Three columns per round and a half-life of 96 columns are 32 rounds, so a copy of 64 us needs
    // 2 us per round. A mirror saves 2 us per use at three columns and can never repay it.
    ExpertCacheConfig config = one_layer(5, 4, 1);
    config.half_life_columns = 96.0;
    const std::vector<ExpertHome> homes{ExpertHome::Host, ExpertHome::Host, ExpertHome::Host,
                                        ExpertHome::Helper0, ExpertHome::Host};
    ExpertCachePolicy cache = make(config, homes, {0.001, 0.01, 0.02, 1.0, 0.5});
    CachePlan plan          = cache.plan_fills(4);
    check(plan.fills == std::vector<CacheFill>{{4, 3}, {2, 2}, {1, 1}} && plan.dropped.empty(),
          "the copies that repay their transfer, best first, below the ready slot");
    check(cache.slot_of(4) == -1 && cache.record_of(3) == -1, "a filling slot is not resident");
    check(cache.plan_fills(3).fills.empty(), "three copies are already in flight");
    finish_fills(cache, plan);
    check(cache.slot_of(4) == 3 && cache.record_of(3) == 4, "a finished copy is resident");
    check(claim(cache, {0})[0].slot == 0 && cache.slot_of(0) == -1, "a claim takes the ready slot");
    check_throws<std::invalid_argument>([&] { static_cast<void>(cache.claim_demand(0)); },
                                        "a second claim");
    static_cast<void>(cache.settle({.columns = 3, .expert_ids = std::array{0, 0, 0}}, 0));
    check(residents(cache).size() == 3, "settle opens the ready slot again");
    cache.begin_layer(0, std::array{3});
    check_throws<std::invalid_argument>([&] { static_cast<void>(cache.claim_demand(3)); },
                                        "a demand read of a helper's record");
}

// Free slots do not make a copy worth its transfer, and neither does a small lead over a victim.
void test_payback_with_room() {
    ExpertCacheConfig config = one_layer(4, 4, 0);
    config.half_life_columns = 96.0;
    // Of the tail records' values, 200 us times 0.003 and 0.0045 miss 2 us per round.
    const std::vector<ExpertHome> homes(4, ExpertHome::Host);
    ExpertCachePolicy cache = make(config, homes, {0.001, 0.0015, 0.004, 0.5});
    const CachePlan plan    = cache.plan_fills(4);
    check(plan.fills == std::vector<CacheFill>{{3, 3}, {2, 2}}, "only copies that repay are made");
    // One mirror comes to lead another by about 0.3 us per round: more than the deadband of one
    // use, 2 us in 46 rounds, but less than the 1 us per round that repays a copy of 32 us.
    ExpertCacheConfig single = one_layer(2, 1, 0);
    single.half_life_columns = 96.0;
    single.fill_cost_us      = 32.0;
    ExpertCachePolicy mirrors =
        make(single, {ExpertHome::Helper0, ExpertHome::Helper0}, {0.21, 0.6});
    ExpertCachePolicy cheap = [&] {
        single.fill_cost_us = 0.0;
        return make(single, {ExpertHome::Helper0, ExpertHome::Helper0}, {0.21, 0.6});
    }();
    for (ExpertCachePolicy* each : {&mirrors, &cheap}) {
        // The better record is away while the other one gets the slot.
        const CachePlan first = each->plan_fills(1);
        check(first.fills == std::vector<CacheFill>{{1, 0}}, "the better mirror is copied");
        each->fill_done(0);
        for (std::int32_t r = 0; r < 24; ++r) {
            static_cast<void>(each->settle({.columns = 3, .expert_ids = std::array{0, 0, 0}}, 0));
        }
        const double lead = each->value_us(0) - each->value_us(1);
        check(lead > 0.2 && lead < 1.0, "the case has a lead between deadband and payback");
    }
    check(mirrors.plan_fills(1).fills.empty(), "a lead that does not repay the copy is ignored");
    check(cheap.plan_fills(1).fills.size() == 1, "without a cost the deadband alone decides");
}

// One background copy after a round with a tail read, four after a quiet one.
void test_fill_limits() {
    ExpertCacheConfig config = one_layer(16, 12, 2);
    const std::vector<ExpertHome> homes(16, ExpertHome::Host);
    ExpertCachePolicy cache = make(config, homes, std::vector<double>(16, 0.5));
    check(claim(cache, {15})[0].slot >= 0, "a tail record is read");
    const std::vector<std::int32_t> ids{15};
    check(cache.settle({.columns = 1, .expert_ids = ids}, 100).fills.size() == 1,
          "one copy beside tail reads");
    check(cache.settle({.columns = 1, .expert_ids = ids}, 100).fills.size() == 3,
          "four in flight after a quiet round");
    check(cache.settle({.columns = 1, .expert_ids = ids}, 100).fills.empty(), "and no more");
}

// At equal value the tail record is copied first and dropped last, then the lower record number.
void test_ties() {
    ExpertSavings savings;
    for (auto& row : savings.us) { row.fill(4.0); }
    ExpertCacheConfig config = one_layer(4, 3, 0);
    config.fill_cost_us      = 0.0;
    config.extents           = 1;
    config.slots_per_extent  = 1;
    ExpertCachePolicy cache(
        config,
        placement({ExpertHome::Helper0, ExpertHome::Helper0, ExpertHome::Host, ExpertHome::Host}),
        savings, std::vector<double>(4, 0.5));
    const CachePlan plan = cache.plan_fills(4);
    check(plan.fills == std::vector<CacheFill>{{2, 2}, {3, 1}, {0, 0}, {1, 3}}, "order of copies");
    finish_fills(cache, plan);
    check(cache.reclaim(std::array{0}).dropped == std::vector<std::int32_t>{1}, "order of drops");
}

// A helper record without a copy in host RAM is never a mirror.
void test_sources() {
    ExpertCacheConfig config = one_layer(2, 2, 0);
    ExpertPlacement homes    = placement({ExpertHome::Helper0, ExpertHome::Helper0});
    homes.host_copy[0]       = false;
    ExpertCachePolicy cache(config, homes, ExpertSavings{}, std::vector<double>{0.9, 0.5});
    check(cache.plan_fills(4).fills == std::vector<CacheFill>{{1, 1}},
          "only record 1 has a source");
}

// Equal records take turns. Once the cache is full nothing is exchanged.
void test_no_thrashing() {
    for (const ExpertHome home : {ExpertHome::Host, ExpertHome::Helper0}) {
        ExpertCacheConfig config = one_layer(12, 8, 2);
        config.half_life_columns = 256.0;
        config.fill_cost_us      = 0.0;
        const std::vector<ExpertHome> homes(12, home);
        ExpertCachePolicy cache = make(config, homes);
        std::set<std::int32_t> settled;
        for (std::int32_t r = 0; r < 4000; ++r) {
            round(cache, 4, {r % 12, r % 12, r % 12, r % 12}, homes);
            if (r == 2000) { settled = residents(cache); }
            if (r > 2000) {
                check(residents(cache) == settled, "records of equal use replaced each other");
            }
        }
        check(settled.size() == 6, "the cache is full up to its ready slots");
    }
}

// The hot set moves and the width jumps from 12 columns to 1 and back; the cache follows.
void test_follows_traffic() {
    ExpertCacheConfig config = one_layer(32, 10, 2);
    config.half_life_columns = 512.0;
    std::vector<ExpertHome> homes(32, ExpertHome::Helper0);
    for (std::size_t e = 16; e < 32; ++e) { homes[e] = ExpertHome::Host; }
    ExpertCachePolicy cache = make(config, homes);
    const auto phase        = [&](std::int32_t columns, std::int32_t first, std::int32_t rounds) {
        std::vector<std::int32_t> routed;
        for (std::int32_t i = 0; i < 4 * columns; ++i) { routed.push_back(first + i % 4); }
        for (std::int32_t r = 0; r < rounds; ++r) { round(cache, columns, routed, homes); }
    };
    const auto hot = [&](std::int32_t first) {
        for (std::int32_t e = first; e < first + 4; ++e) {
            check(cache.slot_of(e) >= 0, "a hot record is resident");
        }
    };
    phase(12, 0, 200);
    hot(0);
    phase(12, 16, 400);
    hot(16);
    // At one column a mirror saves nothing. Once the 64 rounds that set the band have passed, none
    // is added, while tail records still arrive.
    phase(1, 20, 64);
    for (std::int32_t r = 0; r < 600; ++r) {
        for (const CacheFill& fill : round(cache, 1, {20, 21, 22, 23}, homes).fills) {
            check(homes[static_cast<std::size_t>(fill.record)] == ExpertHome::Host,
                  "a mirror was copied where it saves nothing");
        }
    }
    hot(20);
    phase(12, 4, 400);
    hot(4);
}

// The KV pool takes everything in one call and gives it back.
void test_full_pool() {
    ExpertCacheConfig config = one_layer(64, 8, 2);
    config.extents           = 8;
    config.slots_per_extent  = 5;
    std::vector<double> rates;
    for (std::int32_t e = 0; e < 64; ++e) { rates.push_back(0.9 - 0.01 * e); }
    ExpertCachePolicy cache = make(config, std::vector<ExpertHome>(64, ExpertHome::Host), rates);
    finish_fills(cache, cache.plan_fills(1000));
    check(residents(cache).size() == 46, "warm start fills all but the ready slots");
    const CachePlan plan = cache.reclaim(extents(0, 8));
    check(residents(cache) == std::set<std::int32_t>{0, 1, 2, 3, 4, 5},
          "the six most valuable records keep the fixed slots");
    check(plan.dropped.size() == 40 && plan.moves.empty(), "every other copy is dropped");
    check(cache.held_slots() == 8 && !cache.extent_held(3), "every extent is lent");
    check_throws<std::logic_error>([&] { static_cast<void>(cache.reclaim(extents(2, 1))); },
                                   "taking a lent extent");
    cache.give_back(extents(0, 8));
    check_throws<std::invalid_argument>([&] { static_cast<void>(cache.reclaim(std::array{1, 1})); },
                                        "an extent named twice");
    check(cache.held_slots() == 48, "every extent is held again");
}

void test_staging() {
    ExpertCacheConfig config = one_layer(16, 10, 2);
    config.staging_slots     = 6;
    std::vector<double> rates;
    for (std::int32_t e = 0; e < 16; ++e) { rates.push_back(0.9 - 0.01 * e); }
    ExpertCachePolicy cache = make(config, std::vector<ExpertHome>(16, ExpertHome::Host), rates);
    finish_fills(cache, cache.plan_fills(1000));
    std::vector<std::int32_t> staging;
    // The two empty slots and those of the four least valuable copies, so no copy has to move.
    std::set<std::int32_t> expected;
    for (std::int32_t slot = 0; slot < 10; ++slot) {
        const std::int32_t record = cache.record_of(slot);
        if (record < 0 || record >= 4) { expected.insert(slot); }
    }
    const CachePlan plan = cache.begin_staging(64, staging);
    check(std::set<std::int32_t>(staging.begin(), staging.end()) == expected && plan.moves.empty(),
          "staging takes the empty slots and those of the least valuable copies");
    check(staging.size() == 6, "a prefill gets at most the configured slots");
    for (const std::int32_t slot : staging) {
        check(cache.record_of(slot) == -1, "a staging slot holds no copy");
    }
    check(residents(cache) == std::set<std::int32_t>{0, 1}, "the best copies outlast staging");
    const std::vector<CacheClaim> claims = claim(cache, {9, 10, 11});
    for (const std::int32_t slot : {claims[0].slot, claims[1].slot}) {
        check(slot >= 0 && std::ranges::find(staging, slot) == staging.end(),
              "demand reads never land in a staging slot");
    }
    check(claims[2].slot == -1, "only the ready slots serve them");
    check_throws<std::logic_error>([&] { static_cast<void>(cache.plan_fills(1)); },
                                   "background copies while claims are open");
    static_cast<void>(cache.settle({.columns = 3, .expert_ids = std::array{9, 10, 11}}, 0));
    check_throws<std::logic_error>([&] { static_cast<void>(cache.begin_staging(1, staging)); },
                                   "a second prefill");
    cache.end_staging();
    check(cache.held_slots() == 10, "the staging slots are back");
}

// The pool takes an extent that holds every ready slot, so others open; an extent given back serves
// reads at once.
void test_ready_slots_in_extents() {
    ExpertCacheConfig config = one_layer(16, 4, 4);
    config.extents           = 1;
    config.slots_per_extent  = 8;
    config.half_life_columns = 4.0;
    std::vector<double> rates;
    for (std::int32_t e = 0; e < 16; ++e) { rates.push_back(0.4 - 0.01 * e); }
    const std::vector<ExpertHome> homes(16, ExpertHome::Host);
    ExpertCachePolicy cache = make(config, homes, rates);
    finish_fills(cache, cache.plan_fills(1000));
    check(cache.slot_of(0) == 3 && cache.slot_of(3) == 0 && cache.slot_of(4) == 11,
          "the best records take the fixed part and then the top of the extents");
    // The first use is charged to an arrival, so it stays from the second one on.
    round(cache, 4, {12, 13, 14, 15}, homes, 0);
    check(cache.slot_of(12) == -1, "a first use alone does not keep an arrival");
    round(cache, 4, {12, 13, 14, 15}, homes, 0);
    check(residents(cache) == std::set<std::int32_t>{0, 1, 2, 3, 12, 13, 14, 15},
          "arrivals replace the least valuable copies");
    static_cast<void>(cache.reclaim(std::array{0}));
    check(residents(cache).empty(), "the four slots left are the ready ones");
    std::vector<CacheClaim> claims = claim(cache, {4, 5, 6, 7, 8});
    check(std::ranges::all_of(claims.begin(), claims.begin() + 4,
                              [](const CacheClaim& c) { return c.slot >= 0; }),
          "a reclaim reopens the ready slots it took");
    check(claims[4].slot == -1, "and no more");
    static_cast<void>(cache.settle({.columns = 5, .expert_ids = std::array{4, 5, 6, 7, 8}}, 0));
    check(residents(cache).empty(), "every slot left is a ready one again");
    cache.give_back(std::array{0});
    claims = claim(cache, {4, 5, 6, 7, 8});
    check(claims[4].slot == 11, "a returned slot serves the next read");
}

// The pool is full and a prefill holds its staging slots: 96 of 256 fixed slots keep copies.
void test_staging_in_a_full_pool() {
    ExpertCacheConfig config{
        .layers = 1, .experts = 512, .fixed_slots = 256, .extents = 2, .slots_per_extent = 45};
    std::vector<double> rates;
    for (std::int32_t e = 0; e < 512; ++e) { rates.push_back(0.9 - 0.001 * e); }
    ExpertCachePolicy cache = make(config, std::vector<ExpertHome>(512, ExpertHome::Host), rates);
    finish_fills(cache, cache.plan_fills(1000));
    static_cast<void>(cache.reclaim(extents(0, 2)));
    check(residents(cache).size() == 224, "the fixed part keeps all but the ready slots");
    std::vector<std::int32_t> staging;
    static_cast<void>(cache.begin_staging(128, staging));
    const auto held = residents(cache);
    check(staging.size() == 128, "the prefill gets its slots");
    check(held.size() == 96 && *held.rbegin() == 95, "the 96 most valuable copies stay");
    std::vector<std::int32_t> routed(33);
    std::iota(routed.begin(), routed.end(), 200);
    const std::vector<CacheClaim> claims = claim(cache, routed);
    for (const CacheClaim& each : std::span(claims).first(32)) {
        check(each.slot >= 0 && std::ranges::find(staging, each.slot) == staging.end(),
              "32 ready slots remain beside staging");
    }
    check(claims[32].slot == -1, "and no more");
}

// A cancelled background copy leaves its record free to be read, and copied again, at once.
void test_cancelled_fill_wanted_again() {
    ExpertCacheConfig config = one_layer(4, 2, 1);
    config.extents           = 1;
    config.slots_per_extent  = 2;
    ExpertCachePolicy cache =
        make(config, std::vector<ExpertHome>(4, ExpertHome::Host), {0.9, 0.8, 0.7, 0.0});
    const CachePlan start = cache.plan_fills(3);
    check(start.fills == std::vector<CacheFill>{{0, 1}, {1, 0}, {2, 3}}, "the copies start");
    cache.fill_done(1);
    cache.fill_done(0);
    check(claim(cache, {2})[0].slot == -1, "a round reads the home while the copy is under way");
    check_throws<std::logic_error>([&] { static_cast<void>(cache.reclaim(std::array{0})); },
                                   "a reclaim within a round");
    static_cast<void>(cache.settle({.columns = 1, .expert_ids = std::array{2}}, 0));
    const CachePlan plan = cache.reclaim(std::array{0});
    check(plan.cancelled == std::vector<CacheFill>{{2, 3}}, "the pool cancels it");
    check(plan.dropped == std::vector<std::int32_t>{1}, "and a ready slot opens");
    check_throws<std::invalid_argument>([&] { cache.fill_done(3); }, "finishing a cancelled copy");
    check(claim(cache, {2})[0].slot == 0, "the next round reads it into a slot");
}

// Without an empty slot a claim replaces the least valuable copy of an earlier layer that the round
// did not use: never one of its own or a later layer, and none that is worth more.
void test_replacement_within_a_round() {
    const ExpertCacheConfig config{
        .layers = 3, .experts = 4, .fixed_slots = 5, .ready_slots = 0, .staging_slots = 0};
    // Layer 0 has records 0 to 3, layer 1 has 4 to 7 and layer 2 has 8 to 11.
    ExpertCachePolicy cache = make(config, std::vector<ExpertHome>(12, ExpertHome::Host),
                                   {0.3, 0.2, 0.5, 0.0, 0.15, 0.25, 0.4, 0.45, 0.1, 0, 0, 0});
    const std::array<std::int32_t, 9> first{0, 1, 2, 0, 0, 0, 0, 0, 0};
    cache.begin_layer(0, std::span(first).subspan(0, 3));
    for (const std::int32_t record : {0, 1, 2}) {
        check(cache.claim_demand(record).slot >= 0, "an empty slot serves a claim");
    }
    cache.begin_layer(1, std::span(first).subspan(3, 3));
    check(cache.claim_demand(4).slot >= 0, "an empty slot serves a claim");
    cache.begin_layer(2, std::span(first).subspan(6, 3));
    check(cache.claim_demand(8).slot >= 0, "an empty slot serves a claim");
    static_cast<void>(cache.settle({.columns = 3, .expert_ids = first}, 0));
    check(residents(cache) == std::set<std::int32_t>{0, 1, 2, 4, 8}, "the copies before the round");

    const std::int32_t slot = cache.slot_of(0);
    const std::array<std::int32_t, 9> second{1, 1, 1, 1, 2, 3, 3, 3, 3};
    cache.begin_layer(0, std::span(second).subspan(0, 3));
    cache.begin_layer(1, std::span(second).subspan(3, 3));
    // Copies 8 and 4 are worth less than record 5, but belong to a later and to the same layer;
    // copy 1 is used by this round. Copy 0 is worth more than record 5 and less than record 6.
    const CacheClaim refused = cache.claim_demand(5);
    check(refused.slot == -1 && refused.dropped == -1, "only an earlier, unused copy may go");
    const CacheClaim taken = cache.claim_demand(6);
    check(taken.slot == slot && taken.dropped == 0, "the least valuable of them goes");
    check(cache.slot_of(0) == -1 && cache.record_of(slot) == -1, "its slot is not readable");
    check(cache.claim_demand(7).slot == -1, "a copy worth more stays");
    static_cast<void>(cache.settle({.columns = 3, .expert_ids = second}, 0));
    check(cache.record_of(slot) == 6 && cache.stats().replaced == 1, "settle makes it resident");
}

// A pinned copy keeps its slot against claims and settle, also when it was a claim's candidate
// already, and holds up what empties slots by number.
void test_pins() {
    const ExpertCacheConfig config{
        .layers = 2, .experts = 4, .fixed_slots = 3, .ready_slots = 0, .staging_slots = 0};
    // Record 4 needs no copy, so rounds that use it alone in layer 1 leave the cache to layer 0.
    std::vector<ExpertHome> homes(8, ExpertHome::Host);
    homes[4]                = ExpertHome::Primary;
    ExpertCachePolicy cache = make(config, homes, {0.5, 0.5, 0.5, 0.0, 0.5, 0.1, 0.1, 0.1});
    finish_fills(cache, cache.plan_fills(1000));
    const std::array<std::int32_t, 6> low{0, 1, 2, 0, 0, 0};
    static_cast<void>(cache.settle({.columns = 3, .expert_ids = low}, 0));
    check(residents(cache) == std::set<std::int32_t>{0, 1, 2}, "layer 0 fills the cache");

    const std::array<std::int32_t, 6> high{3, 3, 3, 1, 2, 3};
    const auto claims = [&](std::int32_t record) { return cache.claim_demand(record).slot; };
    cache.pin(cache.slot_of(0));
    cache.pin(cache.slot_of(0));
    cache.pin(cache.slot_of(1));
    cache.pin(cache.slot_of(2));
    const auto held = residents(cache);
    for (std::int32_t step = 0; step < 400; ++step) {
        cache.begin_layer(0, std::span(high).first(3));
        cache.begin_layer(1, std::span(high).subspan(3));
        for (const std::int32_t record : {5, 6, 7}) {
            check(claims(record) == -1, "a claim took a pinned copy's slot");
        }
        const CachePlan plan = cache.settle({.columns = 3, .expert_ids = high}, 4);
        check(plan.dropped.empty() && plan.fills.empty(), "settle emptied a pinned copy's slot");
    }
    check(residents(cache) == held, "the pinned copies stay");
    std::vector<std::int32_t> staging;
    check_throws<std::logic_error>([&] { static_cast<void>(cache.begin_staging(0, staging)); },
                                   "staging while copies are pinned");
    cache.unpin_all();
    static_cast<void>(cache.begin_staging(0, staging));
    cache.end_staging();

    // The first claim makes all three copies candidates. The best of them is pinned afterwards.
    cache.begin_layer(0, std::span(high).first(3));
    cache.begin_layer(1, std::span(high).subspan(3));
    check(claims(5) >= 0 && claims(6) >= 0, "unpinned copies give way");
    const std::set<std::int32_t> last = residents(cache);
    check(last.size() == 1, "one copy of layer 0 is left");
    cache.pin(cache.slot_of(*last.begin()));
    check(claims(7) == -1 && residents(cache) == last, "a candidate pinned since stays");
    check_throws<std::invalid_argument>([&] { cache.pin(cache.slot_of(7)); },
                                        "pinning a record without a copy");
}

// Routes that last for some rounds make a record just used worth more than its long average says,
// and one that paused worth less. Routes without memory leave the long average alone.
void test_repeating_routes() {
    constexpr std::int32_t kRecords = 64, kActive = 8;
    const std::vector<ExpertHome> homes(kRecords, ExpertHome::Host);
    std::mt19937 random(7);
    const auto below = [&](std::int32_t n) {
        return static_cast<std::int32_t>(random() % static_cast<std::uint32_t>(n));
    };
    // How much more than by their long averages the records of the last round, and the others, are
    // worth, when a route ends after each round with probability 1 / `length`.
    const auto ratios = [&](std::int32_t length) {
        // The starting estimate is the true share of rounds, so only repetition is left to learn.
        ExpertCacheConfig config = one_layer(kRecords, 16, 2);
        config.start_columns     = 1.0;
        const double share       = 1.0 - std::pow(1.0 - 1.0 / kRecords, kActive);
        ExpertCachePolicy cache  = make(config, homes, std::vector<double>(kRecords, share));
        std::vector<std::int32_t> active(kActive);
        for (std::int32_t step = 0; step < 4000; ++step) {
            for (std::int32_t& record : active) {
                if (below(length) == 0) { record = below(kRecords); }
            }
            static_cast<void>(cache.settle({.columns = 1, .expert_ids = active}, 0));
        }
        std::array<double, 2> keep{}, value{};
        for (std::int32_t record = 0; record < kRecords; ++record) {
            const std::size_t group = std::ranges::find(active, record) != active.end() ? 0 : 1;
            keep[group] += cache.keep_us(record);
            value[group] += cache.value_us(record);
        }
        return std::array{keep[0] / value[0], keep[1] / value[1]};
    };
    const auto lasting = ratios(8);
    check(lasting[0] > 3.0 && lasting[1] < 0.7,
          "routes that last: " + std::to_string(lasting[0]) + ", " + std::to_string(lasting[1]));
    const auto single = ratios(1);
    check(std::abs(single[0] - 1.0) < 0.4 && std::abs(single[1] - 1.0) < 0.1,
          "routes without memory: " + std::to_string(single[0]) + ", " + std::to_string(single[1]));
}

// Records of equal use whose routes pause in turn. Each pause makes a copy unlikely to be needed
// next, but no mirror's lead ever repays another copy, so background copies die out.
void test_pauses_do_not_exchange_copies() {
    // The fit looks at the one layer every fourth round, so runs of four would always meet it at
    // the same point.
    constexpr std::int32_t kRecords = 12, kRun = 5;
    for (const std::optional<double> ratio : {std::optional<double>(), std::optional(0.1)}) {
        ExpertCacheConfig config = one_layer(kRecords, 8, 0);
        config.repeat_ratio      = ratio;
        ExpertCachePolicy cache =
            make(config, std::vector<ExpertHome>(kRecords, ExpertHome::Helper0));
        std::size_t late = 0;
        double paused    = 1.0;
        for (std::int32_t step = 0; step < 6000; ++step) {
            // Four of the twelve at a time, each for five rounds.
            std::vector<std::int32_t> routed;
            for (std::int32_t i = 0; i < 4; ++i) {
                routed.push_back((step / kRun + 3 * i) % kRecords);
            }
            const CachePlan plan = cache.settle({.columns = 4, .expert_ids = routed}, 4);
            finish_fills(cache, plan);
            if (step < 5000) { continue; }
            late += plan.fills.size();
            for (std::int32_t record = 0; record < kRecords; ++record) {
                paused = std::min(paused, cache.keep_us(record) / cache.value_us(record));
            }
        }
        check(paused < 0.95, "a pause lowers what a copy is expected to save");
        check(late == 0, std::to_string(late) + " background copies in 1000 steady rounds");
    }
}

void test_repeat_ratio() {
    ExpertCacheConfig config = one_layer(2, 2, 0);
    config.repeat_ratio      = 1.0;
    ExpertCachePolicy cache  = make(config, {ExpertHome::Host, ExpertHome::Host}, {0.5, 0.5});
    static_cast<void>(cache.settle({.columns = 3, .expert_ids = std::array{0, 0, 0}}, 0));
    // Half the long average and half the short one, which has seen one round.
    check_near(cache.keep_us(0), 200.0 * (cache.uses(0) + 1.0) / 2.0, "a used record");
    check_near(cache.keep_us(1), 200.0 * cache.uses(1) / 2.0, "an unused record");
    // Before the first round the starting estimate alone decides what a cache is filled with.
    ExpertCacheConfig start = one_layer(6, 3, 0);
    start.repeat_ratio      = 0.1;
    ExpertCachePolicy fresh =
        make(start, std::vector<ExpertHome>(6, ExpertHome::Host), {0.1, 0.5, 0.2, 0.6, 0.3, 0.4});
    check(std::isfinite(fresh.keep_us(0)), "a value before the first round");
    check(fresh.plan_fills(3).fills == std::vector<CacheFill>{{3, 2}, {1, 1}, {5, 0}},
          "a warm start takes the most valuable records");
    config.repeat_ratio = -0.1;
    check_throws<std::invalid_argument>([&] { make(config, {ExpertHome::Host, ExpertHome::Host}); },
                                        "a negative ratio");
}

// Without tail_fills_displace a tail record enters a full cache by demand only, while a mirror
// still displaces a worse copy, also when better tail records are absent.
void test_tail_fills_only_empty_slots() {
    ExpertCacheConfig config   = one_layer(4, 1, 0);
    config.fill_cost_us        = 0.0;
    config.half_life_columns   = 64.0;
    config.tail_fills_displace = false;
    const std::vector<ExpertHome> homes{ExpertHome::Helper0, ExpertHome::Host, ExpertHome::Helper0,
                                        ExpertHome::Host};
    ExpertCachePolicy cache = make(config, homes, {0.9, 0.0, 0.0, 0.0});
    finish_fills(cache, cache.plan_fills(1));
    check(residents(cache) == std::set<std::int32_t>{0}, "a mirror fills the empty slot");
    std::vector<CacheFill> fills;
    for (std::int32_t step = 0; step < 200; ++step) {
        const CachePlan plan =
            cache.settle({.columns = 4, .expert_ids = std::array{1, 2, 3, 1}}, 1);
        finish_fills(cache, plan);
        fills.insert(fills.end(), plan.fills.begin(), plan.fills.end());
    }
    check(fills == std::vector<CacheFill>{{2, 0}}, "only the other mirror displaces the first");
    ExpertCacheConfig roomy = config;
    roomy.fixed_slots       = 2;
    ExpertCachePolicy empty = make(roomy, homes, {0.0, 0.9, 0.0, 0.8});
    check(empty.plan_fills(2).fills.size() == 2, "tail records fill empty slots");
}

void test_order_of_calls() {
    const ExpertCacheConfig config{
        .layers = 2, .experts = 4, .fixed_slots = 4, .ready_slots = 1, .staging_slots = 1};
    ExpertCachePolicy cache = make(config, std::vector<ExpertHome>(8, ExpertHome::Host));
    check_throws<std::invalid_argument>([&] { static_cast<void>(cache.claim_demand(0)); },
                                        "a claim before the round's first layer");
    cache.begin_layer(0, std::array{1});
    check_throws<std::invalid_argument>([&] { static_cast<void>(cache.claim_demand(2)); },
                                        "a claim of a record that is not routed");
    check_throws<std::logic_error>([&] { cache.begin_layer(0, std::array{1}); }, "a layer twice");
    std::vector<std::int32_t> staging;
    check_throws<std::logic_error>([&] { static_cast<void>(cache.plan_fills(1)); },
                                   "background copies within a round");
    check_throws<std::logic_error>([&] { static_cast<void>(cache.begin_staging(1, staging)); },
                                   "staging within a round");
    static_cast<void>(cache.settle({.columns = 1, .expert_ids = std::array{1, 1}}, 0));
    cache.begin_layer(0, std::array{1});
}

struct Model {
    std::map<std::int32_t, std::int32_t> resident; // slot -> record
    std::map<std::int32_t, std::int32_t> filling, arriving;
    std::set<std::int32_t> lent;
    std::vector<std::int32_t> staging;

    void drop(std::int32_t record) {
        const auto held = std::ranges::find_if(
            resident, [&](const auto& entry) { return entry.second == record; });
        check(held != resident.end(), "a dropped record had no copy");
        resident.erase(held);
    }
};

void test_random_walk() {
    constexpr std::int32_t kLayers = 3, kExperts = 16, kRoutes = 2;
    std::mt19937_64 random(7);
    const auto below = [&](std::int32_t n) {
        return static_cast<std::int32_t>(random() % static_cast<std::uint64_t>(n));
    };
    std::int64_t reclaims = 0, moved = 0, lost = 0, claims = 0, mapped = 0, replaced = 0;
    for (std::int32_t run = 0; run < 60; ++run) {
        const ExpertCacheConfig config{.layers                = kLayers,
                                       .experts               = kExperts,
                                       .fixed_slots           = 7,
                                       .extents               = 4,
                                       .slots_per_extent      = 4,
                                       .ready_slots           = below(4),
                                       .staging_slots         = 3,
                                       .half_life_columns     = 40.0,
                                       .fill_cost_us          = static_cast<double>(below(3) * 8),
                                       .bank_mirrors          = below(2) == 0,
                                       .bank_fill_cost_us     = static_cast<double>(below(3) * 16),
                                       .balance_layers        = below(2) == 0,
                                       .wait_half_life_rounds = 4.0};
        ExpertPlacement homes;
        for (std::int32_t r = 0; r < kLayers * kExperts; ++r) {
            homes.home.push_back(static_cast<ExpertHome>(below(4)));
            homes.host_copy.push_back(below(3) != 0);
        }
        const auto home = [&](std::int32_t r) { return homes.home[static_cast<std::size_t>(r)]; };
        ExpertCachePolicy cache(config, homes, ExpertSavings{}, {});
        Model model;
        const auto extent_of = [&](std::int32_t slot) {
            return slot < config.fixed_slots
                       ? -1
                       : (slot - config.fixed_slots) / config.slots_per_extent;
        };
        const auto verify = [&] {
            std::set<std::int32_t> records;
            for (std::int32_t slot = 0; slot < cache.slots(); ++slot) {
                const auto held           = model.resident.find(slot);
                const std::int32_t record = held == model.resident.end() ? -1 : held->second;
                check(cache.record_of(slot) == record, "record_of differs from the model");
                if (record < 0) { continue; }
                check(cache.slot_of(record) == slot, "slot_of is not the inverse of record_of");
                check(records.insert(record).second, "a record has two copies");
                check(home(record) == ExpertHome::Host ||
                          (home(record) != ExpertHome::Primary &&
                           (config.bank_mirrors ||
                            homes.host_copy[static_cast<std::size_t>(record)])),
                      "a copy without a source");
                check(!model.lent.contains(extent_of(slot)), "a lent extent holds a copy");
                check(std::ranges::find(model.staging, slot) == model.staging.end(),
                      "a staging slot holds a copy");
            }
            for (std::int32_t r = 0; r < kLayers * kExperts; ++r) {
                check(records.contains(r) || cache.slot_of(r) == -1,
                      "a record without a copy names a slot");
            }
        };
        const auto empty = [&] {
            return cache.held_slots() -
                   static_cast<std::int32_t>(model.resident.size() + model.filling.size() +
                                             model.arriving.size());
        };
        const auto apply = [&](const CachePlan& plan) {
            for (const std::int32_t record : plan.dropped) { model.drop(record); }
            for (const CacheFill& fill : plan.cancelled) {
                check(model.filling.erase(fill.slot) == 1, "a cancelled copy was not under way");
            }
            const auto before = model.resident;
            for (const CacheMove& move : plan.moves) {
                check(before.at(move.from) == move.record && !before.contains(move.to) &&
                          !model.filling.contains(move.to),
                      "a move overwrites a copy");
                model.resident.erase(move.from);
                model.resident[move.to] = move.record;
            }
            for (const CacheFill& fill : plan.fills) {
                check(!model.resident.contains(fill.slot) && !model.filling.contains(fill.slot),
                      "a background copy overwrites another");
                model.filling[fill.slot] = fill.record;
            }
        };
        // What a call may have lost: nothing worth more than a copy it kept.
        const auto check_losses = [&](const CachePlan& plan) {
            double best_lost = 0.0;
            for (const std::int32_t r : plan.dropped) {
                best_lost = std::max(best_lost, cache.keep_us(r));
            }
            for (const auto& [slot, record] : model.resident) {
                check(best_lost <= cache.keep_us(record), "a copy worth more than a kept one went");
            }
        };
        for (std::int32_t step = 0; step < 400; ++step) {
            if (below(10) == 0) { apply(cache.plan_fills(below(6))); }
            const std::int32_t columns = 1 + below(12);
            std::vector<std::int32_t> ids;
            std::set<std::int32_t> used; // records of the round so far
            for (std::int32_t layer = 0; layer < kLayers; ++layer) {
                std::vector<std::int32_t> routed;
                for (std::int32_t i = 0; i < kRoutes * columns; ++i) {
                    routed.push_back(std::min(below(kExperts), below(kExperts)));
                    used.insert(layer * kExperts + routed.back());
                }
                ids.insert(ids.end(), routed.begin(), routed.end());
                cache.begin_layer(layer, routed);
                for (const std::int32_t e : routed) {
                    const std::int32_t r = layer * kExperts + e;
                    if (home(r) != ExpertHome::Host || cache.slot_of(r) >= 0 ||
                        std::ranges::any_of(model.arriving,
                                            [&](const auto& a) { return a.second == r; })) {
                        continue;
                    }
                    const bool ready             = empty() > 0;
                    const auto [claim, given_up] = cache.claim_demand(r);
                    if (given_up >= 0) {
                        ++replaced;
                        check(!ready && claim >= 0 && given_up / kExperts < layer &&
                                  !used.contains(given_up),
                              "a claim dropped a copy that the round may still read");
                        model.drop(given_up);
                    }
                    if (claim >= 0) {
                        ++claims;
                        check(!model.resident.contains(claim) && !model.filling.contains(claim) &&
                                  !model.arriving.contains(claim) &&
                                  !model.lent.contains(extent_of(claim)) &&
                                  std::ranges::find(model.staging, claim) == model.staging.end(),
                              "a claim took an occupied slot");
                        model.arriving[claim] = r;
                    } else {
                        ++mapped;
                        check(!ready ||
                                  std::ranges::any_of(model.filling,
                                                      [&](const auto& f) { return f.second == r; }),
                              "a claim failed beside a ready slot");
                    }
                    verify();
                }
            }
            for (auto fill = model.filling.begin(); fill != model.filling.end();) {
                if (below(3) == 0) { // still in flight
                    ++fill;
                    continue;
                }
                cache.fill_done(fill->first);
                model.resident[fill->first] = fill->second;
                fill                        = model.filling.erase(fill);
            }
            verify();
            const std::int32_t limit = below(6);
            std::array<float, kLayers> waits{};
            for (float& wait : waits) { wait = static_cast<float>(below(8)); }
            const CachePlan plan =
                cache.settle({.columns = columns, .expert_ids = ids, .waits_us = waits}, limit);
            check(plan.moves.empty() && plan.cancelled.empty(), "settle neither moves nor cancels");
            model.resident.insert(model.arriving.begin(), model.arriving.end());
            model.arriving.clear();
            apply(plan);
            check(plan.fills.empty() || static_cast<std::int32_t>(model.filling.size()) <= limit,
                  "too many copies in flight");
            verify();
            check(model.resident.empty() || empty() >= config.ready_slots,
                  "settle left too few ready slots");
            // Any set of extents that are all held or all lent.
            const bool lend = below(2) == 0;
            std::vector<std::int32_t> set;
            for (std::int32_t x = 0; x < config.extents; ++x) {
                if (below(4) == 0 && model.lent.contains(x) != lend) { set.push_back(x); }
            }
            const std::set<std::int32_t> taken_extents(set.begin(), set.end());
            if (lend) {
                const CachePlan taken = cache.reclaim(set);
                check(taken.fills.empty(), "a reclaim starts no copy");
                apply(taken);
                check_losses(taken);
                for (const CacheMove& move : taken.moves) {
                    check(taken_extents.contains(extent_of(move.from)) &&
                              !taken_extents.contains(extent_of(move.to)),
                          "a move does not lead out of the extents");
                }
                ++reclaims;
                moved += static_cast<std::int64_t>(taken.moves.size());
                lost += static_cast<std::int64_t>(taken.dropped.size());
                model.lent.insert(set.begin(), set.end());
                check(model.resident.empty() || empty() >= config.ready_slots,
                      "a reclaim left too few ready slots");
            } else {
                cache.give_back(set);
                for (const std::int32_t x : set) { model.lent.erase(x); }
            }
            verify();
            if (below(8) == 0) {
                if (!model.staging.empty()) {
                    cache.end_staging();
                    model.staging.clear();
                } else {
                    const CachePlan taken =
                        cache.begin_staging(config.staging_slots, model.staging);
                    apply(taken);
                    check_losses(taken);
                }
                verify();
            }
        }
        // The KV pool can take all that is left at once, extent by extent.
        for (std::int32_t extent = 0; extent < config.extents; ++extent) {
            if (cache.extent_held(extent)) { static_cast<void>(cache.reclaim(extents(extent, 1))); }
        }
        check(cache.held_slots() ==
                  config.fixed_slots - static_cast<std::int32_t>(model.staging.size()),
              "every extent was taken");
    }
    check(reclaims > 1000 && moved > 1000 && lost > 100 && claims > 1000 && mapped > 100 &&
              replaced > 100,
          "the walk covers moves, losses, claims, replacements and mapped reads");
}

// With bank_mirrors a helper record without a host copy gets a mirror once its use repays the
// dearer copy, and only then.
void test_bank_mirrors() {
    for (const bool bank : {false, true}) {
        ExpertCacheConfig config = one_layer(3, 2, 0);
        config.half_life_columns = 400.0; // 100 rounds of four columns
        config.fill_cost_us      = 100.0; // 1 us per round
        config.bank_fill_cost_us = 300.0; // 3 us per round
        config.start_columns     = 4.0;
        config.bank_mirrors      = bank;
        ExpertPlacement homes{
            .home      = {ExpertHome::Primary, ExpertHome::Helper0, ExpertHome::Helper0},
            .host_copy = {false, true, false}};
        // A use saves 4 us: both records are worth 2 us per round.
        const double half = 1.0 - std::pow(0.5, 0.25);
        ExpertCachePolicy cache(config, homes, ExpertSavings{},
                                std::vector<double>{0.0, half, half});
        const CachePlan first = cache.plan_fills(4);
        check(first.fills.size() == 1 && first.fills[0].record == 1,
              "2 us repay the copy from host RAM alone");
        finish_fills(cache, first);
        std::vector<CacheFill> fills;
        for (std::int32_t round = 0; round < 200 && fills.empty(); ++round) {
            fills = cache.settle({.columns = 4, .expert_ids = std::array{2, 2, 2, 2}}, 4).fills;
        }
        check(bank ? fills.size() == 1 && fills[0].record == 2 && cache.value_us(2) > 3.0
                   : fills.empty(),
              "a mirror from the bank");
    }
}

// With balance_layers the primary computes a layer's mirrors only while it waits often enough for
// the helper, and they are worth what they shorten the layer by.
void test_balance() {
    constexpr std::int32_t kSlots = 32, kShares = ExpertCachePolicy::kMirrorShares;
    ExpertCacheConfig config      = one_layer(64, kSlots, 0);
    config.fill_cost_us           = 1.0;
    config.balance_layers         = true;
    config.wait_half_life_rounds  = 8.0;
    config.worth_half_life_rounds = 8.0;
    const std::vector<ExpertHome> homes(64, ExpertHome::Helper0);
    std::vector<double> rates(64, 0.1);
    std::fill_n(rates.begin(), kSlots, 0.9);
    ExpertCachePolicy cache = make(config, homes, rates);
    finish_fills(cache, cache.plan_fills(kSlots));
    std::vector<std::int32_t> ids(kSlots);
    std::iota(ids.begin(), ids.end(), 0);
    const auto computing = [&] {
        return std::ranges::count_if(ids, [&](std::int32_t e) { return cache.mirror_computes(e); });
    };
    // Of every ten rounds the layer waits in `waits`.
    const auto rounds = [&](std::int32_t count, std::int32_t waits) {
        for (std::int32_t round = 0; round < count; ++round) {
            const std::array<float, 1> wait{round * 7 % 10 < waits ? 40.0F : 1.0F};
            static_cast<void>(cache.settle({.columns = 4, .expert_ids = ids, .waits_us = wait}, 0));
        }
    };
    check(cache.mirror_share(0) == kShares && computing() == kSlots, "every mirror computes first");
    rounds(100, 10);
    check(cache.mirror_share(0) == kShares, "a layer that waits keeps its mirrors");
    check_near(cache.value_us(0), 5.3 * cache.uses(0), "a mirror's value where every round waits");
    std::int32_t before = kShares;
    for (std::int32_t step = 0; step < 60; ++step) {
        rounds(1, 0);
        check(cache.mirror_share(0) >= before - 1, "one share at a time");
        before = cache.mirror_share(0);
    }
    check(before > 0 && before < kShares && computing() > 0 && computing() < kSlots,
          "a part of the mirrors computes");
    rounds(200, 0);
    check(cache.mirror_share(0) == 0 && computing() == 0, "no mirror where the primary is slower");
    check(cache.value_us(0) < 1e-6 && residents(cache).size() == kSlots,
          "resting mirrors are worth nothing and stay");
    rounds(20, 10);
    const std::int32_t some = cache.mirror_share(0);
    check(some > 0 && some < kShares, "mirrors compute again");
    // Near the balance, 2.0 / 7.3 of the rounds, nothing moves.
    ExpertCacheConfig slow     = config;
    slow.wait_half_life_rounds = 100.0;
    ExpertCachePolicy balanced = make(slow, homes, rates);
    std::int32_t settled       = 0;
    for (std::int32_t round = 0; round < 3000; ++round) {
        const std::array<float, 1> wait{round * 7 % 10 < 3 ? 40.0F : 1.0F};
        static_cast<void>(balanced.settle({.columns = 4, .expert_ids = ids, .waits_us = wait}, 0));
        if (round == 1000) { settled = balanced.mirror_share(0); }
        check(round < 1000 || balanced.mirror_share(0) == settled, "a share moved at the balance");
    }
    // Narrow rounds that need no mirrors leave the balance of the wide ones as it was, and for a
    // short time the worth of their copies, too.
    config.worth_half_life_rounds = 4000.0;
    ExpertCachePolicy changing    = make(config, homes, rates);
    const auto run                = [&](std::int32_t count, std::int32_t columns, float wait_us) {
        const std::array<float, 1> wait{wait_us};
        std::vector<std::int32_t> routed(static_cast<std::size_t>(columns) * kSlots);
        for (std::size_t i = 0; i < routed.size(); ++i) {
            routed[i] = static_cast<std::int32_t>(i % kSlots);
        }
        for (std::int32_t round = 0; round < count; ++round) {
            static_cast<void>(
                changing.settle({.columns = columns, .expert_ids = routed, .waits_us = wait}, 0));
        }
    };
    run(400, 20, 40.0F);
    run(400, 1, 0.0F);
    check(changing.mirror_share(0) == 0 && changing.value_us(0) > 4.0,
          "mirrors rest in narrow rounds and keep their worth");
    run(100, 20, 40.0F);
    check(changing.mirror_share(0) == kShares, "wide rounds find their balance again");
    // Unmeasured rounds and a cache without the balance leave every mirror computing.
    ExpertCachePolicy unmeasured = make(config, homes, rates);
    for (std::int32_t round = 0; round < 100; ++round) {
        static_cast<void>(unmeasured.settle({.columns = 4, .expert_ids = ids}, 0));
    }
    config.concurrent_min_width   = 40;
    config.worth_half_life_rounds = 8.0;
    ExpertCachePolicy transports  = make(config, homes, rates);
    const auto train              = [&](std::int32_t columns, float sample) {
        const std::vector<std::int32_t> routed(static_cast<std::size_t>(columns), 0);
        const std::array waits{sample};
        for (int round = 0; round < 200; ++round) {
            static_cast<void>(transports.settle(
                {.columns = columns, .expert_ids = routed, .waits_us = waits}, 0));
        }
    };
    train(40, 0.0F);
    train(16, 0.0F);
    train(36, 40.0F); // Same width band as W40, but ordered, not concurrent.
    transports.select_return_band(40);
    check(transports.mirror_share(0) == 0 && transports.value_us(0) < 1e-6,
          "ready concurrent replies retire both compute share and refill value");
    transports.select_return_band(36);
    check(transports.mirror_share(0) == kShares && transports.value_us(0) > 4.0,
          "the neighbouring serial width keeps its own wait evidence");
    transports.select_return_band(16);
    check(transports.mirror_share(0) == 0 && transports.value_us(0) < 1e-6,
          "serial widths also keep their own wait evidence when a cutover is enabled");

    config.balance_layers = false;
    check(unmeasured.mirror_share(0) == kShares &&
              make(config, homes, rates).mirror_share(0) == kShares,
          "without measurements every mirror computes");
}

// Few records are worth an idle chat's pages at one column, more at three.
void test_demand() {
    ExpertCacheConfig config = one_layer(400, 40, 0);
    config.extents           = 20;
    config.slots_per_extent  = 10;
    std::vector<ExpertHome> homes(400, ExpertHome::Helper0);
    std::fill(homes.begin(), homes.begin() + 60, ExpertHome::Host);
    ExpertCachePolicy cache = make(config, homes, std::vector<double>(400, 0.5));
    std::vector<std::int32_t> ids(400);
    std::iota(ids.begin(), ids.end(), 0);
    const auto rounds = [&](std::int32_t columns) {
        std::vector<std::int32_t> routed;
        for (std::int32_t c = 0; c < columns; ++c) {
            routed.insert(routed.end(), ids.begin(), ids.end());
        }
        for (std::int32_t r = 0; r < 600; ++r) {
            static_cast<void>(cache.settle({.columns = columns, .expert_ids = routed}, 0));
        }
    };
    rounds(1);
    check(cache.demand_extents() == 2, "at one column only the tail beyond the fixed part counts");
    rounds(3);
    check(cache.demand_extents() == 20, "at three columns mirrors count, up to the region");
    for (std::int32_t r = 0; r < 6000; ++r) {
        static_cast<void>(
            cache.settle({.columns = 48, .expert_ids = std::vector<std::int32_t>(48)}, 0));
    }
    check(cache.demand_extents() == 0, "without worthy records no extent is wanted");
}

void test_validation() {
    const std::vector<ExpertHome> homes(4, ExpertHome::Host);
    check_throws<std::invalid_argument>([&] { make(one_layer(4, 2, 3), homes); },
                                        "more ready slots than fixed ones");
    check_throws<std::invalid_argument>([&] { make(one_layer(5, 2, 1), homes); }, "a missing home");
    check_throws<std::invalid_argument>([&] { make(one_layer(4, 2, 1), homes, {2, 0, 0, 0}); },
                                        "a rate above 1");
    ExpertCachePolicy cache = make(one_layer(4, 2, 1), homes);
    check_throws<std::invalid_argument>([&] { static_cast<void>(cache.reclaim(extents(0, 1))); },
                                        "an extent of a cache without extents");
    const std::vector<std::int32_t> ids{4};
    check_throws<std::invalid_argument>(
        [&] { static_cast<void>(cache.settle({.columns = 1, .expert_ids = ids}, 0)); },
        "an expert out of range");
    check_throws<std::invalid_argument>([&] { cache.fill_done(0); }, "a copy that never started");
}

// A round that must not queue a copy reads its tail records in place; settle copies them where a
// claim would have kept them.
void test_read_in_place() {
    const std::vector<ExpertHome> homes(6, ExpertHome::Host);
    ExpertCacheConfig config = one_layer(6, 3, 1);
    config.repeat_ratio      = 0.0; // so that the long average alone decides
    ExpertCachePolicy cache  = make(config, homes, {0.5, 0.4, 0.1, 0.0, 0.0, 0.0});
    const auto read          = [&](const std::vector<std::int32_t>& routed, std::int32_t limit) {
        cache.begin_layer(0, routed);
        for (const std::int32_t record : routed) {
            if (cache.slot_of(record) < 0) { cache.read_in_place(record); }
        }
        return cache.settle({.columns = 1, .expert_ids = routed}, 0, limit);
    };
    check(read({0}, 0).fills.empty(), "no copy without leave");
    check(cache.stats().mapped_reads == 1, "the read counts as one from host RAM");
    CachePlan plan = read({0, 1, 2}, 2);
    check(plan.fills.size() == 2 && plan.fills[0].record == 0 && plan.fills[1].record == 1,
          "copies up to the limit, in the order of the reads");
    check(cache.slot_of(0) < 0, "a record is resident only once its copy is there");
    finish_fills(cache, plan);
    check(residents(cache) == std::set<std::int32_t>{0, 1}, "the copies are resident");
    check(read({3}, 4).fills.empty(), "a first use displaces nothing worth more");
    for (std::int32_t use = 0; use < 4000 && cache.slot_of(3) < 0; ++use) {
        plan = read({3}, 4);
        finish_fills(cache, plan);
    }
    check(residents(cache) == std::set<std::int32_t>{0, 3} && plan.dropped.size() == 1 &&
              plan.dropped[0] == 1,
          "a record read again and again takes the slot of the least valuable copy");
    cache.begin_layer(0, std::vector<std::int32_t>{3, 4});
    check_throws<std::invalid_argument>([&] { cache.read_in_place(3); }, "a resident record");
    check_throws<std::invalid_argument>([&] { cache.read_in_place(5); }, "an unrouted record");
}
} // namespace

int main() {
    try {
        test_bands();
        test_published_round();
        test_values();
        test_payback();
        test_payback_with_room();
        test_fill_limits();
        test_ties();
        test_sources();
        test_no_thrashing();
        test_follows_traffic();
        test_full_pool();
        test_staging();
        test_bank_mirrors();
        test_balance();
        test_demand();
        test_ready_slots_in_extents();
        test_staging_in_a_full_pool();
        test_cancelled_fill_wanted_again();
        test_replacement_within_a_round();
        test_pins();
        test_read_in_place();
        test_repeating_routes();
        test_pauses_do_not_exchange_copies();
        test_repeat_ratio();
        test_tail_fills_only_empty_slots();
        test_order_of_calls();
        test_random_walk();
        test_validation();
    } catch (const std::exception& error) {
        std::cerr << "expert cache policy: " << error.what() << '\n';
        return 1;
    }
    std::cout << "expert cache policy tests passed\n";
    return 0;
}
