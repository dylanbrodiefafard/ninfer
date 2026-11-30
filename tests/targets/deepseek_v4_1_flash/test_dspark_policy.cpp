#include "targets/deepseek_v4_1_flash/impl/runtime/dspark_policy.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>

namespace {

namespace ds     = ninfer::targets::deepseek_v4_1_flash;
using Acceptance = ninfer::runtime::speculation::ChainAcceptance<ds::kDsparkBlock>;
using Policy     = ds::DsparkRootCostPolicy;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

void root_cost_changes_the_arm() {
    Acceptance acceptance;
    // A first-hop match a little over half the time pays for K1 at C4 with the helper, but
    // not on the primary alone. The same evidence is judged against different costs.
    for (std::int32_t round = 0; round < 64; ++round) {
        acceptance.age();
        acceptance.observe(1, round % 5 % 2 == 0 ? 1 : 0);
    }
    Policy policy;
    policy.settle(1);
    policy.settle(0);
    const std::array rows{Policy::Row{&acceptance, 1}, Policy::Row{&acceptance, 1},
                          Policy::Row{&acceptance, 1}, Policy::Row{&acceptance, 1}};
    require(policy.select(ds::kDsparkPrimaryRootCosts[3], rows) == 0,
            "primary should fall back when drafting cannot pay for the round");
    require(policy.select(ds::kDsparkHelperRootCosts[3], rows) == 1,
            "helper should run the profitable narrower arm");
}

void mixed_batch_pays_one_rectangular_cost() {
    Acceptance good;
    Acceptance poor;
    for (std::int32_t round = 0; round < 64; ++round) {
        good.age();
        poor.age();
        good.observe(5, 5);
        poor.observe(1, 0);
    }
    Policy policy;
    policy.settle(4);
    const auto& costs = ds::kDsparkHelperRootCosts[3];
    const std::array solo{Policy::Row{&good, 4}};
    require(policy.select(costs, solo) == 4, "wide arm should pay on a high-acceptance row");
    const std::array mostly_plain{Policy::Row{&good, 4}, Policy::Row{&poor, 0},
                                  Policy::Row{&poor, 0}, Policy::Row{&poor, 0}};
    require(policy.select(costs, mostly_plain) == 0,
            "one good row cannot pay for four rows at the wider arm");
    const std::array all_room{Policy::Row{&good, 5}, Policy::Row{&good, 5}, Policy::Row{&good, 5},
                              Policy::Row{&good, 5}};
    const std::array limited{Policy::Row{&good, 5}, Policy::Row{&good, 2}, Policy::Row{&good, 2},
                             Policy::Row{&good, 2}};
    require(policy.select(costs, all_room) == 5 && policy.select(costs, limited) == 2,
            "a positive short limit must count only its usable accepted length");
}

void sustained_low_acceptance_steps_down_and_probes() {
    Acceptance acceptance;
    Policy policy;
    const auto& costs = ds::kDsparkHelperRootCosts[0];
    const std::array rows{Policy::Row{&acceptance, 5}};
    for (std::int32_t round = 0; round < 8; ++round) {
        const std::int32_t arm = policy.select(costs, rows);
        acceptance.age();
        if (arm != 0) { acceptance.observe(arm, 0); }
        policy.settle(arm);
    }
    require(policy.select(costs, rows) == 0, "zero acceptance should step down quickly to K0");
    std::int32_t probes = 0;
    for (std::int32_t round = 0; round < 65; ++round) {
        const std::int32_t arm = policy.select(costs, rows);
        acceptance.age();
        if (arm != 0) {
            require(arm == 1, "recovery should probe the cheap arm");
            acceptance.observe(arm, 0);
            ++probes;
        }
        policy.settle(arm);
    }
    require(probes == 2, "K0 must allow bounded probes rather than permanently turn off drafting");
}

void leaves_k0_when_content_recovers() {
    Acceptance acceptance;
    Policy policy;
    const auto& costs = ds::kDsparkHelperRootCosts.front();
    const std::array rows{Policy::Row{&acceptance, 5}};
    for (std::int32_t round = 0; round < 64; ++round) {
        acceptance.age();
        acceptance.observe(1, 0);
    }
    for (std::int32_t round = 0; round < 32; ++round) {
        acceptance.age();
        policy.settle(0);
    }
    require(policy.select(costs, rows) == 1, "poor history at K0 should trigger a cheap probe");
    std::int32_t consecutive_drafts = 0;
    for (std::int32_t round = 0; round < 36; ++round) {
        const std::int32_t arm = policy.select(costs, rows);
        acceptance.age();
        if (arm > 0) { acceptance.observe(arm, arm); }
        policy.settle(arm);
        consecutive_drafts = arm > 0 ? consecutive_drafts + 1 : 0;
        if (consecutive_drafts == 3) { break; }
    }
    require(consecutive_drafts == 3, "two accepting probes should outweigh aged K0 evidence");
}

void climbs_when_later_hops_accept_more() {
    Acceptance acceptance;
    Policy policy;
    const auto& costs = ds::kDsparkPrimaryRootCosts.front();
    const std::array rows{Policy::Row{&acceptance, 5}};
    constexpr std::array kPrefixPercent{72, 66, 61, 56, 52};
    require(policy.select(costs, rows) == 1, "fresh primary request starts with the cheap arm");
    std::int32_t wide_rounds = 0;
    for (std::int32_t round = 0; round < 200; ++round) {
        const std::int32_t arm = policy.select(costs, rows);
        acceptance.age();
        if (arm > 0) {
            // 72% at the first hop and about 92% conditional on reaching each later hop.
            const std::int32_t sample = (round * 37 + 63) % 100;
            const auto accepted       = std::ranges::count_if(
                kPrefixPercent, [sample](std::int32_t p) { return sample < p; });
            acceptance.observe(arm, std::min(arm, static_cast<std::int32_t>(accepted)));
        }
        policy.settle(arm);
        wide_rounds += arm >= 4 ? 1 : 0;
    }
    require(wide_rounds > 50,
            "deeper evidence should sustain wider profitable arms, not just probe");
}

} // namespace

int main() {
    try {
        root_cost_changes_the_arm();
        mixed_batch_pays_one_rectangular_cost();
        sustained_low_acceptance_steps_down_and_probes();
        leaves_k0_when_content_recovers();
        climbs_when_later_hops_accept_more();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
