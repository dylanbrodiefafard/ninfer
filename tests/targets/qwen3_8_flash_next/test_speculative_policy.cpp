#include "targets/qwen3_8_flash_next/impl/runtime/speculative_policy.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>

namespace {
namespace fn          = ninfer::targets::qwen3_8_flash_next;
namespace speculation = ninfer::runtime::speculation;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

constexpr auto kPrimary = fn::SpeculativePlacement::PrimaryOnly;
constexpr auto kHelper  = fn::SpeculativePlacement::ExpertHelper;

void cases() {
    constexpr std::array primary{3, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1};
    constexpr std::array helper{5, 5, 5, 3, 3, 3, 3, 3, 3, 3, 2, 2};
    for (std::size_t batch = 1; batch <= primary.size(); ++batch) {
        const auto& policy = fn::speculative_batch_policy(kPrimary, batch);
        require(policy.k == primary[batch - 1],
                "primary-only batch-size table selected the wrong default arm");
        // K4..K7 are reachable on the primary alone as fixed arms but not by its table.
        require(policy.measured_arm_at_most(fn::kDflashMaxK) == 3,
                "an unmeasured arm entered the primary-only table");
        require(fn::speculative_batch_policy(kHelper, batch).k == helper[batch - 1],
                "helper batch-size table selected the wrong default arm");
    }
    constexpr std::int32_t kOpen = fn::kDflashMaxK;
    fn::SpeculativeRequestPolicy uncalibrated;
    bool rejected = false;
    try {
        uncalibrated.observe(fn::speculative_batch_policy(kPrimary, 1), 4, 4, 4);
    } catch (const std::logic_error&) { rejected = true; }
    require(rejected && uncalibrated.ceiling == kOpen && uncalibrated.width == 0,
            "an unmeasured arm trained the request policy");

    // Helper rows measure arms with gaps; step-down lands on the widest measured arm below the
    // failing hop. C1 measures K1, K3, K5 and K7.
    fn::SpeculativeRequestPolicy gaps;
    for (std::int32_t round = 0; round < 64; ++round) {
        gaps.observe(fn::speculative_batch_policy(kHelper, 1), 5, 5, 3);
    }
    require(gaps.ceiling == 3, "a failing fourth hop did not step down to the measured K3");
    for (std::int32_t round = 0; round < 64; ++round) {
        gaps.observe(fn::speculative_batch_policy(kHelper, 1), 3, 3, 1);
    }
    require(gaps.ceiling == 1, "a failing second hop did not step down to the measured K1");
    bool unmeasured = false;
    try {
        gaps.observe(fn::speculative_batch_policy(kHelper, 1), 2, 2, 2);
    } catch (const std::logic_error&) { unmeasured = true; }
    require(unmeasured, "an arm the helper row did not measure trained the request policy");
    // A ceiling from another row maps to this row's widest measured arm below it: C12 measures
    // K1..K3.
    require(fn::speculative_batch_policy(kHelper, 12).measured_arm_at_most(5) == 3 &&
                fn::speculative_batch_policy(kHelper, 1).measured_arm_at_most(2) == 1 &&
                fn::speculative_batch_policy(kHelper, 1).measured_arm_at_most(0) == 0,
            "a ceiling did not map to the widest measured arm below it");
    // The first-hop collapse uses the placement's own root cost: a 13/32 first hop at C8 K3
    // repays the helper's K3 round (1 + 3 x 0.406 > 2.17) but not the primary's (3.09).
    fn::SpeculativeRequestPolicy helper_first, primary_first;
    for (std::int32_t round = 0; round < 64; ++round) {
        const std::int32_t accepted = round % 32 < 13 ? 3 : 0;
        helper_first.observe(fn::speculative_batch_policy(kHelper, 8), 3, 3, accepted);
        primary_first.observe(fn::speculative_batch_policy(kPrimary, 8), 3, 3, accepted);
    }
    require(helper_first.ceiling == 1, "the helper's K3 root cost did not keep drafting at K1");
    require(primary_first.ceiling == 0, "the primary's K3 root cost did not fall back to K0");

    // An acceptance step-down holds kSpeculativeProbeRounds published rounds, then probes the
    // earlier ceiling; a probe that steps down again doubles the hold, and one that survives as
    // long as it waited restores the base hold.
    constexpr auto kBase = speculation::kSpeculativeProbeRounds;
    fn::SpeculativeRequestPolicy probe;
    probe.ceiling       = 3;
    const auto collapse = [&probe] {
        for (std::int32_t round = 0; round < 64; ++round) {
            probe.observe(fn::speculative_batch_policy(kPrimary, 8), 3, 3, 0);
            probe.advance();
        }
    };
    collapse();
    require(probe.ceiling == 0 && probe.restore == 3, "a first-hop collapse kept no probe");
    // The collapsing round's advance already counted one held round.
    for (std::uint32_t round = 2; round < kBase; ++round) { probe.advance(); }
    require(probe.ceiling == 0, "a lowered ceiling probed before its hold");
    probe.advance();
    require(probe.ceiling == 3 && probe.probing == 1 && probe.restore == 0,
            "a held ceiling did not probe its earlier ceiling");
    collapse();
    require(probe.ceiling == 0 && probe.probe_rounds == 2 * kBase,
            "a failed probe did not double the next hold");
    for (std::uint32_t round = 0; round < 2 * kBase; ++round) { probe.advance(); }
    require(probe.ceiling == 3, "the doubled hold did not end in a probe");
    for (std::uint32_t round = 0; round < 2 * kBase; ++round) {
        probe.observe(fn::speculative_batch_policy(kPrimary, 8), 3, 3, 3);
        probe.advance();
    }
    require(probe.ceiling == 3 && probe.probing == 0, "a surviving probe did not end");
    collapse();
    require(probe.probe_rounds == kBase, "a step-down after a surviving probe kept the long hold");
    fn::SpeculativeRequestPolicy healthy, poor;
    // Both requests see the same C5 rounds; the failed request cannot train the healthy one.
    for (std::int32_t round = 0; round < 63; ++round) {
        healthy.observe(fn::speculative_batch_policy(kPrimary, 5), 2, 2, 2);
        poor.observe(fn::speculative_batch_policy(kPrimary, 5), 2, 2, 0);
    }
    require(poor.ceiling == kOpen, "step-down ignored two-window hysteresis");
    poor.observe(fn::speculative_batch_policy(kPrimary, 5), 2, 2, 0);
    require(poor.ceiling == 0, "first-hop collapse did not disable losing drafting");
    require(healthy.ceiling == kOpen, "another request's rejection changed healthy policy");

    fn::SpeculativeRequestPolicy tail;
    for (std::int32_t round = 0; round < 64; ++round) {
        tail.observe(fn::speculative_batch_policy(kPrimary, 1), 3, 3, 2);
    }
    require(tail.ceiling == 2, "poor third hop did not step down to K2");
    for (std::int32_t round = 0; round < 64; ++round) {
        tail.observe(fn::speculative_batch_policy(kPrimary, 1), 2, 2, 1);
    }
    require(tail.ceiling == 1, "poor second hop did not step down to K1");

    fn::SpeculativeRequestPolicy transient;
    for (std::int32_t round = 0; round < 32; ++round) {
        transient.observe(fn::speculative_batch_policy(kPrimary, 1), 3, 3, 0);
    }
    for (std::int32_t round = 0; round < 32; ++round) {
        transient.observe(fn::speculative_batch_policy(kPrimary, 1), 3, 3, 3);
    }
    for (std::int32_t round = 0; round < 32; ++round) {
        transient.observe(fn::speculative_batch_policy(kPrimary, 1), 3, 3, 0);
    }
    require(transient.ceiling == kOpen, "separated bad windows triggered a step-down");
    for (std::int32_t round = 0; round < 32; ++round) {
        transient.observe(fn::speculative_batch_policy(kPrimary, 5), 2, 2, 0);
    }
    require(transient.ceiling == kOpen, "different proposal widths shared hysteresis");

    fn::SpeculativeRequestPolicy conditional;
    // Unreached hops are not failures: every reached second/third hop accepts.
    for (std::int32_t round = 0; round < 320; ++round) {
        conditional.observe(fn::speculative_batch_policy(kPrimary, 1), 3, 3,
                            round % 2 == 0 ? 0 : 3);
    }
    require(conditional.ceiling == kOpen,
            "conditional acceptance counted unreached hops as failures");
    fn::SpeculativeRequestPolicy bounded;
    for (std::int32_t round = 0; round < 128; ++round) {
        bounded.observe(fn::speculative_batch_policy(kPrimary, 1), 3, 1, 1);
    }
    require(bounded.ceiling == kOpen && bounded.reached[1] == 0 && bounded.reached[2] == 0,
            "unlicensed proposal hops trained the request policy");
}
} // namespace

int main() {
    try {
        cases();
        std::cout << "Flash-Next speculation policy: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
