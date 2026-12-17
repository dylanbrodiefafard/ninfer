#include "targets/deepseek_v4_1_flash/impl/engine/continuation_header.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/dspark_policy.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace ds = ninfer::targets::deepseek_v4_1_flash;
namespace rt = ninfer::runtime;
using ninfer::PrefixReusePath;

namespace {

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

void test_selection() {
    ds::DsparkDraftPicker picker;
    rt::AdaptiveDraftState row{.law = rt::AdaptiveDraftLaw::PLess};
    const std::array states{static_cast<const rt::AdaptiveDraftState*>(&row)};
    constexpr std::array room{5U};
    const auto selected = [&] {
        for (int i = 0; i < 10; ++i) {
            const auto choice = picker.choose(states, room, 5, 1600);
            if (choice.role == rt::AdaptiveRoundRole::Selected) { return choice.arm; }
        }
        throw std::runtime_error("no selected arm between probes");
    };
    require(selected() > 0, "pair prior should begin drafting at C1");
    constexpr rt::AdaptiveChainProbe walk{.arm = 5, .role = rt::AdaptiveRoundRole::Selected};
    for (int i = 0; i < 32; ++i) { picker.observe_row(row, walk, 5, 5, 0, 1, 1); }
    require(selected() == 0, "request-local rejections should shorten the selected arm");
    row = {.law = rt::AdaptiveDraftLaw::PLess};
    require(selected() > 0, "selected walks must not change the pool for a fresh request");
    // A slower live placement for verification must displace the pair startup estimates.
    for (int i = 0; i < 64; ++i) {
        picker.observe_time(1, 0, 1600, {.forward_seconds = 0.01});
        for (std::uint32_t arm = 1; arm <= 5; ++arm) {
            picker.observe_time(1, arm, 1600, {.forward_seconds = 0.10});
        }
    }
    require(selected() == 0, "live K0 throughput should overtake the prior at C1");
    for (int i = 0; i < 64; ++i) {
        picker.observe_time(
            1, 0, 1600, {.forward_seconds = 1.0, .sample = ds::dspark_kv_timing_sample(0, true)});
        picker.observe_time(
            1, 0, 1600, {.forward_seconds = 1.0, .sample = ds::dspark_kv_timing_sample(17, false)});
    }
    require(selected() == 0, "neither busy KV DMA nor a parked SSD scatter may train timing");

    std::array<const rt::AdaptiveDraftState*, ds::kMaxLanes> wide{};
    wide.fill(&row);
    std::array<std::uint32_t, ds::kMaxLanes> limits{};
    limits.back() = 2;
    require(picker.choose(wide, limits, 5, 1600).arm <= 2,
            "a compact C16 batch exceeded its widest funded row");
    require(picker.choose(wide, limits, 1, 1600).arm <= 1, "configured ceiling was exceeded");
    limits.back() = 0;
    require(picker.choose(wide, limits, 5, 1600).arm == 0, "root-only rows drafted");
    require(ds::dspark_draft_limit(3, 6) == 2 && ds::dspark_draft_limit(6, 3) == 2 &&
                ds::dspark_draft_limit(9, 9) == 5 && ds::dspark_draft_limit(1, 6) == 0,
            "row's funded extent must leave room for its root");
}

void test_selection_prices_speculative_settlement() {
    ds::DsparkDraftPicker forward_only;
    ds::DsparkDraftPicker settled;
    rt::AdaptiveDraftState row{.law = rt::AdaptiveDraftLaw::PLess};
    const std::array<const rt::AdaptiveDraftState*, 4> rows{&row, &row, &row, &row};
    constexpr std::array limits{1U, 1U, 1U, 1U};
    for (auto* picker : {&forward_only, &settled}) {
        picker->observe_time(4, 0, 1600, {.forward_seconds = 0.010});
    }
    forward_only.observe_time(4, 1, 1600, {.forward_seconds = 0.014});
    settled.observe_time(4, 1, 1600, {.forward_seconds = 0.014, .settlement_seconds = 0.008});
    const auto selected = [&](ds::DsparkDraftPicker& picker) {
        for (int i = 0; i < 10; ++i) {
            const auto choice = picker.choose(rows, limits, 1, 1600);
            if (choice.role == rt::AdaptiveRoundRole::Selected) { return choice.arm; }
        }
        throw std::runtime_error("no selected arm between probes");
    };
    require(selected(forward_only) == 1 && selected(settled) == 0,
            "settling the verified state must be charged before choosing by throughput");
}

void test_selection_ignores_unsupported_context_slope() {
    ds::DsparkDraftPicker picker;
    picker.observe_time(4, 0, 2000, {.forward_seconds = 0.012363});
    picker.observe_time(4, 0, 2002, {.forward_seconds = 0.012291});
    picker.observe_time(4, 1, 1200, {.forward_seconds = 0.030});
    const rt::AdaptiveDraftState row{.law = rt::AdaptiveDraftLaw::Sampled};
    const std::array<const rt::AdaptiveDraftState*, 4> rows{&row, &row, &row, &row};
    constexpr std::array limits{1U, 1U, 1U, 1U};
    for (int i = 0; i < 10; ++i) {
        const auto choice = picker.choose(rows, limits, 1, 2000);
        if (choice.role != rt::AdaptiveRoundRole::Selected) { continue; }
        // Even accepting every draft, K1 takes more than two K0 rounds to publish two tokens.
        require(choice.arm == 0, "two nearby K0 samples must not price K1 at 1.2 ms");
        return;
    }
    throw std::runtime_error("no selected arm between probes");
}

void test_probes_respect_measured_plain_decode_bound() {
    ds::DsparkDraftPicker picker;
    const rt::AdaptiveDraftState row{.law = rt::AdaptiveDraftLaw::Sampled};
    std::array<const rt::AdaptiveDraftState*, ds::kMaxLanes> rows{};
    rows.fill(&row);
    std::array<std::uint32_t, ds::kMaxLanes> limits{};
    limits.fill(1U);
    const auto observe = [&](std::uint32_t k, double seconds) {
        picker.observe_time(ds::kMaxLanes, k, 2000, {.forward_seconds = seconds});
    };
    for (int i = 0; i < 8; ++i) {
        observe(0, 0.0195);
        observe(1, 0.043);
    }
    int pool_probes = 0;
    for (int i = 0; i < 4096; ++i) {
        const auto choice = picker.choose(rows, limits, 1, 2000);
        if (choice.role == rt::AdaptiveRoundRole::PoolProbe) {
            require(choice.arm == 1, "the uniform hazard probe must still draft");
            ++pool_probes;
        } else {
            require(choice.arm == 0 && choice.role == rt::AdaptiveRoundRole::Selected,
                    "K1 cannot win at these measured costs even with perfect acceptance");
        }
    }
    require(pool_probes > 0, "suppressing redundant timing probes must not suppress calibration");

    // When the stale measurement expires, keep the timing probe that can detect a faster K1.
    for (int i = 0; i < 2048; ++i) { observe(0, 0.0195); }
    for (int i = 0; i < 4096; ++i) {
        if (picker.choose(rows, limits, 1, 2000).role == rt::AdaptiveRoundRole::TimingProbe) {
            return;
        }
    }
    throw std::runtime_error("an expired K1 measurement suppressed timing rediscovery");
}

void test_probes_with_disjoint_timing_ranges() {
    const rt::AdaptiveDraftState row{.law = rt::AdaptiveDraftLaw::Sampled};
    const std::array<const rt::AdaptiveDraftState*, 4> rows{&row, &row, &row, &row};
    constexpr std::array limits{1U, 1U, 1U, 1U};
    ds::DsparkDraftPicker trained;
    for (int i = 0; i < 4; ++i) {
        trained.observe_time(4, 0, 2000, {.forward_seconds = 0.019});
        trained.observe_time(4, 0, 2400, {.forward_seconds = 0.020});
        trained.observe_time(4, 1, 1200, {.forward_seconds = 0.042});
        trained.observe_time(4, 1, 1600, {.forward_seconds = 0.043});
    }
    // Either cell can be out of range. Its clamped estimate still selects K0 but must
    // not prove K1 uncompetitive at the queried length.
    for (const auto length_tokens : {1400U, 2200U}) {
        auto picker           = trained;
        bool saw_timing_probe = false;
        for (int i = 0; i < 4096 && !saw_timing_probe; ++i) {
            const auto choice = picker.choose(rows, limits, 1, length_tokens);
            if (choice.role == rt::AdaptiveRoundRole::Selected) {
                require(choice.arm == 0, "the clamped timing estimates should still select K0");
            } else if (choice.role == rt::AdaptiveRoundRole::TimingProbe) {
                require(choice.arm == 1, "timing rediscovery must probe K1 from K0");
                saw_timing_probe = true;
            }
        }
        require(saw_timing_probe, "an out-of-range timing estimate suppressed the K1 probe");
    }
}

void test_observation_and_resume() {
    ds::DsparkDraftPicker picker;
    rt::AdaptiveDraftState row{.law = rt::AdaptiveDraftLaw::PLess};
    constexpr rt::AdaptiveChainProbe probe{.arm = 5, .role = rt::AdaptiveRoundRole::PoolProbe};
    picker.observe_row(row, probe, 4, 2, 1, 2, 2); // Mask clamp.
    picker.observe_row(row, probe, 4, 4, 3, 4, 2); // Partial publication.
    picker.observe_row(row, probe, 4, 4, 3, 4, 0); // Cancelled.
    require(row.observed == 0 && row.hazard_exposure[0] == 0,
            "clamped or unpublished walk contributed evidence");
    picker.observe_row(row, probe, 2, 2, 1, 2, 2); // Unclamped ragged walk in a K5 round.
    require(row.hazard_exposure[0] == 1 && row.hazard_failures[0] == 0 &&
                row.hazard_exposure[1] == 1 && row.hazard_failures[1] == 1 &&
                row.hazard_exposure[2] == 0,
            "causal evidence should count only reached hops in the actual extent, at rho=1");
    picker.observe_row(row, {.arm = 0, .role = rt::AdaptiveRoundRole::Selected}, 0, 0, 0, 1, 1);
    require(row.hazard_exposure[1] == rt::kAdaptiveDiscount, "K0 did not age the request");

    // Encode the CPU portion of the opaque tier image, independently of the GPU rings/pages.
    std::array<std::byte, ds::kContinuationHeaderBytes> bytes{};
    constexpr std::array<std::int32_t, 3> history{84, 250, 47};
    ds::encode_continuation_header(bytes, 2310, history, row);
    std::array<std::byte, ds::kContinuationHeaderBytes> expected{};
    const auto store = [&]<class T>(std::size_t offset, const T& value) {
        std::memcpy(expected.data() + offset, &value, sizeof(T));
    };
    store(0, std::uint32_t{0x49435344}); // DSCI.
    store(4, std::uint32_t{2});
    store(8, std::int64_t{2310});
    store(16, std::uint32_t{3});
    store(20, history);
    store(32, std::uint32_t{1});      // P-less.
    store(40, rt::kAdaptiveDiscount); // Hop 1 failure, after the K0 round.
    store(56, rt::kAdaptiveDiscount); // Hop 0 exposure.
    store(60, rt::kAdaptiveDiscount); // Hop 1 exposure.
    require(bytes == expected, "unexpected serialized DeepSeek continuation header");
    const auto restored = ds::decode_continuation_header(bytes, 2310);
    require(restored.position == 2310 && std::ranges::equal(restored.history, history) &&
                restored.draft.law == row.law && restored.draft.observed == 0 &&
                std::ranges::equal(restored.draft.hazard_exposure, row.hazard_exposure) &&
                std::ranges::equal(restored.draft.hazard_failures, row.hazard_failures),
            "tier continuation did not round-trip exactly the frontier's reusable evidence");
    const auto append =
        ds::dspark_turn_prior(restored.draft, row.law, PrefixReusePath::AppendAtFrontier);
    require(append.hazard_exposure[1] == 0.25F * row.hazard_exposure[1] && append.observed == 0,
            "same-law append did not inherit a quarter of the frontier evidence");
    require(
        ds::dspark_turn_prior(restored.draft, rt::AdaptiveDraftLaw::Greedy,
                              PrefixReusePath::AppendAtFrontier)
                    .hazard_exposure[1] == 0 &&
            ds::dspark_turn_prior(restored.draft, row.law, PrefixReusePath::RestoreTurnCheckpoint)
                    .hazard_exposure[1] == 0,
        "different-law or checkpoint reuse inherited frontier evidence");
    ds::encode_continuation_header(bytes, 2310, history, {});
    require(ds::decode_continuation_header(bytes, 2310).draft.hazard_exposure[1] == 0,
            "a shared/system or turn checkpoint image retained private evidence");
}

} // namespace

int main() {
    try {
        test_selection();
        test_selection_prices_speculative_settlement();
        test_selection_ignores_unsupported_context_slope();
        test_probes_respect_measured_plain_decode_bound();
        test_probes_with_disjoint_timing_ranges();
        test_observation_and_resume();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::cout << "DSpark online selection and continuation checks passed\n";
    return 0;
}
