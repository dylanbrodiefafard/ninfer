#pragma once

#include "targets/deepseek_v4_1_flash/impl/config.h"

#include "runtime/generation/adaptive_draft.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::targets::deepseek_v4_1_flash {

// Absolute round times (milliseconds), C1–C16 by K0–K5: equal-weight code and prose
// means from the 1017 static pair sweep on 2026-12-14 (1,600-token prefixes, 32 rounds per
// arm). These are shared startup priors, not a dispatch table. Live observations from the
// running checkpoint and placement update the estimates.
inline constexpr std::array<std::array<double, kDsparkBlock + 1>, kMaxLanes> kDsparkRoundMs{{
    {{7.74613, 10.32523, 11.58659, 12.46073, 13.53237, 14.28638}},
    {{9.59117, 13.32175, 15.26700, 17.29526, 19.49206, 21.12482}},
    {{10.96275, 15.61714, 19.05532, 21.82799, 24.01302, 27.43988}},
    {{12.32721, 18.20120, 22.41093, 25.46482, 29.36607, 33.16572}},
    {{13.76915, 21.03771, 25.07657, 30.01656, 34.68298, 37.69882}},
    {{14.56329, 22.71567, 28.46419, 33.43970, 37.54938, 41.06255}},
    {{15.85389, 29.09038, 35.12245, 40.98771, 45.25945, 49.75260}},
    {{17.10251, 30.89018, 38.32723, 43.57776, 48.03947, 55.09234}},
    {{18.76436, 34.63489, 41.55771, 46.72734, 54.60162, 63.25396}},
    {{19.71735, 36.48610, 43.52741, 49.62119, 61.38842, 67.47432}},
    {{21.09434, 39.24512, 45.98669, 55.15927, 64.83772, 71.37737}},
    {{21.88698, 40.73560, 47.61951, 57.21633, 68.06624, 74.08697}},
    {{22.65476, 42.72378, 49.76143, 63.48074, 71.27967, 80.18853}},
    {{23.72522, 44.16982, 52.30354, 65.66040, 73.58416, 82.69428}},
    {{24.43846, 46.14465, 56.89891, 68.88128, 78.50646, 88.50712}},
    {{25.32879, 47.72634, 58.54322, 71.44743, 81.77472, 91.46204}},
}};

// A round verifies one rectangle of width arm+1. A row uses only the hops funded by both
// its output limit and reserved KV; the root also needs one token of each.
[[nodiscard]] constexpr std::uint32_t dspark_draft_limit(std::uint32_t budget,
                                                         std::int64_t reserved_room) {
    return static_cast<std::uint32_t>(std::clamp<std::int64_t>(
        std::min<std::int64_t>(budget, reserved_room) - 1, 0, kDsparkBlock));
}

[[nodiscard]] inline runtime::AdaptiveDraftState
dspark_turn_prior(const runtime::AdaptiveDraftState& previous, runtime::AdaptiveDraftLaw law,
                  PrefixReusePath path) noexcept {
    if (path == PrefixReusePath::AppendAtFrontier) {
        return runtime::adaptive_turn_prior(previous, law);
    }
    return {.law = law};
}

// An SSD restore can still scatter pages after its staged DMA transfers have drained.
[[nodiscard]] constexpr runtime::AdaptiveTimingSample
dspark_kv_timing_sample(std::uint64_t disk_restore_ticket, bool copy_stream_busy) noexcept {
    return disk_restore_ticket != 0 || copy_stream_busy
               ? runtime::AdaptiveTimingSample::KvCopyOverlap
               : runtime::AdaptiveTimingSample::Clean;
}

// A round whose Engram gathers took longer than this measures the disk, not its draft arm. In
// production no gather of 477,618 rounds exceeded 25 ms.
inline constexpr std::chrono::milliseconds kDsparkStalledGather{100};

// One Program transaction, not the intervening executor publication decision. Plain decode
// settles inside its forward call; DSpark settles in a separate call after publication.
struct DsparkRoundTiming {
    double forward_seconds    = 0.0;
    double settlement_seconds = 0.0;
    double draft_seconds      = 0.0;
    // Graphs captured, and shapes evicted and built again after an eviction (GraphActivity).
    std::uint64_t graph_preparations     = 0;
    std::uint64_t graph_evictions        = 0;
    std::uint64_t graph_recaptures       = 0;
    runtime::AdaptiveTimingSample sample = runtime::AdaptiveTimingSample::Clean;

    [[nodiscard]] double settled_seconds() const noexcept {
        return forward_seconds + settlement_seconds;
    }
};

// Engine-local timing and pooled hazards. The caller supplies the compact membership after
// failed rows have been removed, and retains the chosen arm and role until publication.
class DsparkDraftPicker {
public:
    DsparkDraftPicker() {
        for (std::size_t row = 0; row < kDsparkRoundMs.size(); ++row) {
            auto& table       = time_.by_batch.at(row);
            table.context_fit = runtime::AdaptiveContextFit::Bounded;
            for (const auto arm : kArms) {
                runtime::adaptive_seed_time(table, arm, kDsparkRoundMs.at(row).at(arm) * 1e-3);
            }
        }
        // Pool the same sweep's p-less 1.5 hazards over reached hops, both panels and all arms.
        // Transfer a weaker prior to the unmeasured laws; all live evidence is law-specific.
        constexpr std::array<float, kDsparkBlock> failures{10212, 4721, 2377, 1273, 526};
        constexpr std::array<float, kDsparkBlock> reached{43520, 26683, 16516, 9380, 4038};
        for (std::uint32_t law = 0; law < runtime::kAdaptiveDraftLaws; ++law) {
            const float weight =
                law == static_cast<std::uint32_t>(runtime::AdaptiveDraftLaw::PLess) ? 64.0F : 32.0F;
            for (std::size_t hop = 0; hop < failures.size(); ++hop) {
                hops_.pooled_trials[law][hop]   = weight;
                hops_.pooled_failures[law][hop] = weight * failures.at(hop) / reached.at(hop);
            }
        }
    }

    // `states` and `limits` describe the same nonempty batch. The configured ceiling is 1–5.
    // Probe decisions are independent of request evidence for the pooled role, including at K0.
    [[nodiscard]] runtime::AdaptiveChainProbe
    choose(std::span<const runtime::AdaptiveDraftState* const> states,
           std::span<const std::uint32_t> limits, std::uint32_t ceiling,
           std::uint32_t length_tokens) {
        const auto cap  = std::min(ceiling, *std::max_element(limits.begin(), limits.end()));
        const auto arms = std::span(kArms).first(cap + 1U);
        const runtime::AdaptiveDraftConfig config{.captured_ks   = arms,
                                                  .round_time    = &time_,
                                                  .length_tokens = length_tokens,
                                                  .hop_rates     = &hops_};
        const auto arm =
            runtime::adaptive_select_k(config, states, limits, cap, runtime::kAdaptiveNoArm);
        if (cap != 0) {
            if (const auto probe = runtime::adaptive_probe_chain(hops_, arms, cap, arm)) {
                // Skip only if current-context timings rule out beating K0 even at perfect
                // acceptance. Uniform hazard probes must not use this filter.
                if (probe->role != runtime::AdaptiveRoundRole::TimingProbe || arm != 0 ||
                    !cannot_beat_plain(*probe, limits, length_tokens)) {
                    return *probe;
                }
            }
        }
        return {.arm = arm, .role = runtime::AdaptiveRoundRole::Selected};
    }

    void observe_time(std::uint32_t rows, std::uint32_t arm, std::uint32_t length_tokens,
                      const DsparkRoundTiming& timing) {
        runtime::adaptive_observe_round_time(time_, rows, arm,
                                             static_cast<float>(timing.settled_seconds()),
                                             length_tokens, timing.sample);
    }

    // Observe only fully published, unclamped walks. Budget-limited rows still predict with
    // their actual extent, but do not train the pool unless they ran the whole uniform probe.
    void observe_row(runtime::AdaptiveDraftState& state, runtime::AdaptiveChainProbe choice,
                     std::uint32_t planned_extent, std::uint32_t actual_extent,
                     std::uint32_t accepted, std::uint32_t licensed, std::uint32_t published) {
        if (published == 0 || published != licensed || actual_extent != planned_extent) { return; }
        runtime::adaptive_record_round(state, accepted, actual_extent, choice.arm, &hops_,
                                       choice.role);
    }

private:
    [[nodiscard]] bool cannot_beat_plain(runtime::AdaptiveChainProbe probe,
                                         std::span<const std::uint32_t> limits,
                                         std::uint32_t length_tokens) const {
        const auto rows = static_cast<std::uint32_t>(limits.size());
        const auto plain =
            runtime::adaptive_measured_time_at_context(time_, rows, 0, length_tokens);
        if (!plain) { return false; }
        const auto challenger =
            runtime::adaptive_measured_time_at_context(time_, rows, probe.arm, length_tokens);
        if (!challenger) { return false; }
        std::uint32_t max_tokens = rows;
        for (const auto limit : limits) { max_tokens += std::min(limit, probe.arm); }
        return static_cast<double>(max_tokens) * *plain <= static_cast<double>(rows) * *challenger;
    }

    static constexpr std::array<std::uint32_t, kDsparkBlock + 1> kArms{0, 1, 2, 3, 4, 5};
    runtime::AdaptiveHopRates hops_{.chain = runtime::AdaptiveChainHazards::Causal};
    runtime::AdaptiveRoundTimeModel time_;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
