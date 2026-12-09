#include "targets/qwen4/impl/runtime/confidence_gate.h"

#include <array>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace {
namespace qwen4 = ninfer::targets::qwen4;
namespace rt    = ninfer::runtime;

void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}

void policy() {
    constexpr float cutoff = 0.85F;
    check(qwen4::confidence_extent({}, cutoff) == 0, "no draft room");
    check(qwen4::confidence_extent(std::array{0.2F}, cutoff) == 1, "keep sunk first hop");
    check(qwen4::confidence_extent(std::array{0.2F, cutoff, 1.0F}, cutoff) == 3,
          "keep an equal or confident hop");
    check(qwen4::confidence_extent(std::array{1.0F, 0.8F, 1.0F}, cutoff) == 1 &&
              qwen4::confidence_extent(std::array{1.0F, 0.8F, 0.2F}, cutoff) == 1,
          "the first weak hop stops the walk regardless of suffix (no lookahead)");
    check(qwen4::confidence_extent(std::array{1.0F, std::numeric_limits<float>::quiet_NaN()},
                                   cutoff) == 1,
          "nonfinite confidence stops the walk");
}

void accounting() {
    rt::AdaptiveDraftState state;
    rt::AdaptiveHopRates rates;
    constexpr unsigned draft_k  = 4;
    constexpr unsigned verify_k = 2;
    const auto law              = static_cast<unsigned>(state.law);
    qwen4::record_verified_draft_round(state, rates, 2, verify_k, draft_k, true,
                                       rt::AdaptiveRoundRole::Selected);
    check(state.hazard_exposure[0] > 0.0F && state.hazard_exposure[1] > 0.0F &&
              state.hazard_exposure[2] == 0.0F && state.hazard_failures[1] == 0.0F &&
              state.rounds_hist[draft_k] == 1 && rates.trials[law][verify_k][0] == 0.0F,
          "gated success is not a rejection or a trial of the narrower drafter");
    qwen4::record_verified_draft_round(state, rates, 1, verify_k, draft_k, false,
                                       rt::AdaptiveRoundRole::Selected);
    check(state.observed == 1, "clipped publication censored the walk");
    qwen4::record_verified_draft_round(state, rates, 1, verify_k, draft_k, true,
                                       rt::AdaptiveRoundRole::Selected);
    check(state.hazard_failures[1] == 1.0F && state.hazard_exposure[2] == 0.0F,
          "count a verified rejection, not its suffix");
    qwen4::record_verified_draft_round(state, rates, 1, draft_k, draft_k, true,
                                       rt::AdaptiveRoundRole::TimingProbe);
    check(rates.trials[law][draft_k][1] == 0.0F, "timing probes do not train the pool");
    qwen4::record_verified_draft_round(state, rates, 1, draft_k, draft_k, true,
                                       rt::AdaptiveRoundRole::PoolProbe);
    check(rates.trials[law][draft_k][1] == 1.0F && rates.failures[law][draft_k][1] == 1.0F &&
              rates.trials[law][draft_k][2] == 0.0F,
          "uncensored exploration still contributes per-arm evidence");
}
} // namespace

int main() {
    policy();
    accounting();
}
