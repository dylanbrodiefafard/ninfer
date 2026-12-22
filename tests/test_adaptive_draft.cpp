#include "runtime/generation/adaptive_draft.h"

#include "ninfer/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <utility>
#include <iostream>
#include <span>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

namespace rt = ninfer::runtime;

int failures = 0;

void expect(bool condition, std::string_view message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

void expect_near(float got, float want, float tol, std::string_view message) {
    const float err = got > want ? got - want : want - got;
    expect(err <= tol, message);
}

void plant_r(rt::AdaptiveDraftState& state, std::uint32_t live_k, std::initializer_list<float> rs,
             std::uint32_t n = 256) {
    rt::seed_adaptive_draft_state(state, live_k, rt::AdaptiveDraftLaw::Greedy);
    state.observed    = n;
    state.rounds_at_k = 32;
    std::uint32_t i   = 0;
    for (float r : rs) {
        if (i >= rt::kAdaptiveMaxHops) { break; }
        const float nn = static_cast<float>(n);
        state.alpha[i] = r * nn + 1.0f;
        state.beta[i]  = (1.0f - r) * nn + 1.0f;
        state.r_seen |= static_cast<std::uint16_t>(1U << i);
        ++i;
    }
}

// Plants a Measured cell: two equal rounds of arm k at `rows` rows.
void plant_t(rt::AdaptiveRoundTimeModel& model, std::uint32_t k, float seconds,
             std::uint32_t L = 512, std::uint32_t rows = 1) {
    rt::adaptive_observe_round_time(model, rows, k, seconds, L);
    rt::adaptive_observe_round_time(model, rows, k, seconds, L);
}

float t_hat(const rt::AdaptiveRoundTimeModel& model, std::uint32_t k, std::uint32_t L = 512,
            std::uint32_t rows = 1) {
    return rt::adaptive_round_time(model, rows, k, L).seconds;
}

rt::AdaptiveTimeSource source_of(const rt::AdaptiveRoundTimeModel& model, std::uint32_t k,
                                 std::uint32_t rows = 1) {
    return rt::adaptive_round_time(model, rows, k, 512).source;
}

rt::AdaptiveDraftConfig cfg_of(std::span<const std::uint32_t> ks,
                               const rt::AdaptiveRoundTimeModel& t, std::uint32_t L = 512,
                               float sw = 0.0f) {
    rt::AdaptiveDraftConfig cfg;
    cfg.captured_ks    = ks;
    cfg.round_time     = &t;
    cfg.length_tokens  = L;
    cfg.switch_seconds = sw;
    return cfg;
}

std::uint32_t pick(const rt::AdaptiveDraftConfig& cfg, const rt::AdaptiveDraftState& state,
                   std::uint32_t cap = 5, std::uint32_t live = rt::kAdaptiveNoArm) {
    const rt::AdaptiveDraftState* ptr = &state;
    const std::uint32_t row[]         = {cap};
    return rt::adaptive_select_k(cfg, std::span<const rt::AdaptiveDraftState* const>(&ptr, 1),
                                 std::span<const std::uint32_t>(row, 1), cap,
                                 live != rt::kAdaptiveNoArm ? live : state.live_k);
}

void test_y_is_one_plus_product_of_r() {
    rt::AdaptiveDraftState state;
    plant_r(state, 4, {0.80f, 0.625f, 0.60f});
    const float q0 = 0.80f;
    const float q1 = 0.80f * 0.625f;
    const float q2 = q1 * 0.60f;
    expect_near(rt::detail::expected_tokens(state, 3), 1.0f + q0 + q1 + q2, 0.02f,
                "Y(3) = 1 + r0 + r0 r1 + r0 r1 r2");
}

void test_r_updates_only_when_prefix_reached() {
    rt::AdaptiveDraftState state;
    rt::seed_adaptive_draft_state(state, rt::kAdaptiveNoArm, rt::AdaptiveDraftLaw::Greedy);
    rt::adaptive_observe_hops(state, 2, 5);
    expect((state.r_seen & 0x07U) == 0x07U, "accepted=2 drafted=5 observes r0,r1,r2");
    expect((state.r_seen & 0x18U) == 0, "r3 and r4 are not updated when the prefix died at 2");
    const float d = rt::kAdaptiveDiscount;
    const float p = rt::kAdaptiveBetaPrior;
    expect_near(rt::detail::r_mean(state, 0), (d * p + 1.0f) / (2.0f * d * p + 1.0f), 1e-5f,
                "accepted>0 is a success for r0");
    expect_near(rt::detail::r_mean(state, 1), (d * p + 1.0f) / (2.0f * d * p + 1.0f), 1e-5f,
                "accepted>1 is a success for r1");
    expect_near(rt::detail::r_mean(state, 2), (d * p) / (2.0f * d * p + 1.0f), 1e-5f,
                "accepted=2 is a failure for r2, not for later r_i");

    rt::AdaptiveDraftState deep;
    rt::seed_adaptive_draft_state(deep, rt::kAdaptiveNoArm, rt::AdaptiveDraftLaw::Greedy);
    rt::adaptive_observe_hops(deep, 7, 7);
    expect(deep.r_seen == 0x7FU, "a fully accepted k=7 round observes r0..r6");
    expect(rt::detail::r_mean(deep, 6) > 0.5f, "accepted=7 is a success for r6");
}

void test_pcur_zero_skips_update() {
    rt::AdaptiveDraftState state;
    rt::seed_adaptive_draft_state(state, 4, rt::AdaptiveDraftLaw::Greedy);
    const auto before        = state;
    const std::uint32_t ks[] = {3, 4, 5};
    rt::AdaptiveRoundTimeModel t;
    auto cfg = cfg_of(ks, t);
    expect(rt::adaptive_draft_next(cfg, state, 0, 0, 5, 4, false) == 4, "pcur==0 keeps live_k");
    expect(state.observed == before.observed && state.r_seen == 0, "pcur==0 skips hop update");
}

void test_t_ols_shared_slope() {
    rt::AdaptiveRoundTimeModel st;
    plant_t(st, 4, 0.020f, 0);
    rt::adaptive_observe_round_time(st, 1, 4, 0.030f, 1000);
    expect_near(t_hat(st, 4, 500), 0.025f, 1e-5f, "T(4,L) interpolates two observation lengths");
    plant_t(st, 5, 0.040f, 0);
    const float t5 = t_hat(st, 5, 1000);
    expect(t5 > 0.040f, "unobserved L for k=5 uses the shared slope from k=4");
    expect_near(t5 - 0.040f, 0.010f, 2e-3f, "shared c ≈ 0.010 / 1000 tokens");
}

void test_cold_start_runs_smallest_k() {
    rt::AdaptiveDraftState state;
    rt::seed_adaptive_draft_state(state, rt::kAdaptiveNoArm, rt::AdaptiveDraftLaw::Greedy);
    rt::AdaptiveRoundTimeModel t;
    const std::uint32_t ks[] = {3, 4, 5};
    auto cfg                 = cfg_of(ks, t);
    expect(pick(cfg, state) == 3, "a cold engine runs the smallest drafting chain arm first");
}

void test_measured_expensive_k5_is_dominated() {
    rt::AdaptiveDraftState state;
    plant_r(state, 4, {0.778f, 0.717f, 0.695f, 0.727f});
    rt::AdaptiveRoundTimeModel t;
    plant_t(t, 3, 0.05586f);
    plant_t(t, 4, 0.04931f);
    plant_t(t, 5, 0.07270f);
    const std::uint32_t ks[] = {3, 4, 5};
    auto cfg                 = cfg_of(ks, t);
    expect(pick(cfg, state, 5, 4) == 4, "AIME C=4 T(5) cannot be paid by q4 <= q3");
}

// k=5 has no cell: the line through k=3 and k=4 predicts it, and the model's error band leaves it
// competitive, so it runs once; its measurement then replaces the prediction.
void test_modelled_competitive_arm_is_tried_then_dropped() {
    rt::AdaptiveDraftState state;
    plant_r(state, 4, {0.778f, 0.717f, 0.695f, 0.727f});
    rt::AdaptiveRoundTimeModel t;
    plant_t(t, 3, 0.05586f);
    plant_t(t, 4, 0.04931f);
    const std::uint32_t ks[] = {3, 4, 5};
    auto cfg                 = cfg_of(ks, t);
    expect(source_of(t, 5) == rt::AdaptiveTimeSource::Modelled, "k=5 is predicted, not unknown");
    expect(pick(cfg, state, 5, 4) == 5, "a modelled arm the band cannot exclude runs once");
    plant_t(t, 5, 0.07270f);
    expect(pick(cfg, state, 5, 5) == 4, "after T(5) is measured the arm is dominated");
}

// A modelled arm whose optimistic rate is below the best arm's is never run for timing: k=5 adds
// no expected token over k=3 here and the line predicts it slower.
void test_modelled_dominated_arm_is_not_run() {
    rt::AdaptiveDraftState state;
    plant_r(state, 4, {0.80f, 0.70f, 0.60f, 0.0f});
    rt::AdaptiveRoundTimeModel t;
    plant_t(t, 3, 0.020f);
    plant_t(t, 4, 0.024f);
    const std::uint32_t ks[] = {3, 4, 5};
    auto cfg                 = cfg_of(ks, t);
    expect(pick(cfg, state, 5, 4) == 3, "a dominated modelled arm is not run");
}

// With one chain cell and no other batch size, nothing models the other chain arms: the largest
// runs next, bracketing the line, and the arm between is then modelled.
void test_bootstrap_brackets_the_chain_arms() {
    rt::AdaptiveDraftState state;
    plant_r(state, 3, {0.90f, 0.90f, 0.90f});
    rt::AdaptiveRoundTimeModel t;
    plant_t(t, 3, 0.020f);
    const std::uint32_t ks[] = {3, 4, 5};
    auto cfg                 = cfg_of(ks, t);
    expect(source_of(t, 4) == rt::AdaptiveTimeSource::Unknown, "one cell models nothing");
    expect(pick(cfg, state, 5, 3) == 5, "the largest chain arm runs after the smallest");
    plant_t(t, 5, 0.060f);
    expect(source_of(t, 4) == rt::AdaptiveTimeSource::Modelled, "the bracket models k=4");
    expect(pick(cfg, state, 5, 5) == 3, "after expensive T(5) the shortest arm wins");
}

// Round time that is not smooth in k (A16-era C=6: k=1/2 rounds cost more than k=3..5; A8 C=4:
// k=4 is cheapest). In a closed loop the error band widens, every competitive arm is measured
// within a bounded number of rounds, and the choice settles on the true argmax.
void test_non_smooth_round_time_settles_on_true_argmax() {
    const std::uint32_t ks[] = {1, 2, 3, 4, 5};
    const float truth[]      = {0.0f, 0.036f, 0.041f, 0.022f, 0.020f, 0.027f};
    rt::AdaptiveDraftState state;
    plant_r(state, 5, {0.61f, 0.40f, 0.40f, 0.40f, 0.40f});
    const rt::AdaptiveDraftState* rows[] = {&state};
    const std::uint32_t caps[]           = {5};
    std::uint32_t best                   = 0;
    float best_rate                      = -1.0f;
    for (const std::uint32_t k : ks) {
        const float rate = rt::detail::row_sum_e(rows, caps, k, nullptr) / truth[k];
        if (rate > best_rate) {
            best_rate = rate;
            best      = k;
        }
    }
    rt::AdaptiveRoundTimeModel t;
    rt::AdaptiveBatchKState batch;
    std::uint32_t arm = 0;
    for (int round = 0; round < 64; ++round) {
        arm = rt::adaptive_batch_next(batch, rows, caps, ks, &t, 512, nullptr, 0.0f);
        rt::adaptive_observe_round_time(t, 1, arm, truth[arm], 512);
    }
    expect(arm == best && !batch.measuring, "a non-smooth table settles on the measured argmax");
    for (const std::uint32_t k : ks) {
        const float rate = rt::detail::row_sum_e(rows, caps, k, nullptr) / truth[k];
        if (rate >= 0.9f * best_rate) {
            expect(source_of(t, k) == rt::AdaptiveTimeSource::Measured,
                   "every arm within 10% of the best is measured");
        }
    }
}

// MTP keeps the truncated sum: unseen hops add nothing, so a request without hops takes the
// cheapest measured round.
void test_mtp_unseen_hop_stops_expected_tokens() {
    rt::AdaptiveDraftState planted;
    plant_r(planted, 3, {0.80f, 0.625f, 0.60f});
    expect_near(rt::detail::expected_tokens(planted, 5), rt::detail::expected_tokens(planted, 3),
                1e-5f, "MTP: unseen r3,r4 do not add tokens");
    rt::AdaptiveDraftState state;
    rt::seed_adaptive_draft_state(state, rt::kAdaptiveNoArm, rt::AdaptiveDraftLaw::Greedy);
    rt::AdaptiveRoundTimeModel t;
    plant_t(t, 3, 0.056f);
    plant_t(t, 4, 0.049f);
    plant_t(t, 5, 0.055f);
    const std::uint32_t ks[] = {3, 4, 5};
    auto cfg                 = cfg_of(ks, t);
    expect(pick(cfg, state) == 4, "MTP: no hop data takes the smallest measured T");
}

void test_ties_keep_smaller_k() {
    rt::AdaptiveDraftState state;
    plant_r(state, 5, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
    rt::AdaptiveRoundTimeModel t;
    plant_t(t, 3, 0.020f);
    plant_t(t, 4, 0.020f);
    plant_t(t, 5, 0.020f);
    const std::uint32_t ks[] = {3, 4, 5};
    auto cfg                 = cfg_of(ks, t);
    expect(pick(cfg, state, 5, 3) == 3, "equal scores keep the smaller k");
}

void test_switch_cost_holds_live_k() {
    rt::AdaptiveDraftState state;
    plant_r(state, 4, {0.50f, 0.50f, 0.50f, 0.50f});
    rt::AdaptiveRoundTimeModel t;
    plant_t(t, 3, 0.0190f);
    plant_t(t, 4, 0.0197f);
    plant_t(t, 5, 0.0400f);
    const std::uint32_t ks[] = {3, 4, 5};
    auto cfg                 = cfg_of(ks, t, 512, 0.0f);
    expect(pick(cfg, state, 5, 4) == 3, "without switch cost k=3 wins a ~0.7 ms T gap");
    cfg.switch_seconds = 0.001f;
    expect(pick(cfg, state, 5, 4) == 4, "1 ms switch cost holds k=4 across that gap");
}

void test_stationary_late_hop_does_not_force_k5() {
    rt::AdaptiveDraftState state;
    rt::seed_adaptive_draft_state(state, 4, rt::AdaptiveDraftLaw::Greedy);
    rt::AdaptiveRoundTimeModel t;
    plant_t(t, 3, 0.022f);
    plant_t(t, 4, 0.020f);
    plant_t(t, 5, 0.040f);
    const std::uint32_t ks[] = {3, 4, 5};
    auto cfg                 = cfg_of(ks, t);
    cfg.switch_seconds       = 0.0f;
    for (int i = 0; i < 80; ++i) { (void)rt::adaptive_draft_next(cfg, state, 3, 4, 5, 4, false); }
    expect(state.live_k == 4, "stationary hop-3 failures do not inject k=5");
    expect((state.r_seen & 0x10U) == 0, "k=4 rounds never observe r4");
}

void test_batch_sum_e_over_t() {
    const std::uint32_t captured[] = {3, 4, 5};
    rt::AdaptiveRoundTimeModel t;
    plant_t(t, 3, 0.83f, 512, 2);
    plant_t(t, 4, 0.93f, 512, 2);
    plant_t(t, 5, 1.20f, 512, 2);
    rt::AdaptiveDraftState hot;
    rt::AdaptiveDraftState cold;
    plant_r(hot, 4, {0.90f, 0.94f, 0.88f, 0.88f});
    plant_r(cold, 3, {0.40f, 0.35f, 0.36f});
    const rt::AdaptiveDraftState* mid[] = {&hot, &cold};
    const std::uint32_t rows[]          = {5, 5};
    const std::uint32_t picked = rt::adaptive_select_batch_k(mid, rows, captured, &t, 512,
                                                             rt::kAdaptiveNoArm, nullptr, 0.0f);
    float best_s               = -1.0f;
    std::uint32_t want         = 3;
    for (std::uint32_t k : {3U, 4U, 5U}) {
        const float e  = rt::detail::expected_tokens(hot, k) + rt::detail::expected_tokens(cold, k);
        const float tk = t_hat(t, k, 512, 2);
        const float sc = e / tk;
        if (sc > best_s) {
            best_s = sc;
            want   = k;
        }
    }
    expect(picked == want, "C=2 picks argmax Σ_r E[Y_r(k)] / T(k,L)");
}

void test_batch_row_budget_clips_expected_tokens() {
    const std::uint32_t captured[] = {3, 4, 5};
    rt::AdaptiveRoundTimeModel t;
    plant_t(t, 3, 0.95f, 512, 2);
    plant_t(t, 4, 0.93f, 512, 2);
    plant_t(t, 5, 1.00f, 512, 2);
    rt::AdaptiveDraftState hot;
    plant_r(hot, 5, {0.90f, 0.94f, 0.88f, 0.88f, 0.76f});
    const rt::AdaptiveDraftState* mid[] = {&hot, &hot};
    const std::uint32_t rows[]          = {5, 3};
    const std::uint32_t picked = rt::adaptive_select_batch_k(mid, rows, captured, &t, 512,
                                                             rt::kAdaptiveNoArm, nullptr, 0.0f);
    float best_s               = -1.0f;
    std::uint32_t want         = 3;
    for (std::uint32_t k : {3U, 4U, 5U}) {
        const float e  = rt::detail::expected_tokens(hot, std::min(k, 5U)) +
                         rt::detail::expected_tokens(hot, std::min(k, 3U));
        const float sc = e / t_hat(t, k, 512, 2);
        if (sc > best_s) {
            best_s = sc;
            want   = k;
        }
    }
    expect(picked == want, "C=2 scores E[Y_r | min(k, budget_r)] / T");
}

void test_batch_next_writes_executed_k() {
    const std::uint32_t captured[] = {3, 4, 5};
    rt::AdaptiveRoundTimeModel t;
    plant_t(t, 3, 0.056f, 512, 2);
    plant_t(t, 4, 0.049f, 512, 2);
    plant_t(t, 5, 0.073f, 512, 2);
    rt::AdaptiveDraftState a;
    rt::AdaptiveDraftState b;
    plant_r(a, 3, {0.778f, 0.717f, 0.695f, 0.727f});
    plant_r(b, 5, {0.778f, 0.717f, 0.695f, 0.727f});
    const rt::AdaptiveDraftState* mid[] = {&a, &b};
    const std::uint32_t rows[]          = {5, 5};
    rt::AdaptiveBatchKState batch;
    const std::uint32_t k =
        rt::adaptive_batch_next(batch, mid, rows, captured, &t, 512, nullptr, 0.0f);
    expect(k == 4 && batch.live_k == 4, "batch live_k is the executed argmax, not a per-row pick");
    rt::AdaptiveDraftState* mut[] = {&a, &b};
    rt::adaptive_assign_live_k(mut, batch);
    expect(a.live_k == 4 && b.live_k == 4, "C>=2 writes the same executed k onto every row");
}

void test_budget_clamp() {
    rt::AdaptiveDraftState state;
    plant_r(state, 5, {0.9f, 0.8f, 0.7f, 0.6f, 0.5f});
    rt::AdaptiveRoundTimeModel t;
    plant_t(t, 3, 0.02f);
    plant_t(t, 4, 0.02f);
    plant_t(t, 5, 0.02f);
    const std::uint32_t ks[] = {3, 4, 5};
    auto cfg                 = cfg_of(ks, t);
    expect(rt::adaptive_draft_next(cfg, state, 5, 5, 3, 5, false) == 3,
           "budget_extent=3 clamps to captured k<=3");
}

void test_t_survives_request_seed() {
    rt::AdaptiveRoundTimeModel st;
    plant_t(st, 4, 0.015f);
    rt::AdaptiveDraftState state;
    rt::seed_adaptive_draft_state(state, rt::kAdaptiveNoArm, rt::AdaptiveDraftLaw::Greedy);
    expect(source_of(st, 4) == rt::AdaptiveTimeSource::Measured && state.r_seen == 0,
           "T is server-global; hop posterior is per-request");
}

// DFlash hop model. Exploration rows are recorded directly so the arithmetic stays explicit.
void explore_rows(rt::AdaptiveHopRates& rates, rt::AdaptiveDraftLaw law, std::uint32_t k,
                  std::uint32_t accepted, int rows) {
    rt::AdaptiveDraftState scratch;
    rt::seed_adaptive_draft_state(scratch, k, law);
    for (int r = 0; r < rows; ++r) {
        rt::adaptive_record_round(scratch, accepted, k, k, &rates, true);
    }
}

float sum_of_products(std::initializer_list<float> rates) {
    float e = 1.0f, run = 1.0f;
    for (float r : rates) {
        run *= r;
        e += run;
    }
    return e;
}

void test_hop_cold_table_is_k_independent() {
    rt::AdaptiveHopRates rates;
    rt::AdaptiveDraftState state;
    rt::seed_adaptive_draft_state(state, rt::kAdaptiveNoArm, rt::AdaptiveDraftLaw::PLess);
    for (std::uint32_t k = 3; k <= 7; ++k) {
        expect_near(rt::adaptive_hop_hazard(rates, rt::AdaptiveDraftLaw::PLess, k, 0), 0.35f, 1e-6f,
                    "a cold table starts every block length at the pooled prior");
    }
    expect_near(rt::detail::hop_expected_tokens(state, rates, 3, 3),
                sum_of_products({0.65f, 0.65f, 0.65f}), 1e-5f,
                "a cold request scores the prior hazard with no unseen optimism");
}

void test_hop_exploration_rows_alone_update_the_table() {
    rt::AdaptiveHopRates rates;
    rt::AdaptiveDraftState state;
    rt::seed_adaptive_draft_state(state, 5, rt::AdaptiveDraftLaw::Greedy);
    rt::adaptive_record_round(state, 2, 5, 5, &rates, false);
    expect(rates.trials[0][5][0] == 0.0f, "an ordinary round leaves the global table");
    rt::adaptive_record_round(state, 2, 3, 5, &rates, true);
    expect(rates.trials[0][5][0] == 0.0f, "a budget-clipped exploration row does not count");
    rt::adaptive_record_round(state, 2, 5, 5, &rates, true);
    expect(rates.trials[0][5][0] == 1.0f && rates.trials[0][5][2] == 1.0f &&
               rates.trials[0][5][3] == 0.0f && rates.failures[0][5][2] == 1.0f &&
               rates.failures[0][5][1] == 0.0f,
           "a full exploration row counts trials up to the failing hop");
    expect(state.rounds_at_k == 1, "exploration rounds do not count toward the incumbent k");
    // Exact hierarchy after that single row.
    const float w        = rt::kAdaptivePooledHazardTrials;
    const float p0       = (0.0f + w * 0.35f) / (1.0f + w);
    const float p2       = (1.0f + w * 0.35f) / (1.0f + w);
    const float pr[]     = {p0, p0, p2, 0.35f, 0.35f};
    const float expected = pr[0] + pr[1] + pr[2];
    const float a        = rt::kAdaptiveBlockRatioPrior;
    const float b        = rt::kAdaptiveCellPriorTrials;
    const float rho      = (1.0f + a) / (expected + a);
    expect_near(rt::adaptive_block_ratio(rates, rt::AdaptiveDraftLaw::Greedy, 5), rho, 1e-6f,
                "rho_k = (failures + a) / (sum trials * P_i + a)");
    expect_near(rt::adaptive_hop_hazard(rates, rt::AdaptiveDraftLaw::Greedy, 5, 2),
                (1.0f + b * rho * p2) / (1.0f + b), 1e-6f,
                "H = (failures + b rho P) / (trials + b)");
}

void test_hop_block_ratio_shares_strength_across_hops() {
    // k=5 rows fail at hop 0 twice as often as k=4 rows: the ratio separates the two block
    // lengths at every hop, including hops neither has much data on.
    rt::AdaptiveHopRates rates;
    for (int r = 0; r < 1000; ++r) {
        explore_rows(rates, rt::AdaptiveDraftLaw::Greedy, 4, r % 5 == 0 ? 0U : 4U, 1);
        explore_rows(rates, rt::AdaptiveDraftLaw::Greedy, 5, r % 5 < 2 ? 0U : 5U, 1);
    }
    const float r4 = rt::adaptive_block_ratio(rates, rt::AdaptiveDraftLaw::Greedy, 4);
    const float r5 = rt::adaptive_block_ratio(rates, rt::AdaptiveDraftLaw::Greedy, 5);
    expect(r5 > 1.2f * r4, "the worse block length gets the larger hazard ratio");
    expect(rt::adaptive_hop_hazard(rates, rt::AdaptiveDraftLaw::Greedy, 5, 3) >
               rt::adaptive_hop_hazard(rates, rt::AdaptiveDraftLaw::Greedy, 4, 3),
           "the ratio carries to hops with little direct data");
    expect_near(rt::adaptive_block_ratio(rates, rt::AdaptiveDraftLaw::Greedy, 7), 1.0f, 1e-6f,
                "an untried block length keeps ratio 1");
    expect_near(rt::adaptive_block_ratio(rates, rt::AdaptiveDraftLaw::PLess, 5), 1.0f, 1e-6f,
                "draft laws are learned separately");
    expect_near(rt::adaptive_block_ratio(rates, rt::AdaptiveDraftLaw::Sampled, 5), 1.0f, 1e-6f,
                "temperature-sampled drafts do not share the greedy table");
}

void test_hop_picker_prefers_better_shorter_block() {
    const std::uint32_t captured[] = {4, 5};
    rt::AdaptiveRoundTimeModel t;
    plant_t(t, 4, 0.010f);
    plant_t(t, 5, 0.010f);
    rt::AdaptiveHopRates rates;
    rt::AdaptiveDraftState state;
    rt::seed_adaptive_draft_state(state, 4, rt::AdaptiveDraftLaw::Greedy);
    auto cfg      = cfg_of(captured, t);
    cfg.hop_rates = &rates;
    expect(pick(cfg, state, 5, 4) == 5, "k-independent hazards at equal T prefer the longer block");
    for (int r = 0; r < 400; ++r) {
        explore_rows(rates, rt::AdaptiveDraftLaw::Greedy, 4, r % 4 == 0 ? 1U : 4U, 1);
        explore_rows(rates, rt::AdaptiveDraftLaw::Greedy, 5, r % 4 < 3 ? 0U : 5U, 1);
    }
    expect(pick(cfg, state, 5, 4) == 4, "learned block hazards keep k=4 when k=5 accepts less");
}

void test_hop_content_factor_normalizes_by_block_hazard() {
    rt::AdaptiveHopRates rates;
    rt::AdaptiveDraftState state;
    rt::seed_adaptive_draft_state(state, 7, rt::AdaptiveDraftLaw::Greedy);
    rt::adaptive_record_round(state, 7, 7, 7, &rates, false);
    const float c0 = 1.0f / 1.35f;
    const float r0 = 1.0f - c0 * 0.35f;
    const float p1 = 1.0f + 0.5f * (c0 - 1.0f);
    const float c1 = p1 / 1.35f;
    const float r1 = 1.0f - c1 * 0.35f;
    expect_near(rt::detail::hop_expected_tokens(state, rates, 5, 2), 1.0f + r0 + r0 * r1, 1e-5f,
                "accepted trials lower the content factor on the hazard");
}

void test_hop_batch_row_uses_block_length() {
    rt::AdaptiveHopRates rates;
    for (int r = 0; r < 200; ++r) { explore_rows(rates, rt::AdaptiveDraftLaw::Greedy, 5, 0, 1); }
    rt::AdaptiveDraftState state;
    rt::seed_adaptive_draft_state(state, 5, rt::AdaptiveDraftLaw::Greedy);
    const rt::AdaptiveDraftState* rows[] = {&state, &state};
    const std::uint32_t caps[]           = {5, 3};
    const float e                        = rt::detail::row_sum_e(rows, caps, 5, &rates);
    expect_near(e,
                rt::detail::hop_expected_tokens(state, rates, 5, 5) +
                    rt::detail::hop_expected_tokens(state, rates, 5, 3),
                1e-5f, "a capped row in a k=5 batch uses the k=5 block hazards over its extent");
    expect(rt::detail::hop_expected_tokens(state, rates, 5, 3) <
               rt::detail::hop_expected_tokens(state, rates, 3, 3),
           "block length, not extent, selects the hazards");
}

void test_hop_decay_relaxes_unreached_hops() {
    rt::AdaptiveHopRates rates;
    rt::AdaptiveDraftState state;
    rt::seed_adaptive_draft_state(state, 7, rt::AdaptiveDraftLaw::Greedy);
    for (int round = 0; round < 8; ++round) {
        rt::adaptive_record_round(state, 5, 7, 7, &rates, false);
    }
    expect(state.hazard_failures[5] > 4.0f, "hop 5 failed every k=7 round");
    for (int round = 0; round < 200; ++round) {
        rt::adaptive_record_round(state, 0, 3, 3, &rates, false);
    }
    expect(state.hazard_failures[5] < 0.01f && state.hazard_exposure[5] < 0.01f,
           "a hop the picker stops reaching decays back to its prior");
}

void test_hop_easy_content_does_not_saturate_unseen_hops() {
    rt::AdaptiveHopRates rates;
    rt::AdaptiveDraftState state;
    rt::seed_adaptive_draft_state(state, 5, rt::AdaptiveDraftLaw::Greedy);
    for (int round = 0; round < 64; ++round) {
        rt::adaptive_record_round(state, 5, 5, 5, &rates, false);
    }
    const float e3 = rt::detail::hop_expected_tokens(state, rates, 7, 3);
    const float e4 = rt::detail::hop_expected_tokens(state, rates, 7, 4);
    const float e5 = rt::detail::hop_expected_tokens(state, rates, 7, 5);
    const float e6 = rt::detail::hop_expected_tokens(state, rates, 7, 6);
    const float r4 = (e5 - e4) / (e4 - e3);
    const float r5 = (e6 - e5) / (e5 - e4);
    expect(r4 > 0.9f && r4 <= rt::kAdaptiveMaxHopRate + 1e-6f,
           "a seen easy hop approaches the cap");
    expect(r5 < r4 && r5 > 0.6f, "the unseen hop inherits half of the easiness, not the cap");
}

void test_hop_model_warm_server_new_request_is_not_locked_short() {
    rt::AdaptiveRoundTimeModel t;
    plant_t(t, 3, 0.0150f);
    plant_t(t, 4, 0.0155f);
    plant_t(t, 5, 0.0160f);
    const std::uint32_t ks[] = {3, 4, 5};
    rt::AdaptiveHopRates rates;
    auto cfg      = cfg_of(ks, t, 512, 0.0f);
    cfg.hop_rates = &rates;
    rt::AdaptiveDraftState state;
    rt::seed_adaptive_draft_state(state, rt::kAdaptiveNoArm, rt::AdaptiveDraftLaw::Greedy);
    state.live_k = pick(cfg, state);
    expect(state.live_k == 5, "fresh request on measured near-flat T starts at the longest k");
    for (int round = 0; round < 64; ++round) {
        (void)rt::adaptive_draft_next(cfg, state, 2, state.live_k, 5, state.live_k, false);
    }
    expect(state.live_k == 3, "a prefix that dies at hop 2 settles on k=3");
    for (int round = 0; round < 64; ++round) {
        (void)rt::adaptive_draft_next(cfg, state, state.live_k, state.live_k, 5, state.live_k,
                                      false);
    }
    expect(state.live_k == 5, "once every drafted hop accepts, the deeper hops pull k back up");
}

// One greedy row with an unconstrained budget at length 512, the planted T length. Returns 0 for an
// ordinary round; the arm sets of these cases have no K0 arm.
std::uint32_t explore_one_row(rt::AdaptiveHopRates& rates, std::span<const std::uint32_t> ks,
                              const rt::AdaptiveRoundTimeModel& t, std::uint32_t cap_k) {
    const rt::AdaptiveDraftLaw laws[] = {rt::AdaptiveDraftLaw::Greedy};
    const std::uint32_t caps[]        = {cap_k};
    return rt::adaptive_explore_k(rates, ks, t, cap_k, laws, caps, 512).value_or(0);
}

void test_exploration_trigger_is_uniform_and_capped() {
    rt::AdaptiveRoundTimeModel t;
    for (std::uint32_t k = 3; k <= 7; ++k) { plant_t(t, k, 0.015f); }
    const std::uint32_t ks[] = {3, 4, 5, 6, 7};
    rt::AdaptiveHopRates rates;
    std::array<std::uint32_t, 8> hits{};
    std::uint32_t total = 0;
    for (int i = 0; i < 64000; ++i) {
        const std::uint32_t k = explore_one_row(rates, ks, t, 5);
        if (k != 0) {
            expect(k >= 3 && k <= 5, "exploration stays within the cap");
            ++hits[k];
            ++total;
        }
    }
    expect(total > 1500 && total < 2500, "one round in 32 explores");
    expect(hits[3] > 500 && hits[4] > 500 && hits[5] > 500, "explored k is uniform over the cap");
    rt::AdaptiveHopRates replay;
    rt::AdaptiveHopRates again;
    bool same = true;
    for (int i = 0; i < 1000; ++i) {
        same = same && explore_one_row(replay, ks, t, 7) == explore_one_row(again, ks, t, 7);
    }
    expect(same, "the trigger is a deterministic function of the decision counter");
    rt::AdaptiveRoundTimeModel partial;
    plant_t(partial, 3, 0.015f);
    rt::AdaptiveHopRates probe;
    std::array<std::uint32_t, 8> unknown{};
    for (int i = 0; i < 64000; ++i) { ++unknown[explore_one_row(probe, ks, partial, 7)]; }
    expect(unknown[7] > 300, "an arm without a time estimate still explores, unthinned");
}

void test_exploration_thins_dominated_arms() {
    // k=7 costs three k=3 rounds. Under the neutral hazard prior its expected tokens rise only
    // about 18%, so its rate is about 40% of k=3's: it still explores, to keep its T and hazards
    // refreshed, but at an eighth of a competitive arm's share.
    rt::AdaptiveRoundTimeModel t;
    for (std::uint32_t k = 3; k <= 5; ++k) { plant_t(t, k, 0.015f); }
    plant_t(t, 7, 0.045f);
    const std::uint32_t ks[] = {3, 4, 5, 7};
    rt::AdaptiveHopRates rates;
    std::array<std::uint32_t, 8> hits{};
    for (int i = 0; i < 256000; ++i) { ++hits[explore_one_row(rates, ks, t, 7)]; }
    expect(hits[3] > 1600 && hits[4] > 1600 && hits[5] > 1600,
           "competitive arms keep a uniform exploration share");
    expect(hits[7] > 100 && hits[7] * 4 < hits[3],
           "a dominated arm explores at a thinned, nonzero rate");
}

void test_content_sums_decay_before_adding() {
    rt::AdaptiveHopRates rates;
    rt::AdaptiveDraftState state;
    rt::seed_adaptive_draft_state(state, 3, rt::AdaptiveDraftLaw::Greedy);
    rt::adaptive_record_round(state, 0, 3, 3, &rates, false);
    rt::adaptive_record_round(state, 0, 3, 3, &rates, false);
    expect_near(state.hazard_failures[0], 1.0f + rt::kAdaptiveDiscount, 1e-6f,
                "two failures: d * 1 + 1 (decay, then add)");
    expect_near(state.hazard_exposure[0], 1.0f + rt::kAdaptiveDiscount, 1e-6f,
                "exposure accumulates the hazard ratio in force before each round (1 on a "
                "fresh table)");
}

// A move of the engine-global table rescales a request's prediction only through its prior and
// the arm's hazard ratio, never its accumulated evidence: one exploration round of twelve rows
// with ten first-hop rejections moves the pooled hazard, and a request with fifteen rounds of
// history still predicts nearly the same E[Y] of a one-token arm, so a batch of such requests
// does not fall to K0. The table move is the one the first exploration round of a Qwen4 Program
// made in the logged K0 locks.
void test_table_move_keeps_request_evidence() {
    rt::AdaptiveHopRates rates;
    rt::AdaptiveDraftState state;
    rt::seed_adaptive_draft_state(state, 3, rt::AdaptiveDraftLaw::PLess);
    for (int round = 0; round < 15; ++round) {
        rt::adaptive_record_round(state, round % 3 == 0 ? 0U : 3U, 3, 3, &rates, false);
    }
    const float before = rt::detail::hop_expected_tokens(state, rates, 1, 1);
    explore_rows(rates, rt::AdaptiveDraftLaw::PLess, 3, 0, 10);
    explore_rows(rates, rt::AdaptiveDraftLaw::PLess, 3, 3, 2);
    expect(rt::adaptive_pooled_hazard(rates, rt::AdaptiveDraftLaw::PLess, 0) > 0.5f,
           "the exploration round moved the pooled first-hop hazard");
    const float after = rt::detail::hop_expected_tokens(state, rates, 1, 1);
    expect(std::fabs(after - before) <= 0.02f * before,
           "a table move leaves the request's prediction within 2%");

    rt::AdaptiveRoundTimeModel t;
    const std::uint32_t arms[] = {0, 1, 2, 3};
    for (const std::uint32_t arm : arms) { plant_t(t, arm, 0.0060f + 0.0004f * arm); }
    std::array<const rt::AdaptiveDraftState*, 12> rows{};
    rows.fill(&state);
    std::array<std::uint32_t, 12> caps{};
    caps.fill(3);
    rt::AdaptiveBatchKState batch;
    expect(rt::adaptive_batch_next(batch, rows, caps, arms, &t, 4096, &rates, 0.0f) != 0,
           "the batch does not fall to K0 after the table move");
}

// Records one ordinary (non-exploration) round of an arm for a fresh request.
void exploit_rows(rt::AdaptiveHopRates& rates, std::uint32_t arm, std::uint32_t accepted,
                  int rows) {
    rt::AdaptiveDraftState scratch;
    rt::seed_adaptive_draft_state(scratch, arm, rt::AdaptiveDraftLaw::Greedy);
    for (int r = 0; r < rows; ++r) {
        rt::adaptive_record_round(scratch, accepted, rt::adaptive_arm_k(arm), arm, &rates, false);
    }
}

void test_tree_arm_starts_at_its_chain_hazard() {
    rt::AdaptiveHopRates rates;
    for (int r = 0; r < 300; ++r) { explore_rows(rates, rt::AdaptiveDraftLaw::Greedy, 7, 2, 1); }
    const std::uint32_t tree = rt::adaptive_tree_arm(7);
    for (std::uint32_t hop = 0; hop < 7; ++hop) {
        expect_near(rt::adaptive_hop_hazard(rates, rt::AdaptiveDraftLaw::Greedy, tree, hop),
                    rt::adaptive_hop_hazard(rates, rt::AdaptiveDraftLaw::Greedy, 7, hop), 1e-6f,
                    "an unobserved tree arm predicts its chain's hazard");
    }
}

void test_tree_cells_learn_from_ordinary_tree_rounds_only() {
    rt::AdaptiveHopRates rates;
    const std::uint32_t tree = rt::adaptive_tree_arm(7);
    const float chain0       = rt::adaptive_hop_hazard(rates, rt::AdaptiveDraftLaw::Greedy, 7, 0);
    exploit_rows(rates, tree, 7, 200);
    exploit_rows(rates, 7, 0, 200);
    expect(rt::adaptive_hop_hazard(rates, rt::AdaptiveDraftLaw::Greedy, tree, 0) < 0.1f,
           "fully accepted ordinary tree rounds lower the tree depth hazard");
    expect_near(rt::adaptive_hop_hazard(rates, rt::AdaptiveDraftLaw::Greedy, 7, 0), chain0, 1e-6f,
                "ordinary chain rounds leave the chain cells untouched");
}

void test_picker_learns_tree_against_round_time() {
    const std::uint32_t tree       = rt::adaptive_tree_arm(7);
    const std::uint32_t captured[] = {5, 7, tree};
    rt::AdaptiveHopRates rates;
    for (int r = 0; r < 300; ++r) {
        explore_rows(rates, rt::AdaptiveDraftLaw::Greedy, 5, r % 2 == 0 ? 2U : 5U, 1);
        explore_rows(rates, rt::AdaptiveDraftLaw::Greedy, 7, r % 2 == 0 ? 2U : 7U, 1);
    }
    exploit_rows(rates, tree, 7, 300);
    rt::AdaptiveDraftState state;
    rt::seed_adaptive_draft_state(state, 7, rt::AdaptiveDraftLaw::Greedy);

    rt::AdaptiveRoundTimeModel cheap;
    plant_t(cheap, 5, 0.0150f);
    plant_t(cheap, 7, 0.0155f);
    plant_t(cheap, tree, 0.0165f);
    auto cfg      = cfg_of(captured, cheap);
    cfg.hop_rates = &rates;
    expect(pick(cfg, state, 7, 7) == tree, "a cheap tree round with a lower hazard wins");

    rt::AdaptiveRoundTimeModel expensive;
    plant_t(expensive, 5, 0.0150f);
    plant_t(expensive, 7, 0.0155f);
    plant_t(expensive, tree, 0.0400f);
    cfg.round_time = &expensive;
    expect(pick(cfg, state, 7, 7) != tree, "a measured expensive tree round loses");
}

void test_arm_budget_clamp_and_snap() {
    const std::uint32_t tree       = rt::adaptive_tree_arm(7);
    const std::uint32_t captured[] = {3, 4, 5, 6, 7, tree};
    expect(rt::adaptive_clamp_arm(captured, tree, 7) == tree, "a tree arm within budget stays");
    expect(rt::adaptive_clamp_arm(captured, tree, 5) == 5,
           "a tree arm beyond budget falls back to the largest affordable chain");
    expect(rt::adaptive_snap_captured_k(captured, 7) == 7, "snapping never selects a tree arm");
    // A k=2 live arm carried from a batch of nine or more runs the nearest captured chain at a
    // batch size without the short arm, not the largest one.
    expect(rt::adaptive_clamp_arm(captured, 2, 7) == 3,
           "an uncaptured chain arm snaps up to the nearest captured chain");
    expect(rt::adaptive_clamp_arm(captured, 2, 2) == 3,
           "an uncaptured chain arm below every budget falls back to the smallest chain");
}

void test_round_time_forgets_old_level() {
    rt::AdaptiveRoundTimeModel st;
    for (int r = 0; r < 4000; ++r) { plant_t(st, 4, 0.020f); }
    for (int r = 0; r < 4000; ++r) { plant_t(st, 4, 0.030f); }
    expect_near(t_hat(st, 4, 512), 0.030f, 3e-4f, "round time tracks a sustained level shift");
}

// Arm 0 drafts nothing: its E[Y] is the root of every row, a cold batch size runs the smallest
// drafting chain arm first, and arm 0 wins once every drafting arm's hops are poor and cost time.
void test_k0_is_a_selectable_arm() {
    const std::uint32_t arms[] = {0, 1, 2, 3};
    rt::AdaptiveRoundTimeModel t;
    rt::AdaptiveHopRates rates;
    rt::AdaptiveDraftState poor;
    rt::seed_adaptive_draft_state(poor, rt::kAdaptiveNoArm, rt::AdaptiveDraftLaw::Greedy);
    const rt::AdaptiveDraftState* rows[] = {&poor, &poor};
    const std::uint32_t caps[]           = {3, 3};
    rt::AdaptiveBatchKState batch;
    expect(batch.live_k == rt::kAdaptiveNoArm, "a batch size starts with no live arm");
    expect(rt::adaptive_batch_next(batch, rows, caps, arms, &t, 512, &rates, 0.0f) == 1 &&
               batch.measuring,
           "a cold engine runs the smallest drafting chain arm first");
    for (const std::uint32_t arm : arms) { plant_t(t, arm, 0.010f + 0.004f * arm, 512, 2); }
    expect_near(rt::detail::row_sum_e(rows, caps, 0, &rates), 2.0f, 1e-6f,
                "K0 yields one root token per row");
    // Content factors far above one on every hop: drafted tokens are almost always rejected.
    for (std::uint32_t i = 0; i < rt::kAdaptiveMaxHops; ++i) {
        poor.hazard_failures[i] = 1000.0f;
        poor.hazard_exposure[i] = 1.0f;
    }
    expect(rt::adaptive_batch_next(batch, rows, caps, arms, &t, 512, &rates, 0.0f) == 0,
           "K0 wins when no drafting arm repays its round time");
}

// A row whose cap allows no draft still publishes its root under every arm, so its E[Y] is one
// regardless of the arm.
void test_capped_row_counts_its_root() {
    rt::AdaptiveHopRates rates;
    rt::AdaptiveDraftState state;
    rt::seed_adaptive_draft_state(state, rt::kAdaptiveNoArm, rt::AdaptiveDraftLaw::Greedy);
    const rt::AdaptiveDraftState* rows[] = {&state};
    const std::uint32_t capped[]         = {0};
    for (const std::uint32_t arm : {0U, 3U, 7U}) {
        expect_near(rt::detail::row_sum_e(rows, capped, arm, &rates), 1.0f, 1e-6f,
                    "a capped row publishes exactly its root");
    }
}

// Exploration distinguishes "no override" from an override to K0.
void test_exploration_can_draw_k0() {
    const std::uint32_t arms[] = {0, 1};
    rt::AdaptiveRoundTimeModel t;
    plant_t(t, 0, 0.010f);
    plant_t(t, 1, 0.010f);
    rt::AdaptiveHopRates rates;
    const rt::AdaptiveDraftLaw laws[] = {rt::AdaptiveDraftLaw::Greedy};
    const std::uint32_t caps[]        = {1};
    std::array<std::uint32_t, 2> drawn{};
    std::uint32_t ordinary = 0;
    for (int i = 0; i < 4096; ++i) {
        const auto arm = rt::adaptive_explore_k(rates, arms, t, 1, laws, caps, 512);
        if (arm) {
            ++drawn.at(*arm);
        } else {
            ++ordinary;
        }
    }
    expect(drawn[0] > 0 && drawn[1] > 0, "exploration draws K0 as well as K1");
    expect(ordinary > 3 * (drawn[0] + drawn[1]), "most decisions are ordinary rounds");
}

// An exploration round of K0 drafts nothing, so it must leave the hop tables untouched.
void test_k0_round_does_not_decay_hop_tables() {
    rt::AdaptiveHopRates rates;
    explore_rows(rates, rt::AdaptiveDraftLaw::Greedy, 3, 2, 64);
    const float before = rates.trials[0][3][0];
    rt::AdaptiveDraftState state;
    rt::seed_adaptive_draft_state(state, rt::kAdaptiveNoArm, rt::AdaptiveDraftLaw::Greedy);
    rt::adaptive_observe_hazards(state, rates, 0, 0, 0, true);
    expect(rates.trials[0][3][0] == before, "a K0 exploration round leaves the hop table");
}

// Qwen4-35B-A3B at C=1, cold: the measured device times of K0..K7, nearly linear in verify tokens,
// and hop hazards at the prior. The first two rounds run K1 and K7 with no incumbency; from then on
// every arm has an estimate, so no round is forced, and the loop settles on the true argmax
// within a few rounds, with or without a switch margin.
void test_cold_engine_runs_two_bracket_rounds_then_selects() {
    const std::uint32_t arms[] = {0, 1, 2, 3, 4, 5, 6, 7};
    const float seconds[]      = {0.00414f, 0.00513f, 0.00551f, 0.00586f,
                                  0.00617f, 0.00640f, 0.00653f, 0.00701f};
    for (const float margin : {0.0f, 0.001f}) {
        rt::AdaptiveRoundTimeModel t;
        rt::AdaptiveHopRates rates;
        rt::AdaptiveDraftState state;
        rt::seed_adaptive_draft_state(state, rt::kAdaptiveNoArm, rt::AdaptiveDraftLaw::PLess);
        const rt::AdaptiveDraftState* rows[] = {&state};
        const std::uint32_t caps[]           = {7};
        std::uint32_t best                   = 0;
        float best_rate                      = -1.0f;
        for (const std::uint32_t arm : arms) {
            const float rate = rt::detail::row_sum_e(rows, caps, arm, &rates) / seconds[arm];
            if (rate > best_rate) {
                best_rate = rate;
                best      = arm;
            }
        }
        rt::AdaptiveBatchKState batch;
        for (const std::uint32_t bracket : {1U, 7U}) {
            expect(rt::adaptive_batch_next(batch, rows, caps, arms, &t, 512, &rates, margin) ==
                           bracket &&
                       batch.measuring,
                   "a cold engine runs the smallest, then the largest drafting chain arm");
            rt::adaptive_observe_round_time(t, 1, bracket, seconds[bracket], 512);
        }
        for (const std::uint32_t arm : arms) {
            expect(source_of(t, arm) != rt::AdaptiveTimeSource::Unknown,
                   "after the two bracket rounds every arm has an estimate");
        }
        std::uint32_t arm = 0;
        int settled       = -1;
        for (int round = 0; round < 64; ++round) {
            arm = rt::adaptive_batch_next(batch, rows, caps, arms, &t, 512, &rates, margin);
            rt::adaptive_observe_round_time(t, 1, arm, seconds[arm], 512);
            if (arm != best) {
                settled = -1;
            } else if (settled < 0) {
                settled = round;
            }
        }
        expect(settled >= 0 && settled <= 12,
               "the loop settles on the true argmax within 12 rounds");
    }
}

// Batch size 8 has a line, batch size 7 has no cell: the first round at 7 is not forced, its arm is
// the argmax under the transferred line, and its sample then anchors the transfer.
void test_new_batch_size_transfers_the_nearest_line() {
    const std::uint32_t arms[] = {1, 2, 3, 4};
    rt::AdaptiveRoundTimeModel t;
    for (const std::uint32_t arm : arms) { plant_t(t, arm, 0.010f + 0.002f * arm, 512, 8); }
    rt::AdaptiveHopRates rates;
    rt::AdaptiveDraftState state;
    rt::seed_adaptive_draft_state(state, rt::kAdaptiveNoArm, rt::AdaptiveDraftLaw::Greedy);
    std::array<const rt::AdaptiveDraftState*, 7> rows{};
    rows.fill(&state);
    std::array<std::uint32_t, 7> caps{};
    caps.fill(4);
    // Same total verify tokens: 7 rows at v = k + 1 equal 8 rows at v' = 7 (k + 1) / 8.
    const float want3 = 0.010f + 0.002f * (7.0f * 4.0f / 8.0f - 1.0f);
    expect_near(rt::adaptive_round_time(t, 7, 3, 512).seconds, want3, 1e-6f,
                "the transferred line is evaluated at equal total verify tokens");
    std::uint32_t best = 0;
    float best_rate    = -1.0f;
    for (const std::uint32_t arm : arms) {
        const float rate = rt::detail::row_sum_e(rows, caps, arm, &rates) /
                           rt::adaptive_round_time(t, 7, arm, 512).optimistic_seconds;
        if (rate > best_rate) {
            best_rate = rate;
            best      = arm;
        }
    }
    rt::AdaptiveBatchKState batch;
    const std::uint32_t first =
        rt::adaptive_batch_next(batch, rows, caps, arms, &t, 512, &rates, 0);
    expect(first == best, "the first round at a new batch size runs the transferred argmax");
    rt::adaptive_observe_round_time(t, 7, first, 1.2f * t_hat(t, first, 512, 7), 512);
    const std::uint32_t other = first == 1 ? 2U : 1U;
    expect(t_hat(t, other, 512, 7) > rt::adaptive_round_time(t, 8, other, 512).seconds,
           "one slow sample at the new batch size shifts its other transferred arms");
}

// One slow first round (a delay after prefill) does not stick: the second sample of a
// Provisional cell keeps the smaller one, and until then the cell's optimistic time is the line's.
void test_provisional_cell_keeps_the_smaller_sample() {
    rt::AdaptiveRoundTimeModel t;
    plant_t(t, 1, 0.010f);
    plant_t(t, 2, 0.011f);
    plant_t(t, 4, 0.013f);
    rt::adaptive_observe_round_time(t, 1, 3, 0.015f, 512);
    const auto slow = rt::adaptive_round_time(t, 1, 3, 512);
    expect(slow.source == rt::AdaptiveTimeSource::Provisional, "one sample is provisional");
    expect_near(slow.optimistic_seconds, 0.012f, 2e-4f,
                "a provisional cell may not exclude an arm the line predicts faster");
    rt::adaptive_observe_round_time(t, 1, 3, 0.012f, 512);
    const auto confirmed = rt::adaptive_round_time(t, 1, 3, 512);
    expect(confirmed.source == rt::AdaptiveTimeSource::Measured &&
               std::fabs(confirmed.seconds - 0.012f) < 1e-6f,
           "the second sample leaves the cell at the smaller value, Measured");
}

void test_nonsteady_rounds_do_not_fit_round_time() {
    rt::AdaptiveRoundTimeModel model;
    constexpr std::uint32_t kRows   = 4;
    constexpr std::uint32_t kLength = 512;
    using Sample                    = rt::AdaptiveTimingSample;
    for (const std::uint32_t arm : {0U, 3U}) {
        for (const auto sample : {Sample::KvCopyOverlap, Sample::GraphPreparation, Sample::Clamped,
                                  Sample::DiskStall}) {
            rt::adaptive_observe_round_time(model, kRows, arm, 0.060F, kLength, sample);
            expect(rt::adaptive_round_time(model, kRows, arm, kLength).source ==
                       rt::AdaptiveTimeSource::Unknown,
                   "a nonsteady round cannot train even the root-only arm");
        }
        rt::adaptive_observe_round_time(model, kRows, arm, 0.010F, kLength, Sample::Clean);
        expect_near(rt::adaptive_round_time(model, kRows, arm, kLength).seconds, 0.010F, 1e-6F,
                    "the clean replay is the first timing sample");
        rt::adaptive_observe_round_time(model, kRows, arm, 0.060F, kLength, Sample::KvCopyOverlap);
        expect(rt::adaptive_round_time(model, kRows, arm, kLength).source ==
                   rt::AdaptiveTimeSource::Provisional,
               "overlap cannot confirm the first sample");
    }
}

// An arm timed once while the expert cache was cold (Qwen4-35B-A3B K7: 10.36 ms against a warm
// 6.9 ms) must not keep that time: once its cell expires the arm falls back to the line through
// the fresh cells without a forced round. A tree arm, which no line models, is still measured.
void test_expired_cell_falls_back_to_the_model() {
    const std::uint32_t tree   = rt::adaptive_tree_arm(7);
    const std::uint32_t arms[] = {3, 5, 7, tree};
    rt::AdaptiveRoundTimeModel t;
    rt::adaptive_observe_round_time(t, 1, tree, 0.0080f, 512);
    rt::adaptive_observe_round_time(t, 1, 7, 0.01036f, 512);
    std::uint32_t rounds = 0;
    while (source_of(t, 7) != rt::AdaptiveTimeSource::Modelled) {
        rt::adaptive_observe_round_time(t, 1, rounds % 2 == 0 ? 3U : 5U,
                                        rounds % 2 == 0 ? 0.00586f : 0.00640f, 512);
        ++rounds;
    }
    expect(rounds > 600 && rounds < 800, "one observation expires after about 710 rounds");
    expect_near(t_hat(t, 7, 512), 0.00694f, 1e-5f, "the expired arm takes the line's value");
    expect(source_of(t, tree) == rt::AdaptiveTimeSource::Unknown,
           "an expired tree arm has no model");
    rt::AdaptiveHopRates rates;
    rt::AdaptiveDraftState state;
    rt::seed_adaptive_draft_state(state, rt::kAdaptiveNoArm, rt::AdaptiveDraftLaw::Greedy);
    const rt::AdaptiveDraftState* rows[] = {&state};
    const std::uint32_t caps[]           = {7};
    rt::AdaptiveBatchKState batch;
    expect(rt::adaptive_batch_next(batch, rows, caps, arms, &t, 512, &rates, 0.0f) == tree &&
               batch.measuring,
           "an unknown tree arm is measured");
}

void test_timing_priors_do_not_fit_live_context() {
    rt::AdaptiveRoundTimeModel timing;
    auto& c4       = timing.by_batch.at(3);
    c4.context_fit = rt::AdaptiveContextFit::Bounded;
    rt::adaptive_seed_time(c4, 1, 0.0182012);
    rt::adaptive_seed_time(c4, 2, 0.022411);
    const rt::AdaptiveDraftState row;
    const std::array<const rt::AdaptiveDraftState*, 4> rows{&row, &row, &row, &row};
    constexpr std::array row_caps{2U, 2U, 2U, 2U};
    constexpr std::array arms{1U, 2U};
    rt::AdaptiveBatchKState batch;
    expect(rt::adaptive_batch_next(batch, rows, row_caps, arms, &timing, 1200, nullptr, 0.0F) ==
                   1 &&
               !batch.measuring,
           "a startup prior can establish the incumbent without becoming a live observation");
    rt::adaptive_observe_round_time(timing, 4, 1, 0.040F, 2000);
    expect_near(rt::adaptive_round_time(timing, 4, 1, 1200).seconds, 0.040F, 1e-7F,
                "one observation cannot fit a length slope against the prior");
    expect_near(rt::adaptive_round_time(timing, 4, 2, 1200).seconds, 0.022411F, 1e-7F,
                "an unseen arm keeps its prior after the first live sample of another arm");
    rt::adaptive_observe_round_time(timing, 4, 1, 0.030F, 1600);
    rt::adaptive_observe_round_time(timing, 4, 1, 0.020F, 1200);
    rt::adaptive_observe_round_time(timing, 4, 1, 0.010F, 800);
    expect_near(rt::adaptive_round_time(timing, 4, 1, 1200).seconds, 0.020F, 1e-7F,
                "well-spread live samples establish a slope");
    expect_near(rt::adaptive_round_time(timing, 4, 2, 1200).seconds, 0.022411F, 1e-7F,
                "an unseen arm's offline prior has no live intercept");
    for (int i = 0; i < 1600; ++i) { rt::adaptive_observe_round_time(timing, 4, 0, 0.013F, 1600); }
    const auto expired = rt::adaptive_round_time(timing, 4, 1, 1200);
    expect(expired.source == rt::AdaptiveTimeSource::Prior, "an expired cell returns to its prior");
    expect_near(expired.seconds, 0.0182012F, 1e-7F, "that prior was not modified by live data");
}

void test_bounded_context_fit_requires_support_and_interpolates() {
    rt::AdaptiveRoundTimeModel timing;
    timing.by_batch.at(3).context_fit = rt::AdaptiveContextFit::Bounded;
    const auto seconds                = [&](std::uint32_t arm, std::uint32_t length_tokens) {
        return rt::adaptive_round_time(timing, 4, arm, length_tokens).seconds;
    };
    // A wide pair alone is not enough to estimate a slope.
    rt::adaptive_observe_round_time(timing, 4, 0, 0.010F, 1200);
    rt::adaptive_observe_round_time(timing, 4, 0, 0.018F, 2000);
    expect_near(seconds(0, 1200), seconds(0, 2000), 1e-7F,
                "a wide pair still has insufficient live weight");
    // Even many samples in a narrow decode window cannot establish a slope.
    for (int i = 0; i < 8; ++i) {
        rt::adaptive_observe_round_time(timing, 4, 1, 0.030F, 1500);
        rt::adaptive_observe_round_time(timing, 4, 1, 0.031F, 1502);
    }
    expect_near(seconds(1, 1500), seconds(1, 1502), 1e-7F,
                "many near-coincident observations still lack within-arm spread");
    rt::adaptive_observe_round_time(timing, 4, 0, 0.012F, 1400);
    rt::adaptive_observe_round_time(timing, 4, 0, 0.016F, 1800);
    rt::adaptive_observe_round_time(timing, 4, 2, 0.030F, 1600);
    expect_near(seconds(0, 1600), 0.014F, 1e-7F, "a supported slope interpolates");
    expect_near(seconds(0, 100), 0.010F, 1e-7F, "short contexts clamp at the observed minimum");
    expect_near(seconds(0, 8192), 0.018F, 1e-7F, "long contexts clamp at the observed maximum");
    expect_near(seconds(2, 8192), 0.030F, 1e-7F,
                "even a supported slope cannot move a one-sample arm");
}

void test_chain_probe_roles() {
    constexpr std::array<std::uint32_t, 6> kArms{0, 1, 2, 3, 4, 5};
    rt::AdaptiveHopRates rates;
    rt::AdaptiveHopRates other;
    std::array<std::uint32_t, kArms.size()> pooled{};
    bool lower = false;
    bool upper = false;
    for (int i = 0; i < 4096; ++i) {
        const auto probe = rt::adaptive_probe_chain(rates, kArms, 4, 3);
        const auto low   = rt::adaptive_probe_chain(other, kArms, 4, 1);
        if (probe && probe->role == rt::AdaptiveRoundRole::PoolProbe) {
            expect(low && low->role == probe->role && low->arm == probe->arm && probe->arm <= 4,
                   "pool calibration draw is independent of the incumbent and respects the cap");
            ++pooled.at(probe->arm);
        } else if (probe) {
            expect(probe->arm == 2 || probe->arm == 4, "timing probes are adjacent");
            lower = lower || probe->arm == 2;
            upper = upper || probe->arm == 4;
        }
    }
    expect(lower && upper && pooled[0] == 0 && pooled[5] == 0 &&
               std::all_of(pooled.begin() + 1, pooled.end() - 1, [](auto n) { return n > 0; }),
           "both neighbours and every eligible drafting arm receive their respective probes");
    rt::AdaptiveDraftState request;
    const auto initial = rates.pooled_trials[0][0];
    rt::adaptive_record_round(request, 0, 2, 2, &rates, rt::AdaptiveRoundRole::TimingProbe);
    expect(rates.pooled_trials[0][0] == initial && rates.trials[0][2][0] == 0.0F &&
               request.hazard_exposure[0] > 0.0F && request.rounds_at_k == 0,
           "adjacent probe trains request evidence but not pooled or per-arm global hazards");
    rt::adaptive_record_round(request, 0, 2, 2, &rates, rt::AdaptiveRoundRole::PoolProbe);
    expect(rates.trials[0][2][0] == 1.0F && rates.pooled_trials[0][0] != initial,
           "only the uniform calibration probe trains global chain hazards");
}

void test_causal_hop_pool() {
    const auto law = rt::AdaptiveDraftLaw::PLess;
    const auto l   = static_cast<std::uint32_t>(law);
    rt::AdaptiveHopRates rates{.chain = rt::AdaptiveChainHazards::Causal};
    rt::AdaptiveDraftState row{.law = law};
    rt::adaptive_record_round(row, 1, 2, 2, &rates, rt::AdaptiveRoundRole::Selected);
    rt::adaptive_record_round(row, 1, 2, 2, &rates, rt::AdaptiveRoundRole::TimingProbe);
    rt::adaptive_record_round(row, 1, 2, 5, &rates, rt::AdaptiveRoundRole::PoolProbe);
    expect(rates.pooled_trials[l][0] == 0.0F && row.hazard_exposure[0] > 2.0F,
           "selected and ragged walks only update the request");
    rt::adaptive_record_round(row, 1, 3, 3, &rates, rt::AdaptiveRoundRole::PoolProbe);
    expect(rates.pooled_trials[l][0] == 1.0F && rates.pooled_trials[l][1] == 1.0F &&
               rates.pooled_failures[l][1] == 1.0F && rates.pooled_trials[l][2] == 0.0F &&
               rates.trials[l][3][0] == 0.0F && rates.pooled_trials[0][0] == 0.0F,
           "uniform causal probes fit one pool per law, only for reached hops");
    expect(rt::adaptive_hop_ratio(rates, law, 2, 1) == 1.0F &&
               rt::adaptive_hop_ratio(rates, law, 5, 1) == 1.0F,
           "causal hop evidence uses rho=1 at every width");
}

void test_tail_and_turn_evidence() {
    rt::AdaptiveTailTiming tail;
    constexpr float kCost = 30.0e-6F;
    expect_near(tail.normalize(0.030F, 36, 439, kCost, false), 0.030F, 1e-6F,
                "a probe cannot anchor the cache profile");
    expect_near(tail.normalize(0.020F, 24, 240, kCost, true), 0.020F, 1e-6F,
                "incumbent seeds misses per verification column");
    expect_near(tail.normalize(0.030F, 36, 460, kCost, false), 0.027F, 1e-6F,
                "excess probe misses are charged at the incumbent profile");
    expect_near(tail.normalize(0.030F, 36, 10000, kCost, false), 0.0225F, 1e-6F,
                "outlier correction is bounded");
    rt::AdaptiveDraftState old;
    old.law                = rt::AdaptiveDraftLaw::PLess;
    old.hazard_failures[0] = 4;
    old.hazard_exposure[0] = 12;
    old.observed           = 9;
    const auto same        = rt::adaptive_turn_prior(old, rt::AdaptiveDraftLaw::PLess);
    const auto changed     = rt::adaptive_turn_prior(old, rt::AdaptiveDraftLaw::Greedy);
    expect(same.hazard_exposure[0] == 3 && same.hazard_failures[0] == 1 && same.observed == 0 &&
               changed.hazard_exposure[0] == 0 && changed.hazard_failures[0] == 0,
           "a turn keeps only discounted evidence under the same law");
}

} // namespace

int main() {
    test_timing_priors_do_not_fit_live_context();
    test_bounded_context_fit_requires_support_and_interpolates();
    test_chain_probe_roles();
    test_causal_hop_pool();
    test_tail_and_turn_evidence();
    test_y_is_one_plus_product_of_r();
    test_r_updates_only_when_prefix_reached();
    test_pcur_zero_skips_update();
    test_t_ols_shared_slope();
    test_cold_start_runs_smallest_k();
    test_measured_expensive_k5_is_dominated();
    test_modelled_competitive_arm_is_tried_then_dropped();
    test_modelled_dominated_arm_is_not_run();
    test_bootstrap_brackets_the_chain_arms();
    test_non_smooth_round_time_settles_on_true_argmax();
    test_mtp_unseen_hop_stops_expected_tokens();
    test_ties_keep_smaller_k();
    test_switch_cost_holds_live_k();
    test_stationary_late_hop_does_not_force_k5();
    test_batch_sum_e_over_t();
    test_batch_row_budget_clips_expected_tokens();
    test_batch_next_writes_executed_k();
    test_budget_clamp();
    test_t_survives_request_seed();
    test_hop_cold_table_is_k_independent();
    test_hop_exploration_rows_alone_update_the_table();
    test_hop_block_ratio_shares_strength_across_hops();
    test_hop_picker_prefers_better_shorter_block();
    test_hop_content_factor_normalizes_by_block_hazard();
    test_hop_batch_row_uses_block_length();
    test_hop_decay_relaxes_unreached_hops();
    test_hop_easy_content_does_not_saturate_unseen_hops();
    test_hop_model_warm_server_new_request_is_not_locked_short();
    test_exploration_trigger_is_uniform_and_capped();
    test_exploration_thins_dominated_arms();
    test_content_sums_decay_before_adding();
    test_table_move_keeps_request_evidence();
    test_tree_arm_starts_at_its_chain_hazard();
    test_tree_cells_learn_from_ordinary_tree_rounds_only();
    test_picker_learns_tree_against_round_time();
    test_arm_budget_clamp_and_snap();
    test_round_time_forgets_old_level();
    test_k0_is_a_selectable_arm();
    test_capped_row_counts_its_root();
    test_exploration_can_draw_k0();
    test_k0_round_does_not_decay_hop_tables();
    test_cold_engine_runs_two_bracket_rounds_then_selects();
    test_new_batch_size_transfers_the_nearest_line();
    test_provisional_cell_keeps_the_smaller_sample();
    test_nonsteady_rounds_do_not_fit_round_time();
    test_expired_cell_falls_back_to_the_model();
    if (failures != 0) {
        std::cerr << failures << " adaptive draft host checks failed\n";
        return 1;
    }
    std::cout << "adaptive draft host checks passed\n";
    return 0;
}
