// The shared chain controller (runtime/generation/adaptive_chain.h): its yield formula against
// direct prefix enumeration, its evidence updates, the deterministic fixtures of the design, and
// closed-loop runs over synthetic price and acceptance worlds that check eligibility, coverage,
// credit bounds and per-point throughput against the best fixed width. Also the drafter parking
// policy (runtime/generation/drafter_parking.h), alone and in a closed loop with the controller.

#include "runtime/generation/adaptive_chain.h"
#include "runtime/generation/drafter_parking.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <numbers>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace {

namespace rt = ninfer::runtime;

int failures = 0;

void expect(bool condition, std::string_view message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

void expect_near(double got, double want, double tolerance, std::string_view message) {
    if (std::abs(got - want) <= tolerance) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << " (got " << got << ", want " << want << ")\n";
}

constexpr std::uint32_t kMaxK = 7;
using Evidence                = rt::ChainEvidence<kMaxK>;
using Controller              = rt::ChainController<kMaxK>;
using Row                     = rt::ChainRow<kMaxK>;
using Outcome                 = rt::ChainOutcome<kMaxK>;

// E[count] and Var[count] of one row by enumerating every depth with the conditional rates.
rt::ChainYield enumerate(const Evidence& evidence, std::uint32_t arm, std::uint32_t cap) {
    const std::uint32_t extent = std::min(arm, cap);
    std::array<double, kMaxK> rates{};
    rt::chain_hop_rates(evidence, arm, extent, rates);
    double reach  = 1.0;
    double mean   = 0.0;
    double square = 0.0;
    for (std::uint32_t depth = 0; depth <= extent; ++depth) {
        const double stop = depth < extent ? reach * (1.0 - rates[depth]) : reach;
        mean += (depth + 1.0) * stop;
        square += (depth + 1.0) * (depth + 1.0) * stop;
        if (depth < extent) { reach *= rates[depth]; }
    }
    return rt::ChainYield{.tokens = mean, .variance = square - mean * mean};
}

void test_yield_matches_enumeration() {
    std::mt19937_64 random(7);
    std::uniform_real_distribution<float> trials(0.0F, 40.0F);
    std::uniform_real_distribution<float> share(0.0F, 1.0F);
    for (int sample = 0; sample < 200; ++sample) {
        Evidence evidence;
        for (auto& count : evidence.common) {
            count.trials  = trials(random);
            count.success = count.trials * share(random);
        }
        for (auto& count : evidence.width) {
            count.trials  = trials(random);
            count.success = count.trials * share(random);
        }
        for (std::uint32_t arm = 0; arm <= kMaxK; ++arm) {
            for (std::uint32_t cap = 0; cap <= kMaxK; ++cap) {
                const rt::ChainYield got  = rt::chain_row_yield(evidence, arm, cap);
                const rt::ChainYield want = enumerate(evidence, arm, cap);
                expect_near(got.tokens, want.tokens, 1e-12, "yield matches enumeration");
                expect_near(got.variance, want.variance, 1e-10, "variance matches enumeration");
            }
        }
    }
}

// Fresh single row, K3, extent 3, depth 1, both licensed tokens published.
void test_single_row_fixture() {
    Controller controller(1, 4096);
    Evidence evidence;
    rt::chain_reset(evidence, rt::AdaptiveDraftLaw::PLess);
    const std::array<Row, 1> rows{Row{.evidence = &evidence, .cap = 3}};
    static_cast<void>(controller.choose(rows, 3, 100, false, 1, rt::AdaptiveTimingSample::Clean));
    // The controller's first arm is M = 2 for Z = 3; observe K3 directly as the fixture does.
    Evidence direct;
    rt::chain_reset(direct, rt::AdaptiveDraftLaw::PLess);
    rt::chain_observe(direct, 3, 3, 1U);
    const std::size_t k3 = rt::chain_width_offset(3);
    expect(direct.common[0].success == 1.0F && direct.common[0].trials == 1.0F, "hop 1 (1,1)");
    expect(direct.common[1].success == 0.0F && direct.common[1].trials == 1.0F, "hop 2 (0,1)");
    expect(direct.common[2].success == 0.0F && direct.common[2].trials == 0.0F, "hop 3 (0,0)");
    expect(direct.width[k3].success == 1.0F && direct.width[k3].trials == 1.0F, "K3 hop 1");
    expect(direct.width[k3 + 1].success == 0.0F && direct.width[k3 + 1].trials == 1.0F, "K3 hop 2");
    expect(direct.width[k3 + 2].trials == 0.0F, "K3 hop 3 untried");
    const rt::ChainYield yield = rt::chain_row_yield(direct, 3, 3);
    expect_near(yield.tokens, 2.397275, 5e-7, "fixture y");
    expect_near(yield.variance, 1.165486, 5e-7, "fixture v");
    // Through the controller: a truncated publication ages without a trial, a discard leaves
    // the evidence exactly unchanged.
    const std::array<Outcome, 1> clipped{
        Outcome{.evidence = &evidence, .extent = 2, .depth = 1, .committed = true}};
    controller.resolve(0.01, rt::AdaptiveTimingSample::Clean, clipped);
    for (const auto& count : evidence.common) { expect(count.trials == 0.0F, "no clipped trial"); }
    expect(evidence.last_arm == 2, "last arm recorded");
    const Evidence before = evidence;
    static_cast<void>(controller.choose(rows, 3, 100, false, 1, rt::AdaptiveTimingSample::Clean));
    const std::array<Outcome, 1> discarded{Outcome{.evidence = &evidence, .extent = 2}};
    controller.resolve(0.01, rt::AdaptiveTimingSample::Clean, discarded);
    expect(evidence.last_arm == before.last_arm && evidence.common[0].trials == 0.0F,
           "a discard preserves evidence");
}

// A deterministic closed loop: rows with full room (unless room says otherwise), acceptance
// sampled from per-hop conditional probabilities, and round seconds from a price function.
struct World {
    std::function<double(std::uint32_t k, std::uint32_t c, std::uint64_t round)> seconds;
    std::function<double(std::uint32_t hop, std::uint32_t k, std::uint64_t round)> accept;
    double noise = 0.0; // log standard deviation of mean-one lognormal timing noise
};

struct Run {
    double tokens  = 0.0;
    double seconds = 0.0;
    std::vector<std::uint32_t> arms;
    std::vector<rt::ChainRole> roles;
    std::vector<double> times;
    std::vector<double> published;
};

class Loop {
public:
    Loop(std::uint32_t ceiling, std::uint32_t lanes, std::uint64_t seed = 1)
        : controller_(lanes, 1 << 20), ceiling_(ceiling), random_(seed) {
        lanes_.resize(lanes);
        for (Evidence& evidence : lanes_) {
            rt::chain_reset(evidence, rt::AdaptiveDraftLaw::PLess);
        }
    }

    // Runs `rounds` rounds over the first c lanes.
    void run(const World& world, std::uint32_t c, std::uint64_t rounds, Run& run,
             std::span<const std::uint32_t> room = {}) {
        for (std::uint64_t i = 0; i < rounds; ++i) { step(world, c, run, room); }
    }

    void step(const World& world, std::uint32_t c, Run& run,
              std::span<const std::uint32_t> room = {},
              rt::AdaptiveTimingSample timing     = rt::AdaptiveTimingSample::Clean) {
        std::array<Row, 12> rows{};
        std::uint32_t legal = 0;
        for (std::uint32_t r = 0; r < c; ++r) {
            const std::uint32_t cap = room.empty() ? ceiling_ : std::min(ceiling_, room[r]);
            rows[r]                 = Row{.evidence = &lanes_[r], .cap = cap};
            legal                   = std::max(legal, cap);
        }
        const rt::ChainDecision decision = controller_.choose(
            std::span<const Row>(rows).first(c), legal, 4096, false, membership_, timing);
        expect(decision.arm <= legal, "decision within the legal ceiling");
        std::array<Outcome, 12> outcomes{};
        double published = 0.0;
        for (std::uint32_t r = 0; r < c; ++r) {
            const std::uint32_t extent = std::min(decision.arm, rows[r].cap);
            std::uint32_t depth        = 0;
            while (depth < extent &&
                   uniform_(random_) < world.accept(depth + 1, decision.arm, round_)) {
                ++depth;
            }
            outcomes[r] = Outcome{.evidence  = &lanes_[r],
                                  .extent    = extent,
                                  .depth     = depth,
                                  .committed = true,
                                  .complete  = true};
            published += depth + 1.0;
        }
        double seconds = world.seconds(decision.arm, c, round_);
        if (world.noise > 0.0) {
            std::normal_distribution<double> normal(-0.5 * world.noise * world.noise, world.noise);
            seconds *= std::exp(normal(random_));
        }
        controller_.resolve(seconds, timing, std::span<const Outcome>(outcomes).first(c));
        run.tokens += published;
        run.seconds += seconds;
        run.arms.push_back(decision.arm);
        run.roles.push_back(decision.role);
        run.times.push_back(seconds);
        run.published.push_back(published);
        ++round_;
    }

    void replace_requests() {
        ++membership_;
        for (Evidence& evidence : lanes_) {
            rt::chain_reset(evidence, rt::AdaptiveDraftLaw::PLess);
        }
    }

    Controller& controller() { return controller_; }

private:
    Controller controller_;
    std::vector<Evidence> lanes_;
    std::uint32_t ceiling_;
    std::uint64_t membership_ = 1;
    std::uint64_t round_      = 0;
    std::mt19937_64 random_;
    std::uniform_real_distribution<double> uniform_{0.0, 1.0};
};

// The design's fresh C4 fixture: every first draft rejected, 10 (1 + K) ms rounds.
void test_anchor_fixture() {
    const World reject{
        .seconds = [](std::uint32_t k, std::uint32_t, std::uint64_t) { return 0.010 * (1 + k); },
        .accept  = [](std::uint32_t, std::uint32_t, std::uint64_t) { return 0.0; }};
    const std::array<std::uint32_t, 8> first_m{0, 1, 2, 2, 2, 2, 3, 3};
    for (std::uint32_t ceiling = 1; ceiling <= kMaxK; ++ceiling) {
        Loop loop(ceiling, 4);
        Run run;
        loop.run(reject, 4, 12, run);
        expect(run.arms[0] == first_m[ceiling], "first M for Z = " + std::to_string(ceiling));
        std::vector<std::uint32_t> want;
        if (ceiling == 1) {
            want = {1, 1, 0, 0};
        } else {
            want = {first_m[ceiling], first_m[ceiling], 1, 1, 0, 0};
        }
        for (std::size_t i = 0; i < want.size(); ++i) {
            expect(run.arms[i] == want[i] && run.roles[i] == rt::ChainRole::Anchor,
                   "anchor order for Z = " + std::to_string(ceiling));
        }
        for (std::size_t i = want.size(); i < run.arms.size(); ++i) {
            expect(run.arms[i] == 0 && run.roles[i] == rt::ChainRole::Use,
                   "ordinary K0 after the anchors for Z = " + std::to_string(ceiling));
        }
    }
}

// C4 with room [0,1,3,0] offers K0-3; all-zero room is compulsory K0 without timing or credit.
void test_room_and_compulsory() {
    const World world{
        .seconds = [](std::uint32_t k, std::uint32_t, std::uint64_t) { return 0.010 * (1 + k); },
        .accept  = [](std::uint32_t, std::uint32_t, std::uint64_t) { return 0.8; }};
    Loop loop(7, 4);
    Run run;
    const std::array<std::uint32_t, 4> room{0, 1, 3, 0};
    loop.run(world, 4, 200, run, room);
    expect(*std::ranges::max_element(run.arms) <= 3, "room limits the legal arms to K0-3");
    const std::array<std::uint32_t, 4> none{0, 0, 0, 0};
    Run compulsory;
    loop.run(world, 4, 1, compulsory, none);
    const double audit_before     = loop.controller().trace().audit_credit;
    const double challenge_before = loop.controller().trace().challenge_credit;
    loop.run(world, 4, 3, compulsory, none);
    for (std::size_t i = 0; i < compulsory.arms.size(); ++i) {
        expect(compulsory.arms[i] == 0 && compulsory.roles[i] == rt::ChainRole::Compulsory,
               "all-zero room runs compulsory K0");
    }
    expect(loop.controller().trace().audit_credit == audit_before &&
               loop.controller().trace().challenge_credit == challenge_before,
           "compulsory rounds earn no credit");
}

// Same-lane request replacement between otherwise identical rounds closes the timing block.
void test_membership_interrupts() {
    const World world{
        .seconds = [](std::uint32_t k, std::uint32_t, std::uint64_t) { return 0.010 * (1 + k); },
        .accept  = [](std::uint32_t, std::uint32_t, std::uint64_t) { return 0.7; }};
    Loop loop(3, 4);
    Run run;
    loop.step(world, 4, run);
    const std::uint64_t block = loop.controller().trace().block;
    expect(block != 0 && loop.controller().trace().length == 2, "a two-round anchor block");
    loop.replace_requests();
    loop.step(world, 4, run);
    expect(loop.controller().trace().block != block, "replacement starts a new block");
    expect((loop.controller().trace().prior_events & rt::kChainEventBlockCut) != 0 &&
               (loop.controller().trace().events & rt::kChainEventBlockCut) == 0,
           "replacement cuts the previous block, reported apart from the new block's events");
}

// Excluded rounds learn acceptance but never seed a price.
void test_excluded_rounds() {
    const World world{
        .seconds = [](std::uint32_t k, std::uint32_t, std::uint64_t) { return 0.010 * (1 + k); },
        .accept  = [](std::uint32_t, std::uint32_t, std::uint64_t) { return 0.7; }};
    Loop loop(3, 2);
    Run run;
    for (int i = 0; i < 20; ++i) {
        loop.step(world, 2, run, {}, rt::AdaptiveTimingSample::KvCopyOverlap);
        expect(run.roles.back() == rt::ChainRole::Excluded, "overlapped rounds are excluded");
    }
    loop.step(world, 2, run);
    for (std::uint32_t arm = 0; arm <= 3; ++arm) {
        expect(loop.controller().trace().sources[arm] == rt::ChainPriceSource::Missing ||
                   loop.controller().trace().sources[arm] == rt::ChainPriceSource::Interpolated,
               "no price from excluded rounds");
    }
}

// One row driven directly through the controller at a fixed cell: every draft rejected and
// 10 (1 + K) ms rounds unless a step says otherwise.
class Direct {
public:
    explicit Direct(std::uint32_t rows) : controller_(rows, 1 << 20), evidence_(rows) {
        for (Evidence& evidence : evidence_) {
            rt::chain_reset(evidence, rt::AdaptiveDraftLaw::Greedy);
        }
    }

    // Chooses over the first c rows and resolves; partial marks the rows whose publication was
    // cut inside the walk.
    rt::ChainDecision step(std::uint32_t c, double seconds = -1.0,
                           std::span<const bool> partial = {}) {
        std::array<Row, 12> rows{};
        for (std::uint32_t r = 0; r < c; ++r) {
            rows[r] = Row{.evidence = &evidence_[r], .cap = 3};
        }
        const rt::ChainDecision decision =
            controller_.choose(std::span<const Row>(rows).first(c), 3, 1000, false, 1,
                               rt::AdaptiveTimingSample::Clean);
        std::array<Outcome, 12> outcomes{};
        for (std::uint32_t r = 0; r < c; ++r) {
            const bool cut = !partial.empty() && partial[r];
            outcomes[r]    = Outcome{.evidence  = &evidence_[r],
                                     .extent    = decision.arm,
                                     .depth     = 0,
                                     .committed = true,
                                     .complete  = !cut};
        }
        controller_.resolve(seconds >= 0.0 ? seconds : 0.010 * (1 + decision.arm),
                            rt::AdaptiveTimingSample::Clean,
                            std::span<const Outcome>(outcomes).first(c));
        return decision;
    }

    Controller& controller() { return controller_; }

    Evidence& evidence(std::uint32_t row) { return evidence_[row]; }

private:
    Controller controller_;
    std::vector<Evidence> evidence_;
};

// A positive publication cut inside the walk ends the block without pricing the shape or earning
// credit; the complete round before it stays a provisional singleton.
void test_partial_publication() {
    Direct direct(2);
    const rt::ChainDecision first = direct.step(1, 0.010);
    expect(first.arm == 2 && first.role == rt::ChainRole::Anchor, "the first anchor is M = K2");
    const std::array<bool, 1> cut{true};
    direct.step(1, 0.100, cut);
    const auto& events = direct.controller().trace().events;
    expect((events & rt::kChainEventBlockCut) != 0 && (events & rt::kChainEventSlowBase) == 0,
           "a partial round cuts the block without raising the base");
    std::array<Row, 1> rows{Row{.evidence = &direct.evidence(0), .cap = 3}};
    static_cast<void>(
        direct.controller().choose(rows, 3, 1000, false, 1, rt::AdaptiveTimingSample::Clean));
    const auto& trace = direct.controller().trace();
    expect(trace.sources[2] == rt::ChainPriceSource::Singleton,
           "the complete round stays a provisional singleton");
    expect_near(trace.seconds[2], 0.010, 1e-12, "the partial round never enters the price");
    expect_near(trace.audit_credit, rt::kChainCreditShare * 0.010, 1e-12,
                "only the complete round earns credit");
    expect(trace.length == 2, "the next block keeps the base length");
}

// In a mixed batch the complete row is a trial, the cut row only ages and the round is unpriced.
void test_mixed_partial_batch() {
    Direct direct(2);
    const std::array<bool, 2> cut{false, true};
    direct.step(2, 0.010, cut);
    expect(direct.evidence(0).common[0].trials > 0.0F, "the complete row teaches acceptance");
    expect(direct.evidence(1).common[0].trials == 0.0F, "the cut row adds no trial");
    expect(direct.controller().trace().audit_credit == 0.0 &&
               (direct.controller().trace().events & rt::kChainEventBlockCut) != 0,
           "a mixed round earns nothing and cuts its block");
}

// Runs until the next audit starts and returns its arm and length.
std::pair<std::uint32_t, std::uint32_t> next_audit(Direct& direct, std::uint64_t limit) {
    for (std::uint64_t i = 0; i < limit; ++i) {
        std::array<Row, 1> rows{Row{.evidence = &direct.evidence(0), .cap = 3}};
        const rt::ChainDecision decision =
            direct.controller().choose(rows, 3, 1000, false, 1, rt::AdaptiveTimingSample::Clean);
        const auto& trace = direct.controller().trace();
        if (decision.role == rt::ChainRole::Audit && trace.position == 0) {
            return {decision.arm, trace.length};
        }
        std::array<Outcome, 1> outcome{Outcome{.evidence  = &direct.evidence(0),
                                               .extent    = decision.arm,
                                               .depth     = 0,
                                               .committed = true,
                                               .complete  = true}};
        direct.controller().resolve(0.010 * (1 + decision.arm), rt::AdaptiveTimingSample::Clean,
                                    outcome);
    }
    return {rt::kChainNoArm, 0};
}

// Resolves the pending first round of an audit and the rest of it until its last round, which a
// partial publication cuts when cut_last, or cuts it after the first round otherwise.
void interrupt_audit(Direct& direct, std::uint32_t arm, std::uint32_t length, bool cut_last) {
    std::array<Outcome, 1> outcome{Outcome{.evidence  = &direct.evidence(0),
                                           .extent    = arm,
                                           .depth     = 0,
                                           .committed = true,
                                           .complete  = true}};
    direct.controller().resolve(0.010 * (1 + arm), rt::AdaptiveTimingSample::Clean, outcome);
    if (!cut_last) {
        direct.controller().interrupt();
        return;
    }
    for (std::uint32_t i = 1; i + 1 < length; ++i) { direct.step(1); }
    const std::array<bool, 1> cut{true};
    direct.step(1, -1.0, cut);
}

// A cut audit (a singleton by interruption, or a partial last round) stays owed: the next funded
// audit returns to the same arm at the same length instead of rotating it to the back.
void test_owed_audit() {
    for (const bool cut_last : {false, true}) {
        Direct direct(1);
        const auto [arm, length] = next_audit(direct, 20000);
        expect(length >= 2, "an audit was funded");
        if (length < 2) { return; }
        interrupt_audit(direct, arm, length, cut_last);
        const auto [again, again_length] = next_audit(direct, 20000);
        expect(again == arm && again_length == length,
               cut_last ? "a partial last round leaves the audit owed"
                        : "an interrupted audit stays first in the owed order");
    }
}

double best_fixed(const World& world, std::uint32_t ceiling, std::uint32_t c, double p) {
    double best = 0.0;
    for (std::uint32_t k = 0; k <= ceiling; ++k) {
        double y = 0.0;
        double q = 1.0;
        for (std::uint32_t i = 0; i <= k; ++i) {
            y += q;
            q *= p;
        }
        best = std::max(best, c * y / world.seconds(k, c, 0));
    }
    return best;
}

// Independent seeds averaged by the closed-loop tests whose single runs are noise-sensitive.
constexpr std::uint64_t kClosedLoopSeeds = 8;

double window_rate(const Run& run, std::size_t rounds) {
    double tokens  = 0.0;
    double seconds = 0.0;
    for (std::size_t i = run.times.size() - rounds; i < run.times.size(); ++i) {
        tokens += run.published[i];
        seconds += run.times[i];
    }
    return tokens / seconds;
}

// Stationary geometric acceptance over a linear-in-columns price, a price step beyond 32
// verified columns and price scaling.
void test_stationary() {
    struct Case {
        double fixed_ms;
        double column_ms;
        double p;
        std::uint32_t c;
        std::uint32_t ceiling;
        bool step;
    };

    const std::array cases{
        Case{6.0, 0.25, 0.85, 1, 7, false},  Case{6.0, 0.25, 0.85, 4, 7, false},
        Case{6.0, 0.50, 0.70, 8, 7, false},  Case{6.0, 0.50, 0.60, 12, 7, false},
        Case{8.0, 1.20, 0.60, 12, 3, false}, Case{8.0, 0.40, 0.75, 4, 3, false},
        Case{6.0, 0.30, 0.80, 4, 7, true},   Case{6.0, 0.30, 0.80, 8, 7, true},
        Case{5.0, 2.00, 0.40, 12, 7, false},
    };
    for (const Case& test : cases) {
        for (const double scale : {1.0, 0.3, 3.0}) {
            const World world{
                .seconds =
                    [test, scale](std::uint32_t k, std::uint32_t c, std::uint64_t) {
                        const double columns = static_cast<double>(c) * (k + 1);
                        double ms            = test.fixed_ms + test.column_ms * columns;
                        if (test.step && columns > 32) { ms *= 1.4; }
                        return scale * ms * 1e-3;
                    },
                .accept = [test](std::uint32_t, std::uint32_t, std::uint64_t) { return test.p; },
                .noise  = 0.02};
            Loop loop(test.ceiling, test.c, 11);
            Run run;
            loop.run(world, test.c, 4096, run);
            const double best      = best_fixed(world, test.ceiling, test.c, test.p);
            const double rate      = window_rate(run, 1024);
            const std::string name = "stationary C" + std::to_string(test.c) + " p" +
                                     std::to_string(test.p) + " x" + std::to_string(scale);
            expect(rate >= 0.97 * best, name + " final 1024 rounds within 3% of best fixed (" +
                                            std::to_string(rate / best) + ")");
        }
    }
}

// Credit bounds: audit time at most beta of eligible time plus one long block; coverage of every
// legal arm.
void test_credit_and_coverage() {
    const World world{.seconds = [](std::uint32_t k, std::uint32_t c,
                                    std::uint64_t) { return (6.0 + 0.3 * c * (k + 1)) * 1e-3; },
                      .accept  = [](std::uint32_t, std::uint32_t, std::uint64_t) { return 0.8; },
                      .noise   = 0.02};
    Loop loop(7, 4, 3);
    Run run;
    loop.run(world, 4, 20000, run);
    double audit     = 0.0;
    double challenge = 0.0;
    double longest   = 0.0;
    std::array<bool, 8> seen{};
    for (std::size_t i = 0; i < run.times.size(); ++i) {
        if (run.roles[i] == rt::ChainRole::Audit) { audit += run.times[i]; }
        if (run.roles[i] == rt::ChainRole::Challenge) { challenge += run.times[i]; }
        longest           = std::max(longest, run.times[i]);
        seen[run.arms[i]] = true;
    }
    expect(audit <= rt::kChainCreditShare * run.seconds + rt::kChainLongRounds * longest,
           "audit time within beta W + D");
    expect(challenge <= rt::kChainCreditShare * run.seconds / std::sqrt(rt::kChainHysteresis) +
                            rt::kChainSlowBaseRounds * longest,
           "funded challenge time within beta W / sqrt(epsilon) + D");
    expect(std::ranges::all_of(seen, [](bool s) { return s; }), "every legal arm is covered");
}

// A K0 lock under rejections recovers once drafts become good.
void test_k0_recovery() {
    const World world{.seconds = [](std::uint32_t k, std::uint32_t c,
                                    std::uint64_t) { return (6.0 + 0.3 * c * (k + 1)) * 1e-3; },
                      .accept  = [](std::uint32_t, std::uint32_t,
                                    std::uint64_t round) { return round < 2000 ? 0.0 : 0.9; },
                      .noise   = 0.02};
    Loop loop(7, 4, 5);
    Run run;
    loop.run(world, 4, 2000, run);
    expect(window_rate(run, 512) >= 0.97 * best_fixed(world, 7, 4, 0.0), "K0 under rejection");
    loop.run(world, 4, 6000, run);
    const auto recovered = std::find_if(run.arms.begin() + 2000, run.arms.end(),
                                        [](std::uint32_t arm) { return arm >= 3; });
    expect(recovered != run.arms.end(), "drafting resumes after good drafts return");
    std::cerr << "k0 recovery: first K>=3 after " << (recovered - run.arms.begin() - 2000)
              << " rounds\n";
    expect(window_rate(run, 1024) >= 0.97 * best_fixed(world, 7, 4, 0.9),
           "recovered throughput within 3% of best fixed");
}

// A price crossover (Nano-like): cheap drafting, then expensive drafting where K0 wins.
void test_crossover() {
    const std::array<double, 4> cheap{9.5, 16.5, 18.0, 24.0};
    const std::array<double, 4> dear{13.5, 30.0, 50.0, 56.0};
    const World world{
        .seconds = [&](std::uint32_t k, std::uint32_t,
                       std::uint64_t round) { return (round < 1500 ? cheap[k] : dear[k]) * 1e-3; },
        .accept  = [](std::uint32_t hop, std::uint32_t,
                      std::uint64_t) { return std::array{0.67, 0.58, 0.50}[hop - 1]; },
        .noise   = 0.10};
    Loop loop(3, 12, 9);
    Run run;
    loop.run(world, 12, 4500, run);
    double best_dear = 0.0;
    for (std::uint32_t k = 0; k <= 3; ++k) {
        double y = 1.0;
        double q = 1.0;
        for (std::uint32_t i = 0; i < k; ++i) {
            q *= std::array{0.67, 0.58, 0.50}[i];
            y += q;
        }
        best_dear = std::max(best_dear, 12.0 * y / (dear[k] * 1e-3));
    }
    const auto reference =
        std::find(run.roles.begin() + 1500, run.roles.end(), rt::ChainRole::Reference);
    expect(reference != run.roles.end(), "a sustained drafting slowdown runs a K0 reference check");
    std::cerr << "crossover: reference check " << (reference - run.roles.begin() - 1500)
              << " rounds after the price step\n";
    const double rate = window_rate(run, 1024);
    std::cerr << "crossover: final window " << rate / best_dear << " of best fixed\n";
    expect(rate >= 0.95 * best_dear, "crossover settles within 5% of best fixed");
}

// Heavy-tailed round times (Nano C8 medians, host expert loads as isolated slow rounds): K1 leads
// K0 by about 9% in expectation. Slow rounds must not replace prices or send the batch to K0
// reference checks; confirmations of the arm in use cost nothing and are not limited.
// K1 priced just above the K0 hold's probe gate: it costs 21 ms (K0 wins) until round 1000 and
// 16 ms after (K1 wins by about 10%). The hold's funded K1 challenge refreshes the stale price, so
// the batch returns to K1 instead of waiting for an audit.
void test_overpriced_k1_under_k0() {
    const std::array<double, 3> hops{0.67, 0.58, 0.50};
    const World world{
        .seconds =
            [](std::uint32_t k, std::uint32_t, std::uint64_t round) {
                return std::array{10.5, round < 1000 ? 21.0 : 16.0, 27.0, 34.0}[k] * 1e-3;
            },
        .accept = [&](std::uint32_t hop, std::uint32_t, std::uint64_t) { return hops[hop - 1]; },
        .noise  = 0.08};
    Loop loop(3, 8, 22);
    Run run;
    loop.run(world, 8, 4000, run);
    const double best = 8.0 * (1.0 + 0.67) / 16e-3;
    const double rate = window_rate(run, 1024);
    std::cerr << "overpriced K1: final window " << rate / best << " of best fixed\n";
    expect(rate >= 0.97 * best, "a stale K1 price under a K0 hold is measured again");
}

// A slow level shared by every width, as host expert misses move round time under a host-backed
// cache: K0's round time swings by exp(+-0.15) over 768 rounds and each drafting arm's by 1.4 times
// as much in log terms (its larger share of expert reads), while K0 stays the best fixed width by
// about 14%. A drafting price measured in a fast phase must not look cheap against K0's price in a
// slow one, nor a slow-phase measurement keep it dear: comparisons scale drafting prices by K0's
// move since they were measured. Comparing unscaled prices loses about 2% here.
void test_shared_level() {
    const std::array<double, 4> base_ms{13.5, 25.8, 35.7, 46.0};
    const std::array<double, 3> hops{0.67, 0.58, 0.50};
    constexpr double kAmplitude  = 0.15;
    constexpr double kElasticity = 1.4;
    constexpr double kPeriod     = 768.0;
    const auto level             = [](std::uint64_t round) {
        return kAmplitude * std::sin(2.0 * std::numbers::pi * static_cast<double>(round) / kPeriod);
    };
    const World world{
        .seconds =
            [&](std::uint32_t k, std::uint32_t, std::uint64_t round) {
                return base_ms[k] * std::exp((k == 0 ? 1.0 : kElasticity) * level(round)) * 1e-3;
            },
        .accept = [&](std::uint32_t hop, std::uint32_t, std::uint64_t) { return hops[hop - 1]; },
        .noise  = 0.08};
    constexpr std::uint64_t kRounds = 8 * 768;
    double best                     = 0.0;
    for (std::uint32_t k = 0; k <= 3; ++k) {
        double seconds = 0.0;
        for (std::uint64_t round = 0; round < kRounds; ++round) {
            seconds += world.seconds(k, 8, round);
        }
        double y = 1.0;
        double q = 1.0;
        for (std::uint32_t i = 0; i < k; ++i) {
            q *= hops[i];
            y += q;
        }
        best = std::max(best, 8.0 * y * static_cast<double>(kRounds) / seconds);
    }
    // Single runs vary by about +-1% with the timing noise, so the criterion is the mean of the
    // final-window ratio over independent seeds.
    double ratio = 0.0;
    for (std::uint64_t seed = 0; seed < kClosedLoopSeeds; ++seed) {
        Loop loop(3, 8, 23 + 101 * seed);
        Run run;
        loop.run(world, 8, kRounds, run);
        ratio += window_rate(run, 4 * 768) / best / kClosedLoopSeeds;
    }
    std::cerr << "shared level: mean final window " << ratio << " of best fixed\n";
    expect(ratio >= 0.985, "a shared slow level costs at most 1.5% against K0");
}

void test_spiky_timing() {
    const std::array<double, 4> median_ms{10.5, 16.0, 27.0, 34.0};
    const std::array<double, 3> hops{0.67, 0.58, 0.50};
    constexpr double kSpikeShare  = 0.12;
    constexpr double kSpikeFactor = 1.8;
    const World world{
        .seconds =
            [&](std::uint32_t k, std::uint32_t, std::uint64_t round) {
                std::mt19937_64 draw(round * 0x9E3779B97F4A7C15ULL + 17);
                const bool spike =
                    std::uniform_real_distribution<double>(0.0, 1.0)(draw) < kSpikeShare;
                return median_ms[k] * (spike ? kSpikeFactor : 1.0) * 1e-3;
            },
        .accept = [&](std::uint32_t hop, std::uint32_t, std::uint64_t) { return hops[hop - 1]; },
        .noise  = 0.08};
    double best = 0.0;
    for (std::uint32_t k = 0; k <= 3; ++k) {
        double y = 1.0;
        double q = 1.0;
        for (std::uint32_t i = 0; i < k; ++i) {
            q *= hops[i];
            y += q;
        }
        best = std::max(
            best, 8.0 * y / (median_ms[k] * (1.0 + kSpikeShare * (kSpikeFactor - 1.0)) * 1e-3));
    }
    // Single runs vary by several percent with the timing noise, so the criteria are means over
    // independent seeds.
    double ratio           = 0.0;
    double reference_share = 0.0;
    for (std::uint64_t seed = 0; seed < kClosedLoopSeeds; ++seed) {
        Loop loop(3, 8, 21 + 101 * seed);
        Run run;
        loop.run(world, 8, 6000, run);
        const auto references =
            std::count(run.roles.begin(), run.roles.end(), rt::ChainRole::Reference);
        ratio += window_rate(run, 2048) / best / kClosedLoopSeeds;
        reference_share += static_cast<double>(references) / static_cast<double>(run.roles.size()) /
                           kClosedLoopSeeds;
    }
    std::cerr << "spiky timing: mean final window " << ratio << " of best fixed, reference rounds "
              << reference_share << "\n";
    expect(ratio >= 0.97, "spiky timing settles within 3% of best fixed");
    expect(reference_share < 0.03, "isolated slow rounds rarely trigger K0 reference checks");
}

// One row driven directly at a chosen frontier and membership, every draft accepted or rejected,
// with a noise-free round time per arm.
class Probe {
public:
    explicit Probe(std::uint32_t ceiling) : controller_(1, 1 << 20), ceiling_(ceiling) {
        rt::chain_reset(evidence_, rt::AdaptiveDraftLaw::Greedy);
    }

    rt::ChainDecision round(std::int64_t frontier, std::uint64_t membership, bool accept,
                            const std::function<double(std::uint32_t)>& seconds) {
        const std::array<Row, 1> rows{Row{.evidence = &evidence_, .cap = ceiling_}};
        const rt::ChainDecision decision = controller_.choose(
            rows, ceiling_, frontier, false, membership, rt::AdaptiveTimingSample::Clean);
        const std::array<Outcome, 1> outcome{Outcome{.evidence  = &evidence_,
                                                     .extent    = decision.arm,
                                                     .depth     = accept ? decision.arm : 0,
                                                     .committed = true,
                                                     .complete  = true}};
        controller_.resolve(seconds(decision.arm), rt::AdaptiveTimingSample::Clean, outcome);
        return decision;
    }

    void replace_request() {
        controller_.interrupt();
        rt::chain_reset(evidence_, rt::AdaptiveDraftLaw::Greedy);
    }

    Controller& controller() { return controller_; }

private:
    Controller controller_;
    Evidence evidence_;
    std::uint32_t ceiling_;
};

// A cold cell has no price to rank: the first decisions are anchors, an excluded cold round runs
// M, and nothing divides by an unpriced round time (the sanitizer build traps on that).
void test_cold_choice() {
    Probe probe(7);
    const auto seconds            = [](std::uint32_t k) { return 0.010 * (1 + k); };
    const rt::ChainDecision first = probe.round(100, 1, false, seconds);
    expect(first.role == rt::ChainRole::Anchor && first.arm == 3,
           "a cold cell starts with the geometric anchor");
    expect(probe.controller().trace().ranked == rt::kChainNoArm,
           "a cold cell traces no ranked arm");
    const rt::ChainDecision second = probe.round(101, 1, false, seconds);
    expect(second.role == rt::ChainRole::Anchor, "the second cold decision is still an anchor");

    Controller excluded(1, 1 << 20);
    Evidence evidence;
    rt::chain_reset(evidence, rt::AdaptiveDraftLaw::Greedy);
    const std::array<Row, 1> rows{Row{.evidence = &evidence, .cap = 7}};
    const rt::ChainDecision decision =
        excluded.choose(rows, 7, 100, false, 1, rt::AdaptiveTimingSample::KvCopyOverlap);
    expect(decision.role == rt::ChainRole::Excluded && decision.arm == 3,
           "an excluded cold round runs M");
}

// A K0 hold built by one request never binds the next one, also in a band the new request only
// reaches later: rejected drafts hold K0 at frontier 1000, then a new request that accepts every
// draft grows from 490 into that band, where K1 (1.94 tokens per 15 ms) beats K0 (1 per 10 ms).
void test_hold_membership() {
    Probe probe(1);
    const auto seconds = [](std::uint32_t k) { return k == 0 ? 0.010 : 0.015; };
    for (int i = 0; i < 6; ++i) { static_cast<void>(probe.round(1000, 1, false, seconds)); }
    probe.replace_request();
    std::int64_t frontier    = 490;
    std::uint32_t k0_in_band = 0;
    bool drafted_in_band     = false;
    while (frontier < 600 && !drafted_in_band) {
        const rt::ChainDecision decision = probe.round(frontier, 2, true, seconds);
        if (frontier >= 512) {
            if (decision.arm == 0) {
                ++k0_in_band;
            } else {
                drafted_in_band = true;
            }
        }
        frontier += decision.arm + 1;
    }
    std::cerr << "hold membership: K0 rounds in the held band before drafting " << k0_in_band
              << "\n";
    expect(drafted_in_band && k0_in_band <= 2,
           "a previous request's K0 hold does not keep a new request at K0");
}

// A common 20% rise of every width's round time: a drafting price refreshed after the rise
// averages its old rounds at the new level, so K1's quote never falls back toward the old level.
void test_rebased_price() {
    Probe probe(1);
    constexpr std::uint64_t kStep = 3000;
    std::uint64_t round           = 0;
    const auto seconds            = [&](std::uint32_t k) {
        return (k == 0 ? 0.010 : 0.017) * (round >= kStep ? 1.2 : 1.0);
    };
    double lowest = 1.0;
    for (; round < 2 * kStep; ++round) {
        static_cast<void>(probe.round(12000, 1, false, seconds));
        const auto& trace = probe.controller().trace();
        if (round >= kStep + 256 && trace.sources[1] == rt::ChainPriceSource::Measured) {
            lowest = std::min(lowest, trace.seconds[1]);
        }
    }
    std::cerr << "rebased price: lowest K1 quote after the rise " << lowest * 1e3 << " ms\n";
    expect(lowest >= 0.95 * 0.017 * 1.2, "a refreshed price stays at the new level");
}

// Constant singleton churn rotates audits over every arm instead of repeating the one arm whose
// last audit was cut.
void test_churn_rotation() {
    Direct direct(1);
    for (int i = 0; i < 101; ++i) { static_cast<void>(direct.step(1)); }
    std::array<std::uint32_t, 4> audits{};
    for (int i = 0; i < 4899; ++i) {
        const rt::ChainDecision decision = direct.step(1);
        if (decision.role == rt::ChainRole::Audit) { ++audits[decision.arm]; }
        direct.controller().interrupt();
    }
    const auto audited =
        std::count_if(audits.begin(), audits.end(), [](std::uint32_t count) { return count > 0; });
    expect(audited >= 2, "singleton churn rotates audits");
}

// A long audit cut after 16 clean rounds keeps its clean prefix under the ordinary rules: one slow
// round cannot replace the price, which only a completed long audit may do unconditionally. The
// cut's price change reaches the trace with the next resolve.
void test_cut_long_audit() {
    Direct direct(1);
    std::uint32_t arm    = rt::kChainNoArm;
    std::uint32_t length = 0;
    for (int attempt = 0; attempt < 64 && length != 32; ++attempt) {
        std::tie(arm, length) = next_audit(direct, 200000);
        if (length == 32 || length == 0) { break; }
        const std::array<Outcome, 1> outcome{Outcome{.evidence  = &direct.evidence(0),
                                                     .extent    = arm,
                                                     .depth     = 0,
                                                     .committed = true,
                                                     .complete  = true}};
        direct.controller().resolve(0.010 * (1 + arm), rt::AdaptiveTimingSample::Clean, outcome);
        for (std::uint32_t i = 1; i < length; ++i) { static_cast<void>(direct.step(1)); }
    }
    expect(length == 32, "a 32-round audit was funded");
    if (length != 32) { return; }
    const double price = 0.010 * (1 + arm);
    for (std::uint32_t i = 0; i < 16; ++i) {
        const std::array<Outcome, 1> outcome{Outcome{.evidence  = &direct.evidence(0),
                                                     .extent    = arm,
                                                     .depth     = 0,
                                                     .committed = true,
                                                     .complete  = true}};
        if (i != 0) {
            const std::array<Row, 1> rows{Row{.evidence = &direct.evidence(0), .cap = 3}};
            static_cast<void>(direct.controller().choose(rows, 3, 1000, false, 1,
                                                         rt::AdaptiveTimingSample::Clean));
        }
        direct.controller().resolve(i == 15 ? 1.2 * price : price, rt::AdaptiveTimingSample::Clean,
                                    outcome);
    }
    direct.controller().interrupt();
    static_cast<void>(direct.step(1));
    const auto& trace = direct.controller().trace();
    expect((trace.prior_events & rt::kChainEventBlockCut) != 0 &&
               (trace.prior_events & rt::kChainEventPriceReplaced) == 0,
           "a cut long audit does not replace the price");
    expect(trace.update_arm == arm, "the cut's price update reaches the trace");
}

// A measured neighbor suggests prices for a new C without marking them measured.
void test_transfer() {
    const World world{.seconds = [](std::uint32_t k, std::uint32_t c,
                                    std::uint64_t) { return (6.0 + 0.3 * c * (k + 1)) * 1e-3; },
                      .accept  = [](std::uint32_t, std::uint32_t, std::uint64_t) { return 0.8; }};
    Loop loop(7, 8, 13);
    Run run;
    loop.run(world, 4, 600, run);
    loop.replace_requests();
    Run fresh;
    loop.step(world, 8, fresh);
    const auto& trace = loop.controller().trace();
    expect(trace.sources[trace.geometric] == rt::ChainPriceSource::Transferred,
           "M borrows a neighbor's price");
    expect(fresh.arms[0] == 1 && fresh.roles[0] == rt::ChainRole::Anchor,
           "with M suggested the first anchor is K1");
    loop.run(world, 8, 400, fresh);
    std::uint32_t measured = 0;
    for (std::uint32_t arm = 0; arm <= 7; ++arm) {
        measured += loop.controller().trace().sources[arm] == rt::ChainPriceSource::Measured;
    }
    expect(measured >= 2, "local measurements displace transfers");
}

// Changing C every 1, 2, 4 and 8 rounds stays legal and keeps every block within one cell.
void test_churn() {
    const World world{.seconds = [](std::uint32_t k, std::uint32_t c,
                                    std::uint64_t) { return (6.0 + 0.3 * c * (k + 1)) * 1e-3; },
                      .accept  = [](std::uint32_t, std::uint32_t, std::uint64_t) { return 0.75; },
                      .noise   = 0.05};
    for (const std::uint32_t hold : {1U, 2U, 4U, 8U}) {
        Loop loop(7, 12, 17);
        Run run;
        const std::array<std::uint32_t, 10> sweep{1, 2, 4, 6, 8, 10, 12, 8, 4, 2};
        for (int pass = 0; pass < 40; ++pass) {
            for (const std::uint32_t c : sweep) { loop.run(world, c, hold, run); }
        }
        expect(run.tokens > 0.0 && run.seconds > 0.0, "churn runs");
    }
}

// The bounded-sum change detector clears counts on a shared first-hop shift.
void test_change_detector() {
    std::array<Evidence, 12> lanes{};
    for (Evidence& evidence : lanes) {
        rt::chain_reset(evidence, rt::AdaptiveDraftLaw::Greedy);
        for (int i = 0; i < 60; ++i) { rt::chain_observe(evidence, 3, 3, 3U); }
    }
    Controller controller(12, 4096);
    std::array<Row, 12> rows{};
    std::array<Outcome, 12> outcomes{};
    for (std::size_t r = 0; r < 12; ++r) { rows[r] = Row{.evidence = &lanes[r], .cap = 3}; }
    const rt::ChainDecision decision =
        controller.choose(rows, 3, 100, false, 1, rt::AdaptiveTimingSample::Clean);
    for (std::size_t r = 0; r < 12; ++r) {
        outcomes[r] = Outcome{.evidence  = &lanes[r],
                              .extent    = decision.arm,
                              .depth     = 0,
                              .committed = true,
                              .complete  = true};
    }
    controller.resolve(0.01, rt::AdaptiveTimingSample::Clean, outcomes);
    expect((controller.trace().events & rt::kChainEventAcceptanceReset) != 0,
           "twelve simultaneous rejections after certain acceptance trip the detector");
    expect(lanes[0].common[0].trials <= 1.0F, "the detector cleared the old counts");
}

// preferred() is the ranking choose() traces, before and after prices exist, and changes nothing:
// a controller asked for it every round decides exactly like one that never is.
void test_preferred() {
    Controller asked(2, 4096);
    Controller silent(2, 4096);
    Evidence a;
    Evidence b;
    const std::array rows_a{Row{.evidence = &a, .cap = 2}};
    const std::array rows_b{Row{.evidence = &b, .cap = 2}};
    expect(asked.preferred(rows_a, 2, 100, false) == rt::kChainNoArm,
           "a shape without prices has no preferred arm");
    // K0 costs 1 ms and every draft 2 ms more, and no draft is accepted, so K0 wins.
    for (int round = 0; round < 400; ++round) {
        const std::uint32_t preferred = asked.preferred(rows_a, 2, 100, false);
        const rt::ChainDecision one =
            asked.choose(rows_a, 2, 100, false, 1, ninfer::runtime::AdaptiveTimingSample::Clean);
        const rt::ChainDecision two =
            silent.choose(rows_b, 2, 100, false, 1, ninfer::runtime::AdaptiveTimingSample::Clean);
        expect(one.arm == two.arm && one.role == two.role, "preferred() changed a decision");
        expect(preferred == asked.trace().ranked, "preferred() differs from the traced ranking");
        const double seconds = 1.0e-3 * (1.0 + 2.0 * one.arm);
        const std::array out_a{
            Outcome{.evidence = &a, .extent = one.arm, .committed = true, .complete = true}};
        const std::array out_b{
            Outcome{.evidence = &b, .extent = two.arm, .committed = true, .complete = true}};
        asked.resolve(seconds, ninfer::runtime::AdaptiveTimingSample::Clean, out_a);
        silent.resolve(seconds, ninfer::runtime::AdaptiveTimingSample::Clean, out_b);
    }
    expect(asked.preferred(rows_a, 2, 100, false) == 0, "K0 should rank best without acceptance");
}

void test_drafter_parking() {
    using rt::DrafterMove;
    using rt::DraftPreference;
    constexpr double kRound = 0.03125; // exact in binary, so the intervals end on known rounds
    const auto rounds       = [](double seconds) { return static_cast<int>(seconds / kRound); };
    // Feeds up to `limit` rounds and expects `move` on exactly the last one, or never for Keep.
    const auto expect_move = [](rt::DrafterParking& parking, bool resident,
                                DraftPreference preference, int limit, DrafterMove move,
                                std::string_view message) {
        for (int round = 1; round <= limit; ++round) {
            const DrafterMove want = round == limit ? move : DrafterMove::Keep;
            if (parking.observe(resident, preference, kRound) != want) {
                expect(false, message);
                return;
            }
        }
    };
    const int park    = rounds(rt::kDrafterParkSeconds);
    const int resume  = rounds(rt::kDrafterResumeSeconds);
    const int review  = rounds(rt::kDrafterFirstReviewSeconds);
    const int longest = rounds(rt::kDrafterLongestReviewSeconds);

    rt::DrafterParking parking;
    expect_move(parking, true, DraftPreference::Draft, 10 * park, DrafterMove::Keep,
                "a used drafter parked");
    expect_move(parking, true, DraftPreference::Zero, park - 1, DrafterMove::Keep,
                "the drafter parked early");
    expect_move(parking, true, DraftPreference::None, park, DrafterMove::Keep,
                "rounds without room counted toward parking");
    expect_move(parking, true, DraftPreference::Zero, 1, DrafterMove::Park,
                "rounds without room broke the K0 interval");

    expect_move(parking, false, DraftPreference::Draft, resume - 1, DrafterMove::Keep,
                "resumed early");
    expect_move(parking, false, DraftPreference::Zero, 1, DrafterMove::Keep, "resumed for K0");
    expect_move(parking, false, DraftPreference::Draft, resume, DrafterMove::Resume,
                "a K0 round did not restart the resume interval");

    expect_move(parking, true, DraftPreference::Zero, park, DrafterMove::Park,
                "a move did not restart the park interval");
    for (int interval = review; interval < 2 * longest; interval *= 2) {
        expect_move(parking, false, DraftPreference::Zero, interval, DrafterMove::Review,
                    "reviews that confirm K0 did not double their interval");
        expect_move(parking, true, DraftPreference::Zero, park, DrafterMove::Park,
                    "a review did not park again");
    }
    expect_move(parking, false, DraftPreference::Zero, longest, DrafterMove::Review,
                "the review interval outgrew its bound");
    expect_move(parking, true, DraftPreference::Draft, 2 * park, DrafterMove::Keep,
                "a used drafter parked after a review");
    expect_move(parking, true, DraftPreference::Zero, park, DrafterMove::Park,
                "the drafter did not park after a stretch of drafting");
    expect_move(parking, false, DraftPreference::Zero, review, DrafterMove::Review,
                "a review that brought drafting back kept the long interval");
    expect(parking.observe(true, DraftPreference::Zero, std::nan("")) == DrafterMove::Keep &&
               parking.observe(true, DraftPreference::Zero, -1.0) == DrafterMove::Keep,
           "an invalid duration moved the drafter");
}

// The controller and the parking policy in the loop a Program runs, over a batch of eight whose
// round times change once. Parked rounds take 5% less and a resume costs 20 ms.
struct ParkingWorld {
    std::array<double, 4> before; // round seconds per width until change_at
    std::array<double, 4> after;
    double change_at;
    double end;
};

struct ParkingRun {
    double parked_before = 0.0; // the share of service parked before the change
    double parked_after  = 0.0; // and after it
    double settled       = 0.0; // the end of the last parked round
    int parks            = 0;
};

ParkingRun run_parking(const ParkingWorld& world, std::uint64_t seed) {
    constexpr std::uint32_t kRows  = 8;
    constexpr std::uint32_t kLegal = 3;
    constexpr double kAcceptance   = 0.7;
    std::mt19937_64 random(seed);
    std::normal_distribution<double> noise(0.0, 0.08);
    std::bernoulli_distribution accept(kAcceptance);
    Controller chain(12, 131072);
    rt::DrafterParking parking;
    std::array<Evidence, kRows> evidence{};
    for (Evidence& row : evidence) { rt::chain_reset(row, rt::AdaptiveDraftLaw::Greedy); }
    ParkingRun run;
    bool resident       = true;
    bool resumed        = false;
    double now          = 0.0;
    double parked_early = 0.0;
    double parked_late  = 0.0;
    while (now < world.end) {
        std::array<Row, kRows> rows{};
        for (std::size_t r = 0; r < kRows; ++r) { rows[r] = {.evidence = &evidence[r], .cap = 3}; }
        std::uint32_t ranked = rt::kChainNoArm;
        if (!resident) {
            ranked = chain.preferred(rows, kLegal, 60000, false);
            for (Row& row : rows) { row.cap = 0; }
        }
        const std::uint32_t arm = chain
                                      .choose(rows, resident ? kLegal : 0, 60000, false, 1,
                                              rt::AdaptiveTimingSample::Clean)
                                      .arm;
        if (resident) { ranked = chain.trace().ranked; }
        const bool changed   = now >= world.change_at;
        const double seconds = (changed ? world.after : world.before).at(arm) *
                                   std::exp(noise(random)) * (resident ? 1.0 : 0.95) +
                               (resumed ? 0.02 : 0.0);
        std::array<Outcome, kRows> outcomes{};
        for (std::size_t r = 0; r < kRows; ++r) {
            std::uint32_t depth = 0;
            while (depth < arm && accept(random)) { ++depth; }
            outcomes[r] = {.evidence  = &evidence[r],
                           .extent    = arm,
                           .depth     = depth,
                           .committed = true,
                           .complete  = true};
        }
        chain.resolve(seconds, rt::AdaptiveTimingSample::Clean, outcomes);
        now += seconds;
        if (!resident) {
            (changed ? parked_late : parked_early) += seconds;
            run.settled = now;
        }
        const rt::DrafterMove move = parking.observe(
            resident, ranked == 0 ? rt::DraftPreference::Zero : rt::DraftPreference::Draft,
            seconds);
        if (move == rt::DrafterMove::Review) { chain.remeasure(); }
        resumed = move == rt::DrafterMove::Resume || move == rt::DrafterMove::Review;
        if (move == rt::DrafterMove::Park) { ++run.parks; }
        if (move != rt::DrafterMove::Keep) { resident = !resident; }
    }
    run.parked_before = parked_early / world.change_at;
    run.parked_after  = parked_late / (now - world.change_at);
    return run;
}

void test_parking_loop() {
    constexpr std::array kZeroWins{0.016, 0.034, 0.046, 0.060};
    constexpr std::array kDraftWins{0.016, 0.019, 0.024, 0.031};
    for (std::uint64_t seed = 1; seed <= 8; ++seed) {
        const std::string where = " (seed " + std::to_string(seed) + ")";
        const ParkingRun used   = run_parking(
            {.before = kDraftWins, .after = kDraftWins, .change_at = 50.0, .end = 100.0}, seed);
        expect(used.parks == 0, "the drafter parked while drafting clearly led" + where);
        // The change comes while the drafter is parked, when no round measures the new prices, so
        // only a review that measures drafting again can find it.
        const ParkingRun recovered = run_parking(
            {.before = kZeroWins, .after = kDraftWins, .change_at = 100.0, .end = 300.0}, seed);
        expect(recovered.parked_before > 0.8, "K0 led and the drafter was not parked" + where);
        expect(recovered.settled < 100.0 + rt::kDrafterLongestReviewSeconds + 5.0,
               "the first review after drafting became better did not bring it back" + where);
        const ParkingRun parked = run_parking(
            {.before = kDraftWins, .after = kZeroWins, .change_at = 50.0, .end = 300.0}, seed);
        expect(parked.parked_before == 0.0 && parked.parked_after > 0.85,
               "the drafter did not stay parked after K0 became better" + where);
    }
}

} // namespace

int main() {
    test_yield_matches_enumeration();
    test_single_row_fixture();
    test_anchor_fixture();
    test_room_and_compulsory();
    test_membership_interrupts();
    test_excluded_rounds();
    test_partial_publication();
    test_mixed_partial_batch();
    test_owed_audit();
    test_stationary();
    test_credit_and_coverage();
    test_k0_recovery();
    test_crossover();
    test_spiky_timing();
    test_overpriced_k1_under_k0();
    test_shared_level();
    test_cold_choice();
    test_hold_membership();
    test_rebased_price();
    test_churn_rotation();
    test_cut_long_audit();
    test_transfer();
    test_churn();
    test_change_detector();
    test_preferred();
    test_drafter_parking();
    test_parking_loop();
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "adaptive chain controller tests passed\n";
    return 0;
}
