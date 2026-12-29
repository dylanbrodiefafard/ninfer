// Trace-driven closed-loop simulator of the shared chain controller on single campaign points.
//
// Each world (extract.py) is one live point. The controller header under test comes first on the
// include path: the production src/ tree, or a candidate copy of
// runtime/generation/adaptive_chain.h in a directory given with -I before it. For each world and
// replicate it runs every forced width and the controller on the same content and timing (common
// random numbers), and reports the controller against the best simulated fixed width (F), the
// hindsight best width per 64 / 512 aligned rounds (H), the live point's measurements, role and
// arm time shares, and the loss against F attributed to each role.
//
// Content (--content):
//   coupled (default) round j of every width is coupled to the j-th Kmax tape round
//            (chain_sim::coupled_depth); width k's conditionals are a_k(h) = a_K(h) r_k(h), a_K
//            from this world's Kmax counts and r_k = rate_k / rate_K pooled over the other blocks
//            of the same point, so the forced-rate comparison is out of sample ('*' marks a
//            point with one block, in sample).
//   fresh    round j of width k accepts min(k, d_j): width-independent conditionals.
//   position the tape is replayed by token position: a round starting inside a Kmax round's
//            accepted span accepts what remains of it (continuing through censored rounds), the
//            substitution the review measured at +3.3% on an adaptive schedule.
//
// Build (ninfer-builder, repository at /src; prepend -I<candidate dir> to test a variant):
//   g++ -O3 -std=c++20 -I/src/src -I/src/include
//       /src/tools/debug/adaptive_chain/sim/sim.cpp -o /tmp/chain_sim
// Run:
//   /tmp/chain_sim [--reps N] [--rho R] [--elasticity E] [--own white|tape] [--switch S]
//                  [--content coupled|fresh|position] [--trace DIR] [--quiet] [--predict] WORLD...
// --rho, --elasticity and --own shape the timing model (chain_sim::TimingShape; the defaults are
// the calibrated fit) and --switch adds a first-round switch cost. --trace writes the controller's
// rounds as one chain log per world and replicate into DIR, for log_checks.py and the same
// analyses as live logs. --predict adds the controller's mean predicted tokens per round and panel
// price per width against the forced runs' realized values. Loss against F is charged per round
// at F's cost for the same round index, so rounds taken in slow phases are not blamed for the
// level.

#include "runtime/generation/adaptive_chain.h"

#include "chain_sim.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace rt = ninfer::runtime;
using chain_sim::World;

enum class Content : std::uint8_t { Coupled, Fresh, Position };

// The widest production ceiling (qwen4-35b-a3b DFlash2 K7) and the Engine's row bound.
constexpr std::uint32_t kMaxK                        = 7;
constexpr std::size_t kMaxWidths                     = kMaxK + 1;
constexpr std::size_t kRoles                         = 10;
constexpr std::array<const char*, kRoles> kRoleNames = {
    "use",     "anchor",    "learn",      "challenge", "audit",
    "confirm", "reference", "acceptance", "excluded",  "compulsory"};
constexpr std::uint32_t kMaxRows      = ninfer::kMaximumConcurrency;
constexpr std::int64_t kContextTokens = std::int64_t{1} << 20;

struct Options {
    int reps = 4;
    chain_sim::TimingShape timing;
    std::string trace_dir;
    Content content = Content::Coupled;
    bool quiet      = false;
    bool predict    = false;
};

// A world with its simulated conditionals a_k(h) (index [k][h], h = 1..k).
struct Point {
    World world;
    std::vector<std::vector<double>> conditional;
    bool in_sample = false;
};

// A lane's Kmax tape by token position (Content::Position).
class PositionTape {
public:
    PositionTape(const std::vector<std::uint32_t>& depths, std::uint32_t kmax)
        : depths_(&depths), kmax_(kmax), starts_(depths.size()) {
        std::int64_t position = 0;
        for (std::size_t i = 0; i < depths.size(); ++i) {
            starts_[i] = position;
            position += depths[i] + 1;
        }
        end_ = position;
    }

    [[nodiscard]] std::int64_t end() const { return end_; }

    [[nodiscard]] std::uint32_t accept(std::int64_t position, std::uint32_t arm) const {
        const auto it          = std::upper_bound(starts_.begin(), starts_.end(), position);
        auto i                 = static_cast<std::size_t>(it - starts_.begin()) - 1;
        std::int64_t remaining = static_cast<std::int64_t>((*depths_)[i]) - (position - starts_[i]);
        while (remaining < arm && (*depths_)[i] >= kmax_ && i + 1 < depths_->size()) {
            ++i;
            remaining += 1 + (*depths_)[i];
        }
        return static_cast<std::uint32_t>(std::clamp<std::int64_t>(remaining, 0, arm));
    }

private:
    const std::vector<std::uint32_t>* depths_;
    std::uint32_t kmax_;
    std::vector<std::int64_t> starts_;
    std::int64_t end_ = 0;
};

struct Run {
    double tokens = 0.0, seconds = 0.0;
    std::vector<float> round_tokens, round_seconds;
    std::vector<std::uint8_t> round_roles, round_arms; // the controller's rounds
    std::array<double, kRoles> role_seconds{}, role_tokens{};
    std::array<double, kMaxWidths> arm_seconds{}, predicted_tokens{}, panel_seconds{};
    std::size_t decisions = 0;

    [[nodiscard]] double rate() const { return tokens / seconds; }
};

// One policy over the world's lanes until the first lane exhausts its tape. forced: a fixed width,
// or negative for the controller. A non-null trace receives the controller's rounds as a chain log
// (session, start and batch records with the fields log_checks.py reads).
template <std::uint32_t MaxK>
Run simulate(const Point& point, const chain_sim::Timing& timing, int forced, Content content,
             std::uint64_t replicate, std::ostream* trace = nullptr) {
    const World& w = point.world;
    std::vector<PositionTape> tapes;
    for (std::uint32_t r = 0; r < w.c; ++r) {
        tapes.emplace_back(w.lanes[r % w.lanes.size()], w.kmax);
    }
    const auto law = w.law == "greedy" ? rt::AdaptiveDraftLaw::Greedy : rt::AdaptiveDraftLaw::PLess;
    std::vector<rt::ChainEvidence<MaxK>> evidence(w.c);
    for (auto& e : evidence) { rt::chain_reset(e, law); }
    rt::ChainController<MaxK> controller(w.c, kContextTokens);
    std::vector<std::int64_t> token_position(w.c, 0);
    std::vector<std::size_t> round(w.c, 0);
    Run run;
    std::optional<std::uint32_t> previous;
    if (trace != nullptr) {
        *trace << R"({"type":"session","version":3})" << '\n'
               << R"({"type":"start","lanes":)" << w.c << R"(,"ceiling":)" << w.kmax << "}\n";
    }
    for (std::size_t i = 0;; ++i) {
        for (std::uint32_t r = 0; r < w.c; ++r) {
            const std::vector<std::uint32_t>& tape = w.lanes[r % w.lanes.size()];
            const bool done = content == Content::Position ? token_position[r] >= tapes[r].end()
                                                           : round[r] >= tape.size();
            if (done) { return run; }
        }
        std::array<rt::ChainRow<MaxK>, kMaxRows> rows{};
        for (std::uint32_t r = 0; r < w.c; ++r) {
            rows[r] = {.evidence = &evidence[r], .cap = w.kmax};
        }
        auto arm               = static_cast<std::uint32_t>(forced);
        auto role              = rt::ChainRole::Use;
        std::uint64_t block    = 0;
        std::uint32_t position = 0;
        rt::ChainTrace<MaxK> panel{};
        if (forced < 0) {
            const std::int64_t frontier =
                w.prompt_tokens + *std::max_element(token_position.begin(), token_position.end());
            const rt::ChainDecision decision =
                controller.choose(std::span(rows).first(w.c), w.kmax, frontier, false, 1,
                                  rt::AdaptiveTimingSample::Clean);
            arm                 = decision.arm;
            role                = decision.role;
            const auto& decided = controller.trace();
            for (std::uint32_t k = 0; k <= w.kmax; ++k) {
                run.predicted_tokens[k] += decided.tokens[k];
                run.panel_seconds[k] += decided.seconds[k];
            }
            block    = decided.block;
            position = decided.position;
            panel    = decided;
            ++run.decisions;
        }
        std::array<rt::ChainOutcome<MaxK>, kMaxRows> outcomes{};
        double round_tokens = 0.0;
        for (std::uint32_t r = 0; r < w.c; ++r) {
            const std::vector<std::uint32_t>& tape = w.lanes[r % w.lanes.size()];
            std::uint32_t depth                    = 0;
            if (content == Content::Position) {
                depth = tapes[r].accept(token_position[r], arm);
            } else if (content == Content::Fresh) {
                depth = std::min(arm, tape[round[r]]);
            } else {
                depth = chain_sim::coupled_depth(
                    tape[round[r]], arm, w.kmax, point.conditional[w.kmax].data(),
                    point.conditional[arm].data(),
                    [&](std::uint32_t h) { return chain_sim::uniform(replicate, r, round[r], h); });
            }
            ++round[r];
            token_position[r] += depth + 1;
            round_tokens += depth + 1.0;
            outcomes[r] = {.evidence  = &evidence[r],
                           .extent    = arm,
                           .depth     = depth,
                           .committed = true,
                           .complete  = true};
        }
        const double seconds = timing.seconds(arm, i, previous && *previous != arm);
        previous             = arm;
        if (forced < 0) {
            controller.resolve(seconds, rt::AdaptiveTimingSample::Clean,
                               std::span(outcomes).first(w.c));
            if (trace != nullptr) {
                *trace << R"({"type":"batch","batch":)" << i + 1 << R"(,"c":)" << w.c
                       << R"(,"membership":1,"timing":"clean","discarded":false,"arm":)" << arm
                       << R"(,"role":")" << kRoleNames[static_cast<std::size_t>(role)]
                       << R"(","block":)" << block << R"(,"position":)" << position
                       << R"(,"seconds":)" << seconds << R"(,"published":)" << round_tokens
                       << R"(,"host_reads":0,"incumbent":)" << static_cast<int>(panel.incumbent)
                       << R"(,"events":)" << controller.trace().events << R"(,"prior_events":)"
                       << panel.prior_events << R"(,"tokens":[)";
                for (std::uint32_t k = 0; k <= w.kmax; ++k) {
                    *trace << (k ? "," : "") << panel.tokens[k];
                }
                *trace << R"(],"arm_seconds":[)";
                for (std::uint32_t k = 0; k <= w.kmax; ++k) {
                    *trace << (k ? "," : "") << panel.seconds[k];
                }
                *trace << R"(],"level_seconds":[)";
                for (std::uint32_t k = 0; k <= w.kmax; ++k) {
                    *trace << (k ? "," : "") << timing.level_seconds(k, i);
                }
                *trace << "]}\n";
            }
            run.round_roles.push_back(static_cast<std::uint8_t>(role));
            run.round_arms.push_back(static_cast<std::uint8_t>(arm));
        }
        run.round_tokens.push_back(static_cast<float>(round_tokens));
        run.round_seconds.push_back(static_cast<float>(seconds));
        run.tokens += round_tokens;
        run.seconds += seconds;
        run.role_seconds[static_cast<std::size_t>(role)] += seconds;
        run.role_tokens[static_cast<std::size_t>(role)] += round_tokens;
        run.arm_seconds[arm] += seconds;
    }
}

// Hindsight rate over windows of `window` aligned rounds: the zero of
// sum over windows of max_k (tokens_k - r seconds_k), by bisection (switch costs ignored).
double hindsight(const std::vector<Run>& forced, std::size_t window) {
    std::size_t rounds = forced[0].round_tokens.size();
    for (const Run& f : forced) { rounds = std::min(rounds, f.round_tokens.size()); }
    double lo = 0.0, hi = 0.0;
    for (const Run& f : forced) { hi = std::max(hi, 2.0 * f.rate()); }
    constexpr int kBisections = 60;
    for (int it = 0; it < kBisections; ++it) {
        const double rate = 0.5 * (lo + hi);
        double value      = 0.0;
        for (std::size_t a = 0; a < rounds; a += window) {
            const std::size_t b = std::min(rounds, a + window);
            double best         = -INFINITY;
            for (const Run& f : forced) {
                double v = 0.0;
                for (std::size_t i = a; i < b; ++i) {
                    v += f.round_tokens[i] - rate * f.round_seconds[i];
                }
                best = std::max(best, v);
            }
            value += best;
        }
        (value > 0.0 ? lo : hi) = rate;
    }
    return lo;
}

template <std::uint32_t MaxK>
void report(const Point& point, const Options& options) {
    const World& w = point.world;
    const int reps = options.reps;
    std::vector<double> forced_rate(w.kmax + 1, 0.0);
    double policy_rate = 0.0, log_ratio = 0.0, log_h64 = 0.0, log_h512 = 0.0;
    std::array<double, kRoles> role_share{}, role_loss{};
    std::array<double, kMaxWidths> arm_share{}, arm_loss{}, predicted{}, realized{}, panel{},
        forced_seconds{};
    for (int j = 0; j < reps; ++j) {
        const auto replicate = static_cast<std::uint64_t>(j);
        const chain_sim::Timing timing(w.price_seconds, w.log_spread, &w.residuals, options.timing,
                                       7919U * static_cast<std::size_t>(j));
        std::vector<Run> runs;
        double best        = 0.0;
        std::size_t best_k = 0;
        for (std::uint32_t k = 0; k <= w.kmax; ++k) {
            runs.push_back(
                simulate<MaxK>(point, timing, static_cast<int>(k), options.content, replicate));
            forced_rate[k] += runs.back().rate() / reps;
            if (runs.back().rate() > best) {
                best   = runs.back().rate();
                best_k = k;
            }
            realized[k] +=
                runs.back().tokens / static_cast<double>(runs.back().round_tokens.size()) / reps;
            forced_seconds[k] +=
                runs.back().seconds / static_cast<double>(runs.back().round_seconds.size()) / reps;
        }
        log_h64 += std::log(hindsight(runs, 64) / best) / reps;
        log_h512 += std::log(hindsight(runs, 512) / best) / reps;
        std::ofstream trace;
        if (!options.trace_dir.empty()) {
            const std::string stem = w.name.substr(0, w.name.rfind('.'));
            trace.open(options.trace_dir + "/" + stem + "_r" + std::to_string(j) + ".chain.jsonl");
            if (!trace) {
                throw std::runtime_error("cannot write a trace into " + options.trace_dir);
            }
            trace.precision(9);
        }
        const Run policy = simulate<MaxK>(point, timing, -1, options.content, replicate,
                                          trace.is_open() ? &trace : nullptr);
        if (trace.is_open() && !trace.flush()) { throw std::runtime_error("trace write failed"); }
        policy_rate += policy.rate() / reps;
        log_ratio += std::log(policy.rate() / best) / reps;
        for (std::size_t q = 0; q < kRoles; ++q) {
            role_share[q] += policy.role_seconds[q] / policy.seconds / reps;
        }
        // Level-neutral loss: each round against F's cost per token at the same round index
        // (the same timing draw), so rounds taken in slow phases are not charged for the level.
        const Run& f              = runs[best_k];
        const double f_tokens     = f.tokens / static_cast<double>(f.round_tokens.size());
        const double f_mean_round = f.seconds / static_cast<double>(f.round_seconds.size());
        for (std::size_t i = 0; i < policy.round_seconds.size(); ++i) {
            const double f_seconds = i < f.round_seconds.size() ? f.round_seconds[i] : f_mean_round;
            const double loss =
                (policy.round_seconds[i] - policy.round_tokens[i] * f_seconds / f_tokens) /
                policy.seconds / reps;
            role_loss[policy.round_roles[i]] += loss;
            arm_loss[policy.round_arms[i]] += loss;
        }
        for (std::uint32_t k = 0; k <= w.kmax; ++k) {
            arm_share[k] += policy.arm_seconds[k] / policy.seconds / reps;
            predicted[k] +=
                policy.predicted_tokens[k] / static_cast<double>(policy.decisions) / reps;
            panel[k] += policy.panel_seconds[k] / static_cast<double>(policy.decisions) / reps;
        }
    }
    const double live_f = *std::max_element(w.live_forced_rate.begin(), w.live_forced_rate.end());
    const auto live_new_it = w.live_rate.find("new");
    const double live_new  = live_new_it == w.live_rate.end() ? 0.0 : live_new_it->second;
    std::printf("%-44s%s sim new/F %.3f live new/F %.3f | sim new %.1f live new %.1f | H64/F %.3f "
                "H512/F %.3f\n",
                w.name.c_str(), point.in_sample ? "*" : " ", std::exp(log_ratio), live_new / live_f,
                policy_rate, live_new, std::exp(log_h64), std::exp(log_h512));
    if (options.quiet) { return; }
    std::printf("    forced sim/live:");
    for (std::uint32_t k = 0; k <= w.kmax; ++k) {
        std::printf(" k%u %.1f/%.1f", k, forced_rate[k], w.live_forced_rate[k]);
    }
    std::printf("\n    roles sim/live:");
    constexpr double kShownShare = 0.002;
    for (std::size_t q = 0; q < kRoles; ++q) {
        const auto it     = w.live_role_share.find(kRoleNames[q]);
        const double live = it == w.live_role_share.end() ? 0.0 : it->second;
        if (role_share[q] > kShownShare || live > kShownShare) {
            std::printf(" %s %.1f/%.1f%%", kRoleNames[q], 100.0 * role_share[q], 100.0 * live);
        }
    }
    std::printf("\n    loss vs F (same-round F cost) by role:");
    constexpr double kShownLoss = 0.0005;
    for (std::size_t q = 0; q < kRoles; ++q) {
        if (std::abs(role_loss[q]) > kShownLoss) {
            std::printf(" %s %+.2f%%", kRoleNames[q], 100.0 * role_loss[q]);
        }
    }
    std::printf(" | by arm:");
    for (std::uint32_t k = 0; k <= w.kmax; ++k) {
        std::printf(" k%u %+.2f%%", k, 100.0 * arm_loss[k]);
    }
    if (options.predict) {
        std::printf("\n    predicted/realized tokens per round, panel/forced price:");
        for (std::uint32_t k = 0; k <= w.kmax; ++k) {
            std::printf(" k%u %.3f/%.3f %.2f/%.2fms", k, predicted[k], realized[k], 1e3 * panel[k],
                        1e3 * forced_seconds[k]);
        }
    }
    std::printf("\n    arms sim/live:");
    for (std::uint32_t k = 0; k <= w.kmax; ++k) {
        std::printf(" k%u %.1f/%.1f%%", k, 100.0 * arm_share[k], 100.0 * w.live_arm_share[k]);
    }
    std::printf("\n");
}

// a_k(h): the world's Kmax conditional times the width ratio pooled over the other blocks of the
// same point (or over all of its blocks when it has only one).
void derive_conditionals(std::vector<Point>& points) {
    const auto same_point = [](const World& a, const World& b) {
        return a.target == b.target && a.workload == b.workload && a.law == b.law && a.c == b.c;
    };
    for (Point& point : points) {
        const World& w  = point.world;
        point.in_sample = std::none_of(points.begin(), points.end(), [&](const Point& o) {
            return same_point(o.world, w) && o.world.block != w.block;
        });
        std::vector<std::vector<chain_sim::HopCount>> pooled(
            w.kmax + 1,
            std::vector<chain_sim::HopCount>(w.kmax + 1, chain_sim::HopCount{0.0, 0.0}));
        for (const Point& other : points) {
            const World& o = other.world;
            if (!same_point(o, w) || (!point.in_sample && o.block == w.block)) { continue; }
            for (std::uint32_t k = 1; k <= w.kmax; ++k) {
                for (std::uint32_t h = 1; h <= k; ++h) {
                    pooled[k][h][0] += o.hops[k][h][0];
                    pooled[k][h][1] += o.hops[k][h][1];
                }
            }
        }
        point.conditional.assign(w.kmax + 1, std::vector<double>(w.kmax + 1, 0.0));
        for (std::uint32_t h = 1; h <= w.kmax; ++h) {
            point.conditional[w.kmax][h] = chain_sim::hop_rate(w.hops[w.kmax][h]);
        }
        for (std::uint32_t k = 1; k < w.kmax; ++k) {
            for (std::uint32_t h = 1; h <= k; ++h) {
                const double base  = chain_sim::hop_rate(pooled[w.kmax][h]);
                const double ratio = base > 0.0 ? chain_sim::hop_rate(pooled[k][h]) / base : 1.0;
                point.conditional[k][h] = std::min(1.0, point.conditional[w.kmax][h] * ratio);
            }
        }
    }
}

int run_main(int argc, char** argv) {
    Options options;
    std::vector<Point> points;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value      = [&]() -> std::string {
            if (i + 1 >= argc) { throw std::runtime_error(arg + " needs a value"); }
            return argv[++i];
        };
        if (arg == "--reps") {
            options.reps = std::stoi(value());
        } else if (arg == "--rho") {
            options.timing.rho = std::stod(value());
        } else if (arg == "--elasticity") {
            options.timing.elasticity = std::stod(value());
        } else if (arg == "--own") {
            const std::string v = value();
            if (v == "tape") {
                options.timing.own = chain_sim::OwnResidual::Tape;
            } else if (v == "white") {
                options.timing.own = chain_sim::OwnResidual::White;
            } else {
                throw std::runtime_error("unknown --own " + v);
            }
        } else if (arg == "--switch") {
            options.timing.switch_cost = std::stod(value());
        } else if (arg == "--trace") {
            options.trace_dir = value();
        } else if (arg == "--content") {
            const std::string v = value();
            if (v == "coupled") {
                options.content = Content::Coupled;
            } else if (v == "fresh") {
                options.content = Content::Fresh;
            } else if (v == "position") {
                options.content = Content::Position;
            } else {
                throw std::runtime_error("unknown --content " + v);
            }
        } else if (arg == "--quiet") {
            options.quiet = true;
        } else if (arg == "--predict") {
            options.predict = true;
        } else {
            World w = chain_sim::load_world(arg);
            if (w.lanes.empty() || w.residuals[0].empty()) {
                std::fprintf(stderr, "skipping %s: no Kmax lanes or K0 residual tape\n",
                             arg.c_str());
                continue;
            }
            if (w.kmax > kMaxK || w.c > kMaxRows) {
                throw std::runtime_error(arg +
                                         ": width or row count beyond the controller's bounds");
            }
            points.push_back(Point{.world = std::move(w), .conditional = {}, .in_sample = false});
        }
    }
    if (options.reps < 1) { throw std::runtime_error("--reps must be positive"); }
    derive_conditionals(points);
    for (const Point& point : points) {
        // The production Programs instantiate the controller at their ceiling: 3 (Nano MTP), 7.
        if (point.world.kmax <= 3) {
            report<3>(point, options);
        } else {
            report<kMaxK>(point, options);
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run_main(argc, argv);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "chain_sim: %s\n", error.what());
        return 1;
    }
}
