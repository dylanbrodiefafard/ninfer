// Heterogeneous-stream simulator of the shared chain controller: a queue of requests of mixed
// content kinds served by S slots. A finished request is replaced by the next one (its evidence
// reset, the membership advanced), and the active count drains when the queue empties. Policies on
// the same queue, content and timing: the controller under test (include-path order as in
// sim.cpp), every fixed width, and a per-C table that knows the queue's average mix and the prices
// exactly (argmax_k C Y_mix(k) / p_C(k), the best static policy for an i.i.d. mix).
//
// Content: request tapes (pool.py) hold the widest width's accepted depths per round; width k's
// conditionals are a_kind(h) r_k(h), r_k(h) the forced width ratios pooled over every world given;
// acceptance is coupled across widths and policies (chain_sim::coupled_depth, hashed per request,
// round and hop).
// Timing: per measured C, the per-width median forced price and log spread over the worlds given
// (robust to one disturbed forced session) and the first world's residual tapes; prices are linear
// in C between measured C and the residual tapes come from the nearest measured C.
//
// Build (ninfer-builder, repository at /src):
//   g++ -O3 -std=c++20 -I/src/src -I/src/include
//       /src/tools/debug/adaptive_chain/sim/stream.cpp -o /tmp/chain_stream
// Run:
//   /tmp/chain_stream --pool POOL [--reps N] [--rho R] WORLD... -- SCENARIO...
// Timing uses the calibrated chain_sim::TimingShape; --rho overrides its shared share.
// SCENARIO: 'slots=S requests=N mix=kind:w,kind:w[/kind:w,...] [seed=X]'; each '/' starts the
// next equal share of the queue with another mix.

#include "runtime/generation/adaptive_chain.h"

#include "chain_sim.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace rt = ninfer::runtime;
using chain_sim::World;

constexpr std::uint32_t kMaxRows      = 12;
constexpr std::int64_t kContextTokens = std::int64_t{1} << 20;
// The frontier passed to the controller: a 4096-token prompt plus a typical decode position (the
// pool's tapes do not carry prompts; one length band suffices for these streams).
constexpr std::int64_t kFrontierTokens = 4096 + 512;

// One measured C: per-width prices, spreads, residual tapes and pooled hop counts.
struct PriceSet {
    std::uint32_t c = 0;
    std::vector<double> price_seconds, log_spread;
    std::vector<std::vector<double>> residuals;
    std::vector<std::vector<chain_sim::HopCount>> hops;
};

struct Kind {
    std::string name;
    std::vector<double> conditional; // a_kind(h), h = 1..kmax
    std::vector<std::vector<std::uint32_t>> tapes;
};

struct Model {
    std::uint32_t kmax = 0;
    std::vector<PriceSet> prices; // ascending c
    std::vector<Kind> kinds;
    std::vector<std::vector<double>> ratio; // r_k(h)
    chain_sim::TimingShape timing;

    [[nodiscard]] const PriceSet& nearest(std::uint32_t c) const {
        return *std::min_element(prices.begin(), prices.end(),
                                 [&](const PriceSet& a, const PriceSet& b) {
                                     return std::abs(static_cast<int>(a.c) - static_cast<int>(c)) <
                                            std::abs(static_cast<int>(b.c) - static_cast<int>(c));
                                 });
    }

    [[nodiscard]] double price(std::uint32_t c, std::uint32_t k) const {
        const PriceSet* lo = &prices.front();
        const PriceSet* hi = &prices.back();
        for (const PriceSet& p : prices) {
            if (p.c <= c) { lo = &p; }
            if (p.c >= c) {
                hi = &p;
                break;
            }
        }
        if (lo->c == hi->c) { return lo->price_seconds[k]; }
        const double f = static_cast<double>(c - lo->c) / static_cast<double>(hi->c - lo->c);
        return lo->price_seconds[k] * (1.0 - f) + hi->price_seconds[k] * f;
    }

    // Expected published tokens of one row of `kind` at width k.
    [[nodiscard]] double yield(const Kind& kind, std::uint32_t k) const {
        double survival = 1.0, tokens = 1.0;
        for (std::uint32_t h = 1; h <= k; ++h) {
            survival *= std::min(0.999, kind.conditional[h] * ratio[k][h]);
            tokens += survival;
        }
        return tokens;
    }
};

std::vector<PriceSet> merge_worlds(const std::vector<World>& worlds) {
    std::vector<PriceSet> sets;
    for (const World& w : worlds) {
        auto it =
            std::find_if(sets.begin(), sets.end(), [&](const PriceSet& p) { return p.c == w.c; });
        if (it == sets.end()) {
            sets.push_back(PriceSet{
                .c             = w.c,
                .price_seconds = {},
                .log_spread    = {},
                .residuals     = w.residuals,
                .hops          = std::vector<std::vector<chain_sim::HopCount>>(
                    w.kmax + 1, std::vector<chain_sim::HopCount>(w.kmax + 1, {0.0, 0.0}))});
            it = sets.end() - 1;
        }
        for (std::uint32_t k = 0; k <= w.kmax; ++k) {
            for (std::uint32_t h = 0; h <= w.kmax; ++h) {
                it->hops[k][h][0] += w.hops[k][h][0];
                it->hops[k][h][1] += w.hops[k][h][1];
            }
        }
    }
    const auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    for (PriceSet& p : sets) {
        const std::uint32_t kmax = static_cast<std::uint32_t>(p.residuals.size()) - 1;
        for (std::uint32_t k = 0; k <= kmax; ++k) {
            std::vector<double> prices, spreads;
            for (const World& w : worlds) {
                if (w.c == p.c) {
                    prices.push_back(w.price_seconds[k]);
                    spreads.push_back(w.log_spread[k]);
                }
            }
            p.price_seconds.push_back(median(prices));
            p.log_spread.push_back(median(spreads));
        }
    }
    std::sort(sets.begin(), sets.end(),
              [](const PriceSet& a, const PriceSet& b) { return a.c < b.c; });
    return sets;
}

void load_pool(Model& m, const std::string& path) {
    std::ifstream in(path);
    if (!in) { throw std::runtime_error("cannot open pool " + path); }
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream s(line);
        std::string tag, name;
        s >> tag >> name;
        if (tag == "kind") {
            std::uint32_t kmax = 0;
            s >> kmax;
            if (kmax != m.kmax) {
                throw std::runtime_error(path + ": pool ceiling differs from the worlds'");
            }
            Kind kind{.name = name, .conditional = std::vector<double>(kmax + 1, 0.0), .tapes = {}};
            for (std::uint32_t h = 1; h <= kmax; ++h) { s >> kind.conditional[h]; }
            m.kinds.push_back(std::move(kind));
        } else if (tag == "tape") {
            std::size_t n = 0;
            s >> n;
            std::vector<std::uint32_t> depths(n);
            for (std::uint32_t& d : depths) { s >> d; }
            auto it = std::find_if(m.kinds.begin(), m.kinds.end(),
                                   [&](const Kind& k) { return k.name == name; });
            if (it == m.kinds.end()) {
                throw std::runtime_error(path + ": tape before its kind " + name);
            }
            it->tapes.push_back(std::move(depths));
        }
        if (s.fail()) { throw std::runtime_error(path + ": malformed line: " + tag); }
    }
}

struct Scenario {
    std::string text;
    std::uint32_t slots = 4, requests = 200;
    std::vector<std::vector<double>> mixes; // weight per kind, one per queue share
    std::uint64_t seed = 1;
};

Scenario parse_scenario(const std::string& text, const Model& m) {
    Scenario sc;
    sc.text = text;
    std::istringstream s(text);
    std::string item;
    while (s >> item) {
        const auto eq = item.find('=');
        if (eq == std::string::npos) {
            throw std::runtime_error("scenario item without '=': " + item);
        }
        const std::string key = item.substr(0, eq), value = item.substr(eq + 1);
        if (key == "slots") {
            sc.slots = static_cast<std::uint32_t>(std::stoul(value));
        } else if (key == "requests") {
            sc.requests = static_cast<std::uint32_t>(std::stoul(value));
        } else if (key == "seed") {
            sc.seed = std::stoull(value);
        } else if (key == "mix") {
            std::istringstream shares(value);
            std::string share;
            while (std::getline(shares, share, '/')) {
                std::vector<double> weights(m.kinds.size(), 0.0);
                std::istringstream parts(share);
                std::string part;
                while (std::getline(parts, part, ',')) {
                    const auto colon = part.find(':');
                    const auto it =
                        std::find_if(m.kinds.begin(), m.kinds.end(), [&](const Kind& k) {
                            return k.name == part.substr(0, colon);
                        });
                    if (colon == std::string::npos || it == m.kinds.end()) {
                        throw std::runtime_error("unknown mix entry " + part);
                    }
                    weights[static_cast<std::size_t>(it - m.kinds.begin())] =
                        std::stod(part.substr(colon + 1));
                }
                sc.mixes.push_back(std::move(weights));
            }
        } else {
            throw std::runtime_error("unknown scenario key " + key);
        }
    }
    if (sc.mixes.empty() || sc.slots == 0 || sc.slots > kMaxRows) {
        throw std::runtime_error("scenario needs a mix and 1-12 slots: " + text);
    }
    return sc;
}

struct Request {
    std::uint32_t kind = 0, tape = 0;
    std::uint64_t id = 0;
};

std::vector<Request> build_queue(const Model& m, const Scenario& sc) {
    std::mt19937_64 rng(sc.seed);
    std::vector<Request> queue;
    for (std::uint32_t i = 0; i < sc.requests; ++i) {
        const std::vector<double>& weights =
            sc.mixes[std::size_t{i} * sc.mixes.size() / sc.requests];
        std::discrete_distribution<std::uint32_t> pick(weights.begin(), weights.end());
        const std::uint32_t kind = pick(rng);
        std::uniform_int_distribution<std::uint32_t> tape(
            0, static_cast<std::uint32_t>(m.kinds[kind].tapes.size()) - 1);
        queue.push_back(Request{.kind = kind, .tape = tape(rng), .id = std::uint64_t{i} + 1});
    }
    return queue;
}

struct Served {
    double tokens = 0.0, seconds = 0.0;
    std::vector<double> arm_seconds;

    [[nodiscard]] double rate() const { return tokens / seconds; }
};

enum class Policy : std::uint8_t { Controller, Table, Fixed };

// Serves the queue. `fixed` is the width of Policy::Fixed; `table` maps C to Policy::Table's width.
template <std::uint32_t MaxK>
Served serve(const Model& m, const Scenario& sc, Policy policy, std::uint32_t fixed,
             const std::vector<std::uint32_t>& table) {
    const std::vector<Request> queue = build_queue(m, sc);
    std::vector<rt::ChainEvidence<MaxK>> evidence(sc.slots);
    rt::ChainController<MaxK> controller(sc.slots, kContextTokens);

    struct Lane {
        bool active = false;
        Request request;
        std::size_t round = 0;
    };

    std::vector<Lane> lanes(sc.slots);
    std::size_t next         = 0;
    std::uint64_t membership = 1;
    const auto admit         = [&](std::uint32_t slot) {
        lanes[slot].active = next < queue.size();
        if (lanes[slot].active) {
            lanes[slot] = Lane{.active = true, .request = queue[next++], .round = 0};
            rt::chain_reset(evidence[slot], rt::AdaptiveDraftLaw::PLess);
        }
        ++membership;
    };
    for (std::uint32_t s = 0; s < sc.slots; ++s) { admit(s); }
    Served served{
        .tokens = 0.0, .seconds = 0.0, .arm_seconds = std::vector<double>(m.kmax + 1, 0.0)};
    std::vector<chain_sim::Timing> timings;
    for (const PriceSet& p : m.prices) {
        timings.emplace_back(p.price_seconds, p.log_spread, &p.residuals, m.timing, 0);
    }
    for (std::uint64_t i = 0;; ++i) {
        std::vector<std::uint32_t> active;
        for (std::uint32_t s = 0; s < sc.slots; ++s) {
            if (lanes[s].active) { active.push_back(s); }
        }
        if (active.empty()) { break; }
        const auto c = static_cast<std::uint32_t>(active.size());
        std::array<rt::ChainRow<MaxK>, kMaxRows> rows{};
        for (std::uint32_t r = 0; r < c; ++r) {
            rows[r] = {.evidence = &evidence[active[r]], .cap = m.kmax};
        }
        std::uint32_t arm = policy == Policy::Fixed ? fixed : table[c];
        if (policy == Policy::Controller) {
            arm = controller
                      .choose(std::span(rows).first(c), m.kmax, kFrontierTokens, false, membership,
                              rt::AdaptiveTimingSample::Clean)
                      .arm;
        }
        std::array<rt::ChainOutcome<MaxK>, kMaxRows> outcomes{};
        for (std::uint32_t r = 0; r < c; ++r) {
            Lane& lane       = lanes[active[r]];
            const Kind& kind = m.kinds[lane.request.kind];
            std::vector<double> own(m.kmax + 1, 0.0);
            for (std::uint32_t h = 1; h <= arm; ++h) {
                own[h] = kind.conditional[h] * m.ratio[arm][h];
            }
            const std::uint32_t depth = chain_sim::coupled_depth(
                kind.tapes[lane.request.tape][lane.round], arm, m.kmax, kind.conditional.data(),
                own.data(), [&](std::uint32_t h) {
                    return chain_sim::uniform(lane.request.id, lane.round, h, 0);
                });
            outcomes[r] = {.evidence  = &evidence[active[r]],
                           .extent    = arm,
                           .depth     = depth,
                           .committed = true,
                           .complete  = true};
            served.tokens += depth + 1.0;
            ++lane.round;
        }
        // The nearest measured C's tapes, scaled to the interpolated price at this C.
        const auto set       = static_cast<std::size_t>(&m.nearest(c) - m.prices.data());
        const double seconds = timings[set].seconds(arm, i, false) /
                               m.prices[set].price_seconds[arm] * m.price(c, arm);
        served.seconds += seconds;
        served.arm_seconds[arm] += seconds;
        if (policy == Policy::Controller) {
            controller.resolve(seconds, rt::AdaptiveTimingSample::Clean,
                               std::span(outcomes).first(c));
        }
        for (std::uint32_t r = 0; r < c; ++r) {
            const Lane& lane = lanes[active[r]];
            if (lane.round >= m.kinds[lane.request.kind].tapes[lane.request.tape].size()) {
                admit(active[r]);
            }
        }
    }
    return served;
}

template <std::uint32_t MaxK>
void report(const Model& m, const Scenario& base, int reps) {
    std::vector<double> average(m.kinds.size(), 0.0);
    for (const std::vector<double>& weights : base.mixes) {
        double total = 0.0;
        for (const double x : weights) { total += x; }
        for (std::size_t q = 0; q < weights.size(); ++q) {
            average[q] += weights[q] / total / static_cast<double>(base.mixes.size());
        }
    }
    std::vector<std::uint32_t> table(kMaxRows + 1, 0);
    for (std::uint32_t c = 1; c <= kMaxRows; ++c) {
        double best = 0.0;
        for (std::uint32_t k = 0; k <= m.kmax; ++k) {
            double y = 0.0;
            for (std::size_t q = 0; q < m.kinds.size(); ++q) {
                y += average[q] * m.yield(m.kinds[q], k);
            }
            if (c * y / m.price(c, k) > best) {
                best     = c * y / m.price(c, k);
                table[c] = k;
            }
        }
    }
    double log_controller = 0.0, log_table = 0.0, log_best = 0.0;
    std::vector<double> log_fixed(m.kmax + 1, 0.0), arm_share(m.kmax + 1, 0.0);
    for (int rep = 0; rep < reps; ++rep) {
        Scenario sc             = base;
        sc.seed                 = base.seed + 1000003ULL * static_cast<std::uint64_t>(rep);
        const Served controller = serve<MaxK>(m, sc, Policy::Controller, 0, table);
        log_controller += std::log(controller.rate()) / reps;
        for (std::uint32_t k = 0; k <= m.kmax; ++k) {
            arm_share[k] += controller.arm_seconds[k] / controller.seconds / reps;
        }
        log_table += std::log(serve<MaxK>(m, sc, Policy::Table, 0, table).rate()) / reps;
        double best = 0.0;
        for (std::uint32_t k = 0; k <= m.kmax; ++k) {
            const double rate = serve<MaxK>(m, sc, Policy::Fixed, k, table).rate();
            log_fixed[k] += std::log(rate) / reps;
            best = std::max(best, rate);
        }
        log_best += std::log(best) / reps;
    }
    std::printf("%-70s ctl/F %.3f ctl/table %.3f table/F %.3f | ctl %.0f tok/s\n",
                base.text.c_str(), std::exp(log_controller - log_best),
                std::exp(log_controller - log_table), std::exp(log_table - log_best),
                std::exp(log_controller));
    std::printf("    fixed:");
    for (std::uint32_t k = 0; k <= m.kmax; ++k) {
        std::printf(" k%u %.0f", k, std::exp(log_fixed[k]));
    }
    std::printf(" | table C1..12:");
    for (std::uint32_t c = 1; c <= kMaxRows; ++c) { std::printf(" %u", table[c]); }
    std::printf(" | ctl arms:");
    for (std::uint32_t k = 0; k <= m.kmax; ++k) { std::printf(" %.0f%%", 100.0 * arm_share[k]); }
    std::printf("\n");
}

int run_main(int argc, char** argv) {
    Model m;
    std::vector<World> worlds;
    std::vector<std::string> scenario_texts;
    std::string pool;
    int reps            = 4;
    bool scenarios_next = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value      = [&]() -> std::string {
            if (i + 1 >= argc) { throw std::runtime_error(arg + " needs a value"); }
            return argv[++i];
        };
        if (scenarios_next) {
            scenario_texts.push_back(arg);
        } else if (arg == "--") {
            scenarios_next = true;
        } else if (arg == "--pool") {
            pool = value();
        } else if (arg == "--rho") {
            m.timing.rho = std::stod(value());
        } else if (arg == "--reps") {
            reps = std::stoi(value());
        } else {
            worlds.push_back(chain_sim::load_world(arg));
        }
    }
    if (worlds.empty() || pool.empty() || reps < 1) {
        throw std::runtime_error(
            "usage: chain_stream --pool POOL [--reps N] [--rho R] WORLD... -- SCENARIO...");
    }
    m.kmax = worlds.front().kmax;
    for (const World& w : worlds) {
        if (w.kmax != m.kmax || w.residuals[0].empty()) {
            throw std::runtime_error(w.name + ": worlds need one ceiling and a K0 residual tape");
        }
    }
    m.prices = merge_worlds(worlds);
    load_pool(m, pool);
    // r_k(h) = rate_k(h) / rate_Kmax(h), pooled over every measured C.
    m.ratio.assign(m.kmax + 1, std::vector<double>(m.kmax + 1, 1.0));
    for (std::uint32_t h = 1; h <= m.kmax; ++h) {
        chain_sim::HopCount widest{0.0, 0.0};
        for (const PriceSet& p : m.prices) {
            widest[0] += p.hops[m.kmax][h][0];
            widest[1] += p.hops[m.kmax][h][1];
        }
        for (std::uint32_t k = h; k <= m.kmax; ++k) {
            chain_sim::HopCount count{0.0, 0.0};
            for (const PriceSet& p : m.prices) {
                count[0] += p.hops[k][h][0];
                count[1] += p.hops[k][h][1];
            }
            const double base = chain_sim::hop_rate(widest);
            if (base > 0.0 && count[0] > 0.0) { m.ratio[k][h] = chain_sim::hop_rate(count) / base; }
        }
    }
    for (const std::string& text : scenario_texts) {
        const Scenario sc = parse_scenario(text, m);
        if (m.kmax <= 3) {
            report<3>(m, sc, reps);
        } else {
            report<7>(m, sc, reps);
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run_main(argc, argv);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "chain_stream: %s\n", error.what());
        return 1;
    }
}
