// Shared model of the trace-driven chain controller simulators (sim.cpp, stream.cpp): the world
// file written by extract.py, the coupled acceptance draw and the round-time model. README.md
// states each modelling assumption and the log analysis behind it.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace chain_sim {

// One (trials, successes) pair of hop counts.
using HopCount = std::array<double, 2>;

[[nodiscard]] inline double hop_rate(const HopCount& count) {
    return count[0] > 0.0 ? count[1] / count[0] : 0.0;
}

// One live campaign point (extract.py): forced prices, residual tapes and acceptance counts per
// width, the widest width's per-request accepted-depth tapes, and the live measurements.
struct World {
    std::string name, target, workload, law;
    std::uint32_t block = 0, c = 0, kmax = 0;
    std::int64_t prompt_tokens = 0;
    std::vector<double> price_seconds, log_spread, live_forced_rate;
    std::vector<std::vector<double>> residuals;    // [k]: standardized log round times
    std::vector<std::vector<HopCount>> hops;       // [k][h], h = 1..k
    std::vector<std::vector<std::uint32_t>> lanes; // Kmax accepted depths per round
    std::map<std::string, double> live_rate, live_role_share;
    std::vector<double> live_arm_share;
};

[[nodiscard]] inline World load_world(const std::string& path) {
    std::ifstream in(path);
    if (!in) { throw std::runtime_error("cannot open world " + path); }
    World w;
    w.name = path.substr(path.find_last_of('/') + 1);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream s(line);
        std::string tag;
        s >> tag;
        if (tag == "point") {
            s >> w.target >> w.workload >> w.law >> w.block >> w.c >> w.kmax >> w.prompt_tokens;
            const std::size_t widths = w.kmax + 1;
            w.price_seconds.assign(widths, 0.0);
            w.log_spread.assign(widths, 0.0);
            w.live_forced_rate.assign(widths, 0.0);
            w.residuals.assign(widths, {});
            w.hops.assign(widths, std::vector<HopCount>(widths, HopCount{0.0, 0.0}));
            w.live_arm_share.assign(widths, 0.0);
            continue;
        }
        if (w.kmax == 0 && tag != "point") {
            throw std::runtime_error(path + ": no point line first");
        }
        std::uint32_t k = 0;
        if (tag == "price") {
            s >> k;
            s >> w.price_seconds.at(k) >> w.log_spread.at(k) >> w.live_forced_rate.at(k);
        } else if (tag == "ztape") {
            std::size_t n = 0;
            s >> k >> n;
            w.residuals.at(k).resize(n);
            for (double& x : w.residuals[k]) { s >> x; }
        } else if (tag == "hop") {
            std::uint32_t h = 0;
            HopCount count{};
            s >> k >> h >> count[0] >> count[1];
            if (k <= w.kmax && h <= w.kmax) { w.hops[k][h] = count; }
        } else if (tag == "lane") {
            std::size_t n = 0;
            s >> n;
            std::vector<std::uint32_t> depths(n);
            for (std::uint32_t& d : depths) { s >> d; }
            w.lanes.push_back(std::move(depths));
        } else if (tag == "live" || tag == "share") {
            std::string key;
            double value = 0.0;
            s >> key >> value;
            (tag == "live" ? w.live_rate : w.live_role_share)[key] = value;
        } else if (tag == "armshare") {
            double value = 0.0;
            s >> k >> value;
            if (k <= w.kmax) { w.live_arm_share[k] = value; }
        }
        if (s.fail()) { throw std::runtime_error(path + ": malformed line: " + tag); }
    }
    return w;
}

// SplitMix64 finalizer, and a uniform on [0, 1) hashed from four keys (common random numbers:
// every width and policy draws the same value for the same request, round and hop).
[[nodiscard]] inline std::uint64_t mix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

[[nodiscard]] inline double uniform(std::uint64_t a, std::uint64_t b, std::uint64_t c,
                                    std::uint64_t d) {
    constexpr double kTwoToMinus53 = 0x1.0p-53;
    return static_cast<double>(mix64(mix64(mix64(mix64(a) ^ b) ^ c) ^ d) >> 11U) * kTwoToMinus53;
}

// Accepted drafts of a width-`arm` round coupled to a Kmax tape round of depth `tape_depth`.
// Hop h's latent uniform is consistent with the tape: below the Kmax conditional on an accepted
// hop, above it on the first rejection, fresh beyond; the round accepts while that uniform is
// below the width's own conditional. widest[h] and own[h] are those conditionals, h = 1..arm.
template <typename Draw>
[[nodiscard]] std::uint32_t coupled_depth(std::uint32_t tape_depth, std::uint32_t arm,
                                          std::uint32_t kmax, const double* widest,
                                          const double* own, Draw&& draw) {
    std::uint32_t depth = 0;
    while (depth < arm) {
        const std::uint32_t h = depth + 1;
        const double v        = draw(h);
        const double a        = widest[h];
        double u              = v;
        if (h <= tape_depth) {
            u = a * v;
        } else if (h == tape_depth + 1 && tape_depth < kmax) {
            u = a + (1.0 - a) * v;
        }
        if (u >= std::min(own[h], 0.999)) { break; }
        ++depth;
    }
    return depth;
}

// Round seconds of width k at round i: the forced mean price times
// exp(spread_k (rho z_common(i) + sqrt(1 - rho^2) z_k(i))), normalized to mean one over 8192
// rounds. z_k is width k's own forced residual tape and z_common the K0 tape read backwards (its
// autocorrelation kept, decorrelated from every forward tape). `offset` shifts every tape (one
// replicate); the first round after a change of width costs 1 + switch_cost more.
class Timing {
public:
    Timing(std::vector<double> price_seconds, std::vector<double> log_spread,
           const std::vector<std::vector<double>>* residuals, double rho, double switch_cost,
           std::size_t offset)
        : price_(std::move(price_seconds)), spread_(std::move(log_spread)), residuals_(residuals),
          rho_(rho), switch_cost_(switch_cost), offset_(offset), norm_(price_.size(), 1.0) {
        if (residuals_->empty() || (*residuals_)[0].empty()) {
            throw std::runtime_error("timing needs the K0 residual tape");
        }
        constexpr std::size_t kNormRounds = 8192;
        for (std::size_t k = 0; k < price_.size(); ++k) {
            double sum = 0.0;
            for (std::size_t i = 0; i < kNormRounds; ++i) { sum += std::exp(log_factor(k, i)); }
            norm_[k] = sum / kNormRounds;
        }
    }

    [[nodiscard]] double seconds(std::size_t k, std::size_t round, bool switched) const {
        const double factor = std::exp(log_factor(k, round)) / norm_[k];
        return price_[k] * factor * (switched ? 1.0 + switch_cost_ : 1.0);
    }

private:
    [[nodiscard]] double log_factor(std::size_t k, std::size_t round) const {
        const std::vector<double>& common = (*residuals_)[0];
        const std::size_t back            = (round + 3 * offset_) % common.size();
        const double shared               = common[common.size() - 1 - back];
        const std::vector<double>& own    = (*residuals_)[k];
        const double mine                 = own.empty() ? 0.0 : own[(round + offset_) % own.size()];
        return spread_[k] * (rho_ * shared + std::sqrt(1.0 - rho_ * rho_) * mine);
    }

    std::vector<double> price_, spread_;
    const std::vector<std::vector<double>>* residuals_;
    double rho_, switch_cost_;
    std::size_t offset_;
    std::vector<double> norm_;
};

} // namespace chain_sim
