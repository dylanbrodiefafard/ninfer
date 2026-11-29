#pragma once

// Host helpers shared by the M0.6 GPU prototype benches (sm_120a CUDA and gfx1201 HIP): command
// lines, synthetic expert sets, the per-expert check against the m0_host.h reference, and the
// bandwidth summary against plan §8.1 exit criterion 4.

#include "m0_host.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace m0::bench {

// --name value options and bare --flags.
class Options {
public:
    Options(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            const std::string key = argv[i];
            if (key.rfind("--", 0) != 0) {
                throw std::invalid_argument("unexpected argument " + key);
            }
            if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
                values_[key.substr(2)] = argv[++i];
            } else {
                values_[key.substr(2)] = "";
            }
        }
    }

    [[nodiscard]] bool flag(const std::string& name) const { return values_.count(name) != 0; }

    [[nodiscard]] std::string text(const std::string& name, const std::string& fallback) const {
        const auto it = values_.find(name);
        return it == values_.end() ? fallback : it->second;
    }

    [[nodiscard]] long long integer(const std::string& name, long long fallback) const {
        const auto it = values_.find(name);
        if (it == values_.end()) { return fallback; }
        std::size_t used      = 0;
        const long long value = std::stoll(it->second, &used);
        if (used != it->second.size()) {
            throw std::invalid_argument("--" + name + ": not an integer");
        }
        return value;
    }

    [[nodiscard]] double real(const std::string& name, double fallback) const {
        const auto it = values_.find(name);
        if (it == values_.end()) { return fallback; }
        std::size_t used   = 0;
        const double value = std::stod(it->second, &used);
        if (used != it->second.size()) {
            throw std::invalid_argument("--" + name + ": not a number");
        }
        return value;
    }

    [[nodiscard]] std::vector<int> integers(const std::string& name,
                                            const std::vector<int>& fallback) const {
        const auto it = values_.find(name);
        if (it == values_.end()) { return fallback; }
        std::vector<int> out;
        std::size_t pos = 0;
        while (pos <= it->second.size()) {
            const std::size_t comma = it->second.find(',', pos);
            out.push_back(std::stoi(it->second.substr(pos, comma - pos)));
            if (comma == std::string::npos) { break; }
            pos = comma + 1;
        }
        return out;
    }

private:
    std::map<std::string, std::string> values_;
};

// One synthetic expert: GGUF matrices of its gate|up and down codecs and the packed record.
template <class GateUp, class Down>
struct Expert {
    GgufMatrix<typename GateUp::Block> gate;
    GgufMatrix<typename GateUp::Block> up;
    GgufMatrix<typename Down::Block> down;
    std::vector<std::uint8_t> record; // gate|up plane, then down plane
};

template <class GateUp, class Down>
Expert<GateUp, Down> make_expert(std::mt19937_64& rng) {
    Expert<GateUp, Down> e;
    e.gate                = random_matrix<typename GateUp::Block>(kInter, kGateUpKb, rng);
    e.up                  = random_matrix<typename GateUp::Block>(kInter, kGateUpKb, rng);
    e.down                = random_matrix<typename Down::Block>(kHidden, kDownKb, rng);
    e.record              = pack_gate_up<GateUp>(e.gate, e.up);
    const auto down_plane = pack_down<Down>(e.down);
    e.record.insert(e.record.end(), down_plane.begin(), down_plane.end());
    return e;
}

template <class GateUp>
constexpr std::size_t gate_up_plane_bytes() {
    return static_cast<std::size_t>(kGateUpTiles) * kGateUpKb * GateUp::kChunkBytes;
}

template <class Down>
constexpr std::size_t down_plane_bytes() {
    return static_cast<std::size_t>(kDownTiles) * kDownKb * Down::kChunkBytes;
}

// Accumulates verdicts of the same name over experts.
class VerdictSet {
public:
    void add(const Verdict& v) {
        for (Verdict& mine : verdicts_) {
            if (mine.what == v.what) {
                mine.checked += v.checked;
                mine.failures += v.failures;
                mine.worst = std::max(mine.worst, v.worst);
                return;
            }
        }
        verdicts_.push_back(v);
    }

    [[nodiscard]] bool print() const {
        bool ok = true;
        for (const Verdict& v : verdicts_) {
            print_verdict(v);
            ok = ok && v.ok();
        }
        return ok;
    }

private:
    std::vector<Verdict> verdicts_;
};

// Checks one expert's kernel outputs (token-major, `tokens` columns) against the reference.
template <class GateUp, class Down>
void check_expert(VerdictSet& set, const std::string& what, const Expert<GateUp, Down>& e,
                  const Activations& x, const GateUpOutputs& got, const std::vector<float>& y,
                  const std::vector<float>& weights) {
    const double gate_tol = fp32_accumulation_tolerance(2 * kHidden / kSubK);
    const double down_tol = fp32_accumulation_tolerance(2 * kInter / kSubK);
    {
        const std::vector<float> gate_w = dequantize(e.gate);
        const std::vector<float> up_w   = dequantize(e.up);
        const DotReference gate_ref     = reference_dot(gate_w, kInter, kHidden, x);
        const DotReference up_ref       = reference_dot(up_w, kInter, kHidden, x);
        for (const Verdict& v : check_gate_up(what, got, gate_ref, up_ref, gate_tol)) {
            set.add(v);
        }
    }
    const std::vector<float> down_w = dequantize(e.down);
    const Activations h             = down_inputs(got, x.tokens);
    const DotReference down_ref     = reference_dot(down_w, kHidden, kInter, h);
    set.add(check_dot(what + " down * route weight", y.data(), down_ref, down_tol, weights.data()));
}

// Median of `samples` (copied).
inline double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    const std::size_t n = samples.size();
    return n % 2 == 1 ? samples[n / 2] : 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
}

struct IqResult {
    std::string pair;
    int tokens;
    double layer_us;
    double gate_up_us;
    double down_us;
    double layer_bytes;
};

// Prints the measured layer rates and plan §8.1 exit criterion 4 for the IQ prototypes: at least
// 55% of `peak_gbps` at per-expert T = 1, and T = 2 and 3 within 15% of the T = 1 time.
inline bool print_iq_summary(const std::vector<IqResult>& results, double peak_gbps) {
    bool all_ok = true;
    std::printf(
        "\nExit criterion 4 (IQ experts): T=1 >= 55%% of %.0f GB/s; T=2,3 time <= 1.15 x T=1\n",
        peak_gbps);
    std::vector<std::string> pairs;
    for (const IqResult& r : results) {
        if (std::find(pairs.begin(), pairs.end(), r.pair) == pairs.end()) {
            pairs.push_back(r.pair);
        }
    }
    for (const std::string& pair : pairs) {
        const IqResult* t1 = nullptr;
        for (const IqResult& r : results) {
            if (r.pair == pair && r.tokens == 1) { t1 = &r; }
        }
        if (t1 == nullptr) { continue; }
        const double frac = t1->layer_bytes / (t1->layer_us * 1e-6) / (peak_gbps * 1e9);
        bool ok           = frac >= 0.55;
        std::printf("  %-22s T=1 %5.1f%% of peak %s", pair.c_str(), 100.0 * frac,
                    frac >= 0.55 ? "ok" : "LOW");
        for (const IqResult& r : results) {
            if (r.pair != pair || r.tokens == 1) { continue; }
            const double ratio = r.layer_us / t1->layer_us;
            const bool gated   = r.tokens == 2 || r.tokens == 3;
            if (gated) { ok = ok && ratio <= 1.15; }
            std::printf("  T=%d %.3fx%s", r.tokens, ratio,
                        gated ? (ratio <= 1.15 ? " ok" : " HIGH") : "");
        }
        std::printf("  -> %s\n", ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;
    }
    return all_ok;
}

} // namespace m0::bench
