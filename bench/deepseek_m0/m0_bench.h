#pragma once

// Host helpers of the M0.6 Q5_K dense prototype bench (sm_120a CUDA): command lines, verdicts
// accumulated over matrices, and the median of timing samples.

#include "m0_host.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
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

// Median of `samples` (copied).
inline double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    const std::size_t n = samples.size();
    return n % 2 == 1 ? samples[n / 2] : 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
}

} // namespace m0::bench
