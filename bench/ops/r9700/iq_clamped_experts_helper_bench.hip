// iq_clamped_experts_helper throughput on the R9700: per call (the Op's three launches replayed as
// one captured HIP graph, as the helper's round graphs run them), the time and the GB/s of the
// distinct record bytes it reads, against the device's 640 GB/s.
//
// One layer bank holds 192 distinct records of the codec pair (random bytes: every bit pattern is
// a valid code, and the values do not change the work). Each timed call uses one of kRouteSets
// route sets naming different experts, rotating between calls, so neither the L2 nor the 64 MiB
// last-level cache carries a call's records into the next. Routing modes:
//   uniform  E experts (--experts, default 6) at exactly T columns each: N = T tokens all route
//            slots 0..E-1 to the set's E experts (the prototype's layer at per-expert T).
//   routed   router-like decode or verification rounds: N = T tokens, six distinct experts per
//            token by Zipf-like popularity, the helper owning --owned percent of the experts (the
//            other entries inactive).
//
//   ninfer_iq_clamped_experts_helper_bench [--pairs iq1_m/iq1_m,iq2_xxs/iq2_xxs,...]
//       [--mode uniform|routed] [--experts E] [--owned P] [--tokens T ...]
#include "ninfer/ops/iq_clamped_experts_helper.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer::ops;

constexpr int kRouteSets    = 8;
constexpr int kIterations   = 48;
constexpr int kWarmupRounds = 3;
constexpr double kPeakGbps  = 640.0;

void hip_check(hipError_t status, const char* what) {
    if (status != hipSuccess) {
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(status));
    }
}

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t bytes) {
        hip_check(hipMalloc(&data_, std::max<std::size_t>(bytes, 1)), "hipMalloc");
    }
    ~DeviceBuffer() { static_cast<void>(hipFree(data_)); }
    DeviceBuffer(const DeviceBuffer&)            = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    template <class T>
    [[nodiscard]] T* as() const {
        return static_cast<T*>(data_);
    }

    void upload(const void* host, std::size_t bytes) const {
        hip_check(hipMemcpy(data_, host, bytes, hipMemcpyHostToDevice), "upload");
    }

private:
    void* data_ = nullptr;
};

// Pseudo-random words (splitmix64 of the index) over `words` U64 of `out`.
__global__ void fill_random(std::uint64_t* out, std::size_t words, std::uint64_t seed) {
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < words;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        std::uint64_t z = seed + 0x9E3779B97F4A7C15ULL * (i + 1);
        z               = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z               = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        out[i]          = z ^ (z >> 31);
    }
}

IqExpertCodec parse_codec(const std::string& name) {
    if (name == "iq1_m") { return IqExpertCodec::Iq1M; }
    if (name == "iq2_xxs") { return IqExpertCodec::Iq2Xxs; }
    if (name == "iq2_xs") { return IqExpertCodec::Iq2Xs; }
    throw std::invalid_argument("unknown codec " + name);
}

const char* codec_name(IqExpertCodec codec) {
    switch (codec) {
    case IqExpertCodec::Iq1M: return "IQ1_M";
    case IqExpertCodec::Iq2Xxs: return "IQ2_XXS";
    case IqExpertCodec::Iq2Xs: return "IQ2_XS";
    }
    return "?";
}

struct RouteSet {
    std::vector<std::int32_t> experts;
    std::vector<float> weights;
    std::size_t record_bytes = 0; // distinct record bytes the set reads
};

RouteSet uniform_set(int tokens, int experts, int set, IqExpertCodecPair pair) {
    RouteSet r;
    r.experts.assign(static_cast<std::size_t>(tokens) * kIqExpertRoutesPerToken, kIqHelperInactiveExpert);
    r.weights.assign(r.experts.size(), 0.25F);
    for (int t = 0; t < tokens; ++t) {
        for (int j = 0; j < experts; ++j) {
            r.experts[static_cast<std::size_t>(t) * kIqExpertRoutesPerToken + j] =
                (set * experts + j) % kIqExpertsPerLayer;
        }
    }
    r.record_bytes = static_cast<std::size_t>(experts) * static_cast<std::size_t>(iq_expert_record_bytes(pair));
    return r;
}

RouteSet routed_set(int tokens, int owned_percent, std::mt19937_64& rng, IqExpertCodecPair pair) {
    RouteSet r;
    std::vector<double> popularity(kIqExpertsPerLayer);
    std::vector<int> rank(kIqExpertsPerLayer);
    std::iota(rank.begin(), rank.end(), 0);
    std::shuffle(rank.begin(), rank.end(), rng);
    for (int e = 0; e < kIqExpertsPerLayer; ++e) { popularity[e] = 1.0 / (rank[e] + 4.0); }
    std::vector<bool> owned(kIqExpertsPerLayer);
    for (int e = 0; e < kIqExpertsPerLayer; ++e) {
        owned[e] = std::uniform_int_distribution<int>(0, 99)(rng) < owned_percent;
    }
    std::set<int> distinct;
    for (int t = 0; t < tokens; ++t) {
        std::vector<double> p = popularity;
        for (int j = 0; j < kIqExpertRoutesPerToken; ++j) {
            std::discrete_distribution<int> pick(p.begin(), p.end());
            const int e = pick(rng);
            p[e]        = 0.0;
            r.experts.push_back(owned[e] ? e : kIqHelperInactiveExpert);
            r.weights.push_back(0.25F);
            if (owned[e]) { distinct.insert(e); }
        }
    }
    r.record_bytes = distinct.size() * static_cast<std::size_t>(iq_expert_record_bytes(pair));
    return r;
}

int main_impl(int argc, char** argv) {
    std::vector<IqExpertCodecPair> pairs;
    std::string mode  = "uniform";
    int experts       = 6;
    int owned_percent = 100;
    std::vector<int> extents;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--pairs" && i + 1 < argc) {
            std::stringstream list(argv[++i]);
            std::string item;
            while (std::getline(list, item, ',')) {
                const auto slash = item.find('/');
                if (slash == std::string::npos) { throw std::invalid_argument("pair " + item); }
                pairs.push_back({parse_codec(item.substr(0, slash)), parse_codec(item.substr(slash + 1))});
            }
        } else if (arg == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (arg == "--experts" && i + 1 < argc) {
            experts = std::stoi(argv[++i]);
        } else if (arg == "--owned" && i + 1 < argc) {
            owned_percent = std::stoi(argv[++i]);
        } else if (arg == "--tokens" && i + 1 < argc) {
            extents.push_back(std::stoi(argv[++i]));
        } else {
            std::cerr << "usage: " << argv[0]
                      << " [--pairs iq1_m/iq1_m,...] [--mode uniform|routed] [--experts E]"
                         " [--owned P] [--tokens T ...]\n";
            return 2;
        }
    }
    if ((mode != "uniform" && mode != "routed") || experts < 1 || experts > kIqExpertRoutesPerToken) {
        throw std::invalid_argument("mode uniform|routed, experts 1..6");
    }
    if (pairs.empty()) {
        pairs = {{IqExpertCodec::Iq1M, IqExpertCodec::Iq1M},
                 {IqExpertCodec::Iq2Xxs, IqExpertCodec::Iq2Xxs},
                 {IqExpertCodec::Iq2Xs, IqExpertCodec::Iq2Xs}};
    }
    if (extents.empty()) { extents = {1, 2, 3, 4, 5, 6, 7, 8}; }

    int device = -1;
    int count  = 0;
    hip_check(hipGetDeviceCount(&count), "hipGetDeviceCount");
    for (int i = 0; i < count && device < 0; ++i) {
        hipDeviceProp_t prop{};
        hip_check(hipGetDeviceProperties(&prop, i), "hipGetDeviceProperties");
        if (std::string(prop.gcnArchName).rfind("gfx1201", 0) == 0) {
            device = i;
            std::printf("%s (%s)\n", prop.name, prop.gcnArchName);
        }
    }
    if (device < 0) { throw std::runtime_error("no gfx1201 device"); }
    hip_check(hipSetDevice(device), "hipSetDevice");
    hipStream_t stream = nullptr;
    hip_check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "hipStreamCreate");
    hipEvent_t start = nullptr;
    hipEvent_t stop  = nullptr;
    hip_check(hipEventCreate(&start), "hipEventCreate");
    hip_check(hipEventCreate(&stop), "hipEventCreate");

    std::mt19937_64 rng(20261129);
    for (const IqExpertCodecPair& pair : pairs) {
        const auto record_bytes = static_cast<std::size_t>(iq_expert_record_bytes(pair));
        const std::size_t stride =
            (record_bytes + kIqRecordAlignment - 1) / kIqRecordAlignment * kIqRecordAlignment;
        DeviceBuffer records(stride * kIqExpertsPerLayer);
        fill_random<<<1024, 256, 0, stream>>>(records.as<std::uint64_t>(),
                                             stride * kIqExpertsPerLayer / 8, rng());
        hip_check(hipGetLastError(), "fill_random");
        std::vector<std::uint64_t> table(kIqExpertsPerLayer);
        for (int e = 0; e < kIqExpertsPerLayer; ++e) {
            table[e] = reinterpret_cast<std::uint64_t>(records.as<std::uint8_t>()) + stride * e;
        }
        DeviceBuffer table_device(kIqExpertsPerLayer * sizeof(std::uint64_t));
        table_device.upload(table.data(), table.size() * sizeof(std::uint64_t));
        std::printf("\n%s/%s: record %zu bytes, mode %s\n", codec_name(pair.gate_up),
                    codec_name(pair.down), record_bytes, mode.c_str());

        for (const int t : extents) {
            const auto n = static_cast<std::size_t>(t);
            DeviceBuffer tokens(sizeof(std::int32_t));
            const std::int32_t count_value = t;
            tokens.upload(&count_value, sizeof(count_value));
            DeviceBuffer codes(n * kIqExpertHidden);
            DeviceBuffer scales(n * kIqActivationGroups * sizeof(float));
            fill_random<<<64, 256, 0, stream>>>(codes.as<std::uint64_t>(), n * kIqExpertHidden / 8, rng());
            hip_check(hipGetLastError(), "fill_random");
            const std::vector<float> scale_host(n * kIqActivationGroups, 1.0F / 127.0F);
            scales.upload(scale_host.data(), scale_host.size() * sizeof(float));
            DeviceBuffer y(n * kIqExpertHidden * sizeof(std::uint16_t));
            IqClampedExpertsHelperWorkspace workspace(t);

            std::vector<RouteSet> sets;
            std::vector<std::unique_ptr<DeviceBuffer>> set_experts;
            std::vector<std::unique_ptr<DeviceBuffer>> set_weights;
            std::vector<hipGraphExec_t> graphs;
            for (int s = 0; s < kRouteSets; ++s) {
                sets.push_back(mode == "uniform" ? uniform_set(t, experts, s, pair)
                                                 : routed_set(t, owned_percent, rng, pair));
                set_experts.push_back(std::make_unique<DeviceBuffer>(n * kIqExpertRoutesPerToken * 4));
                set_weights.push_back(std::make_unique<DeviceBuffer>(n * kIqExpertRoutesPerToken * 4));
                set_experts.back()->upload(sets.back().experts.data(), n * kIqExpertRoutesPerToken * 4);
                set_weights.back()->upload(sets.back().weights.data(), n * kIqExpertRoutesPerToken * 4);
                hipGraph_t graph = nullptr;
                hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "capture");
                iq_clamped_experts_helper(
                    IqClampedExpertsHelperArgs{
                        .tokens     = tokens.as<std::int32_t>(),
                        .max_tokens = t,
                        .x          = {.codes = codes.as<std::int8_t>(), .scales = scales.as<float>()},
                        .routes     = {.experts = set_experts.back()->as<std::int32_t>(),
                                       .weights = set_weights.back()->as<float>()},
                        .bank       = {.records = table_device.as<std::uint64_t>(), .codecs = pair},
                        .y          = y.as<std::uint16_t>()},
                    workspace, stream);
                hip_check(hipStreamEndCapture(stream, &graph), "capture end");
                hipGraphExec_t exec = nullptr;
                hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
                hip_check(hipGraphDestroy(graph), "graph destroy");
                graphs.push_back(exec);
            }
            for (int w = 0; w < kWarmupRounds; ++w) {
                for (hipGraphExec_t exec : graphs) { hip_check(hipGraphLaunch(exec, stream), "launch"); }
            }
            hip_check(hipEventRecord(start, stream), "record");
            std::size_t bytes = 0;
            for (int i = 0; i < kIterations; ++i) {
                hip_check(hipGraphLaunch(graphs[i % kRouteSets], stream), "launch");
                bytes += sets[i % kRouteSets].record_bytes;
            }
            hip_check(hipEventRecord(stop, stream), "record");
            hip_check(hipEventSynchronize(stop), "synchronize");
            float ms = 0.0F;
            hip_check(hipEventElapsedTime(&ms, start, stop), "elapsed");
            const double us   = 1000.0 * ms / kIterations;
            const double gbps = static_cast<double>(bytes) / kIterations / (us * 1e3);
            std::printf("  T=%-5d call %9.2f us  %6.1f GB/s  %5.1f%%  (%.1f MB of records)\n", t, us,
                        gbps, 100.0 * gbps / kPeakGbps,
                        static_cast<double>(bytes) / kIterations / 1e6);
            for (hipGraphExec_t exec : graphs) { hip_check(hipGraphExecDestroy(exec), "exec destroy"); }
        }
    }
    hip_check(hipEventDestroy(start), "event destroy");
    hip_check(hipEventDestroy(stop), "event destroy");
    hip_check(hipStreamDestroy(stream), "stream destroy");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return main_impl(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
