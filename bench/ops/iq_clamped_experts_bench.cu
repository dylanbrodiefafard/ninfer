// Benchmark of iq_clamped_experts (the DeepSeek-V4.1-Flash routed experts on the RTX 5090)
// through its public contract.
//
// Examples:
//   ./build/bench/ninfer_iq_clamped_experts_bench
//   ./build/bench/ninfer_iq_clamped_experts_bench --pairs iq1_m/iq1_m --per-expert 1,2,3,6
//   ./build/bench/ninfer_iq_clamped_experts_bench --prefill 4096 --pairs iq2_xs/iq2_xs
//   ./build/bench/ninfer_iq_clamped_experts_bench --mixed --pairs mxb3/mxb3,mxfp4/mxfp4
//
//   ./build/bench/ninfer_iq_clamped_experts_bench --mixed --pairs iq1_m/iq1_m+vq4b6/vq4b6
//   ./build/bench/ninfer_iq_clamped_experts_bench --draft --per-expert 1,5
//
// --mixed launches through the per-record codec schedule that marked packs use, the only one that
// takes MXFP4 records for the target's routing. There an item of --pairs may join several pairs
// with '+': expert e then has pair e mod their number, so a decode call launches several codecs.
//
// --draft times the draft model's calls instead: MXFP4 records, 64 experts and three routes per
// token.
//
// Decode (--per-expert, default 1,2,3,6): six experts (three with --draft) at exactly T columns
// each (every token routes to the same ones), the per-expert widths of decode and verification
// rounds. A layer reads six distinct records; a CUDA graph chains --chain calls (default 16) over
// distinct records of a pool larger than the L2, and the time per call is the graph time over the
// chain. The rate counts the six records' bytes (activations and outputs are below 0.1% of them)
// against the 1792 GB/s DRAM peak.
//
// Prefill (--prefill T): T columns with router-like routes (six distinct experts per column with
// Zipf-like popularity over all 192), one call per sample on a table of 192 distinct records. The
// report gives the time, the record bytes the call touches, and the int8 MMA issue floor: the
// m16n8k32 steps a dense int8 GEMM of the call's assignments needs (gate|up and down, K = 32 per
// step, eight columns per step) at the probed 123.4e9 steps/s (profiles/kdev/mma_issue.json), and
// the same with the two half-K steps per-16-scale codecs take.
//
// Record contents are random bytes: the timing does not depend on code or scale values.

#include "ninfer/ops/i8g32_activation.h"
#include "ninfer/ops/iq_clamped_experts.h"

#include "core/device.h"
#include "ninfer_bench_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace ninfer;
using namespace ninfer::bench;
using ops::IqExpertCodec;
using ops::IqExpertCodecPair;
using ops::IqExpertRouting;

namespace {

constexpr double kDramGBs     = 1792.0;
constexpr double kS8MmaPerSec = 123.3831e9; // profiles/kdev/mma_issue.json, s8 m16n8k32
constexpr int kExperts        = ops::kIqExpertsPerLayer;
constexpr int kRoutes         = ops::kIqExpertRoutesPerToken;
constexpr int kHidden         = ops::kIqExpertHidden;
constexpr int kInter          = ops::kIqExpertIntermediate;
constexpr int kWarmup         = 5;
constexpr int kRepeat         = 30;

struct Options {
    std::vector<std::vector<IqExpertCodecPair>> pairs; // the codec pairs of each measured table
    std::vector<int> per_expert = {1, 2, 3, 6};
    int prefill                 = 0;
    int chain                   = 16;
    bool mixed                  = false;
    bool draft                  = false;
};

IqExpertCodec parse_codec(std::string_view name) {
    if (name == "iq1_m") { return IqExpertCodec::Iq1M; }
    if (name == "iq2_xxs") { return IqExpertCodec::Iq2Xxs; }
    if (name == "iq2_xs") { return IqExpertCodec::Iq2Xs; }
    if (name == "mxb3") { return IqExpertCodec::Mxb3; }
    if (name == "vq4b6") { return IqExpertCodec::Vq4b6; }
    if (name == "vq4b7") { return IqExpertCodec::Vq4b7; }
    if (name == "mxfp4") { return IqExpertCodec::Mxfp4; }
    throw std::invalid_argument("unknown codec " + std::string(name));
}

const char* codec_name(IqExpertCodec codec) {
    switch (codec) {
    case IqExpertCodec::Iq1M:
        return "IQ1_M";
    case IqExpertCodec::Iq2Xxs:
        return "IQ2_XXS";
    case IqExpertCodec::Iq2Xs:
        return "IQ2_XS";
    case IqExpertCodec::Mxb3:
        return "MXB3";
    case IqExpertCodec::Vq4b6:
        return "VQ4B6";
    case IqExpertCodec::Vq4b7:
        return "VQ4B7";
    case IqExpertCodec::Mxfp4:
        return "MXFP4";
    }
    return "?";
}

// "gate_up/down" of one pair, or of several joined by '+'.
std::vector<IqExpertCodecPair> parse_pairs(const std::string& item) {
    std::vector<IqExpertCodecPair> pairs;
    std::size_t pos = 0;
    while (pos <= item.size()) {
        const std::size_t plus  = std::min(item.find('+', pos), item.size());
        const std::string pair  = item.substr(pos, plus - pos);
        const std::size_t slash = pair.find('/');
        if (slash == std::string::npos) { throw std::invalid_argument("--pairs: gate_up/down"); }
        pairs.push_back({parse_codec(pair.substr(0, slash)), parse_codec(pair.substr(slash + 1))});
        pos = plus + 1;
    }
    return pairs;
}

std::string pairs_name(std::span<const IqExpertCodecPair> pairs) {
    std::string name;
    for (const IqExpertCodecPair& pair : pairs) {
        name += (name.empty() ? "" : "+") + std::string(codec_name(pair.gate_up)) + "/" +
                codec_name(pair.down);
    }
    return name;
}

std::vector<int> parse_list(const std::string& text) {
    std::vector<int> values;
    std::size_t pos = 0;
    while (pos <= text.size()) {
        const std::size_t comma = text.find(',', pos);
        values.push_back(std::stoi(text.substr(pos, comma - pos)));
        if (comma == std::string::npos) { break; }
        pos = comma + 1;
    }
    return values;
}

Options parse(int argc, char** argv) {
    Options opt;
    std::string pairs = "iq1_m/iq1_m,iq2_xxs/iq2_xxs,iq2_xs/iq2_xs";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto next       = [&]() -> std::string {
            if (i + 1 >= argc) { throw std::invalid_argument(arg + " needs a value"); }
            return argv[++i];
        };
        if (arg == "--pairs") {
            pairs = next();
        } else if (arg == "--per-expert") {
            opt.per_expert = parse_list(next());
        } else if (arg == "--prefill") {
            opt.prefill    = std::stoi(next());
            opt.per_expert = {};
        } else if (arg == "--chain") {
            opt.chain = std::stoi(next());
        } else if (arg == "--mixed") {
            opt.mixed = true;
        } else if (arg == "--draft") {
            opt.draft = true;
            pairs     = "mxfp4/mxfp4";
        } else {
            throw std::invalid_argument("unknown option " + arg);
        }
    }
    std::size_t pos = 0;
    while (pos <= pairs.size()) {
        const std::size_t comma = pairs.find(',', pos);
        opt.pairs.push_back(parse_pairs(pairs.substr(pos, comma - pos)));
        if (opt.pairs.back().size() > 1 && (!opt.mixed || opt.prefill > 0)) {
            throw std::invalid_argument("--pairs: several codecs need --mixed and no --prefill");
        }
        if (comma == std::string::npos) { break; }
        pos = comma + 1;
    }
    if (opt.chain < 1 || opt.prefill < 0 || opt.prefill > ops::kIqExpertsMaxTokens) {
        throw std::invalid_argument("--chain >= 1, --prefill in [0, 4096]");
    }
    if (opt.draft && (opt.mixed || opt.prefill > 0)) {
        throw std::invalid_argument("--draft excludes --mixed and --prefill");
    }
    return opt;
}

std::size_t record_stride(IqExpertCodecPair pair) {
    const auto bytes = static_cast<std::size_t>(ops::iq_expert_record_bytes(pair));
    return (bytes + ops::kIqRecordAlignment - 1) / ops::kIqRecordAlignment *
           ops::kIqRecordAlignment;
}

// The record tables of one routing in either launch schedule; expert e has codec pair
// pairs[e mod pairs.size()].
class ExpertTables {
public:
    ExpertTables(std::span<const IqExpertCodecPair> pairs, bool mixed, IqExpertRouting routing)
        : pair_(pairs.front()), mixed_(mixed), routing_(routing),
          slots_(ops::iq_codec_slots(pairs)),
          tags_(static_cast<std::size_t>(experts()) * sizeof(std::int32_t)) {
        std::vector<std::int32_t> tags(static_cast<std::size_t>(experts()));
        for (std::size_t e = 0; e < tags.size(); ++e) {
            const IqExpertCodecPair pair = pairs[e % pairs.size()];
            tags[e]                      = ops::iq_expert_codec_tag(pair, slots_);
            ++gate_up_.at(static_cast<std::size_t>(pair.gate_up));
            ++down_.at(static_cast<std::size_t>(pair.down));
        }
        tags_.copy_from_host(tags.data(), tags_.bytes);
    }

    [[nodiscard]] int experts() const { return ops::iq_routing_experts(routing_); }

    // The table whose record addresses are the experts() words at `records`.
    [[nodiscard]] ops::IqExpertTable at(std::uint64_t* records) const {
        ops::IqExpertTable table{Tensor(records, DType::I64, {experts()}), pair_, routing_};
        if (mixed_) {
            table.row_codecs       = Tensor(tags_.p, DType::I32, {experts()});
            table.slots            = slots_;
            table.gate_up_eligible = gate_up_;
            table.down_eligible    = down_;
        }
        return table;
    }

    [[nodiscard]] ops::IqExpertSchedule schedule() const {
        return mixed_ ? ops::IqExpertSchedule::Mixed : ops::IqExpertSchedule::Homogeneous;
    }

private:
    IqExpertCodecPair pair_;
    bool mixed_;
    IqExpertRouting routing_;
    ops::IqCodecSlots slots_;
    ops::IqCodecCounts gate_up_{};
    ops::IqCodecCounts down_{};
    DeviceBuffer tags_;
};

// The activation of `tokens` columns with random codes and unit scales.
struct Activation {
    DeviceBuffer codes;
    DeviceBuffer params;
    ops::I8G32Activation view;

    explicit Activation(int tokens)
        : codes(static_cast<std::size_t>(tokens) * kHidden),
          params(static_cast<std::size_t>(tokens) * (kHidden / 32) * 2 * sizeof(float)) {
        std::mt19937 rng(5);
        std::vector<std::int8_t> c(codes.bytes);
        for (auto& v : c) { v = static_cast<std::int8_t>(static_cast<int>(rng() % 255) - 127); }
        std::vector<float> p(params.bytes / sizeof(float), 0.01F);
        codes.copy_from_host(c.data(), c.size());
        params.copy_from_host(p.data(), params.bytes);
        view = {Tensor(codes.p, DType::I8, {32, tokens, kHidden / 32}),
                Tensor(params.p, DType::FP32, {2, tokens, kHidden / 32})};
    }
};

void fill_random(DeviceBuffer& buffer) {
    std::vector<std::uint8_t> bytes(buffer.bytes);
    std::mt19937_64 rng(11);
    for (std::size_t i = 0; i + 8 <= bytes.size(); i += 8) {
        const std::uint64_t v = rng();
        std::memcpy(bytes.data() + i, &v, 8);
    }
    buffer.copy_from_host(bytes.data(), bytes.size());
}

void run_decode(std::span<const IqExpertCodecPair> pairs, const Options& opt, cudaStream_t stream) {
    const IqExpertRouting routing = opt.draft ? IqExpertRouting::Dspark : IqExpertRouting::Target;
    const int routes              = ops::iq_routing_routes(routing);
    const ExpertTables experts(pairs, opt.mixed, routing);
    std::size_t stride = 0;
    for (const IqExpertCodecPair& pair : pairs) { stride = std::max(stride, record_stride(pair)); }
    // Enough distinct records that the chain's layers never share one.
    const int pool = std::max(64, routes * opt.chain);
    DeviceBuffer records(stride * static_cast<std::size_t>(pool));
    fill_random(records);
    // Table l maps expert e to pool slot (routes l + e) mod pool: the routed experts 0 .. routes -
    // 1 of layer l are distinct slots.
    const int width = experts.experts();
    std::vector<std::uint64_t> tables(static_cast<std::size_t>(opt.chain) * width);
    for (int l = 0; l < opt.chain; ++l) {
        for (int e = 0; e < width; ++e) {
            tables[static_cast<std::size_t>(l) * width + e] =
                reinterpret_cast<std::uint64_t>(records.p) +
                stride * static_cast<std::size_t>((routes * l + e) % pool);
        }
    }
    DeviceBuffer table(tables.size() * sizeof(std::uint64_t));
    table.copy_from_host(tables.data(), table.bytes);
    const int max_t = *std::max_element(opt.per_expert.begin(), opt.per_expert.end());
    Activation x(max_t);
    std::vector<std::int32_t> ids(static_cast<std::size_t>(max_t) * routes);
    std::vector<float> weights(ids.size(), 0.25F);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i] = static_cast<std::int32_t>(i % static_cast<std::size_t>(routes));
    }
    DeviceBuffer d_ids(ids.size() * 4);
    DeviceBuffer d_weights(weights.size() * 4);
    DeviceBuffer y(static_cast<std::size_t>(max_t) * kHidden * 4);
    d_ids.copy_from_host(ids.data(), d_ids.bytes);
    d_weights.copy_from_host(weights.data(), d_weights.bytes);
    WorkspaceArena workspace(
        ops::iq_clamped_experts_workspace_capacity_bytes(routing, max_t, experts.schedule()));
    double bytes = 0.0;
    for (int e = 0; e < routes; ++e) {
        bytes += static_cast<double>(
            ops::iq_expert_record_bytes(pairs[static_cast<std::size_t>(e) % pairs.size()]));
    }
    double t1_us = 0.0;
    for (const int t : opt.per_expert) {
        const ops::I8G32Activation xt = ops::i8g32_activation_columns(x.view, 0, t);
        const Tensor ids_t(d_ids.p, DType::I32, {routes, t});
        const Tensor weights_t(d_weights.p, DType::FP32, {routes, t});
        Tensor y_t(y.p, DType::FP32, {kHidden, t});
        TimedGraph graph;
        graph.capture(stream, [&](cudaStream_t s) {
            for (int l = 0; l < opt.chain; ++l) {
                ops::iq_clamped_experts(xt, ids_t, weights_t,
                                        experts.at(static_cast<std::uint64_t*>(table.p) +
                                                   static_cast<std::size_t>(l) * width),
                                        nullptr, y_t, workspace, s);
            }
        });
        ColdTiming timing = measure_graph(graph, stream, kWarmup, kRepeat);
        const double us   = timing.median_us / opt.chain;
        if (t == 1) { t1_us = us; }
        const double gbs = bytes / (us * 1e3);
        std::printf("  %s per-expert T=%-3d %8.2f us  %7.1f GB/s  %5.1f%% of %.0f%s\n",
                    pairs_name(pairs).c_str(), t, us, gbs, 100.0 * gbs / kDramGBs, kDramGBs,
                    t1_us > 0.0 && t != 1
                        ? ("  (" + std::to_string(us / t1_us).substr(0, 4) + "x T=1)").c_str()
                        : "");
    }
}

void run_prefill(IqExpertCodecPair pair, int tokens, bool mixed, cudaStream_t stream) {
    const std::size_t stride = record_stride(pair);
    DeviceBuffer records(stride * kExperts);
    fill_random(records);
    std::vector<std::uint64_t> entries(kExperts);
    for (int e = 0; e < kExperts; ++e) {
        entries[e] =
            reinterpret_cast<std::uint64_t>(records.p) + stride * static_cast<std::size_t>(e);
    }
    DeviceBuffer table(kExperts * sizeof(std::uint64_t));
    table.copy_from_host(entries.data(), table.bytes);
    Activation x(tokens);
    std::mt19937_64 rng(3);
    std::vector<double> popularity(kExperts);
    std::vector<int> rank(kExperts);
    std::iota(rank.begin(), rank.end(), 0);
    std::shuffle(rank.begin(), rank.end(), rng);
    for (int e = 0; e < kExperts; ++e) { popularity[e] = 1.0 / (rank[e] + 4.0); }
    std::vector<std::int32_t> ids(static_cast<std::size_t>(tokens) * kRoutes);
    std::vector<bool> touched(kExperts, false);
    for (int t = 0; t < tokens; ++t) {
        std::vector<double> p = popularity;
        for (int j = 0; j < kRoutes; ++j) {
            std::discrete_distribution<int> pick(p.begin(), p.end());
            const int e                                    = pick(rng);
            p[e]                                           = 0.0;
            ids[static_cast<std::size_t>(t) * kRoutes + j] = e;
            touched[static_cast<std::size_t>(e)]           = true;
        }
    }
    std::vector<float> weights(ids.size(), 0.25F);
    DeviceBuffer d_ids(ids.size() * 4);
    DeviceBuffer d_weights(weights.size() * 4);
    DeviceBuffer y(static_cast<std::size_t>(tokens) * kHidden * 4);
    d_ids.copy_from_host(ids.data(), d_ids.bytes);
    d_weights.copy_from_host(weights.data(), d_weights.bytes);
    const ExpertTables tables(std::array{pair}, mixed, IqExpertRouting::Target);
    WorkspaceArena workspace(ops::iq_clamped_experts_workspace_capacity_bytes(
        ops::IqExpertRouting::Target, tokens, tables.schedule()));
    const ops::IqExpertTable experts = tables.at(static_cast<std::uint64_t*>(table.p));
    const Tensor ids_t(d_ids.p, DType::I32, {kRoutes, tokens});
    const Tensor weights_t(d_weights.p, DType::FP32, {kRoutes, tokens});
    Tensor y_t(y.p, DType::FP32, {kHidden, tokens});
    const ColdTiming timing = measure_launch(
        [&](cudaStream_t s) {
            ops::iq_clamped_experts(x.view, ids_t, weights_t, experts, nullptr, y_t, workspace, s);
        },
        stream, kWarmup, kRepeat);
    const int distinct = static_cast<int>(std::count(touched.begin(), touched.end(), true));
    const double bytes = static_cast<double>(ops::iq_expert_record_bytes(pair)) * distinct;
    // Dense int8 m16n8k32 steps of the call's assignments, gate|up then down.
    const double assignments   = static_cast<double>(tokens) * kRoutes;
    const double steps_gate_up = assignments / 8.0 * (2.0 * kInter / 16.0) * (kHidden / 32.0);
    const double steps_down    = assignments / 8.0 * (kHidden / 16.0) * (kInter / 32.0);
    const double floor_us      = (steps_gate_up + steps_down) / kS8MmaPerSec * 1e6;
    const auto halves          = [](IqExpertCodec c) {
        return c == IqExpertCodec::Iq1M || c == IqExpertCodec::Iq2Xs ? 2.0 : 1.0;
    };
    const double codec_floor_us =
        (steps_gate_up * halves(pair.gate_up) + steps_down * halves(pair.down)) / kS8MmaPerSec *
        1e6;
    std::printf("  %s/%s prefill T=%d  %9.1f us (min %9.1f)  %d records %.2f GB (%.0f GB/s)  "
                "int8 MMA floor %.0f us (%.2fx), with half-K steps %.0f us (%.2fx)\n",
                codec_name(pair.gate_up), codec_name(pair.down), tokens, timing.median_us,
                timing.min_us, distinct, bytes / 1e9, bytes / (timing.median_us * 1e3), floor_us,
                timing.median_us / floor_us, codec_floor_us, timing.median_us / codec_floor_us);
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Options opt   = parse(argc, argv);
        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        print_device_caps("iq_clamped_experts");
        for (const std::vector<IqExpertCodecPair>& pairs : opt.pairs) {
            if (!opt.per_expert.empty()) { run_decode(pairs, opt, stream); }
            if (opt.prefill > 0) { run_prefill(pairs.front(), opt.prefill, opt.mixed, stream); }
        }
        CUDA_CHECK(cudaStreamDestroy(stream));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
