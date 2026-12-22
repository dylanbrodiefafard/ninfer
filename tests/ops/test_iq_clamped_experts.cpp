// iq_clamped_experts Op test on the RTX 5090 against an independent FP64 oracle at the
// DeepSeek-V4.1-Flash expert geometry (d = 5120, i = 2304, 192 experts, top 6), for every layer
// codec pair of the GGUF, and at the DSpark drafter's (64 experts, top 3, MXFP4 records), at
// decode, verification and prefill extents (T = 1 .. 4096).
//
// Test experts are random GGUF super-blocks or MXFP4 segments packed into the record layout by the
// test-side packer and dequantized independently by the ggml or OCP MX formulas
// (ops/iq_expert_record_reference.h). The
// oracle evaluates the routed clamped SwiGLU sum in FP64 from the represented activations (int8
// code times FP32 group scale), the decoded weights and the FP32 route weights; it does not
// quantize.
//
// Criteria. The A8 profile quantizes h per 32 intermediate rows to int8, the dominant error: about
// 8e-3 of h's norm for these inputs (a uniform rounding error of s / sqrt(12) per element with
// s = amax / 127 of its group), which passes through the down projection with the same relative
// size. Per checked token:
//   semantic     ||y - r|| <= 2e-2 ||r||, about twice that expectation, against the unquantized
//                FP64 oracle r;
//   conformance  against the same oracle evaluating the A8 profile in FP64 (h quantized by the
//                same rule, r_q), per element |y_k - r_q,k| <= u a_k + delta max_k |r_q,k| and
//                ||y - r_q|| <= u ||a|| + delta ||r_q||, where a_k = sum_j |w_j E_j(x)_k| bounds
//                the BF16 rounding of the stored contributions (u = 2^-9 for T > 48, 0 for FP32
//                contributions) and delta = 2e-3 is a margin (not derived) over the Op's FP32
//                sums. Where h / scale lies within kTieWindow of a midpoint, FP32 and FP64 may
//                round to different codes, both correct; r_q takes at each such tie whichever of
//                the two codes fits y better over all 5120 rows (resolve_ties).
// plus exact checks: a repeated call is bit-identical; reversing the tokens of a call reverses
// its output columns bit for bit (a column depends only on its own inputs at a given T); in a
// call of eight columns a column's output does not depend on how many columns share its experts'
// jobs (per-16-scale codecs map jobs of up to four columns and of five to eight columns onto the
// MMA differently); with a local-expert bitset only the local entries are computed and a token
// without one is +0; every output element is written.
//
// The extents cover each route and its boundaries: the decode route's four-column jobs (T <= 4)
// and eight-column jobs (T <= 48, with experts of more than eight columns split over several
// jobs, and jobs of up to four columns at T = 5, 8, 12, 16, 20 and 48), the wide route's
// 64-column jobs (T >= 49, an expert of more than 64 columns split),
// the FP32/BF16 contribution boundary at 48/49, records in device-mapped pinned host memory, and
// 4096 columns with one expert holding half of them.
//
// With --real, the experts are instead eight records of one layer per codec pair of the real
// artifact named by NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS (planes of routed_experts/gate_up and
// routed_experts/down, storage layout iq-lane-tiles-v1), and of each DSpark stage when the
// artifact holds the drafter, unpacked by inverting the test packer; each must repack to its
// stored bytes exactly, which binds the Op's record layout to the artifact's. The oracle then
// evaluates the unpacked segments under the same criteria.
// With --mxb3, --vq4b6 or --vq4b7, only the cases of that codec: its own pair at every extent,
// pairs with it in one plane, special cases and mixed launches with it beside every other codec.
// The suffix -sanitizer selects the subset for compute-sanitizer. With the suffix -records and a
// FILE, FILE holds eight records of real experts with that codec in both planes
// (tools/parity/deepseek_v4_1_flash/book_records.py), checked as --real checks an artifact's.
// With --vq4b6-downs, mixed launches of VQ4B6 gate|up planes beside IQ1_M, IQ2_XXS and VQ4B6 downs.
// With --sanitizer, one call per kernel route and codec in each projection, with a short check,
// both per-16 job-width mappings, local-expert bitsets on the decode and wide routes, padded
// calls with expert 0's record unavailable, mapped host records and a hot expert split over jobs.

#include "artifact/reader.h"
#include "core/cuda_event.h"
#include "core/decode_graph.h"
#include "ninfer/ops/i8g32_activation.h"
#include "ninfer/ops/iq_clamped_experts.h"
#include "ops/iq_expert_graph_timing.h"
#include "ops/iq_expert_record_reference.h"
#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <iterator>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <variant>
#include <vector>

using namespace ninfer;
using ops::IqExpertCodec;
using ops::IqExpertCodecPair;
using ops::IqExpertRouting;

namespace {

constexpr int kHidden   = ops::kIqExpertHidden;
constexpr int kInter    = ops::kIqExpertIntermediate;
constexpr int kGroups   = kHidden / 32;
constexpr int kSkip     = 77;
constexpr int kDistinct = 8; // distinct records per bank, spread over the expert ids
constexpr int kThreads  = 8; // oracle threads

constexpr double kBf16Contribution = 0x1p-9; // BF16 round to nearest even, relative
constexpr double kDelta            = 2.0e-3;
constexpr double kSemantic         = 2.0e-2;
// The distance of h / scale from a rounding midpoint, in codes, below which the Op's FP32 h may
// round the other way.
constexpr double kTieWindow        = 0x1p-10;
constexpr int kFp32ContributionMax = 48;

using test::cuda_check;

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

// Device-mapped pinned host memory (the host-tail residency of a record).
class MappedHostBuffer {
public:
    explicit MappedHostBuffer(std::size_t bytes) {
        cuda_check(cudaHostAlloc(&data_, bytes, cudaHostAllocMapped), "cudaHostAlloc");
    }

    ~MappedHostBuffer() { static_cast<void>(cudaFreeHost(data_)); }

    MappedHostBuffer(const MappedHostBuffer&)            = delete;
    MappedHostBuffer& operator=(const MappedHostBuffer&) = delete;

    [[nodiscard]] void* data() const { return data_; }

private:
    void* data_ = nullptr;
};

// --- Bank ---------------------------------------------------------------------------------------

// kDistinct experts of one codec pair, their decoded weights, and their records in device memory
// and in mapped host memory; expert id e (of the routing's `experts`) maps to distinct record
// map[e] (a random assignment).
struct Bank {
    IqExpertCodecPair pair;
    IqExpertRouting routing = IqExpertRouting::Target;
    int experts             = 0;
    std::vector<int> map;
    std::vector<std::uint32_t> native;
    std::vector<IqExpertCodecPair> row_pairs;       // mixed only
    ops::IqCodecSlots slots;                        // of row_pairs
    std::vector<std::vector<float>> gate, up, down; // [kDistinct] row-major decoded matrices
    std::unique_ptr<DeviceBuffer> records;
    std::unique_ptr<MappedHostBuffer> host_records;
    std::unique_ptr<DeviceBuffer> table;      // device-resident records
    std::unique_ptr<DeviceBuffer> host_table; // the same records in mapped host memory
};

constexpr IqExpertCodecPair kDsparkPair{IqExpertCodec::Mxfp4, IqExpertCodec::Mxfp4};

using ExpertSource =
    std::function<void(int d, test::iq_record::Expert& expert, std::vector<std::uint8_t>& record)>;

ExpertSource random_experts(IqExpertCodecPair pair, std::uint64_t seed) {
    return [pair, seed](int d, test::iq_record::Expert& expert, std::vector<std::uint8_t>& record) {
        std::mt19937_64 rng(seed * 1000 + static_cast<std::uint64_t>(d));
        expert = test::iq_record::random_expert(pair, rng);
        record = test::iq_record::pack_record(expert);
    };
}

Bank make_bank(IqExpertCodecPair pair, IqExpertRouting routing, std::uint64_t seed,
               const ExpertSource& source, int width = 0, int native_records = 0,
               std::span<const IqExpertCodecPair> mixed = {}) {
    Bank bank;
    bank.pair              = pair;
    bank.routing           = routing;
    bank.experts           = width == 0 ? ops::iq_routing_experts(routing) : width;
    const int expert_count = bank.experts;
    bank.map.resize(static_cast<std::size_t>(expert_count));
    bank.gate.resize(kDistinct);
    bank.up.resize(kDistinct);
    bank.down.resize(kDistinct);
    const auto record_bytes = static_cast<std::size_t>(ops::iq_expert_record_bytes(pair));
    const auto native_bytes = static_cast<std::size_t>(ops::iq_expert_record_bytes(kDsparkPair));
    auto max_bytes = native_records == 0 ? record_bytes : std::max(record_bytes, native_bytes);
    for (const auto codecs : mixed) {
        max_bytes =
            std::max(max_bytes, static_cast<std::size_t>(ops::iq_expert_record_bytes(codecs)));
    }
    const std::size_t stride = (max_bytes + ops::kIqRecordAlignment - 1) / ops::kIqRecordAlignment *
                               ops::kIqRecordAlignment;
    bank.records             = std::make_unique<DeviceBuffer>(stride * kDistinct);
    bank.host_records        = std::make_unique<MappedHostBuffer>(stride * kDistinct);
    std::vector<std::vector<std::uint8_t>> packed(kDistinct);
    std::vector<std::thread> workers;
    workers.reserve(kDistinct);
    std::vector<std::exception_ptr> errors(kDistinct);
    for (int d = 0; d < kDistinct; ++d) {
        workers.emplace_back([&, d] {
            try {
                test::iq_record::Expert expert;
                auto expected_bytes = d < native_records ? native_bytes : record_bytes;
                if (!mixed.empty()) {
                    random_experts(mixed[d], seed)(d, expert, packed[d]);
                    expected_bytes =
                        static_cast<std::size_t>(ops::iq_expert_record_bytes(mixed[d]));
                } else if (d < native_records) {
                    random_experts(kDsparkPair, seed)(d, expert, packed[d]);
                } else {
                    source(d, expert, packed[d]);
                }
                if (packed[d].size() != expected_bytes) {
                    throw std::runtime_error("expert record size");
                }
                bank.gate[d] = test::iq_record::dequantize(expert.gate);
                bank.up[d]   = test::iq_record::dequantize(expert.up);
                bank.down[d] = test::iq_record::dequantize(expert.down);
            } catch (...) { errors[d] = std::current_exception(); }
        });
    }
    for (auto& w : workers) { w.join(); }
    for (const auto& e : errors) {
        if (e) { std::rethrow_exception(e); }
    }
    for (int d = 0; d < kDistinct; ++d) {
        bank.records->copy_from_host(packed[d].data(), packed[d].size(), stride * d);
        std::memcpy(static_cast<std::uint8_t*>(bank.host_records->data()) + stride * d,
                    packed[d].data(), packed[d].size());
    }
    std::mt19937_64 rng(seed);
    std::vector<int> ids(expert_count);
    for (int e = 0; e < expert_count; ++e) { ids[e] = e % kDistinct; }
    std::shuffle(ids.begin(), ids.end(), rng);
    for (int e = 256; e < expert_count; ++e) {
        if (ids[e] == ids[e - 256]) { ids[e] = (ids[e] + 1) % kDistinct; }
    }
    if (!mixed.empty()) {
        std::iota(ids.end() - kDistinct, ids.end(), 0);
        bank.row_pairs.reserve(ids.size());
        for (const auto id : ids) { bank.row_pairs.push_back(mixed[id]); }
        // The widest banks use slots that differ from the codecs' values.
        bank.slots = expert_count == ops::kIqExpertsPerLayer
                         ? test::iq_record::rotated_slots(bank.row_pairs)
                         : ops::iq_codec_slots(bank.row_pairs);
    } else if (native_records != 0) {
        ids.back() = 0;
        bank.native.resize(ops::kIqExpertMaskWords);
        for (int e = 0; e < expert_count; ++e) {
            if (ids[e] < native_records) { bank.native[e / 32] |= std::uint32_t{1} << (e % 32); }
        }
    }
    std::vector<std::uint64_t> table(expert_count);
    std::vector<std::uint64_t> host_table(expert_count);
    void* host_device = nullptr;
    cuda_check(cudaHostGetDevicePointer(&host_device, bank.host_records->data(), 0),
               "cudaHostGetDevicePointer");
    for (int e = 0; e < expert_count; ++e) {
        bank.map[e]              = ids[e];
        const std::size_t offset = stride * static_cast<std::size_t>(ids[e]);
        table[e]                 = reinterpret_cast<std::uint64_t>(bank.records->p) + offset;
        host_table[e]            = reinterpret_cast<std::uint64_t>(host_device) + offset;
    }
    bank.table      = std::make_unique<DeviceBuffer>(expert_count * sizeof(std::uint64_t));
    bank.host_table = std::make_unique<DeviceBuffer>(expert_count * sizeof(std::uint64_t));
    bank.table->copy_from_host(table.data(), expert_count * sizeof(std::uint64_t));
    bank.host_table->copy_from_host(host_table.data(), expert_count * sizeof(std::uint64_t));
    return bank;
}

// --- Calls --------------------------------------------------------------------------------------

// One call's host operands: N tokens of A8 activations, `routes` route entries per token, and an
// optional local-expert set.
struct Call {
    int tokens = 0;
    int routes = ops::kIqExpertRoutesPerToken;
    std::vector<std::int8_t> codes;    // [N][5120]
    std::vector<float> scales;         // [N][160]
    std::vector<std::int32_t> experts; // [N][routes]
    std::vector<float> weights;        // [N][routes]
    std::vector<std::uint32_t> local;  // empty, or the U32 [experts / 32] bitset
    bool host_records = false;         // read the records from mapped host memory

    [[nodiscard]] bool computed(int expert) const {
        return expert != ops::kInactiveExpertRoute &&
               (local.empty() || ((local[expert / 32] >> (expert % 32)) & 1U) != 0);
    }
};

// Unit-normal activations with rare twelve-fold outliers, quantized by the I8G32 codec.
void fill_activations(Call& call, std::mt19937_64& rng) {
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uniform_int_distribution<int> outlier(0, 255);
    const auto n = static_cast<std::size_t>(call.tokens);
    call.codes.assign(n * kHidden, 0);
    call.scales.assign(n * kGroups, 0.0F);
    std::vector<float> v(32);
    for (std::size_t t = 0; t < n; ++t) {
        for (int g = 0; g < kGroups; ++g) {
            float amax = 0.0F;
            for (float& value : v) {
                value = normal(rng) * (outlier(rng) == 0 ? 12.0F : 1.0F);
                amax  = std::max(amax, std::fabs(value));
            }
            const float scale            = amax / 127.0F;
            call.scales[t * kGroups + g] = scale;
            for (int i = 0; i < 32; ++i) {
                const float q = scale == 0.0F ? 0.0F : std::nearbyint(v[i] / scale);
                call.codes[t * kHidden + static_cast<std::size_t>(32 * g + i)] =
                    static_cast<std::int8_t>(std::clamp(q, -127.0F, 127.0F));
            }
        }
    }
}

// Router-like entries: `routes` distinct experts of `expert_count` per token drawn with Zipf-like
// popularity (weight 1 / (rank + 4)) and positive weights.
void fill_random_routes(Call& call, int expert_count, std::mt19937_64& rng) {
    const int route_count = call.routes;
    std::vector<double> popularity(expert_count);
    std::vector<int> rank(expert_count);
    std::iota(rank.begin(), rank.end(), 0);
    std::shuffle(rank.begin(), rank.end(), rng);
    for (int e = 0; e < expert_count; ++e) { popularity[e] = 1.0 / (rank[e] + 4.0); }
    std::uniform_real_distribution<float> weight(0.05F, 0.5F);
    call.experts.assign(static_cast<std::size_t>(call.tokens) * route_count, 0);
    call.weights.assign(static_cast<std::size_t>(call.tokens) * route_count, 0.0F);
    for (int t = 0; t < call.tokens; ++t) {
        std::vector<double> p = popularity;
        for (int j = 0; j < route_count; ++j) {
            std::discrete_distribution<int> pick(p.begin(), p.end());
            const int e         = pick(rng);
            p[e]                = 0.0;
            const std::size_t i = static_cast<std::size_t>(t) * route_count + j;
            call.experts[i]     = e;
            call.weights[i]     = weight(rng);
        }
    }
}

// Every token routes slot j to expert `fixed[j]`: each of the call's experts gets exactly N
// columns.
void fill_uniform_routes(Call& call, std::mt19937_64& rng, const std::vector<int>& fixed) {
    const int route_count = call.routes;
    std::uniform_real_distribution<float> weight(0.05F, 0.5F);
    call.experts.resize(static_cast<std::size_t>(call.tokens) * route_count);
    call.weights.resize(static_cast<std::size_t>(call.tokens) * route_count);
    for (int t = 0; t < call.tokens; ++t) {
        for (int j = 0; j < route_count; ++j) {
            call.experts[static_cast<std::size_t>(t) * route_count + j] = fixed[j];
            call.weights[static_cast<std::size_t>(t) * route_count + j] = weight(rng);
        }
    }
}

// The tokens of `call` in reverse order.
Call reversed(const Call& call) {
    const int route_count = call.routes;
    Call r                = call;
    for (int t = 0; t < call.tokens; ++t) {
        const auto src = static_cast<std::size_t>(call.tokens - 1 - t);
        const auto dst = static_cast<std::size_t>(t);
        std::copy_n(call.codes.begin() + src * kHidden, kHidden, r.codes.begin() + dst * kHidden);
        std::copy_n(call.scales.begin() + src * kGroups, kGroups, r.scales.begin() + dst * kGroups);
        std::copy_n(call.experts.begin() + src * route_count, route_count,
                    r.experts.begin() + dst * route_count);
        std::copy_n(call.weights.begin() + src * route_count, route_count,
                    r.weights.begin() + dst * route_count);
    }
    return r;
}

// Runs `call` through the public Op; returns y [N][5120]. Every element starts as a NaN sentinel,
// so an unwritten element fails the numeric check. A supplied record table can omit unread records.
std::vector<float> run(const Bank& bank, const Call& call, const DeviceBuffer* records = nullptr,
                       const test::IqGraphTiming* timing = nullptr) {
    const int n            = call.tokens;
    const int route_count  = call.routes;
    const int expert_count = bank.experts;
    // Activation, route planes, y and the bitset, each slot 256-byte aligned.
    DeviceArena operands(
        static_cast<std::size_t>(n) * (kHidden * 5 + kGroups * 8 + route_count * 8) + (1U << 20));
    ops::I8G32Activation x = ops::allocate_i8g32_activation(operands, kHidden, n);
    // Host form [N][5120] and [N][160] to the group-major activation ([32, N, 160], [2, N, 160]).
    std::vector<std::int8_t> codes(static_cast<std::size_t>(n) * kHidden);
    std::vector<float> params(static_cast<std::size_t>(n) * kGroups * 2);
    for (int g = 0; g < kGroups; ++g) {
        for (int t = 0; t < n; ++t) {
            const auto ts = static_cast<std::size_t>(t);
            for (int i = 0; i < 32; ++i) {
                codes[(static_cast<std::size_t>(g) * n + ts) * 32 + i] =
                    call.codes[ts * kHidden + static_cast<std::size_t>(32 * g + i)];
            }
            const float scale = call.scales[ts * kGroups + g];
            std::int32_t sum  = 0;
            for (int i = 0; i < 32; ++i) {
                sum += call.codes[ts * kHidden + static_cast<std::size_t>(32 * g + i)];
            }
            params[(static_cast<std::size_t>(g) * n + ts) * 2] = scale;
            params[(static_cast<std::size_t>(g) * n + ts) * 2 + 1] =
                scale * static_cast<float>(sum);
        }
    }
    cuda_check(cudaMemcpy(x.codes.data, codes.data(), codes.size(), cudaMemcpyHostToDevice),
               "codes");
    cuda_check(
        cudaMemcpy(x.group_params.data, params.data(), params.size() * 4, cudaMemcpyHostToDevice),
        "params");
    Tensor ids     = operands.alloc(DType::I32, {route_count, n});
    Tensor weights = operands.alloc(DType::FP32, {route_count, n});
    Tensor y       = operands.alloc(DType::FP32, {kHidden, n});
    Tensor local   = operands.alloc(DType::I32, {ops::iq_expert_mask_words(bank.routing)});
    cuda_check(
        cudaMemcpy(ids.data, call.experts.data(), call.experts.size() * 4, cudaMemcpyHostToDevice),
        "ids");
    cuda_check(cudaMemcpy(weights.data, call.weights.data(), call.weights.size() * 4,
                          cudaMemcpyHostToDevice),
               "weights");
    std::vector<float> out(static_cast<std::size_t>(n) * kHidden,
                           std::numeric_limits<float>::quiet_NaN());
    cuda_check(cudaMemcpy(y.data, out.data(), out.size() * 4, cudaMemcpyHostToDevice), "y");
    if (!call.local.empty()) {
        cuda_check(cudaMemcpy(local.data, call.local.data(), call.local.size() * 4,
                              cudaMemcpyHostToDevice),
                   "local");
    }
    if (records == nullptr) {
        records = call.host_records ? bank.host_table.get() : bank.table.get();
    }
    Tensor native;
    if (!bank.native.empty()) {
        native = operands.alloc(DType::I32, {ops::kIqExpertMaskWords});
        cuda_check(cudaMemcpy(native.data, bank.native.data(),
                              bank.native.size() * sizeof(std::uint32_t), cudaMemcpyHostToDevice),
                   "source MXFP4 mask");
    }
    ops::IqExpertTable table{Tensor(records->p, DType::I64, {expert_count}), bank.pair,
                             bank.routing, native};
    const auto schedule =
        bank.row_pairs.empty() ? ops::IqExpertSchedule::Homogeneous : ops::IqExpertSchedule::Mixed;
    if (schedule == ops::IqExpertSchedule::Mixed) {
        table.slots = bank.slots;
        std::vector<std::int32_t> tags;
        tags.reserve(bank.row_pairs.size());
        for (int row = 0; row < expert_count; ++row) {
            const auto pair = bank.row_pairs[row];
            tags.push_back(ops::iq_expert_codec_tag(pair, table.slots));
            if (call.computed(row)) {
                ++table.gate_up_eligible.at(static_cast<std::size_t>(pair.gate_up));
                ++table.down_eligible.at(static_cast<std::size_t>(pair.down));
            }
        }
        table.row_codecs = operands.alloc(DType::I32, {expert_count});
        cuda_check(cudaMemcpy(table.row_codecs.data, tags.data(), tags.size() * sizeof(tags[0]),
                              cudaMemcpyHostToDevice),
                   "mixed codec tags");
    }
    WorkspaceArena workspace(
        ops::iq_clamped_experts_workspace_capacity_bytes(bank.routing, n, schedule));
    const auto launch = [&](cudaStream_t stream) {
        ops::iq_clamped_experts(x, ids, weights, table, call.local.empty() ? nullptr : &local, y,
                                workspace, stream);
    };
    if (timing != nullptr) {
        const CudaStream stream;
        DecodeGraphDefinition graph;
        graph.capture(stream.get(), [&] { launch(stream.get()); });
        DecodeGraphExecutable replay;
        replay.instantiate(graph);
        timing->measure(
            n, [&] { replay.launch(stream.get()); },
            [&] { cuda_check(cudaStreamSynchronize(stream.get()), "timed mixed graph replay"); });
        return {};
    }
    launch(nullptr);
    test::cuda_synchronize();
    cuda_check(cudaMemcpy(out.data(), y.data, out.size() * 4, cudaMemcpyDeviceToHost), "y");
    if (schedule == ops::IqExpertSchedule::Mixed) {
        const CudaStream stream;
        DecodeGraphDefinition graph;
        graph.capture(stream.get(), [&] { launch(stream.get()); });
        DecodeGraphExecutable replay;
        replay.instantiate(graph);
        std::vector<float> got(out.size());
        const auto launch_and_read = [&] {
            replay.launch(stream.get());
            cuda_check(cudaStreamSynchronize(stream.get()), "mixed graph replay");
            cuda_check(
                cudaMemcpy(got.data(), y.data, got.size() * sizeof(float), cudaMemcpyDeviceToHost),
                "mixed graph result");
        };
        std::vector<std::int32_t> empty(call.experts.size(), ops::kInactiveExpertRoute);
        cuda_check(cudaMemcpy(ids.data, empty.data(), empty.size() * sizeof(empty[0]),
                              cudaMemcpyHostToDevice),
                   "empty mixed replay routes");
        launch_and_read();
        if (!std::ranges::all_of(
                got, [](float value) { return std::bit_cast<std::uint32_t>(value) == 0; })) {
            throw std::runtime_error("empty mixed replay did not return all positive zeros");
        }
        cuda_check(cudaMemcpy(ids.data, call.experts.data(), call.experts.size() * sizeof(empty[0]),
                              cudaMemcpyHostToDevice),
                   "populated mixed replay routes");
        launch_and_read();
        if (std::memcmp(got.data(), out.data(), got.size() * sizeof(float)) != 0) {
            throw std::runtime_error(
                "populated mixed replay differs from eager output after empty replay");
        }
    }
    return out;
}

// --- Oracle -------------------------------------------------------------------------------------

// One A8 code at a rounding tie: what the other admissible code adds to r_q of checked token
// `token`.
struct Tie {
    std::size_t token;
    std::vector<double> delta; // [5120]
};

// r, r_q and a (the sum of |contribution| in the A8 profile) of the checked tokens,
// [checked][5120], and the ties of r_q.
struct Reference {
    std::vector<double> r;
    std::vector<double> rq;
    std::vector<double> a;
    std::vector<Tie> ties;
};

double dot(const float* w, const double* x, int k) {
    double s[8] = {};
    for (int i = 0; i < k; i += 8) {
        for (int j = 0; j < 8; ++j) { s[j] += static_cast<double>(w[i + j]) * x[i + j]; }
    }
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}

// The A8 profile of h in FP64: per 32 rows, scale = amax / 127 and code = rint(h / scale).
void quantize_a8(const std::vector<double>& h, std::vector<double>& hq) {
    hq.resize(h.size());
    for (std::size_t g = 0; g < h.size(); g += 32) {
        double amax = 0.0;
        for (int i = 0; i < 32; ++i) { amax = std::max(amax, std::fabs(h[g + i])); }
        const double scale = amax / 127.0;
        for (int i = 0; i < 32; ++i) {
            hq[g + i] = scale == 0.0
                            ? 0.0
                            : std::clamp(std::nearbyint(h[g + i] / scale), -127.0, 127.0) * scale;
        }
    }
}

// The indices of h whose A8 code is at a tie, with the change of hq that the other code makes.
std::vector<std::pair<int, double>> find_ties(const std::vector<double>& h) {
    std::vector<std::pair<int, double>> ties;
    for (std::size_t g = 0; g < h.size(); g += 32) {
        double amax = 0.0;
        for (std::size_t i = g; i < g + 32; ++i) { amax = std::max(amax, std::fabs(h[i])); }
        const double scale = amax / 127.0;
        for (std::size_t i = g; i < g + 32 && scale > 0.0; ++i) {
            const double q    = h[i] / scale;
            const double low  = std::floor(q);
            const double code = std::nearbyint(q);
            if (std::fabs(q - low - 0.5) < kTieWindow) {
                ties.emplace_back(static_cast<int>(i), (2.0 * low + 1.0 - 2.0 * code) * scale);
            }
        }
    }
    return ties;
}

// Moves r_q of checked token i to the other code at every tie where that lowers ||y - r_q||. Each
// tie is one decision for all 5120 rows, so an error that is not a one-step code change stays.
void resolve_ties(Reference& ref, std::size_t i, const float* y) {
    double* const rq = ref.rq.data() + i * kHidden;
    for (const Tie& tie : ref.ties) {
        if (tie.token != i) { continue; }
        double fit  = 0.0;
        double size = 0.0;
        for (std::size_t k = 0; k < tie.delta.size(); ++k) {
            fit += (static_cast<double>(y[k]) - rq[k]) * tie.delta[k];
            size += tie.delta[k] * tie.delta[k];
        }
        if (2.0 * fit <= size) { continue; }
        for (std::size_t k = 0; k < tie.delta.size(); ++k) { rq[k] += tie.delta[k]; }
    }
}

Reference oracle(const Bank& bank, const Call& call, const std::vector<int>& checked) {
    const std::size_t c   = checked.size();
    const int route_count = call.routes;
    // Work units: (checked token index, slot) pairs of computed entries, grouped by record.
    std::vector<std::vector<std::pair<int, int>>> by_record(kDistinct);
    for (std::size_t i = 0; i < c; ++i) {
        for (int j = 0; j < route_count; ++j) {
            const std::int32_t e =
                call.experts[static_cast<std::size_t>(checked[i]) * route_count + j];
            if (call.computed(e)) { by_record[bank.map[e]].push_back({static_cast<int>(i), j}); }
        }
    }
    const auto zero = [&] { return std::vector<double>(c * kHidden, 0.0); };
    std::vector<Reference> partial(kThreads, Reference{zero(), zero(), zero(), {}});
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int w = 0; w < kThreads; ++w) {
        workers.emplace_back([&, w] {
            std::vector<double> x(kHidden), h(kInter), hq;
            for (int d = w; d < kDistinct; d += kThreads) {
                const auto& units = by_record[d];
                if (units.empty()) { continue; }
                std::vector<std::vector<double>> hs(units.size()), hqs(units.size());
                for (std::size_t u = 0; u < units.size(); ++u) {
                    const auto t = static_cast<std::size_t>(checked[units[u].first]);
                    for (int k = 0; k < kHidden; ++k) {
                        x[k] = static_cast<double>(call.codes[t * kHidden + k]) *
                               static_cast<double>(call.scales[t * kGroups + k / 32]);
                    }
                    for (int row = 0; row < kInter; ++row) {
                        const double g =
                            dot(bank.gate[d].data() + static_cast<std::size_t>(row) * kHidden,
                                x.data(), kHidden);
                        const double v =
                            dot(bank.up[d].data() + static_cast<std::size_t>(row) * kHidden,
                                x.data(), kHidden);
                        const double gc = std::min(g, 10.0);
                        h[row]          = gc / (1.0 + std::exp(-gc)) * std::clamp(v, -10.0, 10.0);
                    }
                    quantize_a8(h, hq);
                    hs[u]  = h;
                    hqs[u] = hq;
                    const double weight =
                        call.weights[t * route_count + static_cast<std::size_t>(units[u].second)];
                    for (const auto& [k, change] : find_ties(h)) {
                        Tie tie{static_cast<std::size_t>(units[u].first),
                                std::vector<double>(kHidden)};
                        for (std::size_t row = 0; row < tie.delta.size(); ++row) {
                            tie.delta[row] =
                                weight * change *
                                static_cast<double>(
                                    bank.down[d][row * kInter + static_cast<std::size_t>(k)]);
                        }
                        partial[w].ties.push_back(std::move(tie));
                    }
                }
                for (int row = 0; row < kHidden; ++row) {
                    const float* dr = bank.down[d].data() + static_cast<std::size_t>(row) * kInter;
                    for (std::size_t u = 0; u < units.size(); ++u) {
                        const auto [i, j]    = units[u];
                        const auto t         = static_cast<std::size_t>(checked[i]);
                        const double weight  = call.weights[t * route_count + j];
                        const std::size_t at = static_cast<std::size_t>(i) * kHidden + row;
                        const double cq      = weight * dot(dr, hqs[u].data(), kInter);
                        partial[w].r[at] += weight * dot(dr, hs[u].data(), kInter);
                        partial[w].rq[at] += cq;
                        partial[w].a[at] += std::fabs(cq);
                    }
                }
            }
        });
    }
    for (auto& w : workers) { w.join(); }
    Reference ref{zero(), zero(), zero(), {}};
    for (Reference& p : partial) {
        std::ranges::move(p.ties, std::back_inserter(ref.ties));
        for (std::size_t i = 0; i < ref.r.size(); ++i) {
            ref.r[i] += p.r[i];
            ref.rq[i] += p.rq[i];
            ref.a[i] += p.a[i];
        }
    }
    return ref;
}

// --- Checks -------------------------------------------------------------------------------------

struct Verdict {
    bool ok               = true;
    double worst_semantic = 0.0; // largest ||y - r|| / (2e-2 ||r||) over checked tokens
    double worst_conform  = 0.0; // the same for the conformance norm and elements
    double worst_e_q      = 0.0; // largest ||r_q - r|| / ||r|| (the A8 profile's own error)
    double worst_rel      = 0.0; // largest ||y - r|| / ||r||
    std::string failure;
};

void fail(Verdict& v, const std::string& what) {
    if (v.ok) { v.failure = what; }
    v.ok = false;
}

bool token_computed(const Call& call, int t) {
    for (int j = 0; j < call.routes; ++j) {
        if (call.computed(call.experts[static_cast<std::size_t>(t) * call.routes + j])) {
            return true;
        }
    }
    return false;
}

void check_numeric(const Bank& bank, const Call& call, const std::vector<float>& y,
                   const std::vector<int>& checked, Verdict& v) {
    const double u = call.tokens > kFp32ContributionMax ? kBf16Contribution : 0.0;
    for (const float value : y) {
        if (!std::isfinite(value)) {
            fail(v, "non-finite or unwritten output");
            return;
        }
    }
    Reference ref = oracle(bank, call, checked);
    for (std::size_t i = 0; i < checked.size(); ++i) {
        const auto t = static_cast<std::size_t>(checked[i]);
        if (!token_computed(call, checked[i])) {
            for (int k = 0; k < kHidden; ++k) {
                const float got = y[t * kHidden + k];
                if (got != 0.0F || std::signbit(got)) {
                    fail(v, "token " + std::to_string(t) + " without a computed entry is not +0");
                    break;
                }
            }
            continue;
        }
        resolve_ties(ref, i, y.data() + t * kHidden);
        double err2 = 0, conform2 = 0, eq2 = 0, r2 = 0, rq2 = 0, a2 = 0, rq_max = 0;
        for (int k = 0; k < kHidden; ++k) {
            const double got = y[t * kHidden + k];
            const double r   = ref.r[i * kHidden + k];
            const double rq  = ref.rq[i * kHidden + k];
            const double a   = ref.a[i * kHidden + k];
            err2 += (got - r) * (got - r);
            conform2 += (got - rq) * (got - rq);
            eq2 += (rq - r) * (rq - r);
            r2 += r * r;
            rq2 += rq * rq;
            a2 += a * a;
            rq_max = std::max(rq_max, std::fabs(rq));
        }
        for (int k = 0; k < kHidden; ++k) {
            const double got     = y[t * kHidden + k];
            const double rq      = ref.rq[i * kHidden + k];
            const double allowed = u * ref.a[i * kHidden + k] + kDelta * rq_max;
            const double ratio   = std::fabs(got - rq) / allowed;
            v.worst_conform      = std::max(v.worst_conform, ratio);
            if (!(ratio <= 1.0)) {
                fail(v, "element " + std::to_string(k) + " of token " + std::to_string(t) +
                            ": got " + std::to_string(got) + ", A8-profile oracle " +
                            std::to_string(rq));
            }
        }
        const double semantic = std::sqrt(err2) / (kSemantic * std::sqrt(r2));
        const double conform  = std::sqrt(conform2) / (u * std::sqrt(a2) + kDelta * std::sqrt(rq2));
        v.worst_semantic      = std::max(v.worst_semantic, semantic);
        v.worst_conform       = std::max(v.worst_conform, conform);
        v.worst_e_q           = std::max(v.worst_e_q, std::sqrt(eq2 / r2));
        v.worst_rel           = std::max(v.worst_rel, std::sqrt(err2 / r2));
        if (!(semantic <= 1.0) || !(conform <= 1.0)) {
            fail(v, "token " + std::to_string(t) + ": relative L2 " +
                        std::to_string(std::sqrt(err2 / r2)) + " (semantic " +
                        std::to_string(semantic) + ", conformance " + std::to_string(conform) +
                        " of allowed)");
        }
    }
}

// The reversed call's columns are the forward call's in reverse order, bit for bit.
void check_reversed(const Bank& bank, const Call& call, const std::vector<float>& y, Verdict& v) {
    const std::vector<float> yr = run(bank, reversed(call));
    for (int t = 0; t < call.tokens; ++t) {
        const auto forward  = static_cast<std::size_t>(t) * kHidden;
        const auto backward = static_cast<std::size_t>(call.tokens - 1 - t) * kHidden;
        const bool same     = std::equal(
            y.begin() + static_cast<std::ptrdiff_t>(forward),
            y.begin() + static_cast<std::ptrdiff_t>(forward + kHidden),
            yr.begin() + static_cast<std::ptrdiff_t>(backward), [](float a, float b) {
                return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
            });
        if (!same) {
            fail(v, "token " + std::to_string(t) + " differs when the tokens are reversed");
            return;
        }
    }
}

std::vector<int> sample_tokens(int n, int count) {
    std::vector<int> tokens;
    if (n <= count) {
        tokens.resize(static_cast<std::size_t>(n));
        std::iota(tokens.begin(), tokens.end(), 0);
        return tokens;
    }
    for (int i = 0; i < count; ++i) {
        tokens.push_back(static_cast<int>((static_cast<long long>(i) * (n - 1)) / (count - 1)));
    }
    return tokens;
}

// --- Driver -------------------------------------------------------------------------------------

struct Totals {
    int cases    = 0;
    int failures = 0;
};

void report(Totals& totals, const std::string& name, const Verdict& v) {
    ++totals.cases;
    if (!v.ok) { ++totals.failures; }
    std::printf(
        "  %-4s %-48s rel L2 <= %.2e (A8 profile %.2e)  semantic %.3f  conformance %.3f%s%s\n",
        v.ok ? "PASS" : "FAIL", name.c_str(), v.worst_rel, v.worst_e_q, v.worst_semantic,
        v.worst_conform, v.ok ? "" : "  ", v.failure.c_str());
    std::fflush(stdout);
}

// One routed call: numeric check of `samples` tokens, and the exact repeat (and, with `reverse`,
// reversal) checks.
void routed_case(Totals& totals, const Bank& bank, const Call& call, const std::string& name,
                 int samples, bool reverse) {
    const std::vector<float> y = run(bank, call);
    Verdict v;
    check_numeric(bank, call, y, sample_tokens(call.tokens, samples), v);
    if (run(bank, call) != y) { fail(v, "repeated call differs"); }
    if (reverse) { check_reversed(bank, call, y, v); }
    report(totals, name, v);
}

// `routes` experts forming the uniform-route set, distinct, spread over the ids.
std::vector<int> uniform_experts(std::mt19937_64& rng, int experts, int routes) {
    std::vector<int> pool(static_cast<std::size_t>(experts));
    std::iota(pool.begin(), pool.end(), 0);
    std::shuffle(pool.begin(), pool.end(), rng);
    pool.resize(static_cast<std::size_t>(routes));
    return pool;
}

// Two calls of eight columns whose token 0 has the same activation and route entries: in one,
// tokens 0..5 all route to token 0's experts (jobs of six or more columns); in the other, no other
// token does (jobs of one column). Token 0's output column must be the same bits in both, and
// both pass the numeric check.
void job_width_case(Totals& totals, const Bank& bank, std::mt19937_64& rng,
                    const std::string& name) {
    const int routes = ops::iq_routing_routes(bank.routing);
    Call shared;
    shared.tokens = 8;
    shared.routes = routes;
    fill_activations(shared, rng);
    fill_random_routes(shared, bank.experts, rng);
    const std::vector<int> fixed = uniform_experts(rng, bank.experts, routes);
    for (int t = 0; t < 6; ++t) {
        std::copy(fixed.begin(), fixed.end(),
                  shared.experts.begin() + static_cast<std::ptrdiff_t>(t) * routes);
    }
    Call alone = shared;
    std::vector<int> others;
    for (int e = 0; e < bank.experts; ++e) {
        if (std::find(fixed.begin(), fixed.end(), e) == fixed.end()) { others.push_back(e); }
    }
    // Consecutive indices into `others` keep a token's entries distinct (routes < others.size()).
    for (int t = 1; t < alone.tokens; ++t) {
        for (int j = 0; j < routes; ++j) {
            alone.experts[static_cast<std::size_t>(t) * routes + j] =
                others[static_cast<std::size_t>(t * routes + j) % others.size()];
        }
    }
    const std::vector<float> y_shared = run(bank, shared);
    const std::vector<float> y_alone  = run(bank, alone);
    Verdict v;
    check_numeric(bank, shared, y_shared, {0}, v);
    check_numeric(bank, alone, y_alone, {0}, v);
    const bool same = std::equal(
        y_shared.begin(), y_shared.begin() + kHidden, y_alone.begin(), [](float a, float b) {
            return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
        });
    if (!same) { fail(v, "token 0 differs between six-column and one-column jobs"); }
    report(totals, name, v);
}

void run_projection_timing() {
    constexpr IqExpertCodecPair pair{IqExpertCodec::Iq1M, IqExpertCodec::Iq1M};
    constexpr auto width = test::kIqTimingWidth;
    constexpr auto seed  = test::kIqTimingSeed;
    for (const int groups : {1, 2, 3}) {
        const test::IqGraphTiming layout(groups, false);
        const auto bank =
            make_bank(pair, IqExpertRouting::Target, seed, {}, width, 0, layout.mixed());
        for (const int tokens : {16, 47, 48, 49, 64}) {
            for (const bool empty : {false, true}) {
                if (groups == 1 && empty) { continue; }
                std::mt19937_64 rng(seed);
                Call call;
                call.tokens = tokens;
                fill_activations(call, rng);
                fill_uniform_routes(call, rng, {0, 1, 2, 3, 4, 5});
                test::IqGraphTiming timing(groups, empty);
                timing.route(call.experts, ops::kInactiveExpertRoute);
                static_cast<void>(run(bank, call, nullptr, &timing));
            }
        }
    }
}

using MixedPairs = std::array<IqExpertCodecPair, kDistinct>;

// Records 0..5 are routed by run_projection_buckets; 6 and 7 only widen the launch bounds. The
// routed ones cover every other codec in both projections, with MXFP4 in one plane only and in
// both.
constexpr MixedPairs kIqMixedPairs{{
    {IqExpertCodec::Iq1M, IqExpertCodec::Iq2Xxs},
    {IqExpertCodec::Mxfp4, IqExpertCodec::Iq2Xxs},
    {IqExpertCodec::Iq1M, IqExpertCodec::Iq2Xs},
    {IqExpertCodec::Iq2Xxs, IqExpertCodec::Iq1M},
    {IqExpertCodec::Iq2Xs, IqExpertCodec::Mxfp4},
    kDsparkPair,
    {IqExpertCodec::Iq1M, IqExpertCodec::Iq1M},
    {IqExpertCodec::Iq2Xs, IqExpertCodec::Iq2Xs},
}};
// MXB3 in either plane beside every other codec, MXFP4 included.
constexpr MixedPairs kMxb3MixedPairs{{
    {IqExpertCodec::Mxb3, IqExpertCodec::Iq1M},
    {IqExpertCodec::Mxfp4, IqExpertCodec::Mxb3},
    {IqExpertCodec::Mxb3, IqExpertCodec::Mxfp4},
    {IqExpertCodec::Iq2Xxs, IqExpertCodec::Mxb3},
    {IqExpertCodec::Mxb3, IqExpertCodec::Mxb3},
    {IqExpertCodec::Mxb3, IqExpertCodec::Iq2Xs},
    {IqExpertCodec::Iq2Xs, IqExpertCodec::Mxb3},
    {IqExpertCodec::Iq1M, IqExpertCodec::Mxb3},
}};

// VQ4B6 in either plane beside every other codec.
constexpr MixedPairs kVq4b6MixedPairs{{
    {IqExpertCodec::Vq4b6, IqExpertCodec::Iq1M},
    {IqExpertCodec::Mxb3, IqExpertCodec::Vq4b6},
    {IqExpertCodec::Vq4b6, IqExpertCodec::Mxfp4},
    {IqExpertCodec::Iq2Xxs, IqExpertCodec::Vq4b6},
    {IqExpertCodec::Vq4b6, IqExpertCodec::Vq4b6},
    {IqExpertCodec::Vq4b6, IqExpertCodec::Iq2Xs},
    {IqExpertCodec::Iq2Xs, IqExpertCodec::Vq4b6},
    {IqExpertCodec::Iq1M, IqExpertCodec::Vq4b6},
}};

// VQ4B7 in either plane beside every other codec.
constexpr MixedPairs kVq4b7MixedPairs{{
    {IqExpertCodec::Vq4b7, IqExpertCodec::Iq1M},
    {IqExpertCodec::Vq4b6, IqExpertCodec::Vq4b7},
    {IqExpertCodec::Vq4b7, IqExpertCodec::Vq4b6},
    {IqExpertCodec::Iq2Xxs, IqExpertCodec::Vq4b7},
    {IqExpertCodec::Vq4b7, IqExpertCodec::Vq4b7},
    {IqExpertCodec::Vq4b7, IqExpertCodec::Iq2Xs},
    {IqExpertCodec::Iq2Xs, IqExpertCodec::Vq4b7},
    {IqExpertCodec::Iq1M, IqExpertCodec::Vq4b7},
}};

// Records whose gate|up is VQ4B6 beside a down of IQ1_M, IQ2_XXS or VQ4B6, as in a pack that keeps
// low-bit downs. The routed six launch one gate|up bucket and three down buckets.
constexpr MixedPairs kVq4b6DownPairs{{
    {IqExpertCodec::Vq4b6, IqExpertCodec::Iq1M},
    {IqExpertCodec::Vq4b6, IqExpertCodec::Iq2Xxs},
    {IqExpertCodec::Vq4b6, IqExpertCodec::Vq4b6},
    {IqExpertCodec::Vq4b6, IqExpertCodec::Iq2Xxs},
    {IqExpertCodec::Vq4b6, IqExpertCodec::Iq1M},
    {IqExpertCodec::Vq4b6, IqExpertCodec::Iq1M},
    {IqExpertCodec::Mxb3, IqExpertCodec::Mxb3},
    {IqExpertCodec::Iq2Xs, IqExpertCodec::Iq2Xs},
}};

void run_projection_buckets(Totals& totals, bool sanitizer, const MixedPairs& pairs,
                            const std::string& label,
                            const std::vector<int>& widths = {ops::kIqCodeExpertsPerLayer,
                                                              ops::kIqExpertsPerLayer}) {
    constexpr std::uint64_t seed = 6138;
    const auto extents =
        sanitizer ? std::vector{5, 49} : std::vector{1, 4, 5, 8, 9, 16, 47, 48, 49, 96, 97, 4096};
    for (const auto width : widths) {
        const auto bank =
            make_bank(pairs.front(), IqExpertRouting::Target, seed, {}, width, 0, pairs);
        std::mt19937_64 rng(seed);
        for (const auto n : extents) {
            Call call;
            call.tokens = n;
            fill_activations(call, rng);
            const int end = width - kDistinct;
            const std::vector<int> routed{end + 5, end + 2, end, end + 4, end + 1, end + 3};
            fill_uniform_routes(call, rng, routed);
            call.local.assign(ops::kIqExpertMaskWords, ~std::uint32_t{0});
            // Leave fixed buckets open while tokens alternate missing slots and ownership.
            if (n != 4096) {
                call.local[(end + 3) / 32] &= ~(1U << ((end + 3) % 32));
                for (int t = 1; t < n; t += 2) {
                    call.experts[t * call.routes + 3] = ops::kInactiveExpertRoute;
                }
            } else {
                // One hot expert spans the entire wide schedule, with mixed slots at both ends.
                for (int t = 1; t + 1 < n; ++t) {
                    std::fill_n(call.experts.begin() + std::ptrdiff_t{t} * call.routes + 1,
                                call.routes - 1, ops::kInactiveExpertRoute);
                }
            }
            const auto y = run(bank, call);
            Verdict v;
            check_numeric(bank, call, y, sample_tokens(n, 4), v);
            report(totals,
                   label + " projection buckets E=" + std::to_string(width) +
                       " T=" + std::to_string(n),
                   v);
        }
    }
}

// The full sweep of one codec pair at `routing`. `extents` are the router-like call widths.
void run_mixed(Totals& totals) {
    constexpr IqExpertCodecPair pair{IqExpertCodec::Iq1M, IqExpertCodec::Iq1M};
    constexpr int width          = ops::kIqExpertsPerLayer;
    constexpr std::uint64_t seed = 1214;
    const auto bank =
        make_bank(pair, IqExpertRouting::Target, seed, random_experts(pair, seed), width, 2);
    std::mt19937_64 rng(seed);
    for (const int n : {1, 48, 49}) {
        Call call;
        call.tokens = n;
        fill_activations(call, rng);
        auto remote = 0;
        while ((bank.native[remote / 32] & (1U << (remote % 32))) != 0) { ++remote; }
        std::vector<int> routes{width - 1, remote};
        for (int e = remote + 1; routes.size() < ops::kIqExpertRoutesPerToken; ++e) {
            if ((bank.native[e / 32] & (1U << (e % 32))) == 0) { routes.push_back(e); }
        }
        fill_uniform_routes(call, rng, routes);
        call.local.assign(ops::kIqExpertMaskWords, ~std::uint32_t{0});
        call.local[remote / 32] &= ~(1U << (remote % 32));
        const auto y = run(bank, call);
        Verdict v;
        check_numeric(bank, call, y, sample_tokens(n, 3), v);
        report(totals, "mixed native MXFP4 and IQ1_M T=" + std::to_string(n), v);
    }
}

void run_pair(IqExpertCodecPair pair, IqExpertRouting routing, std::uint64_t seed,
              const std::vector<int>& extents, const std::vector<int>& per_expert, Totals& totals) {
    const std::string pair_name =
        std::string(codec_name(pair.gate_up)) + "/" + codec_name(pair.down);
    std::printf("%s (record %lld bytes)\n", pair_name.c_str(),
                static_cast<long long>(ops::iq_expert_record_bytes(pair)));
    const Bank bank  = make_bank(pair, routing, seed, random_experts(pair, seed));
    const int routes = ops::iq_routing_routes(routing);
    std::mt19937_64 rng(seed ^ 0xC0FFEEULL);

    for (const int n : extents) {
        Call call;
        call.tokens = n;
        call.routes = routes;
        fill_activations(call, rng);
        fill_random_routes(call, bank.experts, rng);
        routed_case(totals, bank, call, "routed T=" + std::to_string(n), n >= 1024 ? 12 : 24,
                    n <= 300);
    }

    // Every one of the routing's experts per token at exactly T columns: the job splits of each
    // route.
    const std::vector<int> fixed = uniform_experts(rng, bank.experts, routes);
    for (const int t : per_expert) {
        Call call;
        call.tokens = t;
        call.routes = routes;
        fill_activations(call, rng);
        fill_uniform_routes(call, rng, fixed);
        routed_case(totals, bank, call, "per-expert T=" + std::to_string(t), 8, false);
    }
    job_width_case(totals, bank, rng, "job width T=8");
}

// At B4/K4 and B10/K4, row 0 has only its anchor. The latter has T=50 and 46 live columns,
// straddling the FP32/BF16 contribution boundary. Hot experts put live entries in different
// lanes and jobs after dropping the padding.
void check_padding(Totals& totals, const Bank& bank, std::mt19937_64& rng, int tokens,
                   const std::vector<std::uint32_t>& local) {
    Call call;
    call.tokens = tokens;
    call.routes = ops::kIqExpertRoutesPerToken;
    call.local  = local;
    fill_activations(call, rng);
    fill_uniform_routes(call, rng, {1, 2, 3, 4, 5, 6});
    for (std::size_t t = 1; t <= 4; ++t) { call.experts[t * call.routes] = 0; }
    const auto dense = run(bank, call);
    std::fill_n(call.experts.begin() + call.routes, 4 * call.routes, ops::kInactiveExpertRoute);
    // Expert 0 is local but unreadable. Memcheck catches grouping that clamps -1 to 0 and
    // schedules a record read even if merge discards the contribution. The nonzero weights
    // likewise ensure it is the inactive id, not its weight, that disables execution.
    DeviceBuffer records(bank.table->bytes);
    cuda_check(cudaMemcpy(records.p, bank.table->p, records.bytes, cudaMemcpyDeviceToDevice),
               "copy record table");
    cuda_check(cudaMemset(records.p, 0, sizeof(std::uint64_t)), "remove expert 0 record");
    const auto padded = run(bank, call, &records);
    Verdict v;
    check_numeric(bank, call, padded, {0, 1, 2, 3, 4, 5, tokens - 1}, v);
    for (int t = 0; t < tokens; ++t) {
        if (t >= 1 && t <= 4) { continue; }
        const auto offset = static_cast<std::ptrdiff_t>(t) * kHidden;
        const auto first  = dense.begin() + offset;
        const bool same =
            std::equal(first, first + kHidden, padded.begin() + offset, [](float a, float b) {
                return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
            });
        if (!same) {
            fail(v, "live token " + std::to_string(t) + " changed under padding");
            break;
        }
    }
    report(totals, "padded row T=" + std::to_string(tokens), v);
}

// The cases every pair does not need: local-expert bitsets, mapped host records, and a prefill
// sub-chunk with a hot expert.
// The full suite's extents, or the --sanitizer subset: one bitset call per route, one mapped-host
// call and a hot expert split over several wide jobs, at small T.
enum class SpecialScope : std::uint8_t { Full, Sanitizer };

void run_special(IqExpertCodecPair pair, IqExpertRouting routing, std::uint64_t seed,
                 Totals& totals, SpecialScope scope = SpecialScope::Full) {
    const bool full = scope == SpecialScope::Full;
    const std::string pair_name =
        std::string(codec_name(pair.gate_up)) + "/" + codec_name(pair.down);
    std::printf("%s special cases\n", pair_name.c_str());
    const int width        = routing == IqExpertRouting::Target ? 309 : 0;
    const Bank bank        = make_bank(pair, routing, seed, random_experts(pair, seed), width);
    const int expert_count = bank.experts;
    const int route_count  = ops::iq_routing_routes(routing);
    std::mt19937_64 rng(seed ^ 0xBEEFULL);
    std::vector<std::uint32_t> local(static_cast<std::size_t>(ops::iq_expert_mask_words(routing)),
                                     0);
    for (int e = 0; e < expert_count; ++e) {
        if (std::uniform_int_distribution<int>(0, 9)(rng) < 4) { local[e / 32] |= 1U << (e % 32); }
    }
    if (routing == IqExpertRouting::Target) {
        check_padding(totals, bank, rng, 20, {});
        std::vector<std::uint32_t> split(static_cast<std::size_t>(ops::kIqExpertMaskWords), 0);
        split[0] = 0b01010101;
        check_padding(totals, bank, rng, 50, split);
    }
    for (const int n : full ? std::vector<int>{1, 6, 48, 300} : std::vector<int>{6, 300}) {
        Call call;
        call.tokens = n;
        call.routes = route_count;
        fill_activations(call, rng);
        fill_random_routes(call, expert_count, rng);
        call.local = local;
        // Token 0 has no local entry.
        for (int j = 0; j < route_count; ++j) {
            if (call.computed(call.experts[j])) {
                for (int e = 0; e < expert_count; ++e) {
                    bool used = false;
                    for (int k = 0; k < route_count; ++k) { used |= call.experts[k] == e; }
                    if (!call.computed(e) && !used) {
                        call.experts[j] = e;
                        break;
                    }
                }
            }
        }
        if (width != 0 && n > 1) {
            const int last = width - 1;
            auto second    = std::span{call.experts}.subspan(route_count, route_count);
            if (std::ranges::find(second, last) == second.end()) { second.front() = last; }
            call.local[last / 32] |= 1U << (last % 32);
        }
        routed_case(totals, bank, call, "local bitset T=" + std::to_string(n), 16, n <= 48);
    }
    for (const int n : full ? std::vector<int>{1, 8, 200} : std::vector<int>{8}) {
        Call call;
        call.tokens = n;
        call.routes = route_count;
        fill_activations(call, rng);
        fill_random_routes(call, expert_count, rng);
        call.host_records = true;
        routed_case(totals, bank, call, "mapped host records T=" + std::to_string(n), 12, false);
    }
    {
        // 4096 columns (200 for --sanitizer), half of them also routing to one hot expert, which
        // the wide route splits over several 64-column jobs.
        Call call;
        call.tokens = full ? ops::kIqExpertsMaxTokens : 200;
        call.routes = route_count;
        fill_activations(call, rng);
        fill_random_routes(call, expert_count, rng);
        const int hot = 17;
        for (int t = 0; t < call.tokens; t += 2) {
            bool present = false;
            for (int j = 0; j < route_count; ++j) {
                present |= call.experts[static_cast<std::size_t>(t) * route_count + j] == hot;
            }
            if (!present) { call.experts[static_cast<std::size_t>(t) * route_count + 2] = hot; }
        }
        routed_case(totals, bank, call,
                    "prefill T=" + std::to_string(call.tokens) + " (hot expert)", 16, false);
    }
}

// --- Real artifact ------------------------------------------------------------------------------

IqExpertCodec artifact_codec(artifact::NumericFormat format) {
    switch (format) {
    case artifact::NumericFormat::GGML_IQ1_M:
        return IqExpertCodec::Iq1M;
    case artifact::NumericFormat::GGML_IQ2_XXS:
        return IqExpertCodec::Iq2Xxs;
    case artifact::NumericFormat::GGML_IQ2_XS:
        return IqExpertCodec::Iq2Xs;
    case artifact::NumericFormat::MXFP4_E2M1:
        return IqExpertCodec::Mxfp4;
    default:
        throw std::runtime_error("routed expert tensor: not an expert record format");
    }
}

struct LayerPlanes {
    IqExpertCodecPair pair;
    IqExpertRouting routing;
    artifact::PayloadSpan gate_up;
    artifact::PayloadSpan down;
};

// The routed-expert planes under `prefix` (a target layer's or a DSpark stage's).
LayerPlanes layer_planes(const artifact::Reader& reader, const std::string& prefix,
                         IqExpertRouting routing) {
    const auto tensor = [&](const std::string& name) -> const artifact::TensorDescriptor& {
        const artifact::ObjectDescriptor* object = reader.find(name);
        const auto* t =
            object != nullptr ? std::get_if<artifact::TensorDescriptor>(object) : nullptr;
        if (t == nullptr || t->layout != artifact::StorageLayout::IqLaneTilesV1) {
            throw std::runtime_error(name + ": missing or not iq-lane-tiles-v1");
        }
        return *t;
    };
    const artifact::TensorDescriptor& gate_up = tensor(prefix + "gate_up");
    const artifact::TensorDescriptor& down    = tensor(prefix + "down");
    const IqExpertCodecPair pair{artifact_codec(gate_up.format), artifact_codec(down.format)};
    const auto experts = static_cast<std::uint64_t>(routing == IqExpertRouting::Target
                                                        ? ops::kIqCoreExpertsPerLayer
                                                        : ops::kDsparkExpertsPerStage);
    if (gate_up.bytes != experts * ops::iq_gate_up_plane_bytes(pair.gate_up) ||
        down.bytes != experts * ops::iq_down_plane_bytes(pair.down)) {
        throw std::runtime_error(prefix + ": plane bytes differ from the record contract");
    }
    return {pair, routing, reader.payload(gate_up), reader.payload(down)};
}

// Expert d of the bank is artifact expert (E / 8) d + 7 (spread over the E).
ExpertSource artifact_experts(const LayerPlanes& planes) {
    return [&planes](int d, test::iq_record::Expert& expert, std::vector<std::uint8_t>& record) {
        const std::size_t e = static_cast<std::size_t>((planes.routing == IqExpertRouting::Target
                                                            ? ops::kIqCoreExpertsPerLayer
                                                            : ops::kDsparkExpertsPerStage) /
                                                       kDistinct) *
                                  static_cast<std::size_t>(d) +
                              7;
        const auto gate_up_bytes =
            static_cast<std::size_t>(ops::iq_gate_up_plane_bytes(planes.pair.gate_up));
        const auto down_bytes =
            static_cast<std::size_t>(ops::iq_down_plane_bytes(planes.pair.down));
        record.resize(gate_up_bytes + down_bytes);
        std::memcpy(record.data(), planes.gate_up.data.data() + e * gate_up_bytes, gate_up_bytes);
        std::memcpy(record.data() + gate_up_bytes, planes.down.data.data() + e * down_bytes,
                    down_bytes);
        expert = test::iq_record::unpack_record(planes.pair, record.data());
        if (test::iq_record::pack_record(expert) != record) {
            throw std::runtime_error("artifact expert " + std::to_string(e) +
                                     ": record does not repack exactly");
        }
    };
}

// The kDistinct records of codec pair `pair` that tools/parity/deepseek_v4_1_flash/book_records.py
// stored in `path`: `title` padded with zeros to the header's size, then the records back to back.
ExpertSource file_experts(const std::filesystem::path& path, IqExpertCodecPair pair,
                          const std::string& title) {
    constexpr std::size_t kHeaderBytes = 32;
    const auto bytes     = static_cast<std::size_t>(ops::iq_expert_record_bytes(pair));
    std::string expected = title;
    expected.resize(kHeaderBytes, '\0');
    std::string header(kHeaderBytes, '\0');
    std::ifstream stored(path, std::ios::binary);
    if (!stored.read(header.data(), static_cast<std::streamsize>(kHeaderBytes)) ||
        header != expected ||
        std::filesystem::file_size(path) != kHeaderBytes + bytes * kDistinct) {
        throw std::runtime_error(path.string() + ": not eight records with the header " + title);
    }
    return [=](int d, test::iq_record::Expert& expert, std::vector<std::uint8_t>& record) {
        record.resize(bytes);
        std::ifstream file(path, std::ios::binary);
        file.seekg(static_cast<std::streamoff>(kHeaderBytes + bytes * static_cast<std::size_t>(d)));
        if (!file.read(reinterpret_cast<char*>(record.data()),
                       static_cast<std::streamsize>(bytes))) {
            throw std::runtime_error(path.string() + ": read failed");
        }
        expert = test::iq_record::unpack_record(pair, record.data());
        if (test::iq_record::pack_record(expert) != record) {
            throw std::runtime_error(path.string() + ": a record does not repack exactly");
        }
    };
}

void run_stored_records(IqExpertCodecPair pair, IqExpertRouting routing, const ExpertSource& source,
                        const std::string& label, std::uint64_t seed, Totals& totals) {
    const std::string name = label + " " + codec_name(pair.gate_up) + "/" + codec_name(pair.down);
    std::printf("%s\n", name.c_str());
    const Bank bank = make_bank(pair, routing, seed, source);
    std::mt19937_64 rng(seed ^ 0xA77ULL);
    for (const int n : {1, 3, 8, 48, 49, ops::kIqExpertsMaxTokens}) {
        Call call;
        call.tokens = n;
        call.routes = ops::iq_routing_routes(routing);
        fill_activations(call, rng);
        fill_random_routes(call, bank.experts, rng);
        routed_case(totals, bank, call, name + " routed T=" + std::to_string(n), 16, false);
    }
}

// The GGUF's eight layer codec pairs.
constexpr std::array<IqExpertCodecPair, 8> kPairs = {{
    {IqExpertCodec::Iq1M, IqExpertCodec::Iq1M},
    {IqExpertCodec::Iq1M, IqExpertCodec::Iq2Xxs},
    {IqExpertCodec::Iq2Xxs, IqExpertCodec::Iq1M},
    {IqExpertCodec::Iq2Xxs, IqExpertCodec::Iq2Xxs},
    {IqExpertCodec::Iq2Xs, IqExpertCodec::Iq1M},
    {IqExpertCodec::Iq2Xxs, IqExpertCodec::Iq2Xs},
    {IqExpertCodec::Iq2Xs, IqExpertCodec::Iq2Xxs},
    {IqExpertCodec::Iq2Xs, IqExpertCodec::Iq2Xs},
}};

std::vector<int> job_splits() { return {1, 3, 4, 5, 8, 9, 17, 48, 49, 64, 65, 300}; }

// Every extent for a codec beside itself, the route boundaries for a pair of two codecs.
void run_target_pair(IqExpertCodecPair pair, std::uint64_t seed, Totals& totals) {
    const std::vector<int> full = {1,  2,  3,  4,  5,  6,   8,   12,  16,  20,   24,
                                   36, 48, 49, 64, 96, 128, 129, 200, 512, 1000, 4096};
    if (pair.gate_up == pair.down) {
        run_pair(pair, IqExpertRouting::Target, seed, full, job_splits(), totals);
    } else {
        run_pair(pair, IqExpertRouting::Target, seed, {1, 4, 8, 48, 49, 4096}, {9, 49}, totals);
    }
}

// Each kernel route of one codec pair once, with a short check, and both job-width mappings.
void run_sanitizer_pair(IqExpertCodecPair pair, IqExpertRouting routing, std::uint64_t seed,
                        Totals& totals) {
    const Bank bank = make_bank(pair, routing, seed, random_experts(pair, seed));
    std::mt19937_64 rng(seed);
    for (const int n : {1, 8, 49}) {
        Call call;
        call.tokens = n;
        call.routes = ops::iq_routing_routes(routing);
        fill_activations(call, rng);
        fill_random_routes(call, bank.experts, rng);
        const std::vector<float> y = run(bank, call);
        Verdict v;
        check_numeric(bank, call, y, sample_tokens(n, 2), v);
        report(totals,
               std::string(codec_name(pair.gate_up)) + "/" + codec_name(pair.down) +
                   " T=" + std::to_string(n),
               v);
    }
    job_width_case(totals, bank, rng,
                   std::string(codec_name(pair.gate_up)) + "/" + codec_name(pair.down) +
                       " job width T=8");
}

// The cases of one book-coded format: its own pair, pairs with it in one plane, special cases and
// mixed launches with it beside every other codec.
struct BookCodec {
    IqExpertCodec codec;
    // The definition of its stored bytes, as in book_records.py.
    int revision;
    const MixedPairs& mixed;

    [[nodiscard]] IqExpertCodecPair pair() const { return {codec, codec}; }
};

constexpr BookCodec kMxb3{IqExpertCodec::Mxb3, 1, kMxb3MixedPairs};
constexpr BookCodec kVq4b6{IqExpertCodec::Vq4b6, 2, kVq4b6MixedPairs};
constexpr BookCodec kVq4b7{IqExpertCodec::Vq4b7, 1, kVq4b7MixedPairs};

void run_book_codec(const BookCodec& book, Totals& totals, SpecialScope scope) {
    std::uint64_t seed = 20261221;
    if (scope == SpecialScope::Sanitizer) {
        run_sanitizer_pair(book.pair(), IqExpertRouting::Target, seed++, totals);
        run_special(book.pair(), IqExpertRouting::Target, seed++, totals, scope);
        run_projection_buckets(totals, true, book.mixed, codec_name(book.codec));
        return;
    }
    for (const IqExpertCodecPair& pair :
         {book.pair(), IqExpertCodecPair{book.codec, IqExpertCodec::Iq2Xs},
          IqExpertCodecPair{IqExpertCodec::Iq1M, book.codec}}) {
        run_target_pair(pair, seed++, totals);
    }
    run_special(book.pair(), IqExpertRouting::Target, seed++, totals);
    run_projection_buckets(totals, false, book.mixed, codec_name(book.codec));
}

} // namespace

int main(int argc, char** argv) {
    if (const int status = test::require_cuda(); status != 0) { return status; }
    try {
        const bool real = argc > 1 && std::string(argv[1]) == "--real";
        Totals totals;
        const std::string_view mode = argc > 1 ? argv[1] : "";
        if (mode == "--mixed-speed") {
            run_projection_timing();
            return 0;
        }
        if (mode == "--mixed" || mode == "--mixed-sanitizer") {
            const bool sanitizer = mode == "--mixed-sanitizer";
            run_projection_buckets(totals, sanitizer, kIqMixedPairs, "IQ");
            run_projection_buckets(totals, sanitizer, kMxb3.mixed, "MXB3");
            run_projection_buckets(totals, sanitizer, kVq4b6.mixed, "VQ4B6");
            run_projection_buckets(totals, sanitizer, kVq4b7.mixed, "VQ4B7");
        } else if (mode == "--narrow") {
            // Tables with fewer experts than the cal1 core.
            run_projection_buckets(totals, false, kIqMixedPairs, "IQ", {14, 129, 191});
            run_projection_buckets(totals, false, kMxb3.mixed, "MXB3", {14, 129, 191});
            run_projection_buckets(totals, false, kVq4b6.mixed, "VQ4B6", {14, 129, 191});
            run_projection_buckets(totals, false, kVq4b7.mixed, "VQ4B7", {14, 129, 191});
        } else if (mode == "--vq4b6-downs") {
            run_projection_buckets(totals, false, kVq4b6DownPairs, "VQ4B6 low-bit downs",
                                   {129, ops::kIqCodeExpertsPerLayer, ops::kIqExpertsPerLayer});
        } else if (mode.starts_with("--mxb3") || mode.starts_with("--vq4b")) {
            const BookCodec& book = mode.starts_with("--mxb3")    ? kMxb3
                                    : mode.starts_with("--vq4b6") ? kVq4b6
                                                                  : kVq4b7;
            const auto slug       = ops::iq_codec_traits(book.codec).slug;
            const auto name       = mode.substr(2, slug.size());
            const auto cases      = name == slug ? mode.substr(2 + slug.size()) : "?";
            if (cases == "-records" && argc == 3) {
                const std::string title{slug};
                run_stored_records(
                    book.pair(), IqExpertRouting::Target,
                    file_experts(argv[2], book.pair(),
                                 title + " records " + std::to_string(book.revision) + "\n"),
                    "encoded", 11, totals);
            } else if (cases.empty() || cases == "-sanitizer") {
                run_book_codec(book, totals,
                               cases.empty() ? SpecialScope::Full : SpecialScope::Sanitizer);
            } else {
                throw std::invalid_argument("expected --CODEC, --CODEC-sanitizer or "
                                            "--CODEC-records FILE");
            }
        } else if (real) {
            const char* weights = std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS");
            if (weights == nullptr || *weights == '\0') {
                std::printf("SKIP: NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS is not set\n");
                return kSkip;
            }
            const artifact::Reader reader{std::filesystem::path(weights)};
            // One layer of each codec pair, in the order of kPairs.
            for (const int layer : {0, 7, 11, 10, 17, 23, 38, 39}) {
                const LayerPlanes planes = layer_planes(
                    reader, "text/layers/" + std::to_string(layer) + "/routed_experts/",
                    IqExpertRouting::Target);
                run_stored_records(planes.pair, planes.routing, artifact_experts(planes),
                                   "layer " + std::to_string(layer),
                                   static_cast<std::uint64_t>(layer) + 1, totals);
            }
            // The DSpark stages, when the artifact holds the drafter.
            if (reader.find("dspark/stages/0/routed_experts/gate_up") != nullptr) {
                for (int stage = 0; stage < 3; ++stage) {
                    const LayerPlanes planes = layer_planes(
                        reader, "dspark/stages/" + std::to_string(stage) + "/routed_experts/",
                        IqExpertRouting::Dspark);
                    run_stored_records(planes.pair, planes.routing, artifact_experts(planes),
                                       "dspark stage " + std::to_string(stage),
                                       static_cast<std::uint64_t>(stage) + 101, totals);
                }
            }
        } else if (test::sanitizer_scope(argc, argv)) {
            run_mixed(totals);
            // Every codec in both projections, each kernel route once.
            const std::array<std::pair<IqExpertCodecPair, IqExpertRouting>, 7> pairs = {{
                {{IqExpertCodec::Iq1M, IqExpertCodec::Iq2Xxs}, IqExpertRouting::Target},
                {{IqExpertCodec::Iq2Xxs, IqExpertCodec::Iq2Xs}, IqExpertRouting::Target},
                {{IqExpertCodec::Iq2Xs, IqExpertCodec::Iq1M}, IqExpertRouting::Target},
                {kMxb3.pair(), IqExpertRouting::Target},
                {kVq4b6.pair(), IqExpertRouting::Target},
                {kVq4b7.pair(), IqExpertRouting::Target},
                {kDsparkPair, IqExpertRouting::Dspark},
            }};
            std::uint64_t seed                                                       = 7;
            for (const auto& [pair, routing] : pairs) {
                run_sanitizer_pair(pair, routing, seed++, totals);
            }
            // The local-expert bitset of helper-split rounds, records in mapped host memory and
            // an expert split over several jobs.
            run_special({IqExpertCodec::Iq2Xs, IqExpertCodec::Iq1M}, IqExpertRouting::Target, seed,
                        totals, SpecialScope::Sanitizer);
        } else {
            run_mixed(totals);
            std::uint64_t seed = 20261129;
            for (const IqExpertCodecPair& pair : kPairs) { run_target_pair(pair, seed++, totals); }
            run_book_codec(kMxb3, totals, SpecialScope::Full);
            run_book_codec(kVq4b6, totals, SpecialScope::Full);
            run_book_codec(kVq4b7, totals, SpecialScope::Full);
            // DSpark: drafts of one to twelve lanes are 5 to 60 columns.
            const std::vector<int> dspark = {1,  2,  3,  4,  5,  6,  8,  10, 15,  20,  25,
                                             30, 40, 45, 48, 49, 50, 55, 60, 128, 4096};
            run_pair(kDsparkPair, IqExpertRouting::Dspark, seed++, dspark, job_splits(), totals);
            run_special({IqExpertCodec::Iq2Xs, IqExpertCodec::Iq1M}, IqExpertRouting::Target,
                        seed++, totals);
            run_special(kDsparkPair, IqExpertRouting::Dspark, seed++, totals);
        }
        std::printf("%d cases, %d failed\n", totals.cases, totals.failures);
        return totals.failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
