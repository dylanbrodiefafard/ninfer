// Public benchmark of one routed-expert layer (ninfer::ops::moe_experts) at a registered geometry,
// Qwen3.8-Flash-Next (the default), Qwen4-35B-A3B (--geometry qwen4) or Mistral 5 Nano
// (--geometry nano, whose DRAM figures count whole records although the down projection reads only
// the columns that some token activates).
//
// Every routed expert has its own record (Flash-Next: 32 of the 512 in NVFP4G16, the rest in F3G32,
// close to the chosen mix; Qwen4: all 256 in NVFP4G16); the shared expert is in VRAM, an NVFP4G16
// record (Flash-Next) or three FP8 row-scaled matrices (Qwen4). One measurement is one CUDA Graph
// replay of the Op with the L2 flushed beforehand. Bytes count each distinct routed record once:
// host records as PCIe bytes, VRAM records plus the shared expert as DRAM bytes.
//
// The decode suite does not reproduce the Op's cost inside Engine rounds, and it can rank routes
// the wrong way: at Qwen4 eight-token calls it measured a candidate stream route 13% faster than
// the queued route, while Engine rounds (round time with and without the Op, divided by the 40
// layers) gave the queued route 60.0 against 63.6 us per layer at C8 decode and 51.9 against 52.8
// us at one lane verifying seven drafts. Decide between
// routes on Engine round time.
//
// Two suites:
//   placement  k distinct uniformly random experts per token, or skewed (per-expert bias, so
//              fewer distinct experts and some with more tokens than one tile), with every record
//              in VRAM, in device-mapped pinned host memory, or mixed (odd experts on the host);
//              no deferral. Each point runs the activation profiles --activations selects (A16,
//              A8, or both, the default).
//   decode     the decode and verification band as the Program runs it: L lanes of D consecutive
//              tokens with recorded-trace expert reuse (see make_lane_routes) and records in VRAM.
//              Each point runs five cache states: no deferral; a deferral with nothing deferred (a
//              layer whose misses admitted nothing); m deferred experts read from VRAM slots
//              after a ready event with no copy (the Op's own cost of admitted misses); the same m
//              experts copied into their slots by moe_expert_cache_fill on the forked stream
//              before ready (an admitted-miss layer as the Program runs it); and the same m
//              experts read through mapped host memory with nothing deferred (misses the admission
//              filter rejected). m is a tenth of the distinct routed experts, at least one, close
//              to the miss rate at four lanes, or the --mapped count (capped at the distinct
//              routed experts), the controlled knob for the cost of mapped reads.
#include "ninfer/ops/moe_expert_cache.h"
#include "ninfer/ops/moe_experts.h"

#include "core/device.h"
#include "ninfer_bench_common.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::bench;

namespace {

constexpr std::size_t kL2FlushBytes       = 256ULL << 20;
constexpr double kRtx5090SustainedReadGBs = 1674.5;
// Kernel reads of mapped pinned memory on the PCIe Gen5 link (the fill microbenchmark's roof).
constexpr double kPcieMappedReadGBs = 48.0;

double shared_expert_bytes(const ops::MoeGeometry& geometry) {
    if (!geometry.has_shared_expert()) { return 0.0; }
    if (geometry.shared_codec == ops::MoeSharedCodec::Nvfp4Record) {
        return static_cast<double>(geometry.record_bytes(ops::MoeExpertCodec::Nvfp4G16));
    }
    // E4M3 codes and BF16 row multipliers of gate, up [I,H] and down [H,I].
    const double elements = 3.0 * geometry.hidden * geometry.intermediate;
    return elements + 2.0 * (2.0 * geometry.intermediate + geometry.hidden);
}

// Payload bytes of an FP8_E4M3FN_ROW_BF16S RowScale matrix: the codes, then the BF16 multipliers
// at the next 256-byte boundary.
std::size_t fp8_scale_offset(std::int32_t rows, std::int32_t inputs) {
    return (static_cast<std::size_t>(rows) * inputs + 255) / 256 * 256;
}

std::size_t fp8_payload_bytes(std::int32_t rows, std::int32_t inputs) {
    return fp8_scale_offset(rows, inputs) + static_cast<std::size_t>(rows) * 2;
}

// The Weight of an FP8 row-scaled matrix [rows, inputs] whose payload is at `payload`.
Weight fp8_weight(void* payload, std::int32_t rows, std::int32_t inputs) {
    const std::size_t offset = fp8_scale_offset(rows, inputs);
    Weight weight;
    weight.payload         = payload;
    weight.payload_bytes   = fp8_payload_bytes(rows, inputs);
    weight.qtype           = QType::FP8_E4M3FN_ROW_BF16S;
    weight.group_size      = static_cast<std::uint32_t>(inputs);
    weight.shape[0]        = rows;
    weight.shape[1]        = inputs;
    weight.padded_shape[0] = rows;
    weight.padded_shape[1] = inputs;
    weight.ndim            = 2;
    weight.qdata           = payload;
    weight.scales          = static_cast<std::uint8_t*>(payload) + offset;
    weight.n               = rows;
    weight.k               = inputs;
    weight.group           = inputs;
    weight.layout          = QuantLayout::RowScale;
    weight.scale_dtype     = DType::BF16;
    weight.scale_ne[0]     = rows;
    weight.scale_nb[0]     = 2;
    weight.scale_nb[1] = weight.scale_nb[2] = weight.scale_nb[3] = std::int64_t{rows} * 2;
    return weight;
}

// The first columns of Nano's synthetic up matrices, which shift every up row's product below zero.
constexpr int kNanoShiftColumns = 64;

// One Nano record for every expert. The up codes are random except for the value -1 in the shift
// columns, and every block scale is 1. With nano_input's activations an up product is normal with
// a mean of -0.82 standard deviations, so 21% of the clamped ReLU² results are nonzero, as on
// recorded coding-agent routes (22%). The down bytes, 0x7F, are a valid code pair and scale alike.
std::vector<std::uint8_t> nano_record() {
    constexpr auto kChunk = static_cast<std::size_t>(ops::kMoeMxfp4ChunkBytes);
    constexpr auto& kG    = ops::kNanoMoe;
    std::vector<std::uint8_t> record(static_cast<std::size_t>(kG.record_bytes(kG.base_codec())),
                                     0x7F);
    std::mt19937 rng(5);
    std::uniform_int_distribution<int> byte(0, 255);
    for (std::int64_t chunk = 0; chunk < kG.gate_up_chunks(); ++chunk) {
        for (std::size_t i = 128; i < kChunk; ++i) {
            const auto column = static_cast<std::int64_t>((i - 128) / 16 % 4) * 32 +
                                chunk % kG.gate_up_k_chunks() * ops::kMoeChunkK;
            record[static_cast<std::size_t>(chunk) * kChunk + i] =
                column < kNanoShiftColumns ? std::uint8_t{0xAA}
                                           : static_cast<std::uint8_t>(byte(rng));
        }
    }
    return record;
}

// BF16 [768, tokens]: 1 in the shift columns, standard normal values in the others.
DeviceBuffer nano_input(int tokens) {
    const std::int32_t hidden = ops::kNanoMoe.hidden;
    std::mt19937 rng(17);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<std::uint16_t> x(static_cast<std::size_t>(hidden) * tokens);
    for (std::size_t i = 0; i < x.size(); ++i) {
        const float value = static_cast<int>(i % hidden) < kNanoShiftColumns ? 1.0F : normal(rng);
        x[i]              = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16);
    }
    DeviceBuffer buffer(x.size() * sizeof(std::uint16_t));
    buffer.copy_from_host(x.data(), buffer.bytes);
    return buffer;
}

double flops_per_assignment(const ops::MoeGeometry& geometry) {
    return 2.0 * (geometry.gated() ? 3.0 : 2.0) * geometry.hidden * geometry.intermediate;
}

ops::MoeExpertCodec codec_of(const ops::MoeGeometry& geometry, int expert) {
    return !geometry.f3_records() || expert % 16 == 0 ? geometry.base_codec()
                                                      : ops::MoeExpertCodec::F3G32;
}

class PinnedHost {
public:
    explicit PinnedHost(std::size_t bytes) {
        CUDA_CHECK(cudaHostAlloc(&host_, bytes, cudaHostAllocMapped));
        CUDA_CHECK(cudaHostGetDevicePointer(&device_, host_, 0));
    }

    ~PinnedHost() { cudaFreeHost(host_); }

    PinnedHost(const PinnedHost&)            = delete;
    PinnedHost& operator=(const PinnedHost&) = delete;

    [[nodiscard]] void* host() const noexcept { return host_; }

    [[nodiscard]] void* device() const noexcept { return device_; }

private:
    void* host_   = nullptr;
    void* device_ = nullptr;
};

class Stream {
public:
    Stream() { CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking)); }

    ~Stream() {
        cudaStreamSynchronize(stream_);
        cudaStreamDestroy(stream_);
    }

    Stream(const Stream&)            = delete;
    Stream& operator=(const Stream&) = delete;

    [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }

private:
    cudaStream_t stream_ = nullptr;
};

class Event {
public:
    Event() { CUDA_CHECK(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming)); }

    ~Event() { cudaEventDestroy(event_); }

    Event(const Event&)            = delete;
    Event& operator=(const Event&) = delete;

    [[nodiscard]] cudaEvent_t get() const noexcept { return event_; }

private:
    cudaEvent_t event_ = nullptr;
};

struct Records {
    std::vector<std::size_t> offsets;
    std::size_t bytes = 0;
};

Records record_layout(const ops::MoeGeometry& geometry) {
    Records records;
    for (int expert = 0; expert < geometry.experts; ++expert) {
        records.offsets.push_back(records.bytes);
        records.bytes +=
            static_cast<std::size_t>(geometry.record_bytes(codec_of(geometry, expert)));
    }
    return records;
}

// The shared inputs of every point: the geometry, the record stores and the layer's scales.
struct Stores {
    ops::MoeGeometry geometry = ops::kFlashNextMoe;
    Records records;
    void* device                      = nullptr;
    void* mapped                      = nullptr;
    const DeviceBuffer* scales        = nullptr;
    const DeviceBuffer* shared_record = nullptr; // Nvfp4Record
    const DeviceBuffer* shared_fp8    = nullptr; // Fp8RowScale: gate, up, down payloads
    const DeviceBuffer* shared_scales = nullptr;
    DeviceBuffer* flush               = nullptr;
    int warmup                        = 3;
    int repeat                        = 20;
};

enum class Placement : std::uint8_t { Vram, Host, Mixed };
enum class Routing : std::uint8_t { Uniform, Skewed };

struct PlacementConfig {
    Placement placement;
    Routing routing;
};

bool host_resident(Placement placement, int expert) {
    return placement == Placement::Host || (placement == Placement::Mixed && expert % 2 == 1);
}

std::vector<std::int32_t> make_routes(const ops::MoeGeometry& geometry, int tokens, Routing routing,
                                      std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::vector<double> bias(geometry.experts, 0.0);
    if (routing == Routing::Skewed) {
        for (auto& b : bias) { b = 2.0 * normal(rng); }
    }
    std::vector<std::int32_t> ids;
    std::vector<int> order(geometry.experts);
    std::vector<double> logits(geometry.experts);
    for (int t = 0; t < tokens; ++t) {
        for (std::size_t e = 0; e < logits.size(); ++e) { logits[e] = bias[e] + 1.5 * normal(rng); }
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(
            order.begin(), order.begin() + geometry.top_k, order.end(), [&](int a, int b) {
                return logits[static_cast<std::size_t>(a)] > logits[static_cast<std::size_t>(b)];
            });
        ids.insert(ids.end(), order.begin(), order.begin() + geometry.top_k);
    }
    return ids;
}

// Routes of `lanes` lanes of `lane_tokens` consecutive tokens, lane-major. A lane's first token
// routes to k distinct uniformly random experts; each later token keeps every expert of the
// previous token with probability 0.4 and fills the other slots with uniformly random experts it
// does not hold yet. On the recorded Flash-Next decode routes (four lanes, 2048 rounds, 48 layers),
// windows of 1 / 2 / 4 / 5 lanes x 4 consecutive tokens route to 27.3 / 54.5 / 102.5 / 125.5
// distinct experts per layer; this model gives 27.5 / 53.7 / 101.8 / 123.7.
std::vector<std::int32_t> make_lane_routes(const ops::MoeGeometry& geometry, int lanes,
                                           int lane_tokens, std::uint32_t seed) {
    constexpr double kKeep = 0.4;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> expert_draw(0, geometry.experts - 1);
    std::bernoulli_distribution keep(kKeep);
    std::vector<std::int32_t> ids;
    for (int lane = 0; lane < lanes; ++lane) {
        std::vector<std::int32_t> previous;
        for (int t = 0; t < lane_tokens; ++t) {
            std::vector<std::int32_t> token;
            for (const std::int32_t expert : previous) {
                if (keep(rng)) { token.push_back(expert); }
            }
            while (token.size() < static_cast<std::size_t>(geometry.top_k)) {
                const std::int32_t expert = expert_draw(rng);
                if (std::find(token.begin(), token.end(), expert) == token.end()) {
                    token.push_back(expert);
                }
            }
            ids.insert(ids.end(), token.begin(), token.end());
            previous = std::move(token);
        }
    }
    return ids;
}

// One layer call: routes, where each routed expert's record is read from, and the deferral.
struct Point {
    ops::MoeActivationProfile profile = ops::MoeActivationProfile::A16;
    std::vector<std::int32_t> ids;
    std::vector<bool> host;        // [E]: record read through mapped host memory
    std::vector<bool> deferred;    // [E]: record read from its VRAM slot after `ready`
    bool with_deferral    = false; // pass a deferral (all-zero slots when nothing is deferred)
    bool fill             = false; // the deferred slots are filled from host before `ready`
    std::string placement = "vram";
    std::string routing;
};

struct Timing {
    ColdTiming cold;
    std::size_t experts     = 0;
    std::size_t max_tokens  = 0; // tokens of the most popular expert
    std::size_t deferred    = 0;
    std::size_t host        = 0;
    double dram_bytes       = 0.0;
    double pcie_bytes       = 0.0;
    double tflop_per_second = 0.0;
};

Timing measure(const Point& point, const Stores& stores) {
    const ops::MoeGeometry& geometry = stores.geometry;
    const int experts                = geometry.experts;
    const int top_k                  = geometry.top_k;
    const auto record_bytes          = [&](int expert) {
        return static_cast<std::size_t>(geometry.record_bytes(codec_of(geometry, expert)));
    };
    const auto tokens = static_cast<int>(point.ids.size() / static_cast<std::size_t>(top_k));
    std::vector<float> weights(point.ids.size(), 0.1F);
    std::vector<float> shared_scale(static_cast<std::size_t>(tokens), 0.5F);
    std::vector<std::int64_t> table(experts);
    // A deferred expert's table entry names its host record, as a miss's does. Its slot is its VRAM
    // record, or with a fill a slot of its own that the fill writes.
    std::size_t slot_bytes = 0;
    for (int expert = 0; expert < experts; ++expert) {
        if (point.fill && point.deferred[static_cast<std::size_t>(expert)]) {
            slot_bytes += record_bytes(expert);
        }
    }
    DeviceBuffer slot_store(std::max<std::size_t>(slot_bytes, 1));
    std::vector<std::int64_t> slots(experts, 0);
    std::vector<std::int64_t> host_table(experts);
    std::size_t slot_offset = 0;
    for (int expert = 0; expert < experts; ++expert) {
        const auto index         = static_cast<std::size_t>(expert);
        const std::size_t off    = stores.records.offsets[index];
        const std::uintptr_t tag = codec_of(geometry, expert) == ops::MoeExpertCodec::F3G32;
        const auto device        = reinterpret_cast<std::uintptr_t>(stores.device) + off;
        const auto mapped        = reinterpret_cast<std::uintptr_t>(stores.mapped) + off;
        const bool host          = point.host[index] || point.deferred[index];
        table[index]             = static_cast<std::int64_t>((host ? mapped : device) | tag);
        host_table[index]        = static_cast<std::int64_t>(mapped | tag);
        if (point.deferred[index]) {
            std::uintptr_t slot = device;
            if (point.fill) {
                slot = reinterpret_cast<std::uintptr_t>(slot_store.p) + slot_offset;
                slot_offset += record_bytes(expert);
            }
            slots[index] = static_cast<std::int64_t>(slot);
        }
    }

    Timing result;
    const std::set<int> routed(point.ids.begin(), point.ids.end());
    result.experts    = routed.size();
    result.dram_bytes = shared_expert_bytes(geometry);
    for (const int expert : routed) {
        const auto index  = static_cast<std::size_t>(expert);
        const auto record = static_cast<double>(record_bytes(expert));
        // A filled record crosses PCIe once (the fill) and is then read from its VRAM slot.
        if (point.fill && point.deferred[index]) { result.pcie_bytes += record; }
        (point.host[index] ? result.pcie_bytes : result.dram_bytes) += record;
        result.host += point.host[index] ? 1 : 0;
        result.deferred += point.deferred[index] ? 1 : 0;
        result.max_tokens = std::max<std::size_t>(
            result.max_tokens,
            static_cast<std::size_t>(std::count(point.ids.begin(), point.ids.end(), expert)));
    }

    DeviceBuffer x = geometry == ops::kNanoMoe
                         ? nano_input(tokens)
                         : make_bf16(static_cast<std::size_t>(geometry.hidden) * tokens);
    DeviceBuffer y(static_cast<std::size_t>(geometry.hidden) * tokens * sizeof(std::uint16_t));
    DeviceBuffer ids_d(point.ids.size() * sizeof(std::int32_t));
    DeviceBuffer weights_d(weights.size() * sizeof(float));
    DeviceBuffer shared_d(shared_scale.size() * sizeof(float));
    DeviceBuffer table_d(table.size() * sizeof(std::int64_t));
    DeviceBuffer slots_d(slots.size() * sizeof(std::int64_t));
    DeviceBuffer host_table_d(host_table.size() * sizeof(std::int64_t));
    host_table_d.copy_from_host(host_table.data(), host_table_d.bytes);
    ids_d.copy_from_host(point.ids.data(), ids_d.bytes);
    weights_d.copy_from_host(weights.data(), weights_d.bytes);
    shared_d.copy_from_host(shared_scale.data(), shared_d.bytes);
    table_d.copy_from_host(table.data(), table_d.bytes);
    slots_d.copy_from_host(slots.data(), slots_d.bytes);
    WorkspaceArena workspace(
        ops::moe_experts_workspace_capacity_bytes(geometry, tokens, point.profile));

    ops::MoeExpertBank bank;
    bank.expert_table  = Tensor(table_d.p, DType::I64, {experts});
    bank.matrix_scales = Tensor(stores.scales->p, DType::FP32, {3, experts});
    bank.f3_books      = {0xF7E6C491U, 0x91C4E6F7U, 0xE6F791C4U};
    if (geometry.shared_codec == ops::MoeSharedCodec::Nvfp4Record) {
        bank.shared_record = Tensor(
            stores.shared_record->p, DType::U8,
            {static_cast<std::int32_t>(geometry.record_bytes(ops::MoeExpertCodec::Nvfp4G16))});
    } else if (geometry.has_shared_expert()) {
        const std::int32_t h = geometry.hidden;
        const std::int32_t i = geometry.intermediate;
        bank.shared_gate     = fp8_weight(stores.shared_fp8[0].p, i, h);
        bank.shared_up       = fp8_weight(stores.shared_fp8[1].p, i, h);
        bank.shared_down     = fp8_weight(stores.shared_fp8[2].p, h, i);
    }
    if (geometry.has_shared_expert()) {
        bank.shared_matrix_scales = Tensor(stores.shared_scales->p, DType::FP32, {3});
    }
    Tensor x_t(x.p, DType::BF16, {geometry.hidden, tokens});
    Tensor ids_t(ids_d.p, DType::I32, {top_k, tokens});
    Tensor weights_t(weights_d.p, DType::FP32, {top_k, tokens});
    Tensor shared_t;
    if (geometry.has_shared_expert()) { shared_t = Tensor(shared_d.p, DType::FP32, {tokens}); }
    Tensor y_t(y.p, DType::BF16, {geometry.hidden, tokens});

    const Stream stream;
    const Stream side;
    const Event fork;
    const Event ready;
    const ops::MoeExpertsDeferral deferral{Tensor(slots_d.p, DType::I64, {experts}), ready.get()};
    const Tensor host_t(host_table_d.p, DType::I64, {experts, 1});
    const Tensor fill_t(slots_d.p, DType::I64, {experts, 1});
    // With a deferral, `ready` is recorded on a stream forked from the Op's (the Program's fill
    // stream), after the fill when there is one.
    const auto call = [&](cudaStream_t s) {
        if (point.with_deferral) {
            CUDA_CHECK(cudaEventRecord(fork.get(), s));
            CUDA_CHECK(cudaStreamWaitEvent(side.get(), fork.get(), 0));
            if (point.fill) { ops::moe_expert_cache_fill(host_t, fill_t, 0, side.get()); }
            CUDA_CHECK(cudaEventRecord(ready.get(), side.get()));
        }
        ops::moe_experts(x_t, ids_t, weights_t, shared_t, bank, point.profile, y_t, workspace, s,
                         point.with_deferral ? &deferral : nullptr);
    };
    call(stream.get()); // configures kernel attributes outside capture
    CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    {
        TimedGraph graph;
        graph.capture(stream.get(), call);
        result.cold =
            measure_cold_graph(graph, *stores.flush, stream.get(), stores.warmup, stores.repeat);
    }
    const double seconds    = result.cold.median_us * 1.0e-6;
    result.tflop_per_second = flops_per_assignment(geometry) *
                              (top_k + (geometry.has_shared_expert() ? 1 : 0)) * tokens / seconds /
                              1.0e12;
    return result;
}

void print(const Point& point, const ops::MoeGeometry& geometry, const std::string& state,
           const Timing& t) {
    const double seconds = t.cold.median_us * 1.0e-6;
    const auto tokens    = point.ids.size() / static_cast<std::size_t>(geometry.top_k);
    std::printf(
        "%-3s %-5s %-9s %-10s T=%-5zu experts=%-3zu max/expert=%-4zu deferred=%-3zu "
        "host=%-3zu median=%9.1f us min=%9.1f us  DRAM %7.1f MB %7.1f GB/s (%5.1f%%)  PCIe "
        "%7.1f MB floor %7.1f us  %6.1f TFLOP/s\n",
        point.profile == ops::MoeActivationProfile::A8 ? "a8" : "a16", point.placement.c_str(),
        point.routing.c_str(), state.c_str(), tokens, t.experts, t.max_tokens, t.deferred, t.host,
        t.cold.median_us, t.cold.min_us, t.dram_bytes / 1.0e6, t.dram_bytes / seconds / 1.0e9,
        100.0 * t.dram_bytes / seconds / 1.0e9 / kRtx5090SustainedReadGBs, t.pcie_bytes / 1.0e6,
        t.pcie_bytes / (kPcieMappedReadGBs * 1.0e3), t.tflop_per_second);
}

void run_placement_point(int tokens, const PlacementConfig& config,
                         ops::MoeActivationProfile profile, const Stores& stores) {
    Point point;
    point.profile  = profile;
    point.ids      = make_routes(stores.geometry, tokens, config.routing,
                                 7U + static_cast<std::uint32_t>(tokens));
    point.host     = std::vector<bool>(stores.geometry.experts, false);
    point.deferred = point.host;
    for (int expert = 0; expert < stores.geometry.experts; ++expert) {
        point.host[static_cast<std::size_t>(expert)] = host_resident(config.placement, expert);
    }
    point.placement = config.placement == Placement::Vram   ? "vram"
                      : config.placement == Placement::Host ? "host"
                                                            : "mixed";
    point.routing   = config.routing == Routing::Skewed ? "skewed" : "uniform";
    print(point, stores.geometry, "-", measure(point, stores));
}

// Lanes x consecutive tokens per lane of the decode suite's token extents. With `lanes` 0 (no
// --lanes): one lane without drafts (T = 1), then lanes verifying three draft tokens each.
// Otherwise `lanes` lanes of T / lanes tokens, e.g. 1 x 8 for one lane verifying seven drafts.
std::pair<int, int> decode_shape(int tokens, int lanes) {
    if (lanes != 0) {
        if (lanes < 1 || lanes > 12 || tokens < lanes || tokens % lanes != 0) {
            throw std::invalid_argument("--lanes L takes 1..12 lanes dividing T");
        }
        return {lanes, tokens / lanes};
    }
    if (tokens >= 4 && tokens % 4 == 0 && tokens / 4 <= 12) { return {tokens / 4, 4}; }
    if (tokens >= 1 && tokens <= 12) { return {tokens, 1}; }
    throw std::invalid_argument("decode T is 1..12, or a multiple of 4 up to 48");
}

// `mapped` is the number of missed experts, or -1 for a tenth of the distinct routed experts.
void run_decode_point(int tokens, int lanes_option, int mapped, const Stores& stores) {
    const auto [lanes, lane_tokens] = decode_shape(tokens, lanes_option);
    Point point;
    point.ids      = make_lane_routes(stores.geometry, lanes, lane_tokens,
                                      11U + static_cast<std::uint32_t>(tokens));
    point.routing  = std::to_string(lanes) + "x" + std::to_string(lane_tokens);
    point.host     = std::vector<bool>(stores.geometry.experts, false);
    point.deferred = point.host;

    // The missed experts: a tenth of the distinct routed experts in a seeded random order.
    std::vector<int> routed;
    for (const int expert : std::set<int>(point.ids.begin(), point.ids.end())) {
        routed.push_back(expert);
    }
    std::mt19937 rng(13U + static_cast<std::uint32_t>(tokens));
    std::shuffle(routed.begin(), routed.end(), rng);
    const std::size_t misses = mapped < 0
                                   ? std::max<std::size_t>(1, routed.size() / 10)
                                   : std::min(static_cast<std::size_t>(mapped), routed.size());

    print(point, stores.geometry, "none", measure(point, stores));
    point.with_deferral = true;
    print(point, stores.geometry, "empty", measure(point, stores));
    for (std::size_t i = 0; i < misses; ++i) {
        point.deferred[static_cast<std::size_t>(routed[i])] = true;
    }
    print(point, stores.geometry, "deferred", measure(point, stores));
    if (stores.geometry != ops::kNanoMoe) { // whose Program fills by DMA
        point.fill = true;
        print(point, stores.geometry, "filled", measure(point, stores));
    }
    point.fill     = false;
    point.host     = point.deferred;
    point.deferred = std::vector<bool>(stores.geometry.experts, false);
    print(point, stores.geometry, "mapped", measure(point, stores));
}

} // namespace

int main(int argc, char** argv) {
    try {
        enum class Suite : std::uint8_t { All, Placement, Decode };
        Suite suite                                     = Suite::All;
        std::vector<int> placement_tokens               = {1, 12, 512, 4096};
        std::vector<int> decode_tokens                  = {1, 4, 8, 16, 20, 48};
        std::vector<PlacementConfig> configs            = {{Placement::Vram, Routing::Uniform},
                                                           {Placement::Host, Routing::Uniform},
                                                           {Placement::Mixed, Routing::Skewed}};
        std::vector<ops::MoeActivationProfile> profiles = {ops::MoeActivationProfile::A16,
                                                           ops::MoeActivationProfile::A8};
        int warmup                                      = 3;
        int repeat                                      = 20;
        int mapped                                      = -1;
        int lanes                                       = 0;
        ops::MoeGeometry geometry                       = ops::kFlashNextMoe;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            if (arg == "--tokens" && i + 1 < argc) {
                const int tokens = parse_number<int>(argv[++i], "--tokens");
                placement_tokens = {tokens};
                decode_tokens    = {tokens};
            } else if (arg == "--lanes" && i + 1 < argc) {
                lanes = parse_number<int>(argv[++i], "--lanes");
            } else if (arg == "--mapped" && i + 1 < argc) {
                mapped = parse_number<int>(argv[++i], "--mapped");
                if (mapped < 0) { throw std::invalid_argument("--mapped must be nonnegative"); }
            } else if (arg == "--repeat" && i + 1 < argc) {
                repeat = parse_number<int>(argv[++i], "--repeat");
            } else if (arg == "--suite" && i + 1 < argc) {
                const std::string_view name(argv[++i]);
                if (name == "placement") {
                    suite = Suite::Placement;
                } else if (name == "decode") {
                    suite = Suite::Decode;
                } else {
                    throw std::invalid_argument("--suite is placement or decode");
                }
            } else if (arg == "--activations" && i + 1 < argc) {
                const std::string_view name(argv[++i]);
                if (name == "a16") {
                    profiles = {ops::MoeActivationProfile::A16};
                } else if (name == "a8") {
                    profiles = {ops::MoeActivationProfile::A8};
                } else if (name != "both") {
                    throw std::invalid_argument("--activations is a16, a8 or both");
                }
            } else if (arg == "--geometry" && i + 1 < argc) {
                const std::string_view name(argv[++i]);
                if (name == "flash-next") {
                    geometry = ops::kFlashNextMoe;
                } else if (name == "qwen4") {
                    geometry = ops::kQwen4Moe;
                } else if (name == "nano") {
                    geometry = ops::kNanoMoe;
                } else {
                    throw std::invalid_argument("--geometry is flash-next, qwen4 or nano");
                }
            } else if (arg == "--config" && i + 1 < argc) {
                const std::string_view name(argv[++i]);
                const auto index = parse_number<std::size_t>(name, "--config");
                if (index >= configs.size()) { throw std::invalid_argument("--config is 0..2"); }
                configs = {configs[index]};
            } else {
                throw std::invalid_argument(
                    "usage: ninfer_moe_experts_bench [--geometry flash-next|qwen4|nano] "
                    "[--suite placement|decode] [--tokens T] [--lanes L] "
                    "[--config 0..2] [--activations a16|a8|both] [--mapped M] [--repeat N] "
                    "(placement "
                    "configs: 0 vram uniform, 1 host uniform, 2 mixed skewed; activations apply "
                    "to the placement suite; --mapped sets the decode suite's missed experts; "
                    "decode T is 1..12 lanes x 1 token, or 4..48 as lanes x 4 tokens, unless "
                    "--lanes L splits it into L lanes of T / L consecutive tokens)");
            }
        }
        if (suite != Suite::Placement) {
            for (const int tokens : decode_tokens) {
                static_cast<void>(decode_shape(tokens, lanes));
            }
        }
        print_device_caps("moe_experts");
        Stores stores;
        stores.geometry         = geometry;
        stores.records          = record_layout(geometry);
        stores.warmup           = warmup;
        stores.repeat           = repeat;
        const std::size_t bytes = stores.records.bytes;
        // Record contents only need finite values: E4M3 scale and code bytes of 0x11 decode to
        // small normal numbers in both codecs.
        std::vector<std::uint8_t> pattern(bytes, 0x11);
        if (geometry == ops::kNanoMoe) {
            const std::vector<std::uint8_t> record = nano_record();
            for (const std::size_t offset : stores.records.offsets) {
                std::ranges::copy(record, pattern.begin() + static_cast<std::ptrdiff_t>(offset));
            }
        }
        DeviceBuffer device_store(bytes);
        device_store.copy_from_host(pattern.data(), bytes);
        PinnedHost mapped_store(bytes);
        std::memcpy(mapped_store.host(), pattern.data(), bytes);
        stores.device = device_store.p;
        stores.mapped = mapped_store.device();
        std::vector<float> scales(static_cast<std::size_t>(3) * geometry.experts, 1.0e-3F);
        DeviceBuffer scales_d(scales.size() * sizeof(float));
        scales_d.copy_from_host(scales.data(), scales_d.bytes);
        DeviceBuffer shared_record(
            static_cast<std::size_t>(geometry.record_bytes(ops::MoeExpertCodec::Nvfp4G16)));
        shared_record.copy_from_host(pattern.data(), shared_record.bytes);
        // Qwen4's FP8 shared matrices: E4M3 0x11 codes and BF16 0x1111 multipliers, both normal.
        const std::size_t gate_up_bytes = fp8_payload_bytes(geometry.intermediate, geometry.hidden);
        const std::size_t down_bytes    = fp8_payload_bytes(geometry.hidden, geometry.intermediate);
        DeviceBuffer shared_fp8[3]      = {DeviceBuffer(gate_up_bytes), DeviceBuffer(gate_up_bytes),
                                           DeviceBuffer(down_bytes)};
        for (DeviceBuffer& matrix : shared_fp8) {
            matrix.copy_from_host(pattern.data(), matrix.bytes);
        }
        DeviceBuffer shared_scales(3 * sizeof(float));
        shared_scales.copy_from_host(scales.data(), shared_scales.bytes);
        DeviceBuffer flush(kL2FlushBytes);
        stores.scales        = &scales_d;
        stores.shared_record = &shared_record;
        stores.shared_fp8    = shared_fp8;
        stores.shared_scales = &shared_scales;
        stores.flush         = &flush;
        if (suite != Suite::Decode) {
            for (const PlacementConfig& config : configs) {
                for (const int tokens : placement_tokens) {
                    for (const ops::MoeActivationProfile profile : profiles) {
                        run_placement_point(tokens, config, profile, stores);
                    }
                }
            }
        }
        if (suite != Suite::Placement) {
            for (const int tokens : decode_tokens) {
                run_decode_point(tokens, lanes, mapped, stores);
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "moe_experts_bench: %s\n", error.what());
        return 1;
    }
}
