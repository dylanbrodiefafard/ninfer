// The RTX 5090 half of the overlap probe (overlap_common.h): captured decode rounds of 40 layers
// beside eager 20-layer prefill chunks of 4,096 columns, on the Ops, shapes, record formats and
// mailbox kernels of the served forward (src/targets/deepseek_v4_1_flash/impl/runtime/forward.cpp)
// with synthetic weights and state. The decode graph is launched on a stream of normal or of high
// priority.
//
// Not in the round: drafting, sampling, Engram and embedding uploads; the graph's side branches run
// in line, records run where they are owned (no copies), and features, partial checks, round
// stamps and layer 20's compression at a chunk's end are missing. The host waits kRoundGapUs
// between two rounds, the idle time before the Engram upload.
//
// A host thread per lane is the two R9700s: it answers each request after the time that card
// needs. A "call" is the 5090's own work between the last response of a layer and the next
// layer's request, which contains its attention and dense projections.
//
// --calibrate runs each lane alone, once with immediate and once with late answers, and saves per
// layer the time from request to own experts done ("primary_local5", "primary_local13",
// "primary_local_prefill") and from the last response to the next request ("primary_dense...").
// Otherwise --load names the R9700s' files, and the runs of measure() are printed.
#include "bench/deepseek_overlap/overlap_common.h"

#include "core/cuda_event.h"
#include "core/device.h"
#include "core/expert_mailbox.h"
#include "ninfer/ops/bf16_projection.h"
#include "ninfer/ops/clamped_swiglu.h"
#include "ninfer/ops/engram.h"
#include "ninfer/ops/grouped_linear.h"
#include "ninfer/ops/iq_expert_partition.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_pair.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/sqrt_softplus_route.h"
#include "ninfer_bench_common.h"
#include "targets/deepseek_v4_1_flash/impl/config.h"

#include <cuda_runtime.h>

#include <deque>
#include <initializer_list>
#include <memory>
#include <optional>

namespace {

using namespace ninfer;
using namespace ninfer::bench::overlap;
namespace ds = ninfer::targets::deepseek_v4_1_flash;

// Per entry of kDecodeColumns, from the served trace of RUN.md.
constexpr std::array<double, kDecodeColumns.size()> kRoundGapUs{700.0, 1300.0};
constexpr std::int32_t kContext     = 32768; // decode requests' positions end here
constexpr std::int32_t kChunkStart  = 16384; // the prefill chunk's first position
constexpr std::int32_t kDecodeLanes = 4;
constexpr std::int32_t kPrefillLane = kDecodeLanes; // the lane after the decoding requests'
constexpr std::int32_t kStateLanes  = kDecodeLanes + 1;
constexpr std::int32_t kSwaRowBytes = 528;
// Distinct dense weights; layer l reads set l mod kWeightSets. Four sets are about 440 MB, more
// than the L2, so every projection reads its weights from DRAM as in the server.
constexpr std::int32_t kWeightSets = 4;
// Layers queued ahead. The server queues a whole chunk, which is near the number of pending
// commands at which a CUDA launch blocks its thread; four keep the card fed without that.
constexpr std::uint32_t kPrefillLead  = 4;
constexpr std::uint64_t kPrefillRound = 1;
constexpr std::uint16_t kSmallF16     = 0x1000; // 2^-11, the scale of every dense weight

// Pseudorandom bytes, of which bytes [low, high) of every `period` hold the halfword `fixed`
// (scales, which must be finite). Timing does not depend on the values.
__global__ void fill_bytes(std::uint8_t* out, std::size_t bytes, std::uint32_t period,
                           std::uint32_t low, std::uint32_t high, std::uint16_t fixed) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < bytes;
         i += stride) {
        std::uint64_t h = (i + 1) * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 29;
        auto value    = static_cast<std::uint8_t>(h >> 24);
        const auto at = static_cast<std::uint32_t>(i % period);
        if (at >= low && at < high) {
            value = static_cast<std::uint8_t>((i & 1) == 0 ? fixed & 0xFF : fixed >> 8);
        }
        out[i] = value;
    }
}

// Device memory of one lifetime, handed out as tensors.
class Memory {
public:
    DeviceSpan alloc_bytes(std::size_t bytes) {
        buffers_.emplace_back(std::max<std::size_t>(bytes, 256));
        return {buffers_.back().p, buffers_.back().bytes};
    }

    // The signature of the arenas, so that Op allocation helpers accept this type; every
    // allocation is aligned to at least 256 bytes.
    Tensor alloc(DType dtype, std::initializer_list<std::int32_t> shape, std::size_t = 256) {
        std::size_t bytes = dtype_size(dtype);
        for (const auto n : shape) { bytes *= static_cast<std::size_t>(n); }
        const auto span = alloc_bytes(bytes);
        CUDA_CHECK(cudaMemset(span.data, 0, span.bytes));
        return Tensor(span.data, dtype, shape);
    }

    template <class T>
    Tensor upload(DType dtype, std::initializer_list<std::int32_t> shape,
                  const std::vector<T>& values) {
        Tensor tensor = alloc(dtype, shape);
        if (values.size() * sizeof(T) != static_cast<std::size_t>(tensor.bytes())) {
            throw std::logic_error("overlap probe: upload size");
        }
        CUDA_CHECK(cudaMemcpy(tensor.data, values.data(), values.size() * sizeof(T),
                              cudaMemcpyHostToDevice));
        return tensor;
    }

    void* random(std::size_t bytes, std::uint32_t period = 1, std::uint32_t low = 0,
                 std::uint32_t high = 0, std::uint16_t fixed = 0) {
        const auto span = alloc_bytes(bytes);
        fill_bytes<<<4096, 256, 0, cudaStreamLegacy>>>(static_cast<std::uint8_t*>(span.data),
                                                       span.bytes, period, low, high, fixed);
        CUDA_CHECK(cudaGetLastError());
        return span.data;
    }

private:
    std::deque<DeviceBuffer> buffers_;
};

Tensor constant(Memory& memory, std::initializer_list<std::int32_t> shape, float value) {
    std::size_t count = 1;
    for (const auto n : shape) { count *= static_cast<std::size_t>(n); }
    return memory.upload(DType::FP32, shape, std::vector<float>(count, value));
}

Tensor bf16_matrix(Memory& memory, std::int32_t k, std::int32_t n) {
    std::vector<std::uint16_t> values(static_cast<std::size_t>(k) * static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = bench::f32_to_bf16((0.5F - static_cast<float>(i % 251) / 250.0F) / 64.0F);
    }
    return memory.upload(DType::BF16, {k, n}, values);
}

Weight dense_weight(Memory& memory, QType qtype, std::int32_t n, std::int32_t k) {
    constexpr std::size_t kQ5kSuperK = 256, kQ5kBlock = 176, kW8Group = 32;
    const auto elements = static_cast<std::size_t>(n) * static_cast<std::size_t>(k);
    Weight w;
    w.qtype           = qtype;
    w.ndim            = 2;
    w.n               = n;
    w.k               = k;
    w.shape[0]        = n;
    w.shape[1]        = k;
    w.padded_shape[0] = n;
    w.padded_shape[1] = k;
    if (qtype == QType::GGML_Q5_K) {
        w.layout        = QuantLayout::Contiguous;
        w.group_size    = kQ5kSuperK;
        w.group         = kQ5kSuperK;
        w.payload_bytes = elements / kQ5kSuperK * kQ5kBlock;
        // A super-block starts with its two FP16 scales.
        w.payload = memory.random(w.payload_bytes, kQ5kBlock, 0, 4, kSmallF16);
    } else {
        const std::size_t scales = (elements + 255) / 256 * 256;
        w.layout                 = QuantLayout::RowSplit;
        w.group_size             = kW8Group;
        w.group                  = kW8Group;
        w.scale_dtype            = DType::FP16;
        w.payload_bytes          = scales + elements / kW8Group * sizeof(std::uint16_t);
        w.payload = memory.random(w.payload_bytes, static_cast<std::uint32_t>(w.payload_bytes),
                                  static_cast<std::uint32_t>(scales),
                                  static_cast<std::uint32_t>(w.payload_bytes), kSmallF16);
        w.scales  = static_cast<const std::uint8_t*>(w.payload) + scales;
    }
    w.qdata = w.payload;
    return w;
}

struct WeightSet {
    Tensor mhc_fn;
    Weight q_a, kv, q_b, output_a, output_b, shared_gate, shared_up, shared_down;
};

// The model: dense weights, KV state, record tables and routes, shared by both lanes.
struct Model {
    Memory memory;
    std::array<WeightSet, kWeightSets> sets;
    Tensor mhc_scale, mhc_base, hidden_norm, rank_norm, kv_norm, index_norm, sinks;
    Tensor compress_kv, compress_gate, index_key, index_query, index_heads, router, router_bias;
    Weight engram_kv, head;
    Tensor engram_gate;
    std::vector<ops::SwaRing> rings;
    std::array<ops::CompressedKvState, ds::kKvSources> sources;
    Tensor pending;
    std::array<ops::IqExpertTable, kLayers> experts;
    // Per layer the experts of the 5090, and those not of the Hot and of the Cold card.
    std::array<Tensor, kLayers> local;
    std::array<std::array<Tensor, 2>, kLayers> excluded;

    explicit Model(const Workload& workload) {
        std::vector<float> fn(static_cast<std::size_t>(ops::kMhcCopies) * ds::kHidden *
                              ops::kMhcMixes);
        for (std::size_t i = 0; i < fn.size(); ++i) {
            fn[i] = (0.5F - static_cast<float>(i % 251) / 250.0F) / 1024.0F;
        }
        for (auto& s : sets) {
            s.mhc_fn =
                memory.upload(DType::FP32, {ops::kMhcCopies * ds::kHidden, ops::kMhcMixes}, fn);
            s.q_a         = dense_weight(memory, QType::W8G32_F16S, ds::kQueryRank, ds::kHidden);
            s.kv          = dense_weight(memory, QType::W8G32_F16S, ds::kKvDim, ds::kHidden);
            s.q_b         = dense_weight(memory, QType::GGML_Q5_K, ds::kQueryDim, ds::kQueryRank);
            s.output_a    = dense_weight(memory, QType::GGML_Q5_K, ds::kOutputLatent,
                                         ds::kQueryDim / ds::kOutputGroups);
            s.output_b    = dense_weight(memory, QType::GGML_Q5_K, ds::kHidden, ds::kOutputLatent);
            s.shared_gate = dense_weight(memory, QType::GGML_Q5_K, ds::kIntermediate, ds::kHidden);
            s.shared_up   = dense_weight(memory, QType::GGML_Q5_K, ds::kIntermediate, ds::kHidden);
            s.shared_down = dense_weight(memory, QType::GGML_Q5_K, ds::kHidden, ds::kIntermediate);
        }
        mhc_scale     = constant(memory, {3}, 1.0F);
        mhc_base      = constant(memory, {ops::kMhcMixes}, 0.0F);
        hidden_norm   = constant(memory, {ds::kHidden}, 1.0F);
        rank_norm     = constant(memory, {ds::kQueryRank}, 1.0F);
        kv_norm       = constant(memory, {ds::kKvDim}, 1.0F);
        index_norm    = constant(memory, {ds::kIndexDim}, 1.0F);
        sinks         = constant(memory, {ops::kSparseMqaHeads}, 0.0F);
        compress_kv   = bf16_matrix(memory, ds::kHidden, ds::kKvDim);
        compress_gate = bf16_matrix(memory, ds::kHidden, ds::kKvDim);
        index_key     = bf16_matrix(memory, ds::kKvDim, ds::kIndexDim);
        index_query   = bf16_matrix(memory, ds::kQueryRank, ds::kIndexQueryDim);
        index_heads   = bf16_matrix(memory, ds::kHidden, ops::kIndexHeads);
        router        = bf16_matrix(memory, ds::kHidden, kExperts);
        router_bias   = constant(memory, {kExperts}, 0.0F);
        engram_kv   = dense_weight(memory, QType::GGML_Q5_K, ds::kEngramOutputs, ops::kEngramInput);
        engram_gate = constant(memory, {ds::kHidden, ops::kMhcCopies}, 1.0F / 1024.0F);
        head        = dense_weight(memory, QType::GGML_Q5_K, ds::kVocab, ds::kHidden);
        make_state();
        make_experts(workload);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

private:
    void make_state() {
        for (std::int32_t l = 0; l < kLayers; ++l) {
            Tensor rows = memory.alloc(DType::U8, {kSwaRowBytes, ops::kSwaRingSlots, kStateLanes});
            // Finite codes and scale bytes.
            CUDA_CHECK(cudaMemset(rows.data, 0x34, static_cast<std::size_t>(rows.bytes())));
            rings.push_back({rows});
        }
        const std::int32_t logical = kContext / ops::kCompressedPageTokens;
        const std::int32_t pages   = logical * kStateLanes;
        std::vector<std::int32_t> table(static_cast<std::size_t>(pages));
        std::iota(table.begin(), table.end(), 0);
        for (std::int32_t s = 0; s < ds::kKvSources; ++s) {
            const std::int32_t ratio = s < ds::kPendingSources ? 2 : 1;
            const std::int32_t rows  = ds::compressed_rows_per_page(ratio);
            const auto count         = static_cast<std::size_t>(rows) * pages;
            auto& state              = sources.at(static_cast<std::size_t>(s));
            state.ratio              = ratio;
            // A main row is 256 bytes of E2M1 pairs, any of which are finite, then 32 E4M3 scales.
            state.main        = Tensor(memory.random(count * 288, 288, 256, 288, 0x3434), DType::U8,
                                       {288, rows, pages});
            state.index_codes = Tensor(memory.random(count * 64), DType::U8, {64, rows, pages});
            state.index_scales = memory.alloc(DType::U8, {4, rows, pages});
            CUDA_CHECK(cudaMemset(state.index_scales.data, 0x7E, count * 4));
            state.block_tables = memory.upload(DType::I32, {logical, kStateLanes}, table);
        }
        pending = memory.alloc(DType::FP32, {ds::kKvDim, 2, kStateLanes});
    }

    void make_experts(const Workload& workload) {
        const RecordPool pool(workload, Card::Primary);
        auto* const records = static_cast<std::byte*>(memory.random(pool.bytes));
        const auto slots    = workload.slots();
        for (std::int32_t l = 0; l < kLayers; ++l) {
            const auto layer = static_cast<std::size_t>(l);
            std::vector<std::uint64_t> addresses(kExperts, 0);
            std::vector<std::int32_t> tags(kExperts, 0);
            std::array<std::vector<std::int32_t>, 3> masks;
            masks.fill(std::vector<std::int32_t>(ops::kIqExpertMaskWords, 0));
            auto& table = experts.at(layer);
            for (std::int32_t e = 0; e < kExperts; ++e) {
                const auto word = static_cast<std::size_t>(e / 32);
                const auto bit  = static_cast<std::int32_t>(1U << (e % 32));
                if (!workload.on(Card::Hot, l, e)) { masks[1][word] |= bit; }
                if (!workload.on(Card::Cold, l, e)) { masks[2][word] |= bit; }
                const auto offset = pool.offsets[layer * kExperts + static_cast<std::size_t>(e)];
                if (offset == RecordPool::kNone) { continue; }
                masks[0][word] |= bit;
                const auto pair = workload.codecs(l, e);
                addresses[static_cast<std::size_t>(e)] =
                    reinterpret_cast<std::uint64_t>(records + offset);
                tags[static_cast<std::size_t>(e)] = ops::iq_expert_codec_tag(pair, slots);
                table.codecs                      = pair;
                ++table.gate_up_eligible.at(static_cast<std::size_t>(pair.gate_up));
                ++table.down_eligible.at(static_cast<std::size_t>(pair.down));
            }
            table.records    = memory.upload(DType::I64, {kExperts}, addresses);
            table.row_codecs = memory.upload(DType::I32, {kExperts}, tags);
            table.slots      = slots;
            local.at(layer)  = memory.upload(DType::I32, {ops::kIqExpertMaskWords}, masks[0]);
            for (std::size_t b = 0; b < 2; ++b) {
                excluded.at(layer).at(b) =
                    memory.upload(DType::I32, {ops::kIqExpertMaskWords}, masks.at(b + 1));
            }
        }
    }
};

// The buffers of a forward of `t` columns, by the names of the served ForwardBuffers.
struct Buffers {
    Memory memory;
    std::int32_t t;
    Tensor positions, lanes, residual, first_residual, first_pre;
    Tensor a_pre, a_post, a_comb, f_pre, f_post, f_comb;
    DeviceSpan mhc_workspace, latent_workspace, attention_workspace, expert_workspace;
    Tensor attention_input, ffn_input, topk, pool, q_a, kv, query_rank, query, index_query;
    Tensor index_weights, attention, staging, compressed_kv, compressed_score;
    ops::I8G32Activation attention_input_i8, ffn_input_i8, query_rank_i8, attention_i8, latent_i8;
    ops::I8G32Activation shared_hidden_i8, engram_input_i8, head_input_i8;
    Tensor engram_rows, engram_kv;
    Tensor router_logits, route_ids, route_weights, shared_gate, shared_up, shared, routed;
    // The FFN's effective local output: zeros instead of `routed`, whose synthetic records may
    // give non-finite sums.
    Tensor finite_routed;
    // Per layer the logits whose six largest are the workload's routes, in order.
    std::vector<Tensor> logits;

    Buffers(const Model& model, std::int32_t columns, const std::vector<std::int32_t>& position,
            const std::vector<std::int32_t>& lane, const std::vector<std::int32_t>& routes,
            std::int32_t layers)
        : t(columns) {
        const auto fp32 = [&](std::initializer_list<std::int32_t> shape) {
            return memory.alloc(DType::FP32, shape);
        };
        const auto i8 = [&](std::int32_t rows) {
            return ops::allocate_i8g32_activation(memory, rows, t);
        };
        positions      = memory.upload(DType::I32, {t}, position);
        lanes          = memory.upload(DType::I32, {t}, lane);
        residual       = fp32({ds::kHidden, ops::kMhcCopies, t});
        first_residual = constant(memory, {ds::kHidden, ops::kMhcCopies, t}, 0.25F);
        first_pre      = constant(memory, {ops::kMhcCopies, t}, 0.25F);
        for (Tensor* mix : {&a_pre, &a_post, &f_pre, &f_post}) {
            *mix = fp32({ops::kMhcCopies, t});
        }
        for (Tensor* mix : {&a_comb, &f_comb}) { *mix = fp32({16, t}); }
        mhc_workspace   = memory.alloc_bytes(ops::mhc_coefficients_workspace_capacity_bytes(1, t));
        attention_input = memory.alloc(DType::BF16, {ds::kHidden, t});
        ffn_input       = memory.alloc(DType::BF16, {ds::kHidden, t});
        attention_input_i8 = i8(ds::kHidden);
        ffn_input_i8       = i8(ds::kHidden);
        head_input_i8      = i8(ds::kHidden);
        topk               = memory.alloc(DType::I32, {ops::kIndexTopK, t});
        pool               = memory.alloc(DType::I32, {ops::kCandidateBlocks, t});
        q_a                = fp32({ds::kQueryRank, t});
        kv                 = fp32({ds::kKvDim, t});
        compressed_kv      = fp32({ds::kKvDim, t});
        compressed_score   = fp32({ds::kKvDim, t});
        query_rank_i8      = i8(ds::kQueryRank);
        query_rank         = memory.alloc(DType::BF16, {ds::kQueryRank, t});
        query       = memory.alloc(DType::BF16, {ops::kSparseMqaHeadDim, ops::kSparseMqaHeads, t});
        index_query = fp32({ds::kIndexDim, ops::kIndexHeads, t});
        index_weights    = fp32({ops::kIndexHeads, t});
        attention_i8     = i8(ds::kQueryDim);
        latent_i8        = i8(ds::kOutputLatent);
        latent_workspace = memory.alloc_bytes(ops::grouped_linear_i8g32_workspace_bytes(t));
        attention        = fp32({ds::kHidden, t});
        staging          = memory.alloc(DType::U8, {kSwaRowBytes, t});
        std::size_t scratch =
            std::max(ops::sparse_mqa_attention_workspace_bytes(t, 0),
                     ops::sparse_mqa_attention_workspace_bytes(t, ops::kIndexTopK));
        for (const std::int32_t l : ds::kIndexLayers) {
            const auto source = static_cast<std::size_t>(ds::kv_source_index(l));
            scratch = std::max(scratch, ops::index_select_workspace_bytes(
                                            t, model.sources.at(source), ds::index_mode(l)));
        }
        attention_workspace = memory.alloc_bytes(scratch);
        engram_rows         = memory.alloc(DType::U8, {ds::kEngramColumnBytes, t});
        CUDA_CHECK(cudaMemset(engram_rows.data, 0x11,
                              static_cast<std::size_t>(engram_rows.bytes()))); // finite scales
        engram_input_i8      = i8(ops::kEngramInput);
        engram_kv            = fp32({ds::kEngramOutputs, t});
        router_logits        = fp32({kExperts, t});
        route_ids            = memory.alloc(DType::I32, {kRoutes, t});
        route_weights        = fp32({kRoutes, t});
        shared_gate          = fp32({ds::kIntermediate, t});
        shared_up            = fp32({ds::kIntermediate, t});
        shared_hidden_i8     = i8(ds::kIntermediate);
        shared               = fp32({ds::kHidden, t});
        routed               = fp32({ds::kHidden, t});
        finite_routed        = fp32({ds::kHidden, t});
        expert_workspace     = memory.alloc_bytes(ops::iq_clamped_experts_workspace_capacity_bytes(
            ops::IqExpertRouting::Target, t, ops::IqExpertSchedule::Mixed));
        const auto per_layer = static_cast<std::size_t>(t) * kRoutes;
        for (std::int32_t l = 0; l < layers; ++l) {
            std::vector<float> values(static_cast<std::size_t>(t) * kExperts, -20.0F);
            for (std::size_t i = 0; i < per_layer; ++i) {
                const auto e = routes.at(static_cast<std::size_t>(l) * per_layer + i);
                values.at(i / kRoutes * kExperts + static_cast<std::size_t>(e)) =
                    10.0F - static_cast<float>(i % kRoutes);
            }
            logits.push_back(memory.upload(DType::FP32, {kExperts, t}, values));
        }
    }
};

// The Ops of a layer before its expert requests and after its expert responses, in the served order
// and shapes. `staging` is null for decode, whose rows go to the ring directly.
class LayerProgram {
public:
    LayerProgram(Model& model, Buffers& buffers) : m_(model), b_(buffers) {}

    void begin(cudaStream_t s) const {
        CUDA_CHECK(cudaMemcpyAsync(b_.residual.data, b_.first_residual.data,
                                   static_cast<std::size_t>(b_.residual.bytes()),
                                   cudaMemcpyDeviceToDevice, s));
        const ops::MhcRead read{b_.first_pre, m_.hidden_norm, &b_.attention_input,
                                &b_.attention_input_i8};
        ops::mhc_read(b_.residual, read, s);
    }

    // Up to the router logits.
    void attention(std::int32_t l, ops::SwaStaging* staging, cudaStream_t s) const {
        const auto& w = m_.sets.at(static_cast<std::size_t>(l % kWeightSets));
        if (ds::engram_index(l) >= 0) {
            ops::engram_activation(b_.engram_rows, b_.engram_input_i8, s);
            ops::linear(b_.engram_input_i8, m_.engram_kv, b_.engram_kv, s);
            const ops::MhcRead read{b_.f_pre, m_.hidden_norm, &b_.attention_input,
                                    &b_.attention_input_i8};
            ops::engram_gate_inject(b_.engram_kv, m_.engram_gate, b_.residual, &read, s);
        }
        ops::mhc_coefficients(b_.residual, w.mhc_fn, m_.mhc_scale, m_.mhc_base, b_.a_pre, b_.a_post,
                              b_.a_comb, b_.mhc_workspace, s);
        // The served prologues: a captured decode round reads the weights early, but not for the
        // pair of the layers whose features the drafter takes.
        const auto prologue = staging == nullptr ? ops::I8G32WeightPrologue::ImmutableWeights
                                                 : ops::I8G32WeightPrologue::Ordered;
        ops::linear_pair(b_.attention_input_i8, w.q_a, w.kv, b_.q_a, b_.kv, s,
                         l >= ds::kDsparkFirstFeature ? ops::I8G32WeightPrologue::Ordered
                                                      : prologue);
        const auto rope   = ds::tail_rope(l);
        const bool index  = ds::is_index_layer(l);
        Tensor* bf16_rank = index ? &b_.query_rank : nullptr;
        auto& ring        = m_.rings.at(static_cast<std::size_t>(l));
        if (staging == nullptr) {
            ops::swa_kv_append_normalized_query(b_.kv, m_.kv_norm, b_.positions, b_.lanes, rope,
                                                ring, b_.q_a, m_.rank_norm, b_.query_rank_i8,
                                                bf16_rank, s);
        } else {
            ops::rmsnorm_i8g32(b_.q_a, m_.rank_norm, ds::kRmsEpsilon, &b_.query_rank_i8, bf16_rank,
                               s);
        }
        Tensor query = b_.query.view({ds::kQueryDim, b_.t});
        ops::linear(b_.query_rank_i8, w.q_b, query, s, prologue);
        if (staging != nullptr) {
            ops::swa_kv_stage(b_.kv, m_.kv_norm, b_.positions, rope, *staging, s);
        }
        DeviceArena workspace(b_.attention_workspace);
        ops::SparseMqaSelection selection{};
        if (ds::compress_ratio(l) != 0) {
            auto& state = m_.sources.at(static_cast<std::size_t>(ds::kv_source_index(l)));
            if (ds::is_kv_source(l)) { compress(state, rope, s); }
            if (index) { select(l, state, rope, workspace, s); }
            selection = {&state, b_.topk};
        }
        ops::sparse_mqa_attention(b_.query, b_.positions, b_.lanes, ring, staging,
                                  selection.state != nullptr ? &selection : nullptr, m_.sinks, rope,
                                  b_.attention_i8, workspace, s);
        if (staging != nullptr) { ops::swa_ring_commit(*staging, b_.t, kPrefillLane, ring, s); }
        ops::grouped_linear(b_.attention_i8, w.output_a, ds::kOutputGroups, b_.latent_i8,
                            b_.latent_workspace, s);
        ops::linear(b_.latent_i8, w.output_b, b_.attention, s);
        const ops::MhcRead read{b_.a_pre, m_.hidden_norm, &b_.ffn_input, &b_.ffn_input_i8};
        ops::mhc_write(b_.attention, b_.residual, b_.a_post, b_.a_comb, b_.residual, &read, s);
        ops::mhc_coefficients(b_.residual, w.mhc_fn, m_.mhc_scale, m_.mhc_base, b_.f_pre, b_.f_post,
                              b_.f_comb, b_.mhc_workspace, s);
        ops::bf16_projection(b_.ffn_input, m_.router, b_.router_logits, s);
    }

    void route(std::int32_t l, cudaStream_t s) const {
        ops::sqrt_softplus_route(b_.logits.at(static_cast<std::size_t>(l)), m_.router_bias,
                                 ds::kRouteScale, b_.route_ids, b_.route_weights, s);
    }

    // The shared expert and the 5090's own experts.
    void experts(std::int32_t l, ops::I8G32WeightPrologue prologue, cudaStream_t s) const {
        const auto layer = static_cast<std::size_t>(l);
        const auto& w    = m_.sets.at(static_cast<std::size_t>(l % kWeightSets));
        ops::linear_pair(b_.ffn_input_i8, w.shared_gate, w.shared_up, b_.shared_gate, b_.shared_up,
                         s);
        ops::clamped_swiglu_i8g32(b_.shared_gate, b_.shared_up, b_.shared_hidden_i8, s);
        ops::linear(b_.shared_hidden_i8, w.shared_down, b_.shared, s, prologue);
        DeviceArena workspace(b_.expert_workspace);
        ops::iq_clamped_experts(b_.ffn_input_i8, b_.route_ids, b_.route_weights,
                                m_.experts.at(layer), &m_.local.at(layer), b_.routed, workspace, s);
    }

    // The FFN write, with the next layer's attention read unless an Engram layer or the head
    // follows.
    void finish(std::int32_t l, ops::MhcWritePartials partials, cudaStream_t s) const {
        partials.shared         = b_.shared;
        const std::int32_t next = l + 1;
        const ops::MhcRead read =
            next == kLayers ? ops::MhcRead{b_.f_pre, m_.hidden_norm, nullptr, &b_.head_input_i8}
                            : ops::MhcRead{b_.f_pre, m_.hidden_norm, &b_.attention_input,
                                           &b_.attention_input_i8};
        ops::mhc_write(b_.finite_routed, b_.residual, b_.f_post, b_.f_comb, b_.residual,
                       ds::engram_index(next) >= 0 ? nullptr : &read, s, &partials);
    }

private:
    void compress(ops::CompressedKvState& state, ops::TailRope rope, cudaStream_t s) const {
        ops::bf16_projection(b_.attention_input, m_.compress_kv, b_.compressed_kv, s);
        const bool pairs = state.ratio == 2;
        if (pairs) {
            ops::bf16_projection(b_.attention_input, m_.compress_gate, b_.compressed_score, s);
        }
        ops::kv_compress(b_.compressed_kv, pairs ? b_.compressed_score : Tensor(),
                         pairs ? m_.pending : Tensor(), m_.kv_norm, m_.index_key, m_.index_norm,
                         b_.positions, b_.lanes, rope, state, s);
    }

    void select(std::int32_t l, const ops::CompressedKvState& state, ops::TailRope rope,
                DeviceArena& workspace, cudaStream_t s) const {
        Tensor query = b_.index_query.view({ds::kIndexQueryDim, b_.t});
        ops::bf16_projection(b_.query_rank, m_.index_query, query, s);
        ops::bf16_projection(b_.attention_input, m_.index_heads, b_.index_weights, s);
        const auto mode = ds::index_mode(l);
        Tensor pool_out = mode == ops::IndexSelectMode::FullWithPool ? b_.pool : Tensor();
        ops::index_select(b_.index_query, b_.index_weights, b_.positions, b_.lanes, state, rope,
                          mode, mode == ops::IndexSelectMode::PoolMasked ? b_.pool : Tensor(),
                          b_.topk, pool_out, workspace, s);
    }

    Model& m_;
    Buffers& b_;
};

// Host memory allocated and mapped as the server's mailbox.
class MappedMemory {
public:
    explicit MappedMemory(std::size_t bytes) {
        void* p = nullptr;
        CUDA_CHECK(cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        host_.reset(p);
        std::memset(p, 0, bytes);
        CUDA_CHECK(cudaHostGetDevicePointer(&device_, p, 0));
    }

    [[nodiscard]] void* host() const { return host_.get(); }

    [[nodiscard]] void* device() const { return device_; }

private:
    struct Free {
        void operator()(void* p) const { static_cast<void>(cudaFreeHost(p)); }
    };

    std::unique_ptr<void, Free> host_;
    void* device_ = nullptr;
};

// Per R9700 (Hot, Cold) and layer the time from a request to its response.
using Service = std::array<std::vector<double>, 2>;

// Answers both cards' requests of a layer when their times are up, earlier first. Returns the time
// of the later answer.
template <class Answer>
double answer_both(const Service& service, std::size_t layer,
                   const std::array<double, 2>& requested, const Answer& answer) {
    const std::array<double, 2> due{requested[0] + service[0][layer],
                                    requested[1] + service[1][layer]};
    const std::size_t first = due[1] < due[0] ? 1 : 0;
    for (const std::size_t b : {first, 1 - first}) {
        wait_until(due.at(b));
        answer(b);
    }
    return now_us();
}

class DecodeLane {
public:
    DecodeLane(Model& model, const Workload& workload, std::size_t width, cudaStream_t capture)
        : columns_(kDecodeColumns.at(width)), round_gap_us_(kRoundGapUs.at(width)),
          buffers_(model, columns_, positions(width), lanes(width), workload.decode.at(width),
                   kLayers) {
        for (std::size_t b = 0; b < banks_.size(); ++b) {
            auto& bank = banks_[b];
            bank.wire.emplace(DecodeWire::bytes(columns_));
            bank.host   = DecodeWire::view(bank.wire->host(), columns_, ExpertWireSide::Host);
            bank.device = DecodeWire::view(bank.wire->device(), columns_, ExpertWireSide::Cuda);
            bank.map    = memory_.alloc(DType::I32, {columns_});
            bank.count  = memory_.alloc(DType::I32, {1});
            Aborts::add([lines = bank.host] { abort_round(lines); });
        }
        const LayerProgram program(model, buffers_);
        Tensor head_logits = memory_.alloc(DType::BF16, {ds::kVocab, columns_});
        graph_.capture(capture, [&](cudaStream_t s) {
            const auto bank = [&](std::size_t b) {
                return ops::IqPairMailboxBank{banks_.at(b).device,
                                              static_cast<std::int32_t*>(banks_.at(b).map.data),
                                              static_cast<std::uint32_t*>(banks_.at(b).count.data)};
            };
            const ops::IqPairMailbox mailbox{bank(0), bank(1)};
            program.begin(s);
            for (std::int32_t l = 0; l < kLayers; ++l) {
                const auto wire_layer = static_cast<std::uint32_t>(l);
                const ops::IqPairMailboxDispatch dispatch{
                    ops::IqPairDurableMasks{model.excluded.at(static_cast<std::size_t>(l))}};
                program.attention(l, nullptr, s);
                if (columns_ <= ops::kIqPairRouteMaxTokens) {
                    ops::iq_pair_route_publish(
                        buffers_.ffn_input_i8, buffers_.logits.at(static_cast<std::size_t>(l)),
                        model.router_bias, ds::kRouteScale, buffers_.route_ids,
                        buffers_.route_weights, dispatch, mailbox, wire_layer, s);
                } else {
                    program.route(l, s);
                    ops::iq_pair_mailbox_publish(buffers_.ffn_input_i8, buffers_.route_ids,
                                                 buffers_.route_weights, dispatch, mailbox,
                                                 wire_layer, s);
                }
                program.experts(l, ops::I8G32WeightPrologue::ImmutableWeights, s);
                ops::iq_pair_mailbox_acquire_join(mailbox, wire_layer, buffers_.routed, s);
                program.finish(l, {}, s);
            }
            ops::linear(buffers_.head_input_i8, model.head, head_logits, s);
        });
    }

    Log run(cudaStream_t stream, const Service& service,
            const std::function<bool(std::size_t)>& stop, const Gate& gate) {
        Log log;
        double answered = now_us();
        for (std::size_t rounds = 0; !stop(rounds); ++rounds) {
            const auto sequence = load_word(&banks_[0].host.control->sequence) + 1;
            for (auto& bank : banks_) {
                bank.host.control->tokens = static_cast<std::uint32_t>(columns_);
                store_word(&bank.host.control->sequence, sequence);
            }
            graph_.launch(stream);
            if (rounds == 0) {
                gate.wait();
                answered = now_us();
            }
            for (std::uint32_t l = 0; l < kLayers; ++l) {
                std::array<double, 2> requested{};
                std::array<std::uint64_t, 2> words{};
                for (std::size_t b = 0; b < banks_.size(); ++b) {
                    const auto& host = banks_.at(b).host;
                    requested.at(b)  = wait_for(
                        [&] {
                            words.at(b) = load_word(&host.slots[l].request->word);
                            return expert_decode_sequence(words.at(b)) == sequence;
                        },
                        host, "5090 decode request");
                    if (expert_decode_failed(words.at(b))) {
                        Aborts::fail("5090 decode request failed");
                    }
                }
                log.call_us.push_back(std::max(requested[0], requested[1]) - answered);
                // A response word equals its request's: the same round, layer, status and counts.
                answered = answer_both(service, l, requested, [&](std::size_t b) {
                    store_word(&banks_.at(b).host.slots[l].response->word, words.at(b));
                });
                log.done_us.push_back(answered);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            wait_until(now_us() + round_gap_us_);
        }
        return log;
    }

private:
    struct Bank {
        std::optional<MappedMemory> wire;
        ExpertMailboxView host{}, device{};
        Tensor map, count;
    };

    // Every request has consecutive columns that end at kContext; the first ones have one more.
    static std::pair<std::vector<std::int32_t>, std::vector<std::int32_t>>
    columns_of(std::size_t width) {
        const std::int32_t requests = kDecodeRequests.at(width), t = kDecodeColumns.at(width);
        std::vector<std::int32_t> position, lane;
        for (std::int32_t r = 0; r < requests; ++r) {
            const std::int32_t n = t / requests + (r < t % requests ? 1 : 0);
            for (std::int32_t i = 0; i < n; ++i) {
                position.push_back(kContext - n + i);
                lane.push_back(r);
            }
        }
        return {position, lane};
    }

    static std::vector<std::int32_t> positions(std::size_t width) {
        return columns_of(width).first;
    }

    static std::vector<std::int32_t> lanes(std::size_t width) { return columns_of(width).second; }

    std::int32_t columns_;
    double round_gap_us_;
    Memory memory_;
    Buffers buffers_;
    std::array<Bank, 2> banks_;
    bench::TimedGraph graph_;
};

class PrefillLane {
public:
    PrefillLane(Model& model, const Workload& workload)
        : model_(model), buffers_(model, kPrefillColumns, positions(),
                                  std::vector<std::int32_t>(kPrefillColumns, kPrefillLane),
                                  workload.prefill, kEncoderLayers),
          program_(model, buffers_),
          staging_{buffers_.staging, kChunkStart, ops::SwaHistory::Ring} {
        for (auto& bank : banks_) {
            bank.wire.emplace(PrefillWire::bytes());
            auto* const host = bank.wire->host();
            bank.host        = PrefillWire::view(host, host, ExpertWireSide::Host);
            bank.device      = PrefillWire::view(bank.wire->device(), host, ExpertWireSide::Cuda);
            bank.host.control->sequence = kPrefillRound;
            bank.codes                  = memory_.alloc(DType::I8, {ds::kHidden, kPrefillColumns});
            bank.scales  = memory_.alloc(DType::FP32, {ds::kHidden / 32, kPrefillColumns});
            bank.ids     = memory_.alloc(DType::I32, {kRoutes, kPrefillColumns});
            bank.weights = memory_.alloc(DType::FP32, {kRoutes, kPrefillColumns});
            bank.map     = memory_.alloc(DType::I32, {kPrefillColumns});
            bank.remote  = memory_.alloc(DType::BF16, {ds::kHidden, kPrefillColumns});
            Aborts::add([lines = bank.host] { abort_round(lines); });
        }
    }

    // The longest time the host took to queue one layer in any run so far.
    [[nodiscard]] double longest_submit_us() const { return longest_submit_us_; }

    Log run(std::uint32_t chunks, const Service& service, const Gate& gate) {
        const std::uint32_t first = next_;
        const std::uint32_t end   = first + chunks * kEncoderLayers;
        std::atomic<std::uint32_t> served{first};
        std::thread submitter([&] {
            try {
                for (std::uint32_t r = first; r < end; ++r) {
                    while (r >= served.load(std::memory_order_acquire) + kPrefillLead) {
                        _mm_pause();
                    }
                    const double start = now_us();
                    submit(r);
                    longest_submit_us_ = std::max(longest_submit_us_, now_us() - start);
                }
            } catch (const std::exception& error) { Aborts::fail(error.what()); }
        });
        gate.wait();
        Log log;
        double answered = now_us();
        for (std::uint32_t r = first; r < end; ++r) {
            const auto ticket = expert_prefill_ticket(kPrefillRound, r);
            const auto slot   = r % kExpertPrefillRing;
            std::array<double, 2> requested{};
            for (std::size_t b = 0; b < banks_.size(); ++b) {
                const auto& host    = banks_.at(b).host;
                const auto* request = host.slots[slot].request;
                requested.at(b) = wait_for([&] { return load_word(&request->sequence) == ticket; },
                                           host, "5090 prefill request");
                if (request->status != ExpertWireStatus::Work) {
                    Aborts::fail("5090 prefill request failed");
                }
            }
            log.call_us.push_back(std::max(requested[0], requested[1]) - answered);
            answered = answer_both(service, r % kEncoderLayers, requested, [&](std::size_t b) {
                publish_prefill_header(banks_.at(b).host.slots[slot].response, kPrefillRound, r);
            });
            log.done_us.push_back(answered);
            served.store(r + 1, std::memory_order_release);
        }
        submitter.join();
        CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
        next_ = end;
        return log;
    }

private:
    struct Bank {
        std::optional<MappedMemory> wire;
        ExpertPrefillView host{}, device{};
        Tensor codes, scales, ids, weights, map, remote;
    };

    static std::vector<std::int32_t> positions() {
        std::vector<std::int32_t> values(kPrefillColumns);
        std::iota(values.begin(), values.end(), kChunkStart);
        return values;
    }

    void submit(std::uint32_t request) {
        const auto s     = stream_.get();
        const auto layer = static_cast<std::int32_t>(request % kEncoderLayers);
        const ExpertPrefillShape shape{.request = request,
                                       .layer   = static_cast<std::uint32_t>(layer),
                                       .tokens  = kPrefillColumns,
                                       .form    = kGeometry.prefill_a8};
        if (layer == 0) { program_.begin(s); }
        program_.attention(layer, &staging_, s);
        program_.route(layer, s);
        for (std::size_t b = 0; b < banks_.size(); ++b) {
            auto& bank = banks_.at(b);
            ops::iq_expert_prefill_routes(buffers_.route_ids, buffers_.route_weights,
                                          model_.excluded.at(static_cast<std::size_t>(layer)).at(b),
                                          bank.ids, bank.weights, s, &bank.map);
            ops::iq_expert_prefill_activation(buffers_.ffn_input_i8, bank.codes, bank.scales, s);
            expert_mailbox_cuda_prefill_publish(bank.device, shape, bank.codes.data,
                                                bank.scales.data, bank.ids.data, bank.weights.data,
                                                s);
        }
        program_.experts(layer, ops::I8G32WeightPrologue::Ordered, s);
        for (auto& bank : banks_) {
            expert_mailbox_cuda_prefill_acquire(bank.device, shape, bank.remote.data, s);
            if (&bank == &banks_[0]) {
                ops::iq_expert_join(bank.remote, &bank.map, buffers_.routed, s);
            }
        }
        ops::MhcWritePartials partials;
        partials.remote     = banks_[1].remote;
        partials.remote_map = banks_[1].map;
        program_.finish(layer, partials, s);
    }

    Model& model_;
    Memory memory_;
    Buffers buffers_;
    LayerProgram program_;
    ops::SwaStaging staging_;
    std::array<Bank, 2> banks_;
    CudaStream stream_;
    std::uint32_t next_       = 0;
    double longest_submit_us_ = 0.0; // written by the submitter, read when it has ended
};

class PrimaryProbe final : public CardProbe {
public:
    explicit PrimaryProbe(const Workload& workload) : model_(workload), prefill_(model_, workload) {
        for (std::size_t w = 0; w < decode_.size(); ++w) {
            decode_[w] = std::make_unique<DecodeLane>(model_, workload, w, normal_.get());
        }
    }

    [[nodiscard]] double longest_submit_us() const { return prefill_.longest_submit_us(); }

    void set_service(std::array<Service, kDecodeColumns.size()> decode, Service prefill) {
        decode_service_  = std::move(decode);
        prefill_service_ = std::move(prefill);
    }

    Log decode(std::size_t width, bool high, const std::function<bool(std::size_t)>& stop,
               const Gate& gate) override {
        return guarded([&] {
            return decode_.at(width)->run(high ? high_.get() : normal_.get(),
                                          decode_service_.at(width), stop, gate);
        });
    }

    Log prefill(std::uint32_t chunks, const Gate& gate) override {
        return guarded([&] { return prefill_.run(chunks, prefill_service_, gate); });
    }

private:
    // The lanes run on threads of their own, from which no exception may escape.
    template <class Run>
    static Log guarded(const Run& run) {
        try {
            return run();
        } catch (const std::exception& error) { Aborts::fail(error.what()); }
    }

    CudaStream normal_{StreamPriority::Lowest}, high_{StreamPriority::Highest};
    Model model_;
    PrefillLane prefill_;
    std::array<std::unique_ptr<DecodeLane>, kDecodeColumns.size()> decode_;
    std::array<Service, kDecodeColumns.size()> decode_service_;
    Service prefill_service_;
};

Service same_service(std::int32_t layers, double us) {
    const std::vector<double> values(static_cast<std::size_t>(layers), us);
    return {values, values};
}

// call[l + 1] is dense[l] when the answers come after the 5090's own experts, and local[l] +
// dense[l] when they come at once.
void split_times(Timing& timing, const std::string& name, const std::vector<double>& at_once,
                 const std::vector<double>& late) {
    std::vector<double> local(late.size()), dense(late.size());
    for (std::size_t l = 0; l < late.size(); ++l) {
        const std::size_t next = (l + 1) % late.size();
        dense[l]               = late[next];
        local[l]               = std::max(0.0, at_once[next] - late[next]);
    }
    timing.set("primary_local" + name, local);
    timing.set("primary_dense" + name, dense);
    std::printf("own work%s ms: request to own experts done %.2f, response to next request %.2f\n",
                name.c_str(), sum(local) / 1e3, sum(dense) / 1e3);
}

void calibrate(PrimaryProbe& probe, const std::string& path) {
    constexpr double kLateDecodeUs = 1500.0, kLatePrefillUs = 60000.0;
    const Gate open(true);
    Timing timing;
    std::array<std::array<std::vector<double>, 2>, kDecodeColumns.size()> decode;
    std::array<std::vector<double>, 2> prefill;
    for (std::size_t late = 0; late < 2; ++late) {
        const auto rounds = same_service(kLayers, late == 0 ? 0.0 : kLateDecodeUs);
        probe.set_service({rounds, rounds},
                          same_service(kEncoderLayers, late == 0 ? 0.0 : kLatePrefillUs));
        for (std::size_t w = 0; w < kDecodeColumns.size(); ++w) {
            decode.at(w).at(late) =
                layer_medians(decode_for(probe, w, false, 2.0).call_us, kLayers);
        }
        prefill.at(late) = layer_medians(probe.prefill(3, open).call_us, kEncoderLayers);
    }
    for (std::size_t w = 0; w < kDecodeColumns.size(); ++w) {
        split_times(timing, std::to_string(kDecodeColumns.at(w)), decode.at(w)[0], decode.at(w)[1]);
    }
    split_times(timing, "_prefill", prefill[0], prefill[1]);
    timing.save(path);
}

int run(int argc, char** argv) {
    const Options options(argc, argv);
    if (options.card != "5090") { throw std::invalid_argument("--card must be 5090"); }
    if (std::getenv("CUDA_DEVICE_MAX_CONNECTIONS") == nullptr) {
        throw std::invalid_argument("set CUDA_DEVICE_MAX_CONNECTIONS");
    }
    const Watchdog watchdog(options.limit_s);
    bench::print_device_caps("deepseek overlap");
    const Workload workload(options.workload);
    PrimaryProbe probe(workload);
    if (options.calibrate) {
        calibrate(probe, options.save);
        std::puts("DONE");
        return 0;
    }
    Timing timing;
    for (const auto& path : options.load) { timing.load(path); }
    const auto service = [&](const std::string& name, std::int32_t layers) {
        return Service{timing.get("hot_service" + name, layers),
                       timing.get("cold_service" + name, layers)};
    };
    probe.set_service({service(std::to_string(kDecodeColumns[0]), kLayers),
                       service(std::to_string(kDecodeColumns[1]), kLayers)},
                      service("_prefill", kEncoderLayers));
    measure(probe, options.chunks, options.repeats);
    std::printf("longest queueing of one prefill layer: %.0f us\n", probe.longest_submit_us());
    std::puts("DONE");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
