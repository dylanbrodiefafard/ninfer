#include "targets/deepseek_v4_1_flash/impl/runtime/forward.h"

#include "core/device.h"
#include "core/layout.h"
#include "ninfer/ops/bf16_projection.h"
#include "ninfer/ops/clamped_swiglu.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/engram.h"
#include "ninfer/ops/grouped_linear.h"
#include "ninfer/ops/iq_clamped_experts.h"
#include "ninfer/ops/iq_expert_partition.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_pair.h"
#include "ninfer/ops/mhc.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/sparse_mqa.h"
#include "ninfer/ops/sqrt_softplus_route.h"
#include "ninfer/ops/stream_mean.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash {
namespace {

constexpr std::int32_t kCopies    = ops::kMhcCopies;
constexpr std::int32_t kWindowRow = 528;
constexpr std::int32_t kCombMixes = kCopies * kCopies;
constexpr auto kEngramBlocks      = static_cast<std::int32_t>(kEngramLayerIds.size());

// Elements between consecutive layers' route ids: six per column, rounded up to whole 16-byte
// units so every layer's I32 [6, T] block is 16-byte aligned (the router and expert Ops require
// it).
std::int64_t route_elements(std::int32_t t) { return (std::int64_t{kRoutes} * t + 3) / 4 * 4; }

// The attention-phase workspace of sparse_mqa_attention and index_select: the largest either needs
// at any column count up to `t` (the split choice depends on T, so the bound is not monotone) over
// every source of `state` (its capacity sets the index slices) and every index mode. At least one
// alignment unit, so the borrowed arena is never empty.
std::size_t attention_op_workspace_bytes(State& state, std::int32_t t) {
    std::size_t bytes = 256;
    for (std::int32_t columns = 1; columns <= t; ++columns) {
        bytes = std::max({bytes, ops::sparse_mqa_attention_workspace_bytes(columns, 0),
                          ops::sparse_mqa_attention_workspace_bytes(columns, ops::kIndexTopK)});
        for (const std::int32_t layer : kIndexLayers) {
            bytes = std::max(
                bytes, ops::index_select_workspace_bytes(
                           columns, state.compressed(kv_source_index(layer)), index_mode(layer)));
        }
    }
    return bytes;
}

// The workspace layout for T columns and H head columns: persistent buffers, then one region
// shared by the phase buffers (each phase's scope restores the cursor).
template <class Allocator>
ForwardBuffers layout(Allocator& a, std::int32_t t, std::int32_t h, std::size_t attention_ops,
                      FeatureCapture capture, PrefillMode prefill_mode) {
    ForwardBuffers b;
    if (capture == FeatureCapture::Dspark) {
        b.features = a.alloc(DType::FP32, {kDsparkFeatureWidth, kFeatureColumns});
    }
    if (prefill_mode == PrefillMode::DecoderReplay) {
        b.replay_residual = a.alloc(DType::FP32, {kHidden, kCopies, kReplayTokens});
        b.replay_pre      = a.alloc(DType::FP32, {kCopies, kReplayTokens});
    }
    b.inputs         = a.alloc(DType::I32, {t, 3});
    b.engram_block   = a.alloc(DType::U8, {kEngramColumnBytes, t, kEngramBlocks});
    b.commit_columns = a.alloc(DType::I32, {kMaxLanes});
    b.iota_columns   = a.alloc(DType::I32, {kMaxLanes});
    for (Tensor& kv : b.compressor_kv) { kv = a.alloc(DType::FP32, {kKvDim, t}); }
    for (Tensor& score : b.compressor_score) { score = a.alloc(DType::FP32, {kKvDim, t}); }
    b.residual           = a.alloc(DType::FP32, {kHidden, kCopies, t});
    b.first_pre          = a.alloc(DType::FP32, {kCopies, t});
    b.attention_pre      = a.alloc(DType::FP32, {kCopies, t});
    b.attention_post     = a.alloc(DType::FP32, {kCopies, t});
    b.attention_comb     = a.alloc(DType::FP32, {kCombMixes, t});
    b.ffn_pre            = a.alloc(DType::FP32, {kCopies, t});
    b.ffn_post           = a.alloc(DType::FP32, {kCopies, t});
    b.ffn_comb           = a.alloc(DType::FP32, {kCombMixes, t});
    b.attention_input    = a.alloc(DType::BF16, {kHidden, t});
    b.attention_input_i8 = ops::allocate_i8g32_activation(a, kHidden, t);
    b.ffn_input          = a.alloc(DType::BF16, {kHidden, t});
    b.ffn_input_i8       = ops::allocate_i8g32_activation(a, kHidden, t);
    b.head_input_i8      = ops::allocate_i8g32_activation(a, kHidden, t);
    b.topk               = a.alloc(DType::I32, {ops::kIndexTopK, t});
    b.pool               = a.alloc(DType::I32, {ops::kCandidateBlocks, t});
    b.route_ids = a.alloc(DType::I32, {static_cast<std::int32_t>(route_elements(t) * kLayers)});
    b.sampling_configs =
        a.alloc_bytes(sizeof(ops::SamplingConfig) * static_cast<std::size_t>(h), 16);
    b.logprob_rows    = a.alloc(DType::I32, {h});
    b.sampled         = a.alloc(DType::I32, {h});
    b.sampled_logprob = a.alloc(DType::FP32, {1, h});
    b.top_ids         = a.alloc(DType::I32, {ops::kMaximumTopLogprobs, 1, h});
    b.top_logprobs    = a.alloc(DType::FP32, {ops::kMaximumTopLogprobs, 1, h});
    b.mhc_workspace   = a.alloc_bytes(ops::mhc_coefficients_workspace_capacity_bytes(1, t));
    // The head column bound also covers every captured width, including verification.
    b.decode_engram_input_i8 = ops::allocate_i8g32_activation(a, ops::kEngramInput, h);
    for (Tensor& kv : b.decode_engram_kv) { kv = a.alloc(DType::FP32, {kEngramOutputs, h}); }
    {
        const auto phase = a.scope();
        b.q_a            = a.alloc(DType::FP32, {kQueryRank, t});
        b.kv             = a.alloc(DType::FP32, {kKvDim, t});
        b.query_rank_i8  = ops::allocate_i8g32_activation(a, kQueryRank, t);
        b.query_rank     = a.alloc(DType::BF16, {kQueryRank, t});
        b.query          = a.alloc(DType::BF16, {ops::kSparseMqaHeadDim, ops::kSparseMqaHeads, t});
        b.index_query    = a.alloc(DType::FP32, {kIndexDim, ops::kIndexHeads, t});
        b.index_weights  = a.alloc(DType::FP32, {ops::kIndexHeads, t});
        b.attention_output_i8          = ops::allocate_i8g32_activation(a, kQueryDim, t);
        const std::size_t latent_bytes = ops::grouped_linear_i8g32_workspace_bytes(t);
        if (latent_bytes != 0) { b.output_latent_workspace = a.alloc_bytes(latent_bytes); }
        b.output_latent_i8    = ops::allocate_i8g32_activation(a, kOutputLatent, t);
        b.attention_output    = a.alloc(DType::FP32, {kHidden, t});
        b.window_staging      = a.alloc(DType::U8, {kWindowRow, t});
        b.attention_workspace = a.alloc_bytes(attention_ops);
    }
    {
        const auto phase   = a.scope();
        b.router_logits    = a.alloc(DType::FP32, {kExperts, t});
        b.route_weights    = a.alloc(DType::FP32, {kRoutes, t});
        b.shared_gate      = a.alloc(DType::FP32, {kIntermediate, t});
        b.shared_up        = a.alloc(DType::FP32, {kIntermediate, t});
        b.shared_hidden_i8 = ops::allocate_i8g32_activation(a, kIntermediate, t);
        b.shared_output    = a.alloc(DType::FP32, {kHidden, t});
        b.routed_output    = a.alloc(DType::FP32, {kHidden, t});
        b.expert_workspace = a.alloc_bytes(
            ops::iq_clamped_experts_workspace_capacity_bytes(ops::IqExpertRouting::Target, t));
    }
    {
        const auto phase  = a.scope();
        b.engram_input_i8 = ops::allocate_i8g32_activation(a, ops::kEngramInput, t);
        b.engram_kv       = a.alloc(DType::FP32, {kEngramOutputs, t});
    }
    {
        const auto phase = a.scope();
        b.embedding      = a.alloc(DType::FP32, {kHidden, t});
    }
    {
        const auto phase     = a.scope();
        b.logits             = a.alloc(DType::BF16, {kVocab, h});
        b.sampling_workspace = a.alloc_bytes(
            std::max<std::size_t>(ops::sampling_workspace_capacity_bytes(kVocab, 1, h), 256));
    }
    return b;
}

std::size_t layout_bytes(std::int32_t t, std::int32_t h, std::size_t attention_ops,
                         FeatureCapture capture, PrefillMode prefill_mode) {
    WorkspaceLayoutBuilder builder;
    static_cast<void>(layout(builder, t, h, attention_ops, capture, prefill_mode));
    return builder.peak_bytes();
}

// The first `t` columns of a workspace tensor; its last dimension `dim` is the column dimension
// (every buffer above is allocated with its full shape, so `dim` is that shape's rank minus one).
Tensor columns(const Tensor& tensor, int dim, std::int32_t t) { return tensor.slice(dim, 0, t); }

ops::I8G32Activation columns(const ops::I8G32Activation& activation, std::int32_t t) {
    return ops::i8g32_activation_columns(activation, 0, t);
}

// On unwind, attempt to rejoin before the caller discards the capture. An invalidated capture
// can reject that join; report it without replacing the original failure.
class CaptureFork {
public:
    CaptureFork(cudaStream_t main, cudaStream_t side, cudaEvent_t input, cudaEvent_t ready)
        : main_(main), side_(side), input_(input), ready_(ready) {}

    ~CaptureFork() noexcept {
        if (!pending_) { return; }
        const char* operation = "cudaStreamWaitEvent";
        cudaError_t status    = cudaSuccess;
        if (!signaled_) {
            operation = "cudaEventRecord";
            status    = cudaEventRecord(ready_, side_);
        }
        if (status == cudaSuccess) {
            operation = "cudaStreamWaitEvent";
            status    = cudaStreamWaitEvent(main_, ready_, 0);
        }
        if (status != cudaSuccess) {
            std::fprintf(stderr, "DeepSeek capture fork cleanup failed during %s: %s: %s\n",
                         operation, cudaGetErrorName(status), cudaGetErrorString(status));
        }
    }

    CaptureFork(const CaptureFork&)            = delete;
    CaptureFork& operator=(const CaptureFork&) = delete;

    [[nodiscard]] cudaStream_t begin() {
        assert(!pending_);
        if (side_ == nullptr) { return main_; }
        CUDA_CHECK(cudaEventRecord(input_, main_));
        CUDA_CHECK(cudaStreamWaitEvent(side_, input_, 0));
        pending_ = true;
        return side_;
    }

    // The caller may place a completion marker before queuing later side-stream work.
    void signal() {
        assert(pending_ && !signaled_);
        CUDA_CHECK(cudaEventRecord(ready_, side_));
        signaled_ = true;
    }

    void join() {
        if (!pending_) { return; }
        if (!signaled_) { signal(); }
        CUDA_CHECK(cudaStreamWaitEvent(main_, ready_, 0));
        pending_  = false;
        signaled_ = false;
    }

private:
    cudaStream_t main_;
    cudaStream_t side_;
    cudaEvent_t input_;
    cudaEvent_t ready_;
    bool pending_  = false;
    bool signaled_ = false;
};

} // namespace

Forward::Forward(const ModelView& model, const ExpertPlacement& experts, State& state,
                 std::int32_t max_tokens, std::int32_t head_columns, FeatureCapture capture,
                 PrefillMode prefill_mode, runtime::expert_offload::ExpertHelper* helper,
                 Tensor route_counts)
    : model_(model), experts_(experts), state_(state), helper_(helper), route_counts_(route_counts),
      max_tokens_(max_tokens), head_columns_(head_columns), capture_(capture),
      prefill_mode_(prefill_mode),
      arena_(workspace_bytes(state, max_tokens, head_columns, capture, prefill_mode)) {
    if (max_tokens < 1 || max_tokens > kMaxForwardTokens || head_columns < 1 ||
        head_columns > max_tokens) {
        throw std::invalid_argument("DeepSeek forward: invalid token or head column bound");
    }
    if (prefill_mode == PrefillMode::DecoderReplay && max_tokens < kReplayTokens) {
        throw std::invalid_argument("DeepSeek forward: bounded replay needs 128-column forwards");
    }
    if (route_counts_.data != nullptr &&
        (route_counts_.dtype != DType::I64 || route_counts_.ne[0] != kExperts ||
         route_counts_.ne[1] != kLayers)) {
        throw std::invalid_argument("DeepSeek forward: route counts must be I64 [192, 40]");
    }
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (helper_ != nullptr) { helper_view_ = helper_->cuda_view(); }
#endif
    buffers_ = layout(arena_, max_tokens, head_columns,
                      attention_op_workspace_bytes(state, max_tokens), capture, prefill_mode);
    ForwardBuffers& b = buffers_;
    // The input rows and the Engram layers' row blocks are views of their upload blocks.
    auto* words = static_cast<std::int32_t*>(b.inputs.data);
    b.token_ids = Tensor(words, DType::I32, {max_tokens});
    b.positions = Tensor(words + max_tokens, DType::I32, {max_tokens});
    b.lanes     = Tensor(words + std::ptrdiff_t{2} * max_tokens, DType::I32, {max_tokens});
    for (std::int32_t e = 0; e < kEngramBlocks; ++e) {
        b.engram_rows.at(static_cast<std::size_t>(e)) =
            Tensor(static_cast<std::uint8_t*>(b.engram_block.data) +
                       static_cast<std::ptrdiff_t>(e) * kEngramColumnBytes * max_tokens,
                   DType::U8, {kEngramColumnBytes, max_tokens});
    }
    const auto offset = [&](const Tensor& tensor) {
        return static_cast<std::size_t>(static_cast<const std::byte*>(tensor.data) -
                                        static_cast<const std::byte*>(b.sampled.data));
    };
    sampled_layout_ = SampledLayout{
        .logprob      = offset(b.sampled_logprob),
        .top_ids      = offset(b.top_ids),
        .top_logprobs = offset(b.top_logprobs),
        .bytes = offset(b.top_logprobs) + static_cast<std::size_t>(ops::kMaximumTopLogprobs) *
                                              static_cast<std::size_t>(head_columns) *
                                              sizeof(float),
    };
    // The read of the embedding takes copy 0 of the four identical copies.
    std::vector<float> first(static_cast<std::size_t>(kCopies) * max_tokens, 0.0F);
    for (std::int32_t t = 0; t < max_tokens; ++t) {
        first[static_cast<std::size_t>(kCopies) * t] = 1.0F;
    }
    CUDA_CHECK(cudaMemcpy(b.first_pre.data, first.data(), first.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    std::array<std::int32_t, kMaxLanes> iota{};
    for (std::int32_t i = 0; i < kMaxLanes; ++i) { iota.at(static_cast<std::size_t>(i)) = i; }
    CUDA_CHECK(cudaMemcpy(b.iota_columns.data, iota.data(), sizeof(iota), cudaMemcpyHostToDevice));
}

std::size_t Forward::workspace_bytes(State& state, std::int32_t max_tokens,
                                     std::int32_t head_columns, FeatureCapture capture,
                                     PrefillMode prefill_mode) {
    return layout_bytes(max_tokens, head_columns, attention_op_workspace_bytes(state, max_tokens),
                        capture, prefill_mode);
}

std::int64_t Forward::route_stride() const noexcept { return route_elements(max_tokens_); }

void Forward::layers(std::int32_t tokens, std::int32_t lane, std::int32_t start, WindowWrite window,
                     cudaStream_t stream,
                     const std::array<cudaEvent_t, kEngramLayerIds.size()>& rows_ready) {
    run(tokens, lane, start, window, LayerSpan::All, ReplayKeep{}, stream, rows_ready);
}

void Forward::encoder_layers(std::int32_t tokens, std::int32_t lane, std::int32_t start,
                             const ReplayKeep& keep, cudaStream_t stream) {
    if (prefill_mode_ != PrefillMode::DecoderReplay || keep.count < 0 || keep.column < 0 ||
        keep.slot < 0 || keep.column > tokens - keep.count ||
        keep.slot > kReplayTokens - keep.count) {
        throw std::invalid_argument("DeepSeek forward: invalid bounded-replay encoder forward");
    }
    run(tokens, lane, start, WindowWrite::Stage, LayerSpan::Encoder, keep, stream, {});
}

void Forward::decoder_layers(std::int32_t tokens, std::int32_t lane, std::int32_t start,
                             cudaStream_t stream) {
    if (prefill_mode_ != PrefillMode::DecoderReplay || tokens > kReplayTokens) {
        throw std::invalid_argument("DeepSeek forward: invalid bounded-replay decoder forward");
    }
    run(tokens, lane, start, WindowWrite::Stage, LayerSpan::Decoder, ReplayKeep{}, stream, {});
}

void Forward::run(std::int32_t tokens, std::int32_t lane, std::int32_t start, WindowWrite window,
                  LayerSpan span, const ReplayKeep& keep, cudaStream_t stream,
                  const std::array<cudaEvent_t, kEngramLayerIds.size()>& rows_ready) {
    const std::int32_t t = tokens;
    if (t < 1 || t > max_tokens_) {
        throw std::invalid_argument("DeepSeek forward: column count outside the workspace");
    }
    // The decoder tail starts at layer 20 from the kept residual; the encoder half stops after
    // layer 20's compression.
    const std::int32_t first_layer          = span == LayerSpan::Decoder ? kDecoderFirstLayer : 0;
    ForwardBuffers& b                       = buffers_;
    const Tensor positions                  = columns(b.positions, 0, t);
    const Tensor lanes                      = columns(b.lanes, 0, t);
    Tensor x                                = columns(b.residual, 2, t);
    Tensor attention_input                  = columns(b.attention_input, 1, t);
    ops::I8G32Activation attention_input_i8 = columns(b.attention_input_i8, t);
    Tensor ffn_input                        = columns(b.ffn_input, 1, t);
    ops::I8G32Activation ffn_input_i8       = columns(b.ffn_input_i8, t);
    ops::I8G32Activation head_input_i8      = columns(b.head_input_i8, t);
    Tensor a_pre = columns(b.attention_pre, 1, t), a_post = columns(b.attention_post, 1, t),
           a_comb = columns(b.attention_comb, 1, t);
    Tensor f_pre = columns(b.ffn_pre, 1, t), f_post = columns(b.ffn_post, 1, t),
           f_comb = columns(b.ffn_comb, 1, t);
    Tensor topk   = columns(b.topk, 1, t);
    Tensor pool   = columns(b.pool, 1, t);
    ops::SwaStaging staging{columns(b.window_staging, 1, t), start,
                            span == LayerSpan::Decoder ? ops::SwaHistory::Truncated
                                                       : ops::SwaHistory::Ring};

    // Only a captured Append forward forks: the events become graph edges, while an eager
    // fork could leave work on the side stream if a later enqueue threw.
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    if (window == WindowWrite::Append) {
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
    }
    const bool captured        = capture_status == cudaStreamCaptureStatusActive;
    const auto weight_prologue = window == WindowWrite::Append
                                     ? ops::I8G32WeightPrologue::ImmutableWeights
                                     : ops::I8G32WeightPrologue::Ordered;
    CaptureFork coefficient_fork(stream, captured ? coefficients_stream_.get() : nullptr,
                                 coefficients_events_.input.get(),
                                 coefficients_events_.ready.get());
    CaptureFork index_fork(stream, captured ? index_stream_.get() : nullptr,
                           index_events_.input.get(), index_events_.ready.get());
    const auto coefficients = [&](const MhcWeights& weights, Tensor& pre, Tensor& post,
                                  Tensor& comb) {
        ops::mhc_coefficients(x, weights.fn, weights.scale, weights.base, pre, post, comb,
                              b.mhc_workspace, coefficient_fork.begin());
    };
    const auto project_engram = [&](std::size_t module, ops::I8G32Activation input, Tensor& kv,
                                    cudaStream_t s) {
        if (window == WindowWrite::Append) {
            CUDA_CHECK(cudaStreamWaitEvent(s, rows_ready.at(module), 0));
        }
        ops::engram_activation(columns(b.engram_rows.at(module), 1, t), input, s);
        const auto layer = static_cast<std::size_t>(kEngramLayerIds.at(module));
        ops::linear(input, model_.layers.at(layer).engram.kv, kv, s);
    };
    auto* const engram_side = captured ? engram_stream_.get() : nullptr;
    static_assert(kEngramLayerIds.size() == 2);
    std::array<CaptureFork, kEngramLayerIds.size()> engram_forks{
        CaptureFork(stream, engram_side, engram_events_[0].input.get(),
                    engram_events_[0].ready.get()),
        CaptureFork(stream, engram_side, engram_events_[1].input.get(),
                    engram_events_[1].ready.get()),
    };
    const bool early_engram = captured;
    if (early_engram) {
        if (t > head_columns_) {
            throw std::invalid_argument("DeepSeek forward: captured Engram exceeds head columns");
        }
        // Start each projection as soon as its row panel arrives. Separate completion markers
        // let layer 1 use its projection without waiting for layer 14 on the same stream.
        const auto input = columns(b.decode_engram_input_i8, t);
        for (std::size_t module = 0; module < engram_forks.size(); ++module) {
            CaptureFork& fork = engram_forks.at(module);
            Tensor kv         = columns(b.decode_engram_kv.at(module), 1, t);
            project_engram(module, input, kv, fork.begin());
            fork.signal();
        }
    }

    if (span == LayerSpan::Decoder) {
        // The kept residual entering layer 20 (tail slots 0..t-1 are the first t columns of the
        // FP32 [5120, 4, 128] block, contiguous as x's), then layer 20's attention read with
        // layer 19's FFN pre mix, as the FFN write of layer 19 fuses it in a full forward.
        CUDA_CHECK(cudaMemcpyAsync(x.data, b.replay_residual.data, x.bytes(),
                                   cudaMemcpyDeviceToDevice, stream));
        const ops::MhcRead read{
            columns(b.replay_pre, 1, t),
            model_.layers.at(static_cast<std::size_t>(kDecoderFirstLayer)).attention_norm,
            &attention_input, &attention_input_i8};
        ops::mhc_read(x, read, stream);
    } else {
        // Embedding, replicated into the four copies, and the first attention read.
        Tensor embedding = columns(b.embedding, 1, t);
        ops::embedding(columns(b.token_ids, 0, t), model_.embedding, embedding, stream);
        constexpr std::size_t kRowBytes = static_cast<std::size_t>(kHidden) * sizeof(float);
        for (std::int32_t j = 0; j < kCopies; ++j) {
            CUDA_CHECK(cudaMemcpy2DAsync(
                static_cast<float*>(x.data) + static_cast<std::ptrdiff_t>(j) * kHidden,
                kCopies * kRowBytes, embedding.data, kRowBytes, kRowBytes,
                static_cast<std::size_t>(t), cudaMemcpyDeviceToDevice, stream));
        }
        const ops::MhcRead read{columns(b.first_pre, 1, t), model_.layers[0].attention_norm,
                                &attention_input, &attention_input_i8};
        ops::mhc_read(x, read, stream);
    }

    for (std::int32_t layer = first_layer; layer < kLayers; ++layer) {
        const LayerWeights& w    = model_.layers.at(static_cast<std::size_t>(layer));
        const ops::TailRope rope = tail_rope(layer);
        const std::int32_t ratio = compress_ratio(layer);

        if (span == LayerSpan::Encoder && layer == kDecoderFirstLayer) {
            // The decoder's global KV: layer 20's compressed row and index key of every column
            // (ratio 1, so every column completes its group), from the attention input that
            // layer 19's FFN write read. Then keep the tail's layer-20 inputs.
            const std::int32_t source = kv_source_index(layer);
            Tensor ckv = columns(b.compressor_kv.at(static_cast<std::size_t>(source)), 1, t);
            ops::bf16_projection(attention_input, w.compressor.kv, ckv, stream);
            ops::kv_compress(ckv, Tensor(), Tensor(), w.compressor.norm, w.compressor.index_key,
                             w.compressor.index_key_norm, positions, lanes, rope,
                             state_.compressed(source), stream);
            if (keep.count > 0) {
                const std::size_t column_bytes = static_cast<std::size_t>(x.nb[2]);
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(b.replay_residual.data) +
                                               static_cast<std::size_t>(keep.slot) * column_bytes,
                                           static_cast<const std::byte*>(x.data) +
                                               static_cast<std::size_t>(keep.column) * column_bytes,
                                           static_cast<std::size_t>(keep.count) * column_bytes,
                                           cudaMemcpyDeviceToDevice, stream));
                const std::size_t pre_bytes = static_cast<std::size_t>(f_pre.nb[1]);
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(b.replay_pre.data) +
                                               static_cast<std::size_t>(keep.slot) * pre_bytes,
                                           static_cast<const std::byte*>(f_pre.data) +
                                               static_cast<std::size_t>(keep.column) * pre_bytes,
                                           static_cast<std::size_t>(keep.count) * pre_bytes,
                                           cudaMemcpyDeviceToDevice, stream));
            }
            break;
        }

        // The drafter's features: the mean of the four copies entering layers 37..39, for the
        // columns from feature_first(T).
        const bool captures_features =
            capture_ == FeatureCapture::Dspark && layer >= kDsparkFirstFeature;
        if (captures_features) {
            const std::int32_t first = feature_first(t);
            const Tensor input       = x.slice(2, first, t - first);
            Tensor out = b.features.slice(0, (layer - kDsparkFirstFeature) * kHidden, kHidden)
                             .slice(1, 0, t - first);
            ops::stream_mean(input, out, stream);
        }

        // Engram injection, fused with the attention read of the updated residual (the read
        // uses the previous layer's FFN pre mix).
        if (const std::int32_t e = engram_index(layer); e >= 0) {
            const auto module = static_cast<std::size_t>(e);
            Tensor kv = columns(early_engram ? b.decode_engram_kv.at(module) : b.engram_kv, 1, t);
            if (early_engram) {
                engram_forks.at(module).join();
            } else {
                project_engram(module, columns(b.engram_input_i8, t), kv, stream);
            }
            const ops::MhcRead read{f_pre, w.attention_norm, &attention_input, &attention_input_i8};
            ops::engram_gate_inject(kv, w.engram.gate, x, &read, stream);
        }
        coefficients(w.hc_attention, a_pre, a_post, a_comb);

        // Only the forked schedule leaves the mHC producer immediately before the pair.
        // Draft feature capture inserts a main-stream node between them.
        const auto pair_prologue =
            captured && !captures_features ? weight_prologue : ops::I8G32WeightPrologue::Ordered;
        Tensor q_a = columns(b.q_a, 1, t);
        Tensor kv  = columns(b.kv, 1, t);
        ops::linear_pair(attention_input_i8, w.q_a, w.kv, q_a, kv, stream, pair_prologue);
        ops::I8G32Activation query_rank_i8 = columns(b.query_rank_i8, t);
        Tensor query_rank                  = columns(b.query_rank, 1, t);
        ops::SwaRing& ring                 = state_.ring(layer);
        const bool index_layer             = is_index_layer(layer);
        Tensor* index_rank                 = index_layer ? &query_rank : nullptr;
        if (window == WindowWrite::Append) {
            ops::swa_kv_append_normalized_query(kv, w.kv_norm, positions, lanes, rope, ring, q_a,
                                                w.q_a_norm, query_rank_i8, index_rank, stream);
        } else {
            ops::rmsnorm_i8g32(q_a, w.q_a_norm, kRmsEpsilon, &query_rank_i8, index_rank, stream);
        }
        // The fused append publishes the BF16 rank before the fork. Index selection runs
        // beside q_b, preceded on the side stream by compression when this is also a KV
        // source layer. Non-index KV sources compress on the caller's stream.
        cudaStream_t index_stream = captured && index_layer ? index_fork.begin() : stream;
        Tensor query              = columns(b.query, 2, t);
        Tensor query_flat         = query.view({kQueryDim, t});
        ops::linear(query_rank_i8, w.q_b, query_flat, stream, weight_prologue);
        if (window == WindowWrite::Stage) {
            ops::swa_kv_stage(kv, w.kv_norm, positions, rope, staging, stream);
        }
        DeviceArena attention_workspace(b.attention_workspace);
        ops::SparseMqaSelection selection{};
        if (ratio != 0) {
            const std::int32_t source          = kv_source_index(layer);
            ops::CompressedKvState& compressed = state_.compressed(source);
            // The decoder tail's layer-20 rows were compressed by the encoder forwards.
            if (is_kv_source(layer) && span != LayerSpan::Decoder) {
                Tensor ckv = columns(b.compressor_kv.at(static_cast<std::size_t>(source)), 1, t);
                ops::bf16_projection(attention_input, w.compressor.kv, ckv, index_stream);
                if (ratio == 2) {
                    Tensor score =
                        columns(b.compressor_score.at(static_cast<std::size_t>(source)), 1, t);
                    ops::bf16_projection(attention_input, w.compressor.gate, score, index_stream);
                    ops::kv_compress(ckv, score, state_.pending(source), w.compressor.norm,
                                     w.compressor.index_key, w.compressor.index_key_norm, positions,
                                     lanes, rope, compressed, index_stream);
                } else {
                    ops::kv_compress(ckv, Tensor(), Tensor(), w.compressor.norm,
                                     w.compressor.index_key, w.compressor.index_key_norm, positions,
                                     lanes, rope, compressed, index_stream);
                }
            }
            if (index_layer) {
                Tensor index_query   = columns(b.index_query, 2, t);
                Tensor index_flat    = index_query.view({kIndexQueryDim, t});
                Tensor index_weights = columns(b.index_weights, 1, t);
                ops::bf16_projection(query_rank, w.indexer.query_b, index_flat, index_stream);
                ops::bf16_projection(attention_input, w.indexer.head_weights, index_weights,
                                     index_stream);
                const ops::IndexSelectMode mode = index_mode(layer);
                Tensor pool_out = mode == ops::IndexSelectMode::FullWithPool ? pool : Tensor();
                ops::index_select(index_query, index_weights, positions, lanes, compressed, rope,
                                  mode, mode == ops::IndexSelectMode::PoolMasked ? pool : Tensor(),
                                  topk, pool_out, attention_workspace, index_stream);
            }
            selection = ops::SparseMqaSelection{&compressed, topk};
        }
        index_fork.join();
        ops::I8G32Activation attention_output = columns(b.attention_output_i8, t);
        ops::sparse_mqa_attention(query, positions, lanes, ring,
                                  window == WindowWrite::Stage ? &staging : nullptr,
                                  ratio != 0 ? &selection : nullptr, w.sinks, rope,
                                  attention_output, attention_workspace, stream);
        if (window == WindowWrite::Stage) { ops::swa_ring_commit(staging, t, lane, ring, stream); }
        ops::I8G32Activation latent_i8 = columns(b.output_latent_i8, t);
        ops::grouped_linear(attention_output, w.output_a, kOutputGroups, latent_i8,
                            b.output_latent_workspace, stream);
        Tensor attention = columns(b.attention_output, 1, t);
        ops::linear(latent_i8, w.output_b, attention, stream);
        // The in-place write needs the attention mixes and must not race their read of x.
        coefficient_fork.join();
        const ops::MhcRead ffn_read{a_pre, w.ffn_norm, &ffn_input, &ffn_input_i8};
        ops::mhc_write(attention, x, a_post, a_comb, x, &ffn_read, stream);
        coefficients(w.hc_ffn, f_pre, f_post, f_comb);

        // Router, shared expert and routed experts use the input from ffn_read, not f_pre.
        Tensor logits  = columns(b.router_logits, 1, t);
        Tensor weights = columns(b.route_weights, 1, t);
        Tensor ids(static_cast<std::int32_t*>(b.route_ids.data) +
                       static_cast<std::ptrdiff_t>(layer) * route_stride(),
                   DType::I32, {kRoutes, t});
        ops::bf16_projection(ffn_input, w.router_gate, logits, stream);
        ops::sqrt_softplus_route(logits, w.router_bias, kRouteScale, ids, weights, stream,
                                 positions);
        ops::I8G32Activation hidden = columns(b.shared_hidden_i8, t);
        Tensor shared               = columns(b.shared_output, 1, t);
        Tensor routed               = columns(b.routed_output, 1, t);
        Tensor local;
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
        if (helper_ != nullptr) {
            // Send first so the helper works while the primary computes both its partials.
            helper_send(layer, layer - first_layer, t, window, ids, weights, ffn_input_i8, stream);
            local = experts_.local_experts(layer);
        }
#endif
        Tensor gate = columns(b.shared_gate, 1, t);
        Tensor up   = columns(b.shared_up, 1, t);
        ops::linear_pair(ffn_input_i8, w.shared_gate, w.shared_up, gate, up, stream);
        ops::clamped_swiglu_i8g32(gate, up, hidden, stream);
        ops::linear(hidden, w.shared_down, shared, stream, weight_prologue);
        DeviceArena expert_workspace(b.expert_workspace);
        ops::iq_clamped_experts(ffn_input_i8, ids, weights, experts_.table(layer),
                                local.data != nullptr ? &local : nullptr, routed, expert_workspace,
                                stream);
        ops::MhcWritePartials partials{.shared = shared, .remote = {}, .remote_map = {}};
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
        if (helper_ != nullptr) {
            helper_receive(layer, layer - first_layer, t, window, partials, stream);
        }
#endif

        // The FFN write, fused with the next read: the next layer's attention input, or the head
        // input after the last layer. An Engram layer reads after its injection instead.
        coefficient_fork.join();
        const std::int32_t next = layer + 1;
        if (next == kLayers) {
            const ops::MhcRead read{f_pre, model_.output_norm, nullptr, &head_input_i8};
            ops::mhc_write(routed, x, f_post, f_comb, x, &read, stream, &partials);
        } else if (engram_index(next) >= 0) {
            ops::mhc_write(routed, x, f_post, f_comb, x, nullptr, stream, &partials);
        } else {
            const ops::MhcRead read{f_pre,
                                    model_.layers.at(static_cast<std::size_t>(next)).attention_norm,
                                    &attention_input, &attention_input_i8};
            ops::mhc_write(routed, x, f_post, f_comb, x, &read, stream, &partials);
        }
    }
    if (window == WindowWrite::Append && route_counts_.data != nullptr) {
        Tensor ids(b.route_ids.data, DType::I32, {kRoutes, t, kLayers});
        ids.nb[2] = route_stride() * static_cast<std::int64_t>(sizeof(std::int32_t));
        ops::iq_expert_route_counts(ids, route_counts_, stream);
    }
}

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
namespace {

constexpr std::int32_t kGroups = kHidden / 32;

} // namespace

void Forward::helper_send(std::int32_t layer, std::int32_t request, std::int32_t t,
                          WindowWrite window, const Tensor& ids, const Tensor& weights,
                          const ops::I8G32Activation& x, cudaStream_t stream) {
    const Tensor local = experts_.local_experts(layer);
    if (window == WindowWrite::Append) {
        const runtime::expert_offload::ExpertRoundPanels& p = helper_view_.rounds[0];
        const auto capacity = static_cast<std::int32_t>(p.mailbox.capacity);
        if (t > capacity) {
            throw std::invalid_argument(
                "DeepSeek forward: the round exceeds the helper's capacity");
        }
        Tensor routed_local(p.routed_local, DType::I32, {ops::kIqExpertMaskWords});
        Tensor map(p.compact_map, DType::I32, {t});
        Tensor count(p.compact_count, DType::I32, {1});
        Tensor codes(p.compact_x, DType::I8, {kHidden, capacity});
        Tensor scales(p.compact_scales, DType::FP32, {kGroups, capacity});
        Tensor compact_ids(p.compact_ids, DType::I32, {kRoutes, capacity});
        Tensor compact_weights(p.compact_weights, DType::FP32, {kRoutes, capacity});
        ops::iq_expert_partition(x, ids, weights, local, routed_local, map, count, codes, scales,
                                 compact_ids, compact_weights, stream);
        expert_mailbox_cuda_publish(p.mailbox, static_cast<std::uint32_t>(layer), p.compact_x,
                                    p.compact_scales, p.compact_ids, p.compact_weights,
                                    p.compact_count, static_cast<std::uint32_t>(t), stream);
        return;
    }
    const runtime::expert_offload::ExpertHelperCudaView& v = helper_view_;
    if (static_cast<std::uint32_t>(t) > v.prefill_tokens) {
        throw std::invalid_argument("DeepSeek forward: the sub-chunk exceeds the helper's prefill");
    }
    Tensor helper_ids(v.prefill_ids, DType::I32, {kRoutes, t});
    Tensor helper_weights(v.prefill_weights, DType::FP32, {kRoutes, t});
    Tensor codes(v.prefill_codes, DType::I8, {kHidden, t});
    Tensor scales(v.prefill_scales, DType::FP32, {kGroups, t});
    ops::iq_expert_prefill_routes(ids, weights, local, helper_ids, helper_weights, stream);
    ops::iq_expert_prefill_activation(x, codes, scales, stream);
    helper_->submit_prefill(ExpertPrefillShape{.request = static_cast<std::uint32_t>(request),
                                               .layer   = static_cast<std::uint32_t>(layer),
                                               .tokens  = static_cast<std::uint32_t>(t),
                                               .form    = v.rounds[0].mailbox.geometry.prefill_a8},
                            v.prefill_codes, v.prefill_scales, v.prefill_ids, v.prefill_weights);
}

void Forward::helper_receive(std::int32_t layer, std::int32_t request, std::int32_t t,
                             WindowWrite window, ops::MhcWritePartials& partials,
                             cudaStream_t stream) {
    if (window == WindowWrite::Append) {
        const runtime::expert_offload::ExpertRoundPanels& p = helper_view_.rounds[0];
        const auto capacity = static_cast<std::int32_t>(p.mailbox.capacity);
        expert_mailbox_cuda_acquire(p.mailbox, static_cast<std::uint32_t>(layer), p.compact_count,
                                    p.remote_partial, stream);
        partials.remote     = Tensor(p.remote_partial, DType::BF16, {kHidden, capacity});
        partials.remote_map = Tensor(p.compact_map, DType::I32, {t});
        return;
    }
    const runtime::expert_offload::ExpertHelperCudaView& v = helper_view_;
    helper_->collect_prefill(ExpertPrefillShape{.request = static_cast<std::uint32_t>(request),
                                                .layer   = static_cast<std::uint32_t>(layer),
                                                .tokens  = static_cast<std::uint32_t>(t),
                                                .form    = v.rounds[0].mailbox.geometry.prefill_a8},
                             v.prefill_remote);
    partials.remote = Tensor(v.prefill_remote, DType::BF16, {kHidden, t});
}
#endif

void Forward::commit(std::int32_t tokens, const Tensor& column_list, std::int32_t count,
                     cudaStream_t stream, SlotImage image) {
    if (tokens < 1 || tokens > max_tokens_ || count < 1 || count > kMaxLanes) {
        throw std::invalid_argument(
            "DeepSeek forward: commit column count outside the round bounds");
    }
    const std::int32_t t   = tokens;
    const Tensor list      = column_list.slice(0, 0, count);
    const Tensor positions = columns(buffers_.positions, 0, t);
    const Tensor lanes     = columns(buffers_.lanes, 0, t);
    for (std::int32_t source = 0; source < kPendingSources; ++source) {
        const auto s = static_cast<std::size_t>(source);
        ops::kv_compress_commit(
            columns(buffers_.compressor_kv.at(s), 1, t),
            columns(buffers_.compressor_score.at(s), 1, t), positions, lanes, list,
            image == SlotImage::Live ? state_.pending(source) : state_.checkpoint_pending(source),
            stream);
    }
}

void Forward::head(std::int32_t first, std::int32_t count, cudaStream_t stream) {
    if (first < 0 || count < 1 || count > head_columns_ || first > max_tokens_ - count) {
        throw std::invalid_argument("DeepSeek forward: head columns outside the workspace");
    }
    Tensor logits = columns(buffers_.logits, 1, count);
    ops::linear(ops::i8g32_activation_columns(buffers_.head_input_i8, first, count), model_.head,
                logits, stream);
}

void Forward::sample(std::int32_t first, std::int32_t count, std::int32_t purpose,
                     cudaStream_t stream) {
    if (first < 0 || count < 1 || count > head_columns_ || first > max_tokens_ - count) {
        throw std::invalid_argument("DeepSeek forward: sampled columns outside the workspace");
    }
    ForwardBuffers& b      = buffers_;
    const std::int32_t n   = count;
    const Tensor logits    = columns(b.logits, 1, n);
    const Tensor positions = b.positions.slice(0, first, n);
    Tensor sampled         = columns(b.sampled, 0, n);
    DeviceArena workspace(b.sampling_workspace);
    ops::sample(logits, sampled, kVocab,
                static_cast<const ops::SamplingConfig*>(b.sampling_configs.data), positions,
                purpose, workspace, stream);
}

void Forward::logprobs(std::int32_t count, cudaStream_t stream) {
    if (count < 1 || count > head_columns_) {
        throw std::invalid_argument("DeepSeek forward: logprobs rows outside the sampler");
    }
    ForwardBuffers& b    = buffers_;
    const std::int32_t n = count;
    Tensor token_logprob = columns(b.sampled_logprob, 1, n);
    Tensor top_ids       = columns(b.top_ids, 2, n);
    Tensor top_logprobs  = columns(b.top_logprobs, 2, n);
    ops::token_logprobs(columns(b.logits, 1, n).view({kVocab, 1, n}),
                        columns(b.sampled, 0, n).view({1, n}), columns(b.logprob_rows, 0, n),
                        nullptr, nullptr, kVocab, token_logprob, top_ids, top_logprobs, stream);
}

} // namespace ninfer::targets::deepseek_v4_1_flash
