#include "targets/mistral5/impl/runtime/forward.h"

#include "core/device.h"
#include "core/device_copy.h"
#include "core/expert_stall_watch.h"
#include "core/unrecoverable_failure.h"
#include "targets/mistral5/impl/runtime/route_ids_wait.h"
#include "ninfer/ops/bf16_projection.h"
#include "ninfer/ops/causal_conv1d_silu.h"
#include "ninfer/ops/clamped_relu2.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/gated_delta_product.h"
#include "ninfer/ops/gdp_control.h"
#include "ninfer/ops/layer_norm.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/moe_expert_partition.h"
#include "ninfer/ops/moe_experts.h"
#include "ninfer/ops/moe_route.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/position.h"
#include "ninfer/ops/rescore_logits.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/speculative_round.h"
#include "ninfer/ops/token_logprobs.h"
#include "ninfer/ops/wide_residual.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <exception>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {
namespace {

constexpr std::int32_t kH           = Geometry::hidden;
constexpr ops::MoeGeometry kMoe     = Geometry::moe;
constexpr std::int32_t kStreams     = ops::kWideResidualStreams;
constexpr std::int32_t kGdpKeyDim   = ops::kGdpKeyDim;
constexpr std::int32_t kGdpHeads    = ops::kGdpControlHeads;
constexpr std::int32_t kGdpUpdates  = ops::kGdpControlUpdates;
constexpr std::int32_t kGdpValueDim = ops::kGdpControlValueDim;
// The indexer's LayerNorm epsilon (the key's is fixed inside dsa_state_append).
constexpr float kIndexNormEps = 1.0e-6F;
// One column of logits and of hidden states, the rows the lanes' states keep.
constexpr std::size_t kLogitsBytes = static_cast<std::size_t>(kVocabRows) * sizeof(std::uint16_t);
constexpr std::size_t kHiddenBytes = static_cast<std::size_t>(kH) * sizeof(std::uint16_t);

static_assert(Geometry::gdp_query_rows == kGdpKeyDim * kGdpHeads &&
              Geometry::gdp_key_rows == kGdpKeyDim * kGdpUpdates * kGdpHeads &&
              Geometry::gdp_value_rows == kGdpValueDim * kGdpUpdates * kGdpHeads);
static_assert(kMaxLanes <= kMaxDeviceRowCopies);
static_assert(kGdpUpdates == ops::kGdpUpdates && kGdpValueDim == ops::kGdpValueDim);
static_assert(Geometry::dense_intermediate >= Geometry::shared_intermediate);
static_assert(kH == ops::kDsaIndexInputDim);
static_assert(kMaxLanes <= ops::kGdpSnapshotMaxBatch && kMaxLanes <= ops::kGdpFoldMaxRows &&
              kVerifyWidth <= ops::kGdpSnapshotMaxWidth);
static_assert(Geometry::dense_intermediate >= 2 * kH,
              "the MTP stem stages its joined input in the dense FFN's hidden buffer");

// The reads of the wide residual that one write forms with it (wide_residual_write_read).
class NextReads {
public:
    void add(const WideReadWeights& weights, const Tensor& x) {
        reads_.at(count_++) = {.logits = weights.logits, .norm = weights.norm, .x = x};
    }

    [[nodiscard]] std::span<const ops::WideResidualReader> readers() const noexcept {
        return std::span(reads_).first(count_);
    }

private:
    std::array<ops::WideResidualReader, ops::kWideResidualMaxReaders> reads_;
    std::size_t count_ = 0;
};

// The small copies of a round between host and device, and within the device, as a kernel. A DMA
// would wait on the copy engine for a whole record or answer of a prefill step beside the round,
// and stream priorities order kernels only.
void copy_by_kernel(void* destination, const void* source, std::size_t bytes, cudaStream_t stream) {
    copy_device_rows_async(destination, bytes, source, bytes, bytes, 1, stream);
}

bool mtp_enabled(const State& state) noexcept { return state.mtp() == MtpExecution::Enabled; }

std::int32_t checked_chunk_tokens(std::int32_t max_chunk_tokens) {
    if (max_chunk_tokens < 1 || max_chunk_tokens > Forward::kMaxChunkTokens) {
        throw std::invalid_argument("mistral5 forward: the prefill chunk " +
                                    std::to_string(max_chunk_tokens) + " is outside [1, " +
                                    std::to_string(Forward::kMaxChunkTokens) + "]");
    }
    return max_chunk_tokens;
}

// Peak workspace of the sparse attention over every call of 1 .. max_columns columns and every
// visible prefix up to the lane capacity. Neither Op's workspace is monotone: a narrower attention
// call splits each query over more CTAs (48 columns need more than 53), and the selection scores
// its queries in chunks sized by the prefix.
std::size_t attention_workspace_bytes(std::int32_t max_columns, std::int32_t lane_capacity) {
    std::size_t bytes = 0;
    for (std::int32_t columns = 1; columns <= max_columns; ++columns) {
        bytes = std::max(
            bytes, ops::dsa_selected_attention_workspace_bytes(columns, Geometry::index_topk));
    }
    // At a fixed prefix the selection's workspace grows with the columns.
    for (std::int32_t visible = 1; visible <= lane_capacity; ++visible) {
        bytes = std::max(bytes, ops::dsa_index_select_workspace_bytes(max_columns, visible));
    }
    return bytes;
}

} // namespace

Tensor Forward::allocate(DType dtype, std::initializer_list<std::int32_t> shape) {
    std::size_t elements = 1;
    for (const std::int32_t extent : shape) { elements *= static_cast<std::size_t>(extent); }
    DeviceBuffer& buffer = buffers_.emplace_back(elements * dtype_size(dtype));
    activation_bytes_ += buffer.bytes;
    return Tensor(buffer.p, dtype, shape);
}

Forward::Forward(const ModelView& model, State& state, std::int32_t max_chunk_tokens,
                 cudaStream_t stream, ExpertHelpers* helpers, const ForwardStreams& streams,
                 const Weight* mxfp8_head, RoutedPrepare prepare)
    : model_(model), state_(state), stream_(stream),
      max_chunk_tokens_(checked_chunk_tokens(max_chunk_tokens)),
      max_columns_(std::max(max_chunk_tokens_, max_round_columns(state.lanes()))),
      max_sub_columns_(
          std::max(std::min(max_chunk_tokens_, kSubChunkTokens), max_round_columns(state.lanes()))),
      mxfp8_head_(mxfp8_head),
      workspace_(std::max(
          {ops::moe_experts_workspace_capacity_bytes(kMoe, max_sub_columns_,
                                                     ops::MoeActivationProfile::A16),
           attention_workspace_bytes(max_sub_columns_, state.lane_capacity()),
           // The widest-K MXFP8 projection, the dense FFN down, bounds every
           // projection's A8 activation codes and scales.
           ops::linear_workspace_capacity_bytes(QType::FP8_E4M3FN_G32_UE8M0, kH,
                                                Geometry::dense_intermediate,
                                                ops::LinearPolicy::AllowA8, 1, max_sub_columns_),
           ops::sampling_workspace_capacity_bytes(kTokenDomain, 1, state.lanes()),
           mxfp8_head == nullptr
               ? std::size_t{0}
               : ops::rescore_logits_workspace_bytes(kTokenDomain, kRescoreMaxColumns),
           ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
               kTokenDomain, 1, kMaxDrafts, 1, state.lanes())})),
      side_stream_(streams.side, streams.sms), latent_stream_(streams.side, streams.sms),
      ingress_(sizeof(Ingress)), egress_(sizeof(Egress)),
      tokens_(sizeof(std::int32_t) * static_cast<std::size_t>(max_columns_)),
      host_expert_ids_(
          sizeof(std::int32_t) * static_cast<std::size_t>(kMoe.top_k) *
          (static_cast<std::size_t>(
               // With helpers a round keeps every trunk layer's ids (round_use).
               helpers == nullptr ? max_columns_
                                  : std::max(max_columns_, max_round_columns(state.lanes()) *
                                                               Geometry::moe_blocks)) +
           (prepare == RoutedPrepare::Published && mtp_enabled(state)
                ? std::size_t{kMaxDrafts} * kMaxLanes
                : 0))),
      helpers_(helpers) {
    // The widest-K side projection, the shared expert's down, bounds the side stream's A8
    // activation codes and scales; below the A8 threshold no side projection takes any.
    if (const std::size_t side_bytes = ops::linear_workspace_capacity_bytes(
            QType::FP8_E4M3FN_G32_UE8M0, kH, Geometry::shared_intermediate,
            ops::LinearPolicy::AllowA8, 1, max_sub_columns_);
        side_bytes > 0) {
        side_workspace_.emplace(side_bytes);
    }
    if (max_sub_columns_ >= 2 * kGdpPieceTokens) {
        recurrence_stream_.emplace(streams.side, streams.sms);
    }
    // Chunk-wide activations take t columns, the sub-chunk scratch u.
    const std::int32_t t  = max_columns_;
    const std::int32_t u  = max_sub_columns_;
    full_.token_ids       = allocate(DType::I32, {t});
    full_.slots           = allocate(DType::I32, {t});
    full_.embedded        = allocate(DType::BF16, {kH, u});
    full_.streams         = allocate(DType::BF16, {kH, kStreams, t});
    full_.x_mix           = allocate(DType::BF16, {kH, u});
    full_.x_shortcut      = allocate(DType::BF16, {kH, u});
    full_.x_ffn           = allocate(DType::BF16, {kH, u});
    full_.mixer_update    = allocate(DType::BF16, {kH, u});
    full_.ffn_update      = allocate(DType::BF16, {kH, u});
    full_.routed          = allocate(DType::BF16, {kH, u});
    full_.hidden          = allocate(DType::BF16, {kH, t});
    full_.gdp_qkv         = allocate(DType::BF16, {Geometry::gdp_conv_channels, u});
    full_.gdp_projection  = allocate(DType::BF16, {ops::kGdpControlProjectionRows, u});
    full_.gdp_query       = allocate(DType::BF16, {Geometry::gdp_query_rows, u});
    full_.gdp_key         = allocate(DType::BF16, {Geometry::gdp_key_rows, u});
    full_.gdp_value       = allocate(DType::BF16, {Geometry::gdp_value_rows, u});
    full_.gdp_decay       = allocate(DType::FP32, {kGdpHeads, u});
    full_.gdp_beta        = allocate(DType::FP32, {kGdpUpdates, kGdpHeads, u});
    full_.gdp_out         = allocate(DType::BF16, {kGdpValueDim, kGdpHeads, u});
    full_.gdp_normed      = allocate(DType::BF16, {Geometry::gdp_output_rows, u});
    full_.attention_query = allocate(DType::BF16, {ops::kDsaHeadDim, ops::kDsaQueryHeads, u});
    full_.attention_kv    = allocate(DType::BF16, {Geometry::attention_kv_rows, u});
    full_.attention_out   = allocate(DType::BF16, {Geometry::attention_query_rows, u});
    full_.index_normed    = allocate(DType::BF16, {kH, u});
    full_.index_query     = allocate(DType::BF16, {ops::kDsaIndexHeadDim, ops::kDsaIndexHeads, u});
    full_.index_key       = allocate(DType::BF16, {ops::kDsaIndexHeadDim, u});
    full_.selected_ids    = allocate(DType::I32, {Geometry::index_topk, u});
    full_.selected_count  = allocate(DType::I32, {u});
    full_.dense_hidden    = allocate(DType::BF16, {Geometry::dense_intermediate, u});
    full_.router_logits   = allocate(DType::FP32, {kMoe.experts, u});
    full_.expert_ids      = allocate(DType::I32, {kMoe.top_k, t});
    full_.route_weights   = allocate(DType::FP32, {kMoe.top_k, t});
    full_.latent          = allocate(DType::BF16, {kMoe.hidden, t});
    full_.latent_mixed    = allocate(DType::BF16, {kMoe.hidden, u});
    full_.latent_normed   = allocate(DType::BF16, {kMoe.hidden, u});
    logits_ = allocate(DType::BF16,
                       {kVocabRows, std::max(kScoreColumns, max_round_columns(state.lanes()))});
    ingress_device_     = allocate(DType::U8, {static_cast<std::int32_t>(sizeof(Ingress))});
    egress_device_      = allocate(DType::U8, {static_cast<std::int32_t>(sizeof(Egress))});
    score_targets_      = allocate(DType::I32, {max_chunk_tokens_});
    score_logprobs_     = allocate(DType::FP32, {max_chunk_tokens_});
    score_top_ids_      = allocate(DType::I32, {1, kScoreColumns});
    score_top_logprobs_ = allocate(DType::FP32, {1, kScoreColumns});
    row_enabled_        = allocate(DType::I32, {1});
    constexpr std::int32_t kEnabled = 1;
    CUDA_CHECK(cudaMemcpy(row_enabled_.data, &kEnabled, sizeof(kEnabled), cudaMemcpyHostToDevice));
    if (mtp_enabled(state)) {
        draft_steps_  = allocate(DType::I32, {kMaxDrafts * state.lanes()});
        drafts_       = allocate(DType::I32, {kMaxDrafts * state.lanes()});
        targets_      = allocate(DType::I32, {kVerifyWidth * state.lanes()});
        lengths_      = allocate(DType::I32, {state.lanes()});
        next_anchors_ = allocate(DType::I32, {state.lanes()});
        mtp_in_       = allocate(DType::BF16, {kH, state.lanes()});
        const Tensor masks =
            allocate(DType::I32, {kAllowedTokenWords, kVerifyWidth, state.lanes()});
        const Tensor sampling = allocate(
            DType::U8, {static_cast<std::int32_t>(sizeof(ops::SamplingConfig)), state.lanes()});
        const Tensor nodes = allocate(DType::I32, {kVerifyWidth, state.lanes(), 2});
        mask_stream_.emplace(streams.side, streams.sms);
        fold_stream_.emplace(StreamPriority::Lowest, streams.sms);
        token_masks_.emplace(masks, sampling, nodes, stream_, kTokenDomain,
                             qwen3_6::TokenMaskCopies::Kernel,
                             helpers_ != nullptr ? &completed_mask_rows_ : nullptr);
    }
    if (helpers_ != nullptr) {
        local_partial_    = allocate(DType::FP32, {kMoe.hidden, max_sub_columns_});
        const auto tables = static_cast<std::int32_t>(helpers_->count() + 1);
        for (auto* masks : {&round_masks_, &prefill_masks_}) {
            masks->emplace(
                allocate(DType::I32, {ops::kMoeExpertMaskWords,
                                      static_cast<std::int32_t>(kHelperLayers), tables}));
        }
        nonfinite_.emplace(ops::kMoeJoinMaxHelpers * sizeof(std::int32_t));
        std::memset(nonfinite_->data(), 0, nonfinite_->size());
        link_stream_.emplace(StreamPriority::Lowest, streams.sms);
        for (auto& event : selected_) { event.emplace(cudaEventDisableTiming); }
        for (auto& event : published_) { event.emplace(cudaEventDisableTiming); }
        answer_stream_.emplace(StreamPriority::Lowest, streams.sms);
        for (auto& event : answered_) { event.emplace(cudaEventDisableTiming); }
        for (auto& event : joined_) {
            event.emplace(cudaEventDisableTiming);
            // The first answer into each buffer finds the event recorded.
            CUDA_CHECK(cudaEventRecord(event->get(), stream_));
        }
    }
    // The first wait_staging finds the event recorded.
    CUDA_CHECK(cudaEventRecord(uploaded_.get(), stream_));
}

void Forward::drain(DrainMode mode, ExpertTraffic traffic) noexcept {
    // Cancel or abandon the split before joining CUDA, which may still be waiting for an answer.
    ExpertStallWatch* watch = nullptr;
    if (mode == DrainMode::Teardown) {
        abandon_split();
    } else if (helpers_ != nullptr) {
        watch = helpers_->stall_watch(split_open_.value_or(traffic));
    }
    if (split_open_) { helpers_->cancel_and_drain(*split_open_); }
    split_open_.reset();
    const auto join = [watch](cudaStream_t stream, ExpertStallPhase phase) {
        const ExpertStallWatch::Wait wait(watch, phase);
        static_cast<void>(cudaStreamSynchronize(stream));
    };
    if (link_stream_) { join(link_stream_->get(), ExpertStallPhase::CudaPublishJoin); }
    if (answer_stream_) { join(answer_stream_->get(), ExpertStallPhase::PrefillAnswerJoin); }
    join(stream_, ExpertStallPhase::CudaComputeJoin);
    join(side_stream_.get(), ExpertStallPhase::CudaAuxiliaryJoin);
    join(latent_stream_.get(), ExpertStallPhase::CudaAuxiliaryJoin);
    if (recurrence_stream_) {
        join(recurrence_stream_->get(), ExpertStallPhase::CudaAuxiliaryJoin);
    }
    if (mask_stream_) { join(mask_stream_->get(), ExpertStallPhase::CudaMaskJoin); }
    if (fold_stream_) { join(fold_stream_->get(), ExpertStallPhase::CudaAuxiliaryJoin); }
}

Forward::Activations Forward::columns(std::int32_t first, std::int32_t count) const {
    Activations a;
    // Each activation's token column is its last dimension.
    const auto wide = [first, count](const Tensor& full, int dim) {
        return full.slice(dim, first, count);
    };
    const auto cut    = [count](const Tensor& full, int dim) { return full.slice(dim, 0, count); };
    a.token_ids       = wide(full_.token_ids, 0);
    a.slots           = wide(full_.slots, 0);
    a.embedded        = cut(full_.embedded, 1);
    a.streams         = wide(full_.streams, 2);
    a.x_mix           = cut(full_.x_mix, 1);
    a.x_shortcut      = cut(full_.x_shortcut, 1);
    a.x_ffn           = cut(full_.x_ffn, 1);
    a.mixer_update    = cut(full_.mixer_update, 1);
    a.ffn_update      = cut(full_.ffn_update, 1);
    a.routed          = cut(full_.routed, 1);
    a.hidden          = wide(full_.hidden, 1);
    a.gdp_qkv         = cut(full_.gdp_qkv, 1);
    a.gdp_projection  = cut(full_.gdp_projection, 1);
    a.gdp_query       = cut(full_.gdp_query, 1);
    a.gdp_key         = cut(full_.gdp_key, 1);
    a.gdp_value       = cut(full_.gdp_value, 1);
    a.gdp_decay       = cut(full_.gdp_decay, 1);
    a.gdp_beta        = cut(full_.gdp_beta, 2);
    a.gdp_out         = cut(full_.gdp_out, 2);
    a.gdp_normed      = cut(full_.gdp_normed, 1);
    a.attention_query = cut(full_.attention_query, 2);
    a.attention_kv    = cut(full_.attention_kv, 1);
    a.attention_out   = cut(full_.attention_out, 1);
    a.index_normed    = cut(full_.index_normed, 1);
    a.index_query     = cut(full_.index_query, 2);
    a.index_key       = cut(full_.index_key, 1);
    a.selected_ids    = cut(full_.selected_ids, 1);
    a.selected_count  = cut(full_.selected_count, 0);
    a.dense_hidden    = cut(full_.dense_hidden, 1);
    a.router_logits   = cut(full_.router_logits, 1);
    a.expert_ids      = wide(full_.expert_ids, 1);
    a.route_weights   = wide(full_.route_weights, 1);
    a.latent          = wide(full_.latent, 1);
    a.latent_mixed    = cut(full_.latent_mixed, 1);
    a.latent_normed   = cut(full_.latent_normed, 1);
    return a;
}

Tensor Forward::ingress_field(std::size_t offset, DType dtype,
                              std::initializer_list<std::int32_t> shape) const {
    return Tensor(static_cast<std::byte*>(ingress_device_.data) + offset, dtype, shape);
}

Tensor Forward::egress_field(std::size_t offset, DType dtype,
                             std::initializer_list<std::int32_t> shape) const {
    return Tensor(static_cast<std::byte*>(egress_device_.data) + offset, dtype, shape);
}

Forward::Ingress& Forward::ingress() noexcept { return *static_cast<Ingress*>(ingress_.data()); }

void Forward::wait_staging(ExpertTraffic traffic) const {
    ExpertStallWatch::Wait wait(helpers_ != nullptr ? helpers_->stall_watch(traffic) : nullptr,
                                ExpertStallPhase::ForwardStaging);
    CUDA_CHECK(cudaEventSynchronize(uploaded_.get()));
    wait.completed();
}

void Forward::synchronize_compute(ExpertTraffic traffic) const {
    ExpertStallWatch::Wait wait(helpers_ != nullptr ? helpers_->stall_watch(traffic) : nullptr,
                                ExpertStallPhase::CudaComputeJoin);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    wait.completed();
}

void Forward::upload(std::int32_t tokens) {
    copy_by_kernel(ingress_device_.data, ingress_.data(), sizeof(Ingress), stream_);
    if (tokens > 0) {
        copy_by_kernel(full_.token_ids.data, tokens_.data(),
                       sizeof(std::int32_t) * static_cast<std::size_t>(tokens), stream_);
    }
    CUDA_CHECK(cudaEventRecord(uploaded_.get(), stream_));
}

void Forward::check_tokens(std::span<const std::int32_t> tokens) {
    for (const std::int32_t token : tokens) {
        if (token < 0 || token >= kVocabRows) {
            throw std::invalid_argument("mistral5 forward: token id " + std::to_string(token) +
                                        " outside the vocabulary");
        }
    }
}

void Forward::project(const Tensor& x, const Weight& w, Tensor& out, Queue queue) {
    // Without a side workspace no side projection takes transient storage, so Linear allocates
    // nothing from the main workspace it is handed.
    WorkspaceArena& workspace =
        queue != Queue::Main && side_workspace_ ? *side_workspace_ : workspace_;
    ops::linear(x, w, out, ops::LinearPolicy::AllowA8, workspace, stream(queue));
}

void Forward::fork_side() {
    CUDA_CHECK(cudaEventRecord(forked_.get(), stream_));
    CUDA_CHECK(cudaStreamWaitEvent(side_stream_.get(), forked_.get(), 0));
}

void Forward::record_side(const CudaEvent& done) {
    CUDA_CHECK(cudaEventRecord(done.get(), side_stream_.get()));
}

void Forward::wait_side(const CudaEvent& done) {
    CUDA_CHECK(cudaStreamWaitEvent(stream_, done.get(), 0));
}

void Forward::gdp_inputs(const GdpWeights& w, const Tensor& x, Tensor& projection, Tensor& qkv,
                         Tensor& decay, Tensor& beta) {
    fork_side();
    project(x, w.gate_decay_beta, projection, Queue::Side);
    ops::gdp_gating(projection, w.a_log, w.dt_bias, decay, beta, side_stream_.get());
    record_side(gated_);
    project(x, w.query_key_value, qkv, Queue::Main);
    wait_side(gated_);
}

void Forward::gdp_advance(const GdpWeights& w, std::int32_t gdp_index, std::int32_t lane,
                          Activations& a, cudaStream_t recurrence) {
    const std::int32_t width = a.gdp_qkv.ne[1];
    Tensor conv              = state_.gdp_convolution(gdp_index, lane);
    ops::causal_conv1d_silu_split(a.gdp_qkv, w.convolution, conv, a.gdp_query, a.gdp_key,
                                  a.gdp_value, stream_);
    if (recurrence != stream_) {
        CUDA_CHECK(cudaEventRecord(piece_ready_.get(), stream_));
        CUDA_CHECK(cudaStreamWaitEvent(recurrence, piece_ready_.get(), 0));
    }
    const Tensor query(a.gdp_query.data, DType::BF16, {kGdpKeyDim, kGdpHeads, width});
    const Tensor key(a.gdp_key.data, DType::BF16, {kGdpKeyDim, kGdpUpdates, kGdpHeads, width});
    const Tensor value(a.gdp_value.data, DType::BF16,
                       {kGdpValueDim, kGdpUpdates, kGdpHeads, width});
    Tensor recurrent = state_.gdp_recurrent(gdp_index, lane);
    ops::gated_delta_product(query, key, value, a.gdp_decay, a.gdp_beta, recurrent, a.gdp_out,
                             recurrence);
}

void Forward::gdp_pieces(const GdpWeights& w, std::int32_t gdp_index, std::int32_t lane,
                         Activations& a) {
    const std::int32_t columns = a.x_mix.ne[1];
    const std::int32_t pieces  = columns / kGdpPieceTokens;
    for (std::int32_t p = 0; p < pieces; ++p) {
        const std::int32_t first = p * kGdpPieceTokens;
        // The last piece takes the remainder, so none is narrower than kGdpPieceTokens.
        const std::int32_t count = p + 1 < pieces ? kGdpPieceTokens : columns - first;
        Activations piece;
        piece.gdp_projection = a.gdp_projection.slice(1, first, count);
        piece.gdp_qkv        = a.gdp_qkv.slice(1, first, count);
        piece.gdp_query      = a.gdp_query.slice(1, first, count);
        piece.gdp_key        = a.gdp_key.slice(1, first, count);
        piece.gdp_value      = a.gdp_value.slice(1, first, count);
        piece.gdp_decay      = a.gdp_decay.slice(1, first, count);
        piece.gdp_beta       = a.gdp_beta.slice(2, first, count);
        piece.gdp_out        = a.gdp_out.slice(2, first, count);
        gdp_inputs(w, a.x_mix.slice(1, first, count), piece.gdp_projection, piece.gdp_qkv,
                   piece.gdp_decay, piece.gdp_beta);
        gdp_advance(w, gdp_index, lane, piece, recurrence_stream_.value().get());
    }
    CUDA_CHECK(cudaEventRecord(recurred_.get(), recurrence_stream_.value().get()));
    CUDA_CHECK(cudaStreamWaitEvent(stream_, recurred_.get(), 0));
}

void Forward::gdp_mixer(const GdpWeights& w, std::int32_t gdp_index, const Pass& pass,
                        Activations& a) {
    // Before the first use of a slot or a record in this call, and before the fork that writes the
    // records' gates on the side stream.
    if (fold_open_) {
        state_.join_fold(stream_);
        fold_open_ = false;
    }
    const std::int32_t width   = pass.width;
    const std::int32_t rows    = pass.rows;
    const std::int32_t columns = pass.columns();
    // A recorded round's convolution input, decays, betas, keys and values land in the round
    // records, where settle_round's fold reads its accepted columns; the query and the output stay
    // in the activations.
    std::optional<State::RoundRecords> records;
    if (pass.gdp == GdpRound::Recorded) { records = state_.round_records(gdp_index, columns); }
    Tensor qkv   = records ? records->input : a.gdp_qkv;
    Tensor decay = records ? records->decay : a.gdp_decay;
    Tensor beta  = records ? records->beta.view({kGdpUpdates, kGdpHeads, columns}) : a.gdp_beta;
    const Tensor key_rows   = records ? records->key : a.gdp_key;
    const Tensor value_rows = records ? records->value : a.gdp_value;
    if (pass.lane >= 0 && columns >= 2 * kGdpPieceTokens) {
        gdp_pieces(w, gdp_index, pass.lane, a);
    } else if (pass.lane >= 0) {
        // One lane advances its slots in place.
        gdp_inputs(w, a.x_mix, a.gdp_projection, qkv, decay, beta);
        gdp_advance(w, gdp_index, pass.lane, a, stream_);
    } else {
        // A round: every row starts from its lane's slot.
        gdp_inputs(w, a.x_mix, a.gdp_projection, qkv, decay, beta);
        const Tensor x(qkv.data, DType::BF16, {Geometry::gdp_conv_channels, width, rows});
        Tensor query(a.gdp_query.data, DType::BF16, {Geometry::gdp_query_rows, width, rows});
        Tensor key(key_rows.data, DType::BF16, {Geometry::gdp_key_rows, width, rows});
        Tensor value(value_rows.data, DType::BF16, {Geometry::gdp_value_rows, width, rows});
        const Tensor query_heads(a.gdp_query.data, DType::BF16,
                                 {kGdpKeyDim, kGdpHeads, width, rows});
        const Tensor key_heads(key_rows.data, DType::BF16,
                               {kGdpKeyDim, kGdpUpdates, kGdpHeads, columns});
        const Tensor value_heads(value_rows.data, DType::BF16,
                                 {kGdpValueDim, kGdpUpdates, kGdpHeads, columns});
        const Tensor decay_heads(decay.data, DType::FP32, {kGdpHeads, width, rows});
        const Tensor beta_heads(beta.data, DType::FP32, {kGdpUpdates, kGdpHeads, columns});
        Tensor out(a.gdp_out.data, DType::BF16, {kGdpValueDim, kGdpHeads, width, rows});
        Tensor conv_pool      = state_.gdp_convolution_pool(gdp_index);
        Tensor recurrent_pool = state_.gdp_recurrent_pool(gdp_index);
        if (records) {
            // Verification publishes nothing: settle_round folds the accepted columns.
            ops::causal_conv1d_silu_batch_split(x, w.convolution, conv_pool, pass.valid_columns,
                                                pass.lanes, query, key, value, stream_);
            ops::gated_delta_product_batch(query_heads, key_heads, value_heads, decay_heads,
                                           beta_heads, recurrent_pool, pass.lanes, out, stream_);
        } else {
            // A decode round: every row advances its lane's slot in place.
            ops::causal_conv1d_silu_snapshot_split(x, w.convolution, conv_pool, pass.valid_columns,
                                                   pass.lanes, pass.lanes, query, key, value,
                                                   stream_);
            ops::gated_delta_product_snapshot(query_heads, key_heads, value_heads, decay_heads,
                                              beta_heads, recurrent_pool, pass.lanes, pass.lanes,
                                              out, stream_);
        }
    }
    ops::gdp_gated_norm(a.gdp_out, a.gdp_projection, w.output_norm, a.gdp_normed, stream_);
    project(a.gdp_normed, w.output, a.mixer_update, Queue::Main);
}

void Forward::attention_append(const AttentionWeights& w, ops::DsaPagedState& state,
                               const Pass& pass, Activations& a) {
    const IndexerWeights& indexer = w.indexer;
    project(a.x_mix, w.key_value, a.attention_kv, Queue::Main);
    // key_weights holds the indexer key rows, then the head-weight rows dsa_index_select applies.
    const Tensor key_rows(indexer.key_weights.data, DType::BF16, {kH, Geometry::indexer_key_dim});
    ops::bf16_projection(a.x_mix, key_rows, a.index_key, stream_);
    // The DSA Ops take W columns of B rows.
    const std::int32_t width = pass.width;
    const std::int32_t rows  = pass.rows;
    ops::dsa_state_append(
        Tensor(a.attention_kv.data, DType::BF16, {Geometry::attention_kv_rows, width, rows}),
        Tensor(a.index_key.data, DType::BF16, {ops::kDsaIndexHeadDim, width, rows}),
        indexer.key_norm, indexer.key_norm_bias, pass.slots, pass.lanes, state, stream_);
}

void Forward::attention_query(const AttentionWeights& w, const Pass& pass, Activations& a) {
    const IndexerWeights& indexer = w.indexer;
    const std::int32_t t          = pass.columns();
    fork_side();
    Tensor query(a.attention_query.data, DType::BF16, {Geometry::attention_query_rows, t});
    project(a.x_mix, w.query, query, Queue::Side);
    // Selection reads the indexer query only once some prefix exceeds the top-k.
    if (pass.max_visible > Geometry::index_topk) {
        ops::layer_norm(a.x_mix, indexer.query_norm, indexer.query_norm_bias, kIndexNormEps,
                        a.index_normed, side_stream_.get());
        Tensor index_query(a.index_query.data, DType::BF16, {Geometry::indexer_query_rows, t});
        project(a.index_normed, indexer.query, index_query, Queue::Side);
    }
    record_side(queried_);
}

void Forward::attention_read(const AttentionWeights& w, const ops::DsaPagedState& state,
                             const Pass& pass, Activations& a) {
    const IndexerWeights& indexer = w.indexer;
    const std::int32_t width      = pass.width;
    const std::int32_t rows       = pass.rows;
    const Tensor head_rows(static_cast<std::uint16_t*>(indexer.key_weights.data) +
                               static_cast<std::size_t>(Geometry::indexer_key_dim) * kH,
                           DType::BF16, {kH, ops::kDsaIndexHeads});
    wait_side(queried_);
    Tensor selected_ids(a.selected_ids.data, DType::I32, {Geometry::index_topk, width, rows});
    Tensor selected_count(a.selected_count.data, DType::I32, {width, rows});
    {
        const WorkspaceArena::Scope scope = workspace_.scope();
        ops::dsa_index_select(Tensor(a.index_query.data, DType::BF16,
                                     {ops::kDsaIndexHeadDim, ops::kDsaIndexHeads, width, rows}),
                              Tensor(a.x_mix.data, DType::BF16, {kH, width, rows}), head_rows,
                              state, pass.slots, pass.lanes, pass.max_visible, selected_ids,
                              selected_count, workspace_, stream_);
    }
    Tensor heads(a.attention_out.data, DType::BF16,
                 {ops::kDsaHeadDim, ops::kDsaQueryHeads, width, rows});
    {
        const WorkspaceArena::Scope scope = workspace_.scope();
        ops::dsa_selected_attention(Tensor(a.attention_query.data, DType::BF16,
                                           {ops::kDsaHeadDim, ops::kDsaQueryHeads, width, rows}),
                                    selected_ids, selected_count, pass.lanes, state, heads,
                                    workspace_, stream_);
    }
    project(a.attention_out, w.output, a.mixer_update, Queue::Main);
}

void Forward::relu_ffn(const ReluFfnWeights& w, const Tensor& x, Tensor& hidden, Tensor& update,
                       Queue queue) {
    Tensor h(hidden.data, DType::BF16, {w.up.n, x.ne[1]});
    project(x, w.up, h, queue);
    ops::clamped_relu2(h, stream(queue));
    project(h, w.down, update, queue);
}

void Forward::route(const MoeWeights& w, Activations& a) {
    cudaStream_t side = side_stream_.get();
    record_side(shortcut_read_);
    CUDA_CHECK(cudaStreamWaitEvent(latent_stream_.get(), shortcut_read_.get(), 0));
    project(a.x_shortcut, w.latent_down, a.latent, Queue::Latent);
    CUDA_CHECK(cudaEventRecord(latent_ready_.get(), latent_stream_.get()));
    ops::bf16_projection(a.x_shortcut, w.router, a.router_logits, side);
    Tensor no_shared_scale;
    ops::moe_route(a.router_logits, w.router_bias, a.expert_ids, a.route_weights, no_shared_scale,
                   Tensor(), 1, side);
    // Before the next sub-chunk's shortcut read replaces x_shortcut, and before the latent's
    // consumers and every later user of side_workspace_.
    CUDA_CHECK(cudaStreamWaitEvent(side, latent_ready_.get(), 0));
}

void Forward::bind_published_table(PublishedExpertTable table) {
    if (helpers_ == nullptr || published_table_) {
        throw std::logic_error("mistral5 forward: published table requires a new helper round");
    }
    published_table_   = table;
    draft_route_steps_ = 0;
}

std::size_t Forward::draft_id_base() const noexcept {
    return host_expert_ids_.size() / (sizeof(std::int32_t) * kMoe.top_k) -
           std::size_t{kMaxDrafts} * kMaxLanes;
}

std::span<const std::int32_t> Forward::draft_route_ids() const noexcept {
    if (draft_route_steps_ == 0) { return {}; }
    const auto top_k = static_cast<std::size_t>(kMoe.top_k);
    return {static_cast<const std::int32_t*>(host_expert_ids_.data()) + top_k * draft_id_base(),
            top_k * static_cast<std::size_t>(round_rows_) *
                static_cast<std::size_t>(draft_route_steps_)};
}

void Forward::copy_ids(const Activations& a, std::size_t first_id_column, ExpertTraffic traffic) {
    cudaStream_t side          = side_stream_.get();
    const std::size_t id_bytes = a.expert_ids.bytes();
    // A kernel writes the ids into the mapped host buffer: a device-to-host DMA would queue behind
    // the residency's record evictions on the same copy engine.
    copy_device_rows_async(static_cast<std::int32_t*>(host_expert_ids_.data()) +
                               static_cast<std::size_t>(kMoe.top_k) * first_id_column,
                           id_bytes, a.expert_ids.data, id_bytes, id_bytes, 1, side);
    // Main's wait on routed_ already covers visibility at the joined round boundary.
    if (!published_table_ || traffic == ExpertTraffic::Prefill) {
        CUDA_CHECK(cudaEventRecord(ids_ready_.get(), side));
    }
}

std::size_t Forward::id_column(std::int32_t layer, std::int32_t columns,
                               ExpertTraffic traffic) const noexcept {
    const bool kept =
        helpers_ != nullptr && traffic == ExpertTraffic::Decode && layer < Geometry::moe_blocks;
    return kept ? static_cast<std::size_t>(layer) * static_cast<std::size_t>(columns) : 0;
}

mistral5::RoundUse Forward::round_use() const {
    if (helpers_ == nullptr || round_columns_ == 0) {
        throw std::logic_error("mistral5 forward: no round with helpers to count");
    }
    return {.columns    = round_columns_,
            .expert_ids = {static_cast<const std::int32_t*>(host_expert_ids_.data()),
                           static_cast<std::size_t>(kMoe.top_k) * Geometry::moe_blocks *
                               static_cast<std::size_t>(round_columns_)},
            .waits_us   = helpers_->round_waits_us()};
}

std::span<const std::uint32_t> Forward::round_helper_elsewhere(std::size_t helper) const {
    const auto& staging = round_masks_.value().staging;
    const std::span words(static_cast<const std::uint32_t*>(staging.data()),
                          staging.size() / sizeof(std::uint32_t));
    return words.subspan((1 + helper) * kExpertMaskTableWords, kExpertMaskTableWords);
}

PreparedExperts Forward::prepare_routed(std::int32_t layer, std::int32_t columns,
                                        ExpertTraffic traffic, RoutedExpertStore& experts) {
    if (published_table_ && traffic == ExpertTraffic::Decode) {
        return published_table_->prepare(layer);
    }
    // The routes are read back on the side stream, which was forked behind all work then queued on
    // the compute stream: the experts of earlier layers, draft steps and other requests' prefill
    // chunks. So those have completed here, as prepare requires; this layer's mixer may still run.
    using Clock        = std::chrono::steady_clock;
    const bool measure = observe_prefill_waits_ && traffic == ExpertTraffic::Prefill;
    const auto started = measure ? Clock::now() : Clock::time_point{};
    mistral5::wait_for_route_ids(ids_ready_.get(),
                                 helpers_ != nullptr ? helpers_->stall_watch(traffic) : nullptr);
    if (measure) {
        prefill_waits_.route_ids_seconds +=
            std::chrono::duration<double>(Clock::now() - started).count();
    }
    const std::span<const std::int32_t> ids(
        static_cast<const std::int32_t*>(host_expert_ids_.data()) +
            static_cast<std::size_t>(kMoe.top_k) * id_column(layer, columns, traffic),
        static_cast<std::size_t>(kMoe.top_k) * static_cast<std::size_t>(columns));
    return experts.prepare(layer, ids, traffic, stream_);
}

ops::MoeExpertBank Forward::expert_bank(const MoeWeights& w,
                                        const PreparedExperts& prepared) const {
    return {
        .expert_table         = prepared.table,
        .matrix_scales        = w.matrix_scales,
        .f3_books             = {},
        .shared_record        = Tensor(),
        .shared_gate          = Weight(),
        .shared_up            = Weight(),
        .shared_down          = Weight(),
        .shared_matrix_scales = Tensor(),
    };
}

void Forward::routed_update(const MoeWeights& w, const PreparedExperts& prepared, Activations& a) {
    {
        const WorkspaceArena::Scope scope = workspace_.scope();
        ops::moe_experts(a.latent, a.expert_ids, a.route_weights, Tensor(),
                         expert_bank(w, prepared), ops::MoeActivationProfile::A16, a.latent_mixed,
                         workspace_, stream_, prepared.deferral_or_null());
    }
    ops::rmsnorm(a.latent_mixed, w.latent_norm, Geometry::norm_eps, false, a.latent_normed,
                 stream_);
    project(a.latent_normed, w.latent_up, a.routed, Queue::Main);
}

void Forward::place_experts(const mistral5::ExpertPlacement& placement) {
    if (helpers_ == nullptr) {
        throw std::logic_error("mistral5 forward: expert homes without a helper");
    }
    for (const mistral5::ExpertHome home : placement.home) {
        if (helper_of(home).value_or(0) >= helpers_->count()) {
            throw std::invalid_argument("mistral5 forward: a record is at home on helper " +
                                        std::to_string(*helper_of(home)) + " of " +
                                        std::to_string(helpers_->count()));
        }
    }
    std::array<std::span<const std::uint32_t>, kMaxExpertHelpers> tables;
    for (std::size_t h = 0; h < helpers_->count(); ++h) {
        home_masks_.at(h) = home_mask(placement, helper_home(h));
        tables.at(h)      = home_masks_.at(h);
    }
    const std::span used = std::span(tables).first(helpers_->count());
    upload_masks(prefill_masks_.value(), used);
    upload_masks(round_masks_.value(), used);
}

void Forward::publish_split_masks(std::span<const std::span<const std::uint32_t>> helper_masks) {
    if (helpers_ == nullptr || helper_masks.size() != helpers_->count()) {
        throw std::invalid_argument("mistral5 forward: one split mask per helper");
    }
    for (std::size_t h = 0; h < helper_masks.size(); ++h) {
        const std::span<const std::uint32_t> homes = home_masks_.at(h);
        if (helper_masks[h].size() != homes.size() ||
            !std::ranges::equal(helper_masks[h], homes, [](std::uint32_t mask, std::uint32_t home) {
                return (mask & ~home) == 0;
            })) {
            throw std::logic_error("mistral5 forward: a split mask names an expert that is not at "
                                   "home on helper " +
                                   std::to_string(h));
        }
    }
    // The splits that read the present tables are behind the join of their round.
    finish_split();
    upload_masks(round_masks_.value(), helper_masks);
}

void Forward::upload_masks(SplitMasks& masks,
                           std::span<const std::span<const std::uint32_t>> helpers) {
    CUDA_CHECK(cudaEventSynchronize(masks.uploaded.get()));
    build_split_masks(helpers, std::span(static_cast<std::uint32_t*>(masks.staging.data()),
                                         masks.staging.size() / sizeof(std::uint32_t)));
    copy_by_kernel(masks.tables.data, masks.staging.data(), masks.tables.bytes(), stream_);
    CUDA_CHECK(cudaEventRecord(masks.uploaded.get(), stream_));
}

Forward::LayerMasks Forward::layer_masks(std::int32_t layer, ExpertTraffic traffic) const {
    const SplitMasks& masks =
        traffic == ExpertTraffic::Prefill ? prefill_masks_.value() : round_masks_.value();
    const auto row = [&](std::size_t table) {
        const std::size_t words = table * kExpertMaskTableWords +
                                  static_cast<std::size_t>(layer) * ops::kMoeExpertMaskWords;
        return Tensor(static_cast<std::uint32_t*>(masks.tables.data) + words, DType::I32,
                      {ops::kMoeExpertMaskWords});
    };
    LayerMasks rows{.local = row(0), .elsewhere = {}};
    for (std::size_t h = 0; h < helpers_->count(); ++h) { rows.elsewhere.at(h) = row(1 + h); }
    return rows;
}

void Forward::begin_split(std::span<const SubChunk> subs) {
    if (helpers_ == nullptr) { return; }
    // A decode round whose rows were never sampled is still open.
    finish_split();
    const SubChunk& last = subs.back();
    if (last.pass.traffic == ExpertTraffic::Prefill) {
        helpers_->begin_prefill(static_cast<std::uint32_t>(subs.size()), stream_,
                                link_stream_.value().get(), answer_stream_.value().get());
    } else {
        helpers_->begin_round(static_cast<std::uint32_t>(last.pass.columns()), stream_,
                              side_stream_.get());
        round_columns_ = last.pass.columns();
    }
    split_open_ = last.pass.traffic;
}

void Forward::route_split(std::int32_t layer, std::int32_t sub, ExpertTraffic traffic,
                          const Activations& a) {
    if (helpers_ == nullptr) { return; }
    const LayerMasks masks = layer_masks(layer, traffic);
    const std::span elsewhere(masks.elsewhere.data(), helpers_->count());
    const auto trunk_layer = static_cast<std::uint32_t>(layer);
    cudaStream_t side      = side_stream_.get();
    if (traffic == ExpertTraffic::Decode) {
        helpers_->send(trunk_layer, a.latent, a.expert_ids, a.route_weights, elsewhere, side);
        return;
    }
    const auto sub_chunk = static_cast<std::uint32_t>(sub);
    const auto s         = static_cast<std::size_t>(sub);
    cudaStream_t link    = link_stream_.value().get();
    helpers_->select_prefill(sub_chunk, a.expert_ids, a.route_weights, elsewhere, side);
    record_side(selected_.at(s).value());
    CUDA_CHECK(cudaStreamWaitEvent(link, selected_.at(s).value().get(), 0));
    helpers_->send_prefill(trunk_layer, sub_chunk, a.latent, link);
    CUDA_CHECK(cudaEventRecord(published_.at(s).value().get(), link));
}

void Forward::request_answer(std::int32_t layer, std::size_t sub, std::int32_t tokens) {
    const std::size_t buffer = sub % answers_.size();
    cudaStream_t queue       = answer_stream_.value().get();
    CUDA_CHECK(cudaStreamWaitEvent(queue, published_.at(sub).value().get(), 0));
    CUDA_CHECK(cudaStreamWaitEvent(queue, joined_.at(buffer).value().get(), 0));
    answers_.at(buffer) = helpers_->receive_prefill(static_cast<std::uint32_t>(layer),
                                                    static_cast<std::uint32_t>(sub),
                                                    static_cast<std::uint32_t>(tokens), queue);
    CUDA_CHECK(cudaEventRecord(answered_.at(sub).value().get(), queue));
}

void Forward::split_update(std::int32_t layer, std::int32_t sub, ExpertTraffic traffic,
                           const MoeWeights& w, const PreparedExperts& prepared, Activations& a) {
    const std::int32_t t = a.latent.ne[1];
    Tensor partial       = local_partial_.slice(1, 0, t);
    {
        const WorkspaceArena::Scope scope = workspace_.scope();
        ops::moe_experts_local_partial(a.latent, a.expert_ids, a.route_weights, Tensor(),
                                       expert_bank(w, prepared), ops::MoeActivationProfile::A16,
                                       layer_masks(layer, traffic).local, partial, workspace_,
                                       stream_, prepared.deferral_or_null());
    }
    // The local experts are queued first: the wait for the answer blocks the stream.
    const auto s             = static_cast<std::size_t>(sub);
    const std::size_t buffer = s % answers_.size();
    std::span<const ops::MoeHelperPartial> partials;
    if (traffic == ExpertTraffic::Decode) {
        // The block's wait for routed_ covered the send.
        partials = helpers_->receive(static_cast<std::uint32_t>(layer),
                                     static_cast<std::uint32_t>(t), stream_);
    } else {
        CUDA_CHECK(cudaStreamWaitEvent(stream_, answered_.at(s).value().get(), 0));
        partials = answers_.at(buffer);
    }
    Tensor nonfinite(nonfinite_.value().data(), DType::I32, {ops::kMoeJoinMaxHelpers});
    ops::moe_expert_join(partial, partials, w.latent_norm, Geometry::norm_eps, a.latent_normed,
                         nonfinite, stream_);
    if (traffic == ExpertTraffic::Prefill) {
        CUDA_CHECK(cudaEventRecord(joined_.at(buffer).value().get(), stream_));
    }
    project(a.latent_normed, w.latent_up, a.routed, Queue::Main);
}

void Forward::abandon_split() noexcept {
    if (split_open_) { helpers_->abandon(*split_open_); }
}

void Forward::finish_split() {
    if (!split_open_) { return; }
    using Clock        = std::chrono::steady_clock;
    const auto traffic = *std::exchange(split_open_, std::nullopt);
    const bool measure = observe_prefill_waits_ && traffic == ExpertTraffic::Prefill;
    const auto started = measure ? Clock::now() : Clock::time_point{};
    helpers_->finish(traffic);
    if (measure) {
        prefill_waits_.helper_join_seconds +=
            std::chrono::duration<double>(Clock::now() - started).count();
    }
    // Damaged expert memory would otherwise show only as wrong text. The join of the round above
    // covers every write of these words.
    const auto* const nonfinite = static_cast<const std::int32_t*>(nonfinite_.value().data());
    for (std::size_t h = 0; h < helpers_->count(); ++h) {
        if (nonfinite[h] != 0) {
            throw std::runtime_error("mistral5 forward: expert helper " + std::to_string(h) +
                                     " returned an infinite or NaN partial sum; its memory or its "
                                     "computation is damaged");
        }
    }
}

void Forward::mtp_stem(const Tensor& hidden, const Pass& pass, Activations& a) {
    const MtpWeights& w  = model_.mtp;
    const std::int32_t t = pass.columns();
    // norm_h reads the hidden input first: the draft steps feed their output back through it.
    ops::rmsnorm(hidden, w.hidden_norm, Geometry::norm_eps, false, a.ffn_update, stream_);
    ops::rmsnorm(a.embedded, w.embedding_norm, Geometry::norm_eps, false, a.mixer_update, stream_);
    // The projection reads [norm_e(e) ; norm_h(h)] per column: two pitched copies interleave the
    // halves into the dense FFN hidden buffer, free outside an FFN.
    const std::size_t half = static_cast<std::size_t>(kH) * sizeof(std::uint16_t);
    Tensor joined(a.dense_hidden.data, DType::BF16, {2 * kH, t});
    auto* rows = static_cast<std::byte*>(joined.data);
    copy_device_rows_async(rows, 2 * half, a.mixer_update.data, half, half,
                           static_cast<std::size_t>(t), stream_);
    copy_device_rows_async(rows + half, 2 * half, a.ffn_update.data, half, half,
                           static_cast<std::size_t>(t), stream_);
    // x0 lives in the stream buffer, unused outside the trunk's blocks.
    Tensor x0(a.streams.data, DType::BF16, {kH, t});
    project(joined, w.projection, x0, Queue::Main);
    ops::rmsnorm(x0, w.attention_norm, Geometry::norm_eps, false, a.x_mix, stream_);
    attention_append(w.attention, state_.mtp_dsa(), pass, a);
}

void Forward::mtp_finish(const Pass& pass, Activations& a, RoutedExpertStore& experts,
                         Tensor& out) {
    const MtpWeights& w  = model_.mtp;
    const std::int32_t t = pass.columns();
    const Tensor x0(a.streams.data, DType::BF16, {kH, t});
    // The routed experts read the pre-attention residual x0 (the shortcut, spec Section 6), so
    // the routing runs on the side stream beside the attention. Nothing writes x0 before the
    // routed update waits for it.
    fork_side();
    ops::rmsnorm(x0, w.shortcut_norm, Geometry::norm_eps, false, a.x_shortcut, side_stream_.get());
    route(w.moe, a);
    const auto first_id_column =
        published_table_ ? draft_id_base() + static_cast<std::size_t>(draft_route_steps_) *
                                                 static_cast<std::size_t>(t)
                         : 0;
    copy_ids(a, first_id_column, ExpertTraffic::Decode);
    if (published_table_) { ++draft_route_steps_; }
    record_side(routed_);
    attention_query(w.attention, pass, a);
    attention_read(w.attention, state_.mtp_dsa(), pass, a);
    Tensor r1(static_cast<std::uint16_t*>(a.streams.data) + static_cast<std::size_t>(kH) * t,
              DType::BF16, {kH, t});
    constexpr std::size_t kColumnBytes = std::size_t{kH} * sizeof(std::uint16_t);
    copy_device_rows_async(r1.data, kColumnBytes, x0.data, kColumnBytes, kColumnBytes,
                           static_cast<std::size_t>(t), stream_);
    ops::residual_add(a.mixer_update, r1, stream_);
    ops::rmsnorm(r1, w.ffn_norm, Geometry::norm_eps, false, a.x_ffn, stream_);
    fork_side();
    relu_ffn(w.moe.shared, a.x_ffn, a.dense_hidden, a.ffn_update, Queue::Side);
    record_side(shared_done_);
    const PreparedExperts prepared =
        prepare_routed(Geometry::mtp_routed_layer, t, ExpertTraffic::Decode, experts);
    wait_side(routed_);
    routed_update(w.moe, prepared, a);
    ops::residual_add(a.routed, r1, stream_);
    wait_side(shared_done_);
    ops::residual_add(a.ffn_update, r1, stream_);
    ops::rmsnorm(r1, w.output_norm, Geometry::norm_eps, false, out, stream_);
}

void Forward::run_blocks(std::span<SubChunk> subs, RoutedExpertStore& experts) {
    const SubChunk& last        = subs.back();
    const std::int32_t columns  = last.first + last.pass.columns();
    const ExpertTraffic traffic = subs.front().pass.traffic;
    for (SubChunk& sub : subs) {
        sub.embedded = subs.size() == 1 ? sub.a.embedded : sub.a.hidden;
        ops::embedding(sub.a.token_ids, model_.embedding, sub.embedded, stream_);
        ops::wide_residual_broadcast(sub.embedded, sub.a.streams, stream_);
    }
    std::int32_t gdp_index       = 0;
    std::int32_t attention_index = 0;
    std::int32_t moe_index       = 0;
    // The sub-chunks share the readers' output buffers, so only a pass of one sub-chunk can form
    // the next reads together with a write of the streams.
    const bool joint_reads = subs.size() == 1;
    const auto write       = [&](SubChunk& sub, const Tensor& update, const Tensor& second_update,
                                 const WideWriteWeights& weights,
                                 std::span<const ops::WideResidualReader> readers) {
        if (joint_reads && !readers.empty()) {
            ops::wide_residual_write_read(sub.a.streams, update, second_update,
                                          weights.write_logits, weights.retention_logits,
                                          sub.a.streams, readers, stream_);
        } else {
            ops::wide_residual_write(sub.a.streams, update, second_update, weights.write_logits,
                                     weights.retention_logits, sub.a.streams, stream_);
        }
    };
    for (std::int32_t block = 0; block < Geometry::blocks; ++block) {
        const BlockWeights& w = model_.blocks.at(static_cast<std::size_t>(block));
        const FfnKind ffn     = Geometry::ffn(block);
        // The write that ends the previous block has formed this block's first reads, and this
        // block's last write forms the next one's: the mixer's and, where there is a router, its.
        const bool block_read = joint_reads && block > 0;
        const auto next_reads = [&](const SubChunk& sub) {
            NextReads next;
            if (block + 1 == Geometry::blocks) { return next; }
            const BlockWeights& after = model_.blocks.at(static_cast<std::size_t>(block) + 1);
            next.add(after.mixer_read, sub.a.x_mix);
            if (Geometry::ffn(block + 1) == FfnKind::Moe) {
                next.add(after.moe.shortcut_read, sub.a.x_shortcut);
            }
            return next;
        };
        // The router reads the block-start streams (the shortcut), so every sub-chunk's routing
        // runs on the side stream beside the mixers, and the host prepares the residency while
        // they run. The mixers' first stream write waits for it: shortcut reads made here read the
        // streams that the write updates in place.
        bool routing = ffn == FfnKind::Moe;
        if (routing) {
            // Main has consumed the preceding layer's compact maps and sums in its join.
            // Even a concurrent receive copies both panels on Main before that join, so this
            // fork, not the host's route-ID wait, permits the next partition to reuse them.
            fork_side();
            for (SubChunk& sub : subs) {
                if (!block_read) {
                    ops::wide_residual_read(sub.a.streams, w.moe.shortcut_read.logits,
                                            w.moe.shortcut_read.norm, sub.a.x_shortcut,
                                            side_stream_.get());
                }
                route(w.moe, sub.a);
                route_split(moe_index, static_cast<std::int32_t>(&sub - subs.data()), traffic,
                            sub.a);
                copy_ids(sub.a,
                         id_column(moe_index, columns, traffic) +
                             static_cast<std::size_t>(sub.first),
                         traffic);
            }
            record_side(routed_);
        }
        // A sub-chunk's mixer reads the state its predecessors appended in this block.
        const bool attention          = Geometry::is_attention(block);
        ops::DsaPagedState* const dsa = attention ? &state_.dsa(attention_index++) : nullptr;
        const std::int32_t gdp        = attention ? -1 : gdp_index++;
        for (SubChunk& sub : subs) {
            if (!block_read) {
                ops::wide_residual_read(sub.a.streams, w.mixer_read.logits, w.mixer_read.norm,
                                        sub.a.x_mix, stream_);
            }
            if (attention) {
                attention_query(w.attention, sub.pass, sub.a);
                attention_append(w.attention, *dsa, sub.pass, sub.a);
                attention_read(w.attention, *dsa, sub.pass, sub.a);
            } else {
                gdp_mixer(w.gdp, gdp, sub.pass, sub.a);
            }
            if (routing) {
                wait_side(routed_);
                routing = false;
            }
            NextReads next;
            if (ffn == FfnKind::None) {
                next = next_reads(sub);
            } else {
                next.add(w.ffn_read, sub.a.x_ffn);
            }
            write(sub, sub.a.mixer_update, Tensor(), w.mixer_write, next.readers());
        }
        if (ffn == FfnKind::None) { continue; }
        std::optional<PreparedExperts> prepared;
        for (SubChunk& sub : subs) {
            if (!joint_reads) {
                ops::wide_residual_read(sub.a.streams, w.ffn_read.logits, w.ffn_read.norm,
                                        sub.a.x_ffn, stream_);
            }
            if (ffn == FfnKind::Dense) {
                relu_ffn(w.dense, sub.a.x_ffn, sub.a.dense_hidden, sub.a.ffn_update, Queue::Main);
                write(sub, sub.a.ffn_update, Tensor(), w.ffn_write, next_reads(sub).readers());
                continue;
            }
            // The shared expert runs on the side stream beside the routed experts.
            fork_side();
            relu_ffn(w.moe.shared, sub.a.x_ffn, sub.a.dense_hidden, sub.a.ffn_update, Queue::Side);
            record_side(shared_done_);
            const bool answers_apart = helpers_ != nullptr && traffic == ExpertTraffic::Prefill;
            // One table over the whole pass's routes, prepared once the first shared expert is
            // enqueued, serves every sub-chunk.
            if (!prepared) {
                prepared = prepare_routed(moe_index, columns, traffic, experts);
                // After the table: its demand copies share the copy engine with the answers, and
                // the first local experts wait for them.
                for (std::size_t s = 0;
                     answers_apart && s < std::min(subs.size(), ExpertHelpers::kPrefillAnswers);
                     ++s) {
                    request_answer(moe_index, s, subs[s].pass.columns());
                }
            }
            if (helpers_ == nullptr) {
                routed_update(w.moe, *prepared, sub.a);
            } else {
                split_update(moe_index, static_cast<std::int32_t>(&sub - subs.data()), traffic,
                             w.moe, *prepared, sub.a);
            }
            // The join freed this sub-chunk's answer buffer for the next one that uses it.
            if (const std::size_t next =
                    static_cast<std::size_t>(&sub - subs.data()) + ExpertHelpers::kPrefillAnswers;
                answers_apart && next < subs.size()) {
                request_answer(moe_index, next, subs[next].pass.columns());
            }
            wait_side(shared_done_);
            write(sub, sub.a.routed, sub.a.ffn_update, w.ffn_write, next_reads(sub).readers());
        }
        if (ffn == FfnKind::Moe) { ++moe_index; }
    }
}

void Forward::final_read(SubChunk& sub, MtpRows rows) {
    if (rows == MtpRows::Write && sub.embedded.data != sub.a.embedded.data) {
        CUDA_CHECK(cudaMemcpyAsync(sub.a.embedded.data, sub.embedded.data, sub.embedded.bytes(),
                                   cudaMemcpyDeviceToDevice, stream_));
    }
    ops::wide_residual_read(sub.a.streams, model_.final_read.logits, model_.final_read.norm,
                            sub.a.hidden, stream_);
}

bool Forward::rescores(std::int32_t columns) const noexcept {
    return mxfp8_head_ != nullptr && columns <= kRescoreMaxColumns;
}

void Forward::round_logits(const Tensor& hidden, Tensor& logits) {
    if (!rescores(hidden.ne[1])) {
        ops::bf16_projection(hidden, model_.head, logits, stream_);
        return;
    }
    ops::linear(hidden, *mxfp8_head_, logits, stream_);
    ops::rescore_logits(hidden, model_.head, kTokenDomain, nullptr, 1, logits, workspace_, stream_);
}

void Forward::rescore_masked(const Tensor& hidden, const ops::SamplingConfig* sampling,
                             std::int32_t width, Tensor& logits) {
    if (!rescores(hidden.ne[1])) { return; }
    ops::rescore_logits(hidden, model_.head, kTokenDomain, sampling, width, logits, workspace_,
                        stream_);
}

void Forward::require_resolved() const {
    if (round_pending_) {
        throw std::logic_error("mistral5 forward: a speculative round awaits settle_round");
    }
}

Tensor Forward::prefill(std::int32_t lane, std::span<const std::int32_t> tokens,
                        RoutedExpertStore& experts, ChunkTail tail) {
    prefill_waits_ = {};
    return prefill_chunk(lane, tokens, experts, tail, MtpRows::Write);
}

Tensor Forward::prefill_chunk(std::int32_t lane, std::span<const std::int32_t> tokens,
                              RoutedExpertStore& experts, ChunkTail tail, MtpRows mtp_rows) {
    require_resolved();
    const auto t = static_cast<std::int64_t>(tokens.size());
    if (t < 1 || t > max_chunk_tokens_) {
        throw std::invalid_argument("mistral5 forward: a prefill chunk of " + std::to_string(t) +
                                    " tokens is outside [1, " + std::to_string(max_chunk_tokens_) +
                                    "]");
    }
    const std::int32_t first = state_.committed(lane);
    if (t > state_.reserved_tokens(lane) - first) {
        throw std::invalid_argument("mistral5 forward: the chunk exceeds the lane's reservation");
    }
    check_tokens(tokens);
    const auto columns_count = static_cast<std::int32_t>(t);
    wait_staging(ExpertTraffic::Prefill);
    std::copy(tokens.begin(), tokens.end(), static_cast<std::int32_t*>(tokens_.data()));
    upload(columns_count);
    Tensor slots = full_.slots.slice(0, 0, columns_count);
    ops::fill_i32_positions(slots, first, stream_);
    std::array<SubChunk, kMaxChunkTokens / kSubChunkTokens> storage;
    std::size_t count = 0;
    for (std::int32_t begin = 0; begin < columns_count; begin += kSubChunkTokens) {
        const std::int32_t width = std::min(kSubChunkTokens, columns_count - begin);
        SubChunk& sub            = storage.at(count++);
        sub.first                = begin;
        sub.a                    = columns(begin, width);
        sub.pass                 = Pass{.width         = width,
                                        .rows          = 1,
                                        .lane          = lane,
                                        .lanes         = state_.lane_id(lane),
                                        .slots         = sub.a.slots,
                                        .max_visible   = first + begin + width,
                                        .gdp           = GdpRound::InPlace,
                                        .valid_columns = {},
                                        .traffic       = ExpertTraffic::Prefill};
    }
    const std::span<SubChunk> subs(storage.data(), count);
    begin_split(subs);
    run_blocks(subs, experts);
    state_.advance(lane, columns_count);
    const Tensor hidden = full_.hidden.slice(1, 0, columns_count);
    if (!mtp_enabled(state_)) { mtp_rows = MtpRows::Skip; }
    if (mtp_rows == MtpRows::Skip) {
        for (SubChunk& sub : subs) { final_read(sub, mtp_rows); }
    } else {
        // History rows at first - 1 .. first + T - 2, a sub-chunk at a time: column j of the
        // chunk pairs token j with the hidden state of the position before it, the lane's pending
        // column for j = 0 (none at first = 0, whose column is padding). The trunk is done, so the
        // chunk-wide slots take the history positions. A sub-chunk's rows precede the next one's
        // final read, which replaces a.embedded; they write no other sub-chunk's streams or hidden
        // columns.
        const Tensor pending           = state_.mtp_hidden(lane);
        const std::size_t column_bytes = pending.bytes();
        auto* const hidden_columns     = static_cast<const std::byte*>(hidden.data);
        for (SubChunk& sub : subs) {
            final_read(sub, mtp_rows);
            Activations& a           = sub.a;
            const std::int32_t width = sub.pass.width;
            const std::int32_t start = first + sub.first;
            auto* const inputs       = static_cast<std::byte*>(a.x_ffn.data);
            if (start > 0) {
                const void* before =
                    sub.first == 0
                        ? pending.data
                        : hidden_columns + column_bytes * static_cast<std::size_t>(sub.first - 1);
                CUDA_CHECK(cudaMemcpyAsync(inputs, before, column_bytes, cudaMemcpyDeviceToDevice,
                                           stream_));
                ops::fill_i32_positions(a.slots, start - 1, stream_);
            } else {
                CUDA_CHECK(cudaMemsetAsync(a.slots.data, 0xff, sizeof(std::int32_t), stream_));
                if (width > 1) {
                    Tensor rest = a.slots.slice(0, 1, width - 1);
                    ops::fill_i32_positions(rest, 0, stream_);
                }
            }
            if (width > 1) {
                CUDA_CHECK(cudaMemcpyAsync(inputs + column_bytes,
                                           hidden_columns +
                                               column_bytes * static_cast<std::size_t>(sub.first),
                                           column_bytes * static_cast<std::size_t>(width - 1),
                                           cudaMemcpyDeviceToDevice, stream_));
            }
            mtp_stem(a.x_ffn, sub.pass, a);
        }
        CUDA_CHECK(cudaMemcpyAsync(pending.data, hidden.slice(1, columns_count - 1, 1).data,
                                   column_bytes, cudaMemcpyDeviceToDevice, stream_));
    }
    if (tail == ChunkTail::Capture) {
        Tensor logits = state_.tail_logits(lane);
        ops::bf16_projection(hidden.slice(1, columns_count - 1, 1), model_.head, logits, stream_);
    }
    finish_split();
    return hidden;
}

void Forward::decode(std::span<const std::int32_t> lanes, std::span<const std::int32_t> tokens,
                     RoutedExpertStore& experts) {
    require_resolved();
    if (mtp_enabled(state_)) {
        throw std::logic_error(
            "mistral5 forward: rounds with the MTP drafter go through speculate");
    }
    const auto rows = static_cast<std::int32_t>(lanes.size());
    if (rows < 1 || rows > state_.lanes() || tokens.size() != lanes.size()) {
        throw std::invalid_argument("mistral5 forward: a decode round needs 1 to " +
                                    std::to_string(state_.lanes()) + " rows with one token each");
    }
    check_tokens(tokens);
    wait_staging(ExpertTraffic::Decode);
    Ingress& in              = ingress();
    std::int32_t max_visible = 0;
    for (std::int32_t row = 0; row < rows; ++row) {
        const std::int32_t lane = lanes[static_cast<std::size_t>(row)];
        if (std::find(lanes.begin(), lanes.begin() + row, lane) != lanes.begin() + row) {
            throw std::invalid_argument("mistral5 forward: a decode round repeats a lane");
        }
        const std::int32_t position = state_.committed(lane);
        if (position >= state_.reserved_tokens(lane)) {
            throw std::invalid_argument("mistral5 forward: a decode row exceeds its reservation");
        }
        in.lanes.at(static_cast<std::size_t>(row)) = lane;
        in.slots.at(static_cast<std::size_t>(row)) = position;
        max_visible                                = std::max(max_visible, position + 1);
    }
    std::copy(tokens.begin(), tokens.end(), static_cast<std::int32_t*>(tokens_.data()));
    upload(rows);
    SubChunk round{
        .pass  = Pass{.width       = 1,
                      .rows        = rows,
                      .lane        = rows == 1 ? lanes.front() : -1,
                      .lanes       = ingress_field(offsetof(Ingress, lanes), DType::I32, {rows}),
                      .slots       = ingress_field(offsetof(Ingress, slots), DType::I32, {1, rows}),
                      .max_visible = max_visible,
                      .gdp         = GdpRound::InPlace,
                      .valid_columns = {},
                      .traffic       = ExpertTraffic::Decode},
        .a     = columns(0, rows),
        .first = 0,
    };
    begin_split(std::span(&round, 1));
    run_blocks(std::span(&round, 1), experts);
    final_read(round, MtpRows::Skip);
    for (const std::int32_t lane : lanes) { state_.advance(lane, 1); }
    Tensor logits = logits_.slice(1, 0, rows);
    ops::bf16_projection(round.a.hidden, model_.head, logits, stream_);
    std::array<DeviceRowCopy, kMaxLanes> tails{};
    for (std::int32_t row = 0; row < rows; ++row) {
        const auto r = static_cast<std::size_t>(row);
        tails.at(r)  = {.destination = state_.tail_logits(lanes[r]).data,
                        .source      = logits.slice(1, row, 1).data};
    }
    copy_device_row_list_async(std::span(tails).first(lanes.size()), kLogitsBytes, stream_);
}

SpeculativeRows Forward::speculate(std::span<const std::int32_t> lanes,
                                   std::span<const std::int32_t> anchors,
                                   std::span<const ops::SamplingConfig> configs, std::int32_t k,
                                   std::span<const std::int32_t> extents,
                                   std::span<const std::int32_t> report,
                                   std::span<const qwen3_6::OutputSession* const> outputs,
                                   RoutedExpertStore& experts) try {
    require_resolved();
    const auto rows = static_cast<std::int32_t>(lanes.size());
    if (!mtp_enabled(state_) || rows < 1 || rows > state_.lanes() || k < 0 || k > kMaxDrafts ||
        anchors.size() != lanes.size() || configs.size() != lanes.size() ||
        extents.size() != lanes.size() || report.size() != lanes.size() ||
        outputs.size() != lanes.size() || k > round_draft_limit(rows)) {
        throw std::invalid_argument("mistral5 forward: a speculative round needs the drafter, 1 "
                                    "to " +
                                    std::to_string(state_.lanes()) + " consistent rows, at most " +
                                    std::to_string(kMaxDrafts) + " drafts and at most " +
                                    std::to_string(kMaxRoundColumns) + " packed columns");
    }
    check_tokens(anchors);
    const std::int32_t width = k + 1;
    // With no RouteIds wait, a blocked submission before the mailbox opens still needs a
    // watch. The wait marks only host work; begin_split takes over after real mailbox opens.
    ExpertStallWatch::Wait draft_submit(
        published_table_ && k > 0 ? helpers_->stall_watch(ExpertTraffic::Decode) : nullptr,
        ExpertStallPhase::CudaDraftSubmit);
    wait_staging(ExpertTraffic::Decode);
    Ingress& in                 = ingress();
    std::int32_t verify_visible = 0;
    std::int32_t draft_visible  = 0;
    for (std::int32_t row = 0; row < rows; ++row) {
        const auto r            = static_cast<std::size_t>(row);
        const std::int32_t lane = lanes[r];
        if (std::find(lanes.begin(), lanes.begin() + row, lane) != lanes.begin() + row) {
            throw std::invalid_argument("mistral5 forward: a speculative round repeats a lane");
        }
        const std::int32_t position = state_.committed(lane);
        const std::int32_t extent   = extents[r];
        if (position < 1 || extent < 0 || extent > k ||
            position + extent >= state_.reserved_tokens(lane)) {
            throw std::invalid_argument("mistral5 forward: a speculative row has no pending MTP "
                                        "row or exceeds its reservation");
        }
        in.lanes.at(r)         = lane;
        in.anchors.at(r)       = anchors[r];
        in.extents.at(r)       = extent;
        in.valid_columns.at(r) = extent + 1;
        in.positions.at(r)     = position;
        in.report.at(r)        = report[r];
        in.sampling.at(r)      = configs[r];
        for (std::int32_t column = 0; column < width; ++column) {
            const std::size_t c =
                r * static_cast<std::size_t>(width) + static_cast<std::size_t>(column);
            // Verification column j appends token j at n + j; history column j writes the MTP row
            // at n - 1 + j, column 0 being the draft phase's seed row when there is one.
            in.verify_slots.at(c) = column <= extent ? position + column : -1;
            in.history_slots.at(c) =
                column > extent || (column == 0 && k > 0) ? -1 : position - 1 + column;
        }
        // Draft step i writes the MTP row at n - 1 + i; steps past the row's extent are padding,
        // but the seed row (step 0) is always written.
        for (std::int32_t step = 0; step < k; ++step) {
            in.draft_slots.at(static_cast<std::size_t>(step) * kMaxLanes + r) =
                step == 0 || step < extent ? position - 1 + step : -1;
        }
        verify_visible = std::max(verify_visible, position + extent + 1);
        draft_visible  = std::max(draft_visible, position + k - 1);
    }
    upload(0);
    const Tensor row_lanes   = ingress_field(offsetof(Ingress, lanes), DType::I32, {rows});
    const Tensor row_anchors = ingress_field(offsetof(Ingress, anchors), DType::I32, {rows});
    const Tensor row_extents = ingress_field(offsetof(Ingress, extents), DType::I32, {rows});
    const ops::SamplingConfig* sampling = reinterpret_cast<const ops::SamplingConfig*>(
        static_cast<const std::byte*>(ingress_device_.data) + offsetof(Ingress, sampling));
    const std::int32_t columns_count = width * rows;

    // Draft phase: step 0 runs the pending row with the anchor (the seed row), step i the previous
    // step's normed output with its draft; each draft is the argmax of the NVFP4 draft head, which
    // reads a quarter of the BF16 head's bytes. Verification scores the drafts with round_logits,
    // so the draft head moves only the acceptance rate. Each step's argmax lands step-major in
    // draft_steps_, where the next step reads its tokens, and one row copy per step scatters it
    // into column `step` of the row-major drafts the verification Ops read.
    Tensor drafts(drafts_.data, DType::I32, {std::max(k, 1), rows});
    auto* const steps = static_cast<std::int32_t*>(draft_steps_.data);
    if (k > 0) {
        Activations d = columns(0, rows);
        Tensor inputs = mtp_in_.slice(1, 0, rows);
        std::array<DeviceRowCopy, kMaxLanes> pending{};
        for (std::int32_t row = 0; row < rows; ++row) {
            const auto r  = static_cast<std::size_t>(row);
            pending.at(r) = {.destination = inputs.slice(1, row, 1).data,
                             .source      = state_.mtp_hidden(lanes[r]).data};
        }
        copy_device_row_list_async(std::span(pending).first(lanes.size()), kHiddenBytes, stream_);
        for (std::int32_t step = 0; step < k; ++step) {
            const Pass pass{
                .width         = 1,
                .rows          = rows,
                .lane          = -1,
                .lanes         = row_lanes,
                .slots         = ingress_field(offsetof(Ingress, draft_slots) +
                                                   sizeof(std::int32_t) *
                                                       static_cast<std::size_t>(step * kMaxLanes),
                                               DType::I32, {1, rows}),
                .max_visible   = draft_visible,
                .gdp           = GdpRound::InPlace,
                .valid_columns = {},
                .traffic       = ExpertTraffic::Decode,
            };
            const Tensor tokens = step == 0
                                      ? row_anchors
                                      : Tensor(steps + static_cast<std::ptrdiff_t>(step - 1) * rows,
                                               DType::I32, {rows});
            ops::embedding(tokens, model_.embedding, d.embedded, stream_);
            mtp_stem(inputs, pass, d);
            mtp_finish(pass, d, experts, inputs);
            Tensor logits = logits_.slice(1, 0, rows);
            ops::linear(inputs, model_.mtp.draft_head, logits, stream_);
            Tensor out(steps + static_cast<std::ptrdiff_t>(step) * rows, DType::I32, {rows});
            ops::argmax(logits, out, kTokenDomain, stream_);
            copy_device_rows_async(static_cast<std::int32_t*>(drafts.data) + step,
                                   sizeof(std::int32_t) * static_cast<std::size_t>(k), out.data,
                                   sizeof(std::int32_t), sizeof(std::int32_t),
                                   static_cast<std::size_t>(rows), stream_);
        }
    }

    // Verification: the anchor and its drafts as `width` columns per row.
    SubChunk round{.pass = {}, .a = columns(0, columns_count), .first = 0};
    Activations& a = round.a;
    Tensor ids     = a.token_ids.view({width, rows});
    if (k > 0) {
        ops::speculative_prepare_verify_ids(row_anchors, drafts, row_extents, ids, stream_);
    } else {
        copy_by_kernel(ids.data, row_anchors.data, row_anchors.bytes(), stream_);
    }
    round.pass = Pass{
        .width         = width,
        .rows          = rows,
        .lane          = -1,
        .lanes         = row_lanes,
        .slots         = ingress_field(offsetof(Ingress, verify_slots), DType::I32, {width, rows}),
        .max_visible   = verify_visible,
        .gdp           = GdpRound::Recorded,
        .valid_columns = ingress_field(offsetof(Ingress, valid_columns), DType::I32, {rows}),
        .traffic       = ExpertTraffic::Decode,
    };
    // The matcher builds each target column's eligibility from its draft prefix while the
    // trunk runs. The drafter itself keeps the unmasked greedy proposal.
    std::optional<qwen3_6::TokenMaskExchange::Submission> masks;
    if (k > 0 && std::any_of(outputs.begin(), outputs.end(),
                             [](const auto* output) { return output != nullptr; })) {
        auto& exchange = token_masks_.value();
        exchange.bind(outputs, configs);
        masks = exchange.enqueue(ids, nullptr, round.pass.valid_columns, stream_,
                                 mask_stream_.value().get());
    }
    begin_split(std::span(&round, 1));
    draft_submit.handoff_to_round();
    run_blocks(std::span(&round, 1), experts);
    final_read(round, MtpRows::Write);
    Tensor logits = logits_.slice(1, 0, columns_count);
    round_logits(a.hidden, logits);

    if (masks) {
        CUDA_CHECK(cudaStreamWaitEvent(stream_, masks->ready, 0));
        sampling = masks->sampling;
    }
    if (masks || std::ranges::any_of(configs, [](const ops::SamplingConfig& config) {
            return config.allowed_token_words != nullptr;
        })) {
        rescore_masked(a.hidden, sampling, width, logits);
    }

    Tensor licensed        = egress_field(offsetof(Egress, tokens), DType::I32, {width, rows});
    Tensor counts          = egress_field(offsetof(Egress, counts), DType::I32, {rows});
    Tensor accepted        = egress_field(offsetof(Egress, accepted), DType::I32, {rows});
    const Tensor positions = ingress_field(offsetof(Ingress, positions), DType::I32, {rows});
    if (k > 0) {
        Tensor targets(targets_.data, DType::I32, {columns_count});
        ops::argmax(logits, targets, kTokenDomain, sampling, width, stream_);
        Tensor lengths(lengths_.data, DType::I32, {rows});
        Tensor next_anchors(next_anchors_.data, DType::I32, {rows});
        copy_by_kernel(lengths.data, positions.data, positions.bytes(), stream_);
        copy_by_kernel(next_anchors.data, row_anchors.data, row_anchors.bytes(), stream_);
        const WorkspaceArena::Scope scope = workspace_.scope();
        ops::speculative_accept_greedy_drafts(
            targets.view({width, rows}), logits.view({kVocabRows, width, rows}), drafts,
            row_extents, lengths, next_anchors, licensed, counts, accepted, kTokenDomain, sampling,
            workspace_, stream_);
    } else {
        Tensor sampled = licensed.view({rows});
        {
            const WorkspaceArena::Scope scope = workspace_.scope();
            ops::sample(logits, sampled, kTokenDomain, sampling, positions,
                        ops::kSamplePurposeDecode, workspace_, stream_);
        }
        const Tensor one = ingress_field(offsetof(Ingress, valid_columns), DType::I32, {rows});
        copy_by_kernel(counts.data, one.data, one.bytes(), stream_);
        CUDA_CHECK(cudaMemsetAsync(accepted.data, 0, accepted.bytes(), stream_));
    }
    // The log probabilities of the unmodified distribution: no temperature, penalty or mask.
    const Tensor enabled = ingress_field(offsetof(Ingress, report), DType::I32, {rows});
    Tensor logprobs      = egress_field(offsetof(Egress, logprobs), DType::FP32, {width, rows});
    Tensor top_ids =
        egress_field(offsetof(Egress, top_ids), DType::I32, {kTopLogprobs, width, rows});
    Tensor top_logprobs =
        egress_field(offsetof(Egress, top_logprobs), DType::FP32, {kTopLogprobs, width, rows});
    ops::token_logprobs(logits.view({kVocabRows, width, rows}), licensed, enabled, &counts, nullptr,
                        kTokenDomain, logprobs, top_ids, top_logprobs, stream_);

    // History rows of the verified columns: column j of row b pairs token j with the hidden state
    // of the column before it, the lane's pending column for j = 0. Rows past the accepted length
    // lie beyond the frontier and are rewritten before they become visible.
    auto* const inputs          = static_cast<std::byte*>(a.x_ffn.data);
    const std::size_t row_pitch = static_cast<std::size_t>(width) * kHiddenBytes;
    std::array<DeviceRowCopy, kMaxLanes> firsts{};
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        firsts.at(row) = {.destination = inputs + row * row_pitch,
                          .source      = state_.mtp_hidden(lanes[row]).data};
    }
    copy_device_row_list_async(std::span(firsts).first(lanes.size()), kHiddenBytes, stream_);
    // No work at width 1.
    copy_device_rows_async(inputs + kHiddenBytes, row_pitch, a.hidden.data, row_pitch,
                           row_pitch - kHiddenBytes, lanes.size(), stream_);
    const Pass history{
        .width         = width,
        .rows          = rows,
        .lane          = -1,
        .lanes         = row_lanes,
        .slots         = ingress_field(offsetof(Ingress, history_slots), DType::I32, {width, rows}),
        .max_visible   = verify_visible,
        .gdp           = GdpRound::InPlace,
        .valid_columns = {},
        .traffic       = ExpertTraffic::Decode,
    };
    // a.embedded still holds the embeddings of the verified columns.
    mtp_stem(a.x_ffn, history, a);

    if (split_open_ == ExpertTraffic::Decode) { helpers_->fetch_round_waits(stream_); }
    copy_by_kernel(egress_.data(), egress_device_.data, sizeof(Egress), stream_);
    finish_split();
    synchronize_compute(ExpertTraffic::Decode);
    auto& out = *static_cast<Egress*>(egress_.data());
    // The device walk before licensing, which the clamp below rewrites in place.
    std::copy_n(out.counts.begin(), rows, raw_counts_.begin());
    std::copy_n(out.accepted.begin(), rows, raw_accepted_.begin());
    std::fill_n(mask_valid_.begin(), rows, std::uint8_t{1});
    std::span<const std::exception_ptr> row_errors;
    if (masks) {
        const auto results = token_masks_.value().results();
        for (std::size_t row = 0; row < results.size(); ++row) {
            const auto safe       = static_cast<std::int32_t>(results[row].safe_columns);
            mask_row_errors_[row] = safe == 0 ? results[row].error : std::exception_ptr{};
            mask_valid_[row]      = results[row].error ? 0 : 1;
            if (results[row].error) {
                out.counts[row]   = std::min(out.counts[row], safe);
                out.accepted[row] = std::min(out.accepted[row], out.counts[row]);
            }
        }
        row_errors = std::span(mask_row_errors_).first(results.size());
    }
    round_pending_ = true;
    round_width_   = width;
    round_rows_    = rows;
    std::copy(lanes.begin(), lanes.end(), round_lanes_.begin());
    const auto count         = static_cast<std::size_t>(rows);
    const auto licensed_size = count * static_cast<std::size_t>(width);
    const auto ranked        = licensed_size * static_cast<std::size_t>(kTopLogprobs);
    return SpeculativeRows{
        .width        = width,
        .tokens       = std::span<const std::int32_t>(out.tokens.data(), licensed_size),
        .counts       = std::span<const std::int32_t>(out.counts.data(), count),
        .accepted     = std::span<const std::int32_t>(out.accepted.data(), count),
        .raw_counts   = std::span<const std::int32_t>(raw_counts_).first(count),
        .raw_accepted = std::span<const std::int32_t>(raw_accepted_).first(count),
        .mask_valid   = std::span<const std::uint8_t>(mask_valid_).first(count),
        .row_errors   = row_errors,
        .logprobs     = std::span<const float>(out.logprobs.data(), licensed_size),
        .top_ids      = std::span<const std::int32_t>(out.top_ids.data(), ranked),
        .top_logprobs = std::span<const float>(out.top_logprobs.data(), ranked),
    };
} catch (...) {

    // A failed enqueue can leave the helpers waiting for packets that will never be submitted.
    const bool abandoned = split_open_.has_value();
    abandon_split();
    if (!mask_stream_) { throw; }

    // The mask callback can still read the request's OutputSession until the stream joins.
    if (!abandoned) {
        // Preserve the original error even if cleanup reports a CUDA error as well.
        static_cast<void>(cudaStreamSynchronize(mask_stream_->get()));
        throw;
    }
    try {
        ExpertStallWatch cleanup_watch([this]() noexcept -> ExpertStallActivity {
            return {.progress = completed_mask_rows_.load(std::memory_order_relaxed)};
        });
        const ExpertStallWatch::Wait wait(&cleanup_watch, ExpertStallPhase::CudaMaskJoin);
        CUDA_CHECK(cudaStreamSynchronize(mask_stream_->get()));
    } catch (const std::exception& error) {
        // Unwinding is unsafe if the watch could not start or the join failed.
        unrecoverable_failure(error.what());
    }
    throw;
}

void Forward::settle_round(std::span<const std::int32_t> counts, RoundFold fold) {
    if (!round_pending_ || counts.size() != static_cast<std::size_t>(round_rows_)) {
        throw std::logic_error("mistral5 forward: the settlement does not match a pending round");
    }
    const auto& packet = *static_cast<const Egress*>(egress_.data());
    for (std::size_t row = 0; row < counts.size(); ++row) {
        if (counts[row] < 0 || counts[row] > packet.counts.at(row)) {
            throw std::invalid_argument("mistral5 forward: a settlement exceeds its packet");
        }
    }
    // Every row with accepted columns folds them into its lane's GDP slots in one call; a row
    // that accepts nothing keeps its slots.
    std::array<ops::GdpFoldRow, kMaxLanes> folds{};
    std::size_t fold_count = 0;
    for (std::int32_t row = 0; row < round_rows_; ++row) {
        const std::int32_t count = counts[static_cast<std::size_t>(row)];
        if (count == 0) { continue; }
        folds.at(fold_count++) = ops::GdpFoldRow{
            .state_slot = round_lanes_.at(static_cast<std::size_t>(row)),
            .record_row = row,
            .columns    = count,
        };
    }
    if (fold_count > 0) {
        cudaStream_t stream = stream_;
        if (fold == RoundFold::Beside) {
            stream = fold_stream_.value().get();
            CUDA_CHECK(cudaEventRecord(fold_ready_.get(), stream_));
            CUDA_CHECK(cudaStreamWaitEvent(stream, fold_ready_.get(), 0));
            fold_open_ = true;
        }
        state_.fold_round(round_width_, std::span(folds).first(fold_count), stream);
    }
    // Each such row's last accepted column becomes its lane's tail logits and pending hidden
    // column.
    std::array<DeviceRowCopy, kMaxLanes> tails{};
    std::array<DeviceRowCopy, kMaxLanes> pending{};
    std::size_t kept = 0;
    for (std::int32_t row = 0; row < round_rows_; ++row) {
        const std::int32_t count = counts[static_cast<std::size_t>(row)];
        if (count == 0) { continue; }
        const std::int32_t lane   = round_lanes_.at(static_cast<std::size_t>(row));
        const std::int32_t column = row * round_width_ + count - 1;
        tails.at(kept)            = {.destination = state_.tail_logits(lane).data,
                                     .source      = logits_.slice(1, column, 1).data};
        pending.at(kept)          = {.destination = state_.mtp_hidden(lane).data,
                                     .source      = full_.hidden.slice(1, column, 1).data};
        ++kept;
        state_.advance(lane, count);
    }
    copy_device_row_list_async(std::span(tails).first(kept), kLogitsBytes, stream_);
    copy_device_row_list_async(std::span(pending).first(kept), kHiddenBytes, stream_);
    round_pending_ = false;
}

SampledRows Forward::sample_uploaded(std::int32_t rows, std::int32_t purpose) {
    const Tensor logits = logits_.slice(1, 0, rows);
    Tensor sampled      = egress_field(offsetof(Egress, tokens), DType::I32, {rows});
    Tensor logprobs     = egress_field(offsetof(Egress, logprobs), DType::FP32, {1, rows});
    Tensor top_ids = egress_field(offsetof(Egress, top_ids), DType::I32, {kTopLogprobs, 1, rows});
    Tensor top_logprobs =
        egress_field(offsetof(Egress, top_logprobs), DType::FP32, {kTopLogprobs, 1, rows});
    const auto* configs = reinterpret_cast<const ops::SamplingConfig*>(
        static_cast<const std::byte*>(ingress_device_.data) + offsetof(Ingress, sampling));
    const Tensor positions = ingress_field(offsetof(Ingress, positions), DType::I32, {rows});
    {
        const WorkspaceArena::Scope scope = workspace_.scope();
        ops::sample(logits, sampled, kTokenDomain, configs, positions, purpose, workspace_,
                    stream_);
    }
    // The log probabilities of the unmodified distribution: no temperature, penalty or mask.
    const Tensor enabled = ingress_field(offsetof(Ingress, report), DType::I32, {rows});
    ops::token_logprobs(logits.view({kVocabRows, 1, rows}), sampled.view({1, rows}), enabled,
                        nullptr, nullptr, kTokenDomain, logprobs, top_ids, top_logprobs, stream_);
    if (split_open_ == ExpertTraffic::Decode) { helpers_->fetch_round_waits(stream_); }
    copy_by_kernel(egress_.data(), egress_device_.data, sizeof(Egress), stream_);
    finish_split();
    synchronize_compute(ExpertTraffic::Decode);
    const auto& out   = *static_cast<const Egress*>(egress_.data());
    const auto count  = static_cast<std::size_t>(rows);
    const auto ranked = count * static_cast<std::size_t>(kTopLogprobs);
    return SampledRows{
        .tokens       = std::span<const std::int32_t>(out.tokens.data(), count),
        .logprobs     = std::span<const float>(out.logprobs.data(), count),
        .top_ids      = std::span<const std::int32_t>(out.top_ids.data(), ranked),
        .top_logprobs = std::span<const float>(out.top_logprobs.data(), ranked),
    };
}

SampledRows Forward::sample(std::span<const ops::SamplingConfig> configs,
                            std::span<const std::int32_t> positions,
                            std::span<const std::int32_t> report, std::int32_t purpose) {
    require_resolved();
    const auto rows = static_cast<std::int32_t>(configs.size());
    if (rows < 1 || rows > state_.lanes() || positions.size() != configs.size() ||
        report.size() != configs.size()) {
        throw std::invalid_argument("mistral5 forward: sampling rows are inconsistent");
    }
    wait_staging(ExpertTraffic::Decode);
    Ingress& in = ingress();
    std::copy(configs.begin(), configs.end(), in.sampling.begin());
    std::copy(positions.begin(), positions.end(), in.positions.begin());
    std::copy(report.begin(), report.end(), in.report.begin());
    upload(0);
    return sample_uploaded(rows, purpose);
}

SampledRows Forward::sample_retained(std::int32_t lane, const ops::SamplingConfig& config,
                                     bool report) {
    const std::int32_t committed = state_.committed(lane);
    if (committed < 1) {
        throw std::invalid_argument("mistral5 forward: an empty lane has no retained logits");
    }
    if (mxfp8_head_ != nullptr) {
        Tensor logits = logits_.slice(1, 0, 1);
        ops::bf16_projection(state_.mtp_hidden(lane), model_.head, logits, stream_);
    } else {
        const Tensor tail = state_.tail_logits(lane);
        CUDA_CHECK(cudaMemcpyAsync(logits_.data, tail.data, tail.bytes(), cudaMemcpyDeviceToDevice,
                                   stream_));
    }
    const std::array position{committed - 1};
    const std::array flag{report ? 1 : 0};
    return sample(std::span(&config, 1), position, flag, ops::kSamplePurposePrefill);
}

std::vector<float> Forward::score(std::int32_t lane, std::span<const std::int32_t> tokens,
                                  RoutedExpertStore& experts) {
    if (tokens.size() < 2) { return {}; }
    if (state_.committed(lane) != 0) {
        throw std::invalid_argument("mistral5 forward: score needs an empty lane");
    }
    std::vector<float> scores(tokens.size() - 1);
    // Every token but the last is appended; column p predicts tokens[p + 1].
    const std::span<const std::int32_t> inputs = tokens.first(tokens.size() - 1);
    for (std::size_t begin = 0; begin < inputs.size();
         begin += static_cast<std::size_t>(max_chunk_tokens_)) {
        const std::size_t count =
            std::min(inputs.size() - begin, static_cast<std::size_t>(max_chunk_tokens_));
        const Tensor hidden = prefill_chunk(lane, inputs.subspan(begin, count), experts,
                                            ChunkTail::Skip, MtpRows::Skip);
        // A pageable source: the copy has read it when the call returns.
        CUDA_CHECK(cudaMemcpyAsync(score_targets_.data, tokens.data() + begin + 1,
                                   count * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
        const auto chunk = static_cast<std::int32_t>(count);
        for (std::int32_t first = 0; first < chunk; first += kScoreColumns) {
            const std::int32_t width = std::min(kScoreColumns, chunk - first);
            Tensor logits            = logits_.slice(1, 0, width);
            ops::bf16_projection(hidden.slice(1, first, width), model_.head, logits, stream_);
            const Tensor targets(static_cast<std::int32_t*>(score_targets_.data) + first,
                                 DType::I32, {width, 1});
            Tensor logprobs(static_cast<float*>(score_logprobs_.data) + first, DType::FP32,
                            {width, 1});
            Tensor top_ids(score_top_ids_.data, DType::I32, {1, width, 1});
            Tensor top_logprobs(score_top_logprobs_.data, DType::FP32, {1, width, 1});
            ops::token_logprobs(logits.view({kVocabRows, width, 1}), targets, row_enabled_, nullptr,
                                nullptr, kTokenDomain, logprobs, top_ids, top_logprobs, stream_);
        }
        CUDA_CHECK(cudaMemcpyAsync(scores.data() + begin, score_logprobs_.data,
                                   count * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        synchronize_compute(ExpertTraffic::Prefill);
    }
    return scores;
}

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
