#include "targets/mistral5/impl/runtime/forward.h"

#include "core/device.h"
#include "core/device_copy.h"
#include "ninfer/ops/bf16_projection.h"
#include "ninfer/ops/causal_conv1d_silu.h"
#include "ninfer/ops/clamped_relu2.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/gated_delta_product.h"
#include "ninfer/ops/gdp_control.h"
#include "ninfer/ops/layer_norm.h"
#include "ninfer/ops/linear.h"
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
#include <cstddef>
#include <stdexcept>
#include <string>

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

static_assert(Geometry::gdp_query_rows == kGdpKeyDim * kGdpHeads &&
              Geometry::gdp_key_rows == kGdpKeyDim * kGdpUpdates * kGdpHeads &&
              Geometry::gdp_value_rows == kGdpValueDim * kGdpUpdates * kGdpHeads);
static_assert(kGdpUpdates == ops::kGdpUpdates && kGdpValueDim == ops::kGdpValueDim);
static_assert(Geometry::dense_intermediate >= Geometry::shared_intermediate);
static_assert(kH == ops::kDsaIndexInputDim);
static_assert(kMaxLanes <= ops::kGdpSnapshotMaxBatch && kMaxLanes <= ops::kGdpFoldMaxRows &&
              kVerifyWidth <= ops::kGdpSnapshotMaxWidth);
static_assert(Geometry::dense_intermediate >= 2 * kH,
              "the MTP stem stages its joined input in the dense FFN's hidden buffer");

bool mtp_enabled(const State& state) noexcept { return state.mtp() == MtpExecution::Enabled; }

std::int32_t checked_chunk_tokens(std::int32_t max_chunk_tokens) {
    if (max_chunk_tokens < 1 || max_chunk_tokens > Forward::kMaxChunkTokens) {
        throw std::invalid_argument("mistral5 forward: the prefill chunk " +
                                    std::to_string(max_chunk_tokens) + " is outside [1, " +
                                    std::to_string(Forward::kMaxChunkTokens) + "]");
    }
    return max_chunk_tokens;
}

// Bytes of a contiguous tensor.
std::size_t tensor_bytes(DType dtype, std::initializer_list<std::int32_t> shape) {
    std::size_t elements = 1;
    for (const std::int32_t extent : shape) { elements *= static_cast<std::size_t>(extent); }
    return elements * dtype_size(dtype);
}

constexpr std::size_t kScratchAlignment = 256;

// Bytes of one K|V row's codes and scales in an ops::DsaRows window.
constexpr std::int32_t kRowCodeBytes  = 2 * ops::kDsaHeadDim;
constexpr std::int32_t kRowScaleBytes = 2 * ops::kDsaKvGroups;

} // namespace

Tensor Forward::allocate(DType dtype, std::initializer_list<std::int32_t> shape) {
    DeviceBuffer& buffer = buffers_.emplace_back(tensor_bytes(dtype, shape));
    persistent_bytes_ += buffer.bytes;
    return Tensor(buffer.p, dtype, shape);
}

// Passes every activation's member, dtype and shape at `columns` token columns to `visit`. The
// chunk-wide activations take t columns, the sub-chunk ones u.
template <class Visit>
void Forward::visit_activations(std::int32_t columns, Visit&& visit) {
    const std::int32_t t = columns;
    const std::int32_t u = std::min(columns, kSubChunkTokens);
    visit(&Activations::token_ids, DType::I32, {t});
    visit(&Activations::slots, DType::I32, {t});
    visit(&Activations::embedded, DType::BF16, {kH, u});
    visit(&Activations::streams, DType::BF16, {kH, kStreams, t});
    visit(&Activations::x_mix, DType::BF16, {kH, u});
    visit(&Activations::x_shortcut, DType::BF16, {kH, u});
    visit(&Activations::x_ffn, DType::BF16, {kH, u});
    visit(&Activations::mixer_update, DType::BF16, {kH, u});
    visit(&Activations::ffn_update, DType::BF16, {kH, u});
    visit(&Activations::routed, DType::BF16, {kH, u});
    visit(&Activations::hidden, DType::BF16, {kH, t});
    visit(&Activations::gdp_qkv, DType::BF16, {Geometry::gdp_conv_channels, u});
    visit(&Activations::gdp_projection, DType::BF16, {ops::kGdpControlProjectionRows, u});
    visit(&Activations::gdp_query, DType::BF16, {Geometry::gdp_query_rows, u});
    visit(&Activations::gdp_key, DType::BF16, {Geometry::gdp_key_rows, u});
    visit(&Activations::gdp_value, DType::BF16, {Geometry::gdp_value_rows, u});
    visit(&Activations::gdp_decay, DType::FP32, {kGdpHeads, u});
    visit(&Activations::gdp_beta, DType::FP32, {kGdpUpdates, kGdpHeads, u});
    visit(&Activations::gdp_out, DType::BF16, {kGdpValueDim, kGdpHeads, u});
    visit(&Activations::gdp_normed, DType::BF16, {Geometry::gdp_output_rows, u});
    visit(&Activations::attention_query, DType::BF16, {ops::kDsaHeadDim, ops::kDsaQueryHeads, u});
    visit(&Activations::attention_kv, DType::BF16, {Geometry::attention_kv_rows, u});
    visit(&Activations::attention_out, DType::BF16, {Geometry::attention_query_rows, u});
    visit(&Activations::index_normed, DType::BF16, {kH, u});
    visit(&Activations::index_query, DType::BF16, {ops::kDsaIndexHeadDim, ops::kDsaIndexHeads, u});
    visit(&Activations::index_key, DType::BF16, {ops::kDsaIndexHeadDim, u});
    visit(&Activations::selected_ids, DType::I32, {Geometry::index_topk, u});
    visit(&Activations::selected_count, DType::I32, {u});
    visit(&Activations::dense_hidden, DType::BF16, {Geometry::dense_intermediate, u});
    visit(&Activations::router_logits, DType::FP32, {kMoe.experts, u});
    visit(&Activations::expert_ids, DType::I32, {kMoe.top_k, t});
    visit(&Activations::route_weights, DType::FP32, {kMoe.top_k, t});
    visit(&Activations::latent, DType::BF16, {kMoe.hidden, t});
    visit(&Activations::latent_mixed, DType::BF16, {kMoe.hidden, u});
    visit(&Activations::latent_normed, DType::BF16, {kMoe.hidden, u});
}

Forward::ScratchLayout Forward::scratch_layout(std::int32_t columns, std::int32_t rows) const {
    ScratchLayout layout;
    const auto place = [&layout](std::size_t bytes) {
        const std::size_t offset = layout.bytes;
        layout.bytes += (bytes + kScratchAlignment - 1) / kScratchAlignment * kScratchAlignment;
        return offset;
    };
    visit_activations(columns, [&](Tensor Activations::* /*activation*/, DType dtype,
                                   std::initializer_list<std::int32_t> shape) {
        static_cast<void>(place(tensor_bytes(dtype, shape)));
    });
    layout.activation_bytes        = layout.bytes;
    const std::int32_t sub_columns = std::min(columns, kSubChunkTokens);
    layout.workspace_bytes         = std::max(
        {ops::moe_experts_workspace_capacity_bytes(kMoe, sub_columns,
                                                   ops::MoeActivationProfile::A16),
         ops::dsa_index_select_workspace_bytes(sub_columns, state_.lane_capacity()),
         ops::dsa_row_fetch_workspace_bytes(Geometry::index_topk, kVerifyWidth, state_.lanes()),
         ops::dsa_selected_attention_workspace_bytes(sub_columns, Geometry::index_topk),
         // The widest-K MXFP8 projection, the dense FFN down, bounds every projection's A8
         // activation codes and scales.
         ops::linear_workspace_capacity_bytes(QType::FP8_E4M3FN_G32_UE8M0, kH,
                                              Geometry::dense_intermediate,
                                              ops::LinearPolicy::AllowA8, 1, sub_columns),
         ops::sampling_workspace_capacity_bytes(kTokenDomain, 1, state_.lanes()),
         ops::rescore_logits_workspace_bytes(kTokenDomain, state_.lanes() * kVerifyWidth),
         ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(kTokenDomain, 1, kMaxDrafts,
                                                                        1, state_.lanes())});
    // The widest-K side projection, the shared expert's down, bounds the side stream's A8
    // activation codes and scales; below the A8 threshold no side projection takes any.
    layout.side_workspace_bytes = ops::linear_workspace_capacity_bytes(
        QType::FP8_E4M3FN_G32_UE8M0, kH, Geometry::shared_intermediate, ops::LinearPolicy::AllowA8,
        1, sub_columns);
    layout.workspace_offset      = place(layout.workspace_bytes);
    layout.side_workspace_offset = place(layout.side_workspace_bytes);
    const auto window_rows       = static_cast<std::size_t>(rows);
    layout.window_codes_offset   = place(window_rows * kRowCodeBytes);
    layout.window_scales_offset  = place(window_rows * kRowScaleBytes);
    return layout;
}

void Forward::bind_scratch(const ScratchLayout& layout, std::int32_t columns, std::int32_t rows) {
    auto* const base = static_cast<std::byte*>(scratch_.p);
    std::size_t at   = 0;
    visit_activations(columns, [&](Tensor Activations::* activation, DType dtype,
                                   std::initializer_list<std::int32_t> shape) {
        full_.*activation = Tensor(base + at, dtype, shape);
        at += (tensor_bytes(dtype, shape) + kScratchAlignment - 1) / kScratchAlignment *
              kScratchAlignment;
    });
    workspace_ = WorkspaceArena(DeviceSpan{base + layout.workspace_offset, layout.workspace_bytes});
    side_workspace_.reset();
    if (layout.side_workspace_bytes > 0) {
        side_workspace_.emplace(
            DeviceSpan{base + layout.side_workspace_offset, layout.side_workspace_bytes});
    }
    row_window_ = {};
    if (rows > 0) {
        row_window_.codes =
            Tensor(base + layout.window_codes_offset, DType::U8, {kRowCodeBytes, rows});
        row_window_.scales =
            Tensor(base + layout.window_scales_offset, DType::U8, {kRowScaleBytes, rows});
    }
}

void Forward::begin_prefill(std::int32_t columns, std::int32_t rows, ExpertResidency& experts) {
    const ScratchLayout layout = scratch_layout(columns, rows);
    const std::size_t round    = round_layout_.bytes;
    const std::size_t taken    = layout.bytes <= round
                                     ? 0
                                     : (layout.bytes - round + ExpertResidency::kRecordBytes - 1) /
                                           ExpertResidency::kRecordBytes;
    // The last slot ends below the widest layout's end, whose remainder no slot covers.
    experts.begin_prefill(static_cast<std::int32_t>(std::min(taken, scratch_slots_.size())),
                          stream_);
    bind_scratch(layout, columns, rows);
    round_scratch_ = false;
}

void Forward::begin_round(ExpertResidency& experts) {
    experts.begin_round();
    if (!round_scratch_) { bind_scratch(round_layout_, round_columns(), 0); }
    round_scratch_ = true;
}

Forward::Forward(const ModelView& model, State& state, std::int32_t max_chunk_tokens,
                 cudaStream_t stream)
    : model_(model), state_(state), stream_(stream),
      max_chunk_tokens_(checked_chunk_tokens(max_chunk_tokens)),
      max_columns_(std::max(max_chunk_tokens_, state.lanes() * kVerifyWidth)),
      round_layout_(scratch_layout(round_columns(), 0)),
      scratch_(scratch_layout(max_columns_, state.lane_capacity()).bytes),
      workspace_(DeviceSpan{scratch_.p, scratch_.bytes}), ingress_(sizeof(Ingress)),
      egress_(sizeof(Egress)),
      tokens_(sizeof(std::int32_t) * static_cast<std::size_t>(max_columns_)),
      host_expert_ids_(sizeof(std::int32_t) * static_cast<std::size_t>(kMoe.top_k) *
                       static_cast<std::size_t>(max_columns_)) {
    for (std::size_t at = round_layout_.bytes; at + ExpertResidency::kRecordBytes <= scratch_.bytes;
         at += ExpertResidency::kRecordBytes) {
        scratch_slots_.push_back(static_cast<std::byte*>(scratch_.p) + at);
    }
    bind_scratch(round_layout_, round_columns(), 0);
    logits_ =
        allocate(DType::BF16, {kVocabRows, std::max(kScoreColumns, state.lanes() * kVerifyWidth)});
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
        mask_stream_.emplace();
        token_masks_.emplace(masks, sampling, nodes, stream_, kTokenDomain);
    }
    // The first wait_staging finds the event recorded.
    CUDA_CHECK(cudaEventRecord(uploaded_.get(), stream_));
}

void Forward::drain() noexcept {
    static_cast<void>(cudaStreamSynchronize(stream_));
    static_cast<void>(cudaStreamSynchronize(side_stream_.get()));
    if (mask_stream_) { static_cast<void>(cudaStreamSynchronize(mask_stream_->get())); }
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

void Forward::wait_staging() const { CUDA_CHECK(cudaEventSynchronize(uploaded_.get())); }

void Forward::upload(std::int32_t tokens) {
    CUDA_CHECK(cudaMemcpyAsync(ingress_device_.data, ingress_.data(), sizeof(Ingress),
                               cudaMemcpyHostToDevice, stream_));
    if (tokens > 0) {
        CUDA_CHECK(cudaMemcpyAsync(full_.token_ids.data, tokens_.data(),
                                   sizeof(std::int32_t) * static_cast<std::size_t>(tokens),
                                   cudaMemcpyHostToDevice, stream_));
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
        queue == Queue::Side && side_workspace_ ? *side_workspace_ : workspace_;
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

void Forward::gdp_mixer(const GdpWeights& w, std::int32_t gdp_index, const Pass& pass,
                        Activations& a) {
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
    project(a.x_mix, w.gate_decay_beta, a.gdp_projection, Queue::Main);
    ops::gdp_gating(a.gdp_projection, w.a_log, w.dt_bias, decay, beta, stream_);
    project(a.x_mix, w.query_key_value, qkv, Queue::Main);
    if (pass.lane >= 0) {
        // One lane advances its slots in place.
        Tensor conv = state_.gdp_convolution(gdp_index, pass.lane);
        ops::causal_conv1d_silu_split(a.gdp_qkv, w.convolution, conv, a.gdp_query, a.gdp_key,
                                      a.gdp_value, stream_);
        const Tensor query(a.gdp_query.data, DType::BF16, {kGdpKeyDim, kGdpHeads, width});
        const Tensor key(a.gdp_key.data, DType::BF16, {kGdpKeyDim, kGdpUpdates, kGdpHeads, width});
        const Tensor value(a.gdp_value.data, DType::BF16,
                           {kGdpValueDim, kGdpUpdates, kGdpHeads, width});
        Tensor recurrent = state_.gdp_recurrent(gdp_index, pass.lane);
        ops::gated_delta_product(query, key, value, a.gdp_decay, a.gdp_beta, recurrent, a.gdp_out,
                                 stream_);
    } else {
        // A round: every row starts from its lane's slot.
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

void Forward::attention_append(const AttentionWeights& w, DsaLayer& dsa, const Pass& pass,
                               Activations& a) {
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
        indexer.key_norm, indexer.key_norm_bias, pass.slots, pass.lanes, dsa.state, dsa.cache,
        stream_);
}

void Forward::attention_query(const AttentionWeights& w, const Pass& pass, Activations& a) {
    const IndexerWeights& indexer = w.indexer;
    const std::int32_t t          = pass.columns();
    Tensor query(a.attention_query.data, DType::BF16, {Geometry::attention_query_rows, t});
    project(a.x_mix, w.query, query, Queue::Main);
    // Selection reads the indexer query only once some prefix exceeds the top-k.
    if (pass.max_visible > Geometry::index_topk) {
        ops::layer_norm(a.x_mix, indexer.query_norm, indexer.query_norm_bias, kIndexNormEps,
                        a.index_normed, stream_);
        Tensor index_query(a.index_query.data, DType::BF16, {Geometry::indexer_query_rows, t});
        project(a.index_normed, indexer.query, index_query, Queue::Main);
    }
}

void Forward::attention_read(const AttentionWeights& w, DsaLayer& dsa, const Pass& pass,
                             Activations& a) {
    const IndexerWeights& indexer = w.indexer;
    const std::int32_t width      = pass.width;
    const std::int32_t rows       = pass.rows;
    const Tensor head_rows(static_cast<std::uint16_t*>(indexer.key_weights.data) +
                               static_cast<std::size_t>(Geometry::indexer_key_dim) * kH,
                           DType::BF16, {kH, ops::kDsaIndexHeads});
    Tensor selected_ids(a.selected_ids.data, DType::I32, {Geometry::index_topk, width, rows});
    Tensor selected_count(a.selected_count.data, DType::I32, {width, rows});
    {
        const WorkspaceArena::Scope scope = workspace_.scope();
        ops::dsa_index_select(Tensor(a.index_query.data, DType::BF16,
                                     {ops::kDsaIndexHeadDim, ops::kDsaIndexHeads, width, rows}),
                              Tensor(a.x_mix.data, DType::BF16, {kH, width, rows}), head_rows,
                              dsa.state, pass.slots, pass.lanes, pass.max_visible, selected_ids,
                              selected_count, workspace_, stream_);
    }
    const bool windowed = pass.traffic == ExpertTraffic::Prefill;
    if (!windowed) {
        const WorkspaceArena::Scope scope = workspace_.scope();
        ops::dsa_row_fetch(selected_ids, selected_count, pass.lanes, dsa.state, dsa.cache,
                           workspace_, stream_);
    }
    Tensor heads(a.attention_out.data, DType::BF16,
                 {ops::kDsaHeadDim, ops::kDsaQueryHeads, width, rows});
    {
        const WorkspaceArena::Scope scope = workspace_.scope();
        ops::dsa_selected_attention(Tensor(a.attention_query.data, DType::BF16,
                                           {ops::kDsaHeadDim, ops::kDsaQueryHeads, width, rows}),
                                    selected_ids, selected_count, pass.lanes,
                                    windowed ? row_window_ : dsa.cache.rows, heads, workspace_,
                                    stream_);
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

void Forward::route(const MoeWeights& w, Activations& a, std::int32_t first) {
    const std::int32_t t = a.x_shortcut.ne[1];
    ops::bf16_projection(a.x_shortcut, w.router, a.router_logits, stream_);
    Tensor no_shared_scale;
    ops::moe_route(a.router_logits, w.router_bias, a.expert_ids, a.route_weights, no_shared_scale,
                   Tensor(), 1, stream_);
    const std::size_t id_bytes =
        sizeof(std::int32_t) * static_cast<std::size_t>(kMoe.top_k) * static_cast<std::size_t>(t);
    // A kernel writes the ids into the mapped host buffer: a device-to-host DMA would queue behind
    // the residency's record evictions on the same copy engine.
    copy_device_rows_async(static_cast<std::int32_t*>(host_expert_ids_.data()) +
                               static_cast<std::size_t>(kMoe.top_k) *
                                   static_cast<std::size_t>(first),
                           id_bytes, a.expert_ids.data, id_bytes, id_bytes, 1, stream_);
    CUDA_CHECK(cudaEventRecord(ids_ready_.get(), stream_));
    project(a.x_shortcut, w.latent_down, a.latent, Queue::Main);
}

PreparedExperts Forward::prepare_routed(std::int32_t layer, std::int32_t columns,
                                        ExpertTraffic traffic, ExpertResidency& experts) {
    CUDA_CHECK(cudaEventSynchronize(ids_ready_.get()));
    const std::span<const std::int32_t> ids(
        static_cast<const std::int32_t*>(host_expert_ids_.data()),
        static_cast<std::size_t>(kMoe.top_k) * static_cast<std::size_t>(columns));
    return experts.prepare(layer, ids, traffic, stream_, side_stream_.get());
}

void Forward::routed_update(const MoeWeights& w, const PreparedExperts& prepared, Activations& a) {
    const ops::MoeExpertBank bank{
        .expert_table         = prepared.table,
        .matrix_scales        = w.matrix_scales,
        .f3_books             = {},
        .shared_record        = Tensor(),
        .shared_gate          = Weight(),
        .shared_up            = Weight(),
        .shared_down          = Weight(),
        .shared_matrix_scales = Tensor(),
    };
    {
        const WorkspaceArena::Scope scope = workspace_.scope();
        ops::moe_experts(a.latent, a.expert_ids, a.route_weights, Tensor(), bank,
                         ops::MoeActivationProfile::A16, a.latent_mixed, workspace_, stream_,
                         prepared.deferral_or_null());
    }
    ops::rmsnorm(a.latent_mixed, w.latent_norm, Geometry::norm_eps, false, a.latent_normed,
                 stream_);
    project(a.latent_normed, w.latent_up, a.routed, Queue::Main);
}

void Forward::mtp_stem(const Tensor& hidden, const Tensor& token_ids, const Pass& pass,
                       Activations& a) {
    const MtpWeights& w  = model_.mtp;
    const std::int32_t t = pass.columns();
    // norm_h reads the hidden input first: the draft steps feed their output back through it.
    ops::rmsnorm(hidden, w.hidden_norm, Geometry::norm_eps, false, a.ffn_update, stream_);
    ops::embedding(token_ids, model_.embedding, a.embedded, stream_);
    ops::rmsnorm(a.embedded, w.embedding_norm, Geometry::norm_eps, false, a.mixer_update, stream_);
    // The projection reads [norm_e(e) ; norm_h(h)] per column: two pitched copies interleave the
    // halves into the dense FFN hidden buffer, free outside an FFN.
    const std::size_t half = static_cast<std::size_t>(kH) * sizeof(std::uint16_t);
    Tensor joined(a.dense_hidden.data, DType::BF16, {2 * kH, t});
    auto* rows = static_cast<std::byte*>(joined.data);
    CUDA_CHECK(cudaMemcpy2DAsync(rows, 2 * half, a.mixer_update.data, half, half,
                                 static_cast<std::size_t>(t), cudaMemcpyDeviceToDevice, stream_));
    CUDA_CHECK(cudaMemcpy2DAsync(rows + half, 2 * half, a.ffn_update.data, half, half,
                                 static_cast<std::size_t>(t), cudaMemcpyDeviceToDevice, stream_));
    // x0 lives in the stream buffer, unused outside the trunk's blocks.
    Tensor x0(a.streams.data, DType::BF16, {kH, t});
    project(joined, w.projection, x0, Queue::Main);
    ops::rmsnorm(x0, w.attention_norm, Geometry::norm_eps, false, a.x_mix, stream_);
    attention_append(w.attention, state_.mtp_dsa(), pass, a);
}

void Forward::mtp_finish(const Pass& pass, Activations& a, ExpertResidency& experts, Tensor& out) {
    const MtpWeights& w  = model_.mtp;
    const std::int32_t t = pass.columns();
    const Tensor x0(a.streams.data, DType::BF16, {kH, t});
    // The routed experts read the pre-attention residual x0 (the shortcut, spec Section 6), so
    // the routing precedes the attention, which then hides the promotions.
    ops::rmsnorm(x0, w.shortcut_norm, Geometry::norm_eps, false, a.x_shortcut, stream_);
    route(w.moe, a, 0);
    attention_query(w.attention, pass, a);
    attention_read(w.attention, state_.mtp_dsa(), pass, a);
    Tensor r1(static_cast<std::uint16_t*>(a.streams.data) + static_cast<std::size_t>(kH) * t,
              DType::BF16, {kH, t});
    CUDA_CHECK(cudaMemcpyAsync(r1.data, x0.data, x0.bytes(), cudaMemcpyDeviceToDevice, stream_));
    ops::residual_add(a.mixer_update, r1, stream_);
    ops::rmsnorm(r1, w.ffn_norm, Geometry::norm_eps, false, a.x_ffn, stream_);
    // The operand copy that prepare enqueues on the side stream precedes the shared expert there.
    const PreparedExperts prepared =
        prepare_routed(Geometry::mtp_routed_layer, t, ExpertTraffic::Decode, experts);
    fork_side();
    relu_ffn(w.moe.shared, a.x_ffn, a.dense_hidden, a.ffn_update, Queue::Side);
    record_side(shared_done_);
    routed_update(w.moe, prepared, a);
    ops::residual_add(a.routed, r1, stream_);
    wait_side(shared_done_);
    ops::residual_add(a.ffn_update, r1, stream_);
    ops::rmsnorm(r1, w.output_norm, Geometry::norm_eps, false, out, stream_);
}

void Forward::run_blocks(std::span<SubChunk> subs, ExpertResidency& experts) {
    const SubChunk& last        = subs.back();
    const std::int32_t columns  = last.first + last.pass.columns();
    const ExpertTraffic traffic = subs.front().pass.traffic;
    for (SubChunk& sub : subs) {
        ops::embedding(sub.a.token_ids, model_.embedding, sub.a.embedded, stream_);
        ops::wide_residual_broadcast(sub.a.embedded, sub.a.streams, stream_);
    }
    std::int32_t gdp_index       = 0;
    std::int32_t attention_index = 0;
    std::int32_t moe_index       = 0;
    for (std::int32_t block = 0; block < Geometry::blocks; ++block) {
        const BlockWeights& w = model_.blocks.at(static_cast<std::size_t>(block));
        const FfnKind ffn     = Geometry::ffn(block);
        // The router reads the block-start streams (the shortcut), so every sub-chunk's routing
        // precedes the mixers, and the host prepares the residency while they run. On a stream
        // beside the mixers the router would wait for their first wide projection, which fills the
        // device, and the promotions would start that much later.
        if (ffn == FfnKind::Moe) {
            for (SubChunk& sub : subs) {
                ops::wide_residual_read(sub.a.streams, w.moe.shortcut_read.logits,
                                        w.moe.shortcut_read.norm, sub.a.x_shortcut, stream_);
                route(w.moe, sub.a, sub.first);
            }
        }
        // A sub-chunk's mixer reads the state its predecessors appended in this block.
        const bool attention   = Geometry::is_attention(block);
        DsaLayer* const dsa    = attention ? &state_.dsa(attention_index++) : nullptr;
        const std::int32_t gdp = attention ? -1 : gdp_index++;
        if (attention && traffic == ExpertTraffic::Prefill) {
            const Pass& chunk = subs.front().pass;
            state_.stage_rows(*dsa, chunk.lane, 0, chunk.max_visible - chunk.width, row_window_,
                              stream_);
        }
        for (SubChunk& sub : subs) {
            ops::wide_residual_read(sub.a.streams, w.mixer_read.logits, w.mixer_read.norm,
                                    sub.a.x_mix, stream_);
            if (attention) {
                attention_query(w.attention, sub.pass, sub.a);
                attention_append(w.attention, *dsa, sub.pass, sub.a);
                if (traffic == ExpertTraffic::Prefill) {
                    state_.stage_rows(*dsa, sub.pass.lane, sub.pass.max_visible - sub.pass.width,
                                      sub.pass.width, row_window_, stream_);
                }
                attention_read(w.attention, *dsa, sub.pass, sub.a);
            } else {
                gdp_mixer(w.gdp, gdp, sub.pass, sub.a);
            }
            ops::wide_residual_write(sub.a.streams, sub.a.mixer_update, Tensor(),
                                     w.mixer_write.write_logits, w.mixer_write.retention_logits,
                                     sub.a.streams, stream_);
        }
        if (ffn == FfnKind::None) { continue; }
        std::optional<PreparedExperts> prepared;
        for (SubChunk& sub : subs) {
            ops::wide_residual_read(sub.a.streams, w.ffn_read.logits, w.ffn_read.norm, sub.a.x_ffn,
                                    stream_);
            if (ffn == FfnKind::Dense) {
                relu_ffn(w.dense, sub.a.x_ffn, sub.a.dense_hidden, sub.a.ffn_update, Queue::Main);
                ops::wide_residual_write(sub.a.streams, sub.a.ffn_update, Tensor(),
                                         w.ffn_write.write_logits, w.ffn_write.retention_logits,
                                         sub.a.streams, stream_);
                continue;
            }
            // One table over the whole pass's routes serves every sub-chunk. Its copy on the side
            // stream precedes the shared expert there, which runs beside the routed experts.
            if (!prepared) { prepared = prepare_routed(moe_index++, columns, traffic, experts); }
            fork_side();
            relu_ffn(w.moe.shared, sub.a.x_ffn, sub.a.dense_hidden, sub.a.ffn_update, Queue::Side);
            record_side(shared_done_);
            routed_update(w.moe, *prepared, sub.a);
            wait_side(shared_done_);
            ops::wide_residual_write(sub.a.streams, sub.a.routed, sub.a.ffn_update,
                                     w.ffn_write.write_logits, w.ffn_write.retention_logits,
                                     sub.a.streams, stream_);
        }
    }
    for (SubChunk& sub : subs) {
        ops::wide_residual_read(sub.a.streams, model_.final_read.logits, model_.final_read.norm,
                                sub.a.hidden, stream_);
    }
}

void Forward::rescore_reported(const Tensor& hidden, std::span<const ops::SamplingConfig> configs,
                               std::span<const std::int32_t> report, std::int32_t width,
                               Tensor& logits) {
    for (std::size_t row = 0; row < configs.size(); ++row) {
        if (report[row] == 0 || configs[row].allowed_token_words == nullptr) { continue; }
        const std::int32_t first = static_cast<std::int32_t>(row) * width;
        Tensor row_logits        = logits.slice(1, first, width);
        ops::rescore_logits(hidden.slice(1, first, width), model_.exact_head, kTokenDomain, nullptr,
                            1, row_logits, workspace_, stream_);
    }
}

void Forward::require_resolved() const {
    if (round_pending_) {
        throw std::logic_error("mistral5 forward: a speculative round awaits settle_round");
    }
}

Tensor Forward::prefill(std::int32_t lane, std::span<const std::int32_t> tokens,
                        ExpertResidency& experts) {
    return prefill_chunk(lane, tokens, experts, MtpRows::Write);
}

Tensor Forward::prefill_chunk(std::int32_t lane, std::span<const std::int32_t> tokens,
                              ExpertResidency& experts, MtpRows mtp_rows) {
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
    begin_prefill(columns_count, first + columns_count, experts);
    wait_staging();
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
    run_blocks(subs, experts);
    state_.advance(lane, columns_count);
    const Tensor hidden  = full_.hidden.slice(1, 0, columns_count);
    const Tensor pending = state_.tail_hidden(lane);
    if (mtp_enabled(state_) && mtp_rows == MtpRows::Write) {
        // History rows at first - 1 .. first + T - 2, a sub-chunk at a time: column j of the
        // chunk pairs token j with the hidden state of the position before it, the lane's pending
        // column for j = 0 (none at first = 0, whose column is padding). The trunk is done, so the
        // chunk-wide slots take the history positions.
        const std::size_t column_bytes = pending.bytes();
        auto* const hidden_columns     = static_cast<const std::byte*>(hidden.data);
        for (SubChunk& sub : subs) {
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
            mtp_stem(a.x_ffn, a.token_ids, sub.pass, a);
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(pending.data, hidden.slice(1, columns_count - 1, 1).data,
                               pending.bytes(), cudaMemcpyDeviceToDevice, stream_));
    return hidden;
}

void Forward::decode(std::span<const std::int32_t> lanes, std::span<const std::int32_t> tokens,
                     ExpertResidency& experts) {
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
    begin_round(experts);
    wait_staging();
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
    run_blocks(std::span(&round, 1), experts);
    for (const std::int32_t lane : lanes) { state_.advance(lane, 1); }
    for (std::int32_t row = 0; row < rows; ++row) {
        const Tensor tail = state_.tail_hidden(lanes[static_cast<std::size_t>(row)]);
        CUDA_CHECK(cudaMemcpyAsync(tail.data, round.a.hidden.slice(1, row, 1).data, tail.bytes(),
                                   cudaMemcpyDeviceToDevice, stream_));
    }
}

SpeculativeRows Forward::speculate(std::span<const std::int32_t> lanes,
                                   std::span<const std::int32_t> anchors,
                                   std::span<const ops::SamplingConfig> configs, std::int32_t k,
                                   std::span<const std::int32_t> extents,
                                   std::span<const std::int32_t> report,
                                   std::span<const qwen3_6::OutputSession* const> outputs,
                                   ExpertResidency& experts) try {
    require_resolved();
    const auto rows = static_cast<std::int32_t>(lanes.size());
    if (!mtp_enabled(state_) || rows < 1 || rows > state_.lanes() || k < 0 || k > kMaxDrafts ||
        anchors.size() != lanes.size() || configs.size() != lanes.size() ||
        extents.size() != lanes.size() || report.size() != lanes.size() ||
        outputs.size() != lanes.size()) {
        throw std::invalid_argument("mistral5 forward: a speculative round needs the drafter, 1 "
                                    "to " +
                                    std::to_string(state_.lanes()) +
                                    " consistent rows and at most " + std::to_string(kMaxDrafts) +
                                    " drafts");
    }
    check_tokens(anchors);
    const std::int32_t width = k + 1;
    begin_round(experts);
    wait_staging();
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
    // step's normed output with its draft; each draft is the argmax of the NVFP4 head alone, which
    // moves only the acceptance rate. Each step's argmax lands step-major in
    // draft_steps_, where the next step reads its tokens, and one row copy per step scatters it
    // into column `step` of the row-major drafts the verification Ops read.
    Tensor drafts(drafts_.data, DType::I32, {std::max(k, 1), rows});
    auto* const steps = static_cast<std::int32_t*>(draft_steps_.data);
    if (k > 0) {
        Activations d = columns(0, rows);
        Tensor inputs = mtp_in_.slice(1, 0, rows);
        for (std::int32_t row = 0; row < rows; ++row) {
            const Tensor pending = state_.tail_hidden(lanes[static_cast<std::size_t>(row)]);
            CUDA_CHECK(cudaMemcpyAsync(inputs.slice(1, row, 1).data, pending.data, pending.bytes(),
                                       cudaMemcpyDeviceToDevice, stream_));
        }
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
            mtp_stem(inputs, tokens, pass, d);
            mtp_finish(pass, d, experts, inputs);
            Tensor logits = logits_.slice(1, 0, rows);
            ops::linear(inputs, model_.head, logits, stream_);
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
        CUDA_CHECK(cudaMemcpyAsync(ids.data, row_anchors.data, row_anchors.bytes(),
                                   cudaMemcpyDeviceToDevice, stream_));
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
    run_blocks(std::span(&round, 1), experts);
    Tensor logits = logits_.slice(1, 0, columns_count);
    ops::linear(a.hidden, model_.head, logits, stream_);
    if (masks) {
        CUDA_CHECK(cudaStreamWaitEvent(stream_, masks->ready, 0));
        sampling = masks->sampling;
    }
    ops::rescore_logits(a.hidden, model_.exact_head, kTokenDomain, sampling, width, logits,
                        workspace_, stream_);

    Tensor licensed        = egress_field(offsetof(Egress, tokens), DType::I32, {width, rows});
    Tensor counts          = egress_field(offsetof(Egress, counts), DType::I32, {rows});
    Tensor accepted        = egress_field(offsetof(Egress, accepted), DType::I32, {rows});
    const Tensor positions = ingress_field(offsetof(Ingress, positions), DType::I32, {rows});
    if (k > 0) {
        Tensor targets(targets_.data, DType::I32, {columns_count});
        ops::argmax(logits, targets, kTokenDomain, sampling, width, stream_);
        Tensor lengths(lengths_.data, DType::I32, {rows});
        Tensor next_anchors(next_anchors_.data, DType::I32, {rows});
        CUDA_CHECK(cudaMemcpyAsync(lengths.data, positions.data, positions.bytes(),
                                   cudaMemcpyDeviceToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(next_anchors.data, row_anchors.data, row_anchors.bytes(),
                                   cudaMemcpyDeviceToDevice, stream_));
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
        CUDA_CHECK(
            cudaMemcpyAsync(counts.data, one.data, one.bytes(), cudaMemcpyDeviceToDevice, stream_));
        CUDA_CHECK(cudaMemsetAsync(accepted.data, 0, accepted.bytes(), stream_));
    }
    rescore_reported(a.hidden, configs, report, width, logits);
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
    auto* inputs                   = static_cast<std::byte*>(a.x_ffn.data);
    const std::size_t column_bytes = static_cast<std::size_t>(kH) * sizeof(std::uint16_t);
    for (std::int32_t row = 0; row < rows; ++row) {
        const std::size_t first = static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
        const Tensor pending    = state_.tail_hidden(lanes[static_cast<std::size_t>(row)]);
        CUDA_CHECK(cudaMemcpyAsync(inputs + first * column_bytes, pending.data, column_bytes,
                                   cudaMemcpyDeviceToDevice, stream_));
        if (width > 1) {
            CUDA_CHECK(
                cudaMemcpyAsync(inputs + (first + 1) * column_bytes,
                                static_cast<const std::byte*>(a.hidden.data) + first * column_bytes,
                                column_bytes * static_cast<std::size_t>(width - 1),
                                cudaMemcpyDeviceToDevice, stream_));
        }
    }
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
    mtp_stem(a.x_ffn, a.token_ids, history, a);

    CUDA_CHECK(cudaMemcpyAsync(egress_.data(), egress_device_.data, sizeof(Egress),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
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

    // The host node may still be reading the request's OutputSession on an execution failure.
    if (mask_stream_) { static_cast<void>(cudaStreamSynchronize(mask_stream_->get())); }
    throw;
}

void Forward::settle_round(std::span<const std::int32_t> counts) {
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
        state_.fold_round(round_width_, std::span(folds).first(fold_count), stream_);
    }
    for (std::int32_t row = 0; row < round_rows_; ++row) {
        const std::int32_t count = counts[static_cast<std::size_t>(row)];
        if (count == 0) { continue; }
        const std::int32_t lane   = round_lanes_.at(static_cast<std::size_t>(row));
        const std::int32_t column = row * round_width_ + count - 1;
        const Tensor tail         = state_.tail_hidden(lane);
        CUDA_CHECK(cudaMemcpyAsync(tail.data, full_.hidden.slice(1, column, 1).data, tail.bytes(),
                                   cudaMemcpyDeviceToDevice, stream_));
        state_.advance(lane, count);
    }
    round_pending_ = false;
}

SampledRows Forward::sample_hidden(const Tensor& hidden,
                                   std::span<const ops::SamplingConfig> configs,
                                   std::span<const std::int32_t> positions,
                                   std::span<const std::int32_t> report, std::int32_t purpose) {
    wait_staging();
    Ingress& in = ingress();
    std::copy(configs.begin(), configs.end(), in.sampling.begin());
    std::copy(positions.begin(), positions.end(), in.positions.begin());
    std::copy(report.begin(), report.end(), in.report.begin());
    upload(0);
    const auto* sampling = reinterpret_cast<const ops::SamplingConfig*>(
        static_cast<const std::byte*>(ingress_device_.data) + offsetof(Ingress, sampling));
    const auto rows = static_cast<std::int32_t>(configs.size());
    Tensor logits   = logits_.slice(1, 0, rows);
    ops::linear(hidden, model_.head, logits, stream_);
    ops::rescore_logits(hidden, model_.exact_head, kTokenDomain, sampling, 1, logits, workspace_,
                        stream_);

    Tensor sampled  = egress_field(offsetof(Egress, tokens), DType::I32, {rows});
    Tensor logprobs = egress_field(offsetof(Egress, logprobs), DType::FP32, {1, rows});
    Tensor top_ids  = egress_field(offsetof(Egress, top_ids), DType::I32, {kTopLogprobs, 1, rows});
    Tensor top_logprobs =
        egress_field(offsetof(Egress, top_logprobs), DType::FP32, {kTopLogprobs, 1, rows});
    const Tensor keys = ingress_field(offsetof(Ingress, positions), DType::I32, {rows});
    {
        const WorkspaceArena::Scope scope = workspace_.scope();
        ops::sample(logits, sampled, kTokenDomain, sampling, keys, purpose, workspace_, stream_);
    }
    rescore_reported(hidden, configs, report, 1, logits);
    // The log probabilities of the unmodified distribution: no temperature, penalty or mask.
    const Tensor enabled = ingress_field(offsetof(Ingress, report), DType::I32, {rows});
    ops::token_logprobs(logits.view({kVocabRows, 1, rows}), sampled.view({1, rows}), enabled,
                        nullptr, nullptr, kTokenDomain, logprobs, top_ids, top_logprobs, stream_);
    CUDA_CHECK(cudaMemcpyAsync(egress_.data(), egress_device_.data, sizeof(Egress),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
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
    return sample_hidden(full_.hidden.slice(1, 0, rows), configs, positions, report, purpose);
}

SampledRows Forward::sample_retained(std::int32_t lane, const ops::SamplingConfig& config,
                                     bool report) {
    const std::int32_t committed = state_.committed(lane);
    if (committed < 1) {
        throw std::invalid_argument("mistral5 forward: an empty lane has no tail to sample");
    }
    require_resolved();
    const std::array position{committed - 1};
    const std::array flag{report ? 1 : 0};
    return sample_hidden(state_.tail_hidden(lane), std::span(&config, 1), position, flag,
                         ops::kSamplePurposePrefill);
}

std::vector<float> Forward::score(std::int32_t lane, std::span<const std::int32_t> tokens,
                                  ExpertResidency& experts) {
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
        const Tensor hidden =
            prefill_chunk(lane, inputs.subspan(begin, count), experts, MtpRows::Skip);
        // A pageable source: the copy has read it when the call returns.
        CUDA_CHECK(cudaMemcpyAsync(score_targets_.data, tokens.data() + begin + 1,
                                   count * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
        const auto chunk = static_cast<std::int32_t>(count);
        for (std::int32_t first = 0; first < chunk; first += kScoreColumns) {
            const std::int32_t width = std::min(kScoreColumns, chunk - first);
            Tensor logits            = logits_.slice(1, 0, width);
            ops::bf16_projection(hidden.slice(1, first, width), model_.exact_head, logits, stream_);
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
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    return scores;
}

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
