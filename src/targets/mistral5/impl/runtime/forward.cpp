#include "targets/mistral5/impl/runtime/forward.h"

#include "core/device.h"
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
#include "ninfer/ops/position.h"
#include "ninfer/ops/rmsnorm.h"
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
static_assert(kMaxLanes <= ops::kGdpSnapshotMaxBatch);
static_assert(ExpertResidency::kPromotionMaxTokens >= kMaxLanes,
              "a decode round of every lane promotes its routed records");

std::int32_t checked_chunk_tokens(std::int32_t max_chunk_tokens) {
    if (max_chunk_tokens < 1 || max_chunk_tokens > Forward::kMaxChunkTokens) {
        throw std::invalid_argument("mistral5 forward: the prefill chunk " +
                                    std::to_string(max_chunk_tokens) + " is outside [1, " +
                                    std::to_string(Forward::kMaxChunkTokens) + "]");
    }
    return max_chunk_tokens;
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
                 cudaStream_t stream)
    : model_(model), state_(state), stream_(stream),
      max_chunk_tokens_(checked_chunk_tokens(max_chunk_tokens)),
      max_columns_(std::max(max_chunk_tokens_, state.lanes())),
      workspace_(
          std::max({ops::moe_experts_workspace_capacity_bytes(kMoe, max_columns_,
                                                              ops::MoeActivationProfile::A16),
                    ops::dsa_index_select_workspace_bytes(max_columns_, state.lane_capacity()),
                    ops::dsa_selected_attention_workspace_bytes(max_columns_, Geometry::index_topk),
                    ops::sampling_workspace_capacity_bytes(kTokenDomain, 1, state.lanes())})),
      ingress_(sizeof(Ingress)), egress_(sizeof(Egress)),
      tokens_(sizeof(std::int32_t) * static_cast<std::size_t>(max_columns_)),
      host_expert_ids_(sizeof(std::int32_t) * static_cast<std::size_t>(kMoe.top_k) *
                       static_cast<std::size_t>(max_columns_)) {
    const std::int32_t t  = max_columns_;
    full_.token_ids       = allocate(DType::I32, {t});
    full_.slots           = allocate(DType::I32, {t});
    full_.embedded        = allocate(DType::BF16, {kH, t});
    full_.streams         = allocate(DType::BF16, {kH, kStreams, t});
    full_.x_mix           = allocate(DType::BF16, {kH, t});
    full_.x_shortcut      = allocate(DType::BF16, {kH, t});
    full_.x_ffn           = allocate(DType::BF16, {kH, t});
    full_.mixer_update    = allocate(DType::BF16, {kH, t});
    full_.ffn_update      = allocate(DType::BF16, {kH, t});
    full_.routed          = allocate(DType::BF16, {kH, t});
    full_.hidden          = allocate(DType::BF16, {kH, t});
    full_.gdp_qkv         = allocate(DType::BF16, {Geometry::gdp_conv_channels, t});
    full_.gdp_projection  = allocate(DType::BF16, {ops::kGdpControlProjectionRows, t});
    full_.gdp_query       = allocate(DType::BF16, {Geometry::gdp_query_rows, t});
    full_.gdp_key         = allocate(DType::BF16, {Geometry::gdp_key_rows, t});
    full_.gdp_value       = allocate(DType::BF16, {Geometry::gdp_value_rows, t});
    full_.gdp_decay       = allocate(DType::FP32, {kGdpHeads, t});
    full_.gdp_beta        = allocate(DType::FP32, {kGdpUpdates, kGdpHeads, t});
    full_.gdp_out         = allocate(DType::BF16, {kGdpValueDim, kGdpHeads, t});
    full_.gdp_normed      = allocate(DType::BF16, {Geometry::gdp_output_rows, t});
    full_.attention_query = allocate(DType::BF16, {ops::kDsaHeadDim, ops::kDsaQueryHeads, t});
    full_.attention_kv    = allocate(DType::BF16, {Geometry::attention_kv_rows, t});
    full_.attention_out   = allocate(DType::BF16, {Geometry::attention_query_rows, t});
    full_.index_normed    = allocate(DType::BF16, {kH, t});
    full_.index_query     = allocate(DType::BF16, {ops::kDsaIndexHeadDim, ops::kDsaIndexHeads, t});
    full_.index_key       = allocate(DType::BF16, {ops::kDsaIndexHeadDim, t});
    full_.selected_ids    = allocate(DType::I32, {Geometry::index_topk, t});
    full_.selected_count  = allocate(DType::I32, {t});
    full_.dense_hidden    = allocate(DType::BF16, {Geometry::dense_intermediate, t});
    full_.router_logits   = allocate(DType::FP32, {kMoe.experts, t});
    full_.expert_ids      = allocate(DType::I32, {kMoe.top_k, t});
    full_.route_weights   = allocate(DType::FP32, {kMoe.top_k, t});
    full_.latent          = allocate(DType::BF16, {kMoe.hidden, t});
    full_.latent_mixed    = allocate(DType::BF16, {kMoe.hidden, t});
    full_.latent_normed   = allocate(DType::BF16, {kMoe.hidden, t});
    logits_         = allocate(DType::BF16, {kVocabRows, std::max(kScoreColumns, state.lanes())});
    ingress_device_ = allocate(DType::U8, {static_cast<std::int32_t>(sizeof(Ingress))});
    egress_device_  = allocate(DType::U8, {static_cast<std::int32_t>(sizeof(Egress))});
    score_targets_  = allocate(DType::I32, {max_chunk_tokens_});
    score_logprobs_ = allocate(DType::FP32, {max_chunk_tokens_});
    score_top_ids_  = allocate(DType::I32, {1, kScoreColumns});
    score_top_logprobs_             = allocate(DType::FP32, {1, kScoreColumns});
    row_enabled_                    = allocate(DType::I32, {1});
    constexpr std::int32_t kEnabled = 1;
    CUDA_CHECK(cudaMemcpy(row_enabled_.data, &kEnabled, sizeof(kEnabled), cudaMemcpyHostToDevice));
    // The first wait_staging finds the event recorded.
    CUDA_CHECK(cudaEventRecord(uploaded_.get(), stream_));
}

Forward::Activations Forward::columns(std::int32_t count) const {
    Activations a;
    // Each activation's token column is its last dimension.
    const auto cut    = [count](const Tensor& full, int dim) { return full.slice(dim, 0, count); };
    a.token_ids       = cut(full_.token_ids, 0);
    a.slots           = cut(full_.slots, 0);
    a.embedded        = cut(full_.embedded, 1);
    a.streams         = cut(full_.streams, 2);
    a.x_mix           = cut(full_.x_mix, 1);
    a.x_shortcut      = cut(full_.x_shortcut, 1);
    a.x_ffn           = cut(full_.x_ffn, 1);
    a.mixer_update    = cut(full_.mixer_update, 1);
    a.ffn_update      = cut(full_.ffn_update, 1);
    a.routed          = cut(full_.routed, 1);
    a.hidden          = cut(full_.hidden, 1);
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
    a.expert_ids      = cut(full_.expert_ids, 1);
    a.route_weights   = cut(full_.route_weights, 1);
    a.latent          = cut(full_.latent, 1);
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

void Forward::gdp_mixer(const GdpWeights& w, std::int32_t gdp_index, const Pass& pass,
                        Activations& a) {
    ops::linear(a.x_mix, w.query_key_value, a.gdp_qkv, stream_);
    ops::linear(a.x_mix, w.gate_decay_beta, a.gdp_projection, stream_);
    ops::gdp_gating(a.gdp_projection, w.a_log, w.dt_bias, a.gdp_decay, a.gdp_beta, stream_);
    const std::int32_t width = pass.width;
    const std::int32_t rows  = pass.rows;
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
        // A round: every row reads and rewrites its own lane's slot (initial slot = snapshot slot
        // = lane, W = 1).
        Tensor conv_pool = state_.gdp_convolution_pool(gdp_index);
        const Tensor x(a.gdp_qkv.data, DType::BF16, {Geometry::gdp_conv_channels, width, rows});
        Tensor query(a.gdp_query.data, DType::BF16, {Geometry::gdp_query_rows, width, rows});
        Tensor key(a.gdp_key.data, DType::BF16, {Geometry::gdp_key_rows, width, rows});
        Tensor value(a.gdp_value.data, DType::BF16, {Geometry::gdp_value_rows, width, rows});
        const Tensor every_column;
        ops::causal_conv1d_silu_snapshot_split(x, w.convolution, conv_pool, every_column,
                                               pass.lanes, pass.lanes, query, key, value, stream_);
        const std::int32_t columns = pass.columns();
        Tensor recurrent_pool      = state_.gdp_recurrent_pool(gdp_index);
        Tensor out(a.gdp_out.data, DType::BF16, {kGdpValueDim, kGdpHeads, width, rows});
        ops::gated_delta_product_snapshot(
            Tensor(a.gdp_query.data, DType::BF16, {kGdpKeyDim, kGdpHeads, width, rows}),
            Tensor(a.gdp_key.data, DType::BF16, {kGdpKeyDim, kGdpUpdates, kGdpHeads, columns}),
            Tensor(a.gdp_value.data, DType::BF16, {kGdpValueDim, kGdpUpdates, kGdpHeads, columns}),
            Tensor(a.gdp_decay.data, DType::FP32, {kGdpHeads, width, rows}),
            Tensor(a.gdp_beta.data, DType::FP32, {kGdpUpdates, kGdpHeads, columns}), recurrent_pool,
            pass.lanes, pass.lanes, out, stream_);
    }
    ops::gdp_gated_norm(a.gdp_out, a.gdp_projection, w.output_norm, a.gdp_normed, stream_);
    ops::linear(a.gdp_normed, w.output, a.mixer_update, stream_);
}

void Forward::attention_mixer(const AttentionWeights& w, std::int32_t attention_index,
                              const Pass& pass, Activations& a) {
    ops::DsaPagedState& state     = state_.dsa(attention_index);
    const IndexerWeights& indexer = w.indexer;
    const std::int32_t t          = pass.columns();
    const std::int32_t width      = pass.width;
    const std::int32_t rows       = pass.rows;
    Tensor query(a.attention_query.data, DType::BF16, {Geometry::attention_query_rows, t});
    ops::linear(a.x_mix, w.query, query, stream_);
    ops::linear(a.x_mix, w.key_value, a.attention_kv, stream_);
    // key_weights holds the indexer key rows, then the head-weight rows dsa_index_select applies.
    const Tensor key_rows(indexer.key_weights.data, DType::BF16, {kH, Geometry::indexer_key_dim});
    const Tensor head_rows(static_cast<std::uint16_t*>(indexer.key_weights.data) +
                               static_cast<std::size_t>(Geometry::indexer_key_dim) * kH,
                           DType::BF16, {kH, ops::kDsaIndexHeads});
    ops::bf16_projection(a.x_mix, key_rows, a.index_key, stream_);
    // Selection reads the indexer query only once some prefix exceeds the top-k.
    if (pass.max_visible > Geometry::index_topk) {
        ops::layer_norm(a.x_mix, indexer.query_norm, indexer.query_norm_bias, kIndexNormEps,
                        a.index_normed, stream_);
        Tensor index_query(a.index_query.data, DType::BF16, {Geometry::indexer_query_rows, t});
        ops::linear(a.index_normed, indexer.query, index_query, stream_);
    }
    // The DSA Ops take W columns of B rows.
    const auto packed = [width, rows](const Tensor& full, std::int32_t lead) {
        return Tensor(full.data, full.dtype, {lead, width, rows});
    };
    ops::dsa_state_append(packed(a.attention_kv, Geometry::attention_kv_rows),
                          packed(a.index_key, ops::kDsaIndexHeadDim), indexer.key_norm,
                          indexer.key_norm_bias, pass.slots, pass.lanes, state, stream_);
    Tensor selected_ids = packed(a.selected_ids, Geometry::index_topk);
    Tensor selected_count(a.selected_count.data, DType::I32, {width, rows});
    {
        const WorkspaceArena::Scope scope = workspace_.scope();
        ops::dsa_index_select(Tensor(a.index_query.data, DType::BF16,
                                     {ops::kDsaIndexHeadDim, ops::kDsaIndexHeads, width, rows}),
                              packed(a.x_mix, kH), head_rows, state, pass.slots, pass.lanes,
                              pass.max_visible, selected_ids, selected_count, workspace_, stream_);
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
    ops::linear(a.attention_out, w.output, a.mixer_update, stream_);
}

void Forward::relu_ffn(const ReluFfnWeights& w, const Tensor& x, Tensor& hidden, Tensor& update) {
    Tensor h(hidden.data, DType::BF16, {w.up.n, x.ne[1]});
    ops::linear(x, w.up, h, stream_);
    ops::clamped_relu2(h, stream_);
    ops::linear(h, w.down, update, stream_);
}

void Forward::route(const MoeWeights& w, Activations& a) {
    const std::int32_t t = a.x_shortcut.ne[1];
    ops::bf16_projection(a.x_shortcut, w.router, a.router_logits, stream_);
    Tensor no_shared_scale;
    ops::moe_route(a.router_logits, w.router_bias, a.expert_ids, a.route_weights, no_shared_scale,
                   Tensor(), 1, stream_);
    const std::size_t id_bytes =
        sizeof(std::int32_t) * static_cast<std::size_t>(kMoe.top_k) * static_cast<std::size_t>(t);
    CUDA_CHECK(cudaEventRecord(routed_.get(), stream_));
    CUDA_CHECK(cudaStreamWaitEvent(control_.get(), routed_.get(), 0));
    CUDA_CHECK(cudaMemcpyAsync(host_expert_ids_.data(), a.expert_ids.data, id_bytes,
                               cudaMemcpyDeviceToHost, control_.get()));
    CUDA_CHECK(cudaEventRecord(ids_ready_.get(), control_.get()));
    ops::linear(a.x_shortcut, w.latent_down, a.latent, stream_);
}

void Forward::routed_experts(const MoeWeights& w, std::int32_t moe_index, Activations& a,
                             ExpertResidency& experts) {
    const std::int32_t t = a.latent.ne[1];
    CUDA_CHECK(cudaEventSynchronize(ids_ready_.get()));
    const std::span<const std::int32_t> ids(
        static_cast<const std::int32_t*>(host_expert_ids_.data()),
        static_cast<std::size_t>(kMoe.top_k) * static_cast<std::size_t>(t));
    const PreparedExperts prepared = experts.prepare(moe_index, ids, t, stream_, control_.get());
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
    const WorkspaceArena::Scope scope = workspace_.scope();
    ops::moe_experts(a.latent, a.expert_ids, a.route_weights, Tensor(), bank,
                     ops::MoeActivationProfile::A16, a.latent_mixed, workspace_, stream_,
                     prepared.deferral_or_null());
    ops::rmsnorm(a.latent_mixed, w.latent_norm, Geometry::norm_eps, false, a.latent_normed,
                 stream_);
    ops::linear(a.latent_normed, w.latent_up, a.routed, stream_);
}

void Forward::run_blocks(const Pass& pass, Activations& a, ExpertResidency& experts) {
    ops::embedding(a.token_ids, model_.embedding, a.embedded, stream_);
    ops::wide_residual_broadcast(a.embedded, a.streams, stream_);
    std::int32_t gdp_index       = 0;
    std::int32_t attention_index = 0;
    std::int32_t moe_index       = 0;
    for (std::int32_t block = 0; block < Geometry::blocks; ++block) {
        const BlockWeights& w = model_.blocks.at(static_cast<std::size_t>(block));
        const FfnKind ffn     = Geometry::ffn(block);
        ops::wide_residual_read(a.streams, w.mixer_read.logits, w.mixer_read.norm, a.x_mix,
                                stream_);
        // The router reads the block-start streams (the shortcut), so the routed set is known
        // before the mixer runs.
        if (ffn == FfnKind::Moe) {
            ops::wide_residual_read(a.streams, w.moe.shortcut_read.logits, w.moe.shortcut_read.norm,
                                    a.x_shortcut, stream_);
            route(w.moe, a);
        }
        if (Geometry::is_attention(block)) {
            attention_mixer(w.attention, attention_index++, pass, a);
        } else {
            gdp_mixer(w.gdp, gdp_index++, pass, a);
        }
        ops::wide_residual_write(a.streams, a.mixer_update, Tensor(), w.mixer_write.write_logits,
                                 w.mixer_write.retention_logits, a.streams, stream_);
        if (ffn == FfnKind::None) { continue; }
        ops::wide_residual_read(a.streams, w.ffn_read.logits, w.ffn_read.norm, a.x_ffn, stream_);
        if (ffn == FfnKind::Dense) {
            relu_ffn(w.dense, a.x_ffn, a.dense_hidden, a.ffn_update);
            ops::wide_residual_write(a.streams, a.ffn_update, Tensor(), w.ffn_write.write_logits,
                                     w.ffn_write.retention_logits, a.streams, stream_);
        } else {
            relu_ffn(w.moe.shared, a.x_ffn, a.dense_hidden, a.ffn_update);
            routed_experts(w.moe, moe_index++, a, experts);
            ops::wide_residual_write(a.streams, a.routed, a.ffn_update, w.ffn_write.write_logits,
                                     w.ffn_write.retention_logits, a.streams, stream_);
        }
    }
    ops::wide_residual_read(a.streams, model_.final_read.logits, model_.final_read.norm, a.hidden,
                            stream_);
}

Tensor Forward::prefill(std::int32_t lane, std::span<const std::int32_t> tokens,
                        ExpertResidency& experts, ChunkTail tail) {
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
    wait_staging();
    std::copy(tokens.begin(), tokens.end(), static_cast<std::int32_t*>(tokens_.data()));
    upload(columns_count);
    Activations a = columns(columns_count);
    ops::fill_i32_positions(a.slots, first, stream_);
    const Pass pass{.width       = columns_count,
                    .rows        = 1,
                    .lane        = lane,
                    .lanes       = state_.lane_id(lane),
                    .slots       = a.slots,
                    .max_visible = first + columns_count};
    run_blocks(pass, a, experts);
    state_.advance(lane, columns_count);
    if (tail == ChunkTail::Capture) {
        Tensor logits = state_.tail_logits(lane);
        ops::bf16_projection(a.hidden.slice(1, columns_count - 1, 1), model_.head, logits, stream_);
    }
    return a.hidden;
}

void Forward::decode(std::span<const std::int32_t> lanes, std::span<const std::int32_t> tokens,
                     ExpertResidency& experts) {
    const auto rows = static_cast<std::int32_t>(lanes.size());
    if (rows < 1 || rows > state_.lanes() || tokens.size() != lanes.size()) {
        throw std::invalid_argument("mistral5 forward: a decode round needs 1 to " +
                                    std::to_string(state_.lanes()) + " rows with one token each");
    }
    check_tokens(tokens);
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
    Activations a = columns(rows);
    const Pass pass{.width       = 1,
                    .rows        = rows,
                    .lane        = rows == 1 ? lanes.front() : -1,
                    .lanes       = ingress_field(offsetof(Ingress, lanes), DType::I32, {rows}),
                    .slots       = ingress_field(offsetof(Ingress, slots), DType::I32, {1, rows}),
                    .max_visible = max_visible};
    run_blocks(pass, a, experts);
    for (const std::int32_t lane : lanes) { state_.advance(lane, 1); }
    Tensor logits = logits_.slice(1, 0, rows);
    ops::bf16_projection(a.hidden, model_.head, logits, stream_);
    for (std::int32_t row = 0; row < rows; ++row) {
        const Tensor tail = state_.tail_logits(lanes[static_cast<std::size_t>(row)]);
        CUDA_CHECK(cudaMemcpyAsync(tail.data, logits.slice(1, row, 1).data, tail.bytes(),
                                   cudaMemcpyDeviceToDevice, stream_));
    }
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
    const auto rows = static_cast<std::int32_t>(configs.size());
    if (rows < 1 || rows > state_.lanes() || positions.size() != configs.size() ||
        report.size() != configs.size()) {
        throw std::invalid_argument("mistral5 forward: sampling rows are inconsistent");
    }
    wait_staging();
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
    const Tensor tail = state_.tail_logits(lane);
    CUDA_CHECK(
        cudaMemcpyAsync(logits_.data, tail.data, tail.bytes(), cudaMemcpyDeviceToDevice, stream_));
    const std::array position{committed - 1};
    const std::array flag{report ? 1 : 0};
    return sample(std::span(&config, 1), position, flag, ops::kSamplePurposePrefill);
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
        const Tensor hidden = prefill(lane, inputs.subspan(begin, count), experts, ChunkTail::Skip);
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
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    return scores;
}

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
