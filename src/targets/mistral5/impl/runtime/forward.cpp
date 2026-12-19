#include "targets/mistral5/impl/runtime/forward.h"

#include "core/device.h"
#include "ninfer/ops/bf16_projection.h"
#include "ninfer/ops/causal_conv1d_silu.h"
#include "ninfer/ops/clamped_relu2.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/gated_delta_product.h"
#include "ninfer/ops/gdp_control.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/moe_experts.h"
#include "ninfer/ops/moe_route.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/wide_residual.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {
namespace {

constexpr std::int32_t kH           = Geometry::hidden;
constexpr ops::MoeGeometry kMoe     = Geometry::moe;
constexpr std::int32_t kStreams     = ops::kWideResidualStreams;
constexpr std::int32_t kGdpKeyDim   = 128;
constexpr std::int32_t kGdpHeads    = ops::kGdpControlHeads;
constexpr std::int32_t kGdpUpdates  = ops::kGdpControlUpdates;
constexpr std::int32_t kGdpValueDim = ops::kGdpControlValueDim;
constexpr std::int32_t kConvHistory = Geometry::gdp_conv_kernel - 1;

static_assert(Geometry::gdp_query_rows == kGdpKeyDim * kGdpHeads &&
              Geometry::gdp_key_rows == kGdpKeyDim * kGdpUpdates * kGdpHeads &&
              Geometry::gdp_value_rows == kGdpValueDim * kGdpUpdates * kGdpHeads);
static_assert(Geometry::dense_intermediate >= Geometry::shared_intermediate);

std::int32_t checked_max_tokens(std::int32_t max_tokens) {
    if (max_tokens < 1 || max_tokens > 16384) {
        throw std::invalid_argument("mistral5 forward: max_tokens " + std::to_string(max_tokens) +
                                    " outside [1, 16384]");
    }
    return max_tokens;
}

std::int32_t checked_max_context(std::int32_t max_context) {
    if (max_context < 1 || max_context > Geometry::index_topk) {
        throw std::invalid_argument("mistral5 forward: max_context " + std::to_string(max_context) +
                                    " outside [1, " + std::to_string(Geometry::index_topk) +
                                    "], the dense attention route's exact range");
    }
    return max_context;
}

} // namespace

Tensor Forward::allocate(DType dtype, std::initializer_list<std::int32_t> shape) {
    std::size_t elements = 1;
    for (const std::int32_t extent : shape) { elements *= static_cast<std::size_t>(extent); }
    DeviceBuffer& buffer = buffers_.emplace_back(elements * dtype_size(dtype));
    return Tensor(buffer.p, dtype, shape);
}

Forward::Forward(const ModelView& model, ExpertResidency& experts, std::int32_t max_tokens,
                 std::int32_t max_context)
    : model_(model), experts_(experts), max_tokens_(checked_max_tokens(max_tokens)),
      max_context_(checked_max_context(max_context)),
      workspace_(std::max(ops::moe_experts_workspace_capacity_bytes(kMoe, max_tokens_,
                                                                    ops::MoeActivationProfile::A16),
                          ops::mqa_fp8_attention_workspace_bytes())),
      host_expert_ids_(sizeof(std::int32_t) * static_cast<std::size_t>(kMoe.top_k) *
                       static_cast<std::size_t>(max_tokens_)) {
    const std::int32_t t  = max_tokens_;
    full_.token_ids       = allocate(DType::I32, {t});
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
    full_.attention_query = allocate(DType::BF16, {ops::kMqaHeadDim, ops::kMqaHeads, t});
    full_.attention_kv    = allocate(DType::BF16, {Geometry::attention_kv_rows, t});
    full_.attention_out   = allocate(DType::BF16, {Geometry::attention_query_rows, t});
    full_.dense_hidden    = allocate(DType::BF16, {Geometry::dense_intermediate, t});
    full_.router_logits   = allocate(DType::FP32, {kMoe.experts, t});
    full_.expert_ids      = allocate(DType::I32, {kMoe.top_k, t});
    full_.route_weights   = allocate(DType::FP32, {kMoe.top_k, t});
    full_.latent          = allocate(DType::BF16, {kMoe.hidden, t});
    full_.latent_mixed    = allocate(DType::BF16, {kMoe.hidden, t});
    full_.latent_normed   = allocate(DType::BF16, {kMoe.hidden, t});

    for (std::int32_t block = 0; block < Geometry::blocks; ++block) {
        if (Geometry::is_attention(block)) {
            const std::int32_t c = max_context;
            kv_cache_.push_back(ops::MqaFp8Cache{
                .k_codes  = allocate(DType::U8, {ops::kMqaHeadDim, c}),
                .v_codes  = allocate(DType::U8, {ops::kMqaHeadDim, c}),
                .k_scales = allocate(DType::U8, {ops::kMqaKvGroups, c}),
                .v_scales = allocate(DType::U8, {ops::kMqaKvGroups, c}),
            });
        } else {
            gdp_state_.push_back(allocate(DType::FP32, {kGdpKeyDim, kGdpValueDim, kGdpHeads}));
            conv_state_.push_back(
                allocate(DType::BF16, {Geometry::gdp_conv_channels, kConvHistory}));
        }
    }
    reset(nullptr);
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
}

void Forward::reset(cudaStream_t stream) {
    for (const Tensor& state : gdp_state_) {
        CUDA_CHECK(cudaMemsetAsync(state.data, 0, state.bytes(), stream));
    }
    for (const Tensor& state : conv_state_) {
        CUDA_CHECK(cudaMemsetAsync(state.data, 0, state.bytes(), stream));
    }
    position_ = 0;
}

Forward::Activations Forward::columns(std::int32_t tokens) const {
    Activations a;
    // Each activation's token column is its last dimension.
    const auto cut   = [tokens](const Tensor& full, int dim) { return full.slice(dim, 0, tokens); };
    a.token_ids      = cut(full_.token_ids, 0);
    a.embedded       = cut(full_.embedded, 1);
    a.streams        = cut(full_.streams, 2);
    a.x_mix          = cut(full_.x_mix, 1);
    a.x_shortcut     = cut(full_.x_shortcut, 1);
    a.x_ffn          = cut(full_.x_ffn, 1);
    a.mixer_update   = cut(full_.mixer_update, 1);
    a.ffn_update     = cut(full_.ffn_update, 1);
    a.routed         = cut(full_.routed, 1);
    a.hidden         = cut(full_.hidden, 1);
    a.gdp_qkv        = cut(full_.gdp_qkv, 1);
    a.gdp_projection = cut(full_.gdp_projection, 1);
    a.gdp_query      = cut(full_.gdp_query, 1);
    a.gdp_key        = cut(full_.gdp_key, 1);
    a.gdp_value      = cut(full_.gdp_value, 1);
    a.gdp_decay      = cut(full_.gdp_decay, 1);
    a.gdp_beta       = cut(full_.gdp_beta, 2);
    a.gdp_out        = cut(full_.gdp_out, 2);
    a.gdp_normed     = cut(full_.gdp_normed, 1);
    a.attention_query = cut(full_.attention_query, 2);
    a.attention_kv    = cut(full_.attention_kv, 1);
    a.attention_out   = cut(full_.attention_out, 1);
    a.dense_hidden    = cut(full_.dense_hidden, 1);
    a.router_logits   = cut(full_.router_logits, 1);
    a.expert_ids      = cut(full_.expert_ids, 1);
    a.route_weights   = cut(full_.route_weights, 1);
    a.latent          = cut(full_.latent, 1);
    a.latent_mixed    = cut(full_.latent_mixed, 1);
    a.latent_normed   = cut(full_.latent_normed, 1);
    return a;
}

void Forward::gdp_mixer(const GdpWeights& w, std::int32_t gdp_index, Activations& a,
                        cudaStream_t stream) {
    const auto g = static_cast<std::size_t>(gdp_index);
    ops::linear(a.x_mix, w.query_key_value, a.gdp_qkv, stream);
    ops::linear(a.x_mix, w.gate_decay_beta, a.gdp_projection, stream);
    ops::causal_conv1d_silu_split(a.gdp_qkv, w.convolution, conv_state_.at(g), a.gdp_query,
                                  a.gdp_key, a.gdp_value, stream);
    ops::gdp_gating(a.gdp_projection, w.a_log, w.dt_bias, a.gdp_decay, a.gdp_beta, stream);
    const std::int32_t t = a.x_mix.ne[1];
    const Tensor query(a.gdp_query.data, DType::BF16, {kGdpKeyDim, kGdpHeads, t});
    const Tensor key(a.gdp_key.data, DType::BF16, {kGdpKeyDim, kGdpUpdates, kGdpHeads, t});
    const Tensor value(a.gdp_value.data, DType::BF16, {kGdpValueDim, kGdpUpdates, kGdpHeads, t});
    ops::gated_delta_product(query, key, value, a.gdp_decay, a.gdp_beta, gdp_state_.at(g),
                             a.gdp_out, stream);
    ops::gdp_gated_norm(a.gdp_out, a.gdp_projection, w.output_norm, a.gdp_normed, stream);
    ops::linear(a.gdp_normed, w.output, a.mixer_update, stream);
}

void Forward::attention_mixer(const AttentionWeights& w, std::int32_t attention_index,
                              std::int32_t first_position, Activations& a, cudaStream_t stream) {
    ops::MqaFp8Cache& cache = kv_cache_.at(static_cast<std::size_t>(attention_index));
    const std::int32_t t    = a.x_mix.ne[1];
    Tensor query(a.attention_query.data, DType::BF16, {Geometry::attention_query_rows, t});
    ops::linear(a.x_mix, w.query, query, stream);
    ops::linear(a.x_mix, w.key_value, a.attention_kv, stream);
    ops::mqa_fp8_kv_append(a.attention_kv, first_position, cache, stream);
    Tensor heads(a.attention_out.data, DType::BF16, {ops::kMqaHeadDim, ops::kMqaHeads, t});
    ops::mqa_fp8_attention(a.attention_query, cache, first_position, heads, workspace_, stream);
    ops::linear(a.attention_out, w.output, a.mixer_update, stream);
}

void Forward::relu_ffn(const ReluFfnWeights& w, const Tensor& x, Tensor& hidden, Tensor& update,
                       cudaStream_t stream) {
    Tensor h(hidden.data, DType::BF16, {w.up.n, x.ne[1]});
    ops::linear(x, w.up, h, stream);
    ops::clamped_relu2(h, stream);
    ops::linear(h, w.down, update, stream);
}

void Forward::route(const MoeWeights& w, Activations& a, cudaStream_t stream) {
    const std::int32_t t = a.x_shortcut.ne[1];
    ops::bf16_projection(a.x_shortcut, w.router, a.router_logits, stream);
    Tensor no_shared_scale;
    ops::moe_route(a.router_logits, w.router_bias, a.expert_ids, a.route_weights, no_shared_scale,
                   Tensor(), 1, stream);
    const std::size_t id_bytes =
        sizeof(std::int32_t) * static_cast<std::size_t>(kMoe.top_k) * static_cast<std::size_t>(t);
    CUDA_CHECK(cudaEventRecord(routed_.get(), stream));
    CUDA_CHECK(cudaStreamWaitEvent(control_.get(), routed_.get(), 0));
    CUDA_CHECK(cudaMemcpyAsync(host_expert_ids_.data(), a.expert_ids.data, id_bytes,
                               cudaMemcpyDeviceToHost, control_.get()));
    CUDA_CHECK(cudaEventRecord(ids_ready_.get(), control_.get()));
    ops::linear(a.x_shortcut, w.latent_down, a.latent, stream);
}

void Forward::routed_experts(const MoeWeights& w, std::int32_t moe_index, Activations& a,
                             cudaStream_t stream) {
    const std::int32_t t = a.latent.ne[1];
    CUDA_CHECK(cudaEventSynchronize(ids_ready_.get()));
    const std::span<const std::int32_t> ids(
        static_cast<const std::int32_t*>(host_expert_ids_.data()),
        static_cast<std::size_t>(kMoe.top_k) * static_cast<std::size_t>(t));
    const PreparedExperts prepared = experts_.prepare(moe_index, ids, t, stream, control_.get());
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
                     ops::MoeActivationProfile::A16, a.latent_mixed, workspace_, stream,
                     prepared.deferral_or_null());
    ops::rmsnorm(a.latent_mixed, w.latent_norm, Geometry::norm_eps, false, a.latent_normed, stream);
    ops::linear(a.latent_normed, w.latent_up, a.routed, stream);
}

Tensor Forward::run(std::span<const std::int32_t> tokens, cudaStream_t stream) {
    const auto t = static_cast<std::int64_t>(tokens.size());
    if (t < 1 || t > max_tokens_) {
        throw std::invalid_argument("mistral5 forward: " + std::to_string(t) +
                                    " tokens outside [1, " + std::to_string(max_tokens_) + "]");
    }
    if (position_ + t > max_context_) {
        throw std::invalid_argument("mistral5 forward: position " + std::to_string(position_) +
                                    " + " + std::to_string(t) + " tokens exceeds the context of " +
                                    std::to_string(max_context_));
    }
    for (const std::int32_t token : tokens) {
        if (token < 0 || token >= Geometry::vocab_rows) {
            throw std::invalid_argument("mistral5 forward: token id " + std::to_string(token) +
                                        " outside the vocabulary");
        }
    }
    Activations a = columns(static_cast<std::int32_t>(t));
    CUDA_CHECK(cudaMemcpyAsync(a.token_ids.data, tokens.data(), tokens.size_bytes(),
                               cudaMemcpyHostToDevice, stream));
    ops::embedding(a.token_ids, model_.embedding, a.embedded, stream);
    ops::wide_residual_broadcast(a.embedded, a.streams, stream);

    std::int32_t gdp_index       = 0;
    std::int32_t attention_index = 0;
    std::int32_t moe_index       = 0;
    for (std::int32_t block = 0; block < Geometry::blocks; ++block) {
        const BlockWeights& w = model_.blocks.at(static_cast<std::size_t>(block));
        const FfnKind ffn     = Geometry::ffn(block);
        ops::wide_residual_read(a.streams, w.mixer_read.logits, w.mixer_read.norm, a.x_mix, stream);
        // The router reads the block-start streams (the shortcut), so the routed set is known
        // before the mixer runs.
        if (ffn == FfnKind::Moe) {
            ops::wide_residual_read(a.streams, w.moe.shortcut_read.logits, w.moe.shortcut_read.norm,
                                    a.x_shortcut, stream);
            route(w.moe, a, stream);
        }
        if (Geometry::is_attention(block)) {
            attention_mixer(w.attention, attention_index++, position_, a, stream);
        } else {
            gdp_mixer(w.gdp, gdp_index++, a, stream);
        }
        ops::wide_residual_write(a.streams, a.mixer_update, Tensor(), w.mixer_write.write_logits,
                                 w.mixer_write.retention_logits, a.streams, stream);
        if (ffn == FfnKind::None) { continue; }
        ops::wide_residual_read(a.streams, w.ffn_read.logits, w.ffn_read.norm, a.x_ffn, stream);
        if (ffn == FfnKind::Dense) {
            relu_ffn(w.dense, a.x_ffn, a.dense_hidden, a.ffn_update, stream);
            ops::wide_residual_write(a.streams, a.ffn_update, Tensor(), w.ffn_write.write_logits,
                                     w.ffn_write.retention_logits, a.streams, stream);
        } else {
            relu_ffn(w.moe.shared, a.x_ffn, a.dense_hidden, a.ffn_update, stream);
            routed_experts(w.moe, moe_index++, a, stream);
            ops::wide_residual_write(a.streams, a.routed, a.ffn_update, w.ffn_write.write_logits,
                                     w.ffn_write.retention_logits, a.streams, stream);
        }
    }
    ops::wide_residual_read(a.streams, model_.final_read.logits, model_.final_read.norm, a.hidden,
                            stream);
    position_ += static_cast<std::int32_t>(t);
    return a.hidden;
}

void Forward::logits(const Tensor& hidden, Tensor& logits, cudaStream_t stream) const {
    ops::bf16_projection(hidden, model_.head, logits, stream);
}

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
