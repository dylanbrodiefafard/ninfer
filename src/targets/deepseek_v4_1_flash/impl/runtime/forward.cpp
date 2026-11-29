#include "targets/deepseek_v4_1_flash/impl/runtime/forward.h"

#include "core/device.h"
#include "core/layout.h"
#include "ninfer/ops/bf16_projection.h"
#include "ninfer/ops/clamped_swiglu.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/engram.h"
#include "ninfer/ops/grouped_linear.h"
#include "ninfer/ops/iq_clamped_experts.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_pair.h"
#include "ninfer/ops/mhc.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/sparse_mqa.h"
#include "ninfer/ops/sqrt_softplus_route.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash {
namespace {

constexpr std::int32_t kCopies    = ops::kMhcCopies;
constexpr std::int32_t kWindowRow = 528;
constexpr std::int32_t kCombMixes = kCopies * kCopies;

// The workspace layout for T columns and H head columns: persistent buffers, then one region
// shared by the phase buffers (each phase's scope restores the cursor).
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

template <class Allocator>
ForwardBuffers layout(Allocator& a, std::int32_t t, std::int32_t h, std::size_t attention_ops) {
    ForwardBuffers b;
    b.token_ids       = a.alloc(DType::I32, {t});
    b.positions       = a.alloc(DType::I32, {t});
    b.lanes           = a.alloc(DType::I32, {t});
    b.commit_column   = a.alloc(DType::I32, {1});
    b.engram_rows[0]  = a.alloc(DType::U8, {ops::kEngramRowsPerColumn * ops::kEngramRowBytes, t});
    b.engram_rows[1]  = a.alloc(DType::U8, {ops::kEngramRowsPerColumn * ops::kEngramRowBytes, t});
    b.residual        = a.alloc(DType::FP32, {kHidden, kCopies, t});
    b.first_pre       = a.alloc(DType::FP32, {kCopies, t});
    b.attention_pre   = a.alloc(DType::FP32, {kCopies, t});
    b.attention_post  = a.alloc(DType::FP32, {kCopies, t});
    b.attention_comb  = a.alloc(DType::FP32, {kCombMixes, t});
    b.ffn_pre         = a.alloc(DType::FP32, {kCopies, t});
    b.ffn_post        = a.alloc(DType::FP32, {kCopies, t});
    b.ffn_comb        = a.alloc(DType::FP32, {kCombMixes, t});
    b.attention_input = a.alloc(DType::BF16, {kHidden, t});
    b.attention_input_i8 = ops::allocate_i8g32_activation(a, kHidden, t);
    b.ffn_input          = a.alloc(DType::BF16, {kHidden, t});
    b.ffn_input_i8       = ops::allocate_i8g32_activation(a, kHidden, t);
    b.head_input_i8      = ops::allocate_i8g32_activation(a, kHidden, t);
    b.topk               = a.alloc(DType::I32, {ops::kIndexTopK, t});
    b.pool               = a.alloc(DType::I32, {ops::kCandidateBlocks, t});
    b.route_ids = a.alloc(DType::I32, {static_cast<std::int32_t>(route_elements(t) * kLayers)});
    {
        const auto phase = a.scope();
        b.q_a            = a.alloc(DType::FP32, {kQueryRank, t});
        b.kv             = a.alloc(DType::FP32, {kKvDim, t});
        b.query_rank_i8  = ops::allocate_i8g32_activation(a, kQueryRank, t);
        b.query_rank     = a.alloc(DType::BF16, {kQueryRank, t});
        b.query          = a.alloc(DType::BF16, {ops::kSparseMqaHeadDim, ops::kSparseMqaHeads, t});
        b.compressor_kv  = a.alloc(DType::FP32, {kKvDim, t});
        b.compressor_score    = a.alloc(DType::FP32, {kKvDim, t});
        b.index_query         = a.alloc(DType::FP32, {kIndexDim, ops::kIndexHeads, t});
        b.index_weights       = a.alloc(DType::FP32, {ops::kIndexHeads, t});
        b.attention_output_i8 = ops::allocate_i8g32_activation(a, kQueryDim, t);
        b.output_latent       = a.alloc(DType::FP32, {kOutputLatent, t});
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
        b.expert_workspace = a.alloc_bytes(ops::iq_clamped_experts_workspace_capacity_bytes(t));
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
        const auto phase = a.scope();
        b.logits         = a.alloc(DType::FP32, {kVocab, h});
    }
    return b;
}

std::size_t layout_bytes(std::int32_t t, std::int32_t h, std::size_t attention_ops) {
    WorkspaceLayoutBuilder builder;
    static_cast<void>(layout(builder, t, h, attention_ops));
    return builder.peak_bytes();
}

// The first `t` columns of a workspace tensor; its last dimension `dim` is the column dimension
// (every buffer above is allocated with its full shape, so `dim` is that shape's rank minus one).
Tensor columns(const Tensor& tensor, int dim, std::int32_t t) { return tensor.slice(dim, 0, t); }

ops::I8G32Activation columns(const ops::I8G32Activation& activation, std::int32_t t) {
    return ops::i8g32_activation_columns(activation, 0, t);
}

} // namespace

Forward::Forward(const ModelView& model, const ExpertPlacement& experts, State& state,
                 std::int32_t max_tokens, std::int32_t head_columns)
    : model_(model), experts_(experts), state_(state), max_tokens_(max_tokens),
      head_columns_(head_columns), arena_(workspace_bytes(state, max_tokens, head_columns)) {
    if (max_tokens < 1 || max_tokens > kMaxForwardTokens || head_columns < 1 ||
        head_columns > max_tokens) {
        throw std::invalid_argument("DeepSeek forward: invalid token or head column bound");
    }
    buffers_ =
        layout(arena_, max_tokens, head_columns, attention_op_workspace_bytes(state, max_tokens));
    // The read of the embedding takes copy 0 of the four identical copies.
    std::vector<float> first(static_cast<std::size_t>(kCopies) * max_tokens, 0.0F);
    for (std::int32_t t = 0; t < max_tokens; ++t) {
        first[static_cast<std::size_t>(kCopies) * t] = 1.0F;
    }
    CUDA_CHECK(cudaMemcpy(buffers_.first_pre.data, first.data(), first.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
}

std::size_t Forward::workspace_bytes(State& state, std::int32_t max_tokens,
                                     std::int32_t head_columns) {
    return layout_bytes(max_tokens, head_columns, attention_op_workspace_bytes(state, max_tokens));
}

std::int64_t Forward::route_stride() const noexcept { return route_elements(max_tokens_); }

void Forward::layers(std::int32_t tokens, std::int32_t lane, std::int32_t start, WindowWrite window,
                     cudaStream_t stream) {
    const std::int32_t t = tokens;
    if (t < 1 || t > max_tokens_ || (window == WindowWrite::Append && t > ops::kSparseMqaWindow)) {
        throw std::invalid_argument("DeepSeek forward: column count outside the workspace");
    }
    ForwardBuffers& b                       = buffers_;
    last_tokens_                            = t;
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
    ops::SwaStaging staging{columns(b.window_staging, 1, t), start};

    // Embedding, replicated into the four copies, and the first attention read.
    {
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

    for (std::int32_t layer = 0; layer < kLayers; ++layer) {
        const LayerWeights& w    = model_.layers.at(static_cast<std::size_t>(layer));
        const ops::TailRope rope = tail_rope(layer);
        const std::int32_t ratio = compress_ratio(layer);

        // Engram injection, fused with the attention read of the updated residual (the read
        // uses the previous layer's FFN pre mix).
        if (const std::int32_t e = engram_index(layer); e >= 0) {
            ops::I8G32Activation input = columns(b.engram_input_i8, t);
            Tensor kv                  = columns(b.engram_kv, 1, t);
            ops::engram_activation(columns(b.engram_rows.at(static_cast<std::size_t>(e)), 1, t),
                                   input, stream);
            ops::linear(input, w.engram.kv, kv, stream);
            const ops::MhcRead read{f_pre, w.attention_norm, &attention_input, &attention_input_i8};
            ops::engram_gate_inject(kv, w.engram.gate, x, &read, stream);
        }
        ops::mhc_coefficients(x, w.hc_attention.fn, w.hc_attention.scale, w.hc_attention.base,
                              a_pre, a_post, a_comb, stream);

        // Attention.
        Tensor q_a = columns(b.q_a, 1, t);
        Tensor kv  = columns(b.kv, 1, t);
        ops::linear_pair(attention_input_i8, w.q_a, w.kv, q_a, kv, stream);
        ops::I8G32Activation query_rank_i8 = columns(b.query_rank_i8, t);
        Tensor query_rank                  = columns(b.query_rank, 1, t);
        ops::rmsnorm_i8g32(q_a, w.q_a_norm, kRmsEpsilon, &query_rank_i8, &query_rank, stream);
        Tensor query      = columns(b.query, 2, t);
        Tensor query_flat = query.view({kQueryDim, t});
        ops::linear(query_rank_i8, w.q_b, query_flat, stream);
        ops::SwaRing& ring = state_.ring(layer);
        if (window == WindowWrite::Append) {
            ops::swa_kv_append(kv, w.kv_norm, positions, lanes, rope, ring, stream);
        } else {
            ops::swa_kv_stage(kv, w.kv_norm, positions, rope, staging, stream);
        }
        DeviceArena attention_workspace(b.attention_workspace);
        ops::SparseMqaSelection selection{};
        if (ratio != 0) {
            const std::int32_t source          = kv_source_index(layer);
            ops::CompressedKvState& compressed = state_.compressed(source);
            if (is_kv_source(layer)) {
                Tensor ckv   = columns(b.compressor_kv, 1, t);
                Tensor score = columns(b.compressor_score, 1, t);
                ops::bf16_projection(attention_input, w.compressor.kv, ckv, stream);
                if (ratio == 2) {
                    ops::bf16_projection(attention_input, w.compressor.gate, score, stream);
                    ops::kv_compress(ckv, score, state_.pending(source), w.compressor.norm,
                                     w.compressor.index_key, w.compressor.index_key_norm, positions,
                                     lanes, rope, compressed, stream);
                    // The half-group the next forward completes: the last column, when its
                    // position is even.
                    ops::kv_compress_commit(ckv, score, positions, lanes, b.commit_column,
                                            state_.pending(source), stream);
                } else {
                    ops::kv_compress(ckv, Tensor(), Tensor(), w.compressor.norm,
                                     w.compressor.index_key, w.compressor.index_key_norm, positions,
                                     lanes, rope, compressed, stream);
                }
            }
            if (is_index_layer(layer)) {
                Tensor index_query   = columns(b.index_query, 2, t);
                Tensor index_flat    = index_query.view({kIndexQueryDim, t});
                Tensor index_weights = columns(b.index_weights, 1, t);
                ops::bf16_projection(query_rank, w.indexer.query_b, index_flat, stream);
                ops::bf16_projection(attention_input, w.indexer.head_weights, index_weights,
                                     stream);
                const ops::IndexSelectMode mode = index_mode(layer);
                Tensor pool_out = mode == ops::IndexSelectMode::FullWithPool ? pool : Tensor();
                ops::index_select(index_query, index_weights, positions, lanes, compressed, rope,
                                  mode, mode == ops::IndexSelectMode::PoolMasked ? pool : Tensor(),
                                  topk, pool_out, attention_workspace, stream);
            }
            selection = ops::SparseMqaSelection{&compressed, topk};
        }
        ops::I8G32Activation attention_output = columns(b.attention_output_i8, t);
        ops::sparse_mqa_attention(query, positions, lanes, ring,
                                  window == WindowWrite::Stage ? &staging : nullptr,
                                  ratio != 0 ? &selection : nullptr, w.sinks, rope,
                                  attention_output, attention_workspace, stream);
        if (window == WindowWrite::Stage) { ops::swa_ring_commit(staging, t, lane, ring, stream); }
        Tensor latent                  = columns(b.output_latent, 1, t);
        ops::I8G32Activation latent_i8 = columns(b.output_latent_i8, t);
        ops::grouped_linear(attention_output, w.output_a, kOutputGroups, latent, stream);
        ops::i8g32_quantize(latent, latent_i8, stream);
        Tensor attention = columns(b.attention_output, 1, t);
        ops::linear(latent_i8, w.output_b, attention, stream);
        const ops::MhcRead ffn_read{a_pre, w.ffn_norm, &ffn_input, &ffn_input_i8};
        ops::mhc_write(attention, x, a_post, a_comb, x, &ffn_read, stream);
        ops::mhc_coefficients(x, w.hc_ffn.fn, w.hc_ffn.scale, w.hc_ffn.base, f_pre, f_post, f_comb,
                              stream);

        // Router, shared expert and routed experts.
        Tensor logits  = columns(b.router_logits, 1, t);
        Tensor weights = columns(b.route_weights, 1, t);
        Tensor ids(static_cast<std::int32_t*>(b.route_ids.data) +
                       static_cast<std::ptrdiff_t>(layer) * route_stride(),
                   DType::I32, {kRoutes, t});
        ops::bf16_projection(ffn_input, w.router_gate, logits, stream);
        ops::sqrt_softplus_route(logits, w.router_bias, kRouteScale, ids, weights, stream);
        Tensor gate = columns(b.shared_gate, 1, t);
        Tensor up   = columns(b.shared_up, 1, t);
        ops::linear_pair(ffn_input_i8, w.shared_gate, w.shared_up, gate, up, stream);
        ops::I8G32Activation hidden = columns(b.shared_hidden_i8, t);
        ops::clamped_swiglu_i8g32(gate, up, hidden, stream);
        Tensor shared = columns(b.shared_output, 1, t);
        ops::linear(hidden, w.shared_down, shared, stream);
        Tensor routed = columns(b.routed_output, 1, t);
        DeviceArena expert_workspace(b.expert_workspace);
        ops::iq_clamped_experts(ffn_input_i8, ids, weights, experts_.table(layer), nullptr, routed,
                                expert_workspace, stream);
        ops::residual_add(shared, routed, stream);

        // The FFN write, fused with the next read: the next layer's attention input, or the head
        // input after the last layer. An Engram layer reads after its injection instead.
        const std::int32_t next = layer + 1;
        if (next == kLayers) {
            const ops::MhcRead read{f_pre, model_.output_norm, nullptr, &head_input_i8};
            ops::mhc_write(routed, x, f_post, f_comb, x, &read, stream);
        } else if (engram_index(next) >= 0) {
            ops::mhc_write(routed, x, f_post, f_comb, x, nullptr, stream);
        } else {
            const ops::MhcRead read{f_pre,
                                    model_.layers.at(static_cast<std::size_t>(next)).attention_norm,
                                    &attention_input, &attention_input_i8};
            ops::mhc_write(routed, x, f_post, f_comb, x, &read, stream);
        }
    }
}

void Forward::head(std::int32_t first, std::int32_t count, cudaStream_t stream) {
    if (first < 0 || count < 1 || count > head_columns_ || first > last_tokens_ - count) {
        throw std::invalid_argument("DeepSeek forward: head columns outside the workspace");
    }
    Tensor logits = columns(buffers_.logits, 1, count);
    ops::linear(ops::i8g32_activation_columns(buffers_.head_input_i8, first, count), model_.head,
                logits, stream);
}

} // namespace ninfer::targets::deepseek_v4_1_flash
