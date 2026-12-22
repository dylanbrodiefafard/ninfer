#include "targets/deepseek_v4_1_flash/impl/runtime/dspark.h"

#include "core/device.h"
#include "core/layout.h"
#include "ninfer/ops/bf16_projection.h"
#include "ninfer/ops/clamped_swiglu.h"
#include "ninfer/ops/dspark_draft_sample.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/grouped_linear.h"
#include "ninfer/ops/iq_clamped_experts.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_pair.h"
#include "ninfer/ops/mhc.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/sqrt_softplus_route.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash {
namespace {

constexpr std::int32_t kCopies     = ops::kMhcCopies;
constexpr std::int32_t kCombMixes  = kCopies * kCopies;
constexpr std::int32_t kWindowRow  = 528;
constexpr std::int32_t kBlockInput = 4; // token, position, lane, window end
constexpr std::size_t kRingBytes   = static_cast<std::size_t>(kWindowRow) * ops::kSwaRingSlots;
constexpr ops::TailRope kRope      = ops::TailRope::Theta10000;

// Words per row of the I32 input blocks: `words` rounded up to whole 16-byte units, so every
// row view starts 16-byte aligned, as the Ops reading them (swa_kv_append,
// sparse_mqa_block_attention, dspark_draft_sample) require at any lane count.
constexpr std::int32_t aligned_row_words(std::int32_t words) noexcept {
    return (words + 3) / 4 * 4;
}

std::int32_t checked_lanes(std::int32_t lanes) {
    if (lanes < 1 || lanes > ops::kDsparkMaxBatch) {
        throw std::invalid_argument("DSpark: lanes must be in [1," +
                                    std::to_string(ops::kDsparkMaxBatch) + "]");
    }
    return lanes;
}

const DsparkWeights& companion(const ModelView& model) {
    if (!model.dspark) {
        throw std::invalid_argument("DSpark: the artifact has no dspark/ companion");
    }
    return *model.dspark;
}

Tensor columns(const Tensor& tensor, int dim, std::int32_t t) { return tensor.slice(dim, 0, t); }

ops::I8G32Activation columns(const ops::I8G32Activation& activation, std::int32_t t) {
    return ops::i8g32_activation_columns(activation, 0, t);
}

} // namespace

template <class Allocator>
Dspark::Work Dspark::layout(Allocator& a, std::int32_t lanes, DsparkBuffers& buffers) {
    const std::int32_t t = kDsparkBlock * lanes;
    const std::int32_t k = kDsparkBlock;
    const std::int32_t c = ops::kDsparkCandidates;
    buffers.inputs       = a.alloc(DType::I32, {aligned_row_words(t), kBlockInput});
    buffers.row_inputs   = a.alloc(DType::I32, {aligned_row_words(lanes), 2});
    buffers.drafts       = a.alloc(DType::I32, {k, lanes});
    buffers.selector_ids = a.alloc(DType::I32, {c, k, lanes});
    buffers.selector_q   = a.alloc(DType::FP32, {c, k, lanes});
    buffers.confidence   = a.alloc(DType::FP32, {k, lanes});

    Work w;
    w.residual            = a.alloc(DType::FP32, {kHidden, kCopies, t});
    w.first_pre           = a.alloc(DType::FP32, {kCopies, t});
    w.a_pre               = a.alloc(DType::FP32, {kCopies, t});
    w.a_post              = a.alloc(DType::FP32, {kCopies, t});
    w.a_comb              = a.alloc(DType::FP32, {kCombMixes, t});
    w.f_pre               = a.alloc(DType::FP32, {kCopies, t});
    w.f_post              = a.alloc(DType::FP32, {kCopies, t});
    w.f_comb              = a.alloc(DType::FP32, {kCombMixes, t});
    w.attention_input_i8  = ops::allocate_i8g32_activation(a, kHidden, t);
    w.ffn_input           = a.alloc(DType::BF16, {kHidden, t});
    w.ffn_input_i8        = ops::allocate_i8g32_activation(a, kHidden, t);
    w.head_input_i8       = ops::allocate_i8g32_activation(a, kHidden, t);
    w.q_a                 = a.alloc(DType::FP32, {kQueryRank, t});
    w.kv                  = a.alloc(DType::FP32, {kKvDim, t});
    w.query_rank_i8       = ops::allocate_i8g32_activation(a, kQueryRank, t);
    w.query               = a.alloc(DType::BF16, {ops::kSparseMqaHeadDim, ops::kSparseMqaHeads, t});
    w.attention_output_i8 = ops::allocate_i8g32_activation(a, kQueryDim, t);
    w.latent              = a.alloc(DType::FP32, {kOutputLatent, t});
    w.latent_i8           = ops::allocate_i8g32_activation(a, kOutputLatent, t);
    w.attention           = a.alloc(DType::FP32, {kHidden, t});
    w.router_logits       = a.alloc(DType::FP32, {kDsparkExperts, t});
    w.route_ids           = a.alloc(DType::I32, {kDsparkRoutes, t});
    w.route_weights       = a.alloc(DType::FP32, {kDsparkRoutes, t});
    w.shared_gate         = a.alloc(DType::FP32, {kIntermediate, t});
    w.shared_up           = a.alloc(DType::FP32, {kIntermediate, t});
    w.shared_hidden_i8    = ops::allocate_i8g32_activation(a, kIntermediate, t);
    w.shared_output       = a.alloc(DType::FP32, {kHidden, t});
    w.routed_output       = a.alloc(DType::FP32, {kHidden, t});
    w.embedding           = a.alloc(DType::FP32, {kHidden, t});
    w.head_logits         = a.alloc(DType::FP32, {kVocab, kDsparkBlock, lanes});
    // The split choice depends on the column count, so the bound is the largest over every
    // draft of 1..lanes rows.
    std::size_t layer_bytes  = 256;
    std::size_t sample_bytes = 256;
    for (std::int32_t rows = 1; rows <= lanes; ++rows) {
        const std::int32_t columns = kDsparkBlock * rows;
        layer_bytes =
            std::max({layer_bytes, ops::sparse_mqa_block_attention_workspace_bytes(columns),
                      ops::mhc_coefficients_workspace_capacity_bytes(columns, columns)});
        sample_bytes = std::max(sample_bytes, ops::dspark_draft_sample_workspace_bytes(rows));
    }
    w.layer_workspace  = a.alloc_bytes(layer_bytes);
    w.expert_workspace = a.alloc_bytes(
        ops::iq_clamped_experts_workspace_capacity_bytes(ops::IqExpertRouting::Dspark, t));
    w.sample_workspace = a.alloc_bytes(sample_bytes);
    w.features_i8 = ops::allocate_i8g32_activation(a, kDsparkFeatureWidth, kDsparkProjectColumns);
    w.main_x      = a.alloc(DType::FP32, {kHidden, kDsparkProjectColumns});
    w.main_x_i8   = ops::allocate_i8g32_activation(a, kHidden, kDsparkProjectColumns);
    w.project_kv  = a.alloc(DType::FP32, {kKvDim, kDsparkProjectColumns});
    return w;
}

std::size_t Dspark::workspace_bytes(std::int32_t lanes) {
    WorkspaceLayoutBuilder builder;
    DsparkBuffers buffers;
    static_cast<void>(layout(builder, lanes, buffers));
    return builder.peak_bytes();
}

std::size_t Dspark::device_bytes(std::int32_t lanes) {
    return workspace_bytes(lanes) +
           2 * kDsparkStages * kRingBytes * static_cast<std::size_t>(lanes);
}

Dspark::Dspark(const ModelView& model, const ExpertPlacement& experts, std::int32_t lanes)
    : model_(model), weights_(companion(model)), experts_(experts), lanes_(checked_lanes(lanes)),
      // The live rings, then the checkpoint image.
      rings_storage_(2 * kDsparkStages * kRingBytes * static_cast<std::size_t>(lanes)),
      arena_(workspace_bytes(lanes)) {
    auto* slot = static_cast<std::byte*>(rings_storage_.p);
    for (ops::SwaRing& ring : rings_) {
        ring.rows = Tensor(slot, DType::U8, {kWindowRow, ops::kSwaRingSlots, lanes});
        slot += kRingBytes * static_cast<std::size_t>(lanes);
    }
    work_              = layout(arena_, lanes, buffers_);
    DsparkBuffers& b   = buffers_;
    const auto t       = static_cast<std::ptrdiff_t>(kDsparkBlock) * lanes;
    const auto pitch   = static_cast<std::ptrdiff_t>(b.inputs.ne[0]);
    auto* words        = static_cast<std::int32_t*>(b.inputs.data);
    b.token_ids        = Tensor(words, DType::I32, {static_cast<std::int32_t>(t)});
    b.positions        = Tensor(words + pitch, DType::I32, {static_cast<std::int32_t>(t)});
    b.lanes            = Tensor(words + 2 * pitch, DType::I32, {static_cast<std::int32_t>(t)});
    b.window_ends      = Tensor(words + 3 * pitch, DType::I32, {static_cast<std::int32_t>(t)});
    auto* rows         = static_cast<std::int32_t*>(b.row_inputs.data);
    b.anchors          = Tensor(rows, DType::I32, {lanes});
    b.anchor_positions = Tensor(rows + b.row_inputs.ne[0], DType::I32, {lanes});
    // Stage 0 reads copy 0 of the four identical embedding copies (the identity pre mix).
    std::vector<float> first(static_cast<std::size_t>(kCopies) * static_cast<std::size_t>(t), 0.0F);
    for (std::ptrdiff_t c = 0; c < t; ++c) { first[static_cast<std::size_t>(kCopies * c)] = 1.0F; }
    CUDA_CHECK(cudaMemcpy(work_.first_pre.data, first.data(), first.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
}

void Dspark::copy_rings(SlotImage to, std::int32_t to_lane, SlotImage from, std::int32_t from_lane,
                        cudaStream_t stream) {
    if (to_lane < 0 || to_lane >= lanes_ || from_lane < 0 || from_lane >= lanes_ ||
        (to == from && to_lane == from_lane)) {
        throw std::invalid_argument("DSpark: a ring copy needs two distinct lane images");
    }
    // Each stage's ring holds the lanes' blocks consecutively, so a lane's blocks are one
    // strided copy across the stages; the checkpoint image follows the live one.
    const std::size_t pitch = kRingBytes * static_cast<std::size_t>(lanes_);
    auto* base              = static_cast<std::byte*>(rings_storage_.p);
    const auto image_base   = [&](SlotImage image) {
        return base + (image == SlotImage::Checkpoint ? kDsparkStages * pitch : 0);
    };
    CUDA_CHECK(
        cudaMemcpy2DAsync(image_base(to) + kRingBytes * static_cast<std::size_t>(to_lane), pitch,
                          image_base(from) + kRingBytes * static_cast<std::size_t>(from_lane),
                          pitch, kRingBytes, kDsparkStages, cudaMemcpyDeviceToDevice, stream));
}

std::size_t Dspark::lane_ring_bytes() noexcept { return kDsparkStages * kRingBytes; }

void Dspark::save_rings(SlotImage image, std::int32_t lane, void* host, cudaStream_t stream) const {
    if (lane < 0 || lane >= lanes_) { throw std::invalid_argument("DSpark: bad lane"); }
    const std::size_t pitch = kRingBytes * static_cast<std::size_t>(lanes_);
    const auto* base        = static_cast<const std::byte*>(rings_storage_.p) +
                              (image == SlotImage::Checkpoint ? kDsparkStages * pitch : 0);
    CUDA_CHECK(cudaMemcpy2DAsync(host, kRingBytes,
                                 base + kRingBytes * static_cast<std::size_t>(lane), pitch,
                                 kRingBytes, kDsparkStages, cudaMemcpyDeviceToHost, stream));
}

void Dspark::load_rings(SlotImage image, std::int32_t lane, const void* host, cudaStream_t stream) {
    if (lane < 0 || lane >= lanes_) { throw std::invalid_argument("DSpark: bad lane"); }
    const std::size_t pitch = kRingBytes * static_cast<std::size_t>(lanes_);
    auto* base              = static_cast<std::byte*>(rings_storage_.p) +
                              (image == SlotImage::Checkpoint ? kDsparkStages * pitch : 0);
    CUDA_CHECK(cudaMemcpy2DAsync(base + kRingBytes * static_cast<std::size_t>(lane), pitch, host,
                                 kRingBytes, kRingBytes, kDsparkStages, cudaMemcpyHostToDevice,
                                 stream));
}

void Dspark::project(const Tensor& features, const Tensor& positions, const Tensor& lanes,
                     cudaStream_t stream) {
    const std::int32_t n = features.ne[1];
    if (n < 1 || n > kDsparkProjectColumns || features.ne[0] != kDsparkFeatureWidth ||
        positions.ne[0] != n || lanes.ne[0] != n) {
        throw std::invalid_argument("DSpark: ring projection of 1..132 feature columns");
    }
    Work& w                          = work_;
    ops::I8G32Activation features_i8 = columns(w.features_i8, n);
    ops::i8g32_quantize(features, features_i8, stream);
    Tensor main_x = columns(w.main_x, 1, n);
    ops::linear(features_i8, weights_.main_proj, main_x, stream);
    ops::I8G32Activation main_x_i8 = columns(w.main_x_i8, n);
    ops::rmsnorm_i8g32(main_x, weights_.main_norm, kRmsEpsilon, &main_x_i8, nullptr, stream);
    Tensor kv = columns(w.project_kv, 1, n);
    for (std::int32_t s = 0; s < kDsparkStages; ++s) {
        const DsparkStageWeights& stage = weights_.stages.at(static_cast<std::size_t>(s));
        ops::linear(main_x_i8, stage.kv, kv, stream);
        ops::swa_kv_append(kv, stage.kv_norm, positions, lanes, kRope,
                           rings_.at(static_cast<std::size_t>(s)), stream);
    }
}

void Dspark::draft(std::int32_t rows, std::int32_t hops, const ops::SamplingConfig* configs,
                   cudaStream_t stream) {
    if (rows < 1 || rows > lanes_ || hops < 1 || hops > kDsparkBlock) {
        throw std::invalid_argument("DSpark: a draft of 1..lanes rows and 1..5 hops");
    }
    const std::int32_t t                    = kDsparkBlock * rows;
    Work& w                                 = work_;
    DsparkBuffers& b                        = buffers_;
    const Tensor positions                  = columns(b.positions, 0, t);
    const Tensor lanes                      = columns(b.lanes, 0, t);
    const Tensor window_ends                = columns(b.window_ends, 0, t);
    Tensor x                                = columns(w.residual, 2, t);
    ops::I8G32Activation attention_input_i8 = columns(w.attention_input_i8, t);
    Tensor ffn_input                        = columns(w.ffn_input, 1, t);
    ops::I8G32Activation ffn_input_i8       = columns(w.ffn_input_i8, t);
    ops::I8G32Activation head_input_i8      = columns(w.head_input_i8, t);
    Tensor a_pre = columns(w.a_pre, 1, t), a_post = columns(w.a_post, 1, t),
           a_comb = columns(w.a_comb, 1, t);
    Tensor f_pre = columns(w.f_pre, 1, t), f_post = columns(w.f_post, 1, t),
           f_comb = columns(w.f_comb, 1, t);

    // The shared embedding, replicated into the four copies, and stage 0's attention read.
    {
        Tensor embedding = columns(w.embedding, 1, t);
        ops::embedding(columns(b.token_ids, 0, t), model_.embedding, embedding, stream);
        constexpr std::size_t kRowBytes = static_cast<std::size_t>(kHidden) * sizeof(float);
        for (std::int32_t j = 0; j < kCopies; ++j) {
            CUDA_CHECK(cudaMemcpy2DAsync(
                static_cast<float*>(x.data) + static_cast<std::ptrdiff_t>(j) * kHidden,
                kCopies * kRowBytes, embedding.data, kRowBytes, kRowBytes,
                static_cast<std::size_t>(t), cudaMemcpyDeviceToDevice, stream));
        }
        const ops::MhcRead read{columns(w.first_pre, 1, t), weights_.stages[0].attention_norm,
                                nullptr, &attention_input_i8};
        ops::mhc_read(x, read, stream);
    }

    for (std::int32_t s = 0; s < kDsparkStages; ++s) {
        const DsparkStageWeights& st = weights_.stages.at(static_cast<std::size_t>(s));
        ops::SwaRing& ring           = rings_.at(static_cast<std::size_t>(s));
        ops::mhc_coefficients(x, st.hc_attention.fn, st.hc_attention.scale, st.hc_attention.base,
                              a_pre, a_post, a_comb, w.layer_workspace, stream);

        // Attention over the stage's ring and the five block rows.
        Tensor q_a = columns(w.q_a, 1, t);
        Tensor kv  = columns(w.kv, 1, t);
        ops::linear_pair(attention_input_i8, st.q_a, st.kv, q_a, kv, stream);
        ops::I8G32Activation query_rank_i8 = columns(w.query_rank_i8, t);
        ops::rmsnorm_i8g32(q_a, st.q_a_norm, kRmsEpsilon, &query_rank_i8, nullptr, stream);
        Tensor query      = columns(w.query, 2, t);
        Tensor query_flat = query.view({kQueryDim, t});
        ops::linear(query_rank_i8, st.q_b, query_flat, stream);
        ops::swa_kv_append(kv, st.kv_norm, positions, lanes, kRope, ring, stream);
        ops::I8G32Activation attention_output = columns(w.attention_output_i8, t);
        DeviceArena attention_workspace(w.layer_workspace);
        ops::sparse_mqa_block_attention(query, positions, window_ends, lanes, ring, st.sinks, kRope,
                                        attention_output, attention_workspace, stream);
        Tensor latent                  = columns(w.latent, 1, t);
        ops::I8G32Activation latent_i8 = columns(w.latent_i8, t);
        ops::grouped_linear(attention_output, st.output_a, kOutputGroups, latent, stream);
        ops::i8g32_quantize(latent, latent_i8, stream);
        Tensor attention = columns(w.attention, 1, t);
        ops::linear(latent_i8, st.output_b, attention, stream);
        const ops::MhcRead ffn_read{a_pre, st.ffn_norm, &ffn_input, &ffn_input_i8};
        ops::mhc_write(attention, x, a_post, a_comb, x, &ffn_read, stream);
        ops::mhc_coefficients(x, st.hc_ffn.fn, st.hc_ffn.scale, st.hc_ffn.base, f_pre, f_post,
                              f_comb, w.layer_workspace, stream);

        // Router over the 64 kept experts (top 3), shared expert and routed experts.
        Tensor logits  = columns(w.router_logits, 1, t);
        Tensor ids     = columns(w.route_ids, 1, t);
        Tensor weights = columns(w.route_weights, 1, t);
        ops::bf16_projection(ffn_input, st.router_gate, logits, stream);
        ops::sqrt_softplus_route(logits, st.router_bias, kRouteScale, ids, weights, stream);
        Tensor gate = columns(w.shared_gate, 1, t);
        Tensor up   = columns(w.shared_up, 1, t);
        ops::linear_pair(ffn_input_i8, st.shared_gate, st.shared_up, gate, up, stream);
        ops::I8G32Activation hidden = columns(w.shared_hidden_i8, t);
        ops::clamped_swiglu_i8g32(gate, up, hidden, stream);
        Tensor shared = columns(w.shared_output, 1, t);
        ops::linear(hidden, st.shared_down, shared, stream);
        Tensor routed = columns(w.routed_output, 1, t);
        DeviceArena expert_workspace(w.expert_workspace);
        ops::iq_clamped_experts(ffn_input_i8, ids, weights, experts_.dspark_table(s), nullptr,
                                routed, expert_workspace, stream);
        const ops::MhcWritePartials partials{
            .shared = shared, .remote = {}, .remote_map = {}, .remote_check = {}};

        // The FFN write, fused with the next stage's attention read or, after the last stage,
        // the head read with the drafter's norm.
        if (s + 1 < kDsparkStages) {
            const ops::MhcRead read{
                f_pre, weights_.stages.at(static_cast<std::size_t>(s) + 1).attention_norm, nullptr,
                &attention_input_i8};
            ops::mhc_write(routed, x, f_post, f_comb, x, &read, stream, &partials);
        } else {
            const ops::MhcRead read{f_pre, weights_.norm, nullptr, &head_input_i8};
            ops::mhc_write(routed, x, f_post, f_comb, x, &read, stream, &partials);
        }
    }

    // The shared head over the block columns, then the five-step sampler.
    Tensor head_logits = w.head_logits.slice(2, 0, rows);
    Tensor head_flat   = head_logits.view({kVocab, t});
    ops::linear(head_input_i8, model_.head, head_flat, stream);
    Tensor drafts(b.drafts.data, DType::I32, {hops, rows});
    Tensor selector_ids(b.selector_ids.data, DType::I32, {ops::kDsparkCandidates, hops, rows});
    Tensor selector_q(b.selector_q.data, DType::FP32, {ops::kDsparkCandidates, hops, rows});
    Tensor confidence(b.confidence.data, DType::FP32, {hops, rows});
    DeviceArena sample_workspace(w.sample_workspace);
    ops::dspark_draft_sample(head_logits, x, f_pre, weights_.markov_embed, weights_.markov_head,
                             weights_.confidence, columns(b.anchors, 0, rows),
                             columns(b.anchor_positions, 0, rows), configs, hops, drafts,
                             selector_ids, selector_q, confidence, sample_workspace, stream);
}

} // namespace ninfer::targets::deepseek_v4_1_flash
