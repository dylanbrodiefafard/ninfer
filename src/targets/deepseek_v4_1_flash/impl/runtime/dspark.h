#pragma once

// The DSpark drafter of DeepSeek-V4.1-Flash (plans/deepseek-v4.1-flash.md Section 3.3): its
// per-lane rings, the ring maintenance that projects committed target features into them, and the
// draft block (three V4.1 blocks over [x, noise x 4] followed by dspark_draft_sample). Every
// enqueue is graph-capturable and every buffer address is fixed at construction.

#include "targets/deepseek_v4_1_flash/impl/config.h"
#include "targets/deepseek_v4_1_flash/impl/model_view.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/expert_placement.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/state.h"

#include "core/arena.h"
#include "ninfer/ops/i8g32_activation.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sparse_mqa.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace ninfer::targets::deepseek_v4_1_flash {

// Feature columns one ring projection covers at most: a prefill sub-chunk's captured tail (the
// last 128 positions from a 4-aligned column, at most 131) and every column of a verify.
inline constexpr std::int32_t kDsparkProjectColumns = 132;

/**
 * The drafter's device buffers for up to B = `lanes` rows of one draft block (T = 5 B columns).
 * `inputs` I32 [T', 4] holds the block's token ids, positions, lanes and window ends, and
 * `row_inputs` I32 [B', 2] the anchors and anchor positions, each the first T (or B) words of
 * one row. T' and B' round T and B up to a multiple of four words, so every view is 16-byte
 * aligned; one pitched copy uploads each block. The outputs (drafts I32 [K, B], selectors
 * [16, K, B] and confidence logits FP32 [K, B]) are laid out with K = the call's hops, from the
 * same base addresses.
 */
struct DsparkBuffers {
    Tensor inputs;
    Tensor token_ids, positions, lanes, window_ends;
    Tensor row_inputs;
    Tensor anchors, anchor_positions;
    Tensor drafts, selector_ids, selector_q, confidence;
};

/**
 * Owns the three stage rings (U8 [528, 256, lanes] each, plus a checkpoint image of them; slot p
 * mod 256 of a lane holds the row of position p) and the drafter's workspace. The model view (with
 * its dspark weights), the expert placement (its DSpark tables) and the target's head and embedding
 * are borrowed and must outlive the object. Construction throws std::invalid_argument without the
 * companion or for lanes outside [1, kDsparkMaxBatch].
 *
 * Ring contents need no initialization: a draft of a lane at anchor position P reads ring rows
 * [max(0, P - 128), P - 1], which ring maintenance wrote when those positions were committed, and
 * the five block rows the draft itself writes at P .. P + 4.
 */
class Dspark {
public:
    Dspark(const ModelView& model, const ExpertPlacement& experts, std::int32_t lanes);

    Dspark(const Dspark&)            = delete;
    Dspark& operator=(const Dspark&) = delete;

    [[nodiscard]] DsparkBuffers& buffers() noexcept { return buffers_; }

    [[nodiscard]] std::size_t workspace_bytes() const noexcept { return arena_.capacity(); }

    // Device bytes of both ring images.
    [[nodiscard]] std::size_t ring_bytes() const noexcept { return rings_storage_.bytes; }

    // Device bytes of the workspace a Dspark of `lanes` rows allocates, and of its workspace and
    // rings together.
    [[nodiscard]] static std::size_t workspace_bytes(std::int32_t lanes);
    [[nodiscard]] static std::size_t device_bytes(std::int32_t lanes);

    /**
     * Ring maintenance: for each of the n = features.ne[1] (1..kDsparkProjectColumns) feature
     * columns c (FP32 [15360, n], the target's stream means of layers 37..39), projects
     * main_norm(main_proj f) through each stage's kv, kv_norm, RoPE (theta 10000) and window codec
     * into ring slot positions[c] mod 256 of lane lanes[c]. A column with a negative position is
     * skipped (an uncommitted verify column). positions and lanes are device I32 [n].
     */
    void project(const Tensor& features, const Tensor& positions, const Tensor& lanes,
                 cudaStream_t stream);

    // Copies lane `from_lane`'s block of every stage ring in image `from` over lane `to_lane`'s
    // in image `to` (the two differ in image or lane; lanes in [0, lanes)), enqueued on `stream`.
    // The checkpoint image holds the rings of a lane's turn checkpoint (State's SlotImage).
    void copy_rings(SlotImage to, std::int32_t to_lane, SlotImage from, std::int32_t from_lane,
                    cudaStream_t stream);

    // Bytes of one lane's rings in one image: its block of each stage's ring, stage-major.
    [[nodiscard]] static std::size_t lane_ring_bytes() noexcept;

    // Copies lane `lane`'s rings of image `image` to `host` (lane_ring_bytes()), or `host` back
    // over them, enqueued on `stream`; the caller keeps the source unchanged until it completes.
    void save_rings(SlotImage image, std::int32_t lane, void* host, cudaStream_t stream) const;
    void load_rings(SlotImage image, std::int32_t lane, const void* host, cudaStream_t stream);

    /**
     * The draft of `rows` lanes (1..lanes) and `hops` drafts (1..5): buffers() must hold the
     * block inputs (row b at columns 5 b .. 5 b + 4: tokens [x_b, noise x 4], positions P_b ..
     * P_b + 4, lane, window end P_b + 4) and the row inputs (anchor x_b, anchor position P_b).
     * Writes the block rows into the rings, runs the three stages, the target head over the 5 B
     * columns and dspark_draft_sample with the device configurations `configs` [rows], whose
     * outputs land in buffers() at [hops, rows] shapes.
     */
    void draft(std::int32_t rows, std::int32_t hops, const ops::SamplingConfig* configs,
               cudaStream_t stream);

private:
    struct Work {
        Tensor residual, first_pre;
        Tensor a_pre, a_post, a_comb, f_pre, f_post, f_comb;
        ops::I8G32Activation attention_input_i8;
        Tensor ffn_input;
        ops::I8G32Activation ffn_input_i8, head_input_i8;
        Tensor q_a, kv;
        ops::I8G32Activation query_rank_i8;
        Tensor query;
        ops::I8G32Activation attention_output_i8;
        Tensor latent;
        ops::I8G32Activation latent_i8;
        Tensor attention, router_logits, route_ids, route_weights, shared_gate, shared_up;
        ops::I8G32Activation shared_hidden_i8;
        Tensor shared_output, routed_output, embedding, head_logits;
        // mHC coefficients and sparse attention reuse this region in stream order.
        DeviceSpan layer_workspace;
        DeviceSpan expert_workspace, sample_workspace;
        // Ring maintenance.
        ops::I8G32Activation features_i8;
        Tensor main_x;
        ops::I8G32Activation main_x_i8;
        Tensor project_kv;
    };

    template <class Allocator>
    static Work layout(Allocator& a, std::int32_t lanes, DsparkBuffers& buffers);

    const ModelView& model_;
    const DsparkWeights& weights_;
    const ExpertPlacement& experts_;
    std::int32_t lanes_;
    DeviceBuffer rings_storage_;
    std::array<ops::SwaRing, kDsparkStages> rings_{};
    DeviceArena arena_;
    DsparkBuffers buffers_;
    Work work_;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
