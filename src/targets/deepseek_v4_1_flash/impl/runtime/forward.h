#pragma once

// The eager DeepSeek-V4.1-Flash forward (plans/deepseek-v4.1-flash.md Section 4.1): the 40 layers
// over T columns of one lane at consecutive positions, and the head over any of those columns.

#include "targets/deepseek_v4_1_flash/impl/config.h"
#include "targets/deepseek_v4_1_flash/impl/model_view.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/expert_placement.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/state.h"

#include "core/arena.h"
#include "ninfer/ops/i8g32_activation.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace ninfer::targets::deepseek_v4_1_flash {

// How a forward writes the sliding-window rows (Section 4.2): ring appends (decode; at most 128
// columns of the lane) or the prefill staging transaction (any T up to the workspace's).
enum class WindowWrite : std::uint8_t { Append, Stage };

/**
 * The device buffers of one forward of up to `max_tokens` columns. Cross-phase buffers persist;
 * the attention, MoE, Engram, embedding and head phases each take their buffers from one shared
 * region (phases run in order on one stream, so their buffers alias). Every address is fixed at
 * construction.
 */
struct ForwardBuffers {
    // Inputs: token ids, positions and lanes I32 [T]; the compressor commit column I32 [1]; the
    // Engram rows U8 [3456, T] of each Engram layer.
    Tensor token_ids;
    Tensor positions;
    Tensor lanes;
    Tensor commit_column;
    std::array<Tensor, 2> engram_rows;
    // Residual FP32 [5120, 4, T] and the hyper-connection mixes ([4, T] pre/post, [16, T] comb);
    // first_pre is the read of the embedding, (1, 0, 0, 0) per column.
    Tensor residual;
    Tensor first_pre;
    Tensor attention_pre, attention_post, attention_comb;
    Tensor ffn_pre, ffn_post, ffn_comb;
    // The attention input (BF16 and I8G32 [5120, T]), the FFN input, and the head input.
    Tensor attention_input;
    ops::I8G32Activation attention_input_i8;
    Tensor ffn_input;
    ops::I8G32Activation ffn_input_i8;
    ops::I8G32Activation head_input_i8;
    // Selections reused across layers: top-k I32 [512, T] and the candidate pool I32 [2048, T].
    Tensor topk;
    Tensor pool;
    // Route ids of every layer: layer L's I32 [6, T] (each column's six ids contiguous) at
    // element L * Forward::route_stride().
    Tensor route_ids;

    // Attention phase.
    Tensor q_a; // FP32 [1280, T]
    Tensor kv;  // FP32 [512, T]
    ops::I8G32Activation query_rank_i8;
    Tensor query_rank;                        // BF16 [1280, T]
    Tensor query;                             // BF16 [512, 64, T]
    Tensor compressor_kv, compressor_score;   // FP32 [512, T]
    Tensor index_query;                       // FP32 [128, 32, T]
    Tensor index_weights;                     // FP32 [32, T]
    ops::I8G32Activation attention_output_i8; // [32768, T]
    Tensor output_latent;                     // FP32 [8192, T]
    ops::I8G32Activation output_latent_i8;
    Tensor attention_output; // FP32 [5120, T]
    Tensor window_staging;   // U8 [528, T]
    // The workspace of sparse_mqa_attention and index_select.
    DeviceSpan attention_workspace;

    // MoE phase.
    Tensor router_logits;          // FP32 [192, T]
    Tensor route_weights;          // FP32 [6, T]
    Tensor shared_gate, shared_up; // FP32 [2304, T]
    ops::I8G32Activation shared_hidden_i8;
    Tensor shared_output; // FP32 [5120, T]
    Tensor routed_output; // FP32 [5120, T]
    DeviceSpan expert_workspace;

    // Engram phase.
    ops::I8G32Activation engram_input_i8; // [6144, T]
    Tensor engram_kv;                     // FP32 [25600, T]

    // Embedding and head phases.
    Tensor embedding; // FP32 [5120, T]
    Tensor logits;    // FP32 [129280, head_columns]
};

/**
 * Runs the layers and the head on one stream. The model, placement and state are borrowed and
 * must outlive the object. Construction allocates the workspace for `max_tokens` columns
 * (1..kMaxForwardTokens) and a head of up to `head_columns` columns per call.
 */
class Forward {
public:
    Forward(const ModelView& model, const ExpertPlacement& experts, State& state,
            std::int32_t max_tokens, std::int32_t head_columns);

    Forward(const Forward&)            = delete;
    Forward& operator=(const Forward&) = delete;

    [[nodiscard]] ForwardBuffers& buffers() noexcept { return buffers_; }

    [[nodiscard]] std::int32_t max_tokens() const noexcept { return max_tokens_; }

    [[nodiscard]] std::int32_t head_columns() const noexcept { return head_columns_; }

    // Device bytes of the workspace, and of the workspace a Forward of these bounds allocates.
    [[nodiscard]] std::size_t workspace_bytes() const noexcept { return arena_.capacity(); }

    // The second form sizes the attention Ops' workspace for `state`'s capacity.
    [[nodiscard]] static std::size_t workspace_bytes(State& state, std::int32_t max_tokens,
                                                     std::int32_t head_columns);

    // Elements between consecutive layers' route ids in buffers().route_ids.
    [[nodiscard]] std::int64_t route_stride() const noexcept;

    /**
     * Enqueues the 40 layers for columns 0..tokens-1 of lane `lane` at positions start..start +
     * tokens - 1. The inputs in buffers() (token ids, positions, lanes, commit column, Engram
     * rows) must already hold the columns, and the lane's pages must map every position up to
     * start + tokens. Afterwards the head input of every column and the route ids are in
     * buffers(). Append requires tokens <= 128.
     */
    void layers(std::int32_t tokens, std::int32_t lane, std::int32_t start, WindowWrite window,
                cudaStream_t stream);

    // Enqueues the head over columns [first, first + count) of the last layers() call,
    // count <= head_columns, into buffers().logits [129280, count] (FP32).
    void head(std::int32_t first, std::int32_t count, cudaStream_t stream);

private:
    const ModelView& model_;
    const ExpertPlacement& experts_;
    State& state_;
    std::int32_t max_tokens_;
    std::int32_t head_columns_;
    std::int32_t last_tokens_ = 0;
    DeviceArena arena_;
    ForwardBuffers buffers_;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
