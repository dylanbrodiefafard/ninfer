#pragma once

// The forward pass of the Mistral 5 family (plans/mistral5-nano.md, Section 9.4): eager execution
// of one sequence over the wide residual, GDP and DSA sparse-attention mixers, dense and MoE FFNs,
// with the routed experts made readable per call by the ExpertResidency. Each attention block's
// lightning indexer selects the top Geometry::index_topk positions of the causal prefix over its
// paged FP8 state (one lane).

#include "targets/mistral5/impl/model_view.h"
#include "targets/mistral5/impl/runtime/cuda_event.h"
#include "targets/mistral5/impl/runtime/expert_residency.h"

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/dsa.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

class Forward {
public:
    /**
     * Allocates the activations of calls of up to `max_tokens` tokens, the recurrent state and
     * the paged DSA state of a `max_context`-position sequence, and the routed-expert and attention
     * workspace.
     * Requires 1 <= max_tokens <= 16384 and 1 <= max_context <= ops::kDsaMaximumCapacity; throws
     * std::invalid_argument otherwise. `model` and `experts` must outlive the object. The state
     * starts empty (reset()).
     */
    Forward(const ModelView& model, ExpertResidency& experts, std::int32_t max_tokens,
            std::int32_t max_context);

    Forward(const Forward&)            = delete;
    Forward& operator=(const Forward&) = delete;

    /**
     * Appends `tokens` (ids in [0, vocab_rows)) at positions [position(), position() + T) and
     * returns the final normed hidden states BF16 [H,T] (device memory, valid until the next call).
     * Requires 1 <= T <= max_tokens and position() + T <= max_context; throws
     * std::invalid_argument otherwise. At every MoE block the host waits for the block's routed
     * ids, which the router computes from the block-start streams, after enqueuing the mixer and
     * the shared expert, so the residency's table and promotions overlap that work; the returned
     * hidden states are complete in `stream` order.
     */
    [[nodiscard]] Tensor run(std::span<const std::int32_t> tokens, cudaStream_t stream);

    /**
     * FP32 logits [vocab_rows,T] of `hidden` (BF16 [H,T], 1 <= T <= max_tokens) into `logits`,
     * through the BF16 output head with FP32 accumulation; asynchronous on `stream`.
     */
    void logits(const Tensor& hidden, Tensor& logits, cudaStream_t stream) const;

    // Clears the GDP and convolution states and the frontier; the DSA state needs no clearing,
    // since selection and attention read only positions below the frontier. Asynchronous on
    // `stream`.
    void reset(cudaStream_t stream);

    [[nodiscard]] std::int32_t position() const noexcept { return position_; }

    [[nodiscard]] std::int32_t max_tokens() const noexcept { return max_tokens_; }

private:
    struct Activations {
        Tensor token_ids;    // I32 [T]
        Tensor slots;        // I32 [T]: the tokens' positions, their DSA state slots
        Tensor embedded;     // BF16 [H,T]
        Tensor streams;      // BF16 [H,3,T]
        Tensor x_mix;        // BF16 [H,T]
        Tensor x_shortcut;   // BF16 [H,T]
        Tensor x_ffn;        // BF16 [H,T]
        Tensor mixer_update; // BF16 [H,T]
        Tensor ffn_update;   // BF16 [H,T]
        Tensor routed;       // BF16 [H,T]
        Tensor hidden;       // BF16 [H,T]
        // GDP
        Tensor gdp_qkv;        // BF16 [gdp_conv_channels,T]
        Tensor gdp_projection; // BF16 [1632,T]
        Tensor gdp_query;      // BF16 [128,24,T] as [3072,T]
        Tensor gdp_key;        // BF16 [128,3,24,T] as [9216,T]
        Tensor gdp_value;      // BF16 [64,3,24,T] as [4608,T]
        Tensor gdp_decay;      // FP32 [24,T]
        Tensor gdp_beta;       // FP32 [3,24,T]
        Tensor gdp_out;        // BF16 [64,24,T]
        Tensor gdp_normed;     // BF16 [1536,T]
        // attention
        Tensor attention_query; // BF16 [256,16,T]
        Tensor attention_kv;    // BF16 [512,T]
        Tensor attention_out;   // BF16 [4096,T]
        Tensor index_normed;    // BF16 [H,T]: the indexer query's LayerNorm of x_mix
        Tensor index_query;     // BF16 [128,4,T]
        Tensor index_key;       // BF16 [128,T]: the raw key, normalized by dsa_state_append
        Tensor selected_ids;    // I32 [index_topk,T]
        Tensor selected_count;  // I32 [T]
        // FFN
        Tensor dense_hidden;  // BF16 [dense_intermediate,T]; the shared expert uses its prefix
        Tensor router_logits; // FP32 [E,T]
        Tensor expert_ids;    // I32 [k,T]
        Tensor route_weights; // FP32 [k,T]
        Tensor latent;        // BF16 [moe.hidden,T]
        Tensor latent_mixed;  // BF16 [moe.hidden,T]
        Tensor latent_normed; // BF16 [moe.hidden,T]
    };

    // The first `tokens` columns of every activation.
    [[nodiscard]] Activations columns(std::int32_t tokens) const;
    [[nodiscard]] Tensor allocate(DType dtype, std::initializer_list<std::int32_t> shape);

    void gdp_mixer(const GdpWeights& w, std::int32_t gdp_index, Activations& a,
                   cudaStream_t stream);
    void attention_mixer(const AttentionWeights& w, std::int32_t attention_index,
                         std::int32_t first_position, Activations& a, cudaStream_t stream);
    void relu_ffn(const ReluFfnWeights& w, const Tensor& x, Tensor& hidden, Tensor& update,
                  cudaStream_t stream);
    // Routes the block from the shortcut read and copies the ids to the host on the control
    // stream (ids_ready_).
    void route(const MoeWeights& w, Activations& a, cudaStream_t stream);
    // Waits for the routed ids, prepares the residency and computes the routed update.
    void routed_experts(const MoeWeights& w, std::int32_t moe_index, Activations& a,
                        cudaStream_t stream);

    const ModelView& model_;
    ExpertResidency& experts_;
    std::int32_t max_tokens_  = 0;
    std::int32_t max_context_ = 0;
    std::int32_t position_    = 0;
    std::vector<DeviceBuffer> buffers_;
    Activations full_{};
    std::vector<Tensor> gdp_state_;             // FP32 [128,64,24] per GDP block
    std::vector<Tensor> conv_state_;            // BF16 [gdp_conv_channels,3] per GDP block
    std::vector<ops::DsaPagedState> dsa_state_; // per attention block, sharing block_tables
    Tensor lanes_;                              // I32 [1] = {0}: the sequence's block-table row
    WorkspaceArena workspace_;
    PinnedHostBuffer host_expert_ids_; // I32 [k,max_tokens]
    // Carries the small per-call transfers (routed ids down, expert tables up) so that the copy
    // engine's latency does not stall the compute stream, which only waits on events.
    CudaStream control_;
    CudaEvent routed_;
    CudaEvent ids_ready_;
};

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
