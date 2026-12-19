#pragma once

// The forward pass of the Mistral 5 family (plans/mistral5-nano.md, Sections 9.4 and 7.1): eager
// execution over the wide residual, GDP and DSA sparse-attention mixers, dense and MoE FFNs, on the
// lanes of a State. A prefill appends one lane's chunk; a decode round appends one token to each of
// B lanes as B columns of one pass, whose GDP and convolution Ops read and rewrite each lane's slot
// and whose DSA Ops read each lane's block-table row. The routed experts are made readable per MoE
// block by the caller's ExpertResidency. Each attention block's lightning indexer selects the top
// Geometry::index_topk positions of every query's causal prefix over the lane's paged FP8 state.

#include "targets/mistral5/impl/config.h"
#include "targets/mistral5/impl/model_view.h"
#include "targets/mistral5/impl/runtime/cuda_event.h"
#include "targets/mistral5/impl/runtime/expert_residency.h"
#include "targets/mistral5/impl/runtime/state.h"

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/sampling.h"
#include "runtime/engine/paged_program/program_types.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

// Ranked alternatives a sampled token reports (the paged-Program contract's kTopLogprobs).
inline constexpr std::int32_t kTopLogprobs = runtime::paged_program::kTopLogprobs;

// Whether a prefill chunk computes the head of its last column into the lane's tail logits.
enum class ChunkTail : std::uint8_t { Skip, Capture };

/**
 * One sampled token per row of a sampling call, valid until the next Forward call: the token, its
 * log probability and the kTopLogprobs most probable ids with their log probabilities under the
 * unmodified distribution (temperature 1, every token of the domain, no penalty or eligibility
 * mask), descending with the lower id first on ties. The log-probability fields hold values only
 * for rows whose sampling call reported them.
 */
struct SampledRows {
    std::span<const std::int32_t> tokens;
    std::span<const float> logprobs;
    std::span<const std::int32_t> top_ids; // kTopLogprobs per row, row-major
    std::span<const float> top_logprobs;   // kTopLogprobs per row, row-major
};

/**
 * Runs lanes' tokens through the Geometry::blocks blocks and the head on one compute stream. At
 * every MoE block the router reads the block-start streams, so the block's routed ids are copied
 * to the host on a control stream while the mixer and the shared expert are enqueued; the host then
 * waits for them and the ExpertResidency prepares the block's table (and, in a decode-width call,
 * its promotions) before the routed experts are enqueued.
 *
 * The model and the state must outlive the object, which owns the activations of calls of up to
 * max(max_chunk_tokens, state.lanes()) columns, the head's logits for max(kScoreColumns, lanes)
 * columns, the routed-expert, attention and sampling workspace, and the pinned staging of each
 * call's inputs and results. Calls come from one thread; each returns with its device work
 * enqueued, and the sampling calls and score() return with it complete. Argument errors throw
 * std::invalid_argument before any work is enqueued; a CUDA failure throws and leaves the involved
 * lanes' state unspecified (they must be closed).
 */
class Forward {
public:
    // Columns of one head call in score(): the logits buffer holds at least this many.
    static constexpr std::int32_t kScoreColumns = 64;
    // The widest prefill chunk.
    static constexpr std::int32_t kMaxChunkTokens = 16384;

    // max_chunk_tokens in [1, kMaxChunkTokens]; throws std::invalid_argument otherwise. `stream`
    // is the compute stream every call enqueues on.
    Forward(const ModelView& model, State& state, std::int32_t max_chunk_tokens,
            cudaStream_t stream);

    Forward(const Forward&)            = delete;
    Forward& operator=(const Forward&) = delete;

    /**
     * Appends `tokens` (ids in [0, kVocabRows), 1 <= T <= max_chunk_tokens) to open `lane` at
     * positions [committed, committed + T) and advances the lane by T. With ChunkTail::Capture the
     * head of the last column replaces the lane's tail logits. Returns the chunk's final normed
     * hidden states BF16 [H,T] (device memory, valid until the next call). Requires committed + T
     * within the lane's reservation.
     */
    Tensor prefill(std::int32_t lane, std::span<const std::int32_t> tokens,
                   ExpertResidency& experts, ChunkTail tail);

    /**
     * One decode round: lanes[i] (distinct open lanes, 1 <= B <= state.lanes()) appends tokens[i]
     * at its committed position and advances by one; the head of every row replaces the row's lane
     * tail logits and stays in the logits buffer for sample().
     */
    void decode(std::span<const std::int32_t> lanes, std::span<const std::int32_t> tokens,
                ExpertResidency& experts);

    /**
     * Samples one token per row of the logits buffer's first configs.size() columns (the last
     * decode round's rows) with ops::sample, row i's RNG keyed by positions[i] and `purpose`, then
     * evaluates ops::token_logprobs for the rows whose `report` entry is nonzero. The
     * configurations' token-count and eligibility pointers are device pointers as
     * ops::SamplingConfig requires. Synchronizes the stream.
     */
    [[nodiscard]] SampledRows sample(std::span<const ops::SamplingConfig> configs,
                                     std::span<const std::int32_t> positions,
                                     std::span<const std::int32_t> report, std::int32_t purpose);

    // Copies the lane's tail logits into the logits buffer's first column and samples it as
    // sample() does, keyed by the lane's last committed position and kSamplePurposePrefill.
    [[nodiscard]] SampledRows sample_retained(std::int32_t lane, const ops::SamplingConfig& config,
                                              bool report);

    /**
     * Teacher-forced log-probabilities log p(tokens[i] | tokens[0..i)) for i >= 1, computed by
     * appending tokens[0 .. n-2] to open, empty `lane` chunk by chunk. Synchronizes the stream.
     */
    [[nodiscard]] std::vector<float> score(std::int32_t lane, std::span<const std::int32_t> tokens,
                                           ExpertResidency& experts);

    [[nodiscard]] std::int32_t max_chunk_tokens() const noexcept { return max_chunk_tokens_; }

    [[nodiscard]] std::size_t activation_bytes() const noexcept { return activation_bytes_; }

    [[nodiscard]] std::size_t workspace_bytes() const noexcept { return workspace_.capacity(); }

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

    // The columns of one pass: W columns for each of B lanes, packed column-major by lane (column
    // j of row b is packed index b * W + j). A prefill chunk is W = T, B = 1; a decode round is
    // W = 1, B rows.
    struct Pass {
        std::int32_t width = 0;
        std::int32_t rows  = 0;
        // The lane of a one-row pass (a chunk, or a round of one lane), whose GDP state advances
        // in place; -1 for a wider round.
        std::int32_t lane = -1;
        // Device I32 [B]: each row's lane (State::lane_id for a chunk, the uploaded row lanes for
        // a round).
        Tensor lanes;
        // Device I32 [W,B]: each column's position, its DSA slot (filled on the device for a
        // chunk, uploaded for a round).
        Tensor slots;
        // A host bound on every column's visible prefix (its position + 1).
        std::int32_t max_visible = 0;

        [[nodiscard]] std::int32_t columns() const noexcept { return width * rows; }
    };

    // Pinned host image of a call's uploaded inputs, each field 16-byte aligned as the Ops'
    // selector operands require: a decode round's row lanes and DSA slots, and the sampling rows'
    // RNG positions, report flags and configurations.
    struct Ingress {
        alignas(16) std::array<std::int32_t, kMaxLanes> lanes;
        alignas(16) std::array<std::int32_t, kMaxLanes> slots;
        alignas(16) std::array<std::int32_t, kMaxLanes> positions;
        alignas(16) std::array<std::int32_t, kMaxLanes> report;
        alignas(16) std::array<ops::SamplingConfig, kMaxLanes> sampling;
    };

    // Pinned host image of a sampling call's results.
    struct Egress {
        alignas(16) std::array<std::int32_t, kMaxLanes> tokens;
        alignas(16) std::array<float, kMaxLanes> logprobs;
        alignas(16) std::array<std::int32_t, kTopLogprobs * kMaxLanes> top_ids;
        alignas(16) std::array<float, kTopLogprobs * kMaxLanes> top_logprobs;
    };

    // The first `count` columns of every activation.
    [[nodiscard]] Activations columns(std::int32_t count) const;
    [[nodiscard]] Tensor allocate(DType dtype, std::initializer_list<std::int32_t> shape);
    // Device views of an Ingress or Egress field.
    [[nodiscard]] Tensor ingress_field(std::size_t offset, DType dtype,
                                       std::initializer_list<std::int32_t> shape) const;
    [[nodiscard]] Tensor egress_field(std::size_t offset, DType dtype,
                                      std::initializer_list<std::int32_t> shape) const;
    [[nodiscard]] Ingress& ingress() noexcept;
    // Waits until the previous upload has read the pinned staging, so it may be rewritten.
    void wait_staging() const;
    // Uploads the pinned Ingress and the first `tokens` staged token ids, and records uploaded_.
    void upload(std::int32_t tokens);
    // Checks that every id is in the vocabulary.
    static void check_tokens(std::span<const std::int32_t> tokens);

    // Embeds the pass's uploaded token ids and runs the block sequence and the final read, leaving
    // the final normed hidden states in a.hidden.
    void run_blocks(const Pass& pass, Activations& a, ExpertResidency& experts);
    void gdp_mixer(const GdpWeights& w, std::int32_t gdp_index, const Pass& pass, Activations& a);
    void attention_mixer(const AttentionWeights& w, std::int32_t attention_index, const Pass& pass,
                         Activations& a);
    void relu_ffn(const ReluFfnWeights& w, const Tensor& x, Tensor& hidden, Tensor& update);
    // Routes the block from the shortcut read and copies the ids to the host on the control
    // stream (ids_ready_).
    void route(const MoeWeights& w, Activations& a);
    // Waits for the routed ids, prepares the residency and computes the routed update.
    void routed_experts(const MoeWeights& w, std::int32_t moe_index, Activations& a,
                        ExpertResidency& experts);
    // Samples the logits buffer's first `rows` columns with the configurations, positions and
    // report flags of the uploaded Ingress, copies the results to the Egress and synchronizes.
    [[nodiscard]] SampledRows sample_uploaded(std::int32_t rows, std::int32_t purpose);

    const ModelView& model_;
    State& state_;
    cudaStream_t stream_           = nullptr;
    std::int32_t max_chunk_tokens_ = 0;
    std::int32_t max_columns_      = 0;
    std::vector<DeviceBuffer> buffers_;
    std::size_t activation_bytes_ = 0;
    Activations full_{};
    Tensor logits_; // BF16 [kVocabRows, max(kScoreColumns, lanes)]
    // Device images of Ingress and Egress, and score()'s per-column targets and results.
    Tensor ingress_device_;
    Tensor egress_device_;
    Tensor score_targets_;      // I32 [max_chunk_tokens]
    Tensor score_logprobs_;     // FP32 [max_chunk_tokens]
    Tensor score_top_ids_;      // I32 [1, kScoreColumns]: the unused rank-1 alternatives
    Tensor score_top_logprobs_; // FP32 [1, kScoreColumns]
    Tensor row_enabled_;        // I32 [1] holding 1
    WorkspaceArena workspace_;
    PinnedHostBuffer ingress_;
    PinnedHostBuffer egress_;
    PinnedHostBuffer tokens_;          // I32 [max_columns]: the uploaded token ids
    PinnedHostBuffer host_expert_ids_; // I32 [k,max_columns]
    // Carries the small per-call transfers (routed ids down, expert tables up) so that the copy
    // engine's latency does not stall the compute stream, which only waits on events.
    CudaStream control_;
    CudaEvent routed_{cudaEventDisableTiming};
    CudaEvent ids_ready_{cudaEventDisableTiming};
    CudaEvent uploaded_{cudaEventDisableTiming};
};

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
