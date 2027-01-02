#pragma once

// The forward pass of the Mistral 5 family (docs/maintainer/mistral5-nano-model.md): eager
// execution over the wide residual, GDP and DSA sparse-attention mixers, dense and MoE FFNs, on the
// lanes of a State. A prefill appends one lane's chunk; a decode round appends one token to each of
// B lanes as B columns of one pass, whose GDP and convolution Ops read and rewrite each lane's slot
// and whose DSA Ops read each lane's block-table row. The routed experts are made readable per MoE
// block by the caller's ExpertResidency. Each attention block's lightning indexer selects the top
// Geometry::index_topk positions of every query's causal prefix over the lane's paged FP8 state.
//
// With the MTP drafter (State::mtp()), every forward also writes the MTP head's history rows
// (docs/maintainer/mistral5-nano-model.md, Section 6): the row at position s is
// M(h[s], embed(token[s + 1])), whose key, value and indexer key depend only on the head's input
// x0, so a history row runs the stem and those projections alone. A forward over tokens at
// positions [p, p + T) writes the rows at p - 1 .. p + T - 2 from the lane's pending hidden column
// and its own final normed hidden states, and leaves h[p + T - 1] pending. A speculative round
// drafts from the pending row, verifies the anchor and its drafts in one pass, and defers its
// commit to settle_round.

#include "targets/mistral5/impl/config.h"
#include "targets/mistral5/impl/model_view.h"
#include "core/cuda_handles.h"
#include "targets/mistral5/impl/runtime/expert_residency.h"
#include "targets/mistral5/impl/runtime/state.h"

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/sampling.h"
#include "runtime/engine/paged_program/program_types.h"
#include "targets/qwen3_6/impl/frontend/token_masks.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

// Ranked alternatives a sampled token reports (the paged-Program contract's kTopLogprobs).
inline constexpr std::int32_t kTopLogprobs = runtime::paged_program::kTopLogprobs;

/**
 * One speculative round's packet, valid until the next Forward call: per row, `width` licensed
 * tokens (row-major, the first counts[i] valid: the accepted drafts, then the correction or bonus
 * token), the accepted draft count, and for reported rows each licensed column's log probability
 * and kTopLogprobs ranked alternatives (row-major by row, then column) under the unmodified
 * distribution.
 */
struct SpeculativeRows {
    std::int32_t width = 1;
    std::span<const std::int32_t> tokens;
    std::span<const std::int32_t> counts;
    std::span<const std::int32_t> accepted;
    // Per row the device count and accepted drafts before the matcher's licensing clamp, and 1
    // when mask exchange left every column valid (always for a round without masks), 0 when a
    // mask error marked any column invalid, even if the licensed count fit below it.
    std::span<const std::int32_t> raw_counts;
    std::span<const std::int32_t> raw_accepted;
    std::span<const std::uint8_t> mask_valid;
    std::span<const std::exception_ptr> row_errors;
    std::span<const float> logprobs;
    std::span<const std::int32_t> top_ids;
    std::span<const float> top_logprobs;
};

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
 * every MoE block the router reads the block-start streams, so the block starts with its routing
 * and the routed ids reach the host while the mixer runs; the host then waits for them and the
 * ExpertResidency prepares the block's table (and, in a decode-width call, its promotions) before
 * the routed experts are enqueued.
 *
 * A prefill chunk wider than kSubChunkTokens runs block by block over sub-chunks of at most that
 * width: at each MoE block every sub-chunk is routed first, the mixers then run sub-chunk after
 * sub-chunk, and one ExpertResidency::prepare over the whole chunk's routes serves every
 * sub-chunk's routed experts, so a host record staged for the chunk crosses PCIe once for all of
 * them. Every Op is causal and column-independent, so the result equals sub-chunk-sized chunks run
 * one after another, bit for bit. Only the residual streams, the routes, the latent inputs and the
 * final hidden states span the chunk; every other activation and the workspace are sized for one
 * sub-chunk.
 *
 * Two pieces of a block's work run on a side stream: the copy of the residency's operands beside
 * the mixer and the shared expert beside the routed experts. They run the same Ops on the same
 * inputs, so the result does not depend on the overlap. The main stream waits for both before the
 * block ends and before any main-stream write to what they read, so completing the main stream
 * completes all work. Short kernels gain nothing there: one that becomes ready beside a wide
 * projection waits until the projection leaves the device.
 *
 * A sampled or verified column's logits come from the NVFP4 head; ops::rescore_logits then replaces
 * the best of them, chosen among the column's eligible tokens, by the BF16 head's. The
 * other logits keep the NVFP4 head's values: they enter the normalizer, and only a sampling law
 * that admits tokens beyond the ops::kRescoreMaxTokens best can choose one of them. A lane
 * therefore keeps its tail as the head's input (State::tail_hidden) and its logits are computed
 * under the configuration that samples them. Draft steps take the NVFP4 head's argmax, and score()
 * uses the BF16 head alone.
 *
 * The model and the state must outlive the object, which owns the head's logits for
 * max(kScoreColumns, state.lanes() * kVerifyWidth) columns, the pinned staging of each call's
 * inputs and results, and the scratch: the activations, the workspaces and a prefill call's window
 * of its lane's K|V rows. The scratch is one allocation sized for the widest prefill chunk at the
 * lane capacity, and each call lays it out for its own width from the start. What lies beyond a
 * round's layout serves the ExpertResidency as copy slots (scratch_slots) except while a prefill
 * call needs it. Calls come from one thread; each returns with its device work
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
    // The widest sub-chunk a pass's mixers and FFNs run at once.
    static constexpr std::int32_t kSubChunkTokens = 4096;
    static_assert(
        kMaxChunkTokens % kSubChunkTokens == 0,
        "a prefill chunk splits into at most kMaxChunkTokens / kSubChunkTokens sub-chunks");

    // max_chunk_tokens in [1, kMaxChunkTokens]; throws std::invalid_argument otherwise. `stream`
    // is the compute stream every call enqueues on.
    Forward(const ModelView& model, State& state, std::int32_t max_chunk_tokens,
            cudaStream_t stream);

    ~Forward() { drain(); }

    Forward(const Forward&)            = delete;
    Forward& operator=(const Forward&) = delete;

    // Waits for every stream this Forward enqueues on: the compute, side and mask streams. A call
    // that threw can leave work queued there that reads this Forward's buffers and pinned staging,
    // and the compute stream's MoE work reads the ExpertResidency's records. Errors are ignored:
    // it runs on teardown and on a failure path that is already propagating an exception.
    void drain() noexcept;

    /**
     * Appends `tokens` (ids in [0, kVocabRows), 1 <= T <= max_chunk_tokens) to open `lane` at
     * positions [committed, committed + T) and advances the lane by T. The last column's final
     * normed hidden state becomes the lane's tail. Returns the chunk's final normed hidden states
     * BF16 [H,T] (device memory, valid until the next call). Requires committed + T within the
     * lane's reservation.
     */
    Tensor prefill(std::int32_t lane, std::span<const std::int32_t> tokens,
                   ExpertResidency& experts);

    /**
     * One decode round: lanes[i] (distinct open lanes, 1 <= B <= state.lanes()) appends tokens[i]
     * at its committed position and advances by one; every row's final normed hidden state becomes
     * its lane's tail and stays in place for sample(). Requires a State without the
     * drafter, whose rounds go through speculate().
     */
    void decode(std::span<const std::int32_t> lanes, std::span<const std::int32_t> tokens,
                ExpertResidency& experts);

    /**
     * One speculative round over rows lanes[i] (distinct open lanes with committed >= 1, 1 <= B <=
     * state.lanes()), each appending anchors[i] at its committed position n_i. With k in [1,
     * kMaxDrafts] the MTP head first drafts k tokens per row greedily from the row's pending hidden
     * column and anchor (positions n_i - 1 .. n_i + k - 2); row i verifies the anchor and its first
     * extents[i] drafts (extents[i] in [0,k], and n_i + extents[i] < its reservation) as columns of
     * one pass of width k + 1, which reads the rows' GDP lane slots and records its GDP inputs
     * (State::round_records) without publishing state. Acceptance
     * (ops::speculative_accept_greedy_drafts, one-hot drafts) or, with k = 0, sampling uses
     * configs[i] (device count and eligibility pointers, the mask applying to the first column
     * only), the RNG keyed by n_i. The MTP history rows of the verified columns follow. Requires
     * the drafter. Synchronizes the stream and returns the packet; the lanes do not advance until
     * settle_round folds each row's accepted columns into its lane slots, and no other forward
     * call may run before it.
     */
    [[nodiscard]] SpeculativeRows
    speculate(std::span<const std::int32_t> lanes, std::span<const std::int32_t> anchors,
              std::span<const ops::SamplingConfig> configs, std::int32_t k,
              std::span<const std::int32_t> extents, std::span<const std::int32_t> report,
              std::span<const qwen3_6::OutputSession* const> outputs, ExpertResidency& experts);

    /**
     * Commits the pending speculative round: row i with counts[i] >= 1 (at most its packet count)
     * keeps the effects of its first counts[i] columns: its GDP state and tail
     * hidden column become those after column counts[i] - 1, and it advances by counts[i]. A row
     * with count 0 keeps its state from before the round. Enqueued on the stream.
     */
    void settle_round(std::span<const std::int32_t> counts);

    /**
     * Computes the logits of the last decode round's rows, one per entry of configs, and samples
     * one token per row with ops::sample, row i's RNG keyed by positions[i] and `purpose`, then
     * evaluates ops::token_logprobs for the rows whose `report` entry is nonzero. The
     * configurations' token-count and eligibility pointers are device pointers as
     * ops::SamplingConfig requires. Synchronizes the stream.
     */
    [[nodiscard]] SampledRows sample(std::span<const ops::SamplingConfig> configs,
                                     std::span<const std::int32_t> positions,
                                     std::span<const std::int32_t> report, std::int32_t purpose);

    // Computes the logits of the lane's tail and samples them as sample() does, keyed by the lane's
    // last committed position and kSamplePurposePrefill.
    [[nodiscard]] SampledRows sample_retained(std::int32_t lane, const ops::SamplingConfig& config,
                                              bool report);

    /**
     * Teacher-forced log-probabilities log p(tokens[i] | tokens[0..i)) for i >= 1, computed by
     * appending tokens[0 .. n-2] to open, empty `lane` chunk by chunk, under the BF16 head: a
     * scored token may lie far from the best ones, whose logits alone the sampling path takes from
     * it. Every head call reads that whole matrix from host memory. Synchronizes the stream.
     */
    [[nodiscard]] std::vector<float> score(std::int32_t lane, std::span<const std::int32_t> tokens,
                                           ExpertResidency& experts);

    [[nodiscard]] std::int32_t max_chunk_tokens() const noexcept { return max_chunk_tokens_; }

    // Device bytes of the activations at the widest call, and of the rest of the scratch.
    [[nodiscard]] std::size_t activation_bytes() const {
        return persistent_bytes_ + scratch_layout(max_columns_, 0).activation_bytes;
    }

    [[nodiscard]] std::size_t workspace_bytes() const {
        return scratch_.bytes - scratch_layout(max_columns_, 0).activation_bytes;
    }

    // The scratch beyond a round's layout as record-sized slots, lowest first: the residency's
    // scratch copy slots, of which a prefill call takes those its layout reaches.
    [[nodiscard]] std::span<std::byte* const> scratch_slots() const noexcept {
        return scratch_slots_;
    }

private:
    // The stream a piece of a block's work is enqueued on (see the class comment).
    enum class Queue : std::uint8_t { Main, Side };
    // Whether a forward over a lane's tokens writes the MTP head's history rows.
    enum class MtpRows : std::uint8_t { Write, Skip };

    // One sub-chunk's activations. The chunk-wide ones (token_ids, slots, streams, expert_ids,
    // route_weights, latent and hidden) view the sub-chunk's columns of the chunk; every other one
    // is sub-chunk scratch that starts at column 0.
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

    // The scratch of a call of some number of token columns whose prefill attention reads some
    // number of K|V rows (none in a round): the activations in declaration order, the main and the
    // side stream's workspace, then the row window, each from a 256-byte boundary.
    struct ScratchLayout {
        std::size_t activation_bytes      = 0;
        std::size_t workspace_offset      = 0;
        std::size_t workspace_bytes       = 0;
        std::size_t side_workspace_offset = 0;
        std::size_t side_workspace_bytes  = 0;
        std::size_t window_codes_offset   = 0;
        std::size_t window_scales_offset  = 0;
        std::size_t bytes                 = 0;
    };

    // Columns every round's scratch is laid out at, so that the round's calls and settle_round
    // share their activations.
    [[nodiscard]] std::int32_t round_columns() const noexcept {
        return state_.lanes() * kVerifyWidth;
    }
    template <class Visit>
    static void visit_activations(std::int32_t columns, Visit&& visit);
    [[nodiscard]] ScratchLayout scratch_layout(std::int32_t columns, std::int32_t rows) const;
    // Points full_, the workspaces and the row window at the layout.
    void bind_scratch(const ScratchLayout& layout, std::int32_t columns, std::int32_t rows);
    // Start a call: exchange the scratch the call needs or frees with the residency, whose copies
    // live in the rest, and lay the scratch out. Both precede the call's first write to it.
    void begin_prefill(std::int32_t columns, std::int32_t rows, ExpertResidency& experts);
    void begin_round(ExpertResidency& experts);

    // Where a pass's GDP state goes. InPlace advances the lane slots (a prefill chunk or a decode
    // round). Recorded, for a speculative round (lane == -1), reads the lane slots, leaves its
    // projection, gating and convolution key/value outputs in State::round_records and publishes
    // nothing until settle_round folds the accepted columns.
    enum class GdpRound : std::uint8_t { InPlace, Recorded };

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
        GdpRound gdp             = GdpRound::InPlace;
        // Device I32 [B]: each row's valid columns in [1,W]; null when all W are valid. Invalid
        // columns leave the convolution windows unchanged.
        Tensor valid_columns;
        ExpertTraffic traffic = ExpertTraffic::Decode;

        [[nodiscard]] std::int32_t columns() const noexcept { return width * rows; }
    };

    // One sub-chunk of a pass: its own Pass, its activations, and its first column in the chunk.
    struct SubChunk {
        Pass pass;
        Activations a;
        std::int32_t first = 0;
    };

    // Pinned host image of a call's uploaded inputs, each field 16-byte aligned as the Ops'
    // selector operands require: a decode round's row lanes and DSA slots, the sampling rows' RNG
    // positions, report flags and configurations, and a speculative round's anchors, draft
    // extents, valid columns and the DSA slots of its verification columns
    // ([W,B]), its MTP history rows ([W,B]) and its draft steps (step i's B rows at
    // kMaxLanes * i).
    struct Ingress {
        alignas(16) std::array<std::int32_t, kMaxLanes> lanes;
        alignas(16) std::array<std::int32_t, kMaxLanes> slots;
        alignas(16) std::array<std::int32_t, kMaxLanes> positions;
        alignas(16) std::array<std::int32_t, kMaxLanes> report;
        alignas(16) std::array<ops::SamplingConfig, kMaxLanes> sampling;
        alignas(16) std::array<std::int32_t, kMaxLanes> anchors;
        alignas(16) std::array<std::int32_t, kMaxLanes> extents;
        alignas(16) std::array<std::int32_t, kMaxLanes> valid_columns;
        alignas(16) std::array<std::int32_t, kVerifyWidth * kMaxLanes> verify_slots;
        alignas(16) std::array<std::int32_t, kVerifyWidth * kMaxLanes> history_slots;
        alignas(16) std::array<std::int32_t, kMaxDrafts * kMaxLanes> draft_slots;
    };

    // Pinned host image of a sampling call's or a speculative round's results: per row and
    // column the token and its log probability, kTopLogprobs ranked alternatives per column, and
    // a round's licensed counts and accepted draft counts per row.
    struct Egress {
        alignas(16) std::array<std::int32_t, kVerifyWidth * kMaxLanes> tokens;
        alignas(16) std::array<float, kVerifyWidth * kMaxLanes> logprobs;
        alignas(16) std::array<std::int32_t, kTopLogprobs * kVerifyWidth * kMaxLanes> top_ids;
        alignas(16) std::array<float, kTopLogprobs * kVerifyWidth * kMaxLanes> top_logprobs;
        alignas(16) std::array<std::int32_t, kMaxLanes> counts;
        alignas(16) std::array<std::int32_t, kMaxLanes> accepted;
    };

    // The activations of the pass columns [first, first + count): the chunk-wide activations'
    // columns there, and the first `count` columns of every other one. Requires count <=
    // kSubChunkTokens and first + count <= the columns of the bound layout.
    [[nodiscard]] Activations columns(std::int32_t first, std::int32_t count) const;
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

    // Throws std::logic_error while a speculative round awaits settle_round.
    void require_resolved() const;
    // Replaces the best logits of all tokens by the BF16 head's in the columns of every row that
    // reports its log probabilities, which are those of the unmasked distribution, after sampling
    // under a mask: such a row's sampling replaced only allowed tokens' logits. Row b owns columns
    // [b * width, (b + 1) * width). Runs after sampling, which must not depend on the report.
    void rescore_reported(const Tensor& hidden, std::span<const ops::SamplingConfig> configs,
                          std::span<const std::int32_t> report, std::int32_t width, Tensor& logits);
    // prefill() with the choice of writing the MTP history rows (score() skips them).
    Tensor prefill_chunk(std::int32_t lane, std::span<const std::int32_t> tokens,
                         ExpertResidency& experts, MtpRows mtp_rows);

    // Embeds the uploaded token ids of a pass's sub-chunks (in column order, together covering
    // its columns) and runs the block sequence and the final read over them, block by block,
    // leaving the final normed hidden states in their chunk-wide `hidden` columns.
    void run_blocks(std::span<SubChunk> subs, ExpertResidency& experts);
    // An MXFP8 projection out = w x under LinearPolicy::AllowA8 on `queue`: Linear takes the
    // block-scaled A8 route (the served MXFP8 activation function) at prefill widths and keeps A16
    // at decode, verification and draft widths, below its A8 threshold. Its activation codes take
    // the queue's workspace (workspace_, or side_workspace_ when present), so no caller holds an
    // allocation of it across the call.
    void project(const Tensor& x, const Weight& w, Tensor& out, Queue queue);

    [[nodiscard]] cudaStream_t stream(Queue queue) const noexcept {
        return queue == Queue::Main ? stream_ : side_stream_.get();
    }

    // Orders the side stream after every piece of work enqueued on the main stream so far.
    void fork_side();
    // Records `done` on the side stream after the work enqueued on it so far.
    void record_side(const CudaEvent& done);
    // Orders the main stream after the side work that `done` was last recorded after.
    void wait_side(const CudaEvent& done);
    void gdp_mixer(const GdpWeights& w, std::int32_t gdp_index, const Pass& pass, Activations& a);
    // A sparse-MQA mixer over `dsa` reading a.x_mix: attention_query projects the queries,
    // attention_append writes the pass's key, value and indexer-key rows at its slots, and
    // attention_read selects and attends, leaving the output projection in a.mixer_update. A round
    // reads the selected rows from the layer's row cache, which it fills first; a prefill chunk
    // reads them from row_window_, where run_blocks stages the lane's prefix, because its many
    // queries select most of it.
    void attention_append(const AttentionWeights& w, DsaLayer& dsa, const Pass& pass,
                          Activations& a);
    void attention_read(const AttentionWeights& w, DsaLayer& dsa, const Pass& pass, Activations& a);
    // The query projection of a.x_mix, and the indexer query when selection reads it.
    void attention_query(const AttentionWeights& w, const Pass& pass, Activations& a);
    // The MTP head's stem for the pass's columns, hidden BF16 [H,T] and token ids I32 [T]:
    // x0 = projection([norm_e(embed(token)); norm_h(hidden)]) into the first [H,T] of a.streams'
    // storage, a.x_mix = attention_norm(x0), and the history rows appended at the pass's slots.
    // Reads `hidden` before writing anything but a.embedded; leaves a.hidden and a.x_ffn untouched
    // when they are not the inputs.
    void mtp_stem(const Tensor& hidden, const Tensor& token_ids, const Pass& pass, Activations& a);
    // One draft step after mtp_stem: attention, MoE and the output norm, writing the normed output
    // BF16 [H,B] to `out` (which may be the stem's hidden input).
    void mtp_finish(const Pass& pass, Activations& a, ExpertResidency& experts, Tensor& out);
    void relu_ffn(const ReluFfnWeights& w, const Tensor& x, Tensor& hidden, Tensor& update,
                  Queue queue);
    // Routes a sub-chunk from its shortcut read, writes its ids to the pinned host buffer at its
    // first column, with ids_ready_ recorded after them, and computes its latent input.
    void route(const MoeWeights& w, Activations& a, std::int32_t first);
    // Waits for the routed ids of the pass's first `columns` columns (ids_ready_) and prepares the
    // residency's table for routed layer `layer` over all of them.
    [[nodiscard]] PreparedExperts prepare_routed(std::int32_t layer, std::int32_t columns,
                                                 ExpertTraffic traffic, ExpertResidency& experts);
    // A sub-chunk's routed update into a.routed through the prepared table.
    void routed_update(const MoeWeights& w, const PreparedExperts& prepared, Activations& a);
    // Computes the logits of the columns of `hidden`, one per configuration, samples them, copies
    // the results to the Egress and synchronizes.
    [[nodiscard]] SampledRows sample_hidden(const Tensor& hidden,
                                            std::span<const ops::SamplingConfig> configs,
                                            std::span<const std::int32_t> positions,
                                            std::span<const std::int32_t> report,
                                            std::int32_t purpose);

    const ModelView& model_;
    State& state_;
    cudaStream_t stream_           = nullptr;
    std::int32_t max_chunk_tokens_ = 0;
    std::int32_t max_columns_      = 0; // of the widest call
    std::vector<DeviceBuffer> buffers_;
    std::size_t persistent_bytes_ = 0; // of buffers_
    // The activations, workspaces and K|V row window of the current call (ScratchLayout).
    ScratchLayout round_layout_;
    DeviceBuffer scratch_;
    std::vector<std::byte*> scratch_slots_;
    bool round_scratch_ = true; // laid out for rounds
    Activations full_{};
    // A prefill call's device copy of its lane's K|V rows in the current layer (State::stage_rows).
    ops::DsaRows row_window_;
    Tensor logits_; // BF16 [kVocabRows, max(kScoreColumns, lanes * kVerifyWidth)]
    // Device images of Ingress and Egress, and score()'s per-column targets and results.
    Tensor ingress_device_;
    Tensor egress_device_;
    Tensor score_targets_;      // I32 [max_chunk_tokens]
    Tensor score_logprobs_;     // FP32 [max_chunk_tokens]
    Tensor score_top_ids_;      // I32 [1, kScoreColumns]: the unused rank-1 alternatives
    Tensor score_top_logprobs_; // FP32 [1, kScoreColumns]
    Tensor row_enabled_;        // I32 [1] holding 1
    // A speculative round's device scratch: draft steps I32 [lanes, kMaxDrafts] step-major (step
    // i's B tokens at i * B: each step's argmax and the next step's tokens), the same drafts I32
    // [K, B] row-major as the verification Ops read them (row b's K drafts at b * K), greedy
    // targets I32 [kVerifyWidth * lanes], the accept Op's lengths and anchors I32 [lanes], and
    // the draft steps' hidden columns BF16 [H, lanes]. Null without the drafter.
    Tensor draft_steps_;
    Tensor drafts_;
    Tensor targets_;
    Tensor lengths_;
    Tensor next_anchors_;
    Tensor mtp_in_;
    std::optional<CudaStream> mask_stream_;
    std::optional<qwen3_6::TokenMaskExchange> token_masks_;
    std::array<std::exception_ptr, kMaxLanes> mask_row_errors_{};
    std::array<std::int32_t, kMaxLanes> raw_counts_{}, raw_accepted_{};
    std::array<std::uint8_t, kMaxLanes> mask_valid_{};
    // The pending speculative round: its width, rows and lanes, until settle_round.
    bool round_pending_       = false;
    std::int32_t round_width_ = 0;
    std::array<std::int32_t, kMaxLanes> round_lanes_{};
    std::int32_t round_rows_ = 0;
    WorkspaceArena workspace_;
    // The side stream and its projection workspace (see the class comment), absent when no side
    // projection takes the A8 route at the bound layout's width, as in every round.
    CudaStream side_stream_;
    std::optional<WorkspaceArena> side_workspace_;
    PinnedHostBuffer ingress_;
    PinnedHostBuffer egress_;
    PinnedHostBuffer tokens_;          // I32 [max_columns]: the uploaded token ids
    PinnedHostBuffer host_expert_ids_; // I32 [k,max_columns]
    // Completes when the latest route's ids are in host_expert_ids_.
    CudaEvent ids_ready_{cudaEventDisableTiming};
    CudaEvent uploaded_{cudaEventDisableTiming};
    // fork_side's record on the main stream, and the shared expert's completion on the side stream.
    CudaEvent forked_{cudaEventDisableTiming};
    CudaEvent shared_done_{cudaEventDisableTiming};
};

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
