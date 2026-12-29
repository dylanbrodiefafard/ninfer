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
#include "targets/mistral5/impl/runtime/expert_helper_masks.h"
#include "targets/mistral5/impl/runtime/expert_helpers.h"
#include "targets/mistral5/impl/runtime/expert_placement_planner.h"
#include "targets/mistral5/impl/runtime/expert_cache_policy.h"
#include "targets/mistral5/impl/runtime/routed_expert_store.h"
#include "targets/mistral5/impl/runtime/state.h"

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/sampling.h"
#include "runtime/engine/paged_program/program_types.h"
#include "targets/qwen3_6/impl/frontend/token_masks.h"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

// Ranked alternatives a sampled token reports (the paged-Program contract's kTopLogprobs).
inline constexpr std::int32_t kTopLogprobs = runtime::paged_program::kTopLogprobs;

// How a Forward's own streams compete for the device. The compute stream is the caller's.
struct ForwardStreams {
    // Of the side, latent, recurrence and mask streams (see Forward's side_stream_).
    StreamPriority side = StreamPriority::Highest;
    // Of every stream; the caller gives its compute stream the same.
    StreamSms sms;
};

// Whether a prefill chunk computes the head of its last column into the lane's tail logits.
enum class ChunkTail : std::uint8_t { Skip, Capture };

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

// Where settle_round folds a round's accepted columns into the lanes' GDP slots. Both give the same
// bits.
enum class RoundFold : std::uint8_t {
    // On a stream of its own, at the lowest priority, beside the next round's draft steps.
    Beside,
    // On the compute stream, before anything the next round enqueues.
    InOrder,
};

/**
 * Runs lanes' tokens through the Geometry::blocks blocks and the head on one compute stream. At
 * every MoE block the router reads the block-start streams, so the block's routed ids are copied
 * to the host on a control stream while the mixer and the shared expert are enqueued; the host then
 * waits for them and the ExpertResidency prepares the block's table (and, in a decode-width call,
 * its promotions) before the routed experts are enqueued.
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
 * A block's work that does not depend on its main-stream work runs concurrently on a side stream:
 * the routing (the shortcut read, the router, the routed ids and, on a stream of its own beside
 * them, the latent input) beside the mixer, the GDP z|a|b projection and gating beside the q|k|v
 * projection, the attention and indexer queries beside the key/value append, and the shared expert
 * beside the routed experts.
 * The side work runs the same Ops on the same inputs, so the result does not depend on the
 * overlap. In a pass of one sub-chunk each write of the wide residual also forms the reads that
 * follow it (wide_residual_write_read), the next block's shortcut read included, with the bits of
 * separate reads; several sub-chunks share the readers' output buffers and read on their own. A
 * lane's GDP mixer of at least 2 * kGdpPieceTokens columns overlaps with itself: the inputs of one
 * piece of columns are computed on the main stream while the recurrence of the piece before runs on
 * a stream of its own (gdp_pieces).
 * The GDP fold that commits a speculative round runs beside the next round's draft steps, which use
 * no GDP state (settle_round, RoundFold); the main stream waits for it at the first GDP mixer.
 * The main stream waits for every side segment before the block ends and before any main-stream
 * write to what the segment reads, so completing the main stream completes all work but the latest
 * fold.
 *
 * With expert helpers (runtime/expert_helpers.h), the trunk's MoE blocks split: the side segment
 * that routes a block also selects each helper's routes and sends it their latent inputs, before
 * the mixer runs; the routed experts then compute only the records no helper computes, and the
 * block waits for the helpers' FP32 partial sums, which the kernel of the latent norm adds. A
 * prefill chunk sends one request per sub-chunk on a link stream of its own, so the copies do not
 * hold up the mixers' side work, and takes the answers on another one (request_answer), so that an
 * answer arrives while the main stream still computes the local experts. The host queues every
 * request of a block before its first wait for an answer, since streams may share a hardware queue.
 * The MTP head never uses a helper. Which records a round computes where is fixed before its first
 * fork to the side stream (publish_split_masks). A round with helpers is joined on all devices
 * before the call that reads its results returns; a prefill chunk with helpers therefore returns
 * with its work complete. A failed helper throws there.
 *
 * The model, the state and the helpers must outlive the object, which owns the chunk-wide
 * activations of calls of up to max(max_chunk_tokens, max_round_columns(state.lanes())) columns,
 * the other activations for max(min(max_chunk_tokens, kSubChunkTokens),
 * max_round_columns(state.lanes())) columns, the head's logits for max(kScoreColumns, lanes)
 * columns, the routed-expert, attention and sampling workspace, the side stream's projection
 * workspace, and the pinned staging of each call's inputs and results. Calls come from one thread;
 * each returns with its device work enqueued, and the sampling calls and score() return with it
 * complete. Argument errors throw std::invalid_argument before any work is enqueued; a CUDA failure
 * throws and leaves the involved lanes' state unspecified (they must be closed).
 */
class Forward {
public:
    // Columns of one head call in score(): the logits buffer holds at least this many.
    static constexpr std::int32_t kScoreColumns = 64;
    // The widest round whose logits come from the MXFP8 head: beyond it, reading the matrix and
    // rescoring take as long as the BF16 head.
    static constexpr std::int32_t kRescoreMaxColumns = 45;
    // The widest prefill chunk.
    static constexpr std::int32_t kMaxChunkTokens = 16384;
    // The widest sub-chunk a pass's mixers and FFNs run at once.
    static constexpr std::int32_t kSubChunkTokens = 4096;
    static_assert(
        kMaxChunkTokens % kSubChunkTokens == 0,
        "a prefill chunk splits into at most kMaxChunkTokens / kSubChunkTokens sub-chunks");

    // Columns of one piece of a lane's GDP mixer (gdp_pieces).
    static constexpr std::int32_t kGdpPieceTokens = 1024;
    static_assert(kGdpPieceTokens % 128 == 0,
                  "every column keeps its place in the projections' token tiles");
    static_assert(kGdpPieceTokens >= 192,
                  "every piece takes the A8 route of the undivided columns (ninfer/ops/linear.h)");

    // max_chunk_tokens in [1, kMaxChunkTokens]; throws std::invalid_argument otherwise. `stream`
    // is the compute stream every call enqueues on, `streams` places the others. `helpers` is null
    // without expert helpers; with them, place_experts must follow before the first forward call.
    // `mxfp8_head`, which must outlive the Forward, is the MXFP8 copy of the output head for the
    // rounds (round_logits), or null; it requires a State with the drafter. Published preparation
    // reserves readback space for MTP steps; Program binds a table only after placement qualifies.
    Forward(const ModelView& model, State& state, std::int32_t max_chunk_tokens,
            cudaStream_t stream, ExpertHelpers* helpers, const ForwardStreams& streams = {},
            const Weight* mxfp8_head = nullptr, RoutedPrepare prepare = RoutedPrepare::Host);

    enum class DrainMode : std::uint8_t { Inference, Teardown };

    ~Forward() { drain(DrainMode::Teardown); }

    struct PrefillWaits {
        double route_ids_seconds   = 0.0;
        double helper_join_seconds = 0.0;
    };

    void observe_prefill_waits() noexcept { observe_prefill_waits_ = true; }

    // Only read by the owner after prefill has returned (after joining its worker, if any).
    [[nodiscard]] PrefillWaits prefill_waits() const noexcept { return prefill_waits_; }

    Forward(const Forward&)            = delete;
    Forward& operator=(const Forward&) = delete;

    // With helpers only, once: takes the homes of the records. Prefill splits by them alone, and so
    // do decode rounds until the first publish_split_masks. Throws std::invalid_argument for a
    // record at home on a helper that does not exist, which nothing would compute.
    void place_experts(const mistral5::ExpertPlacement& placement);

    // Binds the cache's published generation for decode only. Prefill never reads this view.
    void bind_published_table(PublishedExpertTable table);

    void release_published_table() noexcept { published_table_.reset(); }

    [[nodiscard]] std::span<const std::int32_t> draft_route_ids() const noexcept;

    // With helpers only, between rounds: from the next decode or verification round on, helper h
    // computes the experts of helper_masks[h] (a table of kExpertMaskTableWords words, bit set =
    // computed by h) and the RTX 5090 every other one. Throws std::logic_error for an expert that
    // is not at home on h: h holds no record of it.
    void publish_split_masks(std::span<const std::span<const std::uint32_t>> helper_masks);

    // With helpers only: the trunk routes of the latest decode or verification round, layer after
    // layer, valid until the next forward call. The round's results have been read.
    [[nodiscard]] mistral5::RoundUse round_use() const;
    // Host copy of the published complement mask for the settled round, in trunk layer order.
    // Valid until the next mask upload.
    [[nodiscard]] std::span<const std::uint32_t> round_helper_elsewhere(std::size_t helper) const;

    // Cancels an open helper round, then waits for every stream this Forward enqueues on: the
    // compute, side, latent, recurrence, fold, link, answer and mask streams. A call that threw can
    // leave work queued there that reads this Forward's buffers and pinned staging, and the compute
    // stream's MoE work reads the ExpertResidency's records. Inference cleanup watches joins;
    // teardown abandons any open split and joins unwatched. Errors are ignored in both cases.
    void drain(DrainMode mode, ExpertTraffic traffic = ExpertTraffic::Decode) noexcept;

    // On fatal failure, stop watching the open split without joining it. Its buffers and streams
    // remain owned by this Forward until teardown.
    void abandon_split() noexcept;

    /**
     * Appends `tokens` (ids in [0, kVocabRows), 1 <= T <= max_chunk_tokens) to open `lane` at
     * positions [committed, committed + T) and advances the lane by T. With ChunkTail::Capture the
     * head of the last column replaces the lane's tail logits. Returns the chunk's final normed
     * hidden states BF16 [H,T] (device memory, valid until the next call). Requires committed + T
     * within the lane's reservation.
     */
    Tensor prefill(std::int32_t lane, std::span<const std::int32_t> tokens,
                   RoutedExpertStore& experts, ChunkTail tail);

    /**
     * One decode round: lanes[i] (distinct open lanes, 1 <= B <= state.lanes()) appends tokens[i]
     * at its committed position and advances by one; the head of every row replaces the row's lane
     * tail logits and stays in the logits buffer for sample(). Requires a State without the
     * drafter, whose rounds go through speculate().
     */
    void decode(std::span<const std::int32_t> lanes, std::span<const std::int32_t> tokens,
                RoutedExpertStore& experts);

    /**
     * One speculative round over rows lanes[i] (distinct open lanes with committed >= 1, 1 <= B <=
     * state.lanes()), each appending anchors[i] at its committed position n_i. With k in [1,
     * round_draft_limit(B)] the MTP head first drafts k tokens per row greedily from the row's
     * pending hidden column and anchor (positions n_i - 1 .. n_i + k - 2); row i verifies the
     * anchor and its first extents[i] drafts (extents[i] in [0,k], and n_i + extents[i] < its
     * reservation) as columns of one pass of width k + 1, which reads the rows' GDP lane slots and
     * records its GDP inputs (State::round_records) without publishing state. Acceptance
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
              std::span<const qwen3_6::OutputSession* const> outputs, RoutedExpertStore& experts);

    /**
     * Commits the pending speculative round: row i with counts[i] >= 1 (at most its packet count)
     * keeps the effects of its first counts[i] columns: its GDP state, tail logits and pending
     * hidden column become those after column counts[i] - 1, and it advances by counts[i]. A row
     * with count 0 keeps its state from before the round. Returns with the work enqueued. The GDP
     * fold of RoundFold::Beside runs on a stream of its own, after everything enqueued on the
     * compute stream so far: this Forward waits for it before its next GDP mixer, the State's
     * functions before they touch a slot, and any other reader calls State::join_fold.
     */
    void settle_round(std::span<const std::int32_t> counts, RoundFold fold = RoundFold::Beside);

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

    // Copies the lane's tail logits into the logits buffer's first column (with the MXFP8 head,
    // computes them there from the lane's pending hidden column with the BF16 head, since a round's
    // were rescored for its own token mask) and samples it as sample() does, keyed by the lane's
    // last committed position and kSamplePurposePrefill.
    [[nodiscard]] SampledRows sample_retained(std::int32_t lane, const ops::SamplingConfig& config,
                                              bool report);

    /**
     * Teacher-forced log-probabilities log p(tokens[i] | tokens[0..i)) for i >= 1, computed by
     * appending tokens[0 .. n-2] to open, empty `lane` chunk by chunk. Synchronizes the stream.
     */
    [[nodiscard]] std::vector<float> score(std::int32_t lane, std::span<const std::int32_t> tokens,
                                           RoutedExpertStore& experts);

    [[nodiscard]] std::int32_t max_chunk_tokens() const noexcept { return max_chunk_tokens_; }

    [[nodiscard]] std::size_t activation_bytes() const noexcept { return activation_bytes_; }

    [[nodiscard]] std::size_t workspace_bytes() const noexcept {
        return workspace_.capacity() + (side_workspace_ ? side_workspace_->capacity() : 0);
    }

private:
    // Which split masks a pass reads: the homes for prefill, the published ones for rounds.
    struct SplitMasks {
        explicit SplitMasks(const Tensor& device) : tables(device), staging(device.bytes()) {}

        Tensor tables; // I32 [16,28,1 + helpers]: build_split_masks' output
        // Its upload source, rewritten only after `uploaded`.
        PinnedHostBuffer staging;
        CudaEvent uploaded{cudaEventDisableTiming};
    };

    // One layer's rows of a SplitMasks.
    struct LayerMasks {
        Tensor local;
        std::array<Tensor, kMaxExpertHelpers> elsewhere;
    };

    // The stream a piece of a block's work is enqueued on (see the class comment).
    enum class Queue : std::uint8_t { Main, Side, Latent };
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

    // One sub-chunk of a pass: its own Pass, its activations, its first column in the chunk, and
    // where run_blocks left the embeddings of its tokens, BF16 [H,T], which stay there until its
    // final_read.
    struct SubChunk {
        Pass pass;
        Activations a;
        std::int32_t first = 0;
        Tensor embedded    = {};
    };

    // Pinned host image of a call's uploaded inputs, each field 16-byte aligned as the Ops'
    // selector operands require: a decode round's row lanes and DSA slots, the sampling rows' RNG
    // positions, report flags and configurations, and a speculative round's anchors, draft
    // extents, valid columns and the DSA slots of its verification columns
    // ([W,B], at most kMaxRoundColumns), its MTP history rows ([W,B]) and its draft steps (step
    // i's B rows at kMaxLanes * i).
    struct Ingress {
        alignas(16) std::array<std::int32_t, kMaxLanes> lanes;
        alignas(16) std::array<std::int32_t, kMaxLanes> slots;
        alignas(16) std::array<std::int32_t, kMaxLanes> positions;
        alignas(16) std::array<std::int32_t, kMaxLanes> report;
        alignas(16) std::array<ops::SamplingConfig, kMaxLanes> sampling;
        alignas(16) std::array<std::int32_t, kMaxLanes> anchors;
        alignas(16) std::array<std::int32_t, kMaxLanes> extents;
        alignas(16) std::array<std::int32_t, kMaxLanes> valid_columns;
        alignas(16) std::array<std::int32_t, kMaxRoundColumns> verify_slots;
        alignas(16) std::array<std::int32_t, kMaxRoundColumns> history_slots;
        alignas(16) std::array<std::int32_t, kMaxDrafts * kMaxLanes> draft_slots;
    };

    // Pinned host image of a sampling call's or a speculative round's results: per row and
    // column the token and its log probability, kTopLogprobs ranked alternatives per column, and
    // a round's licensed counts and accepted draft counts per row.
    struct Egress {
        alignas(16) std::array<std::int32_t, kMaxRoundColumns> tokens;
        alignas(16) std::array<float, kMaxRoundColumns> logprobs;
        alignas(16) std::array<std::int32_t, kTopLogprobs * kMaxRoundColumns> top_ids;
        alignas(16) std::array<float, kTopLogprobs * kMaxRoundColumns> top_logprobs;
        alignas(16) std::array<std::int32_t, kMaxLanes> counts;
        alignas(16) std::array<std::int32_t, kMaxLanes> accepted;
    };

    // The activations of the pass columns [first, first + count): the chunk-wide activations'
    // columns there, and the first `count` columns of every other one. Requires count <=
    // max_sub_columns_ and first + count <= max_columns_.
    [[nodiscard]] Activations columns(std::int32_t first, std::int32_t count) const;
    [[nodiscard]] Tensor allocate(DType dtype, std::initializer_list<std::int32_t> shape);
    // Device views of an Ingress or Egress field.
    [[nodiscard]] Tensor ingress_field(std::size_t offset, DType dtype,
                                       std::initializer_list<std::int32_t> shape) const;
    [[nodiscard]] Tensor egress_field(std::size_t offset, DType dtype,
                                      std::initializer_list<std::int32_t> shape) const;
    [[nodiscard]] Ingress& ingress() noexcept;
    // Waits until the previous upload has read the pinned staging, so it may be rewritten.
    void wait_staging(ExpertTraffic traffic) const;
    void synchronize_compute(ExpertTraffic traffic) const;
    // Uploads the pinned Ingress and the first `tokens` staged token ids, and records uploaded_.
    void upload(std::int32_t tokens);
    // Checks that every id is in the vocabulary.
    static void check_tokens(std::span<const std::int32_t> tokens);

    // Throws std::logic_error while a speculative round awaits settle_round.
    void require_resolved() const;
    // prefill() with the choice of writing the MTP history rows (score() skips them).
    Tensor prefill_chunk(std::int32_t lane, std::span<const std::int32_t> tokens,
                         RoutedExpertStore& experts, ChunkTail tail, MtpRows mtp_rows);

    // Embeds the uploaded token ids of a pass's sub-chunks (in column order, together covering
    // its columns) and runs the block sequence over them, block by block, leaving the residual
    // streams for final_read. The embeddings are read from host memory, so they are kept for the
    // MTP history rows of the same tokens: a lone sub-chunk's in its scratch, and those of several
    // in their chunk-wide `hidden` columns, which nothing else uses before final_read.
    void run_blocks(std::span<SubChunk> subs, RoutedExpertStore& experts);
    // Reads a sub-chunk's final normed hidden states from its streams into its `hidden` columns.
    // With MtpRows::Write, a.embedded then holds the embeddings of its tokens, as mtp_stem needs
    // them: the caller writes the sub-chunk's history rows before the next one's final_read.
    void final_read(SubChunk& sub, MtpRows rows);
    // An MXFP8 projection out = w x under LinearPolicy::AllowA8 on `queue`: Linear takes the
    // block-scaled A8 route (the served MXFP8 activation function) at prefill widths and keeps A16
    // at decode, verification and draft widths, below its A8 threshold. Its activation codes take
    // the queue's workspace (workspace_, or side_workspace_ when present), so no caller holds an
    // allocation of it across the call. The side and latent streams share side_workspace_: route()
    // alone uses the latent stream, orders it after all earlier side work, and has the side stream
    // wait for it before any later side projection.
    void project(const Tensor& x, const Weight& w, Tensor& out, Queue queue);

    [[nodiscard]] cudaStream_t stream(Queue queue) const noexcept {
        if (queue == Queue::Main) { return stream_; }
        return (queue == Queue::Side ? side_stream_ : latent_stream_).get();
    }

    // Orders the side stream after every piece of work enqueued on the main stream so far.
    void fork_side();
    // Records `done` on the side stream after the work enqueued on it so far.
    void record_side(const CudaEvent& done);
    // Orders the main stream after the side work that `done` was last recorded after.
    void wait_side(const CudaEvent& done);
    void gdp_mixer(const GdpWeights& w, std::int32_t gdp_index, const Pass& pass, Activations& a);
    // The projections and gating of the columns x: `projection`, `decay` and `beta` on the side
    // stream beside `qkv` on the main stream, which then waits for them.
    void gdp_inputs(const GdpWeights& w, const Tensor& x, Tensor& projection, Tensor& qkv,
                    Tensor& decay, Tensor& beta);
    // Advances the lane's convolution window and recurrent state over the columns of `a`, whose
    // gdp_qkv, gdp_decay and gdp_beta are ready on the main stream: the convolution on the main
    // stream, the recurrence on `recurrence`.
    void gdp_advance(const GdpWeights& w, std::int32_t gdp_index, std::int32_t lane, Activations& a,
                     cudaStream_t recurrence);
    // The inputs and recurrences of a lane's 2 * kGdpPieceTokens or more columns, piece after
    // piece. Piece p's recurrence runs on recurrence_stream_ after its inputs and after piece
    // p - 1's, beside the inputs of piece p + 1, which need only the convolution window that piece
    // p's inputs left. Every piece writes its own columns of `a`. The Ops are those of the
    // undivided columns, each column's result depends on no other column of its projection, and the
    // window and the FP32 state pass from piece to piece exactly, so the results are those of the
    // undivided columns bit for bit. The main stream waits for the last recurrence at the end.
    void gdp_pieces(const GdpWeights& w, std::int32_t gdp_index, std::int32_t lane, Activations& a);
    // A sparse-MQA mixer over `state` reading a.x_mix: attention_query forks the queries onto the
    // side stream, attention_append writes the pass's key, value and indexer-key rows at its
    // slots, and attention_read waits for the queries, selects and attends, leaving the output
    // projection in a.mixer_update.
    void attention_append(const AttentionWeights& w, ops::DsaPagedState& state, const Pass& pass,
                          Activations& a);
    void attention_read(const AttentionWeights& w, const ops::DsaPagedState& state,
                        const Pass& pass, Activations& a);
    // The query projection of a.x_mix, and the indexer query when selection reads it, on the side
    // stream; queried_ completes after them.
    void attention_query(const AttentionWeights& w, const Pass& pass, Activations& a);
    // The MTP head's stem for the pass's columns, hidden BF16 [H,T] and the embeddings of their
    // tokens in a.embedded: x0 = projection([norm_e(embedded); norm_h(hidden)]) into the first
    // [H,T] of a.streams' storage, a.x_mix = attention_norm(x0), and the history rows appended at
    // the pass's slots. Reads `hidden` before writing anything; leaves a.hidden, a.embedded and
    // a.x_ffn untouched.
    void mtp_stem(const Tensor& hidden, const Pass& pass, Activations& a);
    // One draft step after mtp_stem: attention, MoE and the output norm, writing the normed output
    // BF16 [H,B] to `out` (which may be the stem's hidden input).
    void mtp_finish(const Pass& pass, Activations& a, RoutedExpertStore& experts, Tensor& out);
    void relu_ffn(const ReluFfnWeights& w, const Tensor& x, Tensor& hidden, Tensor& update,
                  Queue queue);
    // On the side stream: routes a sub-chunk from its shortcut read. The latent input, which needs
    // only the shortcut read, is computed beside that on the latent stream, and the side stream
    // waits for it at the end, so later side work and the caller's event cover both. The caller
    // forks the side stream after the shortcut's producer and waits for the segment before the
    // latent's consumer.
    void route(const MoeWeights& w, Activations& a);
    // On the side stream, after route(): writes a sub-chunk's routed ids to the pinned host buffer
    // from column `first_id_column` on. The host path also records ids_ready_. It follows the
    // request, for which a card waits, while the host needs the ids only for the local experts.
    void copy_ids(const Activations& a, std::size_t first_id_column, ExpertTraffic traffic);
    // The column of host_expert_ids_ where a pass of `columns` columns writes layer `layer`'s ids.
    [[nodiscard]] std::size_t id_column(std::int32_t layer, std::int32_t columns,
                                        ExpertTraffic traffic) const noexcept;
    // Waits for the routed ids of the pass's first `columns` columns (ids_ready_) and prepares the
    // store's table for routed layer `layer` over all of them.
    [[nodiscard]] PreparedExperts prepare_routed(std::int32_t layer, std::int32_t columns,
                                                 ExpertTraffic traffic, RoutedExpertStore& experts);
    // A sub-chunk's routed update into a.routed through the prepared table.
    void routed_update(const MoeWeights& w, const PreparedExperts& prepared, Activations& a);
    // The helper side of a pass; every function below runs only with helpers. begin_split opens the
    // helpers' round for the pass; route_split follows route() for sub-chunk `sub` of trunk layer
    // `layer` on the side stream (and the link stream in prefill); split_update replaces
    // routed_update.
    void begin_split(std::span<const SubChunk> subs);
    void route_split(std::int32_t layer, std::int32_t sub, ExpertTraffic traffic,
                     const Activations& a);
    void split_update(std::int32_t layer, std::int32_t sub, ExpertTraffic traffic,
                      const MoeWeights& w, const PreparedExperts& prepared, Activations& a);
    // Prefill with helpers: queues the arrival of the answer for sub-chunk `sub` of trunk layer
    // `layer`, `tokens` columns, on the answer stream. It waits there for the request's publication
    // (published_) and for the main stream's join of the answer that last used the same buffer
    // (joined_), both queued before it, so no order of the streams on the hardware queues can
    // block; answered_ completes when the answer is in device memory. Main waits for it before the
    // join, which keeps "main has passed the layer's joins" a proof that its answers have left
    // the mailbox, as the next layer's requests need.
    void request_answer(std::int32_t layer, std::size_t sub, std::int32_t tokens);
    [[nodiscard]] ops::MoeExpertBank expert_bank(const MoeWeights& w,
                                                 const PreparedExperts& prepared) const;
    void upload_masks(SplitMasks& masks, std::span<const std::span<const std::uint32_t>> helpers);
    [[nodiscard]] LayerMasks layer_masks(std::int32_t layer, ExpertTraffic traffic) const;
    // Joins the helpers' open round, if any, and throws its failure, or std::runtime_error when a
    // helper has ever sent an infinite or NaN sum. Called wherever the host reads
    // or returns the results of a pass.
    void finish_split();

    // The logits BF16 [kVocabRows,T] of a speculative round's final hidden states BF16 [H,T]. With
    // the MXFP8 head and at most kRescoreMaxColumns columns they are its logits, of which
    // ops::rescore_logits replaces the best of every column by the BF16 head's; otherwise all are
    // the BF16 head's. rescore_masked then does the same for the tokens that `sampling` allows, in
    // the rows with an eligibility bitset; the bitsets must be ready on the main stream.
    void round_logits(const Tensor& hidden, Tensor& logits);
    void rescore_masked(const Tensor& hidden, const ops::SamplingConfig* sampling,
                        std::int32_t width, Tensor& logits);
    [[nodiscard]] bool rescores(std::int32_t columns) const noexcept;

    // Samples the logits buffer's first `rows` columns with the configurations, positions and
    // report flags of the uploaded Ingress, copies the results to the Egress and synchronizes.
    [[nodiscard]] SampledRows sample_uploaded(std::int32_t rows, std::int32_t purpose);

    const ModelView& model_;
    State& state_;
    cudaStream_t stream_           = nullptr;
    std::int32_t max_chunk_tokens_ = 0;
    // Columns of the chunk-wide activations, and of the sub-chunk activations and workspace.
    std::int32_t max_columns_     = 0;
    std::int32_t max_sub_columns_ = 0;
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
    // The mask exchange's copies are kernels and hold up the round's sampling, so its stream has
    // the side stream's priority.
    std::optional<CudaStream> mask_stream_;
    std::atomic<std::uint64_t> completed_mask_rows_{0};
    std::optional<qwen3_6::TokenMaskExchange> token_masks_;
    std::array<std::exception_ptr, kMaxLanes> mask_row_errors_{};
    std::array<std::int32_t, kMaxLanes> raw_counts_{}, raw_accepted_{};
    std::array<std::uint8_t, kMaxLanes> mask_valid_{};
    // settle_round's fold with RoundFold::Beside, null without the drafter. Lowest: the draft steps
    // hold the round up and the fold does not, so it takes the SMs they leave. Many of its CTAs
    // would otherwise be dispatched before the draft steps queued behind it.
    std::optional<CudaStream> fold_stream_;
    // The compute stream's work so far, for the fold to wait for.
    CudaEvent fold_ready_{cudaEventDisableTiming};
    // Whether the compute stream has yet to wait for the latest fold. Only the Forward that ran the
    // round sets it, so one that runs prefill on another thread never touches the State's fold.
    bool fold_open_ = false;
    // The pending speculative round: its width, rows and lanes, until settle_round.
    bool round_pending_       = false;
    std::int32_t round_width_ = 0;
    std::array<std::int32_t, kMaxLanes> round_lanes_{};
    std::int32_t round_rows_  = 0;
    const Weight* mxfp8_head_ = nullptr;
    WorkspaceArena workspace_;
    // The side stream and its projection workspace (see the class comment), absent when no side
    // projection takes the A8 route at any supported width. Its kernels go first: with a helper,
    // the helpers wait for the routing and the requests, whose small kernels otherwise queue for
    // about 30 us behind the 1,056 CTAs of the mixer's q|k|v projection. The mixer has that time,
    // because the block waits for the helper answers later. Priority changes no order and no
    // result. It holds for the eager launches here; a captured graph keeps it only when
    // instantiated with cudaGraphInstantiateFlagUseNodePriority, and otherwise takes the priority
    // of the stream that launches it.
    CudaStream side_stream_;
    // route()'s latent projection, with the same priority for the same reason.
    CudaStream latent_stream_;
    // gdp_pieces' recurrences, absent when no call is wide enough. They limit the mixer's time and
    // take one-warp CTAs, two or three per SM. With the side streams' priority they go before the
    // CTAs of the next piece's q|k|v projection, of which an SM holds one; at the main stream's
    // (ForwardStreams::side) they queue behind them.
    std::optional<CudaStream> recurrence_stream_;
    std::optional<WorkspaceArena> side_workspace_;
    PinnedHostBuffer ingress_;
    PinnedHostBuffer egress_;
    PinnedHostBuffer tokens_; // I32 [max_columns]: the uploaded token ids
    [[nodiscard]] std::size_t draft_id_base() const noexcept;
    PinnedHostBuffer
        host_expert_ids_; // I32 [top_k, columns], with a separate step-major draft tail.
    std::optional<PublishedExpertTable> published_table_;
    std::int32_t draft_route_steps_ = 0;
    // Completes when the latest route's ids are in host_expert_ids_.
    CudaEvent ids_ready_{cudaEventDisableTiming};
    CudaEvent uploaded_{cudaEventDisableTiming};
    // fork_side's record on the main stream, and the side segments' completions: the routing, the
    // GDP gating, the attention queries and the shared expert.
    CudaEvent forked_{cudaEventDisableTiming};
    CudaEvent routed_{cudaEventDisableTiming};
    // route(): the shortcut is there for the latent stream (side stream), the latent input is done
    // (latent stream).
    CudaEvent shortcut_read_{cudaEventDisableTiming};
    CudaEvent latent_ready_{cudaEventDisableTiming};
    CudaEvent gated_{cudaEventDisableTiming};
    // gdp_pieces: the latest piece's inputs are done (main stream), the last recurrence is done
    // (recurrence stream).
    CudaEvent piece_ready_{cudaEventDisableTiming};
    CudaEvent recurred_{cudaEventDisableTiming};
    CudaEvent queried_{cudaEventDisableTiming};
    CudaEvent shared_done_{cudaEventDisableTiming};

    // Expert helpers, null without them, and what only they need.
    ExpertHelpers* helpers_     = nullptr;
    bool observe_prefill_waits_ = false;
    PrefillWaits prefill_waits_;
    std::optional<ExpertTraffic> split_open_; // the kind of the open helper round
    std::int32_t round_columns_ = 0;          // of the latest round, for round_use
    Tensor local_partial_;                    // FP32 [moe.hidden,max_sub_columns]
    // moe_expert_join's nonfinite words, in mapped host memory: set once, they stay set.
    std::optional<PinnedHostBuffer> nonfinite_;
    std::array<std::vector<std::uint32_t>, kMaxExpertHelpers> home_masks_; // per helper
    std::optional<SplitMasks> round_masks_;
    std::optional<SplitMasks> prefill_masks_;
    std::optional<CudaStream> link_stream_;
    // Per sub-chunk: its routes are selected (side stream), its request is published (link stream).
    std::array<std::optional<CudaEvent>, kMaxChunkTokens / kSubChunkTokens> selected_;
    std::array<std::optional<CudaEvent>, kMaxChunkTokens / kSubChunkTokens> published_;
    // The answers of a prefill (request_answer). Per sub-chunk: its answer is in device memory
    // (answer stream). Per answer buffer: the partials it holds, and that the main stream has
    // joined them (main stream).
    std::optional<CudaStream> answer_stream_;
    std::array<std::optional<CudaEvent>, kMaxChunkTokens / kSubChunkTokens> answered_;
    std::array<std::span<const ops::MoeHelperPartial>, ExpertHelpers::kPrefillAnswers> answers_{};
    std::array<std::optional<CudaEvent>, ExpertHelpers::kPrefillAnswers> joined_;
};

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
