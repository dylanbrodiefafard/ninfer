#pragma once

// The Qwen4-family forward pass of 1..12 lanes at the leaf's geometry (config.h): eager prefill
// super-chunks of one lane and lane-batched decode rounds (two CUDA Graphs per batch size) over
// paged QSA state, with optional noncommitting chain recording for speculative qualification.
// See docs/maintainer/qwen3.8-flash-next-plan.md, "Execution design".

#include "targets/qwen4/impl/model_view.h"
#include "targets/qwen4/impl/runtime/cuda_event.h"
#include "targets/qwen4/impl/runtime/expert_residency.h"
#include "targets/qwen4/impl/runtime/ple_feeder.h"
#ifdef NINFER_QWEN4_RESIDENT_EXPERTS
#    include "targets/qwen4/impl/runtime/resident_experts.h"
#endif
#include "targets/qwen4/impl/runtime/state.h"

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/gdn_replay_records.h"
#include "core/tensor.h"
#include "ninfer/ops/moe_expert_cache.h"
#include "ninfer/ops/qsa.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/speculative_round.h"
#include "targets/qwen4/impl/runtime/expert_route_profile.h"
#include "targets/qwen4/impl/runtime/gdn_fold_route.h"
#include "targets/qwen4/impl/runtime/graph_memory.h"
#include "targets/qwen4/impl/runtime/helper_round_split.h"
#include "targets/qwen4/impl/runtime/round_timing.h"
#include "targets/qwen3_6/impl/frontend/token_masks.h"
#ifdef NINFER_QWEN4_EXPERT_HELPER
#    include "targets/qwen4/impl/runtime/expert_helper.h"
#endif

#include <cuda_runtime.h> // cudaStream_t, cudaEvent_t

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

class Dflash;

// Whether an internal prefill boundary needs a tail distribution for exact continuation.
enum class PrefillTail : std::uint8_t { Skip, Capture };

/** Which token columns of a chunk produce vocabulary logits. */
enum class LogitColumns : std::uint8_t {
    // Only the last token of a prefill (its final chunk); the decode case.
    Last,
    // Every token of every chunk; teacher-forced evaluation.
    All,
};

/** Whether decode and verification rounds stage predicted expert records ahead of each layer. */
enum class ExpertStaging : std::uint8_t { Disabled, Enabled };

struct ForwardOptions {
    bool capture_proposal_confidence = false;
    // Flash-Next C1 only. Zero keeps the fused proposal/verification graph.
    float confidence_threshold = 0.0F;
    // Widest sub-chunk, in [1, ops::kMoeMaxTokens]: the token count each layer's Ops take at once.
    // Per-call activations and workspaces are sized for it.
    std::int32_t max_chunk_tokens = 4096;
    // Widest super-chunk, at least max_chunk_tokens: a prefill runs layer-major over this many
    // tokens (each layer over all of the super-chunk's sub-chunks, then the next layer), so a
    // layer's streamed expert records serve every sub-chunk. Its token inputs, n-gram rows and
    // four-stream residual (20 KiB per token) are held for the whole super-chunk.
    std::int32_t super_chunk_tokens = 16384;
    // Complete four-token blocks a QSA query may select beyond its tail.
    ops::QsaSelectBudget select_budget = ops::QsaSelectBudget::Blocks512;
    LogitColumns logits                = LogitColumns::Last;
    // Startup-fixed chain-record capacity; 0 disables recording, otherwise 1..kDflashWidth columns
    // per lane. With DFlash features it is the chain width K + 1 of the draft ceiling, and one
    // speculative graph pair is captured per K in [0, max_verify_width - 1] and batch size.
    std::int32_t max_verify_width = 0;
    // Nonzero entries narrow the captured graph set for a compact batch, not its storage.
    std::array<std::int32_t, kMaxLanes> verify_width_by_batch{};

    [[nodiscard]] std::int32_t verify_width_for(std::int32_t rows) const {
        const auto width = verify_width_by_batch.at(static_cast<std::size_t>(rows - 1));
        return width == 0 ? max_verify_width : width;
    }

    DflashExecution dflash_features = DflashExecution::Disabled;
    // Diagnostic capture of packed verification routes, for expert-admission policy replay.
    bool trace_verify_routes = false;
#ifdef NINFER_QWEN4_RESIDENT_EXPERTS
    // Count every decode and verification layer call's routed set into decode_route_counts
    // (ops::moe_route_count, one launch per layer captured in the round graphs), the source of
    // expert_route_profile(). The slot cache's admit Op counts them in every round; resident
    // experts run no admission, so they count only when a route profile is recorded.
    bool count_decode_routes = false;
#endif
    // Super-chunks of at least window_min_tokens stream each layer's non-resident expert records
    // through one of two VRAM windows of expert_window_bytes (a multiple of 256) and admit
    // nothing; narrower ones take the decode path (admit, fill, commit). The windows are F3 cache
    // slots borrowed for each such super-chunk; they stream only when expert_window_bytes > 0,
    // super_chunk_tokens >= window_min_tokens >= 2 and the F3 pool holds both windows. The
    // defaults (sub-chunk 4096, super-chunk 16384, window from 512 tokens) are the measured choice
    // in docs/maintainer/qwen3.8-flash-next-plan.md ("Prefill measurements").
    std::size_t expert_window_bytes = 0;
    std::int32_t window_min_tokens  = 512;
    // Predictive expert staging of decode and verification rounds (the Forward class comment); it
    // changes no result, only when records cross PCIe. Disabled allocates no staging storage.
    ExpertStaging expert_staging = ExpertStaging::Enabled;
    // Activation profile of the routed experts of prefill sub-chunks (decode and verification
    // rounds are always A16). A16 feeds the expert products BF16 activations; A8 quantizes
    // each gate/up and down input row to E4M3 with an FP32 row scale
    // (moe_activation_quantize's codec, shared by both cards). With an expert helper the profile
    // also fixes the link form: A16 sends the BF16 activations, A8 the E4M3 codes and row scales
    // (half the bytes). See "A8 routed-expert prefill" in the Flash-Next plan for the tradeoff.
    ops::MoeActivationProfile prefill_activation = ops::MoeActivationProfile::A8;
};

/**
 * Called after a head with BF16 logits [kVocabRows, n] on the device (n = 1 for LogitColumns::Last,
 * once per prefill; else the sub-chunk width, once per sub-chunk) and the position of column 0. The
 * tensor is valid until the next forward call; its values are complete once the forward stream
 * reaches this point, so the callback synchronizes the stream before reading it.
 */
using LogitsSink = std::function<void(const Tensor& logits, std::int32_t first_position)>;

/**
 * Optional diagnostic taps of eager chunks (prefill), under the same validity and stream rules as
 * LogitsSink; an empty function is not called.
 *
 *   after_route  after each layer's moe_route, with the routed expert ids I32 [kMoeTopK,T]
 *                (k, token);
 *   after_mixer  before mixer injection, with BF16 input/output [kHidden,T] and the first
 *                position;
 *   after_layer  after every layer, with that layer's BF16 residual [kHidden,4,T] (stream-major
 *                within a token) and the chunk's first position.
 */
struct ForwardObserver {
    std::function<void(std::int32_t layer, const Tensor& expert_ids)> after_route;
    std::function<void(std::int32_t layer, const Tensor& input, const Tensor& output,
                       std::int32_t first_position)>
        after_mixer;
    std::function<void(std::int32_t layer, const Tensor& residual, std::int32_t first_position)>
        after_layer;
};

/**
 * Expert-cache events since the last clear_expert_cache_counts, indexed by ops::MoeExpertCodec:
 * per admitting layer call (streamed super-chunks admit nothing), each distinct eligible routed
 * expert is one lookup, and a miss when its record is not resident, so its moe_expert_record_bytes
 * cross PCIe once (moe_expert_cache_admit's counters). Helper-owned routes are excluded from
 * these local-cache diagnostics, but remain in the global route profile.
 */
struct ExpertCacheCounts {
    std::array<std::int64_t, ops::kMoeCacheCodecTags> lookups{};
    std::array<std::int64_t, ops::kMoeCacheCodecTags> misses{};
};

// The pool whose slots the prefill streaming windows borrow: the F3 pool, the larger one, whose
// 256-aligned slots hold records of either codec packed by moe_expert_cache_window.
inline constexpr ops::MoeExpertCodec kWindowCodec = ops::MoeExpertCodec::F3G32;

// Predictive staging (the Forward class comment). Layer 1 is not staged: its predictor input is
// layer 0's MoE input, which the first speculative graph computes before the host's n-gram gather
// between the two graphs.
inline constexpr std::int32_t kFirstStagedLayer = 2;
// A staged layer's predecessor runs in the same graph or eager pass, which joins its fill-stream
// work: the speculative graphs split the layers at kPleLayer.
static_assert(kFirstStagedLayer > kPleLayer);
// Ranked predictions per token that moe_expert_cache_stage scores: the prefix of moe_route's ten
// that recovered the most missed bytes within the per-layer budget in the recorded C=4/5 traces.
inline constexpr std::int32_t kStagingCandidates = 4;

// Ranked alternatives each sampled token reports (ops::token_logprobs' K).
inline constexpr std::int32_t kReportedAlternatives = 20;

/** How decode runs a round: by replaying the captured graph of its batch size, or eagerly. */
enum class DecodeExecution : std::uint8_t { Graph, Eager };

/** Whether a decode round evaluates its rows' log probabilities and ranked alternatives. */
enum class RoundLogprobs : std::uint8_t { Report, Skip };

/**
 * One sampled token per row of a sampling call, valid until the next prefill_step, sample_last or
 * decode: the token, its log probability and the kReportedAlternatives most probable ids with
 * their log probabilities under the unmodified distribution (temperature 1, every token of the
 * domain, no penalty or eligibility mask), descending with the lower id first on ties.
 */
struct SampledRows {
    std::span<const std::int32_t> tokens;
    std::span<const float> logprobs;
    std::span<const std::int32_t> top_ids; // kReportedAlternatives per row, row-major
    std::span<const float> top_logprobs;   // kReportedAlternatives per row, row-major
};

/**
 * Runs the lanes' tokens through the kLayers layers and the head on one stream, with the
 * expert-cache copies forked onto a second one and joined before the moe_experts that reads them,
 * so every call returns with the second stream joined. Two exceptions: commit_verify returns with
 * its GDN replay fold possibly still running on the fold stream (State::order_after_gdn_writes
 * orders every later GDN access after it), and a speculative round runs its graph A on the priority
 * stream (fork_priority_stream), joined back into the main stream before the call continues.
 *
 * Prefill appends one lane's tokens in super-chunks of at most super_chunk_tokens tokens, each cut
 * into sub-chunks of at most max_chunk_tokens. Per super-chunk at positions [p, p + T): the
 * embedding and hyper_connection_broadcast of every sub-chunk into the super-chunk's four-stream
 * residual, then layer by layer, for each sub-chunk in order (a layer's GDN and QSA state
 * advance sub-chunk by sub-chunk, and a sub-chunk's QSA selection sees the prefix through its
 * own end): (layer 1 only) the n-gram embedding's ple_inject; the mixer read, GDN or QSA mixer
 * and inject; the MoE read, routing, moe_expert_cache_admit, moe_expert_cache_fill of the admitted
 * misses' records into their slots on a second stream, moe_experts (resident records from their
 * slots or, when admit could not place them, from mapped host memory while the fill runs, then
 * the admitted misses from their slots once it completes), moe_expert_cache_commit, and inject.
 * With resident experts (impl/leaf.h) the MoE runs only the read, routing, moe_experts over the
 * static table of ResidentExperts and inject, in prefill and rounds alike; the windows and staging
 * below do not exist. The head is the final read-only hyper-connection read and the vocabulary
 * projection.
 *
 * A super-chunk of at least window_min_tokens tokens (with windows configured) routes to nearly
 * every expert of each layer, so it admits nothing: layer l's non-resident records are copied once
 * into window l % 2 on the fill stream while earlier layers compute (moe_expert_cache_window
 * places them, moe_expert_cache_fill copies them; the copy of layer l + 2 starts once layer l's
 * last sub-chunk has read the window), and every sub-chunk's moe_experts reads them through its
 * deferral. Records past the window stay on mapped reads. The windows' bytes are two runs of
 * consecutive F3 cache slots, borrowed for the super-chunk from just ahead of the CLOCK hand
 * (moe_expert_cache_borrow evicts them, and no admit takes them while lent) and returned empty
 * after its last layer, so between windowed super-chunks, and in decode rounds of other lanes
 * between two of them, the whole pool serves the cache; the rest of the cache is left as the last
 * admitting call left it.
 *
 * A decode round runs B open lanes' next tokens as B rows of one column through the same layer
 * sequence: GDN through the slot-indexed snapshot forms in place (each lane's slot), QSA over the
 * lanes' block-table rows, ple_inject over the lanes' history slots, and one routed-expert call
 * over all B tokens, whose admit sees the union of their experts. Sampling (ops::sample with each
 * row's configuration) and ops::token_logprobs follow the head. With LogitColumns::Last, one graph
 * pair per batch size 1 .. state.lanes() is captured at construction. The first uploads the ingress
 * frame (ids, positions, lanes, sampling configurations) and runs embedding and layer zero while
 * the host gathers n-gram rows. The second uploads those rows from a fixed pinned buffer, runs
 * layers 1..47 and copies the egress back. QSA selection is captured for the lane capacity: the
 * uploaded slot sets each replay's visible prefix.
 *
 * With ExpertStaging::Enabled, decode and verification rounds stage the records predicted for each
 * layer l in [kFirstStagedLayer, kLayers) into VRAM while layer l's mixer runs, a policy-neutral
 * overlay on the cache: on the fill stream, once layer l - 1's MoE input x exists, layer l's router
 * applied to x (bf16_projection and moe_route) predicts every token's ranked experts; after layer l
 * - 1's admitted fill, moe_expert_cache_stage places the best non-resident candidates of the first
 * kStagingCandidates ranks within the layer's byte budget (the bytes the staging fill copies during
 * the measured dense window before the layer routes) in one staging span; and once layer l - 1's
 * moe_experts has read the span, a fill of ops::kMoeStagingFillBlocks CTAs copies them from mapped
 * host memory. Layer l's admit waits only for the stage (which reads the tables admit changes) and
 * runs on the real tables as without staging; its admitted misses are filled from the stage's
 * source column (a device-to-device copy for a staged record) after the staging copy on the fill
 * stream, and moe_experts reads the staged misses admit did not admit from the span through its
 * deferral (moe_expert_cache_defer), whose ready event follows both copies. A copy that outlasts
 * the dense window therefore delays only the deferred experts, while the resident and mapped ones
 * compute. Records, routes, admissions, CLOCK and frequency state, and outputs are exactly those of
 * the round without staging; a wrong prediction costs only its copy. The predictor's input stays
 * valid because layer l - 1's moe_experts waits for its fill, which follows the predictor on the
 * fill stream. The stage column alternates between two columns by layer parity, because layer
 * l - 1's moe_expert_cache_defer on the main stream may still read its column while layer l's
 * stage runs on the fill stream; the source column has one copy, since its only reader, the
 * layer's admitted fill, precedes the next stage on the fill stream. Prefill chunks do not stage.
 *
 * The model, state, feeder and expert residency must outlive the Forward, which owns the chunk
 * activations, the transient workspace (sized at construction for max_chunk_tokens, the lane
 * count and the lane capacity), and the pinned staging. Calls come from one thread. Errors throw
 * before the offending chunk is enqueued where they are argument errors; a CUDA failure throws
 * and leaves the involved lanes' state unspecified (they must be closed).
 */
struct SpeculativeRows {
    std::int32_t width = 0;
    std::span<const std::int32_t> tokens;
    std::span<const std::int32_t> counts;
    // Device acceptance before matcher licensing; only fully published raw walks
    // may train the adaptive policy. Empty for ordinary non-speculative packets.
    std::span<const std::int32_t> raw_counts;
    std::span<const std::int32_t> accepted;
    // Root constraint failures only; hypothetical failures clip counts and retry at the root.
    std::span<const std::exception_ptr> row_errors;
    std::span<const float> calibration;
    std::span<const std::int32_t> verified_extents;
    // Optional pinned selector probabilities [candidate, draft column, compact row]. Valid
    // until the next speculative replay; not part of the published token packet.
    static constexpr std::size_t kProposalCandidates = 16;
    std::span<const float> proposal_q;
    std::span<const float> logprobs;
    std::span<const std::int32_t> top_ids;
    std::span<const float> top_logprobs;
};

// The device results a decode or verification round copies to the host in one transfer at its
// end: the decode admit counters (ops::MoeCacheCounter kinds per codec), then, with a helper,
// the 5090's mailbox stamps, which the round's CUDA views of the mailbox write.
struct RoundResults {
    std::array<std::uint64_t, 4> cache_counters;
    ExpertCudaRoundTimes stamps;
};

// The routed-expert storage a Forward reads (impl/leaf.h): a resident placement's static table, or
// the slot cache that admits records on demand.
#ifdef NINFER_QWEN4_RESIDENT_EXPERTS
using ExpertStorage = ResidentExperts;
#else
using ExpertStorage = ExpertResidency;
#endif

class Forward {
public:
    Forward(const ModelView& model, State& state, PleRowFeeder& feeder, ExpertStorage& experts,
            const ForwardOptions& options, cudaStream_t stream, Dflash* drafter = nullptr
#ifdef NINFER_QWEN4_EXPERT_HELPER
            ,
            ExpertHelper* helper = nullptr
#endif
    );

    // Throws std::invalid_argument unless the options are valid (the constructor's check).
    static void validate(const ForwardOptions& options);

    // With the helper or a resident placement, the graphs the constructor uploaded and the device
    // free bytes before the first capture and after the last upload; all zero otherwise.
    [[nodiscard]] const GraphMemory& graph_memory() const noexcept { return graph_memory_; }

    [[nodiscard]] const ForwardOptions& options() const noexcept { return options_; }

    // Device bytes a Forward over `lanes` lanes of `lane_capacity` tokens each (a State's lane
    // count and page-rounded capacity) allocates, before any State or Forward exists: its
    // super-chunk/sub-chunk activations, decode frames, staging and transient workspace (streaming
    // windows borrow cache slots). CUDA Graph instantiation is not included.
    [[nodiscard]] static std::size_t device_bytes(const ModelView& model,
                                                  const ForwardOptions& options, std::int32_t lanes,
                                                  std::int32_t lane_capacity);

    // The CUDA Graphs a Forward with these options captures at construction over `lanes` lanes:
    // a decode pair per batch size when it samples the last column, and one graph A and two graph
    // B topologies per draft width and batch size with DFlash features.
    [[nodiscard]] static std::size_t graph_count(const ForwardOptions& options,
                                                 std::int32_t lanes) noexcept;

    // Cancels/drains the optional helper, then waits for compute/fill before releasing storage.
    ~Forward();

    Forward(const Forward&)            = delete;
    Forward& operator=(const Forward&) = delete;

    /**
     * Appends the first n = min(remaining.size(), super_chunk_tokens) tokens of `remaining` (each
     * id in [0, kVocabRows), committed + n <= the lane's reservation) to the open `lane` as one
     * super-chunk and returns n. The super-chunk's n-gram rows come from the feeder's prefetch
     * when it holds exactly them for this lane, else from a gather started here (any other pending
     * gather is cancelled); once the last part is uploaded, the gather of the following
     * super-chunk of `remaining` begins on the feeder's thread. Logits go to `sink` (when not
     * empty) per the configured LogitColumns: All, once per sub-chunk in order; Last, only when n
     * == remaining.size(), for the last token, which also leaves that token's logits for
     * sample_last. A positive token_limit bounds an internal checkpoint segment without dropping
     * the remaining lookahead; PrefillTail::Capture also computes and saves its final logits.
     * Synchronizes the stream before returning, so the step's device work is complete
     * (the following super-chunk's row gather may still run on the feeder's thread).
     */
    std::int32_t prefill_step(std::int32_t lane, std::span<const std::int32_t> remaining,
                              const LogitsSink& sink, const ForwardObserver* observer = nullptr,
                              std::int32_t token_limit = 0, PrefillTail tail = PrefillTail::Skip);

    // prefill_step until `tokens` (non-empty) are all appended.
    void prefill(std::int32_t lane, std::span<const std::int32_t> tokens, const LogitsSink& sink,
                 const ForwardObserver* observer = nullptr);

    /**
     * Samples the next token after a prefill_step that completed a prompt with LogitColumns::Last:
     * ops::sample over [0, kTokenDomain) of the last token's logits with `config` (device pointers
     * as ops::SamplingConfig requires) at `position`, the last prompt token's position (the RNG
     * key, kSamplePurposePrefill), then ops::token_logprobs. Synchronizes the stream; the result
     * has one row.
     */
    [[nodiscard]] SampledRows sample_last(const ops::SamplingConfig& config, std::int32_t position);
    // Finalizes an exact-prefix hit from the lane's retained BF16 vocabulary logits, without
    // changing its model state. Sampling configuration and RNG belong to the incoming request.
    [[nodiscard]] SampledRows sample_retained(std::int32_t lane, const ops::SamplingConfig& config);

    /**
     * One decode round: row i appends tokens[i] (in [0, kVocabRows)) to open lane lanes[i]
     * (distinct, committed < the lane's reservation) at its committed position, then samples its
     * next token with configs[i] (kSamplePurposeDecode, keyed by that position) and advances the
     * lane by one. With RoundLogprobs::Skip, token_logprobs skips every row and the result's log
     * probabilities and alternatives are unspecified.
     * The host writes the ingress frame and launches embedding and layer zero, gathers n-gram
     * records into the pinned row frame while that work runs, then launches the remaining layers
     * and head. DecodeExecution::Graph (LogitColumns::Last only) replays two graphs for batch
     * size B = lanes.size(); eager execution enqueues the same work. The call synchronizes. The
     * round's logits stay in logits() until the next call. An observer (DecodeExecution::Eager
     * only; a graph replay cannot call the host) sees each layer's routes I32 [kMoeTopK,B] and
     * residual with the ForwardObserver rules. Requires 1 <= B <= state.lanes() and no pending
     * feeder gather of a decoding lane.
     */
    [[nodiscard]] SampledRows decode(std::span<const std::int32_t> lanes,
                                     std::span<const std::int32_t> tokens,
                                     std::span<const ops::SamplingConfig> configs,
                                     RoundLogprobs logprobs          = RoundLogprobs::Report,
                                     DecodeExecution execution       = DecodeExecution::Graph,
                                     const ForwardObserver* observer = nullptr);

    // The split the helper's policy selects for a round of `rows` rows of `width` columns (Whole
    // without a helper).
    [[nodiscard]] HelperRoundSplit round_split(std::int32_t rows,
                                               std::int32_t width) const noexcept;
    /**
     * Evaluates packed chain inputs [width, lanes.size()] without committing their GDN, PLE,
     * n-gram histories or logical frontiers. Requires distinct open lanes, width in
     * [1,max_verify_width], and one valid prefix length in [1,width] per row, fitting its reserved
     * QSA capacity. Invalid-tail tokens must still be valid vocabulary IDs. Provisional QSA slots
     * beyond the frontier are overwritten by subsequent execution. The returned vocabulary logits
     * cover every physical column and are valid until the next forward call; invalid tails are
     * unspecified. Synchronizes the stream. Recording buffers belong to this Forward. `schedule`
     * Whole runs the round unsplit even where the helper's policy would pipeline it, for the
     * pipelined-versus-unsplit qualification.
     */
    [[nodiscard]] Tensor verify(std::span<const std::int32_t> lanes,
                                std::span<const std::int32_t> tokens, std::int32_t width,
                                std::span<const std::int32_t> valid_columns,
                                RoundSchedule schedule);

    // Commits each row's prefix of the most recent verify() call, before any other forward.
    // Counts in [0,valid_columns[b]] are authoritative Engine publication counts. Zero is a
    // strict no-op on canonical model and raw-token state. Returns without waiting: the PLE,
    // tail-logit and pending-feature commits run on the stream, so every later reader of that
    // state is stream-ordered after them (the State and Engine copies on other streams order
    // after the compute stream first), and a device fault surfaces at the next host wait, before
    // anything the committed state produces is published. The GDN replay fold follows them on
    // the fold stream. State::record_gdn_writes marks its end: every Forward call and State GDN
    // copy orders its stream after it, and the next speculative round's drafter runs beside it
    // (speculate()). A batch of at least the deferred-fold row count (set_deferred_gdn_fold_rows)
    // folds only the convolution history there and defers the recurrent prefixes to State (its
    // class comment), copying their records into the pending bank on the fold stream. The
    // pinned commit ingress it uploads is rewritten only by the next commit, which a synchronized
    // verify() or speculate() must precede. Eager verification counts no sampled tokens, so this
    // commit undoes no token counts (resolve_speculative's commit does).
    void commit_verify(std::span<const std::int32_t> commit_counts);
    // Smallest committing batch whose GDN recurrent fold is deferred (gdn_fold_route.h). Only
    // qualification changes it, to 1 or kMaxLanes + 1, to compare both routes in one Program; it
    // may change at any resolved boundary, because no deferred prefix outlives the next
    // verification's preparation. Throws std::invalid_argument for rows < 1.
    void set_deferred_gdn_fold_rows(std::int32_t rows);
    // A highest-priority stream ordered after the work enqueued so far on the Forward's stream;
    // join_priority_stream orders the Forward's stream after the work then enqueued on the
    // priority stream. A pending GDN replay fold runs at the lowest priority, so kernels enqueued
    // here are dispatched ahead of its CTAs rather than after the whole fold grid. Without
    // verification no fold exists and this is the Forward's stream itself. Pairs do not nest.
    [[nodiscard]] cudaStream_t fork_priority_stream();
    void join_priority_stream();
    // Most recent call's feature columns, in chronological/request-major order. Prefill retains
    // only its final 2048 columns; decode and verification retain every physical column.
    [[nodiscard]] Tensor dflash_features() const;
    [[nodiscard]] SpeculativeRows speculate(std::span<const std::int32_t> lanes,
                                            std::span<const std::int32_t> anchors,
                                            std::span<const ops::SamplingConfig> configs,
                                            std::int32_t k, std::span<const std::int32_t> extents,
                                            RoundLogprobs logprobs,
                                            std::span<const qwen3_6::OutputSession* const> outputs,
                                            bool allow_confidence_gate = false);
    // Publishes each row's prefix of the pending speculate() round and commits it (commit_verify's
    // contract). Graph B counted every produced token of a positive-temperature row with token
    // counts, exactly once; a row published short of its produced count has the unpublished
    // tokens' increments undone on the stream, from the round's device egress, before the next
    // round's sampling reads the counts. Between that count and this undo only the round's own
    // accept or sample kernel writes the lane's count column, so the undo leaves exactly the
    // published tokens counted.
    void resolve_speculative(std::span<const std::int32_t> counts);
    // I32 [kMoeTopK,width*rows] routed ids for one layer of the latest unresolved verify frame.
    // Storage remains owned by Forward until the next forward. Throws std::logic_error unless
    // trace_verify_routes is enabled, the frame exists and layer is in [0,kLayers).
    [[nodiscard]] Tensor verify_routes(std::int32_t layer) const;
    // The packed chain [width,rows] of the latest unresolved verify frame, request-major: the
    // tokens verify() received, or the anchors and proposals speculate() verified. Valid until the
    // next forward call; throws std::logic_error without such a frame.
    [[nodiscard]] std::span<const std::int32_t> verify_tokens() const;

    // Host seconds of the last decode round's n-gram gather (including the wait for a pending
    // prefetch's reads) and elapsed stream milliseconds across its split graph/eager work.
    // The intervals overlap; stream time includes any exposed gather wait.
    [[nodiscard]] double last_gather_seconds() const noexcept { return last_gather_seconds_; }

    [[nodiscard]] float last_replay_ms() const noexcept { return last_replay_ms_; }

    // Per-card timing of the last decode (graph or eager) or speculative round (round_timing.h):
    // with a helper from both cards' device stamps, otherwise the 5090 replay span alone. A
    // speculative round's settles when it resolves (resolve_speculative). Eager verification does
    // not update it.
    [[nodiscard]] const RoundSides& last_round_sides() const noexcept { return last_round_sides_; }

    /**
     * Teacher-forced log p(tokens[i] | tokens[0..i)) for i in [1, tokens.size()), tokens.size() >=
     * 2, on the open `lane`: prefills tokens[0 .. size - 1) and evaluates the head over every
     * position in groups of the logits width, with ops::token_logprobs against the next token.
     * Synchronizes the stream.
     */
    [[nodiscard]] std::vector<float> score(std::int32_t lane, std::span<const std::int32_t> tokens);

    // The head's last BF16 logits [kVocabRows, columns] (decode: one column per row of the last
    // round); valid until the next call.
    [[nodiscard]] Tensor logits(std::int32_t count) const;

    // Zeroes the expert-cache counters, which every admit (decode rounds and super-chunks narrower
    // than window_min_tokens) accumulates from construction on; synchronizes the stream.
    void clear_expert_cache_counts();

    // Whether the latest settled decode/verification round had local demand misses, derived
    // from admit's existing cumulative counters before that round's completion fence; a
    // speculative round settles when it resolves. No extra wait.
    [[nodiscard]] bool last_round_had_demand_misses() const noexcept {
        return last_round_demand_misses_;
    }

    // Request rows (zero if no round settled) and local demand misses of the latest settled
    // decode/verification round since the previous take.
    struct RoundDemand {
        std::int32_t rows = 0;
        bool misses       = false;
    };

    // Returns and clears that state, so a boundary that ran no round afterwards reads neither.
    [[nodiscard]] RoundDemand take_round_demand() noexcept {
        return {.rows   = std::exchange(settled_round_rows_, 0),
                .misses = std::exchange(last_round_demand_misses_, false)};
    }

    // Lifetime decode-only totals; never reset by the diagnostic counter clear. Exclusive
    // Forward ownership is required; synchronizes the compute stream before returning.
    [[nodiscard]] ExpertRouteProfile expert_route_profile();

    // Lifetime decode/verification routed-set lookups per record, I64 [kMoeExperts,kLayers] on the
    // device (the route profile's source), which admits on the compute stream increment.
    [[nodiscard]] Tensor decode_route_counts() const { return chunk_.decode_route_counts; }

    // The stream of demand fills and staging, which copy from mapped host records.
    [[nodiscard]] cudaStream_t fill_stream() const noexcept { return fill_stream_.get(); }

#ifdef NINFER_QWEN4_EXPERT_HELPER
    // Lifetime decode/verification mirror totals (unique per layer call): routed mirror-domain
    // records and those computed locally from a mirror. Synchronizes the compute stream.
    struct MirrorCounts {
        std::uint64_t lookups = 0;
        std::uint64_t hits    = 0;
    };

    [[nodiscard]] MirrorCounts expert_mirror_counts();
#endif

    // The counters once the stream's enqueued work completes; synchronizes the stream.
    [[nodiscard]] ExpertCacheCounts expert_cache_counts();

    [[nodiscard]] std::size_t activation_bytes() const noexcept { return activations_.capacity(); }

    [[nodiscard]] std::size_t workspace_bytes() const noexcept { return work_.capacity(); }

    // Bytes the two streaming windows borrow from the expert cache while a windowed super-chunk
    // runs (0 when none stream).
    [[nodiscard]] std::size_t window_bytes() const noexcept;

private:
    // One sub-chunk's host-supplied inputs. The blocks of a super-chunk are allocated first, in
    // order, from the activation arena's base, so the pinned staging mirrors [base, end of the
    // last block) and the first n blocks upload in one copy.
    struct ChunkInputs {
        Tensor token_ids; // I32 [max]
        Tensor slots;     // I32 [max], the QSA state slot of each token (its position)
        Tensor
            positions; // I32 [max,3] storage; a sub-chunk of T views [T,3] axis-major at its start
    };

    /**
     * The decode round's host-written frame, uploaded whole (pinned mirror to a device copy) at
     * the start of every round; row i of a batch of B uses entry i of each array:
     *   tokens          the row's input token id;
     *   lanes           its lane (QSA block-table row, GDN, PLE and count slot);
     *   slots           its position: QSA slot, rotary position and sampling RNG position;
     *   qsa_positions   the QSA Ops' [1,3,B] positions (element 3 i + a, axis a);
     *   rope_positions  ops::rope's [B,3] axis-major positions (element a B + i), written for the
     *                   round's B;
     *   sampling        the row's ops::SamplingConfig;
     *   logprobs        1 when token_logprobs evaluates the row (its row_enabled), else 0.
     * Every array starts 16-byte aligned, as the Ops require.
     */
    struct DecodeIngress {
        alignas(16) std::array<std::int32_t, kMaxLanes> tokens;
        alignas(16) std::array<std::int32_t, kMaxLanes> lanes;
        alignas(16) std::array<std::int32_t, kMaxLanes> slots;
        alignas(16) std::array<std::int32_t, 3 * kMaxLanes> qsa_positions;
        alignas(16) std::array<std::int32_t, 3 * kMaxLanes> rope_positions;
        alignas(16) std::array<ops::SamplingConfig, kMaxLanes> sampling;
        alignas(16) std::array<std::int32_t, kMaxLanes> logprobs;
    };

    // The sampling results, copied back whole after every sampling call (row i at entry i).
    struct SamplingEgress {
        alignas(16) std::array<std::int32_t, kMaxLanes> tokens;
        alignas(16) std::array<float, kMaxLanes> logprobs;
        alignas(16) std::array<std::int32_t, kReportedAlternatives * kMaxLanes> top_ids;
        alignas(16) std::array<float, kReportedAlternatives * kMaxLanes> top_logprobs;
    };

    // A batch of B rows of W columns through the layers: a prefill sub-chunk (B = 1, W tokens of
    // one lane) or a decode round (W = 1, B lanes). Column j of row b is packed column t = b W + j
    // of every [.., T] tensor, T = W B.
    enum class StateMode : std::uint8_t { Commit, Record };

    struct SubChunk {
        // Input block and feeder part of a prefill sub-chunk (0 for decode).
        std::int32_t index = 0;
        // First column of the batch in the super-chunk tensors (0 for decode).
        std::int32_t offset = 0;
        std::int32_t width  = 0;
        std::int32_t rows   = 0;
        // Position of column 0 (prefill observers) and the bound of every query's visible prefix.
        std::int32_t first_position = 0;
        std::int32_t max_visible    = 0;
        // The prefill lane (host), or -1 for a decode round.
        std::int32_t lane = -1;
        Tensor token_ids;      // I32 [T]
        Tensor rope_positions; // I32 [T,3] axis-major
        Tensor slots;          // I32 [W,B]
        Tensor qsa_positions;  // I32 [W,3,B]
        Tensor lanes;          // I32 [B]
        StateMode state_mode = StateMode::Commit;
        Tensor valid_columns;      // I32 [B], recording only.
        Tensor ple_snapshot_slots; // I32 [B], recording only.
        // A half of a pipelined helper round (enqueue_round_chunks): its index (0 first, 1
        // second; -1 for any other chunk), first row within the round, and the round's rows.
        // `offset` is then its first column in the round, and its input tensors are aligned
        // copies in the half's ExpertRoundPanels; it has no token_ids (the round embeds once).
        std::int32_t half       = -1;
        std::int32_t row_offset = 0;
        std::int32_t round_rows = 0;

        [[nodiscard]] std::int32_t tokens() const noexcept { return width * rows; }
    };

    // Persistent tensors, allocated once: the super-chunk ones at super_chunk_tokens columns
    // (S), the sub-chunk ones at max_chunk_tokens columns (max); a batch of T tokens uses the
    // first T columns of each sub-chunk tensor (column-major prefixes are contiguous).
    struct ChunkStorage {
        std::vector<ChunkInputs> input_blocks; // ceil(S / max) blocks
        Tensor ple_rows;                       // U8 [kPle.int8_row_bytes(),16,S]
        Tensor residual;                       // BF16 [kHidden,4,S]
        Tensor block_input;                    // BF16 [kHidden,max], the hyper-connection read
        Tensor write_scale;                    // FP32 [4,max]
        Tensor block_output;                   // BF16 [kHidden,max], mixer or MoE output
        Tensor head_input;                     // BF16 [kHidden,n]
        Tensor logits;                         // BF16 [kVocabRows,n]; n = logit_columns(options)
        // Decode and recording GDN q, k (BF16 [kGdnKeyDim,n]), v and z (BF16 [kGdnValueDim,n]),
        // outside the workspace arena as gdn_input_proj_conv_snapshot requires; n covers every
        // decode row and, when enabled, every packed verify column.
        Tensor decode_gdn_query;
        Tensor decode_gdn_key;
        Tensor decode_gdn_value;
        Tensor decode_gdn_z;
        Tensor ingress; // U8 [sizeof(DecodeIngress)]
        // U8 [sizeof(SamplingEgress)]: ops::sample's tokens, then token_logprobs' log
        // probabilities and alternatives, at the egress struct's offsets, copied back whole.
        Tensor egress;
        Tensor row_enabled; // I32 [1] holding 1: score()'s token_logprobs row selector
        // score(): I32 [S] next-token targets, FP32 [S] their log probabilities, and the
        // alternatives token_logprobs reports (one per logits column, unused).
        Tensor score_targets;
        Tensor score_logprobs;
        Tensor score_top_ids;
        Tensor score_top_logprobs;
        // I64 [2,2] moe_expert_cache_admit counters (kind, codec) for prefill admits.
        Tensor expert_cache_counters;
        // Lifetime-stable addresses shared by eager verification and every decode graph: one
        // RoundResults block, whose cache_counters decode_cache_counters views.
        Tensor round_results;
        Tensor decode_cache_counters; // I64 [2,2]
        Tensor decode_route_counts;   // I64 [kMoeExperts,kLayers]
#ifdef NINFER_QWEN4_EXPERT_HELPER
        // I64 [2]: decode/verification routed mirror-domain records and those resident (mirror
        // hits), the ops::MoeCacheMirrors counters; zero without a helper.
        Tensor decode_mirror_counters;
#endif
        // I64 [512,2]: column b holds the placements of the layer streamed through window b.
        Tensor window_columns;
        Tensor dflash_features;
    };

    static constexpr std::int32_t kVerifyMaxColumns = kDflashWidth * kMaxLanes;

    struct VerifyIngress {
        alignas(16) std::array<std::int32_t, kVerifyMaxColumns> tokens;
        alignas(16) std::array<std::int32_t, kVerifyMaxColumns> slots;
        alignas(16) std::array<std::int32_t, 3 * kVerifyMaxColumns> rope_positions;
        alignas(16) std::array<std::int32_t, 3 * kVerifyMaxColumns> qsa_positions;
        alignas(16) std::array<std::int32_t, kMaxLanes> lanes;
        alignas(16) std::array<std::int32_t, kMaxLanes> valid_columns;
        alignas(16) std::array<std::int32_t, kMaxLanes> ple_snapshot_slots;
        // Row b's deferred GDN prefix (State::gdn_pending), applied by the record Op.
        alignas(16) std::array<ops::GdnPendingFoldRow, kMaxLanes> pending;
    };

    struct VerifyCommitIngress {
        alignas(16) std::array<std::int32_t, kMaxLanes> selectors;
        alignas(16) std::array<std::int32_t, kMaxLanes> enabled;
        alignas(16) std::array<std::int32_t, kMaxLanes> counts;
        // Nonzero for a speculative row whose unpublished tokens' counts the commit undoes.
        alignas(16) std::array<std::int32_t, kMaxLanes> rollback;
    };

    struct SpecIngress {
        alignas(16) std::array<std::int32_t, kMaxLanes> anchors, frontiers, lanes, valid, extents;
        alignas(16) std::array<std::int32_t, kMaxLanes> append_counts, logprobs;
        alignas(16) std::array<std::int32_t, kDflashWidth * kMaxLanes> append_positions;
        alignas(16)
            std::array<std::int32_t, kDflashSwa.kv_heads * kDflashWidth * kMaxLanes> backup_slots;
        alignas(16) std::array<ops::SamplingConfig, kMaxLanes> configs;
    };

    struct SpecEgress {
        alignas(16) std::array<std::int32_t, kDflashMaxK * kMaxLanes> drafts;
        alignas(16) std::array<std::int32_t, kDflashWidth * kMaxLanes> tokens, verify_ids;
        alignas(16) std::array<std::int32_t, kMaxLanes> counts, accepted;
        alignas(16) std::array<float, ops::kPLessProposalCalibrationTemperatureCount * kDflashMaxK *
                                          kMaxLanes> calibration;
        alignas(16) std::array<float, kDflashWidth * kMaxLanes> logprobs;
        alignas(
            16) std::array<std::int32_t, kReportedAlternatives * kDflashWidth * kMaxLanes> top_ids;
        alignas(
            16) std::array<float, kReportedAlternatives * kDflashWidth * kMaxLanes> top_logprobs;
    };

    // Predictive staging (the class comment): the predictor's control, ids, weights and shared
    // scale over the widest round's tokens, the I64 [512,2] stage columns (column l % 2 for layer
    // l), the I64 [512] source column and deferral, and the staging span; empty with
    // ExpertStaging::Disabled.
    struct StagingStorage {
        Tensor control;  // FP32 [kMoeControlRows,T]
        Tensor ids;      // I32 [kMoeTopK,T]
        Tensor weights;  // FP32 [kMoeTopK,T]
        Tensor shared;   // FP32 [T]
        Tensor stage;    // I64 [512,2]
        Tensor source;   // I64 [512]
        Tensor deferred; // I64 [512]: a staged layer's moe_experts deferral
        DeviceSpan span; // staging_span_bytes(widest round)
    };
    template <class Allocator>
    static StagingStorage allocate_staging(Allocator& allocator, const ForwardOptions& options,
                                           std::int32_t lanes);
    [[nodiscard]] static std::size_t plan_staging_bytes(const ForwardOptions& options,
                                                        std::int32_t lanes);
    // Whether `layer` of `chunk` stages (ExpertStaging::Enabled, an unstreamed round, layer >=
    // kFirstStagedLayer).
    [[nodiscard]] bool stages(std::int32_t layer, const SubChunk& chunk, bool streamed) const;

    struct VerifyStorage {
        Tensor ingress;
        Tensor
            ple_states; // BF16 [9,kPleKeyRows,C + W*C]; canonical copies precede compact snapshots.
        Tensor convolution_records;
        Tensor key_records;
        Tensor value_records;
        Tensor gate_records;
        // Pending record bank (State's deferred GDN prefixes): key/value/gate planes shaped like
        // the records above, written only by a deferring commit.
        Tensor pending_key_records;
        Tensor pending_value_records;
        Tensor pending_gate_records;
        Tensor commit_ingress;
        Tensor selected_ple;
        Tensor selected_logits;
        Tensor spec_ingress, spec_egress, targets, selector_ids, selector_q, lengths, anchors;
        Tensor token_masks, mask_sampling, mask_nodes;
        Tensor context_key_backup, context_value_backup;
        Tensor expert_routes;
    };
    template <class Allocator>
    static VerifyStorage allocate_verify(Allocator& allocator, const ForwardOptions& options,
                                         std::int32_t lanes);
    [[nodiscard]] static std::size_t plan_verify_bytes(const ForwardOptions& options,
                                                       std::int32_t lanes);
    [[nodiscard]] SubChunk verify_batch(std::int32_t width, std::int32_t rows) const;
    [[nodiscard]] GdnReplayRecords verify_records(std::int32_t width) const;
    // The pending bank at its capacity width; its conv plane is empty.
    [[nodiscard]] GdnReplayRecords pending_records() const;
    // commit_verify with per-row count undo words (empty: none), which resolve_speculative sets.
    void commit_prefix(std::span<const std::int32_t> commit_counts,
                       std::span<const std::int32_t> rollback);
    // Copies the round's key/value/gate records of rows [0, rows) into the pending bank on
    // `stream` (same layout at the same width).
    void copy_pending_records(std::int32_t width, std::int32_t rows, cudaStream_t stream);
    // Also writes each row's deferred GDN prefix descriptor and settles the prefixes of every
    // lane outside the batch.
    void prepare_verify(std::span<const std::int32_t> lanes, std::span<const std::int32_t> tokens,
                        std::int32_t width, std::span<const std::int32_t> valid_columns);
    // After a round's layers were submitted: Completed (its work finished without error) marks
    // the rows' deferred prefixes applied; Failed marks lanes that had one ambiguous.
    enum class RoundOutcome : std::uint8_t { Completed, Failed };
    void settle_round_prefixes(std::span<const std::int32_t> lanes, RoundOutcome outcome);
    enum class SpecPath : std::uint8_t { Fused, Split };
    void enqueue_spec_proposal(std::int32_t width, std::int32_t rows, SpecPath path);
    void enqueue_spec_a(std::int32_t width, std::int32_t rows, SpecPath path);
    void enqueue_spec_b(std::int32_t width, std::int32_t rows, bool exchange_masks);
    void capture_spec_graphs();
    void require_resolved() const;
    void enqueue_round_cache_counts();
    void settle_round_cache_counts(std::int32_t rows);
    // After a joined decode or speculative round of `rows` rows of `width` columns under `split`:
    // forms last_round_sides_ from last_replay_ms_ and, with a helper, its round stamps.
    // Never throws: inconsistent stamps or headers give an invalid round (RoundSides::valid).
    void settle_round_sides(std::int32_t rows, std::int32_t width, HelperRoundSplit split) noexcept;

    // Run against a WorkspaceLayoutBuilder (planning) and the DeviceArena (binding) so both share
    // every size, alignment and order.
    template <class Allocator>
    static std::vector<ChunkInputs> allocate_inputs(Allocator& allocator,
                                                    const ForwardOptions& options);
    template <class Allocator>
    static ChunkStorage allocate_chunk(Allocator& allocator, const ForwardOptions& options);
    [[nodiscard]] static std::size_t plan_input_bytes(const ForwardOptions& options);
    [[nodiscard]] static std::size_t plan_activation_bytes(const ForwardOptions& options);

    // One super-chunk of `tokens` on `lane`; begins the gather of next_tokens (when not empty)
    // after the last part's upload. With score_targets (one per token), evaluates every token's
    // log probability of its target into score_logprobs instead of the configured logits.
    void run_super_chunk(std::int32_t lane, std::span<const std::int32_t> tokens,
                         std::span<const std::int32_t> next_tokens, bool final_super_chunk,
                         const LogitsSink& sink, const ForwardObserver* observer,
                         std::span<const std::int32_t> score_targets);
    // run_super_chunk's work: the inputs, the layers and the head or scoring.
    void enqueue_super_chunk(std::int32_t lane, std::span<const std::int32_t> tokens,
                             std::span<const std::int32_t> next_tokens, bool final_super_chunk,
                             const LogitsSink& sink, const ForwardObserver* observer,
                             std::span<const std::int32_t> score_targets);
    // The sub-chunks of a super-chunk of `tokens` tokens of `lane` at first_position.
    [[nodiscard]] std::vector<SubChunk> sub_chunks(std::int32_t lane, std::int32_t tokens,
                                                   std::int32_t first_position) const;
    // The decode round of B rows over the device ingress frame.
    [[nodiscard]] SubChunk decode_batch(std::int32_t rows) const;
    // Writes the ids, slots and positions of `tokens` into the pinned staging, each sub-chunk into
    // its input block.
    void write_inputs(std::span<const SubChunk> chunks, std::span<const std::int32_t> tokens);
    // Uploads input blocks [0, blocks).
    void upload_inputs(std::size_t blocks);
    // Where a batch's n-gram rows come from: uploaded part by part from the feeder's pending
    // gather (each part just before its sub-chunk's ple_inject), or already in ple_rows.
    enum class RowSource : std::uint8_t { Feeder, Resident };

    // Embedding, broadcast and the kLayers layers over the uploaded inputs of `chunks`. With
    // RowSource::Feeder the gather of next_tokens for `lane` (when not empty) begins once the last
    // part is uploaded; `streamed` routes the MoE blocks through the windows.
    void enqueue_layers(std::span<const SubChunk> chunks, bool streamed, RowSource rows,
                        std::span<const std::int32_t> next_tokens, const ForwardObserver* observer);
    // enqueue_layers' kLayers layers over `chunks`, between the window borrow and return. The two
    // halves of a pipelined round run skewed across layers (helper_round_split.h): each half's
    // layer l follows its own layer-l-1 join. A publishes before B's previous-layer join;
    // B then publishes, and the 5090 computes both halves' local experts before the next A join.
    // Both halves are joined after past_layer - 1.
    void enqueue_layer_loop(std::span<const SubChunk> chunks, bool streamed, RowSource rows,
                            std::span<const std::int32_t> next_tokens,
                            const ForwardObserver* observer, std::int32_t first_layer = 0,
                            std::int32_t past_layer = kLayers);
    // The chunks a round's layer loop runs: `whole` itself, or with HelperRoundSplit::Halves its
    // two halves, whose inputs this enqueues on the stream as copies from `whole`'s into the
    // halves' aligned panels. Call before each enqueue_layer_loop over them (a copy, not a view:
    // the QSA and route Ops need 16-byte-aligned bases and rope axis-major [T_h,3] positions).
    [[nodiscard]] std::vector<SubChunk> enqueue_round_chunks(const SubChunk& whole,
                                                             HelperRoundSplit split);
    // The super-chunk residual's columns of `chunk`: BF16 [kHidden,4,T].
    [[nodiscard]] Tensor residual_columns(const SubChunk& chunk) const;
    [[nodiscard]] Tensor block_input_columns(const SubChunk& chunk) const;
    void gdn_mixer(std::int32_t layer, const SubChunk& chunk);
    void qsa_mixer(std::int32_t layer, const SubChunk& chunk);
    void ple(const SubChunk& chunk);
    // DFlash2 feature capture at the leaf's tap (kDflashFeatureTap): the stream mean after a
    // feature layer's MoE (capture_features, called once the layer completes) or the mixer read of
    // the layer after it (capture_mixer_read, called with that read's output). Each is a no-op for
    // the other tap, without DFlash2 features, and for columns outside the captured window.
    void capture_features(std::int32_t layer, const SubChunk& chunk);
    void capture_mixer_read(std::int32_t layer, const SubChunk& chunk, const Tensor& block_input);

    // The feature slot of feature layer `feature_layer` over the captured window's part of
    // `chunk`, BF16 [kHidden, end - first] with column stride kDflashFeatures; columns [first, end)
    // of the super-chunk. Empty (first == end) when the layer is not a feature layer or the chunk
    // lies outside the window.
    struct FeatureSlot {
        Tensor output;
        std::int32_t first = 0;
        std::int32_t end   = 0;
    };

    [[nodiscard]] FeatureSlot feature_slot(std::int32_t feature_layer, const SubChunk& chunk);
    // `streamed`: the super-chunk streams through the windows; `last`: chunk is its last sub-chunk.
    // `request`: with a helper, the round-local index of this prefill sub-chunk's helper request
    // (layer * sub-chunks + chunk.index); a prefill sub-chunk then ends after its local experts,
    // and moe_join_prefill completes it once the helper's partial has arrived.
    void moe(std::int32_t layer, const SubChunk& chunk, bool streamed, bool last,
             const ForwardObserver* observer, std::uint32_t request);
#ifdef NINFER_QWEN4_EXPERT_HELPER
    // Collects request `request`'s helper partial, joins it with the local partial moe left in the
    // request's ring entry and injects the MoE output into the residual.
    void moe_join_prefill(std::int32_t layer, const SubChunk& chunk, std::uint32_t request);
    // Acquires the helper response of a helper round's `chunk` at `layer` from the chunk's ring,
    // joins it with the local partial and injects the MoE output into the residual; moe calls it
    // directly for an unsplit round and enqueue_layer_loop after the other half for a pipelined
    // one.
    void moe_join_round(std::int32_t layer, const SubChunk& chunk);
#endif
    [[nodiscard]] bool windowed(std::int32_t tokens) const noexcept;
    // borrow_windows lends 2 window_slots_ consecutive F3 slots out of the cache, starting at the
    // CLOCK hand, or at slot 0 when the run would wrap; it synchronizes stream_ to read the hand.
    // return_windows enqueues on stream_ the return of those slots, empty, to the cache.
    void borrow_windows();
    void return_windows();
    // Enqueues on fill_stream_ the placement and copy of `layer`'s non-resident records into
    // window `buffer`, recording window_planned_ after the placement and window_ready_ after the
    // copy.
    void enqueue_window(std::int32_t layer, std::int32_t buffer);
    // The head over super-chunk residual columns [first, first + width) into logits
    // [kVocabRows,width].
    void head(std::int32_t first, std::int32_t width);
    // ops::sample of logits columns [0, rows) with the ingress configurations and slots, then
    // ops::token_logprobs and the egress copy.
    void enqueue_sampling(std::int32_t rows, std::int32_t purpose);
    // A uploads the ingress and runs through layer zero; B uploads n-gram rows and finishes.
    // `observer` (eager rounds only) sees the round's routes and residuals as a prefill does.
    void enqueue_decode_a(std::int32_t rows, const ForwardObserver* observer);
    void enqueue_decode_b(std::int32_t rows, const ForwardObserver* observer);
    void capture_decode_graphs();
    // Captures `enqueue` on stream_ into `definition`, instantiates `executable` and uploads it on
    // replay_stream, the stream its rounds launch it on. When measures_graphs(), a capture starts
    // only while more than kPostCaptureHeadroomBytes are free, and each upload is synchronized and
    // counted in graph_memory_; an allocation failure throws StartupMemoryError with the lane and
    // width context, any other failure propagates.
    void capture_graph(DecodeGraphDefinition& definition, DecodeGraphExecutable& executable,
                       const std::function<void()>& enqueue, cudaStream_t replay_stream);
    // Whether graph uploads are synchronized and measured (graph_memory_): a helper Program and a
    // resident placement size their fixed expert slots from the free memory the graphs leave.
    [[nodiscard]] bool measures_graphs() const noexcept;
    [[nodiscard]] SampledRows sampled_rows(std::int32_t rows) const;
    [[nodiscard]] DecodeIngress& ingress_host() const noexcept;
#ifdef NINFER_QWEN4_EXPERT_HELPER
    // Called from a catch handler with a live helper. Attempt all drains; preserve the original
    // exception, nesting it with helper context only when cleanup itself fails.
    void drain_helper_round();
#endif

    const ModelView& model_;
    Dflash* drafter_;
    State& state_;
    PleRowFeeder& feeder_;
    // The expert cache's views: I64 [kMoeExperts,kLayers] tables (column l = layer l) and the
    // pools. A resident placement sets only expert_table_ (ResidentExperts); the others stay empty
    // because its rounds admit, fill and stage nothing.
    Tensor expert_table_;
    Tensor host_table_;
    Tensor fill_table_;
    ops::MoeExpertCache cache_;
    // The cache's mirror domain and activity (ExpertResidency), null without mirrors.
    ops::MoeMirrorState mirror_state_;
    GraphMemory graph_memory_;
    ForwardOptions options_;
    std::int32_t deferred_gdn_fold_rows_ = kDeferredGdnFoldMinRows;
    cudaStream_t stream_;
#ifdef NINFER_QWEN4_EXPERT_HELPER
    // The residency's local and admission-eligible bitsets, I32 [kMoeExpertMaskWords,kLayers],
    // which a helper Program's partition and admits read (null tensors without a helper).
    Tensor local_bits_;
    Tensor admission_bits_;
    // Program constructs this owner before Forward and destroys it after Forward's drain.
    ExpertHelper* helper_;
    ExpertHelperCudaView helper_view_{};
#endif

    DeviceArena activations_;
    WorkspaceArena work_;
    ChunkStorage chunk_;
    VerifyStorage verify_;
    StagingStorage staging_;
    std::optional<PinnedHostBuffer> verify_ingress_staging_;
    std::optional<PinnedHostBuffer> verify_commit_staging_;
    std::optional<PinnedHostBuffer> spec_ingress_staging_, spec_egress_staging_;
    std::optional<PinnedHostBuffer> proposal_q_staging_;
    std::optional<CudaEvent> drafts_ready_;
    // External nodes of the speculative graphs, recorded after graph A's drafter vocabulary
    // projection and graph B's target head: the host blocks on them before polling drafts_ready_
    // and replay_stop_ (kCompletionPollBound in forward.cpp).
    std::optional<CudaEvent> draft_head_done_, target_head_done_;
    // Shared output-policy transport; bindings change only between synchronized rounds.
    std::unique_ptr<qwen3_6::TokenMaskExchange> token_masks_;
    CudaStream mask_stream_;
    // commit_verify's GDN replay fold runs on fold_stream_, ordered after the round's records and
    // the commit's other work on stream_ by fold_fork_. Work that should run beside a pending fold
    // (graph A of the next speculative round, the Program's expert refill service) runs on
    // priority_stream_, forked from stream_ by priority_fork_ and joined back by priority_join_
    // (fork_priority_stream). Both streams exist with verification.
    std::optional<CudaStream> fold_stream_;
    std::optional<CudaStream> priority_stream_;
    CudaEvent fold_fork_{cudaEventDisableTiming};
    CudaEvent priority_fork_{cudaEventDisableTiming};
    CudaEvent priority_join_{cudaEventDisableTiming};
    // Graph B has an unmasked and a mask-exchange topology per (K, batch).
    std::vector<DecodeGraphDefinition> spec_a_definitions_, spec_b_definitions_;
    std::vector<DecodeGraphExecutable> spec_a_graphs_, spec_b_graphs_;
    // Extra C1 shapes only, indexed by K. All capture the same ingress and proposal addresses.
    std::vector<DecodeGraphDefinition> spec_proposal_definitions_, spec_verify_a_definitions_;
    std::vector<DecodeGraphExecutable> spec_proposal_graphs_, spec_verify_a_graphs_;
    // Licensed views differ from the raw egress when a matcher rejects a hypothetical
    // node. Keep raw sampled counts for exact token-count rollback during resolution.
    std::array<std::int32_t, kMaxLanes> licensed_counts_{}, licensed_accepted_{};
    std::array<std::exception_ptr, kMaxLanes> mask_row_errors_{};
    bool speculative_pending_            = false;
    std::int32_t pending_verify_width_   = 0;
    std::int32_t pending_verify_rows_    = 0;
    std::uint64_t decode_profile_rounds_ = 0;
    std::array<std::uint64_t, 4> diagnostic_decode_baseline_{};
    std::array<std::uint64_t, 4> previous_round_cache_counts_{};
    // The host copy of chunk_.round_results; a round copies the stamps only with a helper.
    PinnedHostBuffer round_cache_counts_{sizeof(RoundResults)};
    // The last settled helper round's final stamps on each card, which every later round's
    // stamps must follow (RoundEnds).
    RoundEnds round_ends_;
    bool last_round_demand_misses_   = false;
    std::int32_t settled_round_rows_ = 0;
    std::int32_t feature_offset_     = 0;
    std::int32_t feature_columns_    = 0;
    // Pinned mirror of ChunkInputs at the same offsets from the activation arena base.
    PinnedHostBuffer input_staging_;
    // Recorded after each chunk's input upload; the host waits on it before rewriting the staging.
    CudaEvent inputs_uploaded_;
    // The decode round's pinned n-gram row frame [kMaxLanes][16][kPle.int8_row_bytes()], ingress
    // frame and sampling egress; fixed addresses captured by the decode graphs. Rewritten only
    // after the previous call that read them synchronized.
    PinnedHostBuffer decode_rows_;
    PinnedHostBuffer ingress_staging_;
    PinnedHostBuffer egress_;
    // Index B - 1 is the graph pair of batch size B (empty with LogitColumns::All).
    std::vector<DecodeGraphDefinition> decode_a_definitions_, decode_b_definitions_;
    std::vector<DecodeGraphExecutable> decode_a_graphs_, decode_b_graphs_;
    CudaEvent replay_start_;
    CudaEvent replay_stop_;
    double last_gather_seconds_ = 0.0;
    float last_replay_ms_       = 0.0F;
    RoundSides last_round_sides_;
    // Each layer's moe_expert_cache_fill runs on fill_stream_ between admitted_ (recorded on
    // stream_ after admit) and filled_, overlapping moe_experts' resident experts; moe_experts
    // waits for filled_ before the deferred ones. Captured into the decode graphs as a fork/join.
    CudaStream fill_stream_;
    CudaEvent admitted_;
    CudaEvent filled_;
    // Staging (the class comment): input_ready_ (stream_) after a layer's MoE read lets the fill
    // stream predict the next layer; stage_planned_ (fill stream) after the next layer's stage
    // gates that layer's admit; experts_done_ (stream_) after a layer's moe_experts frees the span
    // for the next layer's copy.
    CudaEvent input_ready_;
    CudaEvent stage_planned_;
    CudaEvent experts_done_;
    // The two streaming windows are window_slots_ consecutive F3 slots each (0 when none stream),
    // borrowed from the cache for each windowed super-chunk at borrowed_first_ (-1 between
    // super-chunks). Per window, the events order its placement column and records (fill_stream_)
    // against the moe_experts reading them (stream_): planned and ready after the placement and
    // the copy, free once moe_experts has read it; window_start_ (stream_) opens a windowed chunk
    // after all earlier work.
    std::int32_t window_slots_   = 0;
    std::int32_t borrowed_first_ = -1;
    std::array<CudaEvent, 2> window_planned_;
    std::array<CudaEvent, 2> window_ready_;
    std::array<CudaEvent, 2> window_free_;
    CudaEvent window_start_;
};

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
