#pragma once

// The DeepSeek-V4.1-Flash forward (plans/deepseek-v4.1-flash.md Section 4.1): the 40 layers over T
// columns, each of its own lane and position, the compressor commit, the head over any of those
// columns, and on-device sampling and log probabilities of the head's columns. Every Op is
// graph-capturable and every buffer address is fixed, so the decode and verify enqueues are
// captured once per shape (Program) and replayed.

#include "targets/deepseek_v4_1_flash/impl/config.h"
#include "targets/deepseek_v4_1_flash/impl/model_view.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/expert_placement.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/state.h"

#include "core/arena.h"
#include "core/cuda_event.h"
#include "ninfer/ops/i8g32_activation.h"
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
#    include "runtime/expert_offload/expert_helper.h"
#endif
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/token_logprobs.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>

namespace ninfer::runtime::expert_offload {
class ExpertHelperSet;
}

namespace ninfer::ops {
struct MhcWritePartials;
}

namespace ninfer::targets::deepseek_v4_1_flash {

// How a forward writes the sliding-window rows (Section 4.2): ring appends (decode and verify; at
// most 128 columns of each lane) or the prefill staging transaction (one lane, any T up to the
// workspace's).
enum class WindowWrite : std::uint8_t { Append, Stage };
// P5 can price the partition launch without changing the actual consuming side.
enum class MirrorDispatch : std::uint8_t { UseCopies, DurableOnly, PartitionOnly };

// Whether a forward captures the DSpark drafter's features (the stream means of the residual
// entering layers 37..39) of its last columns.
enum class FeatureCapture : std::uint8_t { None, Dspark };

// The decoder tail of a bounded-replay prompt (decoder_layers): the residual entering layer 20 and
// layer 19's FFN pre mix of `count` forward columns from `column`, which encoder_layers keeps in
// tail slots [slot, slot + count) of ForwardBuffers::replay_residual and replay_pre.
struct ReplayKeep {
    std::int32_t column = 0;
    std::int32_t slot   = 0;
    std::int32_t count  = 0;
};

// Feature columns a capturing forward keeps: at least its last min(T, 128) columns (the ring
// window), from a column that is a multiple of 4 so the column views the ring projection takes
// stay 16-byte aligned (at most 131 columns).
inline constexpr std::int32_t kFeatureColumns = 132;

/**
 * The device buffers of one forward of up to `max_tokens` columns. Cross-phase buffers persist;
 * the attention, MoE, serial Engram, embedding and head phases alias one shared region. The
 * index branch joins within attention, before any phase can reuse that scratch. Coefficients
 * and early Engram projections use separate storage. Every address is fixed at construction.
 */
struct ForwardBuffers {
    // `inputs` I32 [T, 3] holds token ids, positions and lanes (three I32 [T] views spaced
    // max_tokens apart). `engram_block` U8 [3456, T, 2] holds both modules (the U8 [3456, T]
    // `engram_rows` views, max_tokens columns apart). The feeder's transfer stream
    // writes them while the forward runs.
    Tensor inputs;
    Tensor token_ids;
    Tensor positions;
    Tensor lanes;
    Tensor engram_block;
    std::array<Tensor, 2> engram_rows;
    // The compressor commit's column lists, I32 [kMaxLanes] each: `commit_columns` is uploaded per
    // commit, `iota_columns` holds 0, 1, ... (decode commits every column).
    Tensor commit_columns;
    Tensor iota_columns;
    // The compressor projections of the four KV sources, FP32 [512, T] (the gate scores of the
    // three ratio-2 sources): they outlive the forward so that a verify commit after acceptance
    // reads the accepted column's pair.
    std::array<Tensor, kKvSources> compressor_kv;
    std::array<Tensor, kPendingSources> compressor_score;
    // Residual FP32 [5120, 4, T] and the hyper-connection mixes ([4, T] pre/post, [16, T] comb);
    // first_pre is the read of the embedding, (1, 0, 0, 0) per column.
    Tensor residual;
    Tensor first_pre;
    Tensor attention_pre, attention_post, attention_comb;
    Tensor ffn_pre, ffn_post, ffn_comb;
    // Both mHC coefficient calls share private scratch. Each joins at its residual write,
    // before the other coefficient call can start. The concurrent attention and MoE phases
    // use their own scratch.
    DeviceSpan mhc_workspace;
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
    std::array<Tensor, kMaxExpertHelpers> prefill_maps;
    Tensor prefill_wait_ns;
    Tensor pair_partition;
    // PrefillMode::DecoderReplay: the decoder tail's inputs, FP32 [5120, 4, 128] (the residual
    // entering layer 20) and FP32 [4, 128] (layer 19's FFN pre mix, which the layer-20 attention
    // read applies), tail slot i the position (prompt end - 128 + i). encoder_layers writes them,
    // decoder_layers reads them. Every lane shares them, so a prompt's keeps and its decoder
    // forward must run within one Program::prefill_step, with no other forward between them.
    Tensor replay_residual;
    Tensor replay_pre;
    // FeatureCapture::Dspark: FP32 [15360, 132], column j the features of forward column
    // Forward::feature_first(T) + j (rows 5120 (L - 37) .. of layer L's input mean); they persist
    // until the next layers() call.
    Tensor features;
    // Captured rounds project both Engram modules before the layer loop. The two FP32
    // [25600, head_columns] outputs live until their injection layers consume them; only the
    // I8G32 activation scratch is reused, in order on the projection stream.
    ops::I8G32Activation decode_engram_input_i8;
    std::array<Tensor, kEngramLayerIds.size()> decode_engram_kv;

    // Attention phase.
    Tensor q_a; // FP32 [1280, T]
    Tensor kv;  // FP32 [512, T]
    ops::I8G32Activation query_rank_i8;
    Tensor query_rank;                        // BF16 [1280, T]
    Tensor query;                             // BF16 [512, 64, T]
    Tensor index_query;                       // FP32 [128, 32, T]
    Tensor index_weights;                     // FP32 [32, T]
    ops::I8G32Activation attention_output_i8; // [32768, T]
    DeviceSpan output_latent_workspace;       // FP32 intermediate of wide grouped calls
    ops::I8G32Activation output_latent_i8;
    Tensor attention_output; // FP32 [5120, T]
    Tensor window_staging;   // U8 [528, T]
    // The workspace of sparse_mqa_attention and index_select.
    DeviceSpan attention_workspace;

    // MoE phase.
    Tensor router_logits;          // FP32 [router workspace stride, T]
    Tensor route_weights;          // FP32 [6, T]
    Tensor shared_gate, shared_up; // FP32 [2304, T]
    ops::I8G32Activation shared_hidden_i8;
    Tensor shared_output; // FP32 [5120, T]
    Tensor routed_output; // FP32 [5120, T]
    DeviceSpan expert_workspace;

    // Serial Engram phase.
    ops::I8G32Activation engram_input_i8; // [6144, T]
    Tensor engram_kv;                     // FP32 [25600, T]

    // Embedding and head phases. The head phase's buffers stay valid until the next layers().
    Tensor embedding; // FP32 [5120, T]
    Tensor logits;    // BF16 [129280, head_columns]
    DeviceSpan sampling_workspace;

    // Sampling of up to head_columns columns: the device configurations, the rows whose log
    // probabilities are reported (I32 [H], 1 or 0), and the outputs, which lie in one block from
    // sampled.data in this order, so one copy returns all of them (SampledLayout).
    DeviceSpan sampling_configs; // ops::SamplingConfig [H]
    Tensor logprob_rows;         // I32 [H]
    Tensor sampled;              // I32 [H]
    Tensor sampled_logprob;      // FP32 [1, H]
    Tensor top_ids;              // I32 [20, 1, H]
    Tensor top_logprobs;         // FP32 [20, 1, H]
};

// Byte offsets of the sampling outputs from ForwardBuffers::sampled, and the bytes one copy of the
// whole block moves.
struct SampledLayout {
    std::size_t logprob      = 0;
    std::size_t top_ids      = 0;
    std::size_t top_logprobs = 0;
    std::size_t bytes        = 0;
};

/**
 * Enqueues layers, commit, head and sampling on the caller's stream. Captured Append forwards
 * fork device work onto private streams: each mHC coefficient call joins before its residual
 * write, the index branch before sparse attention, and each Engram projection at injection.
 * The index branch starts with attention-input work and waits for the BF16 query rank only
 * before projecting the index query.
 * Eager forwards and prefill keep these device Ops on the caller's stream. The model, placement
 * and state are borrowed and must outlive the object. Construction allocates the workspace for
 * `max_tokens` columns (1..kMaxForwardTokens); `head_columns` (1..max_tokens) bounds the head,
 * sampler and captured round's Engram projections.
 *
 * `helpers`, if supplied, must outlive the object and own the placement's remote records. Append
 * rounds pack each bank's routes in its own decode mailbox, including a SKIP for a bank with no
 * route; the round's columns must fit the mailbox capacity. Stage rounds send full-width DMA to
 * participating banks, at most the helper's prefill tokens; each bank indexes its prefill requests
 * independently. The local routed and shared sums stay in FP32. The mHC residual write adds the
 * shared partial, then the last helper's BF16 partial; with a pair, the first helper's partial is
 * added into the routed sum before it (ops::iq_expert_join). The caller starts, launches and
 * settles the ExpertHelperSet around the forward. A Stage forward with helpers submits host work
 * and cannot be graph-captured. PrefillMode::DecoderReplay requires no helpers.
 *
 * With `route_counts` (borrowed device I64 [192, 40]), Append counts distinct executed records
 * including those in later masked or rejected verification columns. Stage does not count. Without
 * helpers a padding column (negative position) routes to no expert and adds nothing; with helpers
 * padding columns route like live ones, because the helper partition kernels take only real ids.
 */
class Forward {
public:
    Forward(const ModelView& model, const ExpertPlacement& experts, State& state,
            std::int32_t max_tokens, std::int32_t head_columns, FeatureCapture capture,
            PrefillMode prefill_mode, runtime::expert_offload::ExpertHelperSet* helpers,
            Tensor route_counts, MirrorDispatch mirror_dispatch, bool measure_prefill_phases);

    Forward(const Forward&)            = delete;
    Forward& operator=(const Forward&) = delete;

    [[nodiscard]] ForwardBuffers& buffers() noexcept { return buffers_; }

    [[nodiscard]] const ForwardBuffers& buffers() const noexcept { return buffers_; }

    [[nodiscard]] std::int32_t max_tokens() const noexcept { return max_tokens_; }

    [[nodiscard]] std::int32_t head_columns() const noexcept { return head_columns_; }

    [[nodiscard]] const SampledLayout& sampled_layout() const noexcept { return sampled_layout_; }

    // Device bytes of the workspace, and of the workspace a Forward of these bounds allocates.
    [[nodiscard]] std::size_t workspace_bytes() const noexcept { return arena_.capacity(); }

    enum class ExpertWorkspace : std::uint8_t { Fixed, PrimaryMirrors, Pair, MixedPair };
    // The second form includes the attention workspace for `state`'s capacity and the
    // mirror partition and/or pair prefill maps when the placement needs them. Pass
    // measure_helper_wait only when prefill timing is enabled and helpers are present.
    [[nodiscard]] static std::size_t
    workspace_bytes(const ModelView& model, State& state, std::int32_t max_tokens,
                    std::int32_t head_columns, FeatureCapture capture, ExpertWorkspace expert,
                    PrefillMode prefill_mode, bool measure_helper_wait);

    // The first forward column whose features a capturing layers() call of `tokens` keeps.
    [[nodiscard]] static constexpr std::int32_t feature_first(std::int32_t tokens) noexcept {
        return tokens > ops::kSparseMqaWindow ? (tokens - ops::kSparseMqaWindow) / 4 * 4 : 0;
    }

    [[nodiscard]] FeatureCapture capture() const noexcept { return capture_; }

    // Elements between consecutive layers' route ids in buffers().route_ids.
    [[nodiscard]] std::int64_t route_stride() const noexcept;

    /**
     * Enqueues the 40 layers for columns 0..tokens-1. Column t is token token_ids[t] of lane
     * lanes[t] at position positions[t]; the input buffers (token ids, positions, lanes) must
     * already hold the columns, and every lane's pages must map its positions. `rows_ready`
     * are the feeder's upload events of both Engram modules, and each projection waits for its own
     * upload: Append on the side stream during capture and on the caller's stream in eager, Stage
     * on the host, before it enqueues the projection's layer.
     * Append: columns of one lane hold consecutive positions after the lane's frontier, at most
     * 128 per lane (the caller guarantees it). Stage: every column belongs to lane `lane` at
     * positions start..start + tokens - 1. Afterwards the head input of every column, the route
     * ids, the compressor projections and (FeatureCapture::Dspark) the features of the last
     * last columns from feature_first(tokens) are in buffers(); no compressor pending pair changes
     * until commit(). An Append forward with route counts has added its lookups to them. Shapes
     * depend only on the arguments, and no call keeps host state for a later one, so every enqueue
     * is graph-capturable and replays as captured.
     */
    void layers(std::int32_t tokens, std::int32_t lane, std::int32_t start, WindowWrite window,
                cudaStream_t stream,
                const std::array<cudaEvent_t, kEngramLayerIds.size()>& rows_ready);

    /**
     * Decoder bounded replay (PrefillMode::DecoderReplay construction): the encoder half of a
     * Stage forward. Enqueues layers 0..19 for columns 0..tokens-1 of lane `lane` at positions
     * start..start + tokens - 1 (inputs and `rows_ready` as for layers()), then layer
     * 20's compressed rows and index keys of every column, and keeps `keep` (count 0: none; its
     * columns and slots must lie in [0, tokens) and [0, 128)) for decoder_layers. Layers 20..39
     * write no window row, the head input, features and layer 20..39 route ids are not written,
     * and the compressor projections of the three ratio-2 sources are left for commit(). With a
     * helper pair, the caller's prefill round uses the encoder ticket schedule.
     */
    void encoder_layers(std::int32_t tokens, std::int32_t lane, std::int32_t start,
                        const ReplayKeep& keep, cudaStream_t stream,
                        const std::array<cudaEvent_t, kEngramLayerIds.size()>& rows_ready);

    /**
     * Decoder bounded replay: layers 20..39 over the decoder tail, columns 0..tokens-1 (tokens <=
     * 128) of lane `lane` at positions start..start + tokens - 1 (the position and lane inputs
     * must hold them; token ids and Engram rows are not read), from the tail slots 0..tokens-1
     * that encoder_layers kept. Every column's window is truncated at `start` (SwaHistory::
     * Truncated); layer 20's compressed rows of every visible position must already be written.
     * The window rows of the tail are committed to the decoder layers' rings. Afterwards the head
     * input, the features (FeatureCapture::Dspark, from column feature_first(tokens)) and layers
     * 20..39's route ids of the columns are in buffers(). With a helper pair, the caller's
     * prefill round uses the decoder ticket schedule.
     */
    void decoder_layers(std::int32_t tokens, std::int32_t lane, std::int32_t start,
                        cudaStream_t stream);

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    // Installs one caller-owned device stamp set per bank in helper order before graph capture.
    // The allocation must outlive this Forward and its graphs; prefill does not use it.
    void set_round_stamps(std::span<ExpertCudaRoundTimes> stamps);
    // Enqueue after the last Stage acquire; read only after the compute stream settles.
    void copy_prefill_waits(cudaStream_t stream);
    [[nodiscard]] double prefill_wait_seconds(LayerSpan span) const;
#endif

    /**
     * Enqueues the compressor commit of a layers() call of `tokens` columns: for each of the first
     * `count` entries c >= 0 of `column_list` (device I32, at most one column per lane, the lane's
     * committed frontier minus one), the ratio-2 sources' pending pairs of lane lanes[c] take
     * column c's projections when its position is even (kv_compress_commit). 1 <= count <=
     * kMaxLanes. The projections must still be those of that call. `image` selects the State's
     * live pending pairs or the provisional turn checkpoint's pairs.
     */
    enum class PendingDestination { Live, Checkpoint, StagedCheckpoint };
    void commit(std::int32_t tokens, const Tensor& column_list, std::int32_t count,
                cudaStream_t stream, PendingDestination image = PendingDestination::Live);

    // Enqueues the head over forward columns [first, first + count), count <= head_columns, into
    // buffers().logits [129280, count] (BF16).
    void head(std::int32_t first, std::int32_t count, cudaStream_t stream);

    /**
     * Enqueues ops::sample over the `count` logits columns of a head(first, count) call (row j is
     * forward column first + j) with the device configurations sampling_configs[j], keyed by that
     * column's position and `purpose`, into buffers().sampled.
     */
    void sample(std::int32_t first, std::int32_t count, std::int32_t purpose, cudaStream_t stream);

    // Enqueues ops::token_logprobs of the first `count` sampled ids against their logits columns
    // for the rows that buffers().logprob_rows enables, into buffers().sampled_logprob, top_ids
    // and top_logprobs.
    void logprobs(std::int32_t count, cudaStream_t stream);

private:
    // The body of layers(), encoder_layers() and decoder_layers().
    void run(std::int32_t tokens, std::int32_t lane, std::int32_t start, WindowWrite window,
             LayerSpan span, const ReplayKeep& keep, cudaStream_t stream,
             const std::array<cudaEvent_t, kEngramLayerIds.size()>& rows_ready);

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    [[nodiscard]] const PinnedHostBuffer& prefill_waits_host() const;
    // Bank `bank`'s half of layer `layer`'s routed experts, before the 5090's local share: an
    // Append forward partitions and publishes the bank's columns (those `excluded` leaves to it),
    // a Stage forward sends every column when the bank owns that span's ticket, with a map for
    // absent contributions. helper_receive adds Hot before Shared on the pair; Cold (or the
    // single helper) joins after Shared in the residual write.
    void helper_send(std::size_t bank, std::int32_t layer, std::int32_t t, WindowWrite window,
                     LayerSpan span, const Tensor& excluded, const Tensor& ids,
                     const Tensor& weights, const ops::I8G32Activation& x, cudaStream_t stream);
    void helper_receive(std::size_t bank, std::int32_t layer, std::int32_t t, WindowWrite window,
                        LayerSpan span, Tensor& routed, ops::MhcWritePartials& partials,
                        cudaStream_t stream);
#endif

    const ModelView& model_;
    const ExpertPlacement& experts_;
    State& state_;
    Tensor route_counts_;
    DeviceBuffer route_count_offsets_;
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    MirrorDispatch mirror_dispatch_;
#endif
    std::size_t helper_count_ = 0;
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    struct Helper {
        runtime::expert_offload::ExpertHelper* device = nullptr;
        runtime::expert_offload::ExpertHelperCudaView view{};
    };

    runtime::expert_offload::ExpertHelperSet* helper_set_ = nullptr;
    std::array<Helper, kMaxExpertHelpers> helpers_{};
    std::optional<PinnedHostBuffer> prefill_waits_host_;
#endif
    std::int32_t max_tokens_;
    std::int32_t head_columns_;
    FeatureCapture capture_;
    PrefillMode prefill_mode_;
    DeviceArena arena_;
    ForwardBuffers buffers_;
    SampledLayout sampled_layout_;

    struct ForkEvents {
        CudaEvent input{cudaEventDisableTiming};
        CudaEvent ready{cudaEventDisableTiming};
    };

    CudaStream coefficients_stream_;
    ForkEvents coefficients_events_;
    CudaStream index_stream_;
    ForkEvents index_events_;
    CudaEvent index_rank_ready_{cudaEventDisableTiming};
    CudaStream engram_stream_;
    std::array<ForkEvents, kEngramLayerIds.size()> engram_events_;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
