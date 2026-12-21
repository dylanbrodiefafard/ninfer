#pragma once

// Persistent device state of the Qwen4-family lanes (concurrent requests): per lane the kGdnLayers
// GDN convolution and recurrent images, the PLE convolution history, the sampling token counts
// and an eligibility bitset, and the kQsaLayers QSA layers' state in one paged pool shared by
// every lane.
// The n-gram token histories live with the row feeder (ple_feeder.h), since only the host reads
// them.

#include "targets/qwen4/impl/config.h"
#include "core/cuda_handles.h"

#include "core/arena.h"
#include "runtime/engine/paged_program/program_types.h"
#include "runtime/generation/adaptive_chain.h"
#include "runtime/generation/adaptive_draft.h"
#include "core/cyclic_kv_cache.h"
#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "ninfer/ops/gdn_replay.h"
#include "ninfer/ops/qsa.h"
#include "ninfer/ops/speculative_round.h"

#include <cuda_runtime.h> // cudaStream_t

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

/**
 * The recurrent and attention state of `lanes` lanes, in one device allocation. Lane l owns slot l
 * of every per-lane component:
 *
 *   gdn          LinearAttentionStatePool of `lanes` slots: per GDN layer the BF16
 *                [kGdnConvChannels,3,lanes] q|k|v convolution windows (oldest first) and the FP32
 *                [128,128,kGdnValueHeads,lanes] recurrent states.
 *   qsa          one PageMajor PagedKVPool whose planes are the kQsaLayers layers' state planes in
 *                the chosen format (ops::qsa_paged_plane_specs, layer after layer), so one physical
 *                page id addresses the same 64 slots of every layer, and whose block-table matrix
 *                I32 [lane_capacity / 64, lanes] maps lane l's logical pages in row l. Unmapped
 *                entries hold -1, which the QSA Ops treat as unmapped.
 *   ple_history  BF16 [9,kPleKeyRows,lanes] (ple_inject history slots): the PLE convolution
 *                input of the nine previous tokens per channel, oldest first.
 *   lane_ids     I32 [4,lanes] holding lane l at element 4 l: the I32 [1] selector tensors of
 *                one-lane calls, each 16-byte aligned as the QSA Ops require.
 *   token_counts I32 [kVocabRows,lanes]: column l counts the tokens lane l sampled at positive
 *                temperature (ops::sample's penalty counts; rows below kTokenDomain are used).
 *   allowed      U32 [kAllowedTokenWordStride,lanes]: column l is lane l's token-eligibility root
 *                bitset storage (ops::SamplingConfig::allowed_token_words). Forward owns the
 *                separate compact-row, per-hypothesis masks used during verification.
 *
 * Lanes are opened with a page reservation for their whole token bound: open() reserves and maps
 * ceil(reserve / 64) pages from the shared pool, publishes them in the lane's block-table row and
 * zeroes the lane's GDN, PLE and count state on the stream; close() returns them. A lane's
 * `committed` counts the tokens whose effects every state component holds, so it is the next
 * token's position and its QSA slot; the caller advances it after enqueueing the work that wrote
 * those tokens. QSA slots and block keys of reused pages need no clearing: a query reads neither
 * a slot beyond its own position nor the key of a block it does not see whole, and both are
 * written before they become visible.
 *
 * All device work is enqueued on the caller's stream in call order; host bookkeeping is immediate
 * and safe because every later use of a returned page is enqueued after its release on the same
 * stream. The one exception is the GDN slots, which Forward's replay fold rewrites on its own
 * stream (record_gdn_writes): every enqueue that reads or writes a GDN slot on any other stream
 * first orders that stream after the latest such write (order_after_gdn_writes), and this class's
 * own GDN copies (open, pack/unpack_continuation, copy_prefix) do so on their stream. Not
 * thread-safe.
 *
 * Deferred GDN prefixes. A lane's resident GDN state is its slot plus, optionally, one accepted
 * prefix whose FP32 recurrence is not yet in the slot: `count` raw key/value/{g,beta} records of
 * one row of the pending bank, a Forward-owned GdnReplayRecords bound here (bind_gdn_pending_bank)
 * and written by the latest deferring commit (defer_gdn_prefixes); every pending lane refers to
 * that one round, whose width the bank rows use. The convolution history, PLE, logits and the
 * frontier are always current; `committed` counts the pending tokens. The prefix is applied either
 * by the next verification that includes the lane (gated_delta_net_replay_record_pending, then
 * consume_gdn_pending) or by settle_recurrent, a Recurrence fold of the lane's bank row. This class
 * is the materialization point of every other GDN consumer: pack_continuation and copy_prefix
 * settle their source first; close, unpack_continuation and the copy_prefix destination discard the
 * replaced prefix, and a rewinding resize drops the prefix beyond its new frontier (keeping any
 * ambiguity until an image replaces the slot), so no image, fork or restore ever carries a pending
 * prefix. A lane whose prefix
 * may have been partly applied by a failed round is ambiguous (mark_gdn_ambiguous): settling or
 * exporting it throws std::logic_error until it is closed or overwritten.
 */
#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
using DraftEvidence = runtime::ChainEvidence<kDflashMaxK>;
#else
using DraftEvidence = runtime::AdaptiveDraftState;
#endif

struct DflashLaneState {
    std::int32_t pending    = 0;
    float draft_temperature = 0.4F;
    std::array<double, ops::kPLessProposalCalibrationTemperatureCount> calibration_sum{};
    std::array<std::uint64_t, ops::kPLessProposalCalibrationTemperatureCount> calibration_count{};
    // The request's adaptive-width evidence, which travels with the continuation: on a
    // resident-expert leaf the chain controller's per-hop acceptance counts
    // (runtime/generation/adaptive_chain.h); otherwise the online picker's content factors
    // (runtime/generation/adaptive_draft.h), of which only the hazard sums over hops
    // [0, kDflashMaxK) predict.
    DraftEvidence adaptive;
};

class State {
public:
    // Words of one lane's eligibility bitset column: kAllowedTokenWords rounded up to 256 bytes.
    static constexpr std::int32_t kAllowedTokenWordStride = (kAllowedTokenWords + 63) / 64 * 64;

    // lanes in [1, kMaxLanes]; context_tokens (one lane's longest context) in [1,
    // kQsa.native_capacity], rounded up to whole 64-token pages; pool_tokens (the
    // shared QSA pool) at least 1, rounded up to whole pages, and at most ops::kQsaMaximumPages
    // pages. Throws std::invalid_argument for invalid arguments and propagates allocation
    // failures; synchronizes the device while initializing.
    State(std::int32_t lanes, std::int32_t context_tokens, std::int64_t pool_tokens,
          ops::QsaKvFormat format, DflashExecution dflash = DflashExecution::Disabled);

    // The device bytes of the one allocation a State of these arguments makes, before it exists;
    // validates and throws as the constructor does. Monotone in pool_tokens.
    [[nodiscard]] static std::size_t device_bytes(std::int32_t lanes, std::int32_t context_tokens,
                                                  std::int64_t pool_tokens, ops::QsaKvFormat format,
                                                  DflashExecution dflash);

    State(const State&)            = delete;
    State& operator=(const State&) = delete;

    [[nodiscard]] std::int32_t lanes() const noexcept { return lanes_; }

    // One lane's longest context (its logical QSA capacity), a page multiple.
    [[nodiscard]] std::int32_t lane_capacity() const noexcept { return lane_capacity_; }

    [[nodiscard]] ops::QsaKvFormat format() const noexcept { return format_; }

    // Tokens of the shared pool and those not reserved by open lanes (whole pages).
    [[nodiscard]] std::int64_t pool_tokens() const noexcept;
    [[nodiscard]] std::int64_t free_tokens() const noexcept;

    // Whether open(reserve_tokens) succeeds now.
    [[nodiscard]] bool can_open(std::int64_t reserve_tokens) const noexcept;
    // Opens the lowest closed lane at position 0 with ceil(reserve_tokens / 64) pages, or returns
    // nullopt when can_open is false.
    [[nodiscard]] std::optional<std::int32_t> open(std::int64_t reserve_tokens,
                                                   cudaStream_t stream);
    // Unmaps and releases an open lane's pages; throws std::out_of_range for a closed lane.
    void close(std::int32_t lane, cudaStream_t stream);

    [[nodiscard]] bool is_open(std::int32_t lane) const noexcept;
    // Accessors of an open lane; throw std::out_of_range for a closed or invalid lane.
    [[nodiscard]] std::int32_t committed(std::int32_t lane) const;
    [[nodiscard]] std::int64_t reserved_tokens(std::int32_t lane) const;
    // Records that `tokens` more tokens are held; throws std::out_of_range beyond the lane's
    // reservation.
    void advance(std::int32_t lane, std::int32_t tokens);

    // Adjusts a lane's exact frontier and page reservation at an execution boundary. Growing
    // preserves existing pages; shrinking releases only complete pages beyond the new bound.
    // The caller restores recurrent/PLE state separately before executing from an older frontier.
    void resize(std::int32_t lane, std::int32_t frontier, std::int64_t reserve_tokens,
                cudaStream_t stream);
    void reset_sampling(std::int32_t lane, cudaStream_t stream);

    // Exact continuation image: all GDN convolution/recurrent slots, PLE history and tail logits.
    // Host buffers must be pinned, at least continuation_bytes(), and live through stream
    // completion.
    [[nodiscard]] std::size_t continuation_bytes() const noexcept;
    // The same size before any State exists, for a State built with `dflash`; it depends on no
    // other constructor argument.
    [[nodiscard]] static std::size_t continuation_bytes(DflashExecution dflash) noexcept;

    // The byte range [offset, offset + bytes) of the tail logits within a continuation image. They
    // are the head's output for the lane's last committed column; every other byte of the image is
    // state of the lane's own token history, which tooling compares across round compositions
    // whose head arithmetic may differ.
    struct ImageRange {
        std::size_t offset;
        std::size_t bytes;
    };

    [[nodiscard]] ImageRange continuation_tail_logits() const noexcept;
    // Settles the lane's pending GDN prefix first, so the image is canonical. A Checkpoint image
    // leaves the adaptive drafting evidence zero.
    using HazardEvidence = runtime::paged_program::HazardEvidence;
    void pack_continuation(std::int32_t lane, void* destination, cudaStream_t stream,
                           HazardEvidence hazards = HazardEvidence::Preserve);
    void unpack_continuation(std::int32_t lane, const void* source, cudaStream_t stream);
    // Copies independent page payloads and the source's current continuation; both lanes must be
    // open and the destination's reservation and mapped extent must cover frontier. When frontier
    // precedes the source's current position, the caller must replace that continuation with its
    // exact checkpoint before executing. The source remains unchanged.
    void copy_prefix(std::int32_t destination, std::int32_t source, std::int32_t frontier,
                     cudaStream_t stream);
    [[nodiscard]] Tensor tail_logits(std::int32_t lane) const;
    // Raw transfer access for the shared host tiers; the allocation remains lane-owned.
    [[nodiscard]] PagedKVAllocation& pages(std::int32_t lane);

    [[nodiscard]] PagedKVPool& pool() noexcept { return *pool_; }

    // Whole-pool GDN tensors (the snapshot Ops' state operands) and one lane's slot of them.
    [[nodiscard]] LinearAttentionStateAllLayersView gdn_all_layers() const {
        return gdn_.all_layers_view();
    }

    [[nodiscard]] Tensor tail_logits_pool() const noexcept { return tail_logits_; }

    [[nodiscard]] Tensor sampling_counts_pool() const noexcept { return token_counts_; }

    // Marks the end of the GDN slot writes enqueued so far on `writer`, a stream that no other
    // GDN access is ordered after by stream order.
    void record_gdn_writes(cudaStream_t writer);

    // Binds the pending record bank (spec.width is its capacity width; spec.record_capacity is
    // lanes()). The bank must outlive the binding; unbind before releasing it. Requires that no
    // lane is pending.
    void bind_gdn_pending_bank(const GdnReplayRecords& bank);
    void unbind_gdn_pending_bank() noexcept;
    // Records that bank rows [0, lanes.size()) of a width-`width` round hold accepted prefixes:
    // row r holds counts[r] records of open lane lanes[r] (lanes distinct, counts in [0, width]).
    // Requires that no lane is pending, since the caller has just overwritten the bank.
    void defer_gdn_prefixes(std::span<const std::int32_t> lanes,
                            std::span<const std::int32_t> counts, std::int32_t width);
    // The lane's descriptor for gated_delta_net_replay_record_pending: commit_columns 0 when it
    // has no pending prefix. Throws std::logic_error for an ambiguous lane.
    [[nodiscard]] ops::GdnPendingFoldRow gdn_pending(std::int32_t lane) const;
    [[nodiscard]] bool gdn_pending_any() const noexcept;
    // Whether the open lane `lane` has a deferred prefix (false for closed or ambiguous lanes).
    [[nodiscard]] bool gdn_deferred(std::int32_t lane) const noexcept;
    // The lane's prefix is applied by work already enqueued and completed without error.
    void consume_gdn_pending(std::int32_t lane);
    // The lane's prefix may have been partly applied (see the class comment).
    void mark_gdn_ambiguous(std::int32_t lane) noexcept;
    // Folds the pending prefixes of `lanes` (lanes without one are skipped) into their slots on
    // `stream`, ordered after every earlier GDN write and recorded as the latest one.
    void settle_recurrent(std::span<const std::int32_t> lanes, cudaStream_t stream);
    // Orders `consumer` after the writes of the latest record_gdn_writes (a no-op before the
    // first). While `consumer` captures a graph, the wait is an external event wait node, which
    // waits for the latest record made before each launch of the graph.
    void order_after_gdn_writes(cudaStream_t consumer) const;

    [[nodiscard]] Tensor gdn_convolution_pool(std::int32_t gdn_layer) const;
    [[nodiscard]] Tensor gdn_recurrent_pool(std::int32_t gdn_layer) const;
    [[nodiscard]] Tensor gdn_convolution(std::int32_t gdn_layer, std::int32_t lane) const;
    [[nodiscard]] Tensor gdn_recurrent(std::int32_t gdn_layer, std::int32_t lane) const;
    [[nodiscard]] ops::QsaPagedState& qsa(std::int32_t qsa_layer);

    [[nodiscard]] Tensor& ple_history() noexcept { return ple_history_; }

    // I32 [1] holding `lane`, 16-byte aligned.
    [[nodiscard]] Tensor lane_id(std::int32_t lane) const;
    // Device I32 [248320] counts and U32 [kAllowedTokenWords] bitset storage of a lane.
    [[nodiscard]] std::int32_t* token_counts(std::int32_t lane) const;
    [[nodiscard]] std::uint32_t* allowed_tokens(std::int32_t lane) const;

    [[nodiscard]] CyclicKVCache& dflash_cache() { return *dflash_cache_; }

    [[nodiscard]] const CyclicKVCache& dflash_cache() const { return *dflash_cache_; }

    [[nodiscard]] Tensor dflash_pending_features() const noexcept {
        return dflash_pending_features_;
    }

    [[nodiscard]] std::int32_t dflash_pending_count(std::int32_t lane) const {
        return lane_states_.at(static_cast<std::size_t>(lane)).dflash.pending;
    }

    void set_dflash_pending_count(std::int32_t lane, std::int32_t count);
    [[nodiscard]] DflashLaneState& dflash_lane(std::int32_t lane);

    [[nodiscard]] bool has_dflash() const noexcept { return dflash_cache_ != nullptr; }

    [[nodiscard]] std::size_t device_bytes() const noexcept { return backing_.bytes; }

private:
    struct LaneState {
        bool open              = false;
        std::int32_t committed = 0;
        DflashLaneState dflash;
        std::int64_t reserved_tokens = 0;
        PagedKVAllocation pages;
        // Deferred GDN prefix: gdn_pending records of pending-bank row gdn_record_row.
        std::int32_t gdn_pending    = 0;
        std::int32_t gdn_record_row = 0;
        bool gdn_ambiguous          = false;
    };

    void discard_gdn_pending(LaneState& lane) noexcept;

    [[nodiscard]] const LaneState& open_lane(std::int32_t lane) const;

    std::int32_t lanes_         = 0;
    std::int32_t lane_capacity_ = 0;
    ops::QsaKvFormat format_    = ops::QsaKvFormat::NVFP4G16;
    DeviceBuffer backing_;
    LinearAttentionStatePool gdn_;
    std::unique_ptr<PagedKVPool> pool_;
    std::array<ops::QsaPagedState, kQsaLayers> qsa_{};
    Tensor ple_history_;
    Tensor lane_ids_;
    Tensor token_counts_;
    Tensor allowed_;
    Tensor tail_logits_;
    std::unique_ptr<CyclicKVCache> dflash_cache_;
    Tensor dflash_pending_features_;
    CudaEvent gdn_written_{cudaEventDisableTiming};
    GdnReplayRecords gdn_bank_;
    // Width and row-to-lane map of the round that last wrote gdn_bank_.
    std::int32_t gdn_bank_width_ = 0;
    std::int32_t gdn_bank_rows_  = 0;
    std::array<std::int32_t, kMaxLanes> gdn_bank_lanes_{};
    // Declared after pool_ so that every allocation is released before the pool is destroyed.
    std::vector<LaneState> lane_states_;
};

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
