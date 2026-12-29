#pragma once

#include "core/layout.h"
#include "core/tensor.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/speculative_round.h"
#include "ninfer/ops/token_logprobs.h"
#include "ninfer/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace ninfer::targets::qwen3_6 {

// Concurrent requests one Qwen3.6-family Program serves at most: the rows of its batched Ops, graph
// frontier and round packets.
inline constexpr std::uint32_t kQwenMaximumConcurrency = 12;
static_assert(kQwenMaximumConcurrency <= kMaximumConcurrency);

inline constexpr std::uint32_t kMtpDecodeMaximumDrafts    = 5;
inline constexpr std::uint32_t kMtpDecodeMaximumWidth     = kMtpDecodeMaximumDrafts + 1;
inline constexpr std::uint32_t kDFlashDecodeMaximumDrafts = 15;
inline constexpr std::uint32_t kDFlashDecodeMaximumWidth  = kDFlashDecodeMaximumDrafts + 1;

struct RoundStateSpec {
    std::int32_t hidden          = 0;
    std::int32_t output_rows     = 0;
    std::uint32_t batch_capacity = 1;
    std::uint32_t draft_window   = 0;
    // Packed DFlash verify width. 0 means draft_window+1 (chain). Tree verify sets this to the
    // packed N, which may be smaller than the expand width.
    std::uint32_t dflash_verify_width = 0;
    bool enable_mtp                   = false;
    bool enable_dflash                = false;
};

static_assert(static_cast<std::uint32_t>(ops::kMaximumTopLogprobs) == kMaximumTopLogprobs);

// Per-token logprob records of one round frame in slot-major order: slot (i,b) of a [W,B] frame
// is element b*W + i, and its ops::kMaximumTopLogprobs ranked alternatives are contiguous. Only
// the slots of rows whose ingress logprob_rows flag is set are written.
template <std::size_t Slots>
struct RoundLogprobRecords {
    std::array<float, Slots> token_logprobs{};
    std::array<TokenId, Slots * ops::kMaximumTopLogprobs> top_ids{};
    std::array<float, Slots * ops::kMaximumTopLogprobs> top_logprobs{};
};

// Device views of one frame's logprob request flags and records (ops::token_logprobs operands).
struct RoundLogprobTensors {
    Tensor row_enabled;    // I32 [B]
    Tensor token_logprobs; // FP32 [W,B]
    Tensor top_ids;        // I32 [K,W,B]
    Tensor top_logprobs;   // FP32 [K,W,B]
};

// Scores a round's produced tokens into a frame's logprob records with ops::token_logprobs: slot
// (i,b) scores tokens[i,b] against logits column columns[i,b] (column i without `columns`), for
// i < counts[b] (every i without `counts`), in rows whose flag is set. `logits` is BF16
// [output_rows,C,batch] and `tokens` I32 [W,batch] with W and batch within the frame.
void record_round_logprobs(const RoundLogprobTensors& frame, const Tensor& logits,
                           const Tensor& tokens, const Tensor* counts, const Tensor* columns,
                           std::int32_t token_domain, cudaStream_t stream);

// Device frame of the token a prefill samples: its request flag and its one logprob record.
struct PrefillLogprobFrame {
    std::int32_t enabled = 0;
    RoundLogprobRecords<1> records;
};

// Stable pinned/device transfer format for ordinary decode. The full fixed-size object is copied
// once per round; only its exact-B prefixes are consumed by the model schedule.
struct OrdinaryDecodeIngress {
    std::array<TokenId, kQwenMaximumConcurrency> tokens{};
    std::array<std::int32_t, kQwenMaximumConcurrency> cache_positions{};
    std::array<std::int32_t, kQwenMaximumConcurrency> rope_positions{};
    std::array<std::int32_t, kQwenMaximumConcurrency> text_kv_table_rows{};
    std::array<std::int32_t, kQwenMaximumConcurrency> lanes{};
    // Nonzero for a row whose request reports token logprobs.
    std::array<std::int32_t, kQwenMaximumConcurrency> logprob_rows{};
    std::array<ops::SamplingConfig, kQwenMaximumConcurrency> sampling{};
};

struct OrdinaryDecodeEgress {
    std::array<TokenId, kQwenMaximumConcurrency> sampled_tokens{};
    RoundLogprobRecords<kQwenMaximumConcurrency> logprobs;
};

// Stable pinned/device transfer formats for concurrent MTP decode. The arrays use the maximum
// product domain; RoundState binds only the configured [K,C] and [K+1,C] prefixes.
struct MtpDecodeIngress {
    std::array<TokenId, kQwenMaximumConcurrency> anchors{};
    std::array<std::int32_t, kQwenMaximumConcurrency> base_frontiers{};
    std::array<std::int32_t, kQwenMaximumConcurrency> remaining_budgets{};
    std::array<std::int32_t, kQwenMaximumConcurrency> current_extents{};
    std::array<std::int32_t, kQwenMaximumConcurrency> target_valid_columns{};
    std::array<TokenId, std::size_t{kQwenMaximumConcurrency} * kMtpDecodeMaximumDrafts>
        current_drafts{};
    std::array<std::int32_t, std::size_t{kQwenMaximumConcurrency} * kMtpDecodeMaximumWidth>
        target_rope_positions{};
    std::array<std::int32_t, kQwenMaximumConcurrency> text_kv_table_rows{};
    std::array<std::int32_t, kQwenMaximumConcurrency> mtp_kv_table_rows{};
    std::array<std::int32_t, kQwenMaximumConcurrency> lanes{};
    std::array<std::int32_t, kQwenMaximumConcurrency> rope_deltas{};
    // Nonzero for a row whose request reports token logprobs.
    std::array<std::int32_t, kQwenMaximumConcurrency> logprob_rows{};
    std::array<ops::SamplingConfig, kQwenMaximumConcurrency> sampling{};
};

struct MtpDecodeEgress {
    std::array<TokenId, std::size_t{kQwenMaximumConcurrency} * kMtpDecodeMaximumWidth>
        licensed_tokens{};
    std::array<std::int32_t, kQwenMaximumConcurrency> licensed_counts{};
    std::array<std::int32_t, kQwenMaximumConcurrency> accepted_drafts{};
    // Step-major: all B rows for proposal step 0, followed by all B rows for step 1, etc.
    std::array<TokenId, std::size_t{kQwenMaximumConcurrency} * kMtpDecodeMaximumDrafts>
        next_drafts{};
    std::array<std::int32_t, kQwenMaximumConcurrency> next_extents{};
    // Slot (i,b) scores licensed_tokens[i,b] at the frame's configured width.
    RoundLogprobRecords<std::size_t{kQwenMaximumConcurrency} * kMtpDecodeMaximumWidth> logprobs;
};

// Stable pinned/device transfer formats for one exact-B DFlash transaction. The proposal is
// produced and verified in the same round, so no draft state crosses the round boundary.
struct DFlashDecodeIngress {
    std::array<TokenId, kQwenMaximumConcurrency> anchors{};
    std::array<std::int32_t, kQwenMaximumConcurrency> execution_frontiers{};
    std::array<std::int32_t, kQwenMaximumConcurrency> context_frontiers{};
    std::array<std::int32_t, kQwenMaximumConcurrency> proposal_extents{};
    std::array<std::int32_t, kQwenMaximumConcurrency> target_valid_columns{};
    std::array<std::int32_t, kQwenMaximumConcurrency> text_kv_table_rows{};
    std::array<std::int32_t, kQwenMaximumConcurrency> lanes{};
    // DFlash companion positions remain absolute. The target verifier applies this per-row
    // MRoPE delta to its own position panel after proposal construction.
    std::array<std::int32_t, kQwenMaximumConcurrency> rope_deltas{};
    // Nonzero for a row whose request reports token logprobs.
    std::array<std::int32_t, kQwenMaximumConcurrency> logprob_rows{};
    std::array<ops::SamplingConfig, kQwenMaximumConcurrency> sampling{};
};

struct DFlashDecodeEgress {
    std::array<TokenId, std::size_t{kQwenMaximumConcurrency} * kDFlashDecodeMaximumWidth>
        licensed_tokens{};
    std::array<std::int32_t, kQwenMaximumConcurrency> licensed_counts{};
    std::array<std::int32_t, kQwenMaximumConcurrency> accepted_drafts{};
    std::array<std::int32_t, kQwenMaximumConcurrency> accepted_column{};
    std::array<std::int32_t, std::size_t{kQwenMaximumConcurrency} * kDFlashDecodeMaximumWidth>
        fold_path{};
    // Chain p-less proposal calibration [G,k,B] of the round
    // (ops::speculative_accept_greedy_drafts), packed at the round's k and batch.
    std::array<float, std::size_t{ops::kPLessProposalCalibrationTemperatureCount} *
                          kDFlashDecodeMaximumDrafts * kQwenMaximumConcurrency>
        proposal_calibration{};
    // Slot (i,b) scores licensed_tokens[i,b] at the frame's configured width.
    RoundLogprobRecords<std::size_t{kQwenMaximumConcurrency} * kDFlashDecodeMaximumWidth> logprobs;
};

struct OrdinaryDecodeStateLayout {
    LayoutRegion ingress;
    LayoutRegion egress;
    TensorRegion logits;
    TensorRegion hidden;
};

struct MtpPrefillStateLayout {
    TensorRegion position;
    TensorRegion ar_hidden;
    TensorRegion draft_tokens;
    TensorRegion target_input_ids;
    TensorRegion target_positions;
};

struct DFlashPrefillStateLayout {
    TensorRegion produced_count;
};

struct MtpDecodeStateLayout {
    LayoutRegion ingress;
    LayoutRegion egress;
    TensorRegion verify_ids;
    TensorRegion target_positions;
    TensorRegion target_argmax;
    TensorRegion target_logits;
    TensorRegion target_hidden;
    TensorRegion target_continuation_hidden;
    TensorRegion proposal_logits;
    TensorRegion alignment_ids;
    TensorRegion alignment_hidden;
    TensorRegion ar_hidden;
    TensorRegion next_hidden;
    TensorRegion ar_positions;
    TensorRegion ar_rope_positions;
    TensorRegion ar_valid_columns;
};

struct DFlashDecodeStateLayout {
    LayoutRegion ingress;
    LayoutRegion egress;
    TensorRegion proposal_ids;
    TensorRegion proposal_positions;
    TensorRegion target_rope_positions;
    TensorRegion append_positions;
    TensorRegion append_counts;
    TensorRegion draft_tokens;
    TensorRegion selector_ids;
    TensorRegion selector_q;
    TensorRegion verify_ids;
    TensorRegion parent_index;
    TensorRegion gdn_tree_schedule;
    TensorRegion ancestor_mask;
    TensorRegion cache_positions;
    TensorRegion target_argmax;
    TensorRegion target_logits;
    TensorRegion target_hidden;
    TensorRegion target_continuation_hidden;
};

struct RoundStateLayout {
    RoundStateSpec spec;
    std::optional<OrdinaryDecodeStateLayout> ordinary;
    TensorRegion token;
    TensorRegion pos;
    TensorRegion rope_pos;
    TensorRegion rope_delta;
    TensorRegion logits;
    TensorRegion text_kv_table_row;
    TensorRegion backend_kv_table_row;
    std::optional<MtpPrefillStateLayout> mtp;
    std::optional<DFlashPrefillStateLayout> dflash_prefill;
    std::optional<MtpDecodeStateLayout> mtp_decode;
    std::optional<DFlashDecodeStateLayout> dflash_decode;
    LayoutRegion prefill_logprobs;
    bool complete = false;
};

struct OrdinaryDecodeState {
    DeviceSpan ingress;
    DeviceSpan egress;
    Tensor tokens;
    Tensor cache_positions;
    Tensor rope_positions;
    Tensor text_kv_table_rows;
    Tensor lanes;
    const ops::SamplingConfig* sampling = nullptr;
    Tensor sampled_tokens;
    RoundLogprobTensors logprobs;
    Tensor logits;
    Tensor hidden;

    OrdinaryDecodeState() = default;
    OrdinaryDecodeState(DeviceSpan backing, const OrdinaryDecodeStateLayout& layout,
                        std::uint32_t batch_capacity);
};

// The two planning calls expose one deliberate exact-target extension seam after scalar logits.
// This lets a target retain its schedule-sized prefill activation at the established physical
// address without making that activation part of the family round contract.
[[nodiscard]] RoundStateLayout begin_round_state_layout(LayoutBuilder& builder,
                                                        const RoundStateSpec& spec);
void complete_round_state_layout(LayoutBuilder& builder, RoundStateLayout& layout);

struct MtpPrefillState {
    Tensor position;
    Tensor ar_hidden;
    Tensor draft_tokens;
    Tensor target_input_ids;
    Tensor target_positions;

    MtpPrefillState() = default;
    MtpPrefillState(DeviceSpan backing, const MtpPrefillStateLayout& layout);
};

struct DFlashPrefillState {
    Tensor produced_count;

    DFlashPrefillState() = default;
    DFlashPrefillState(DeviceSpan backing, const DFlashPrefillStateLayout& layout);
};

struct MtpDecodeState {
    DeviceSpan ingress;
    DeviceSpan egress;
    Tensor anchors;
    Tensor base_frontiers;
    Tensor remaining_budgets;
    Tensor current_extents;
    Tensor target_valid_columns;
    Tensor current_drafts;
    Tensor target_rope_positions;
    Tensor text_kv_table_rows;
    Tensor mtp_kv_table_rows;
    Tensor lanes;
    Tensor rope_deltas;
    const ops::SamplingConfig* sampling = nullptr;
    Tensor licensed_tokens;
    Tensor licensed_counts;
    Tensor accepted_drafts;
    Tensor next_drafts;
    Tensor next_extents;
    RoundLogprobTensors logprobs;
    Tensor verify_ids;
    Tensor target_positions;
    Tensor target_argmax;
    Tensor target_logits;
    Tensor target_hidden;
    Tensor target_continuation_hidden;
    Tensor proposal_logits;
    Tensor alignment_ids;
    Tensor alignment_hidden;
    Tensor ar_hidden;
    Tensor next_hidden;
    Tensor ar_positions;
    Tensor ar_rope_positions;
    Tensor ar_valid_columns;

    MtpDecodeState() = default;
    MtpDecodeState(DeviceSpan backing, const MtpDecodeStateLayout& layout,
                   std::uint32_t batch_capacity, std::uint32_t draft_window);
};

struct DFlashDecodeState {
    DeviceSpan ingress;
    DeviceSpan egress;
    Tensor anchors;
    Tensor execution_frontiers;
    Tensor context_frontiers;
    Tensor proposal_extents;
    Tensor target_valid_columns;
    Tensor text_kv_table_rows;
    Tensor lanes;
    Tensor rope_deltas;
    const ops::SamplingConfig* sampling = nullptr;
    Tensor licensed_tokens;
    Tensor licensed_counts;
    Tensor accepted_drafts;
    Tensor proposal_ids;
    Tensor proposal_positions;
    Tensor target_rope_positions;
    Tensor append_positions;
    Tensor append_counts;
    Tensor draft_tokens;
    Tensor selector_ids;
    Tensor selector_q;
    Tensor verify_ids;
    Tensor parent_index;
    Tensor gdn_tree_schedule;
    Tensor ancestor_mask;
    Tensor cache_positions;
    Tensor accepted_column;
    Tensor fold_path;
    // FP32 [G*kDFlashDecodeMaximumDrafts*B] egress storage; a round views its packed [G,k,B]
    // prefix.
    Tensor proposal_calibration;
    RoundLogprobTensors logprobs;
    Tensor target_argmax;
    Tensor target_logits;
    Tensor target_hidden;
    Tensor target_continuation_hidden;

    DFlashDecodeState() = default;
    DFlashDecodeState(DeviceSpan backing, const DFlashDecodeStateLayout& layout,
                      std::uint32_t batch_capacity, std::uint32_t draft_window);
};

struct RoundState {
    std::optional<OrdinaryDecodeState> ordinary;
    Tensor token;
    Tensor pos;
    Tensor rope_pos;
    Tensor rope_delta;
    Tensor logits;
    Tensor text_kv_table_row;
    Tensor backend_kv_table_row;
    std::optional<MtpPrefillState> mtp;
    std::optional<DFlashPrefillState> dflash_prefill;
    std::optional<MtpDecodeState> mtp_decode;
    std::optional<DFlashDecodeState> dflash_decode;
    // The prefill-sampled token's logprob frame: `token` scored against `logits`.
    DeviceSpan prefill_logprob_frame;
    RoundLogprobTensors prefill_logprobs;

    RoundState() = default;
    RoundState(DeviceSpan backing, const RoundStateLayout& layout);
};

} // namespace ninfer::targets::qwen3_6
