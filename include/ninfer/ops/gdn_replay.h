#pragma once

#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <span>

namespace ninfer::ops {

struct GdnReplayFoldRow {
    std::int32_t linear_state_slot;
    std::int32_t commit_columns;
    std::array<std::int32_t, 16> path{};
    std::int32_t path_length = -1;
};

/**
 * Op: gdn_replay_fold
 *
 * Replays each row's accepted records across every registered GDN layer and updates the
 * caller-selected absolute linear-attention state slot in place. rows[b] always maps to physical
 * record row b; rows are not filtered, compressed, or reordered. The active row count is
 * rows.size() and must be in [1,records.spec.record_capacity].
 *
 * linear_state_slot is in [0,states.spec.slot_count), is distinct across active rows, and is the
 * same absolute slot used to produce that row's records. commit_columns is in [0,T] and is the
 * linear/MTP packed prefix. Zero is a strict no-op for the row: no record or state is read and
 * neither recurrent state nor convolution history is written. path_length < 0 keeps that prefix
 * behavior: the Op consumes raw key/value/{g,beta} records in packed order [0,commit_columns) and
 * sets convolution history to tail_3(old_history || conv_record[0:commit_columns]).
 *
 * path_length == 0 is also a strict no-op. path_length > 0 replays records at
 * path[0], path[1], ..., path[path_length-1] in that time order. Each path[i] is in [0,T). The
 * convolution history is tail_3(old_history || conv_record[path[0]], ...,
 * conv_record[path[path_length-1]]).
 *
 * The record width T is 1..16. The Op admits the registered all-layer geometries only: 48
 * (Qwen3.6-family 27B) or 36 (Qwen3.8-Flash-Next) GDN layers of 16 q/k heads, 48 value heads of
 * 128 and 10240 convolution channels, and 30 (Qwen4-35B-A3B) GDN layers of 16 q/k heads, 32 value
 * heads of 128 and 8192 convolution channels. It owns no workspace or metadata allocation, and does
 * not read query or generate token output. The record planes it reads are read-only, disjoint, and
 * do not overlap either state region.
 *
 * `part` selects the state planes written. Complete writes both as described above. Convolution
 * writes only the convolution history and reads only the conv records; Recurrence writes only the
 * FP32 recurrent state and does not read the conv records, whose tensor may then be empty. The two
 * parts applied once each in either order leave the same bytes as one Complete fold, because the
 * recurrence never reads convolution history and the history update never reads recurrent state.
 */
enum class GdnReplayFoldPart : std::uint8_t { Complete, Convolution, Recurrence };

void gdn_replay_fold(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                     std::span<const GdnReplayFoldRow> rows, cudaStream_t stream,
                     GdnReplayFoldPart part = GdnReplayFoldPart::Complete);

/**
 * Device descriptor of one current row's pending accepted prefix: four I32 words.
 *
 * record_row is the physical row in the pending bank, in [0,capacity). commit_columns is the
 * accepted prefix still to apply, in [0,width]; zero means the row has no pending prefix. width is
 * the packed record width of the round that wrote the bank, in [1,capacity width]. reserved is
 * zero.
 */
struct GdnPendingFoldRow {
    std::int32_t record_row;
    std::int32_t commit_columns;
    std::int32_t width;
    std::int32_t reserved;
};

static_assert(sizeof(GdnPendingFoldRow) == 16);

/**
 * One GDN layer's view of a pending record bank.
 *
 * `records` is an all-layer bank whose spec.width is its capacity width; a row written at a
 * narrower width w occupies columns ((layer * record_capacity + record_row) * w + t), the layout of
 * GdnReplayRecords at width w, which fits inside the capacity allocation. Only the key, value and
 * gate planes are read; the conv plane may be empty. `rows` is device I32 [4,B], one
 * GdnPendingFoldRow per current row, 16-byte aligned.
 */
struct GdnPendingFold {
    GdnReplayRecords records;
    std::int32_t layer = 0;
    Tensor rows;
};

/**
 * Op: gated_delta_net_replay_record_pending
 *
 * gated_delta_net_replay_record (chain form, same q/k/v/g/beta/state/valid/slot/record/out
 * contracts and output bits) preceded, for every row whose pending descriptor has a positive
 * commit_columns c, by the in-place fold of that row's pending prefix: the c raw key, value and
 * {g,beta} records of the descriptor's bank row at pending.layer, replayed in packed order with
 * the arithmetic of gdn_replay_fold, advance the absolute slot initial_state_slots[b], and the
 * folded FP32 state is stored there before any current column's transition. The stored state is
 * bit-identical to gdn_replay_fold's Recurrence part over the same records; the chain then runs
 * from the folded registers, so records and out equal gated_delta_net_replay_record's run on the
 * folded pool. Rows with c == 0 read and write no state beyond the record Op.
 *
 * Unlike gated_delta_net_replay_record, the pool is written, so initial_state_slots must be
 * distinct across rows; the convolution history is never touched. Descriptors are device data
 * (graph-replayable); a descriptor outside its documented ranges traps the kernel. The pending
 * bank does not overlap any other operand. B = 1..12, T = 1..16, Hq = 16, Hv = 48 or 32; the
 * pending bank's spec is a registered gdn_replay_fold geometry with the operands' head counts.
 */
void gated_delta_net_replay_record_pending(const Tensor& q, const Tensor& k, const Tensor& v,
                                           const Tensor& g, const Tensor& beta, float scale,
                                           Tensor& ssm_states, const Tensor& valid_columns,
                                           const Tensor& initial_state_slots, Tensor& key_record,
                                           Tensor& value_record, Tensor& gate_record, Tensor& out,
                                           const GdnPendingFold& pending, cudaStream_t stream);

} // namespace ninfer::ops
