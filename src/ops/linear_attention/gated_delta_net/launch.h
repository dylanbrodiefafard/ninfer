#pragma once

#include "core/gdn_replay_records.h"
#include "core/gdn_history.h"
#include "core/linear_attention_state.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail::gated_delta_net {

struct alignas(8) GdnReplayFoldKernelRow {
    std::int32_t linear_state_slot;
    std::int32_t commit_columns;
    std::int32_t path_length;
    std::int32_t path[16];
};

struct alignas(16) GdnReplayFoldKernelRows {
    GdnReplayFoldKernelRow row[12];
};

void launch_history_record(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                           const Tensor& beta, float scale, const Tensor& states,
                           const Tensor& valid, const Tensor& slots, Tensor& key_record,
                           Tensor& value_record, Tensor& gate_record, Tensor& out,
                           const GdnHistoryLayer& history, cudaStream_t stream,
                           const std::int32_t* schedule);
void launch_history_commit(const GdnReplayRecords& records, const GdnHistory& history,
                           LinearAttentionStateAllLayersView states,
                           const GdnReplayFoldKernelRows& rows, std::int32_t batch,
                           bool force_flush, cudaStream_t stream);

void launch_recurrent_fp32(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                           const Tensor& beta, float scale, Tensor& ssm_state, Tensor& out,
                           cudaStream_t stream);

void launch_recurrent(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                      const Tensor& beta, float scale, bool normalize_qk, Tensor& ssm_state,
                      Tensor& out, cudaStream_t stream);

void launch_recurrent_inout(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                            const Tensor& beta, float scale, bool normalize_qk,
                            const Tensor& ssm_state_in, Tensor& ssm_state_out, Tensor& out,
                            cudaStream_t stream);

void launch_recurrent_snapshot(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                               const Tensor& beta, float scale, bool normalize_qk,
                               Tensor& ssm_states, const Tensor& valid_columns,
                               const Tensor& initial_state_slots, const Tensor& snapshot_base_slots,
                               Tensor& out, cudaStream_t stream);

void launch_recurrent_record(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                             const Tensor& beta, float scale, const Tensor& ssm_states,
                             const Tensor& valid_columns, const Tensor& initial_state_slots,
                             Tensor& key_record, Tensor& value_record, Tensor& gate_record,
                             Tensor& out, cudaStream_t stream,
                             const std::int32_t* tree_schedule = nullptr);

void launch_tree_schedule(const std::int32_t* parent_index, const std::int32_t* valid_columns,
                          std::int32_t width, std::int32_t batch, std::int32_t* schedule,
                          cudaStream_t stream);

// publish_convolution / advance_recurrence select the planes gdn_replay_fold writes; at least one
// is true.
void launch_replay_fold(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                        const GdnReplayFoldKernelRows& rows, std::int32_t active_rows,
                        bool publish_convolution, bool advance_recurrence, cudaStream_t stream);

// Chain record preceded by each row's pending-prefix fold (gated_delta_net_replay_record_pending).
void launch_recurrent_record_pending(const Tensor& q, const Tensor& k, const Tensor& v,
                                     const Tensor& g, const Tensor& beta, float scale,
                                     Tensor& ssm_states, const Tensor& valid_columns,
                                     const Tensor& initial_state_slots, Tensor& key_record,
                                     Tensor& value_record, Tensor& gate_record, Tensor& out,
                                     const GdnReplayRecords& pending, std::int32_t pending_layer,
                                     const Tensor& pending_rows, cudaStream_t stream);

std::size_t chunked_workspace_bytes(std::int32_t value_heads, std::int32_t tokens);

void launch_normalize_fp16(const Tensor& x, Tensor& out, cudaStream_t stream);

void launch_chunked(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                    const Tensor& beta, float scale, const Tensor& ssm_state_in,
                    Tensor& ssm_state_out, Tensor& out, void* workspace,
                    std::size_t workspace_bytes, cudaStream_t stream);

} // namespace ninfer::ops::detail::gated_delta_net
