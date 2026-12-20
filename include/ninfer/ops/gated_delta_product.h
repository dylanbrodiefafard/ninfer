#pragma once

#include "core/linear_attention_state.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace ninfer::ops {

// Key/query width, value width and Householder updates per token of the Gated DeltaProduct
// recurrence (Mistral 5 Nano: 24 heads of these widths).
inline constexpr std::int32_t kGdpKeyDim   = 128;
inline constexpr std::int32_t kGdpValueDim = 64;
inline constexpr std::int32_t kGdpUpdates  = 3;

// Widest packed lane batch and per-lane width of gated_delta_product_snapshot.
inline constexpr std::int32_t kGdpSnapshotMaxBatch = 12;
inline constexpr std::int32_t kGdpSnapshotMaxWidth = 16;

/**
 * Op: gated_delta_product
 *
 * Math: for each head h independently, starting from S_h (value x key, [64,128]), for t in
 * increasing order, with n(x) = x / sqrt(sum(x^2) + 1e-6) over each 128-element row:
 *
 *   S_h          = exp(g[h,t]) * S_h
 *   for j = 0, 1, 2:
 *     kj         = n(k[:,j,h,t])
 *     S_h        = S_h + beta[j,h,t] * outer(v[:,j,h,t] - S_h kj, kj)
 *   ideal[:,h,t] = S_h n(q[:,h,t]) / sqrt(128)
 *
 * The decay applies once per token, before its first update, and the read follows its last
 * update. This equals Gated DeltaNet run over the interleaved sequence of 3T updates with
 * log-decay g on each token's first update and 0 on the others, reading only each token's last.
 *
 * Logical shapes: q BF16 [128,H,T]; k BF16 [128,3,H,T]; v BF16 [64,3,H,T]; g FP32 [H,T] (the
 * log-decay, finite and at most 0); beta FP32 [3,H,T]; state FP32 [128,64,H] (S_h[r,c] at element
 * c + 128 r + 8192 h); out BF16 [64,H,T]. H >= 1 and T >= 1 are any positive values; every tensor
 * is contiguous with non-null data, and inputs, state and out do not overlap one another.
 *
 * Numeric: the oracle evaluates the complete recurrence and `ideal` naively in FP64 from the
 * represented BF16 and FP32 inputs and the FP32 initial state. The BF16 out and the FP32 final
 * state are compared with it directly; out's storage rounding belongs to the Op's numerical
 * criterion, not the oracle.
 *
 * Effects: the in-place form reads and writes `state`, publishing the state after all T tokens.
 * The distinct-state form reads `state_in` and writes the final state to `state_out`, which is
 * either disjoint from `state_in` or exactly the same storage.
 *
 * Workspace: none. Execution: asynchronous on `stream`, graph-capturable for fixed views. Invalid
 * dtypes, shapes, layouts or aliasing throw std::invalid_argument before any work is queued.
 */
void gated_delta_product(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                         const Tensor& beta, Tensor& state, Tensor& out, cudaStream_t stream);

void gated_delta_product(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                         const Tensor& beta, const Tensor& state_in, Tensor& state_out, Tensor& out,
                         cudaStream_t stream);

/**
 * Op: gated_delta_product_snapshot
 *
 * gated_delta_product for B independent lanes over a state pool, keeping the state after every
 * column. q BF16 [128,H,W,B]; k BF16 [128,3,H,W,B] given as [128,3,H,W*B]; v BF16 [64,3,H,W*B];
 * g FP32 [H,W,B]; beta FP32 [3,H,W*B]; out BF16 [64,H,W,B]; states FP32 [128,64,H,Slots];
 * initial_state_slots and snapshot_base_slots I32 [B] on the device (possibly one tensor). B is in
 * [1, kGdpSnapshotMaxBatch]; W is any positive value for B = 1 and in [1, kGdpSnapshotMaxWidth]
 * otherwise. Column w of lane b is token w of that lane's sequence (input column w + W b).
 *
 * Lane b starts from slot initial_state_slots[b] and writes the state after its column w to slot
 * snapshot_base_slots[b] + w, by the recurrence and numeric profile of gated_delta_product. Every
 * slot index is in [0, Slots). The caller reserves disjoint [base, base + W) intervals and keeps
 * one lane's writes off another lane's initial slot; a lane may overwrite its own initial slot,
 * which it reads before writing. `states` is the only state mutated; no workspace.
 */
void gated_delta_product_snapshot(const Tensor& q, const Tensor& k, const Tensor& v,
                                  const Tensor& g, const Tensor& beta, Tensor& states,
                                  const Tensor& initial_state_slots,
                                  const Tensor& snapshot_base_slots, Tensor& out,
                                  cudaStream_t stream);

/**
 * Op: gated_delta_product_batch
 *
 * gated_delta_product_snapshot's outputs without publishing any state: q, k, v, g, beta, out and
 * initial_state_slots as there (B in [1, kGdpSnapshotMaxBatch], W in [1, kGdpSnapshotMaxWidth]),
 * with `states` FP32 [128,64,H,Slots] read only. Lane b's W columns run the recurrence from slot
 * initial_state_slots[b] by the numeric profile of gated_delta_product, so out equals the snapshot
 * form's bit for bit. Slots may repeat across lanes; nothing aliases out. A caller that keeps
 * k, v, g and beta can publish the state after any column prefix later with
 * gated_delta_product_fold. No workspace; asynchronous on `stream`; invalid operands throw
 * std::invalid_argument before any work is queued.
 */
void gated_delta_product_batch(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                               const Tensor& beta, const Tensor& states,
                               const Tensor& initial_state_slots, Tensor& out, cudaStream_t stream);

// Widest row set of one gated_delta_product_fold call.
inline constexpr std::int32_t kGdpFoldMaxRows = kGdpSnapshotMaxBatch;

/**
 * The GDP inputs of one batched round of B rows of W columns, kept for every layer of a GDP
 * state pool: per layer, the convolution input x, the recurrence's raw keys and values, and its
 * log-decays and betas, exactly as causal_conv1d_silu_batch_split and gated_delta_product_batch
 * consumed them. Each plane is contiguous with the layer outermost, its column capacity N at least
 * W B, and a round's column w of row b at column w + W b of each layer:
 *
 *   input  BF16 [C,N,L]     (C = the pool's convolution channels)
 *   key    BF16 [384H,N,L]  (gated_delta_product's k column, [128,3,H])
 *   value  BF16 [192H,N,L]  ([64,3,H])
 *   decay  FP32 [H,N,L]
 *   beta   FP32 [3H,N,L]
 */
struct GdpFoldRecords {
    Tensor input;
    Tensor key;
    Tensor value;
    Tensor decay;
    Tensor beta;
};

// One row of gated_delta_product_fold: the state slot to advance, the round row whose records
// advance it, and how many of its leading columns to apply.
struct GdpFoldRow {
    std::int32_t state_slot = 0;
    std::int32_t record_row = 0;
    std::int32_t columns    = 0;
};

/**
 * Op: gated_delta_product_fold
 *
 * Applies, for every layer of `states` and every row, the first `columns` columns of the row's
 * records (round width `width`) to its state slot in place:
 *
 *   convolution  window <- the last conv_width entries of (window || input[:, 0..columns))
 *   recurrence   S_h    <- gated_delta_product's per-token update over key, value, decay and beta
 *                          of columns 0..columns-1, in column order (no read-out)
 *
 * The recurrence uses gated_delta_product_batch's transition code and thread mapping, so the
 * folded state equals, bit for bit, the state gated_delta_product_snapshot publishes after column
 * `columns` - 1 of the same row; the window is copied exactly.
 *
 * `states` is a Mistral 5 Nano GDP pool view (H value heads of 64 x 128, conv_width 3, BF16
 * windows) whose planes do not overlap the records. rows.size() is in [1, kGdpFoldMaxRows];
 * state slots are distinct and in [0, Slots); record rows are in [0, N / width); columns is in
 * [0, width], zero making the row a strict no-op; width is in [1, kGdpSnapshotMaxWidth]. Reads
 * only the records; no workspace; asynchronous on `stream`. Invalid operands throw
 * std::invalid_argument before any work is queued.
 */
void gated_delta_product_fold(const GdpFoldRecords& records, std::int32_t width,
                              const LinearAttentionStateAllLayersView& states,
                              std::span<const GdpFoldRow> rows, cudaStream_t stream);

} // namespace ninfer::ops
