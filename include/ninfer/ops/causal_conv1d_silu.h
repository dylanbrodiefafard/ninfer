#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops {

/**
 * Depthwise causal width-4 convolution followed by SiLU. Let u[c,-3..-1] be the three values in
 * the input state and u[c,t]=x[c,t] for t>=0. Then
 *
 *   ideal[c,t] = SiLU(sum_{j=0..3} weight[c,j] * u[c,t-3+j]).
 *
 * `x` and `out` are contiguous BF16 [C,T], `weight` is contiguous BF16 [C,4], and a state is
 * contiguous BF16 [C,3] ordered oldest to newest. The oracle evaluates `ideal` naively in FP64 from
 * the represented inputs. The BF16 output is promoted and compared directly with that result;
 * output storage rounding belongs to the Op's numerical criterion, not the oracle. Kernel
 * accumulator and staging precision are implementation choices. Input, weight, output, and state
 * storage do not overlap except for the explicitly allowed exact alias between state input and
 * state output. No caller workspace is used. T may be any positive value.
 */

// Reads conv_state as the initial window and replaces it with the final three values after x.
void causal_conv1d_silu(const Tensor& x, const Tensor& weight, Tensor& conv_state, Tensor& out,
                        cudaStream_t stream);

// Distinct-state form. conv_state_in and conv_state_out may be disjoint or exactly the same
// storage; conv_state_out receives the trailing width-3 window of concat(conv_state_in,x).
void causal_conv1d_silu(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                        Tensor& conv_state_out, Tensor& out, cudaStream_t stream);

/**
 * Split-output form used by GDN prefill. It evaluates the same complete convolution and SiLU
 * formula, but writes the contiguous channel ranges directly to `query`, `key`, and `value`
 * instead of materializing one `[C,T]` output followed by three copies. The outputs are contiguous
 * BF16 `[Cq,T]`, `[Ck,T]`, and `[Cv,T]`, with `C=Cq+Ck+Cv`; all inputs, outputs, and state storage
 * are disjoint except that the running state is updated in place. The numerical oracle and output
 * criterion are identical to the ordinary form.
 */
void causal_conv1d_silu_split(const Tensor& x, const Tensor& weight, Tensor& conv_state,
                              Tensor& query, Tensor& key, Tensor& value, cudaStream_t stream);

/**
 * Snapshot form for B independent sequences. `x` and `out` are contiguous BF16 [C,W,B],
 * `conv_states` is contiguous BF16 [C,3,Slots], and `initial_state_slots` and
 * `snapshot_base_slots` are contiguous I32 [B]. `valid_columns` is either contiguous I32 [B],
 * with every value in [1,W], or an empty Tensor meaning every row has W valid columns. B=1
 * accepts every positive W; B=2..12 accepts W=1..16.
 *
 * Row b starts from the window selected by initial_state_slots[b]. After valid column j, the new
 * window is written to snapshot_base_slots[b]+j. Invalid-tail output columns are exact BF16 zero
 * and do not mutate state. The caller reserves the complete [base,base+W) interval for every row;
 * all row reservations are disjoint and no row overwrites another row's initial slot. A row's own
 * initial slot may lie in its destination reservation. `conv_states` is the only persistent state
 * mutated and must not overlap x, weight, metadata, or out.
 */
void causal_conv1d_silu_snapshot(const Tensor& x, const Tensor& weight, Tensor& conv_states,
                                 const Tensor& valid_columns, const Tensor& initial_state_slots,
                                 const Tensor& snapshot_base_slots, Tensor& out,
                                 cudaStream_t stream);

/**
 * Split-output snapshot form: the snapshot form's convolution, SiLU, state transitions and
 * invalid-tail zeros, with the output channel ranges written to `query`, `key` and `value`
 * (contiguous BF16 [Cq,W,B], [Ck,W,B] and [Cv,W,B], C = Cq + Ck + Cv) instead of one [C,W,B]
 * output, so a lane-batched recurrence reads its q, k and v operands without a copy. B is in
 * [1,12] and W in [1,16] for every B. The outputs are disjoint from every input, the state pool
 * and one another. The numerical oracle and output criterion are the snapshot form's.
 */
void causal_conv1d_silu_snapshot_split(const Tensor& x, const Tensor& weight, Tensor& conv_states,
                                       const Tensor& valid_columns,
                                       const Tensor& initial_state_slots,
                                       const Tensor& snapshot_base_slots, Tensor& query,
                                       Tensor& key, Tensor& value, cudaStream_t stream);

/**
 * Batch split form: the split snapshot form's outputs without publishing any window. Row b
 * starts from the window of slot initial_state_slots[b] of `conv_states` (BF16 [C,3,S], read
 * only; slots may repeat across rows) and its columns produce `query`, `key` and `value` exactly
 * as the split snapshot form does, invalid-tail columns included. A caller that keeps x can
 * publish the window after any valid column prefix later (gated_delta_product_fold appends the
 * prefix's x columns). Shapes, domain and disjointness as in the split snapshot form.
 */
void causal_conv1d_silu_batch_split(const Tensor& x, const Tensor& weight,
                                    const Tensor& conv_states, const Tensor& valid_columns,
                                    const Tensor& initial_state_slots, Tensor& query, Tensor& key,
                                    Tensor& value, cudaStream_t stream);

} // namespace ninfer::ops
