#pragma once

#include "ninfer/ops/i8g32_activation.h"

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops {

/**
 * Computes two same-shaped projections of one input:
 *
 *   first_out[:,t]  = linear(x[:,t], first_weight)
 *   second_out[:,t] = linear(x[:,t], second_weight).
 *
 * `x` is contiguous BF16 [5120,T], both outputs are distinct contiguous BF16 [1024,T], and both
 * weights are RowSplit W8G32_F16S [1024,5120] with FP16 scales. Every positive T is admitted.
 * Numeric semantics are those of linear(). Inputs, outputs, and weight planes must be mutually
 * non-overlapping. The Op requires no caller-owned transient storage and has no persistent state
 * side effect.
 */
void linear_pair(const Tensor& x, const Weight& first_weight, const Weight& second_weight,
                 Tensor& first_out, Tensor& second_out, cudaStream_t stream);

/**
 * Computes two projections of one I8G32 activation (the A8 profile of `linear`):
 *
 *   first_out[:,t]  = linear(x[:,t], first_weight)
 *   second_out[:,t] = linear(x[:,t], second_weight).
 *
 * Registered pairs (first, second): W8G32_F16S [1280,5120] with [512,5120] (attn_q_a with
 * attn_kv) and GGML_Q5_K or W8G32_F16S [2304,5120] with [2304,5120] (the target's and the DSpark
 * drafter's shared-expert gate and up); other
 * pairs throw. `x` is an I8G32 activation [K,T] (a column
 * slice is admitted); the outputs are contiguous, 16-byte-aligned, of one dtype (FP32 or BF16),
 * [N_first,T] and [N_second,T], and do not overlap each other, `x` or the weights. Every T that
 * `linear` admits is admitted.
 *
 * Each output is bitwise the result of the corresponding single `linear` call at the same T and
 * carries its numerical contract. In their shared decode band (T <= 24) both projections run as one
 * launch; wider T runs one launch per projection. No workspace and no persistent state;
 * asynchronous on `stream` and graph-capturable; invalid arguments throw std::invalid_argument
 * before any work is queued. `prologue` can permit early reads of both decode-band weights,
 * subject to the `I8G32WeightPrologue` readiness and lifetime requirements.
 */
void linear_pair(const I8G32Activation& x, const Weight& first_weight, const Weight& second_weight,
                 Tensor& first_out, Tensor& second_out, cudaStream_t stream,
                 I8G32WeightPrologue prologue = I8G32WeightPrologue::Ordered);

} // namespace ninfer::ops
