#pragma once

#include "ninfer/ops/i8g32_activation.h"

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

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
 * carries its numerical contract. In the decode band (T <= 16) both projections run as one
 * launch; wider T runs one launch per projection. No workspace and no persistent state;
 * asynchronous on `stream` and graph-capturable; invalid arguments throw std::invalid_argument
 * before any work is queued.
 */
void linear_pair(const I8G32Activation& x, const Weight& first_weight, const Weight& second_weight,
                 Tensor& first_out, Tensor& second_out, cudaStream_t stream);

/** Scratch capacity (bytes) for any positive T up to max_columns. */
[[nodiscard]] std::size_t linear_clamped_swiglu_i8g32_workspace_bytes(std::int32_t max_columns);

/**
 * Op: linear_clamped_swiglu_i8g32
 *
 * g = min(W_gate x, 10); u = clamp(W_up x, -10, 10); y = I8G32(g sigmoid(g) u).
 * Both weights are contiguous GGML_Q5_K [2304,5120], aligned to 16 bytes. x and y are
 * group-major I8G32 [5120,T] and [2304,T] respectively, including column slices. Weights and
 * x are decoded at their represented values; the two projections and SwiGLU have no
 * observable intermediate. `linear` defines the supported T range for these weights.
 * The write is disjoint from the inputs; scratch is 256-byte aligned and disjoint from
 * operands, with capacity from the sizing query (which can return zero). Asynchronous on
 * `stream`, graph-capturable. Invalid arguments throw before enqueue.
 */
void linear_clamped_swiglu_i8g32(const I8G32Activation& x, const Weight& gate, const Weight& up,
                                 I8G32Activation& y, DeviceSpan workspace, cudaStream_t stream);

} // namespace ninfer::ops
