#pragma once

// ninfer::ops - manifold-constrained hyper-connections (DeepSeek-V4.1-Flash mHC): a residual
// stream of 4 copies of width 5120, read through a learned convex mix and written back through a
// doubly stochastic mix.

#include "ninfer/ops/i8g32_activation.h"
#include "ninfer/ops/partial_check.h"

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

inline constexpr std::int32_t kMhcCopies             = 4;
inline constexpr std::int32_t kMhcWidth              = 5120;
inline constexpr std::int32_t kMhcMixes              = 24; // 4 pre + 4 post + 16 comb
inline constexpr std::int32_t kMhcSinkhornIterations = 20;

/** Minimum scratch bytes for every T in [min_columns, max_columns], within [1, 2^20]. */
[[nodiscard]] std::size_t mhc_coefficients_workspace_capacity_bytes(std::int32_t min_columns,
                                                                    std::int32_t max_columns);

/*
 * The residual X of column t is FP32 [5120, 4, T]: X_j[d] = x[d, j, t], copy j < 4 contiguous.
 * Mixing weights are FP32: pre and post [4, T], comb [16, T] with comb[j][k] = element 4 j + k
 * of column t (j the source copy, k the destination copy).
 */

/**
 * Op: mhc_coefficients
 *
 *   v       = flat(X[:, :, t])                         (20480 values, v[5120 j + d] = X_j[d])
 *   m_o     = (fn[o] . v) / sqrt(mean(v^2) + 1e-20)    o < 24
 *   pre_j   = sigmoid(m_j scale[0] + base[j]) + 1e-6
 *   post_j  = 2 sigmoid(m_{4+j} scale[1] + base[4+j])
 *   c[j][k] = m_{8+4j+k} scale[2] + base[8+4j+k]
 *   c       = rowsoftmax_k(c) + 1e-6, then c[j][k] /= (sum_j c[j][k] + 1e-6), then 19 times
 *             c[j][k] /= (sum_k c[j][k] + 1e-6) followed by c[j][k] /= (sum_j c[j][k] + 1e-6)
 *   comb    = c
 *
 * x FP32 [5120, 4, T]; fn F32 [20480, 24] (Tensor ne {20480, 24}, row o contiguous); scale F32
 * [3]; base F32 [24]; pre, post FP32 [4, T]; comb FP32 [16, T]. 1 <= T <= 2^20; every tensor is
 * contiguous and 16-byte aligned; outputs do not overlap the inputs or each other.
 *
 * Numeric: the dot products and the mean of squares accumulate in FP32 (eight fixed K slices
 * merged in ascending order); the sigmoids, softmax and Sinkhorn passes are FP32. The oracle is
 * the FP64 formula. The caller's device scratch must be 256-byte aligned, disjoint from the
 * tensors and have capacity from the sizing query. It may be empty when the query returns zero.
 * Scratch and tensors must outlive the stream work. Execution is asynchronous and graph-capturable;
 * invalid arguments throw std::invalid_argument before any work is queued.
 */
void mhc_coefficients(const Tensor& x, const Tensor& fn, const Tensor& scale, const Tensor& base,
                      Tensor& pre, Tensor& post, Tensor& comb, DeviceSpan workspace,
                      cudaStream_t stream);

/**
 * The normalized read of a residual: y[:, t] = h / sqrt(mean(h^2) + 1e-20) * norm_weight with
 * h = sum_j weights[j, t] X_j. weights FP32 [4, T] (a pre mix), norm_weight F32 [5120]. The result
 * is written to `bf16` (BF16 [5120, T]) and/or `i8g32` (the I8G32 activation [5120, T] of the FP32
 * result, i8g32_activation.h); at least one is non-null.
 */
struct MhcRead {
    Tensor weights;
    Tensor norm_weight;
    Tensor* bf16           = nullptr;
    I8G32Activation* i8g32 = nullptr;
};

/**
 * Op: mhc_read
 *
 * Applies MhcRead to x FP32 [5120, 4, T]. Numeric: h and the mean of squares are FP32 (the mean
 * merged in a fixed order over the CTAs of a column's cluster), the scale is an FP32 rsqrt; the
 * BF16 output rounds once and the I8G32 output is the codec of the FP32 values. The oracle is the
 * FP64 formula. Workspace: none. Asynchronous on `stream`, graph-capturable; invalid arguments
 * throw before any work is queued.
 */
void mhc_read(const Tensor& x, const MhcRead& read, cudaStream_t stream);

// Extra partials of the sublayer output. An empty remote tensor omits the remote sum; an
// empty remote_map uses the token column directly. All views are borrowed for the enqueue.
struct MhcWritePartials {
    Tensor shared;
    Tensor remote;
    Tensor remote_map;
    // Classifies the remote values the write adds; needs a remote partial.
    PartialCheck remote_check;
};

/**
 * Op: mhc_write
 *
 *   X'_k[d] = post[k, t] f[d, t] + sum_j comb[j][k] X_j[d]
 *
 * f FP32 [5120, T] is the sublayer output. With `partials`, its effective value is
 * RN32(f[d,t] + shared[d,t]) plus remote[d,c], when present, by a second RN32 addition.
 * shared is FP32 [5120,T] and remote is BF16 [5120,C]. When remote_map (I32 [T]) is
 * present, c = clamp(remote_map[t], -1, C - 1) and c == -1 skips the remote read and add.
 * Otherwise c = t and C >= T. A map requires a remote tensor, as does a remote_check, which
 * classifies the remote values added (partial_check.h).
 *
 * x_in, x_out FP32 [5120, 4, T]; x_out may be x_in but must not otherwise overlap it or
 * any other input. With `then`, applies MhcRead to X'; its outputs are disjoint from all
 * other tensors. Every tensor is contiguous and 16-byte aligned. The oracle is the FP64
 * formula with the specified partial-sum additions. No workspace. Asynchronous on `stream`,
 * graph-capturable; invalid arguments throw before any work is queued.
 */
void mhc_write(const Tensor& f, const Tensor& x_in, const Tensor& post, const Tensor& comb,
               Tensor& x_out, const MhcRead* then, cudaStream_t stream,
               const MhcWritePartials* partials = nullptr);

} // namespace ninfer::ops
