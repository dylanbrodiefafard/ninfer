#pragma once

// ninfer::ops - Engram reader Ops (DeepSeek-V4.1-Flash): the IQ4_NL table rows of a column as the
// exact int8 activation of the Engram projection, and the gated per-copy injection of the
// projection's value into the residual.

#include "ninfer/ops/i8g32_activation.h"
#include "ninfer/ops/mhc.h"

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr std::int32_t kEngramRowsPerColumn = 24;
inline constexpr std::int32_t kEngramRowDim        = 256;
inline constexpr std::int32_t kEngramRowBytes      = 144; // 8 IQ4_NL blocks of 18 bytes
inline constexpr std::int32_t kEngramInput         = kEngramRowsPerColumn * kEngramRowDim;

/**
 * Op: engram_activation, engram_activation_gather
 *
 * Column t's Engram input e[:, t] (6144 values) is the concatenation of its 24 table rows in
 * order; a row is 256 values in 8 GGML IQ4_NL blocks of 18 bytes (FP16 d, then 16 bytes qs; value
 * j < 16 of a block is d * kvalues[qs[j] & 15] and value j + 16 is d * kvalues[qs[j] >> 4], with
 * kvalues = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}).
 *
 * The output is an I8G32 activation [6144, T] (i8g32_activation.h storage) representing e
 * exactly: group 8 i + b (row i, block b) has codes kvalues[...] (in [-127, 113]), scale FP32(d)
 * and scaled_sum FP32(d * sum codes). It is not the I8G32 codec of e (that would rescale each
 * group to its maximum); `linear` consumes it as the represented values codes * scale.
 *
 * engram_activation reads staged rows: rows U8 [3456, T] (column t's 24 rows contiguous, row
 * stride nb[1] a multiple of 2). engram_activation_gather reads table rows by index: table U8
 * [144, R] (row-major rows, device or mapped pinned host memory), row_ids I64 [24, T] in [0, R).
 * Every FP16 d is finite. Exact: every output byte compares exactly.
 *
 * Workspace: none. Execution: asynchronous on `stream`, graph-capturable; invalid shapes throw
 * std::invalid_argument before any work is queued.
 */
void engram_activation(const Tensor& rows, I8G32Activation& out, cudaStream_t stream);
void engram_activation_gather(const Tensor& table, const Tensor& row_ids, I8G32Activation& out,
                              cudaStream_t stream);

/**
 * Op: engram_gate_inject
 *
 * With key_j = kv[5120 j .. 5120 j + 5120, t] (j < 4), value = kv[20480 .. 25600, t] and the
 * folded gate weight g_j = gate_weight[:, j]:
 *
 *   r_j    = 1 / sqrt(mean(X_j^2) + 1e-20) / sqrt(mean(key_j^2) + 1e-20)
 *   s_j    = sum_d X_j[d] g_j[d] key_j[d] * r_j / sqrt(5120)
 *   gate_j = sigmoid(sign(s_j) sqrt(max(|s_j|, 1e-6)))
 *   X_j   += gate_j * value
 *
 * kv FP32 [25600, T] (the Engram projection output); gate_weight F32 [5120, 4] (Tensor ne
 * {5120, 4}, copy j contiguous); x FP32 [5120, 4, T], updated in place. With `then`, the same call
 * applies `then` (MhcRead, mhc.h) to the updated residual. Numeric: the reductions are FP32 in a
 * fixed order; the oracle is the FP64 formula. Workspace: none. Asynchronous on `stream`,
 * graph-capturable; invalid arguments throw before any work is queued.
 */
void engram_gate_inject(const Tensor& kv, const Tensor& gate_weight, Tensor& x, const MhcRead* then,
                        cudaStream_t stream);

} // namespace ninfer::ops
