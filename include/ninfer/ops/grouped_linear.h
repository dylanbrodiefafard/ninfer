#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/i8g32_activation.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

/**
 * @brief Applies `groups` independent projections, each to its own contiguous slice of the input.
 *
 * @details With N_g = N / groups output rows per group, output row n belongs to group
 * g = floor(n / N_g) and reads input rows [g K, (g + 1) K):
 *
 * @f[
 *   \mathrm{ideal}_{n,t} = \sum_{k=0}^{K-1} w_{n,k}\, x_{gK + k,\,t}.
 * @f]
 *
 * This is the block-diagonal projection whose weight `w` [N,K] stacks the groups' [N_g,K]
 * matrices along N (DeepSeek-V4.1-Flash `attn_output_a`: 8 groups of [1024,4096] over the
 * 8 x 4096 attention output).
 *
 * @par Registered problems
 * GGML_Q5_K in `ggml-block-rows-v1` (QuantLayout::Contiguous), the stored [8,1024,4096] tensor
 * bound as [N,K] = [8192,4096] with groups = 8 (the target), and W8G32_F16S RowSplit [8192,4096]
 * with groups = 8 (the DSpark drafter), at every positive T up to 4,718,520. Other problems throw
 * std::invalid_argument.
 *
 * @par Tensors, numerics and determinism
 * `x` is an I8G32 activation [groups K, T]; `out` is contiguous, non-null, 16-byte-aligned FP32 or
 * BF16 [N,T] and must not overlap `x` or the weight. The oracle, criterion and per-column
 * determinism are those of the I8G32 `linear` overload (`ninfer/ops/linear.h`), applied per group.
 * No workspace and no persistent state; execution is enqueued on `stream`.
 */
void grouped_linear(const I8G32Activation& x, const Weight& w, std::int32_t groups, Tensor& out,
                    cudaStream_t stream);

/** Bytes of 16-byte-aligned scratch for the I8G32 result overload at `columns`. Throws for an
 * invalid width. Zero means the scratch is not used. Size at the widest call to reuse scratch
 * across a forward phase. */
[[nodiscard]] std::size_t grouped_linear_i8g32_workspace_bytes(std::int32_t columns);

/** Projects and quantizes the FP32 result with the exact I8G32 codec (no BF16 rounding).
 * Supports only the registered grouped Q5_K problem above. The output has N rows and T columns;
 * either activation may be a strided column slice. The weight, input, outputs and active scratch
 * must have disjoint storage spans. The caller owns all storage through stream completion.
 * The compact route has no global FP32 intermediate; wider calls materialize it in `workspace`.
 * `prologue` can permit early weight reads at T <= 16 subject to the `I8G32WeightPrologue`
 * readiness and lifetime requirements. Invalid shapes, spans or scratch throw
 * std::invalid_argument. */
void grouped_linear(const I8G32Activation& x, const Weight& w, std::int32_t groups,
                    I8G32Activation& out, DeviceSpan workspace, cudaStream_t stream,
                    I8G32WeightPrologue prologue = I8G32WeightPrologue::Ordered);

} // namespace ninfer::ops
