#pragma once

// ninfer::ops::detail - registered problems, validation and launch selection of the I8G32 (A8)
// integer-code projections (`linear` and `grouped_linear` over an I8G32Activation).

#include "ninfer/ops/i8g32_activation.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Decode-band launches (T <= 8 kS8A8SmallTMaxTokenTiles) hold every token in one CTA, one 16-row
// tile per CTA with K split over up to kS8A8SmallTMaxKSplit warps; wider launches tile tokens by
// kS8A8WideTokenTiles 8-token tiles over kS8A8WideRowWarps row tiles per CTA without a K split.
inline constexpr int kS8A8SmallTMaxTokenTiles = 9;
inline constexpr int kS8A8SmallTMaxKSplit     = 10;
inline constexpr int kS8A8WideTokenTiles      = 8;
inline constexpr int kS8A8WideRowWarps        = 8;

// One registered weight problem: `groups` activation slices of K rows each feed N / groups output
// rows apiece (groups == 1 for an ordinary projection).
struct S8A8Problem {
    QType qtype;
    std::int32_t n;
    std::int32_t k;
    std::int32_t groups;
};

// The launch configuration of one call: `token_tiles` 8-token MMA tiles per CTA, `row_warps`
// 16-row tiles per CTA and `k_split` warps per row tile along K.
struct S8A8Launch {
    std::int32_t token_tiles;
    std::int32_t row_warps;
    std::int32_t k_split;
};

// Throws std::invalid_argument when the problem is not registered or tokens <= 0.
[[nodiscard]] S8A8Launch select_s8_a8_launch(const S8A8Problem& problem, std::int32_t tokens);

// Validates one call of a registered problem: the weight descriptor (GGML_Q5_K Contiguous, or
// W8G32_F16S RowSplit with FP16 scales, [N, K] with 16-byte-aligned planes), the activation
// [groups K, T] and the contiguous, non-null, 16-byte-aligned FP32 or BF16 output [N, T]. Throws
// std::invalid_argument naming `op`.
void validate_s8_a8_call(const S8A8Problem& problem, const Weight& weight, const I8G32Activation& x,
                         const Tensor& out, const char* op);

// Enqueues y = W x for a validated call.
void s8_a8_linear_launch(const S8A8Problem& problem, const Weight& weight, const I8G32Activation& x,
                         Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops::detail
