#pragma once

// ninfer::ops::detail - registered problems, validation and launch selection of the I8G32 (A8)
// integer-code projections (`linear` and `grouped_linear` over an I8G32Activation).

#include "ninfer/ops/i8g32_activation.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Decode-band launches (T <= 8 kS8A8DecodeMaxTokenTiles) hold every token in one CTA of one
// 16-row tile with K split over up to kS8A8DecodeMaxKSplit warps; wider launches use the
// activation-staged route with token tiles of up to 8 kS8A8StagedMaxTokenTiles columns and a
// per-problem (row warps, K split) pair from kS8A8StagedConfigs.
inline constexpr int kS8A8DecodeMaxTokenTiles = 2;
inline constexpr int kS8A8DecodeMaxKSplit     = 10;
inline constexpr int kS8A8StagedMaxTokenTiles = 9;

// The staged route's instantiated (row warps, K split) pairs.
struct S8A8StagedConfig {
    std::int32_t row_warps;
    std::int32_t k_split;
};

inline constexpr S8A8StagedConfig kS8A8StagedConfigs[] = {{8, 1}, {4, 2}};

enum class S8A8Route : std::uint8_t {
    DecodeBand,
    Staged,
};

// One registered weight problem: `groups` activation slices of K rows each feed N / groups output
// rows apiece (groups == 1 for an ordinary projection).
struct S8A8Problem {
    QType qtype;
    std::int32_t n;
    std::int32_t k;
    std::int32_t groups;
};

inline constexpr S8A8Problem kQ5kGroupedOutput{QType::GGML_Q5_K, 8192, 4096, 8};
inline constexpr int kQ5kGroupedKSplit = 2;
inline constexpr int kQ5kFusedColumns  = 8;
inline constexpr S8A8Problem kQ5kSwiGluProjection{QType::GGML_Q5_K, 2304, 5120, 1};
inline constexpr int kQ5kSwiGluFusedColumns = 16;

// The launch configuration of one call: the route, `token_tiles` 8-token MMA tiles per CTA,
// `row_warps` 16-row tiles per CTA (1 in the decode band) and `k_split` warps per row tile along K.
struct S8A8Launch {
    S8A8Route route;
    std::int32_t token_tiles;
    std::int32_t row_warps;
    std::int32_t k_split;
};

// Throws std::invalid_argument when the problem is not registered or tokens <= 0.
[[nodiscard]] S8A8Launch select_s8_a8_launch(const S8A8Problem& problem, std::int32_t tokens);

// Validates the registered input activation and weight and returns their call width.
[[nodiscard]] std::int32_t validate_s8_a8_inputs(const S8A8Problem& problem, const Weight& weight,
                                                 const I8G32Activation& x, const char* op);

// Validates one call of a registered problem: the weight descriptor (GGML_Q5_K Contiguous, or
// W8G32_F16S RowSplit with FP16 scales, [N, K] with 16-byte-aligned planes), the activation
// [groups K, T] and the contiguous, non-null, 16-byte-aligned FP32 or BF16 output [N, T]. Throws
// std::invalid_argument naming `op`.
void validate_s8_a8_call(const S8A8Problem& problem, const Weight& weight, const I8G32Activation& x,
                         const Tensor& out, const char* op);

// Validates a `linear_pair` call: each projection as validate_s8_a8_call, plus one weight format
// and K for both, one output dtype, disjoint outputs and one decode-band configuration (the
// pair's single launch shares the K split). Throws std::invalid_argument naming `op`.
void validate_s8_a8_pair(const S8A8Problem& first, const Weight& first_weight,
                         const Tensor& first_out, const S8A8Problem& second,
                         const Weight& second_weight, const Tensor& second_out,
                         const I8G32Activation& x, const char* op);

// Enqueues y = W x for a validated call.
void s8_a8_linear_launch(const S8A8Problem& problem, const Weight& weight, const I8G32Activation& x,
                         Tensor& out, cudaStream_t stream);

// Enqueues the compact grouped Q5_K projection directly into a validated I8G32 output.
void s8_a8_grouped_quantized_launch(const Weight& weight, const I8G32Activation& x,
                                    I8G32Activation& out, cudaStream_t stream);

// Enqueues the compact Q5_K gate and up projections, their SwiGLU and I8G32 output.
void s8_a8_clamped_swiglu_launch(const Weight& gate, const Weight& up, const I8G32Activation& x,
                                 I8G32Activation& out, cudaStream_t stream);

// Enqueues both projections of a validated pair.
void s8_a8_linear_pair_launch(const S8A8Problem& first, const Weight& first_weight,
                              Tensor& first_out, const S8A8Problem& second,
                              const Weight& second_weight, Tensor& second_out,
                              const I8G32Activation& x, cudaStream_t stream);

} // namespace ninfer::ops::detail
