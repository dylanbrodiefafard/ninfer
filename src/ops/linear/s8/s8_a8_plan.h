#pragma once

// ninfer::ops::detail - registered problems, validation and launch selection of the I8G32 (A8)
// integer-code projections (`linear` and `grouped_linear` over an I8G32Activation).

#include "ninfer/ops/i8g32_activation.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Decode-band launches hold every token in one CTA of one 16-row tile with K split over up to
// kS8A8DecodeMaxKSplit warps; each further 8-token tile adds one MMA, one activation fragment load
// and two group-parameter loads per sub-block to every warp over the same weight pass. A problem's
// band ends at its registered tile count of kS8A8DecodeMinTokenTiles (T <= 16) or
// kS8A8DecodeMaxTokenTiles (T <= 24, one decode round of up to twenty requests). Wider launches
// use the activation-staged route with token tiles of up to 8 kS8A8StagedMaxTokenTiles columns
// and a per-problem (row warps, K split) pair from kS8A8StagedConfigs.
//
// The third tile pays only where the staged route cannot stream the weight: its CTA count is
// N / (16 row warps) per token tile, 8 to 36 CTAs for attn_q_a, attn_kv and the shared expert's
// gate and up. Elsewhere the staged route is faster at T = 17..24: it reads each activation
// slice once per 64 or 128 rows rather than once per 16-row tile, and the three-tile decode loop
// keeps fewer activation loads in flight per warp than the two-tile loop at the same register
// allocation (RTX 5090 Op A/B, plans/deepseek-v4.1-flash.md S19).
inline constexpr int kS8A8DecodeMinTokenTiles = 2;
inline constexpr int kS8A8DecodeMaxTokenTiles = 3;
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
// pair's single launch shares the K split and the band's width). Throws std::invalid_argument
// naming `op`.
void validate_s8_a8_pair(const S8A8Problem& first, const Weight& first_weight,
                         const Tensor& first_out, const S8A8Problem& second,
                         const Weight& second_weight, const Tensor& second_out,
                         const I8G32Activation& x, const char* op);

// Enqueues y = W x for a validated call.
void s8_a8_linear_launch(const S8A8Problem& problem, const Weight& weight, const I8G32Activation& x,
                         Tensor& out, cudaStream_t stream, I8G32WeightPrologue prologue);

// Enqueues the compact grouped Q5_K projection directly into a validated I8G32 output.
void s8_a8_grouped_quantized_launch(const Weight& weight, const I8G32Activation& x,
                                    I8G32Activation& out, cudaStream_t stream);

// Enqueues both projections of a validated pair.
void s8_a8_linear_pair_launch(const S8A8Problem& first, const Weight& first_weight,
                              Tensor& first_out, const S8A8Problem& second,
                              const Weight& second_weight, Tensor& second_out,
                              const I8G32Activation& x, cudaStream_t stream,
                              I8G32WeightPrologue prologue);

} // namespace ninfer::ops::detail
