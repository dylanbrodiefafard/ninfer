#pragma once

#include "ninfer/ops/hyper_connection.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// K splits of the down/write projection: split s reduces the H inputs of residual stream s, so one
// split's partial dot products share one inverse RMS.
inline constexpr std::int32_t kHyperConnectionKSplits = kHyperConnectionStreams;

// Down rows (rank) followed by the four write rows: 324 for Flash-Next, 260 for Qwen4.
[[nodiscard]] constexpr std::int32_t
hyper_connection_projected_rows(HyperConnectionGeometry geometry) noexcept {
    return geometry.rank + kHyperConnectionStreams;
}

// Tokens one CTA carries through a SIMT projection: every weight byte a CTA loads serves this many
// tokens.
inline constexpr std::int32_t kHyperConnectionTokenTile = 8;
// Launches of at least kHyperConnectionMmaMinTokens tokens run the prefill Tensor Core route, in
// chunks of up to kHyperConnectionMmaChunkTokens from the read wrapper; shorter reads run in one
// launch of the small-T Tensor Core kernels (T >= 2; the down/write projection from T = 3) or, at
// T = 1 and the down/write projection at T = 2, of the SIMT kernels. The threshold is the measured
// crossover of the small-T and prefill routes in the public-Op bench (16-read chains, cold
// weights): at T = 256 the small-T read takes 72 us against 88 us for Qwen4 and 99 against 110 us
// for Flash-Next, the two are level from about 320 (Qwen4), and the small-T read of Flash-Next
// loses from 352.
inline constexpr std::int32_t kHyperConnectionMmaMinTokens   = 288;
inline constexpr std::int32_t kHyperConnectionMmaChunkTokens = 2048;
// Small-T reads from this crossover on finish gate inputs once per token.
inline constexpr std::int32_t kHyperConnectionFinishMinTokens = 9;
inline constexpr std::int32_t kHyperConnectionSmallMaxTokens  = kHyperConnectionMmaMinTokens - 1;

// One FP8_E4M3FN_ROW_BF16S matrix [rows, cols]: row-major E4M3FN codes and one BF16 multiplier per
// row. Both planes are 16-byte aligned device addresses.
struct HyperConnectionFp8Planes {
    const std::uint8_t* codes;
    const std::uint16_t* scales;
};

// Workspace for separately finished Tensor Core gate inputs, outermost dimension first:
// u_hi and u_lo are BF16 [tokens][rank] (the gate input u = u_hi + u_lo to about 2^-17 relative)
// and inverse_rms is FP32 [tokens][4].
struct HyperConnectionMmaWorkspace {
    std::uint16_t* u_hi;
    std::uint16_t* u_lo;
    float* inverse_rms;
};

// The launchers trust the wrapper's validation (registered geometry, shapes, formats, alignment,
// disjointness) and dispatch to the geometry's compile-time instantiation. Pointers are 16-byte
// aligned device addresses. Every launch takes 1 <= tokens <= 65535; the read wrapper passes chunks
// of at most kHyperConnectionMmaChunkTokens tokens.

void hyper_connection_broadcast_launch(HyperConnectionGeometry geometry,
                                       const std::uint16_t* embedding, std::uint16_t* residual,
                                       std::int32_t tokens, cudaStream_t stream);

// Workspace, outermost dimension first: partials is FP32
// [kHyperConnectionKSplits][tokens][hyper_connection_projected_rows(geometry)] and square_sums is
// FP32 [kHyperConnectionKSplits][tokens] on every route. Prefill Tensor Core reads and small-T
// reads from kHyperConnectionFinishMinTokens through kHyperConnectionSmallMaxTokens also use mma.
// write_weight and write_scale are null for a read without write.
void hyper_connection_read_launch(HyperConnectionGeometry geometry, const std::uint16_t* residual,
                                  const std::uint16_t* norm_weight, HyperConnectionFp8Planes down,
                                  HyperConnectionFp8Planes up, const std::uint16_t* write_weight,
                                  std::uint16_t* x, float* write_scale, float* partials,
                                  float* square_sums, HyperConnectionMmaWorkspace mma,
                                  std::int32_t tokens, cudaStream_t stream);

void hyper_connection_inject_launch(HyperConnectionGeometry geometry, const std::uint16_t* residual,
                                    const std::uint16_t* block_output, const float* write_scale,
                                    std::uint16_t* residual_out, std::int32_t tokens,
                                    cudaStream_t stream);

// Flash-Next geometry only (the expert helper's join).
void hyper_connection_inject_joined_launch(const std::uint16_t* residual, const float* local,
                                           const std::int32_t* compact_map,
                                           const std::uint16_t* remote, const float* write_scale,
                                           std::uint16_t* residual_out, std::int32_t tokens,
                                           std::int32_t remote_columns, cudaStream_t stream);

} // namespace ninfer::ops::detail
