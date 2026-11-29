#pragma once

// ninfer::ops - the activation-staged route of the I8G32 integer-code projection, for T above
// the decode band (s8_a8_linear.cuh documents the arithmetic, the lane K permutation and the
// weight codecs, which this route shares).
//
// Mapping. A CTA has RowWarps x KSplit warps and covers RowWarps 16-row tiles (warp (rw, kw) owns
// tile blockIdx.x * RowWarps + rw) for the TT = 8 NTiles tokens starting at blockIdx.y * TT. The
// K loop runs in steps of KSplit super-blocks: in step s, warp kw takes super-block s KSplit + kw,
// so the KSplit warps of a row tile split K by interleaved super-blocks and the CTA's warps share
// one staged copy of the step's activations.
//
// Staging. Every thread issues cp.async copies of the step's activation slice into a two-stage
// shared-memory ring: codes[stage][KSplit * 8 groups][TT tokens][32 bytes] (16-byte copies) and
// params[stage][KSplit * 8][TT][2 floats] (8-byte copies), with tokens past T zero-filled. The
// group-major activation keeps one group's TT columns contiguous, so a warp's B operand (eight
// tokens of one group) is one 256-byte conflict-free shared-memory row and a lane's two tokens'
// (scale, scaled_sum) pairs are one 16-byte load. The loads of step s + 1 are issued before step
// s computes; cp.async.wait_group 1 plus __syncthreads() publish step s, and a trailing
// __syncthreads() retires its stage before it is refilled. Weights bypass shared memory: each
// lane prefetches its rows' next super-block into registers, as in the decode band.
//
// Reduction. With KSplit == 1 lanes store directly. Otherwise, after the loop, the staging ring is
// reused as partial[kw][rw][16][TT] FP32 and summed in ascending kw, so an output's summation
// order depends only on (KSplit, K) and not on T or the token tile.
//
// Requirements (validated by the host plan): K / 256 a multiple of KSplit, N and group_rows
// multiples of 16 RowWarps (so a CTA's rows share one activation slice), codes 32-byte and group
// parameters 8-byte aligned, and every weight row 16-byte aligned.

#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/s8/s8_a8_linear.cuh"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

template <int NTiles, int KSplit>
struct S8A8StagedGeometry {
    static constexpr int kTileTokens     = 8 * NTiles;
    static constexpr int kGroups         = KSplit * kS8A8SubTile;
    static constexpr int kCodeStageBytes = kGroups * kTileTokens * kS8A8SubK;
    static constexpr int kParamStageBytes =
        kGroups * kTileTokens * 2 * static_cast<int>(sizeof(float));
    static constexpr int kStageBytes        = kCodeStageBytes + kParamStageBytes;
    static constexpr std::size_t kSmemBytes = 2 * static_cast<std::size_t>(kStageBytes);
};

template <class Weights, int NTiles, int RowWarps, int KSplit, class Out>
__global__ void __launch_bounds__(32 * RowWarps * KSplit)
    s8_a8_staged_kernel(const S8A8LinearArgs a) {
    using Geometry            = S8A8StagedGeometry<NTiles, KSplit>;
    constexpr int kTileTokens = Geometry::kTileTokens;
    constexpr int kThreads    = 32 * RowWarps * KSplit;
    extern __shared__ __align__(16) std::uint8_t staging[];

    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int kw     = warp % KSplit;
    const int rw     = warp / KSplit;
    const int steps  = a.k / kS8A8SuperK / KSplit;
    const int row0   = (static_cast<int>(blockIdx.x) * RowWarps + rw) * 16;
    const int token0 = static_cast<int>(blockIdx.y) * kTileTokens;
    const int active = min(kTileTokens, a.tokens - token0);
    // The first 32-K activation group of the CTA's slice, shared by all its row tiles.
    const int group0 =
        (static_cast<int>(blockIdx.x) * RowWarps * 16 / a.group_rows) * (a.k / kS8A8SubK);

    const auto stage_codes = [&](int stage) {
        return staging + static_cast<std::size_t>(stage) * Geometry::kStageBytes;
    };
    const auto stage_params = [&](int stage) {
        return reinterpret_cast<float*>(stage_codes(stage) + Geometry::kCodeStageBytes);
    };
    const auto issue_stage = [&](int step, int stage) {
        const std::int64_t first_group =
            group0 + static_cast<std::int64_t>(step) * Geometry::kGroups;
        std::uint8_t* codes = stage_codes(stage);
        for (int c = static_cast<int>(threadIdx.x); c < Geometry::kGroups * kTileTokens * 2;
             c += kThreads) {
            const int group = c / (kTileTokens * 2);
            const int token = (c / 2) % kTileTokens;
            const int half  = c % 2;
            const bool live = token < active;
            const std::int8_t* source =
                a.x + (first_group + group) * a.x_group_stride +
                static_cast<std::int64_t>(live ? token0 + token : token0) * kS8A8SubK + 16 * half;
            cp_async_zfill<16>(codes + (group * kTileTokens + token) * kS8A8SubK + 16 * half,
                               source, live ? 16 : 0);
        }
        float* params = stage_params(stage);
        for (int c = static_cast<int>(threadIdx.x); c < Geometry::kGroups * kTileTokens;
             c += kThreads) {
            const int group     = c / kTileTokens;
            const int token     = c % kTileTokens;
            const bool live     = token < active;
            const float* source = a.x_params + (first_group + group) * a.p_group_stride +
                                  2 * static_cast<std::int64_t>(live ? token0 + token : token0);
            cp_async_zfill<8>(params + 2 * c, source, live ? 8 : 0);
        }
    };

    float acc[NTiles][2][2] = {};
    typename Weights::Lane cur[2];
    cur[0] = Weights::template load<false>(a, row0 + g, kw, t);
    cur[1] = Weights::template load<false>(a, row0 + g + 8, kw, t);
    issue_stage(0, 0);
    cp_commit();
    for (int step = 0; step < steps; ++step) {
        const int stage = step & 1;
        if (step + 1 < steps) { issue_stage(step + 1, stage ^ 1); }
        cp_commit();
        typename Weights::Lane next[2] = {cur[0], cur[1]};
        if (step + 1 < steps) {
            const int kb = (step + 1) * KSplit + kw;
            next[0]      = Weights::template load<false>(a, row0 + g, kb, t);
            next[1]      = Weights::template load<false>(a, row0 + g + 8, kb, t);
        }
        cp_wait<1>();
        __syncthreads();

        const std::uint8_t* codes = stage_codes(stage);
        const float* params       = stage_params(stage);
#pragma unroll
        for (int j = 0; j < kS8A8SubTile; ++j) {
            const int group = kw * kS8A8SubTile + j;
            std::uint32_t w0[2];
            std::uint32_t w1[2];
            cur[0].decode(j, w0);
            cur[1].decode(j, w1);
            float dsc[2];
            float dm[2];
            cur[0].scales(j, dsc[0], dm[0]);
            cur[1].scales(j, dsc[1], dm[1]);
#pragma unroll
            for (int nt = 0; nt < NTiles; ++nt) {
                const uint2 b = *reinterpret_cast<const uint2*>(
                    codes + (group * kTileTokens + 8 * nt + g) * kS8A8SubK + 8 * t);
                int c[4] = {0, 0, 0, 0};
                mma_s8(c[0], c[1], c[2], c[3], w0[0], w1[0], w0[1], w1[1], b.x, b.y);
                // Tokens 8 nt + 2 t and + 1: (scale, scaled_sum) of each.
                const float4 p = *reinterpret_cast<const float4*>(
                    params + 2 * (group * kTileTokens + 8 * nt + 2 * t));
                const float scale[2] = {p.x, p.z};
                const float sum[2]   = {p.y, p.w};
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        acc[nt][r][jj] = fmaf(static_cast<float>(c[2 * r + jj]), dsc[r] * scale[jj],
                                              acc[nt][r][jj]);
                        if constexpr (Weights::kHasMin) {
                            acc[nt][r][jj] = fmaf(-dm[r], sum[jj], acc[nt][r][jj]);
                        }
                    }
                }
            }
        }
        cur[0] = next[0];
        cur[1] = next[1];
        __syncthreads();
    }

    if constexpr (KSplit == 1) {
#pragma unroll
        for (int nt = 0; nt < NTiles; ++nt) {
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int token = 8 * nt + 2 * t + jj;
                if (token >= active) { continue; }
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    s8_a8_store<Out>(
                        a.out, static_cast<std::int64_t>(token0 + token) * a.n + row0 + g + 8 * r,
                        acc[nt][r][jj]);
                }
            }
        }
    } else {
        // The loop's trailing __syncthreads() retired the ring, so it holds the partials.
        auto* partial = reinterpret_cast<float*>(staging);
        float* mine   = partial + (kw * RowWarps + rw) * 16 * kTileTokens;
#pragma unroll
        for (int nt = 0; nt < NTiles; ++nt) {
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    mine[(g + 8 * r) * kTileTokens + 8 * nt + 2 * t + jj] = acc[nt][r][jj];
                }
            }
        }
        __syncthreads();
        const int cta_row0 = static_cast<int>(blockIdx.x) * RowWarps * 16;
        for (int i = static_cast<int>(threadIdx.x); i < RowWarps * 16 * active; i += kThreads) {
            const int row   = i % (RowWarps * 16);
            const int token = i / (RowWarps * 16);
            float sum       = 0.0F;
#pragma unroll
            for (int s = 0; s < KSplit; ++s) {
                sum += partial[((s * RowWarps + row / 16) * 16 + row % 16) * kTileTokens + token];
            }
            s8_a8_store<Out>(a.out,
                             static_cast<std::int64_t>(token0 + token) * a.n + cta_row0 + row, sum);
        }
    }
}

} // namespace ninfer::ops::detail
