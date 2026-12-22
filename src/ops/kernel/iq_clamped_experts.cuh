#pragma once

// ninfer::ops::detail - kernels of iq_clamped_experts (include/ninfer/ops/iq_clamped_experts.h):
// the gate|up projection with the clamped SwiGLU and its I8G32 quantization, and the down
// projection with the route weight, over the jobs of the shared grouping
// (ops/kernel/moe_grouping.cuh). The lane decode and the MMA token mapping are in
// ops/kernel/iq_expert_mma.cuh.
//
// Arithmetic (both routes). Per 32-K sub-block of 16 rows and 8 columns m16n8k32 s8 MMAs form the
// exact int32 sums of weight codes times activation codes. A per-16-scale codec needs each 16-K
// half's sum separately (iq_mma::MmaMode): a decode job of at most four columns gets both from
// one MMA whose B columns carry the halves apart, a decode job of five to eight columns and every
// wide job from two MMAs, each restricted to one half. For the GGUF codecs the sum times its
// integer level 2 s + 1 (per-16 codecs: each half's sum times its own level, the two added in
// int32 except in the TMax = 4 decode kernels, which add the halves' FP32 accumulators after the
// K loop) is an integer of magnitude below 32 * 43 * 127 * 31 < 2^24, so its FP32 conversion is
// exact; the decode route multiplies it by the FP32 product of the row's d / 8 and the column's
// activation group scale and accumulates in FP32 in ascending K; the wide route accumulates it
// times the activation group scale over the super-block's eight sub-blocks, then adds that sum
// times d / 8. Both per-16 decode mappings of a TMax = 8 kernel form the same int32 values and FP32
// chain, so a column's result does not depend on which one its job took.
// MXB3_BOOK64 takes the same arithmetic with the level 8 >> o (below 32 * 96 * 127 * 8 < 2^22) and
// the row factor 2^(B - 134) in place of d / 8, and VQ4B6_BOOK32 with the level 5 + g (at most
// 32 * 128 * 128 * 8 = 2^22) and the row factor vq4_row_scale(B).
// For MXFP4 the sum (below 32 * 12 * 127 < 2^16, exact in FP32) is multiplied by the FP32 product
// of its sub-block scale 2^(s - 128) and the activation group scale; the decode route accumulates
// these in FP32 in ascending K, the wide route sums a super-block's eight sub-blocks first and adds
// that sum (its d / 8 factor is 1). A row's sum over K is reduced across the warps that split K in
// ascending warp order, so a column's result does not depend on the other columns of its job.
//
// Routing. The gate|up kernels are instantiated for one routing geometry G (MoeGroupingGeometry:
// the target's 320-row capacity x 6 routes or DSpark's 64 x 3), whose slot count maps an assignment
// a = G::kSlots t + j (route j of token t) to its token; the down kernels address assignments
// only through the sorted list and are geometry-free.
//
// Intermediate. The gate|up epilogue forms h = SiLU(min(g, 10)) * clamp(u, -10, 10) of 32
// intermediate rows of one column and quantizes them as one I8G32 group (i8g32_quantize_quad):
// h_codes [32, A, 72] and h_params [2, A, 72], column = sorted position of the assignment. The
// down projection reads that activation with the same arithmetic and stores w times its FP32 sum
// as the assignment's contribution row (FP32, or BF16 rounded once).
//
// Decode route (jobs of at most TMax <= 8 columns). Weights stream from global memory straight
// into registers, one super-block of register prefetch ahead (the first chunk is requested before
// the grid-staging barrier); a super-block's activation codes and scales are read from global
// memory before its decode (an expert's columns are a few KB, L1-resident). Register budgets keep
// three CTAs of 256 threads per SM, for the memory parallelism the T = 1 rate needs: six records'
// 432 gate|up and 480 down CTAs are then all resident at once on 170 SMs, so no CTA starts its
// table staging and first weight load only after another has finished.
//   gate|up: grid (72, jobs), 256 threads: 4 tiles (32 intermediate rows) x K split 2 (ten
//            super-blocks per warp); warp w takes tile w % 4 over super-blocks of half w / 4.
//   down:    grid (80, jobs), 256 threads: 4 tiles (64 output rows) x K split 2 (four or five
//            super-blocks per warp); for the large_chunk codecs 384 threads, K split 3 (three).
// A lane reads 80 bytes of an MXFP4 chunk and 66 of an MXB3_BOOK64 chunk against 28 to 37 for the
// IQ codecs and 42 for VQ4B6_BOOK32, so a prefetched pair takes 34 to 40 registers: these two keep
// two gate|up and one down CTA per SM (large_chunk). MXB3_BOOK64 then has 34 KB gate|up and 25 KB
// down in flight per SM, against at most 28 KB in each for the IQ codecs. Partials go through
// shared memory partial[ks][tile][16 rows][8 columns].
//
// Wide route (jobs of at most 64 columns). A CTA of 16 warps covers 16 tiles; warp w owns tile w
// over the whole K, for the job's columns rounded up to a power-of-two count of eight-column
// blocks (with_blocks). Per super-block the CTA stages the
// job's activations into a two-stage cp.async ring, codes[stage][8 sub-blocks][64 slots][32 B]
// and params[stage][8][64][2 floats] (empty slots zero-filled), so a warp's B operand (eight
// columns of one group) is one conflict-free 256-byte shared row and a lane's two columns' scales
// one 16-byte load. Weights bypass shared memory with one super-block of register prefetch and
// plain cached loads (concurrent jobs of one expert share its record through the L2).
//
// Launch order. The grouping kernel is an ordinary launch; gate|up, down and merge are
// programmatic dependents of their predecessors. Gate|up stages its grid before waiting for the
// grouping, and every gate|up CTA (including those past the job count) triggers its dependents
// only after that wait, so the down grid launches only after the grouping grid has completed. Down
// relies on that completion, not on its own wait, to read the job table and its first weight
// chunk early; it waits before reading h.
//   gate|up: grid (18, jobs): 16 tiles = 128 intermediate rows = four I8G32 groups.
//   down:    grid (20, jobs): 16 tiles = 256 output rows.

#include "core/pdl.cuh"
#include "ops/common/i8g32_quantize.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/kernel/iq_expert_mma.cuh"
#include "ops/kernel/moe_jobs.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

struct IqKernelParams {
    const std::uint64_t* records; // [E] record addresses (E = G::kExperts)
    std::int64_t down_offset;     // bytes of the gate|up plane (the down plane's record offset)
    const MoeJob* jobs;
    const MoeJobSchedule* schedule;
    const std::int32_t* sorted;
    const std::int8_t* x_codes;        // I8G32 [32, T, 160]
    const float* x_params;             // I8G32 [2, T, 160]
    std::int64_t x_code_stride;        // bytes between groups
    std::int64_t x_param_stride;       // floats between groups
    std::int8_t* h_codes;              // I8G32 [32, A, 72]
    float* h_params;                   // I8G32 [2, A, 72]
    std::int64_t h_code_stride;        // bytes between groups: 32 A
    std::int64_t h_param_stride;       // floats between groups: 2 A
    const float* route_weights;        // [K T] (K = G::kSlots), index = assignment id
    float* contributions;              // FP32 [A][5120], or null
    std::uint16_t* contributions_bf16; // BF16 [A][5120], or null
    const std::int32_t* bucket_count;  // mixed only, this projection bucket's job count
    const std::int32_t* bucket_base;   // mixed only, its offset in the compact job list
    const std::int32_t* row_codecs;    // mixed only, per-row codec pair
};

namespace iq_kernel {

using iq_mma::MmaMode;

inline constexpr int kHidden       = kIqExpertHidden;
inline constexpr int kInter        = kIqExpertIntermediate;
inline constexpr int kHiddenGroups = kHidden / 32;
inline constexpr unsigned kFull    = 0xFFFFFFFFU;

// Decode route geometry.
inline constexpr int kDecodeTiles         = 4;
inline constexpr int kDecodeGateUpSplit   = 2;
inline constexpr int kDecodeGateUpThreads = 32 * kDecodeTiles * kDecodeGateUpSplit;
inline constexpr int kDecodeGateUpGroups  = kIqGateUpTiles / kDecodeTiles; // 72
inline constexpr int kDecodeDownGroups    = kIqDownTiles / kDecodeTiles;   // 80

// Wide route geometry.
inline constexpr int kWideWarps        = 16;
inline constexpr int kWideThreads      = 32 * kWideWarps;
inline constexpr int kWideTilesWarp    = 1;
inline constexpr int kWideTiles        = kWideWarps * kWideTilesWarp; // 16
inline constexpr int kWideColumns      = 64;
inline constexpr int kWideBlocks       = kWideColumns / 8;
inline constexpr int kWideGateUpGroups = kIqGateUpTiles / kWideTiles; // 18
inline constexpr int kWideDownGroups   = kIqDownTiles / kWideTiles;   // 20
inline constexpr int kWideCodeStage    = iq_mma::kSubBlocks * kWideColumns * 32;
inline constexpr int kWideParamStage   = iq_mma::kSubBlocks * kWideColumns * 2 * 4;
inline constexpr int kWideStageBytes   = kWideCodeStage + kWideParamStage;
// gate|up epilogue: gate and up of 128 intermediate rows x 64 columns, rows padded to 68 floats so
// a lane's stores (rows g, columns 2 t + j) fall in distinct banks.
inline constexpr int kWideEpilogueStride = kWideColumns + 4;
inline constexpr int kWideGateUpRows     = 8 * kWideTiles; // intermediate rows of one CTA
inline constexpr int kWideEpilogueBytes  = 2 * kWideGateUpRows * kWideEpilogueStride * 4;
inline constexpr int kWideRingBytes =
    (2 * kWideStageBytes > kWideEpilogueBytes) ? 2 * kWideStageBytes : kWideEpilogueBytes;

template <class Codec>
__host__ __device__ constexpr int grid_bytes() {
    return Codec::kGridWords * static_cast<int>(sizeof(typename Codec::GridWord));
}

// Whether a codec's chunk takes so many registers per lane that its decode kernels spill the
// prefetched pair at the register budget of the smaller codecs.
template <class Codec>
__host__ __device__ constexpr bool large_chunk() {
    return sizeof(typename Codec::Raw) > 64;
}

// Decode-route CTAs per SM the launch bounds promise: register budgets for the memory parallelism
// the T = 1 rate needs.
template <class Codec>
__host__ __device__ constexpr int decode_gate_up_blocks() {
    return large_chunk<Codec>() ? 2 : 3;
}

template <class Codec>
__host__ __device__ constexpr int decode_down_blocks() {
    return large_chunk<Codec>() ? 1 : 3;
}

// Warps that split a down tile's K range in the decode route.
template <class Codec>
__host__ __device__ constexpr int decode_down_split() {
    return large_chunk<Codec>() ? 3 : 2;
}

template <class Codec>
__host__ __device__ constexpr int decode_down_threads() {
    return 32 * kDecodeTiles * decode_down_split<Codec>();
}

template <class Codec>
__host__ __device__ constexpr std::size_t wide_shared_bytes() {
    return static_cast<std::size_t>(grid_bytes<Codec>()) + kWideRingBytes;
}

__device__ __forceinline__ const std::uint8_t* record_of(const IqKernelParams& p, int expert) {
    // The record table holds addresses as integers by contract.
    return reinterpret_cast<const std::uint8_t*>( // NOLINT(performance-no-int-to-ptr)
        static_cast<std::uintptr_t>(p.records[expert]));
}

// D = A B of one m16n8k32 s8 step from a zero accumulator (the zero C operand is one register the
// four inputs share, so no per-step initialization is issued). A pure function of its operands,
// so the compiler may schedule it freely.
__device__ __forceinline__ void mma(int (&c)[4], const std::uint32_t (&w)[2][2], std::uint32_t b0,
                                    std::uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(w[0][0]), "r"(w[1][0]), "r"(w[0][1]), "r"(w[1][1]), "r"(b0), "r"(b1), "r"(0));
}

// --- Decode route ---------------------------------------------------------------------------

// Steps `next` by `stride` elements. The empty asm makes the result opaque: in a loop whose trip
// count is not constant the compiler otherwise replaces the steps by precomputed multiples of the
// stride, which exceed the register budget and spill.
template <class T>
__device__ __forceinline__ void advance_stream(const T*& next, std::int64_t stride) {
    next += stride;
    asm("" : "+l"(next));
}

// One warp's share of a 16-row tile: `kb_count` chunks from `chunks` (super-blocks kb_first..),
// against an I8G32 activation whose column n of the job is cols[n]. `first` is the lane's part
// of the first chunk, loaded by the caller before its grid-staging barrier so that the record's
// first DRAM read overlaps it. Per super-block the lane loads its eight B operands and its
// columns' scales before decoding, so their latency is exposed once per super-block rather than
// per sub-block. Returns acc[r][j] = partial dot of row g + 8 r with job column
// mma_d_token(Mode, t, j) for j < mma_lane_tokens(Mode) (SplitHalves: valid in lanes t < 2 after
// the exchange).
template <class Codec, MmaMode Mode>
__device__ __forceinline__ void
decode_warp_tile(const std::uint8_t* chunks, int kb_first, int kb_count, const std::int8_t* x_codes,
                 std::int64_t code_stride, const float* x_params, std::int64_t param_stride,
                 const int* cols, int tokens, const typename Codec::GridWord* grid, int lane,
                 const typename Codec::Raw& first, float (&acc)[2][2]) {
    constexpr int kLaneTokens = iq_mma::mma_lane_tokens(Mode);
    const int g               = lane >> 2;
    const int t               = lane & 3;
    const bool b_active[2]    = {iq_mma::mma_b_token(Mode, g, t, 0, tokens) >= 0,
                                 iq_mma::mma_b_token(Mode, g, t, 1, tokens) >= 0};
    const bool b_load         = b_active[0] || b_active[1];
    const int b_token         = Mode == MmaMode::SplitHalves      ? (g & 3)
                                : Mode == MmaMode::AdjacentHalves ? (g >> 1)
                                                                  : g;
    const int b_col           = cols[b_load ? b_token : 0];
    // The lane's B operand and scales of the next group to load. They advance by one stride per
    // group: addresses formed from the group index keep more values live than the register budget
    // of the launch bounds holds, and the compiler then spills inside the super-block loop.
    const std::int64_t first_group = static_cast<std::int64_t>(kb_first) * iq_mma::kSubBlocks;
    const std::int8_t* next_act =
        x_codes + first_group * code_stride + 32 * static_cast<std::int64_t>(b_col) + 8 * t;
    bool d_active[kLaneTokens];
    const float* next_scale[kLaneTokens];
#pragma unroll
    for (int j = 0; j < kLaneTokens; ++j) {
        const int token = iq_mma::mma_d_token(Mode, t, j);
        d_active[j]     = token < tokens;
        next_scale[j]   = x_params + first_group * param_stride +
                          2 * static_cast<std::int64_t>(d_active[j] ? cols[token] : 0);
    }
    acc[0][0] = acc[0][1] = acc[1][0] = acc[1][1] = 0.0F;

    typename Codec::Raw cur = first;
    for (int q = 0; q < kb_count; ++q) {
        typename Codec::Raw next = cur;
        if (q + 1 < kb_count) {
            next = Codec::template load<true>(chunks + (q + 1) * Codec::kChunkBytes, lane);
        }
        const typename Codec::QuadScales quad = iq_mma::iq_quad_scales<Codec>(cur, lane);
        float d8[2]                           = {1.0F, 1.0F};
        if constexpr (!Codec::kSubBlockScales) {
            d8[0] = Codec::d8(cur, 0);
            d8[1] = Codec::d8(cur, 1);
        }
        uint2 acts[iq_mma::kSubBlocks];
        float scales[iq_mma::kSubBlocks][kLaneTokens];
#pragma unroll
        for (int ib = 0; ib < iq_mma::kSubBlocks; ++ib) {
            acts[ib] = make_uint2(0, 0);
            if (b_load) { acts[ib] = __ldg(reinterpret_cast<const uint2*>(next_act)); }
            advance_stream(next_act, code_stride);
#pragma unroll
            for (int j = 0; j < kLaneTokens; ++j) {
                scales[ib][j] = d_active[j] ? __ldg(next_scale[j]) : 0.0F;
                advance_stream(next_scale[j], param_stride);
            }
        }
#pragma unroll
        for (int ib = 0; ib < iq_mma::kSubBlocks; ++ib) {
            std::uint32_t w[2][2];
            Codec::decode(cur, ib, grid, w);
            const uint2 act = acts[ib];
            int v[2][kLaneTokens];
            if constexpr (Mode == MmaMode::MaskedHalves) {
                int c0[4];
                int c1[4];
                mma(c0, w, b_active[0] ? act.x : 0U, b_active[0] ? act.y : 0U);
                mma(c1, w, b_active[1] ? act.x : 0U, b_active[1] ? act.y : 0U);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int l0 = Codec::level(cur, quad, r, ib, 0);
                    const int l1 = Codec::level(cur, quad, r, ib, 1);
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        v[r][j] = c0[2 * r + j] * l0 + c1[2 * r + j] * l1;
                    }
                }
            } else if constexpr (Mode == MmaMode::AdjacentHalves) {
                // D columns 2 t and 2 t + 1 are token t's half-0 and half-1 sums: the same int32
                // combine as MaskedHalves' c0 and c1 of that token.
                int c[4];
                mma(c, w, b_active[0] ? act.x : 0U, b_active[0] ? act.y : 0U);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    v[r][0] = c[2 * r] * Codec::level(cur, quad, r, ib, 0) +
                              c[2 * r + 1] * Codec::level(cur, quad, r, ib, 1);
                }
            } else {
                int c[4];
                mma(c, w, b_active[0] ? act.x : 0U, b_active[0] ? act.y : 0U);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int l = 1;
                    if constexpr (Mode == MmaMode::SplitHalves) {
                        l = Codec::level(cur, quad, r, ib, t >> 1);
                    } else if constexpr (!Codec::kSubBlockScales) {
                        l = Codec::level(cur, quad, r, ib, 0);
                    }
#pragma unroll
                    for (int j = 0; j < 2; ++j) { v[r][j] = c[2 * r + j] * l; }
                }
            }
            float row_scale[2] = {d8[0], d8[1]};
            if constexpr (Codec::kSubBlockScales) {
                row_scale[0] = Codec::sub_scale(cur, 0, ib);
                row_scale[1] = Codec::sub_scale(cur, 1, ib);
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int j = 0; j < kLaneTokens; ++j) {
                    acc[r][j] =
                        fmaf(static_cast<float>(v[r][j]), row_scale[r] * scales[ib][j], acc[r][j]);
                }
            }
        }
        cur = next;
    }
    if constexpr (Mode == MmaMode::SplitHalves) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int j = 0; j < 2; ++j) { acc[r][j] += __shfl_xor_sync(kFull, acc[r][j], 2); }
        }
    }
}

// Stores a warp's partial sums as partial[rho][column] (8 columns per row).
template <MmaMode Mode>
__device__ __forceinline__ void store_partial(float* partial, const float (&acc)[2][2], int lane,
                                              int tokens) {
    const int g = lane >> 2;
    const int t = lane & 3;
    if (Mode == MmaMode::SplitHalves && t >= 2) { return; }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int j = 0; j < iq_mma::mma_lane_tokens(Mode); ++j) {
            const int token = iq_mma::mma_d_token(Mode, t, j);
            if (token < tokens) { partial[(g + 8 * r) * 8 + token] = acc[r][j]; }
        }
    }
}

// Runs body.template operator()<Mode>() with the MMA mode of a job of `count` tokens in a decode
// kernel instantiated for TMax: the kernel's mode, except that a per-16-scale codec's job of at
// most iq_mma::kHalvesMaxTokens tokens in a TMax > 4 kernel takes AdjacentHalves, one MMA per
// sub-block instead of MaskedHalves' two. `count` is uniform over the CTA.
template <class Codec, int TMax, class Body>
__device__ __forceinline__ void with_job_mode(int count, Body&& body) {
    constexpr MmaMode kMode = iq_mma::mma_mode<Codec, TMax>();
    if constexpr (kMode == MmaMode::MaskedHalves) {
        if (count <= iq_mma::kHalvesMaxTokens) {
            body.template operator()<MmaMode::AdjacentHalves>();
            return;
        }
    }
    body.template operator()<kMode>();
}

// Quantizes the eight h values `v` of this lane (rows 8 q .. 8 q + 7 of intermediate group
// `group`, quad lane q) of sorted position `position` and stores them; every lane of the warp
// calls it, lanes without a column pass zeros and store = false.
__device__ __forceinline__ void store_h(const IqKernelParams& p, const float (&v)[8], int q,
                                        std::int64_t group, int position, bool store) {
    const I8G32QuadGroup quantized = i8g32_quantize_quad(v);
    if (!store) { return; }
    *reinterpret_cast<uint2*>(p.h_codes + group * p.h_code_stride +
                              32 * static_cast<std::int64_t>(position) + 8 * q) =
        make_uint2(quantized.codes[0], quantized.codes[1]);
    if (q == 0) {
        *reinterpret_cast<float2*>(p.h_params + group * p.h_param_stride +
                                   2 * static_cast<std::int64_t>(position)) =
            make_float2(quantized.scale, quantized.scaled_sum);
    }
}

__device__ __forceinline__ void store_contribution(const IqKernelParams& p, int assignment, int row,
                                                   float value) {
    const std::int64_t index = static_cast<std::int64_t>(assignment) * kHidden + row;
    if (p.contributions != nullptr) {
        p.contributions[index] = value;
    } else {
        p.contributions_bf16[index] = __bfloat16_as_ushort(__float2bfloat16_rn(value));
    }
}

template <bool Mixed>
__device__ __forceinline__ std::int64_t down_offset(const IqKernelParams& p, int expert) {
    if constexpr (Mixed) { return iq::tag_down_offset(p.row_codecs[expert]); }
    return p.down_offset;
}

// Stage the table of the job's plane, for a codec whose planes hold one.
template <class Codec>
__device__ __forceinline__ void stage_gate_up_grid(const IqKernelParams& p, int expert,
                                                   typename Codec::GridWord* grid) {
    if constexpr (!iq_mma::IqDeviceGrid<Codec>) {
        iq_mma::iq_stage_plane_grid<Codec, kIqGateUpTiles * kIqGateUpKb>(grid,
                                                                         record_of(p, expert));
    }
}

template <class Codec, bool Mixed>
__device__ __forceinline__ void stage_down_grid(const IqKernelParams& p, int expert,
                                                typename Codec::GridWord* grid) {
    if constexpr (!iq_mma::IqDeviceGrid<Codec>) {
        iq_mma::iq_stage_plane_grid<Codec, kIqDownTiles * kIqDownKb>(
            grid, record_of(p, expert) + down_offset<Mixed>(p, expert));
    }
}

template <bool Mixed>
__device__ __forceinline__ int job_count(const IqKernelParams& p) {
    if constexpr (Mixed) { return *p.bucket_count; }
    return p.schedule->job_count[1];
}

template <bool Mixed>
__device__ __forceinline__ MoeJob load_job(const IqKernelParams& p, int job) {
    if constexpr (Mixed) { job += *p.bucket_base; }
    return p.jobs[job];
}

template <class G, class Codec, int TMax, bool Mixed = false>
__global__ void __launch_bounds__(kDecodeGateUpThreads, decode_gate_up_blocks<Codec>())
    iq_gate_up_decode_kernel(const __grid_constant__ IqKernelParams p) {
    const int job_index = static_cast<int>(blockIdx.y);
    __shared__ __align__(16) typename Codec::GridWord grid[iq_mma::iq_grid_array_words<Codec>()];
    __shared__ float partial[kDecodeGateUpSplit][kDecodeTiles][kIqTileRows * 8];
    __shared__ int cols[8];
    // Legacy stages the codec table while grouping finishes. Mixed uses ordered launches
    // and rejects the empty grid tail before touching the table.
    if constexpr (Mixed) {
        if (job_index >= job_count<Mixed>(p)) { return; }
        iq_mma::iq_stage_grid<Codec>(grid);
    } else {
        iq_mma::iq_stage_grid<Codec>(grid);
        pdl::wait_for_dependencies();
        pdl::trigger_dependents();
        if (job_index >= job_count<Mixed>(p)) { return; }
    }
    const MoeJob job = load_job<Mixed>(p, job_index);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int local  = warp % kDecodeTiles;
    const int ks     = warp / kDecodeTiles;
    const int tile   = static_cast<int>(blockIdx.x) * kDecodeTiles + local;
    const int kb0    = ks * kIqGateUpKb / kDecodeGateUpSplit;
    const int kb1    = (ks + 1) * kIqGateUpKb / kDecodeGateUpSplit;
    const std::uint8_t* chunks =
        record_of(p, job.expert) +
        (static_cast<std::int64_t>(tile) * kIqGateUpKb + kb0) * Codec::kChunkBytes;
    const typename Codec::Raw first = Codec::template load<true>(chunks, lane);
    stage_gate_up_grid<Codec>(p, job.expert, grid);
    if (threadIdx.x < static_cast<unsigned>(job.count)) {
        cols[threadIdx.x] = p.sorted[job.begin + static_cast<int>(threadIdx.x)] / G::kSlots;
    }
    __syncthreads();

    with_job_mode<Codec, TMax>(job.count, [&]<MmaMode Mode>() {
        float acc[2][2];
        decode_warp_tile<Codec, Mode>(chunks, kb0, kb1 - kb0, p.x_codes, p.x_code_stride,
                                      p.x_params, p.x_param_stride, cols, job.count, grid, lane,
                                      first, acc);
        store_partial<Mode>(partial[ks][local], acc, lane, job.count);
    });
    __syncthreads();

    // Warp 0, lane 4 n + q: column n, intermediate rows 8 q .. 8 q + 7 of the CTA's group, which
    // are tile q's gate rows 0..7 and up rows 8..15.
    if (warp == 0) {
        const int n = lane >> 2;
        const int q = lane & 3;
        float v[8]  = {};
        if (n < job.count) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float gate = 0.0F;
                float up   = 0.0F;
#pragma unroll
                for (int s = 0; s < kDecodeGateUpSplit; ++s) {
                    gate += partial[s][q][i * 8 + n];
                    up += partial[s][q][(i + 8) * 8 + n];
                }
                v[i] = ops::iq::clamped_swiglu(gate, up);
            }
        }
        store_h(p, v, q, blockIdx.x, job.begin + n, n < job.count);
    }
}

template <class Codec, int TMax, bool Mixed = false>
__global__ void __launch_bounds__(decode_down_threads<Codec>(), decode_down_blocks<Codec>())
    iq_down_decode_kernel(const __grid_constant__ IqKernelParams p) {
    constexpr int kSplit = decode_down_split<Codec>();
    const int job_index  = static_cast<int>(blockIdx.y);
    // In legacy the gate|up kernel launched this grid only after each of its CTAs had waited for
    // the grouping, so the job table and the records are complete; h is not until the wait below.
    if constexpr (!Mixed) { pdl::trigger_dependents(); }
    if (job_index >= job_count<Mixed>(p)) { return; }
    __shared__ __align__(16) typename Codec::GridWord grid[iq_mma::iq_grid_array_words<Codec>()];
    __shared__ float partial[kSplit][kDecodeTiles][kIqTileRows * 8];
    __shared__ int cols[8];
    __shared__ int assignment[8];
    __shared__ float weight[8];
    const MoeJob job = load_job<Mixed>(p, job_index);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int local  = warp % kDecodeTiles;
    const int ks     = warp / kDecodeTiles;
    const int tile   = static_cast<int>(blockIdx.x) * kDecodeTiles + local;
    const int kb0    = ks * kIqDownKb / kSplit;
    const int kb1    = (ks + 1) * kIqDownKb / kSplit;
    const std::uint8_t* chunks =
        record_of(p, job.expert) + down_offset<Mixed>(p, job.expert) +
        (static_cast<std::int64_t>(tile) * kIqDownKb + kb0) * Codec::kChunkBytes;
    const typename Codec::Raw first = Codec::template load<true>(chunks, lane);
    iq_mma::iq_stage_grid<Codec>(grid);
    stage_down_grid<Codec, Mixed>(p, job.expert, grid);
    if (threadIdx.x < static_cast<unsigned>(job.count)) {
        const int n   = static_cast<int>(threadIdx.x);
        const int a   = p.sorted[job.begin + n];
        cols[n]       = job.begin + n;
        assignment[n] = a;
        weight[n]     = p.route_weights[a];
    }
    if constexpr (!Mixed) { pdl::wait_for_dependencies(); }
    __syncthreads();

    with_job_mode<Codec, TMax>(job.count, [&]<MmaMode Mode>() {
        float acc[2][2];
        decode_warp_tile<Codec, Mode>(chunks, kb0, kb1 - kb0, p.h_codes, p.h_code_stride,
                                      p.h_params, p.h_param_stride, cols, job.count, grid, lane,
                                      first, acc);
        store_partial<Mode>(partial[ks][local], acc, lane, job.count);
    });
    __syncthreads();

    constexpr int kRows = kDecodeTiles * kIqTileRows;
    for (int i = static_cast<int>(threadIdx.x); i < kRows * job.count;
         i += decode_down_threads<Codec>()) {
        const int row = i % kRows;
        const int n   = i / kRows;
        float sum     = 0.0F;
#pragma unroll
        for (int s = 0; s < kSplit; ++s) {
            sum += partial[s][row / kIqTileRows][(row % kIqTileRows) * 8 + n];
        }
        store_contribution(p, assignment[n], kRows * static_cast<int>(blockIdx.x) + row,
                           sum * weight[n]);
    }
}

// --- Wide route -----------------------------------------------------------------------------

// Runs body.template operator()<Blocks>() with the fewest eight-column blocks, a power of two up to
// kWideBlocks, that cover `count` columns, so the K loop's column-block loop has a constant trip
// count.
template <class Body>
__device__ __forceinline__ void with_blocks(int count, Body&& body) {
    const int blocks = (count + 7) / 8;
    if (blocks <= 1) {
        body.template operator()<1>();
    } else if (blocks <= 2) {
        body.template operator()<2>();
    } else if (blocks <= 4) {
        body.template operator()<4>();
    } else {
        body.template operator()<kWideBlocks>();
    }
}

// Issues the cp.async copies of super-block kb of a job's activation (column of slot n: cols[n],
// slots at or past `count` zero-filled) into one ring stage.
__device__ __forceinline__ void wide_issue_stage(std::uint8_t* stage, const std::int8_t* codes,
                                                 std::int64_t code_stride, const float* params,
                                                 std::int64_t param_stride, const int* cols,
                                                 int count, int kb) {
    const int tid = static_cast<int>(threadIdx.x);
    for (int c = tid; c < iq_mma::kSubBlocks * kWideColumns * 2; c += kWideThreads) {
        const int ib              = c / (kWideColumns * 2);
        const int slot            = (c / 2) % kWideColumns;
        const int half            = c % 2;
        const bool live           = slot < count;
        const std::int64_t group  = static_cast<std::int64_t>(kb) * iq_mma::kSubBlocks + ib;
        const std::int8_t* source = codes + group * code_stride +
                                    32 * static_cast<std::int64_t>(cols[live ? slot : 0]) +
                                    16 * half;
        cp_async_zfill<16>(stage + (ib * kWideColumns + slot) * 32 + 16 * half, source,
                           live ? 16 : 0);
    }
    auto* stage_params = reinterpret_cast<float*>(stage + kWideCodeStage);
    for (int c = tid; c < iq_mma::kSubBlocks * kWideColumns; c += kWideThreads) {
        const int ib             = c / kWideColumns;
        const int slot           = c % kWideColumns;
        const bool live          = slot < count;
        const std::int64_t group = static_cast<std::int64_t>(kb) * iq_mma::kSubBlocks + ib;
        const float* source =
            params + group * param_stride + 2 * static_cast<std::int64_t>(cols[live ? slot : 0]);
        cp_async_zfill<8>(stage_params + 2 * c, source, live ? 8 : 0);
    }
}

// The K loop of one warp over its tiles (CTA-local tiles kWideTilesWarp w + i of `plane`, KB
// super-blocks per tile), for the first Blocks eight-column blocks (the job's columns, rounded up
// by with_blocks; staged columns past the job's count are zero). Leaves acc[i][nb][r][j] = the dot
// of row g + 8 r of tile i with column 8 nb + 2 t + j, and zero for nb >= Blocks. Every thread of
// the CTA calls it.
template <class Codec, int KB, int Blocks>
__device__ __forceinline__ void
wide_k_loop(const std::uint8_t* plane, int tile0, const std::int8_t* codes,
            std::int64_t code_stride, const float* params, std::int64_t param_stride,
            const int* cols, int count, const typename Codec::GridWord* grid, std::uint8_t* ring,
            float (&acc)[kWideTilesWarp][kWideBlocks][2][2]) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const std::uint8_t* chunks[kWideTilesWarp];
#pragma unroll
    for (int i = 0; i < kWideTilesWarp; ++i) {
        chunks[i] = plane + static_cast<std::int64_t>(tile0 + kWideTilesWarp * warp + i) * KB *
                                Codec::kChunkBytes;
#pragma unroll
        for (int nb = 0; nb < kWideBlocks; ++nb) {
            acc[i][nb][0][0] = acc[i][nb][0][1] = acc[i][nb][1][0] = acc[i][nb][1][1] = 0.0F;
        }
    }

    typename Codec::Raw cur[kWideTilesWarp];
#pragma unroll
    for (int i = 0; i < kWideTilesWarp; ++i) {
        cur[i] = Codec::template load<false>(chunks[i], lane);
    }
    wide_issue_stage(ring, codes, code_stride, params, param_stride, cols, count, 0);
    cp_commit();
    for (int kb = 0; kb < KB; ++kb) {
        std::uint8_t* stage = ring + (kb & 1) * kWideStageBytes;
        if (kb + 1 < KB) {
            wide_issue_stage(ring + ((kb + 1) & 1) * kWideStageBytes, codes, code_stride, params,
                             param_stride, cols, count, kb + 1);
        }
        cp_commit();
        typename Codec::Raw next[kWideTilesWarp];
#pragma unroll
        for (int i = 0; i < kWideTilesWarp; ++i) {
            next[i] = cur[i];
            if (kb + 1 < KB) {
                next[i] =
                    Codec::template load<false>(chunks[i] + (kb + 1) * Codec::kChunkBytes, lane);
            }
        }
        typename Codec::QuadScales quad[kWideTilesWarp];
        float d8[kWideTilesWarp][2];
#pragma unroll
        for (int i = 0; i < kWideTilesWarp; ++i) {
            quad[i] = iq_mma::iq_quad_scales<Codec>(cur[i], lane);
            if constexpr (Codec::kSubBlockScales) {
                d8[i][0] = d8[i][1] = 1.0F;
            } else {
                d8[i][0] = Codec::d8(cur[i], 0);
                d8[i][1] = Codec::d8(cur[i], 1);
            }
        }
        cp_wait<1>();
        __syncthreads();

        const std::uint8_t* stage_codes = stage;
        const auto* stage_params        = reinterpret_cast<const float*>(stage + kWideCodeStage);
        // The super-block's sum of level-scaled integers times activation scales, multiplied by the
        // row's d / 8 once per super-block (MXFP4: of integers times their sub-block scales and
        // the activation scales, with d / 8 = 1).
        float sb[kWideTilesWarp][Blocks][2][2] = {};
#pragma unroll
        for (int ib = 0; ib < iq_mma::kSubBlocks; ++ib) {
            std::uint32_t w[kWideTilesWarp][2][2];
            int level[kWideTilesWarp][2][2]; // [tile][r][half]
            float sub_scale[kWideTilesWarp][2];
#pragma unroll
            for (int i = 0; i < kWideTilesWarp; ++i) {
                Codec::decode(cur[i], ib, grid, w[i]);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    if constexpr (Codec::kSubBlockScales) {
                        level[i][r][0]  = 1;
                        level[i][r][1]  = 0;
                        sub_scale[i][r] = Codec::sub_scale(cur[i], r, ib);
                    } else {
                        level[i][r][0] = Codec::level(cur[i], quad[i], r, ib, 0);
                        level[i][r][1] =
                            Codec::kPer16 ? Codec::level(cur[i], quad[i], r, ib, 1) : 0;
                        sub_scale[i][r] = 1.0F;
                    }
                }
            }
#pragma unroll
            for (int nb = 0; nb < Blocks; ++nb) {
                const uint2 b = *reinterpret_cast<const uint2*>(
                    stage_codes + (ib * kWideColumns + 8 * nb + g) * 32 + 8 * t);
                const float4 xs = *reinterpret_cast<const float4*>(
                    stage_params + 2 * (ib * kWideColumns + 8 * nb + 2 * t));
                const float scale[2] = {xs.x, xs.z};
#pragma unroll
                for (int i = 0; i < kWideTilesWarp; ++i) {
                    int v[2][2];
                    if constexpr (Codec::kPer16) {
                        const bool low = (t >> 1) == 0;
                        int c0[4];
                        int c1[4];
                        mma(c0, w[i], low ? b.x : 0U, low ? b.y : 0U);
                        mma(c1, w[i], low ? 0U : b.x, low ? 0U : b.y);
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
#pragma unroll
                            for (int j = 0; j < 2; ++j) {
                                v[r][j] =
                                    c0[2 * r + j] * level[i][r][0] + c1[2 * r + j] * level[i][r][1];
                            }
                        }
                    } else {
                        int c[4];
                        mma(c, w[i], b.x, b.y);
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
#pragma unroll
                            for (int j = 0; j < 2; ++j) { v[r][j] = c[2 * r + j] * level[i][r][0]; }
                        }
                    }
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const float s =
                                Codec::kSubBlockScales ? scale[j] * sub_scale[i][r] : scale[j];
                            sb[i][nb][r][j] = fmaf(static_cast<float>(v[r][j]), s, sb[i][nb][r][j]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < kWideTilesWarp; ++i) {
#pragma unroll
            for (int nb = 0; nb < Blocks; ++nb) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        acc[i][nb][r][j] = fmaf(sb[i][nb][r][j], d8[i][r], acc[i][nb][r][j]);
                    }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < kWideTilesWarp; ++i) { cur[i] = next[i]; }
        // Every warp is done with this stage before the next iteration's copies refill it.
        __syncthreads();
    }
}

template <class G, class Codec, bool Mixed = false>
__global__ void __launch_bounds__(kWideThreads, 1)
    iq_gate_up_wide_kernel(const __grid_constant__ IqKernelParams p) {
    const int job_index = static_cast<int>(blockIdx.y);
    extern __shared__ __align__(16) std::uint8_t wide_shared[];
    __shared__ int cols[kWideColumns];
    auto* grid         = reinterpret_cast<typename Codec::GridWord*>(wide_shared);
    std::uint8_t* ring = wide_shared + grid_bytes<Codec>();
    if constexpr (Mixed) {
        if (job_index >= job_count<Mixed>(p)) { return; }
        iq_mma::iq_stage_grid<Codec>(grid);
    } else {
        iq_mma::iq_stage_grid<Codec>(grid);
        pdl::wait_for_dependencies();
        pdl::trigger_dependents();
        if (job_index >= job_count<Mixed>(p)) { return; }
    }
    const MoeJob job = load_job<Mixed>(p, job_index);
    stage_gate_up_grid<Codec>(p, job.expert, grid);
    if (threadIdx.x < static_cast<unsigned>(job.count)) {
        cols[threadIdx.x] = p.sorted[job.begin + static_cast<int>(threadIdx.x)] / G::kSlots;
    }
    __syncthreads();

    float acc[kWideTilesWarp][kWideBlocks][2][2];
    with_blocks(job.count, [&]<int Blocks>() {
        wide_k_loop<Codec, kIqGateUpKb, Blocks>(
            record_of(p, job.expert), static_cast<int>(blockIdx.x) * kWideTiles, p.x_codes,
            p.x_code_stride, p.x_params, p.x_param_stride, cols, job.count, grid, ring, acc);
    });

    // The ring is retired (the loop ends with a barrier): it holds gate and up of the CTA's 128
    // intermediate rows. CTA-local tile m's row g + 8 r is gate (r = 0) or up (r = 1) of
    // intermediate row 8 m + g.
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    auto* gate     = reinterpret_cast<float*>(ring);
    float* up      = gate + kWideGateUpRows * kWideEpilogueStride;
#pragma unroll
    for (int i = 0; i < kWideTilesWarp; ++i) {
        const int row = 8 * (kWideTilesWarp * warp + i) + g;
#pragma unroll
        for (int nb = 0; nb < kWideBlocks; ++nb) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                gate[row * kWideEpilogueStride + 8 * nb + 2 * t + j] = acc[i][nb][0][j];
                up[row * kWideEpilogueStride + 8 * nb + 2 * t + j]   = acc[i][nb][1][j];
            }
        }
    }
    __syncthreads();

    // Quad u = 4 c + q of the CTA's (group, column) pairs, u = 64 k + c, quantizes column c of
    // intermediate group k (rows 32 k + 8 q .. + 7); a warp's eight quads share one k.
    constexpr int kPairs = kWideGateUpRows / 32 * kWideColumns;
    const int q          = lane & 3;
    for (int pair = static_cast<int>(threadIdx.x) >> 2; pair < kPairs; pair += kWideThreads / 4) {
        const int k      = pair / kWideColumns;
        const int column = pair % kWideColumns;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = 32 * k + 8 * q + i;
            v[i]          = column < job.count
                                ? ops::iq::clamped_swiglu(gate[row * kWideEpilogueStride + column],
                                                          up[row * kWideEpilogueStride + column])
                                : 0.0F;
        }
        store_h(p, v, q, static_cast<std::int64_t>(kWideGateUpRows / 32) * blockIdx.x + k,
                job.begin + column, column < job.count);
    }
}

template <class Codec, bool Mixed = false>
__global__ void __launch_bounds__(kWideThreads, 1)
    iq_down_wide_kernel(const __grid_constant__ IqKernelParams p) {
    const int job_index = static_cast<int>(blockIdx.y);
    // As in the decode route, legacy waits for h after staging; mixed is stream-ordered.
    if constexpr (!Mixed) { pdl::trigger_dependents(); }
    if (job_index >= job_count<Mixed>(p)) { return; }
    extern __shared__ __align__(16) std::uint8_t wide_shared[];
    __shared__ int cols[kWideColumns];
    __shared__ int assignment[kWideColumns];
    __shared__ float weight[kWideColumns];
    auto* grid         = reinterpret_cast<typename Codec::GridWord*>(wide_shared);
    std::uint8_t* ring = wide_shared + grid_bytes<Codec>();
    const MoeJob job   = load_job<Mixed>(p, job_index);
    iq_mma::iq_stage_grid<Codec>(grid);
    stage_down_grid<Codec, Mixed>(p, job.expert, grid);
    if (threadIdx.x < static_cast<unsigned>(job.count)) {
        const int n   = static_cast<int>(threadIdx.x);
        const int a   = p.sorted[job.begin + n];
        cols[n]       = job.begin + n;
        assignment[n] = a;
        weight[n]     = p.route_weights[a];
    }
    if constexpr (!Mixed) { pdl::wait_for_dependencies(); }
    __syncthreads();

    float acc[kWideTilesWarp][kWideBlocks][2][2];
    with_blocks(job.count, [&]<int Blocks>() {
        wide_k_loop<Codec, kIqDownKb, Blocks>(
            record_of(p, job.expert) + down_offset<Mixed>(p, job.expert),
            static_cast<int>(blockIdx.x) * kWideTiles, p.h_codes, p.h_code_stride, p.h_params,
            p.h_param_stride, cols, job.count, grid, ring, acc);
    });

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
#pragma unroll
    for (int i = 0; i < kWideTilesWarp; ++i) {
        const int row0 =
            (static_cast<int>(blockIdx.x) * kWideTiles + kWideTilesWarp * warp + i) * kIqTileRows;
#pragma unroll
        for (int nb = 0; nb < kWideBlocks; ++nb) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int n = 8 * nb + 2 * t + j;
                if (n >= job.count) { continue; }
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    store_contribution(p, assignment[n], row0 + g + 8 * r,
                                       acc[i][nb][r][j] * weight[n]);
                }
            }
        }
    }
}

} // namespace iq_kernel
} // namespace ninfer::ops::detail
