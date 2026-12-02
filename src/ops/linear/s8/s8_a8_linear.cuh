#pragma once

// ninfer::ops - integer-code projection with I8G32 activations (A8) on m16n8k32 s8 MMA.
//
// y[n,t] = sum_k w[n,k] x[k,t] for weights whose codes are exact int8 per 32-K sub-block with an
// FP32 sub-block scale (GGML_Q5_K: q in [0, 31] with scale d sc and min dmin m; W8G32_F16S: the
// signed code with its FP16 scale) and an I8G32 activation (codes c with per-32 scale s and
// scaled sum s * sum c). Per sub-block j of 16 rows and 8 tokens, one MMA forms the exact int32
// sum S = sum q c, and each output accumulates in FP32
//
//   acc += float(S) * (dsc * s) - dm * (s * sum c)      (the second term only for Q5_K),
//
// which is the exact sub-block contribution up to FP32 rounding of the scale products and the
// accumulation.
//
// Two routes share this arithmetic: the decode band below (T <= 16, every token in one CTA) and
// the activation-staged route of s8_a8_staged.cuh for wider T. The decode band also has a
// paired Q5_K gate/up epilogue that clamps, applies SwiGLU and writes I8G32 groups.
//
// Decode-band mapping. A CTA has KSplit warps over one 16-row tile; warp kw owns
// super-blocks [kw KB / KSplit, (kw + 1) KB / KSplit) of its K (KB = K / 256), for all T <=
// 8 NTiles tokens. Lane (g, t) =
// (lane / 4, lane % 4) loads its share of rows g and g + 8 one super-block ahead (register double
// buffering), decodes each sub-block into the A fragment (a K permutation shared by A and B puts
// weights 8 t .. 8 t + 7 of the sub-block in the lane: slots 4 t + i hold weight 8 t + i and slots
// 16 + 4 t + i weight 8 t + 4 + i), and loads token g's activation bytes 8 t .. 8 t + 7 as the B
// fragment, so one B load reads eight consecutive columns of one group (256 contiguous bytes of
// the group-major activation). The D fragment gives rows g, g + 8 at tokens 2 t, 2 t + 1 of each
// 8-token tile.
//
// Pairs (`linear_pair`): one launch covers two weights of the same format and K over the same
// activation. Tiles [0, first_tiles) are the first weight's row tiles and the rest the second's;
// each part keeps its own weight, output and N, and both share KSplit, so every output is
// computed exactly as a single call of its weight computes it. A single call passes the same
// arguments twice with first_tiles = N / 16.
//
// Grouped weights (`grouped_linear`) read the K slice (row / group_rows) of the activation; a
// 16-row tile never straddles groups because group_rows is a multiple of 16.
//
// Reduction. With KSplit == 1 each lane stores its outputs directly. Otherwise every warp writes
// its partial tile to dynamic shared memory, partial[kw][16][8 NTiles] FP32, one
// __syncthreads() publishes it, and the CTA sums the KSplit partials in ascending kw and stores.
// The summation order of an output depends only on (KSplit, K), never on T, so a column's result
// is the same at every T that selects the same route and configuration.
//
// Requirements (validated by the host plan): K a positive multiple of 256, N and group_rows
// multiples of 16, codes 32-byte and group parameters 8-byte aligned,
// every weight row 16-byte aligned, and the products of the shape bounded below 2^31 except where
// 64-bit offsets are used (weight rows, token strides).

#include "ops/common/ggml_q5k.cuh"
#include "ops/common/i8g32_quantize.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/iq_expert_common.h"
#include "ops/linear/s8/s8_a8_plan.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {

struct S8A8LinearArgs {
    const std::uint8_t* weight_codes;  // GGML_Q5_K super-blocks, or the W8 code plane
    const std::uint8_t* weight_scales; // the W8 FP16 scale plane; null for GGML_Q5_K
    const std::int8_t* x;              // I8G32 codes [32, T, groups * K / 32] (group-major)
    const float* x_params;             // I8G32 group parameters [2, T, groups * K / 32]
    std::int64_t x_group_stride;       // bytes between consecutive groups of codes
    std::int64_t p_group_stride;       // floats between consecutive groups of parameters
    void* out;                         // [N, T], FP32 or BF16
    std::int32_t k;                    // reduction length of one group
    std::int32_t n;
    std::int32_t group_rows; // output rows per activation group (n when ungrouped)
    std::int32_t k_split;    // warps per row tile along K (the kernel's KSplit)
    std::int32_t tokens;
};

inline constexpr int kS8A8SuperK  = 256;
inline constexpr int kS8A8SubK    = 32;
inline constexpr int kS8A8SubTile = 8; // sub-blocks per super-block

template <bool Stream, class V>
__device__ __forceinline__ V s8_a8_weight_load(const std::uint8_t* address) {
    if constexpr (Stream) {
        return __ldcs(reinterpret_cast<const V*>(address));
    } else {
        return __ldg(reinterpret_cast<const V*>(address));
    }
}

// GGML_Q5_K rows: row-major super-blocks of 176 bytes.
struct S8A8Q5kWeights {
    static constexpr bool kHasMin = true;
    using Lane                    = GgmlQ5kLane;

    template <bool Stream>
    __device__ static Lane load(const S8A8LinearArgs& a, std::int32_t row, int kb, int t) {
        const std::uint8_t* block =
            a.weight_codes +
            (static_cast<std::int64_t>(row) * (a.k / kGgmlQ5kSuperK) + kb) * kGgmlQ5kBlockBytes;
        Lane lane;
        lane.head = s8_a8_weight_load<Stream, uint4>(block);
        lane.qh   = s8_a8_weight_load<Stream, uint2>(block + kGgmlQ5kQhOffset + 8 * t);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            lane.qs[c] =
                s8_a8_weight_load<Stream, uint2>(block + kGgmlQ5kQsOffset + 32 * c + 8 * t);
        }
        return lane;
    }
};

// One lane's share of one W8G32_F16S row super-block: code bytes 8 t .. 8 t + 7 of each of the
// eight 32-K groups and the eight FP16 group scales.
struct S8A8W8Lane {
    uint2 codes[kS8A8SubTile];
    uint4 scale_words;

    __device__ __forceinline__ void decode(int j, std::uint32_t (&w)[2]) const {
        w[0] = codes[j].x;
        w[1] = codes[j].y;
    }

    __device__ __forceinline__ void scales(int j, float& dsc, float& dm) const {
        const std::uint32_t words[4] = {scale_words.x, scale_words.y, scale_words.z, scale_words.w};
        dsc                          = __half2float(
            __ushort_as_half(static_cast<unsigned short>(words[j >> 1] >> (16 * (j & 1)))));
        dm = 0.0F;
    }
};

// W8G32_F16S RowSplit rows: code plane [N, K] bytes, scale plane [N, K / 32] FP16 (K is a multiple
// of 128, so no padding enters a registered row).
struct S8A8W8Weights {
    static constexpr bool kHasMin = false;
    using Lane                    = S8A8W8Lane;

    template <bool Stream>
    __device__ static Lane load(const S8A8LinearArgs& a, std::int32_t row, int kb, int t) {
        const std::uint8_t* codes =
            a.weight_codes + static_cast<std::int64_t>(row) * a.k + kb * kS8A8SuperK + 8 * t;
        const std::uint8_t* scales =
            a.weight_scales + (static_cast<std::int64_t>(row) * (a.k / kS8A8SubK) + kb * 8) * 2;
        Lane lane;
#pragma unroll
        for (int j = 0; j < kS8A8SubTile; ++j) {
            lane.codes[j] = s8_a8_weight_load<Stream, uint2>(codes + kS8A8SubK * j);
        }
        lane.scale_words = s8_a8_weight_load<Stream, uint4>(scales);
        return lane;
    }
};

template <class Out>
__device__ __forceinline__ void s8_a8_store(void* out, std::int64_t index, float value) {
    if constexpr (sizeof(Out) == 4) {
        static_cast<float*>(out)[index] = value;
    } else {
        static_cast<__nv_bfloat16*>(out)[index] = __float2bfloat16_rn(value);
    }
}

// One warp computes a 16-row MMA tile across [kb0, kb1) super-blocks. Each weight byte
// is used by one warp across all live tokens, so weight loads stream (evict-first).
template <class Weights, int NTiles>
__device__ __forceinline__ void s8_a8_decode_dot(const S8A8LinearArgs& a, int row0, int kb0,
                                                 int kb1, float (&acc)[NTiles][2][2]) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    // Grouped weights read only this row tile's 32-K activation groups.
    const int group0 = (row0 / a.group_rows) * (a.k / kS8A8SubK);
    typename Weights::Lane cur[2];
    if (kb0 < kb1) {
        cur[0] = Weights::template load<true>(a, row0 + g, kb0, t);
        cur[1] = Weights::template load<true>(a, row0 + g + 8, kb0, t);
    }
    for (int kb = kb0; kb < kb1; ++kb) {
        typename Weights::Lane next[2] = {cur[0], cur[1]};
        if (kb + 1 < kb1) {
            next[0] = Weights::template load<true>(a, row0 + g, kb + 1, t);
            next[1] = Weights::template load<true>(a, row0 + g + 8, kb + 1, t);
        }
#pragma unroll
        for (int j = 0; j < kS8A8SubTile; ++j) {
            const std::int64_t xg = group0 + kb * kS8A8SubTile + j;
            const std::int8_t* xj = a.x + xg * a.x_group_stride;
            const float* params_j = a.x_params + xg * a.p_group_stride;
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
                const int b_token = 8 * nt + g;
                uint2 b           = make_uint2(0, 0);
                if (b_token < a.tokens) {
                    b = __ldg(reinterpret_cast<const uint2*>(xj + b_token * kS8A8SubK + 8 * t));
                }
                int c[4] = {0, 0, 0, 0};
                mma_s8(c[0], c[1], c[2], c[3], w0[0], w1[0], w0[1], w1[1], b.x, b.y);
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    float2 param    = make_float2(0.0F, 0.0F);
                    const int token = 8 * nt + 2 * t + jj;
                    if (token < a.tokens) {
                        param = __ldg(reinterpret_cast<const float2*>(params_j + 2 * token));
                    }
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        acc[nt][r][jj] = fmaf(static_cast<float>(c[2 * r + jj]), dsc[r] * param.x,
                                              acc[nt][r][jj]);
                        if constexpr (Weights::kHasMin) {
                            acc[nt][r][jj] = fmaf(-dm[r], param.y, acc[nt][r][jj]);
                        }
                    }
                }
            }
        }
        cur[0] = next[0];
        cur[1] = next[1];
    }
}

// Each CTA owns 16 output rows, split along K across its warps. A lone warp stores its
// accumulators directly; multiple warps exchange partials in shared memory, then sum them
// in ascending split order after the CTA barrier.
template <class Weights, int NTiles, int MaxKSplit, class Out>
__global__ void __launch_bounds__(32 * MaxKSplit)
    s8_a8_linear_kernel(const S8A8LinearArgs first, const S8A8LinearArgs second,
                        const std::int32_t first_tiles) {
    extern __shared__ float partial[]; // [k_split][16][8 NTiles] when k_split > 1
    constexpr int kTileTokens = 8 * NTiles;

    const int tile          = static_cast<int>(blockIdx.x);
    const bool second_part  = tile >= first_tiles;
    const S8A8LinearArgs a  = second_part ? second : first;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const int g             = lane >> 2;
    const int t             = lane & 3;
    const int kw            = static_cast<int>(threadIdx.x) >> 5;
    const int kb_total      = a.k / kS8A8SuperK;
    const int row0          = (second_part ? tile - first_tiles : tile) * 16;
    float acc[NTiles][2][2] = {};
    s8_a8_decode_dot<Weights>(a, row0, kw * kb_total / a.k_split, (kw + 1) * kb_total / a.k_split,
                              acc);

    if (a.k_split == 1) {
#pragma unroll
        for (int nt = 0; nt < NTiles; ++nt) {
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int token = 8 * nt + 2 * t + jj;
                if (token >= a.tokens) { continue; }
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    s8_a8_store<Out>(a.out,
                                     static_cast<std::int64_t>(token) * a.n + row0 + g + 8 * r,
                                     acc[nt][r][jj]);
                }
            }
        }
        return;
    }

    float* mine = partial + kw * 16 * kTileTokens;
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
    for (int i = static_cast<int>(threadIdx.x); i < 16 * a.tokens;
         i += static_cast<int>(blockDim.x)) {
        const int row   = i % 16; // fastest for coalesced stores
        const int token = i / 16;
        float sum       = 0.0F;
        for (int s = 0; s < a.k_split; ++s) {
            sum += partial[(s * 16 + row) * kTileTokens + token];
        }
        s8_a8_store<Out>(a.out, static_cast<std::int64_t>(token) * a.n + row0 + row, sum);
    }
}

// One CTA for 32 consecutive output rows and up to eight columns of the registered grouped
// Q5_K problem. Four warps compute the same two 16-row MMAs with the same two K slices as the raw
// projection. Scratch is [split][token][row ^ (4 * token)]; the XOR separates the four pairs of
// token lanes into different banks at each warp store and still permits a conflict-free full-row
// load per token. After the only CTA barrier, a warp reduces one token at a time in ascending
// K-split order, then quantizes the 32 FP32 results directly into its group's activation plane.
// A CTA cannot straddle a weight group (the group has 1,024 rows); output slices are 32/8-byte
// aligned, and their common padded token stride counts groups from the slice's column zero.
inline constexpr int kS8A8GroupedQuantizedWarps = 2 * kQ5kGroupedKSplit;

__global__ void __launch_bounds__(32 * kS8A8GroupedQuantizedWarps)
    s8_a8_grouped_quantized_kernel(S8A8LinearArgs args, std::int8_t* codes, float2* params,
                                   std::int64_t capacity) {
    static_assert(kQ5kFusedColumns == 8 &&
                  (kQ5kGroupedOutput.n / kQ5kGroupedOutput.groups) % 32 == 0);
    constexpr int kSliceBlocks = kQ5kGroupedOutput.k / (kS8A8SuperK * kQ5kGroupedKSplit);
    __shared__ float partial[kQ5kGroupedKSplit][kQ5kFusedColumns][32];
    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int row_tile = warp / kQ5kGroupedKSplit;
    const int split    = warp % kQ5kGroupedKSplit;
    const int row0     = static_cast<int>(blockIdx.x) * 32 + row_tile * 16;
    args.k             = kQ5kGroupedOutput.k;
    args.group_rows    = kQ5kGroupedOutput.n / kQ5kGroupedOutput.groups;
    float acc[1][2][2] = {};
    s8_a8_decode_dot<S8A8Q5kWeights>(args, row0, split * kSliceBlocks, (split + 1) * kSliceBlocks,
                                     acc);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = row_tile * 16 + (lane >> 2) + 8 * r;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int token                          = 2 * (lane & 3) + j;
            partial[split][token][row ^ (4 * token)] = acc[0][r][j];
        }
    }
    __syncthreads();

    for (int token = warp; token < args.tokens; token += kS8A8GroupedQuantizedWarps) {
        float v = 0.0F;
#pragma unroll
        for (int s = 0; s < kQ5kGroupedKSplit; ++s) { v += partial[s][token][lane ^ (4 * token)]; }
        const float scale       = __fdiv_rn(warp_max(fabsf(v)), 127.0F);
        const int code          = i8g32_code(v, scale);
        const int sum           = __reduce_add_sync(kFullWarpMask, code);
        const std::int64_t slot = static_cast<std::int64_t>(blockIdx.x) * capacity + token;
        codes[slot * 32 + lane] = static_cast<std::int8_t>(code);
        if (lane == 0) {
            params[slot] = make_float2(scale, __fmul_rn(scale, static_cast<float>(sum)));
        }
    }
}

// One CTA per group of 32 outputs: two 16-row tiles per matrix, with four K-slice warps
// per tile. Warps retain the decode-band MMA mapping;
// shared partial[matrix][split][token][row ^ (4 * token)] separates token pairs across banks.
// After one CTA barrier, a warp finishes one token: lane d merges its K slices in order,
// applies the clamped SwiGLU and shares the group's amax and integer code sum by warp
// reductions. The FP32 gate and up never need a global store. Inputs follow the decode
// projection's 16-byte alignment; the group indices are bounded by T <= 16 and N = 2304.
inline constexpr int kSwiGluKSplit = 4;
inline constexpr int kSwiGluWarps  = 4 * kSwiGluKSplit;

template <int NTiles>
__global__ void __launch_bounds__(32 * kSwiGluWarps)
    s8_a8_clamped_swiglu_kernel(S8A8LinearArgs gate, S8A8LinearArgs up, std::int8_t* codes,
                                float2* params, std::int64_t capacity) {
    constexpr int kTokens      = NTiles * 8;
    constexpr int kSliceBlocks = kQ5kSwiGluProjection.k / (kS8A8SuperK * kSwiGluKSplit);
    static_assert(kSliceBlocks * kS8A8SuperK * kSwiGluKSplit == kQ5kSwiGluProjection.k);
    __shared__ float partial[2][kSwiGluKSplit][kTokens][32];
    const int warp          = static_cast<int>(threadIdx.x) >> 5;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const int matrix        = warp / (2 * kSwiGluKSplit);
    const int row_tile      = (warp / kSwiGluKSplit) % 2;
    const int split         = warp % kSwiGluKSplit;
    const int group         = static_cast<int>(blockIdx.x);
    S8A8LinearArgs args     = matrix == 0 ? gate : up;
    args.k                  = kQ5kSwiGluProjection.k;
    args.group_rows         = kQ5kSwiGluProjection.n;
    float acc[NTiles][2][2] = {};
    s8_a8_decode_dot<S8A8Q5kWeights>(args, group * 32 + row_tile * 16, split * kSliceBlocks,
                                     (split + 1) * kSliceBlocks, acc);
#pragma unroll
    for (int nt = 0; nt < NTiles; ++nt) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = row_tile * 16 + (lane >> 2) + 8 * r;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int token = 8 * nt + 2 * (lane & 3) + j;
                partial[matrix][split][token][row ^ (4 * (token & 7))] = acc[nt][r][j];
            }
        }
    }
    __syncthreads();
    const int token = warp;
    if (token >= args.tokens) { return; }
    const int index = lane ^ (4 * (token & 7));
    float g         = 0.0F;
    float u         = 0.0F;
#pragma unroll
    for (int s = 0; s < kSwiGluKSplit; ++s) {
        g += partial[0][s][token][index];
        u += partial[1][s][token][index];
    }
    const float value       = iq::clamped_swiglu(g, u);
    const float scale       = __fdiv_rn(warp_max(fabsf(value)), 127.0F);
    const int code          = i8g32_code(value, scale);
    const int sum           = __reduce_add_sync(kFullWarpMask, code);
    const std::int64_t slot = static_cast<std::int64_t>(group) * capacity + token;
    codes[slot * 32 + lane] = static_cast<std::int8_t>(code);
    if (lane == 0) { params[slot] = make_float2(scale, __fmul_rn(scale, static_cast<float>(sum))); }
}

} // namespace ninfer::ops::detail
