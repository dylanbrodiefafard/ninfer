#pragma once

// ninfer::ops - manifold-constrained hyper-connection kernels (include/ninfer/ops/mhc.h) and the
// Engram gated injection that shares their residual mapping (include/ninfer/ops/engram.h).

#include "core/pdl.cuh"
#include "ninfer/ops/engram.h"
#include "ninfer/ops/mhc.h"

#include "ops/common/cluster.cuh"
#include "ops/common/i8g32_quantize.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/partial_check.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kMhcFlat         = kMhcCopies * kMhcWidth;
inline constexpr int kMhcCoeffCtas    = 8;
inline constexpr int kMhcCoeffThreads = 256;
inline constexpr int kMhcCoeffSlice   = kMhcFlat / kMhcCoeffCtas;          // 2560
inline constexpr int kMhcCoeffSteps   = kMhcCoeffSlice / kMhcCoeffThreads; // 10
inline constexpr int kMhcCoeffSums    = kMhcMixes + 1; // 24 dot products and the squares
inline constexpr int kMhcCoeffWarps   = kMhcCoeffThreads / 32;
inline constexpr int kMhcCoeffTile    = 4;
static_assert(kMhcCoeffSlice % kMhcCoeffThreads == 0);

__device__ __forceinline__ float mhc_sigmoid(float x) { return 1.0F / (1.0F + expf(-x)); }

// Each 16-lane group of a fully participating warp computes one column's coefficients. Lane
// e = 4 j + k owns comb[j][k]; lanes 0..3 also produce pre_j and lanes 4..7 post_j. The two
// halves never exchange values, so an out-of-range half runs the shuffles but stores nothing.
__device__ __forceinline__ void mhc_finish_coefficients(const float* m, const float* scale,
                                                        const float* base, float* pre, float* post,
                                                        float* comb, std::int64_t t, int e,
                                                        bool owner) {
    const float rstd = rsqrtf(m[kMhcMixes] / static_cast<float>(kMhcFlat) + 1e-20F);
    if (owner && e < 4) {
        pre[t * kMhcCopies + e] = mhc_sigmoid(fmaf(m[e] * rstd, scale[0], base[e])) + 1e-6F;
    } else if (owner && e < 8) {
        post[t * kMhcCopies + e - 4] = 2.0F * mhc_sigmoid(fmaf(m[e] * rstd, scale[1], base[e]));
    }
    const auto row_sum = [](float v) {
        v += __shfl_xor_sync(kFullWarpMask, v, 1);
        return v + __shfl_xor_sync(kFullWarpMask, v, 2);
    };
    const auto column_sum = [](float v) {
        v += __shfl_xor_sync(kFullWarpMask, v, 4);
        return v + __shfl_xor_sync(kFullWarpMask, v, 8);
    };
    float v      = fmaf(m[8 + e] * rstd, scale[2], base[8 + e]);
    float row_mx = fmaxf(v, __shfl_xor_sync(kFullWarpMask, v, 1));
    row_mx       = fmaxf(row_mx, __shfl_xor_sync(kFullWarpMask, row_mx, 2));
    v            = expf(v - row_mx);
    v            = v / row_sum(v) + 1e-6F;
    v /= column_sum(v) + 1e-6F;
    for (int pass = 1; pass < kMhcSinkhornIterations; ++pass) {
        v /= row_sum(v) + 1e-6F;
        v /= column_sum(v) + 1e-6F;
    }
    if (owner) { comb[t * 16 + e] = v; }
}

// Wide mhc_coefficients. Grid ceil(T / 4) * 8 CTAs of 256 threads; the 8 CTAs of a column tile
// form a cluster and CTA s owns flat elements [2560 s, 2560 s + 2560) of the tile's columns.
// Thread i accumulates elements 2560 s + i + 256 j (j < 10) of every column against the 24
// weight rows (coalesced across the warp), then a warp shuffle tree, a fixed-order sum over the
// 8 warps and a fixed-order sum over the 8 CTAs (rank 0 reads the others' partials through
// distributed shared memory) give the column's 24 dot products and its sum of squares. The 16
// lanes 16 c .. 16 c + 15 of rank 0 then evaluate the sigmoids and the 20-pass Sinkhorn of column
// c, one comb element per lane.
// Shared memory: warp partials [8][Columns * 25] and CTA partials [Columns * 25]. Barriers: the
// warp partials, the CTA partials (cluster barrier), and a final cluster barrier that keeps every
// CTA's partials alive until rank 0 has read them.
__global__ void __launch_bounds__(kMhcCoeffThreads)
    mhc_coefficients_cluster_kernel(const float* __restrict__ x, const float* __restrict__ fn,
                                    const float* __restrict__ scale, const float* __restrict__ base,
                                    float* __restrict__ pre, float* __restrict__ post,
                                    float* __restrict__ comb, std::int32_t columns) {
    constexpr int Columns = kMhcCoeffTile;
    __shared__ float warp_part[kMhcCoeffWarps][Columns * kMhcCoeffSums];
    __shared__ float cta_part[Columns * kMhcCoeffSums];
    const int thread                  = static_cast<int>(threadIdx.x);
    const int lane                    = thread % 32;
    const int warp                    = thread / 32;
    const int rank                    = static_cast<int>(blockIdx.x) % kMhcCoeffCtas;
    const int first                   = Columns * (static_cast<int>(blockIdx.x) / kMhcCoeffCtas);
    float acc[Columns][kMhcCoeffSums] = {};
#pragma unroll 2
    for (int step = 0; step < kMhcCoeffSteps; ++step) {
        const int k = kMhcCoeffSlice * rank + thread + kMhcCoeffThreads * step;
        float v[Columns];
#pragma unroll
        for (int c = 0; c < Columns; ++c) {
            v[c] =
                first + c < columns ? x[static_cast<std::int64_t>(first + c) * kMhcFlat + k] : 0.0F;
            acc[c][kMhcMixes] = fmaf(v[c], v[c], acc[c][kMhcMixes]);
        }
#pragma unroll
        for (int o = 0; o < kMhcMixes; ++o) {
            const float w = fn[static_cast<std::int64_t>(o) * kMhcFlat + k];
#pragma unroll
            for (int c = 0; c < Columns; ++c) { acc[c][o] = fmaf(w, v[c], acc[c][o]); }
        }
    }
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
#pragma unroll
        for (int o = 0; o < kMhcCoeffSums; ++o) {
            const float s = warp_sum(acc[c][o]);
            if (lane == 0) { warp_part[warp][c * kMhcCoeffSums + o] = s; }
        }
    }
    __syncthreads();
    if (thread < Columns * kMhcCoeffSums) {
        float s = 0.0F;
#pragma unroll
        for (int w = 0; w < kMhcCoeffThreads / 32; ++w) { s += warp_part[w][thread]; }
        cta_part[thread] = s;
    }
    detail::cluster_sync();
    if (rank == 0) {
        if (thread < Columns * kMhcCoeffSums) {
            float s = 0.0F;
            for (int r = 0; r < kMhcCoeffCtas; ++r) {
                s += detail::cluster_map(cta_part, r)[thread];
            }
            warp_part[0][thread] = s;
        }
        __syncthreads();
        static_assert(Columns % 2 == 0);
        if (thread < Columns * 16) {
            const int c = thread / 16;
            const int t = first + c;
            mhc_finish_coefficients(&warp_part[0][c * kMhcCoeffSums], scale, base, pre, post, comb,
                                    t, thread % 16, t < columns);
        }
    }
    detail::cluster_sync();
}

// Compact mhc_coefficients (T <= 12). Grid [24 * 8, ceil(T / Columns)], 256 threads per CTA.
// CTA x = 8 row + slice reads one 2560-element weight slice (one aligned, coalesced scalar load
// per lane per step) for all columns in its tile. Row zero also reduces the residual squares.
// The 10 FMA steps, XOR tree and serial sum over warps match the wide route, without confining
// every row's work to the same eight SMs. Each warp writes one scalar per column (and a square
// sum for row zero) to shared memory [Columns][8] per kind; the CTA barrier publishes these to
// the threads that serially merge warps. The next launch consumes the disjoint [25, 8, T]
// partials. All compact-route address products fit in int32.
template <int Columns>
__global__ void __launch_bounds__(kMhcCoeffThreads)
    mhc_coefficient_partials_kernel(const float* __restrict__ x, const float* __restrict__ fn,
                                    float* __restrict__ partials, int columns) {
    __shared__ float warp_dots[Columns][kMhcCoeffWarps];
    __shared__ float warp_squares[Columns][kMhcCoeffWarps];
    const int thread = static_cast<int>(threadIdx.x);
    const int lane   = thread % 32;
    const int warp   = thread / 32;
    const int row    = static_cast<int>(blockIdx.x) / kMhcCoeffCtas;
    const int slice  = static_cast<int>(blockIdx.x) % kMhcCoeffCtas;
    const int first  = static_cast<int>(blockIdx.y) * Columns;

    float dots[Columns]    = {};
    float squares[Columns] = {};
#pragma unroll
    for (int step = 0; step < kMhcCoeffSteps; ++step) {
        const int k   = slice * kMhcCoeffSlice + thread + step * kMhcCoeffThreads;
        const float w = fn[row * kMhcFlat + k];
#pragma unroll
        for (int c = 0; c < Columns; ++c) {
            const int t = first + c;
            if (t < columns) {
                const float v = x[t * kMhcFlat + k];
                dots[c]       = fmaf(w, v, dots[c]);
                if (row == 0) { squares[c] = fmaf(v, v, squares[c]); }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
        const float dot = warp_sum(dots[c]);
        if (lane == 0) { warp_dots[c][warp] = dot; }
        if (row == 0) {
            const float sum = warp_sum(squares[c]);
            if (lane == 0) { warp_squares[c][warp] = sum; }
        }
    }
    __syncthreads();
    if (thread < Columns && first + thread < columns) {
        float dot = 0.0F;
#pragma unroll
        for (int w = 0; w < kMhcCoeffWarps; ++w) { dot += warp_dots[thread][w]; }
        float* out = partials + ((first + thread) * kMhcCoeffCtas + slice) * kMhcCoeffSums;
        out[row]   = dot;
        if (row == 0) {
            float sum = 0.0F;
#pragma unroll
            for (int w = 0; w < kMhcCoeffWarps; ++w) { sum += warp_squares[thread][w]; }
            out[kMhcMixes] = sum;
        }
    }
}

// One warp per compact column. Lanes 0..24 merge the eight slices in ascending order and
// publish the [25] shared totals at a warp barrier, then the lower half emits the coefficients.
// The preceding stream-ordered launch has completed every write to the partials.
__global__ void mhc_coefficients_finish_kernel(const float* __restrict__ partials,
                                               const float* __restrict__ scale,
                                               const float* __restrict__ base,
                                               float* __restrict__ pre, float* __restrict__ post,
                                               float* __restrict__ comb) {
    __shared__ float totals[kMhcCoeffSums];
    const int lane = static_cast<int>(threadIdx.x);
    const int t    = static_cast<int>(blockIdx.x);
    if (lane < kMhcCoeffSums) {
        float sum = 0.0F;
#pragma unroll
        for (int slice = 0; slice < kMhcCoeffCtas; ++slice) {
            sum += partials[(t * kMhcCoeffCtas + slice) * kMhcCoeffSums + lane];
        }
        totals[lane] = sum;
    }
    __syncwarp();
    mhc_finish_coefficients(totals, scale, base, pre, post, comb, t, lane % 16, lane < 16);
}

// ---- residual mixing (mhc_read, mhc_write, engram_gate_inject) ---------------------------------

inline constexpr int kMhcMixCtas    = 4;
inline constexpr int kMhcMixSlice   = kMhcWidth / kMhcMixCtas; // 1280
inline constexpr int kMhcMixThreads = kMhcMixSlice / 8;        // 160: eight dimensions each
inline constexpr int kMhcMixWarps   = kMhcMixThreads / 32;
static_assert(kMhcMixThreads % 32 == 0);

enum class MhcMixMode : std::uint8_t { Read, Write, WritePartials, Engram };

struct MhcMixArgs {
    // Residual in and out ([5120, 4, T]); out may equal in.
    const float* x_in;
    float* x_out;
    // Write: f [5120, T], post [4, T], comb [16, T].
    const float* f;
    const float* post;
    const float* comb;
    // WritePartials: shared [5120,T], optional BF16 remote [5120,C] and I32 map [T].
    const float* shared;
    const __nv_bfloat16* remote;
    const std::int32_t* remote_map;
    std::int32_t remote_columns;
    PartialCheck remote_check;
    // Engram: kv [25600, T] (four keys then the value), gate weight [4, 5120].
    const float* kv;
    const float* gate_weight;
    // Read (null weights: no read): pre mix [4, T], norm weight [5120] and the outputs.
    const float* read_weights;
    const float* norm_weight;
    __nv_bfloat16* y_bf16;
    std::uint8_t* y_codes;
    float2* y_params;
    std::int64_t y_capacity;
};

// Sums `count` per-thread values over the CTA and then over the column's cluster, in a fixed
// order, so every CTA of the cluster obtains identical totals in totals[0 .. count). `part` and
// `totals` are distinct shared arrays of at least `count` floats; `scratch` is shared
// [kMhcMixWarps][count]. Contains one cluster barrier; the caller keeps `part` unmodified until a
// later cluster barrier.
template <int Count>
__device__ __forceinline__ void mhc_cluster_sum(float (&values)[Count], float* scratch, float* part,
                                                float* totals) {
    const int thread = static_cast<int>(threadIdx.x);
    const int lane   = thread % 32;
    const int warp   = thread / 32;
#pragma unroll
    for (int i = 0; i < Count; ++i) {
        float s = values[i];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            s += __shfl_xor_sync(kFullWarpMask, s, offset);
        }
        if (lane == 0) { scratch[warp * Count + i] = s; }
    }
    __syncthreads();
    if (thread < Count) {
        float s = 0.0F;
#pragma unroll
        for (int w = 0; w < kMhcMixWarps; ++w) { s += scratch[w * Count + thread]; }
        part[thread] = s;
    }
    detail::cluster_sync();
    if (thread < Count) {
        float s = 0.0F;
        for (int r = 0; r < kMhcMixCtas; ++r) { s += detail::cluster_map(part, r)[thread]; }
        totals[thread] = s;
    }
    __syncthreads();
}

__device__ __forceinline__ void load8(const float* p, float (&v)[8]) {
    const float4 a = reinterpret_cast<const float4*>(p)[0];
    const float4 b = reinterpret_cast<const float4*>(p)[1];
    v[0]           = a.x;
    v[1]           = a.y;
    v[2]           = a.z;
    v[3]           = a.w;
    v[4]           = b.x;
    v[5]           = b.y;
    v[6]           = b.z;
    v[7]           = b.w;
}

__device__ __forceinline__ void store8(float* p, const float (&v)[8]) {
    reinterpret_cast<float4*>(p)[0] = make_float4(v[0], v[1], v[2], v[3]);
    reinterpret_cast<float4*>(p)[1] = make_float4(v[4], v[5], v[6], v[7]);
}

// One cluster of 4 CTAs of 160 threads per column; CTA r owns dimensions [1280 r, 1280 r + 1280)
// and thread i the eight dimensions 1280 r + 8 i .. + 7 of all four copies, so an aligned quad
// of threads holds one 32-row I8G32 group of the read (i8g32_quantize_quad's layout). Engram
// first reduces its twelve per-copy sums (cluster barrier 1), updates the residual and writes it;
// Write forms and writes the new residual; WritePartials first sums each dimension's FP32 local
// partials and the widened BF16 remote partial if the column has one, whose values the optional
// check classifies. The read reduces the mean
// of squares of its mix
// (cluster barrier 2) and writes BF16 and/or I8G32. A final cluster barrier keeps every CTA's
// partials alive until all remote reads are done. Shared memory: warp scratch [5][12], partials
// and totals per phase.
template <MhcMixMode Mode>
__global__ void __launch_bounds__(kMhcMixThreads) mhc_mix_kernel(MhcMixArgs a) {
    __shared__ float scratch[kMhcMixWarps * 12];
    __shared__ float engram_part[12];
    __shared__ float engram_total[12];
    __shared__ float read_part[1];
    __shared__ float read_total[1];
    const int thread          = static_cast<int>(threadIdx.x);
    const int rank            = static_cast<int>(blockIdx.x) % kMhcMixCtas;
    const std::int64_t column = static_cast<int>(blockIdx.x) / kMhcMixCtas;
    const int d0              = kMhcMixSlice * rank + 8 * thread;
    const std::int64_t base   = column * kMhcFlat;

    // A dependent of the I8G32 result can begin independent work during the mix and norm.
    if (thread == 0 && a.y_codes != nullptr) { pdl::trigger_dependents(); }
    float x[kMhcCopies][8];
#pragma unroll
    for (int j = 0; j < kMhcCopies; ++j) { load8(a.x_in + base + kMhcWidth * j + d0, x[j]); }

    if constexpr (Mode == MhcMixMode::Engram) {
        const float* kv = a.kv + column * (kMhcFlat + kMhcWidth);
        float key[kMhcCopies][8];
        float value[8];
        float sums[12] = {};
#pragma unroll
        for (int j = 0; j < kMhcCopies; ++j) {
            load8(kv + kMhcWidth * j + d0, key[j]);
            float gate[8];
            load8(a.gate_weight + kMhcWidth * j + d0, gate);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sums[j]     = fmaf(x[j][i], x[j][i], sums[j]);
                sums[4 + j] = fmaf(key[j][i], key[j][i], sums[4 + j]);
                sums[8 + j] = fmaf(x[j][i] * gate[i], key[j][i], sums[8 + j]);
            }
        }
        load8(kv + kMhcFlat + d0, value);
        mhc_cluster_sum(sums, scratch, engram_part, engram_total);
#pragma unroll
        for (int j = 0; j < kMhcCopies; ++j) {
            const float rstd = rsqrtf(engram_total[j] / static_cast<float>(kMhcWidth) + 1e-20F) *
                               rsqrtf(engram_total[4 + j] / static_cast<float>(kMhcWidth) + 1e-20F);
            const float dot  = engram_total[8 + j] * rstd * 0.013975424859373685F; // 5120^-1/2
            const float shape = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6F)), dot);
            const float gate  = 1.0F / (1.0F + expf(-shape));
#pragma unroll
            for (int i = 0; i < 8; ++i) { x[j][i] = fmaf(gate, value[i], x[j][i]); }
            store8(a.x_out + base + kMhcWidth * j + d0, x[j]);
        }
    } else if constexpr (Mode == MhcMixMode::Write || Mode == MhcMixMode::WritePartials) {
        float f[8];
        load8(a.f + column * kMhcWidth + d0, f);
        if constexpr (Mode == MhcMixMode::WritePartials) {
            float shared[8];
            load8(a.shared + column * kMhcWidth + d0, shared);
#pragma unroll
            for (int i = 0; i < 8; ++i) { f[i] = __fadd_rn(f[i], shared[i]); }
            if (a.remote != nullptr) {
                const std::int64_t c =
                    a.remote_map == nullptr
                        ? column
                        : max(-1, min(a.remote_map[column], a.remote_columns - 1));
                if (c >= 0) {
                    const uint4 bits =
                        *reinterpret_cast<const uint4*>(a.remote + c * kMhcWidth + d0);
                    const std::uint32_t pairs[] = {bits.x, bits.y, bits.z, bits.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        f[2 * i] = __fadd_rn(f[2 * i], __uint_as_float(pairs[i] << 16U));
                        f[2 * i + 1] =
                            __fadd_rn(f[2 * i + 1], __uint_as_float(pairs[i] & 0xFFFF0000U));
                    }
                    if (detail::partial_suspect(a.remote_check, bits)) {
                        detail::count_partial_faults(a.remote_check, bits);
                    }
                }
            }
        }
        float post[kMhcCopies];
        float comb[16];
#pragma unroll
        for (int j = 0; j < kMhcCopies; ++j) { post[j] = a.post[column * kMhcCopies + j]; }
#pragma unroll
        for (int i = 0; i < 16; ++i) { comb[i] = a.comb[column * 16 + i]; }
        float out[kMhcCopies][8];
#pragma unroll
        for (int k = 0; k < kMhcCopies; ++k) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = post[k] * f[i];
#pragma unroll
                for (int j = 0; j < kMhcCopies; ++j) { v = fmaf(comb[4 * j + k], x[j][i], v); }
                out[k][i] = v;
            }
        }
#pragma unroll
        for (int k = 0; k < kMhcCopies; ++k) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { x[k][i] = out[k][i]; }
            store8(a.x_out + base + kMhcWidth * k + d0, x[k]);
        }
    }

    if (a.read_weights != nullptr) {
        float h[8] = {};
        float w[kMhcCopies];
#pragma unroll
        for (int j = 0; j < kMhcCopies; ++j) { w[j] = a.read_weights[column * kMhcCopies + j]; }
        float squares[1] = {0.0F};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int j = 0; j < kMhcCopies; ++j) { h[i] = fmaf(w[j], x[j][i], h[i]); }
            squares[0] = fmaf(h[i], h[i], squares[0]);
        }
        mhc_cluster_sum(squares, scratch, read_part, read_total);
        const float rstd = rsqrtf(read_total[0] / static_cast<float>(kMhcWidth) + 1e-20F);
        float norm[8];
        load8(a.norm_weight + d0, norm);
#pragma unroll
        for (int i = 0; i < 8; ++i) { h[i] = h[i] * rstd * norm[i]; }
        if (a.y_bf16 != nullptr) {
            uint4 packed;
            auto* out = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
            for (int i = 0; i < 4; ++i) { out[i] = __floats2bfloat162_rn(h[2 * i], h[2 * i + 1]); }
            *reinterpret_cast<uint4*>(a.y_bf16 + column * kMhcWidth + d0) = packed;
        }
        if (a.y_codes != nullptr) {
            const detail::I8G32QuadGroup q = detail::i8g32_quantize_quad(h);
            const std::int64_t slot = static_cast<std::int64_t>(d0 / 32) * a.y_capacity + column;
            reinterpret_cast<uint2*>(a.y_codes)[slot * 4 + (thread & 3)] =
                make_uint2(q.codes[0], q.codes[1]);
            if ((thread & 3) == 0) { a.y_params[slot] = make_float2(q.scale, q.scaled_sum); }
        }
    }
    detail::cluster_sync();
}

} // namespace ninfer::ops
