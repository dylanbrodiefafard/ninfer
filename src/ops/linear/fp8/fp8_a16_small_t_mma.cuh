#pragma once

// Small-T E4M3 weight x BF16 activation Tensor Core mainloop, for row-scaled (Fp8RowScales) and
// 32-column group-scaled (Fp8GroupScales) weights.
//
// Mapping: grid N/16, one CTA per 16 output rows covering every column of a kTileTokens tile;
// block kKWarps x 32 threads. A K group is kKWarps x 64 values and warp w owns K offsets
// [64w, 64w+64) of every group, so the CTA walks K/kGroupK groups in ascending order. Within a
// warp, lane (gid = lane/4, lid = lane%4) holds the m16n8k16 A fragment of rows gid and gid+8
// and accumulates kTileTokens/8 FP32 n8 fragments. For staging, warp w copies codes of rows
// [w*16/kKWarps, (w+1)*16/kKWarps) and the activation slice it consumes.
//
// Shared memory per stage: codes[16][kGroupK] bytes, whose 16-byte chunks are XOR-swizzled by
// row & 7, then activations[kKWarps][kTileTokens * 64] BF16, whose eight-value chunks are
// swizzled by token & 7 for conflict-free ldmatrix, then for group-scaled weights the stage's
// scale bytes[16][kGroupK / 32], copied in 8-byte pieces. The single- or double-buffered stages are
// unioned with the FP32 reduction partials (kKWarps x kTileTokens/8 x 32 lanes x 4 floats).
// Storage above 48 KiB is opt-in dynamic shared memory, so launch only through
// launch_fp8_a16_small_t_mma.
//
// Synchronization: each stage is one cp.async commit group. Before consumption, cp.async.wait
// plus a CTA barrier publishes the stage; a barrier after its last MMA retires every reader
// before it is refilled. Double buffering issues group g+2 into that slot after MMA on group g,
// then waits only for g+1, so two groups are in flight during each wait and the next copy
// overlaps MMA. The last waits drain every copy, and a barrier separates staging from the
// partials that alias it. Odd warps store partials, even warps fold their odd partner, and warp
// 0 sums the even partials, applies a represented BF16 row scale once to the FP32 dot product,
// and stores columns below T. A group scale instead multiplies each widened code pair, whose 16
// columns lie in one 32-column group, before its MMA. The public activation is never quantized;
// codes widen exactly.
//
// Preconditions (static or checked by the launcher): N % 16 == 0, K % kGroupK == 0,
// 1 <= T <= ActiveTokens <= kTileTokens, and with unmasked columns T == ActiveTokens. Codes and
// BF16 activations are contiguous along K, with 16-byte aligned bases and row strides for
// cp.async; group scales need K % 256 == 0 and an 8-byte aligned base, so every row's piece of a
// group is 8-byte aligned. Element offsets use 64-bit products; the remaining 32-bit indices are
// bounded by the registered N and T.

#include "core/device.h"
#include "ops/common/mma.cuh"
#include "ops/common/memory.cuh"
#include "ops/linear/fp8/fp8_a16_codec.cuh"
#include "ops/linear/fp8/fp8_config.h"
#include "ops/linear/fp8/fp8_output.cuh"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {

template <class Schedule, int Stages, bool GroupScaled>
struct Fp8A16SmallTMmaStaging {
    std::uint8_t codes[Stages][Schedule::kRowsPerCta][Schedule::kGroupK];
    __nv_bfloat16 activations[Stages][Schedule::kKWarps]
                             [Schedule::kTileTokens * Schedule::kTileKPerWarp];
};

template <class Schedule, int Stages>
struct Fp8A16SmallTMmaStaging<Schedule, Stages, true>
    : Fp8A16SmallTMmaStaging<Schedule, Stages, false> {
    std::uint8_t scales[Stages][Schedule::kRowsPerCta][Schedule::kGroupK / 32];
};

template <class Schedule, bool DoubleBuffered, class Scales>
union Fp8A16SmallTMmaSharedStorage {
    static constexpr int kStages = DoubleBuffered ? 2 : 1;

    Fp8A16SmallTMmaStaging<Schedule, kStages, kFp8GroupScaled<Scales>> staging;
    float partial[Schedule::kKWarps * (Schedule::kTileTokens / 8) * 32 * 4];
};

// Storage within the 48 KiB static limit stays static; larger storage is this many bytes of
// opt-in dynamic shared memory, which launch_fp8_a16_small_t_mma provides.
template <class Schedule, bool DoubleBuffered, class Scales>
inline constexpr std::size_t fp8_a16_small_t_mma_dynamic_shared_bytes = [] {
    constexpr std::size_t kBytes =
        sizeof(Fp8A16SmallTMmaSharedStorage<Schedule, DoubleBuffered, Scales>);
    static_assert(kBytes <= 99 * 1024);
    return kBytes > 48 * 1024 ? kBytes : 0;
}();

template <class Schedule, bool DoubleBuffered, class Scales>
__device__ __forceinline__ Fp8A16SmallTMmaSharedStorage<Schedule, DoubleBuffered, Scales>&
fp8_a16_small_t_mma_shared_storage() {
    using Storage = Fp8A16SmallTMmaSharedStorage<Schedule, DoubleBuffered, Scales>;
    if constexpr (fp8_a16_small_t_mma_dynamic_shared_bytes<Schedule, DoubleBuffered, Scales> == 0) {
        __shared__ __align__(16) Storage storage;
        return storage;
    } else {
        extern __shared__ __align__(16) unsigned char fp8_a16_small_t_mma_dynamic_shared[];
        return *reinterpret_cast<Storage*>(fp8_a16_small_t_mma_dynamic_shared);
    }
}

template <class Geometry, int ActiveTokens, class Schedule, class Output, bool MaskedColumns,
          bool DoubleBuffered, class Scales>
__global__
__launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void fp8_a16_small_t_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ weight_codes,
    Scales scales, Output output, int columns) {
    constexpr int kHidden     = Geometry::kInputRows;
    constexpr int kTileK      = Schedule::kTileKPerWarp;
    constexpr int kWarps      = Schedule::kKWarps;
    constexpr int kRowsPerCta = Schedule::kRowsPerCta;
    constexpr int kGroupK     = Schedule::kGroupK;
    constexpr int kGroups     = kHidden / kGroupK;
    constexpr int kTileTokens = Schedule::kTileTokens;
    constexpr int kTokenMmas  = kTileTokens / 8;
    constexpr int kStages = Fp8A16SmallTMmaSharedStorage<Schedule, DoubleBuffered, Scales>::kStages;
    constexpr bool kGroupScaled = kFp8GroupScaled<Scales>;
    constexpr int kScaleBytes   = kGroupK / 32; // one group's scale bytes per row
    static_assert(!kGroupScaled || (kHidden % 256) == 0);
    static_assert((kHidden % kGroupK) == 0);
    static_assert((Geometry::kOutputRows % kRowsPerCta) == 0);
    static_assert(ActiveTokens >= 1 && ActiveTokens <= kTileTokens);
    static_assert((kWarps & 1) == 0);
    constexpr unsigned kMask = 0xffffffffU;

    auto& shared      = fp8_a16_small_t_mma_shared_storage<Schedule, DoubleBuffered, Scales>();
    auto& code_shared = shared.staging.codes;
    auto& x_shared    = shared.staging.activations;

    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int gid          = lane >> 2;
    const int lid          = lane & 3;
    const int row0         = static_cast<int>(blockIdx.x) * kRowsPerCta;
    const int live_columns = MaskedColumns ? columns : ActiveTokens;

    const auto stage_activation = [&](int slot, int group_k0) {
        constexpr auto kActivationCache =
            Schedule::kActivationCache == Fp8A16SmallTMmaCache::Default ? Cache::ca : Cache::cg;
        constexpr bool kPadded =
            Schedule::kActivationStage == Fp8A16SmallTMmaActivationStage::PaddedZero;
        constexpr int kStageTokens = kPadded ? kTileTokens : ActiveTokens;
        constexpr int kItems       = kStageTokens * (kTileK / 8);
        for (int item = lane; item < kItems; item += 32) {
            const int token = item / (kTileK / 8);
            const int k8    = item - token * (kTileK / 8);
            auto* destination =
                &x_shared[slot][warp][token * kTileK + fp8_a16_shared_col_64(token, k8 * 8)];
            if constexpr (!MaskedColumns && (!kPadded || ActiveTokens == kTileTokens)) {
                cp_async<16, kActivationCache>(destination,
                                               x + static_cast<std::int64_t>(token) * kHidden +
                                                   group_k0 + warp * kTileK + k8 * 8);
            } else {
                const int source_token = token < live_columns ? token : 0;
                cp_async_zfill<16, kActivationCache>(
                    destination,
                    x + static_cast<std::int64_t>(source_token) * kHidden + group_k0 +
                        warp * kTileK + k8 * 8,
                    token < live_columns ? 16 : 0);
            }
        }
    };

    const auto stage_codes = [&](int slot, int group_k0) {
        constexpr auto kWeightCache =
            Schedule::kWeightCache == Fp8A16SmallTMmaCache::Default ? Cache::ca : Cache::cg;
#pragma unroll
        for (int row_item = 0; row_item < Schedule::kRowsPerLoaderWarp; ++row_item) {
            const int row = warp * Schedule::kRowsPerLoaderWarp + row_item;
            for (int chunk = lane; chunk < kGroupK / 16; chunk += 32) {
                const int swizzled_chunk = chunk ^ (row & 7);
                cp_async<16, kWeightCache>(&code_shared[slot][row][swizzled_chunk * 16],
                                           weight_codes +
                                               static_cast<std::int64_t>(row0 + row) * kHidden +
                                               group_k0 + chunk * 16);
            }
        }
        if constexpr (kGroupScaled) {
            constexpr int kPieces = kScaleBytes / 8;
            for (int item = lane; item < Schedule::kRowsPerLoaderWarp * kPieces; item += 32) {
                const int row   = warp * Schedule::kRowsPerLoaderWarp + item / kPieces;
                const int piece = item % kPieces;
                cp_async<8>(&shared.staging.scales[slot][row][piece * 8],
                            scales.scales + static_cast<std::int64_t>(row0 + row) * (kHidden / 32) +
                                group_k0 / 32 + piece * 8);
            }
        }
    };

    const int b_row                   = lane & 7;
    const int b_k_offset              = ((lane >> 3) & 1) << 3;
    const int warp_k0                 = warp * kTileK;
    float accumulators[kTokenMmas][4] = {};

    stage_codes(0, 0);
    stage_activation(0, 0);
    cp_commit();
    if constexpr (DoubleBuffered) {
        static_assert(kGroups >= 2);
        stage_codes(1, kGroupK);
        stage_activation(1, kGroupK);
        cp_commit();
    }
    cp_wait<kStages - 1>();
    __syncthreads();

#pragma unroll
    for (int group_index = 0; group_index < kGroups; ++group_index) {
        const int slot = group_index % kStages;
#pragma unroll
        for (int k_step = 0; k_step < kTileK / 16; ++k_step) {
            const int code_col        = k_step * 16 + lid * 2;
            const auto load_code_pair = [&](int row, int col) {
                const int chunk  = (warp_k0 + col) >> 4;
                const int offset = (chunk ^ (row & 7)) * 16 + (col & 15);
                return static_cast<unsigned>(
                    *reinterpret_cast<const std::uint16_t*>(&code_shared[slot][row][offset]));
            };
            unsigned a0 = fp8_e4m3x2_to_bf16x2_bits(load_code_pair(gid, code_col));
            unsigned a1 = fp8_e4m3x2_to_bf16x2_bits(load_code_pair(gid + 8, code_col));
            unsigned a2 = fp8_e4m3x2_to_bf16x2_bits(load_code_pair(gid, code_col + 8));
            unsigned a3 = fp8_e4m3x2_to_bf16x2_bits(load_code_pair(gid + 8, code_col + 8));
            if constexpr (kGroupScaled) {
                // This step's 16 columns lie in group (warp_k0 + 16 k_step) / 32 of the stage.
                const int group           = (warp_k0 + k_step * 16) / 32;
                const std::uint8_t top    = shared.staging.scales[slot][gid][group];
                const std::uint8_t bottom = shared.staging.scales[slot][gid + 8][group];
                a0                        = fp8_scale_bf16x2_bits(a0, top);
                a1                        = fp8_scale_bf16x2_bits(a1, bottom);
                a2                        = fp8_scale_bf16x2_bits(a2, top);
                a3                        = fp8_scale_bf16x2_bits(a3, bottom);
            }
#pragma unroll
            for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                unsigned b0;
                unsigned b1;
                const int row = token_mma * 8 + b_row;
                ldmatrix_x2(
                    b0, b1,
                    smem_addr(
                        &x_shared[slot][warp][row * kTileK + fp8_a16_shared_col_64(
                                                                 row, k_step * 16 + b_k_offset)]));
                mma_bf16(accumulators[token_mma][0], accumulators[token_mma][1],
                         accumulators[token_mma][2], accumulators[token_mma][3], a0, a1, a2, a3, b0,
                         b1);
            }
        }

        if (group_index + 1 < kGroups) {
            __syncthreads();
            const int next_group = group_index + kStages;
            if (next_group < kGroups) {
                stage_codes(slot, next_group * kGroupK);
                stage_activation(slot, next_group * kGroupK);
                cp_commit();
            }
            if constexpr (DoubleBuffered) {
                if (next_group < kGroups) {
                    cp_wait<1>();
                } else {
                    cp_wait<0>();
                }
            } else {
                cp_wait<0>();
            }
            __syncthreads();
        }
    }

    __syncthreads();
    auto* partial = shared.partial;
    if ((warp & 1) != 0) {
#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            store_vec(partial + ((warp * kTokenMmas + token_mma) * 32 + lane) * 4,
                      make_float4(accumulators[token_mma][0], accumulators[token_mma][1],
                                  accumulators[token_mma][2], accumulators[token_mma][3]));
        }
    }
    __syncthreads();

    if ((warp & 1) == 0) {
#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            const float4 partner =
                load_vec<float4>(partial + (((warp + 1) * kTokenMmas + token_mma) * 32 + lane) * 4);
            accumulators[token_mma][0] += partner.x;
            accumulators[token_mma][1] += partner.y;
            accumulators[token_mma][2] += partner.z;
            accumulators[token_mma][3] += partner.w;
            if (warp != 0) {
                store_vec(partial + ((warp * kTokenMmas + token_mma) * 32 + lane) * 4,
                          make_float4(accumulators[token_mma][0], accumulators[token_mma][1],
                                      accumulators[token_mma][2], accumulators[token_mma][3]));
            }
        }
    }
    __syncthreads();

    if (warp == 0) {
        float top_scale    = 1.0f;
        float bottom_scale = 1.0f;
        if constexpr (!kGroupScaled) {
            unsigned lane_scale = 0;
            if (lid < 2) {
                lane_scale = static_cast<unsigned>(reinterpret_cast<const std::uint16_t*>(
                    scales.row_scales)[row0 + gid + lid * 8]);
            }
            const unsigned top_scale_bits    = __shfl_sync(kMask, lane_scale, lane & ~3);
            const unsigned bottom_scale_bits = __shfl_sync(kMask, lane_scale, (lane & ~3) + 1);
            top_scale =
                __bfloat162float(__ushort_as_bfloat16(static_cast<std::uint16_t>(top_scale_bits)));
            bottom_scale = __bfloat162float(
                __ushort_as_bfloat16(static_cast<std::uint16_t>(bottom_scale_bits)));
        }

#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            float4 sum = make_float4(accumulators[token_mma][0], accumulators[token_mma][1],
                                     accumulators[token_mma][2], accumulators[token_mma][3]);
#pragma unroll
            for (int split = 2; split < kWarps; split += 2) {
                const float4 value =
                    load_vec<float4>(partial + ((split * kTokenMmas + token_mma) * 32 + lane) * 4);
                sum.x += value.x;
                sum.y += value.y;
                sum.z += value.z;
                sum.w += value.w;
            }
            const int token0 = token_mma * 8 + 2 * lid;
            if (token0 < live_columns) {
                output.store(row0 + gid, token0, sum.x * top_scale);
                output.store(row0 + gid + 8, token0, sum.z * bottom_scale);
            }
            if (token0 + 1 < live_columns) {
                output.store(row0 + gid, token0 + 1, sum.y * top_scale);
                output.store(row0 + gid + 8, token0 + 1, sum.w * bottom_scale);
            }
        }
    }
}

// Launches fp8_a16_small_t_mma_kernel on `stream` over Geometry::kOutputRows / 16 CTAs. Opt-in
// dynamic storage sets the kernel's dynamic shared-memory limit once per instantiation; the call
// makes no stream operation, so the first launch may occur during CUDA Graph capture. The
// pointers and Output must satisfy the kernel's layout preconditions and remain valid until the
// launch completes. Throws std::invalid_argument for a column count outside the tile, and the
// CUDA error of a failed attribute or launch.
template <class Geometry, int ActiveTokens, class Schedule, class Output, bool MaskedColumns,
          bool DoubleBuffered = false, class Scales>
void launch_fp8_a16_small_t_mma(const __nv_bfloat16* x, const std::uint8_t* weight_codes,
                                Scales scales, const Output& output, int columns,
                                cudaStream_t stream) {
    const bool valid_columns =
        MaskedColumns ? columns >= 1 && columns <= ActiveTokens : columns == ActiveTokens;
    if (!valid_columns) {
        throw std::invalid_argument("fp8 A16 small-T MMA: column count outside the tile");
    }
    constexpr auto kKernel = fp8_a16_small_t_mma_kernel<Geometry, ActiveTokens, Schedule, Output,
                                                        MaskedColumns, DoubleBuffered, Scales>;
    constexpr std::size_t kDynamicBytes =
        fp8_a16_small_t_mma_dynamic_shared_bytes<Schedule, DoubleBuffered, Scales>;
    if constexpr (kDynamicBytes > 0) {
        static const cudaError_t attribute = cudaFuncSetAttribute(
            kKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kDynamicBytes));
        CUDA_CHECK(attribute);
    }
    kKernel<<<Geometry::kOutputRows / Schedule::kRowsPerCta, Schedule::kThreads, kDynamicBytes,
              stream>>>(x, weight_codes, scales, output, columns);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
