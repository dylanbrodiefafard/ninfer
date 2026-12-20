#pragma once

// MXFP8 weight x MXFP8 activation Tensor Core GEMM: E4M3 codes on both sides, each with one UE8M0
// byte per row and 32 K, multiplied on the block-scaled MMA (kind::mxf8f6f4, scale_vec::1X) so
// the scales enter the product exactly and no epilogue rescales the FP32 accumulator.
//
// The tile is oriented as in fp8_a8_mma.cuh, [token,K] x [K,output-row], and takes its schedule,
// swizzle and rasterization: a CTA owns kBlockTokens tokens x kBlockRows output rows, its warps a
// kWarpsTokens x kWarpsRows grid of kWarpTokens x kWarpRows sub-tiles, and each warp issues
// kMmaTokens x kMmaRows m16n8k32 MMAs per 32 K. A K tile is 128 columns, so a row's four scale
// bytes for the tile are one 32-bit word, staged in shared memory beside the codes.
//
// Shared memory per stage: activation codes [kBlockTokens][128] and weight codes
// [kBlockRows][128] (16-byte segments XOR-swizzled by row, fp8_mma_shared_byte), then activation
// scale words [kBlockTokens] and weight scale words [kBlockRows]. The epilogue reuses the start of
// shared memory as a BF16 [kBlockTokens][kBlockRows + 8] output tile. Synchronization: cp.async
// groups of whole stages, one __syncthreads before a stage's MMAs and one before it is refilled,
// and one before and after the output tile is staged.

#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/fp8/fp8_a8_mma.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Dynamic shared memory of one CTA of `Schedule`.
template <class Schedule>
inline constexpr int kMxfp8A8SharedBytes =
    Schedule::kStages * (Schedule::kBlockTokens + Schedule::kBlockRows) *
    (Schedule::kBlockK + static_cast<int>(sizeof(std::uint32_t)));

// activation_codes E4M3 [T][K] and activation_scales UE8M0 [T][K/32] (mxfp8_a8_plan.h);
// weight_codes E4M3 [N][K] and weight_scales UE8M0 [N][K/32], the stored MXFP8 planes. FullTokens
// requires T to be a multiple of kBlockTokens; otherwise the last token tile reads zero codes and
// scales past T and stores nothing there. Requires K % 128 == 0 and N % kBlockRows == 0 (static),
// 16-byte-aligned code planes and 4-byte-aligned scale planes (K/32 is a multiple of 4); plane
// offsets are 64-bit.
template <class Geometry, class Schedule, bool FullTokens, class Output>
__global__
__launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void mxfp8_a8_mma_kernel(
    const std::uint8_t* __restrict__ activation_codes,
    const std::uint8_t* __restrict__ activation_scales,
    const std::uint8_t* __restrict__ weight_codes, const std::uint8_t* __restrict__ weight_scales,
    std::int32_t tokens, Output output) {
    constexpr int K       = Geometry::kInputRows;
    constexpr int GROUPS  = K / 32;
    constexpr int TILES_K = K / Schedule::kBlockK;
    constexpr int BM      = Schedule::kBlockTokens;
    constexpr int BN      = Schedule::kBlockRows;
    constexpr int BK      = Schedule::kBlockK;
    constexpr int S       = Schedule::kStages;
    constexpr int THREADS = Schedule::kThreads;
    static_assert(BK == 128, "a row's scale bytes for one K tile are one 32-bit word");
    static_assert((K % BK) == 0 && (Geometry::kOutputRows % BN) == 0);
    static_assert(Schedule::kMmaK == 4);
    static_assert(TILES_K >= S);
    static_assert(kMxfp8A8SharedBytes<Schedule> >=
                  BM * (BN + 8) * static_cast<int>(sizeof(__nv_bfloat16)));

    extern __shared__ __align__(16) unsigned char shared_raw[];
    auto* activation_shared = reinterpret_cast<std::uint8_t*>(shared_raw);
    auto* weight_shared     = activation_shared + S * BM * BK;
    auto* scale_shared      = reinterpret_cast<std::uint32_t*>(weight_shared + S * BN * BK);
    // Stage s holds BM activation words then BN weight words.
    constexpr int SCALE_WORDS = BM + BN;

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int warp_token = warp / Schedule::kWarpsRows;
    const int warp_row   = warp - warp_token * Schedule::kWarpsRows;

    constexpr int row_tiles = Geometry::kOutputRows / BN;
    const int token_tiles   = tokens / BM + static_cast<int>(tokens % BM != 0);
    int row_tile            = 0;
    int token_tile          = 0;
    fp8_mma_tile_coordinates<Schedule>(static_cast<int>(blockIdx.x), row_tiles, token_tiles,
                                       row_tile, token_tile);
    const int row_begin   = row_tile * BN;
    const int token_begin = token_tile * BM;

    auto stage_inputs = [&](int stage, int k_tile) {
        const int k_begin      = k_tile * BK;
        auto* activation_stage = activation_shared + stage * BM * BK;
        auto* weight_stage     = weight_shared + stage * BN * BK;
        auto* scale_stage      = scale_shared + stage * SCALE_WORDS;

#pragma unroll 1
        for (int task = tid; task < BM * Schedule::kSegmentsPerRow; task += THREADS) {
            const int row             = task / Schedule::kSegmentsPerRow;
            const int logical_segment = task - row * Schedule::kSegmentsPerRow;
            const int logical_byte    = logical_segment * 16;
            auto* destination =
                activation_stage + row * BK + fp8_mma_shared_byte<Schedule>(row, logical_byte);
            const int token  = token_begin + row;
            const bool valid = FullTokens || token < tokens;
            cp_async_zfill<16, Schedule::kActivationCache>(
                destination,
                activation_codes + static_cast<std::int64_t>(valid ? token : 0) * K + k_begin +
                    logical_byte,
                valid ? 16 : 0);
        }

#pragma unroll 1
        for (int task = tid; task < BN * Schedule::kSegmentsPerRow; task += THREADS) {
            const int row             = task / Schedule::kSegmentsPerRow;
            const int logical_segment = task - row * Schedule::kSegmentsPerRow;
            const int logical_byte    = logical_segment * 16;
            cp_async<16, Schedule::kWeightCache>(
                weight_stage + row * BK + fp8_mma_shared_byte<Schedule>(row, logical_byte),
                weight_codes + static_cast<std::int64_t>(row_begin + row) * K + k_begin +
                    logical_byte);
        }

        // A row's four scale bytes of this K tile, groups 4 k_tile .. 4 k_tile + 3.
        for (int row = tid; row < SCALE_WORDS; row += THREADS) {
            if (row < BM) {
                const int token  = token_begin + row;
                const bool valid = FullTokens || token < tokens;
                cp_async_zfill<4>(scale_stage + row,
                                  activation_scales +
                                      static_cast<std::int64_t>(valid ? token : 0) * GROUPS +
                                      k_tile * 4,
                                  valid ? 4 : 0);
            } else {
                cp_async<4>(scale_stage + row,
                            weight_scales +
                                static_cast<std::int64_t>(row_begin + row - BM) * GROUPS +
                                k_tile * 4);
            }
        }
    };

#pragma unroll
    for (int stage = 0; stage < S; ++stage) {
        stage_inputs(stage, stage);
        cp_commit();
    }

    float accumulators[Schedule::kMmaTokens][Schedule::kMmaRows][4] = {};
    const int a_matrix                                              = lane >> 3;
    const int a_row_offset  = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_column_byte = (a_matrix >> 1) * 16;
    const int b_row_offset  = lane & 7;
    const int b_column_byte = ((lane >> 3) & 1) * 16;
    // The A row and B column whose scale this lane supplies (mma_mxfp8_e4m3).
    const int a_scale_row = ((lane & 1) << 3) | (lane >> 2);
    const int b_scale_row = lane >> 2;

#pragma unroll 1
    for (int k_tile = 0; k_tile < TILES_K; ++k_tile) {
        const int stage = k_tile % S;
        if (k_tile + S <= TILES_K) {
            cp_wait<S - 1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const std::uint8_t* activation_stage = activation_shared + stage * BM * BK;
        const std::uint8_t* weight_stage     = weight_shared + stage * BN * BK;
        const std::uint32_t* scale_stage     = scale_shared + stage * SCALE_WORDS;
        std::uint32_t a_scales[Schedule::kMmaTokens];
        std::uint32_t b_scales[Schedule::kMmaRows];
#pragma unroll
        for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token) {
            a_scales[mma_token] =
                scale_stage[warp_token * Schedule::kWarpTokens + mma_token * 16 + a_scale_row];
        }
#pragma unroll
        for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row) {
            b_scales[mma_row] =
                scale_stage[BM + warp_row * Schedule::kWarpRows + mma_row * 8 + b_scale_row];
        }

        auto load_fragments = [&](int k_step, unsigned (&a_fragments)[Schedule::kMmaTokens][4],
                                  unsigned (&b_fragments)[Schedule::kMmaRows][2]) {
#pragma unroll
            for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token) {
                const int row = warp_token * Schedule::kWarpTokens + mma_token * 16 + a_row_offset;
                ldmatrix_x4(
                    a_fragments[mma_token][0], a_fragments[mma_token][1], a_fragments[mma_token][2],
                    a_fragments[mma_token][3],
                    smem_addr(activation_stage + row * BK +
                              fp8_mma_shared_byte<Schedule>(row, k_step * 32 + a_column_byte)));
            }
#pragma unroll
            for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row) {
                const int row = warp_row * Schedule::kWarpRows + mma_row * 8 + b_row_offset;
                ldmatrix_x2(
                    b_fragments[mma_row][0], b_fragments[mma_row][1],
                    smem_addr(weight_stage + row * BK +
                              fp8_mma_shared_byte<Schedule>(row, k_step * 32 + b_column_byte)));
            }
        };

        // Fragments of step k_step + 1 load while step k_step's MMAs issue; step s takes byte s of
        // each scale word.
        unsigned a_fragments[2][Schedule::kMmaTokens][4];
        unsigned b_fragments[2][Schedule::kMmaRows][2];
        load_fragments(0, a_fragments[0], b_fragments[0]);
#pragma unroll
        for (int k_step = 0; k_step < Schedule::kMmaK; ++k_step) {
            const int slot = k_step & 1;
            if (k_step + 1 < Schedule::kMmaK) {
                load_fragments(k_step + 1, a_fragments[slot ^ 1], b_fragments[slot ^ 1]);
            }
#pragma unroll
            for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token) {
#pragma unroll
                for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row) {
                    mma_mxfp8_e4m3(
                        accumulators[mma_token][mma_row][0], accumulators[mma_token][mma_row][1],
                        accumulators[mma_token][mma_row][2], accumulators[mma_token][mma_row][3],
                        a_fragments[slot][mma_token][0], a_fragments[slot][mma_token][1],
                        a_fragments[slot][mma_token][2], a_fragments[slot][mma_token][3],
                        b_fragments[slot][mma_row][0], b_fragments[slot][mma_row][1],
                        a_scales[mma_token] >> (8 * k_step), b_scales[mma_row] >> (8 * k_step));
                }
            }
        }

        __syncthreads();
        const int next_k_tile = k_tile + S;
        if (next_k_tile < TILES_K) {
            stage_inputs(stage, next_k_tile);
            cp_commit();
        }
    }

    // Accumulator element (token lane / 4 [+ 8], rows 2 (lane % 4) and + 1) of each MMA, rounded
    // to BF16 into the shared output tile, then stored as 16-byte row vectors per token.
    const int accumulator_token = lane >> 2;
    const int accumulator_row   = 2 * (lane & 3);
    constexpr int output_stride = BN + 8;
    auto* shared_output         = reinterpret_cast<__nv_bfloat16*>(shared_raw);
#pragma unroll
    for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token) {
        const int local_token0 =
            warp_token * Schedule::kWarpTokens + mma_token * 16 + accumulator_token;
#pragma unroll
        for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row) {
            const int local_row = warp_row * Schedule::kWarpRows + mma_row * 8 + accumulator_row;
            const float* value  = accumulators[mma_token][mma_row];
            *reinterpret_cast<__nv_bfloat162*>(shared_output + local_token0 * output_stride +
                                               local_row) =
                __floats2bfloat162_rn(value[0], value[1]);
            *reinterpret_cast<__nv_bfloat162*>(shared_output + (local_token0 + 8) * output_stride +
                                               local_row) =
                __floats2bfloat162_rn(value[2], value[3]);
        }
    }
    __syncthreads();

    constexpr int vectors_per_token = BN / 8;
    for (int task = tid; task < BM * vectors_per_token; task += THREADS) {
        const int token_local = task / vectors_per_token;
        const int row_vector  = task - token_local * vectors_per_token;
        const int token       = token_begin + token_local;
        if (FullTokens || token < tokens) {
            output.store_vector(
                row_begin + row_vector * 8, token,
                load_vec<uint4>(shared_output + token_local * output_stride + row_vector * 8));
        }
    }
}

} // namespace ninfer::ops::detail
