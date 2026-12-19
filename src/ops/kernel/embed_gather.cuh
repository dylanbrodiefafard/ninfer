#pragma once

#include "ops/common/ggml_q5k.cuh"
#include "ops/common/math.h"

// ninfer::ops - embedding kernels. Only the selected rows are copied, widened or decoded into
// contiguous output columns.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr std::int32_t kEmbedGatherW8Group     = 32;
inline constexpr std::int32_t kEmbedGatherW8TextD     = 5120;
inline constexpr std::int32_t kEmbedGatherW8RowVector = 16;
inline constexpr std::int32_t kEmbedGatherW8TextThreads =
    kEmbedGatherW8TextD / kEmbedGatherW8RowVector;

// FP8 row-scaled gather of D-wide rows: grid T * BlocksPerToken, block Threads. Block b serves
// token b / BlocksPerToken and decodes one contiguous D / BlocksPerToken slice of its row, four
// codes per 32-bit load; thread 0 publishes the row id and BF16 scale through shared memory.
// Requires 4-byte-aligned code rows and output columns (D % 4 == 0 and aligned bases).
template <int D, int BlocksPerToken, int Threads>
__launch_bounds__(Threads) __global__
    void embed_gather_fp8_kernel(const std::int32_t* ids, const std::uint8_t* codes,
                                 const __nv_bfloat16* scales, __nv_bfloat16* out) {
    static_assert(D % BlocksPerToken == 0);
    constexpr int kValuesPerBlock = D / BlocksPerToken;
    static_assert(kValuesPerBlock % 4 == 0);
    constexpr int kWordsPerBlock = kValuesPerBlock / 4;

    const int token = static_cast<int>(blockIdx.x) / BlocksPerToken;
    const int split = static_cast<int>(blockIdx.x) - token * BlocksPerToken;
    __shared__ int row;
    __shared__ float scale;
    if (threadIdx.x == 0) {
        row   = ids[token];
        scale = __bfloat162float(scales[row]);
    }
    __syncthreads();

    const int split_offset = split * kValuesPerBlock;
    const auto* code_row   = codes + static_cast<std::int64_t>(row) * D;
    auto* output_column    = out + static_cast<std::int64_t>(token) * D;
    for (int word_index = static_cast<int>(threadIdx.x); word_index < kWordsPerBlock;
         word_index += Threads) {
        const int offset    = split_offset + word_index * 4;
        const unsigned word = *reinterpret_cast<const unsigned*>(code_row + offset);
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            __nv_fp8x2_e4m3 values;
            values.__x           = static_cast<std::uint16_t>(word >> (pair * 16));
            const float2 decoded = static_cast<float2>(values);
            reinterpret_cast<__nv_bfloat162*>(output_column + offset + pair * 2)[0] =
                __floats2bfloat162_rn(decoded.x * scale, decoded.y * scale);
        }
    }
}

__global__ void embed_gather_dense_kernel(const std::int32_t* ids, const __nv_bfloat16* table,
                                          __nv_bfloat16* out, std::int32_t d, std::int32_t T) {
    const std::int64_t n      = static_cast<std::int64_t>(d) * T;
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < n; i += stride) {
        const std::int32_t t = static_cast<std::int32_t>(i / d);
        const std::int32_t k = static_cast<std::int32_t>(i - static_cast<std::int64_t>(t) * d);
        out[i]               = table[static_cast<std::int64_t>(ids[t]) * d + k];
    }
}

// One block per token and eight consecutive BF16 words per thread. The 16-byte loads coalesce
// reads from mapped host memory. Widening by zero extension of the significand is exact for
// every bit pattern, including signed zero and NaN payloads. No shared memory or barriers.
// Both planes must be 16-byte aligned, and D must be a multiple of eight.
template <int D>
__global__ void embed_gather_dense_f32_kernel(const std::int32_t* ids, const std::uint16_t* table,
                                              float* out) {
    static_assert(D % 8 == 0);
    const auto token = static_cast<std::int32_t>(blockIdx.x);
    const auto* row =
        reinterpret_cast<const uint4*>(table + static_cast<std::int64_t>(ids[token]) * D);
    auto* column = reinterpret_cast<uint4*>(out + static_cast<std::int64_t>(token) * D);
    for (unsigned int i = threadIdx.x; i < D / 8; i += blockDim.x) {
        const uint4 packed = row[i];
        column[2 * i]      = make_uint4(packed.x << 16U, packed.x & 0xffff0000U, packed.y << 16U,
                                        packed.y & 0xffff0000U);
        column[2 * i + 1]  = make_uint4(packed.z << 16U, packed.z & 0xffff0000U, packed.w << 16U,
                                        packed.w & 0xffff0000U);
    }
}

__global__ void embed_gather_w8_kernel(const std::int32_t* ids, const std::uint8_t* codes,
                                       const std::uint8_t* scales, __nv_bfloat16* out,
                                       std::int32_t d, std::int32_t T, std::int32_t padded_d) {
    const std::int32_t kg     = padded_d / kEmbedGatherW8Group;
    const std::int64_t n      = static_cast<std::int64_t>(d) * T;
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < n; i += stride) {
        const std::int32_t t    = static_cast<std::int32_t>(i / d);
        const std::int32_t k    = static_cast<std::int32_t>(i - static_cast<std::int64_t>(t) * d);
        const std::int32_t row  = ids[t];
        const std::int32_t g    = k / kEmbedGatherW8Group;
        const std::int32_t lane = k - g * kEmbedGatherW8Group;
        const std::int64_t group_index = static_cast<std::int64_t>(row) * kg + g;
        const std::uint16_t scale_bits =
            static_cast<std::uint16_t>(scales[group_index * 2]) |
            static_cast<std::uint16_t>(static_cast<std::uint16_t>(scales[group_index * 2 + 1])
                                       << 8);
        const float scale = __half2float(__ushort_as_half(scale_bits));
        const auto code = static_cast<std::int8_t>(codes[group_index * kEmbedGatherW8Group + lane]);
        out[i]          = __float2bfloat16(static_cast<float>(code) * scale);
    }
}

// One block per token; each thread decodes 16 consecutive codes of one group with one 16-byte
// code load and one scale load. A warp reads 512 contiguous code bytes, which keeps request
// counts low when the table is pinned host memory read over PCIe.
__launch_bounds__(kEmbedGatherW8TextThreads) __global__
    void embed_gather_w8_row_5120_kernel(const std::int32_t* ids, const std::uint8_t* codes,
                                         const std::uint8_t* scales, __nv_bfloat16* out) {
    static_assert(kEmbedGatherW8Group % kEmbedGatherW8RowVector == 0);
    constexpr int kGroups  = kEmbedGatherW8TextD / kEmbedGatherW8Group;
    const int tid          = static_cast<int>(threadIdx.x);
    const int t            = static_cast<int>(blockIdx.x);
    const std::int64_t row = ids[t];
    const int k            = tid * kEmbedGatherW8RowVector;

    const uint4 packed = *reinterpret_cast<const uint4*>(codes + row * kEmbedGatherW8TextD + k);
    const std::uint16_t scale_bits = *reinterpret_cast<const std::uint16_t*>(
        scales + (row * kGroups + k / kEmbedGatherW8Group) * 2);
    const float scale = __half2float(__ushort_as_half(scale_bits));

    const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    __nv_bfloat162 pairs[8];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const int shift     = pair * 16;
            const auto q0       = static_cast<std::int8_t>((words[w] >> shift) & 0xffu);
            const auto q1       = static_cast<std::int8_t>((words[w] >> (shift + 8)) & 0xffu);
            pairs[w * 2 + pair] = __floats2bfloat162_rn(static_cast<float>(q0) * scale,
                                                        static_cast<float>(q1) * scale);
        }
    }
    auto* dst =
        reinterpret_cast<uint4*>(out + static_cast<std::int64_t>(t) * kEmbedGatherW8TextD + k);
    dst[0] = *reinterpret_cast<const uint4*>(&pairs[0]);
    dst[1] = *reinterpret_cast<const uint4*>(&pairs[4]);
}

inline constexpr std::int32_t kEmbedGatherQ5kTextD   = 5120;
inline constexpr std::int32_t kEmbedGatherQ5kThreads = 256;
inline constexpr std::int32_t kEmbedGatherQ5kRowBytes =
    kEmbedGatherQ5kTextD / detail::kGgmlQ5kSuperK * detail::kGgmlQ5kBlockBytes;

// GGML_Q5_K gather of 5120-wide rows into FP32: grid T, block 256. The block copies its row's 20
// super-blocks (3520 bytes, 16-byte aligned because rows are whole 176-byte blocks) into shared
// memory with one 16-byte load per thread, which keeps reads from a mapped host table in whole
// PCIe requests; one __syncthreads() publishes it. Thread l then decodes element l of every
// super-block b to out[b * 256 + l], so each store instruction writes 256 consecutive floats. The
// value is the FP32 rounding of (d sc) q - (dmin m): d sc q is exact, so one FMA rounds once.
__launch_bounds__(kEmbedGatherQ5kThreads) __global__
    void embed_gather_q5k_row_5120_kernel(const std::int32_t* ids, const std::uint8_t* blocks,
                                          float* out) {
    constexpr int kVectors = kEmbedGatherQ5kRowBytes / 16;
    __shared__ uint4 row[kVectors];
    const int token    = static_cast<int>(blockIdx.x);
    const int l        = static_cast<int>(threadIdx.x);
    const auto* source = reinterpret_cast<const uint4*>(
        blocks + static_cast<std::int64_t>(ids[token]) * kEmbedGatherQ5kRowBytes);
    if (l < kVectors) { row[l] = source[l]; }
    __syncthreads();

    const auto* bytes = reinterpret_cast<const std::uint8_t*>(row);
    const int j       = l / 32; // sub-block
    const int lane    = l % 32; // weight within the sub-block
    float* column     = out + static_cast<std::int64_t>(token) * kEmbedGatherQ5kTextD;
#pragma unroll 4
    for (int b = 0; b < kEmbedGatherQ5kTextD / detail::kGgmlQ5kSuperK; ++b) {
        const std::uint8_t* block = bytes + b * detail::kGgmlQ5kBlockBytes;
        std::uint32_t sc          = 0;
        std::uint32_t m           = 0;
        detail::ggml_q5k_scale_min([&](int i) { return static_cast<std::uint32_t>(block[4 + i]); },
                                   j, sc, m);
        const std::uint32_t low =
            (block[detail::kGgmlQ5kQsOffset + 32 * (j / 2) + lane] >> (4 * (j % 2))) & 0xFU;
        const std::uint32_t high = (block[detail::kGgmlQ5kQhOffset + lane] >> j) & 1U;
        const float d =
            detail::ggml_q5k_half(block[0] | (static_cast<std::uint32_t>(block[1]) << 8));
        const float dmin =
            detail::ggml_q5k_half(block[2] | (static_cast<std::uint32_t>(block[3]) << 8));
        column[b * detail::kGgmlQ5kSuperK + l] =
            __fmaf_rn(d * static_cast<float>(sc), static_cast<float>(low | (high << 4)),
                      -(dmin * static_cast<float>(m)));
    }
}

} // namespace ninfer::ops
