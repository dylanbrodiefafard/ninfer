#pragma once

// ninfer::ops - Engram IQ4_NL rows to their exact I8G32 activation (engram_activation,
// engram_activation_gather; include/ninfer/ops/engram.h).
//
// Mapping: one thread per IQ4_NL block (= one 32-row group of the activation), grid-stride over
// the T * 192 blocks of the call, block index b of column t at t * 192 + b. A thread reads the
// block's 18 bytes as nine 16-bit words (rows are only 2-byte aligned: 144-byte rows of 18-byte
// blocks), writes its 32 codes as two 16-byte stores and its (scale, scaled_sum) pair. No shared
// memory.

#include "ninfer/ops/engram.h"

#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kIq4nlBlockBytes    = 18;
inline constexpr int kEngramGroupsPerRow = kEngramRowDim / 32;
inline constexpr int kEngramGroups       = kEngramRowsPerColumn * kEngramGroupsPerRow; // 192

// Converts one IQ4_NL block (2-byte aligned) into its 32 int8 codes and returns d.
__device__ __forceinline__ float iq4nl_block_codes(const std::uint8_t* block,
                                                   std::uint32_t (&codes)[8], int& code_sum) {
    // kvalues {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113} as
    // signed bytes, looked up with a byte permute (an indexed table would live in local memory).
    const auto value = [](std::uint32_t index) {
        const std::uint32_t byte = index < 8U ? __byte_perm(0xBFAD9881U, 0xF6EADDCFU, index)
                                              : __byte_perm(0x26190D01U, 0x71594535U, index & 7U);
        return static_cast<int>(static_cast<std::int8_t>(byte & 0xFFU));
    };
    const auto* words     = reinterpret_cast<const std::uint16_t*>(block);
    const float d         = __half2float(__ushort_as_half(words[0]));
    std::uint32_t low[4]  = {};
    std::uint32_t high[4] = {};
    code_sum              = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const std::uint32_t pair = words[1 + w]; // qs bytes 2 w and 2 w + 1
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int j              = 2 * w + b;
            const std::uint32_t byte = (pair >> (8 * b)) & 0xFFU;
            const int lo             = value(byte & 15U);
            const int hi             = value(byte >> 4);
            code_sum += lo + hi;
            low[j / 4] |= (static_cast<std::uint32_t>(lo) & 0xFFU) << (8 * (j % 4));
            high[j / 4] |= (static_cast<std::uint32_t>(hi) & 0xFFU) << (8 * (j % 4));
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        codes[i]     = low[i];
        codes[4 + i] = high[i];
    }
    return d;
}

// Rows: staged (row_ids null; column t's rows at rows + t * column_stride) or gathered (row i of
// column t at table + row_ids[t * 24 + i] * 144).
__global__ void engram_activation_kernel(const std::uint8_t* __restrict__ rows,
                                         std::int64_t column_stride,
                                         const std::int64_t* __restrict__ row_ids,
                                         std::int32_t columns, std::uint8_t* __restrict__ codes,
                                         float2* __restrict__ params, std::int64_t capacity) {
    const std::int64_t total  = static_cast<std::int64_t>(columns) * kEngramGroups;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t item = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         item < total; item += stride) {
        const std::int64_t column = item / kEngramGroups;
        const int group           = static_cast<int>(item % kEngramGroups);
        const int row             = group / kEngramGroupsPerRow;
        const int block           = group % kEngramGroupsPerRow;
        const std::uint8_t* source =
            row_ids == nullptr
                ? rows + column * column_stride + row * kEngramRowBytes
                : rows + row_ids[column * kEngramRowsPerColumn + row] * kEngramRowBytes;
        std::uint32_t packed[8];
        int code_sum  = 0;
        const float d = iq4nl_block_codes(source + block * kIq4nlBlockBytes, packed, code_sum);
        const std::int64_t slot = static_cast<std::int64_t>(group) * capacity + column;
        auto* out               = reinterpret_cast<uint4*>(codes + slot * 32);
        out[0]                  = make_uint4(packed[0], packed[1], packed[2], packed[3]);
        out[1]                  = make_uint4(packed[4], packed[5], packed[6], packed[7]);
        // |code_sum| <= 32 * 127 is exact in FP32, so the product rounds once.
        params[slot] = make_float2(d, __fmul_rn(d, static_cast<float>(code_sum)));
    }
}

} // namespace ninfer::ops
