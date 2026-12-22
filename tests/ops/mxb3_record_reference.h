#pragma once

// Test-side reference of MXB3_BOOK64 (tensor-formats.md Section 3.8, storage-layouts.md Section
// 8.7): the values of a 105-byte row segment, a random segment and the packer of a 1680-byte chunk,
// each written field by field from those definitions. It shares the book table with the kernels and
// no code. ops/iq_expert_record_reference.h builds whole records from these. Pure host code.

#include "ops/kernel/iq_grids.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>

namespace ninfer::test::iq_record {

inline constexpr int kMxb3SegmentBytes = 105;
inline constexpr int kMxb3ChunkBytes   = 16 * kMxb3SegmentBytes;

// The 3-bit code of weight k (k < 32) of sub-block ib.
inline unsigned mxb3_code(const std::uint8_t* segment, int ib, int k) {
    unsigned code = 0;
    for (int b = 0; b < 3; ++b) {
        const int bit = 3 * k + b;
        code |= ((segment[9 + 12 * ib + bit / 8] >> (bit % 8)) & 1U) << b;
    }
    return code;
}

// The int8 entry of code c of book b.
inline int mxb3_entry(unsigned book, unsigned code) {
    return static_cast<std::int8_t>((ops::iq::kMxb3Books[book] >> (8 * code)) & 0xFFU);
}

// The 256 weights of one segment, exact in double.
inline void mxb3_dequantize_segment(const std::uint8_t* segment, double* y) {
    for (int ib = 0; ib < 8; ++ib) {
        const unsigned descriptor = segment[1 + ib];
        const int exponent        = segment[0] - static_cast<int>(descriptor >> 6) - 131;
        for (int k = 0; k < 32; ++k) {
            *y++ = std::ldexp(mxb3_entry(descriptor & 63U, mxb3_code(segment, ib, k)), exponent);
        }
    }
}

// Uniform descriptors and codes. The base words 122 .. 124 give gate and up sums of O(10) against
// unit activations, as random MXFP4 segments do; one segment in 64 takes the smallest admitted
// words, 8 .. 11, whose row factor is the smallest normal FP32 power of two, and one in 64 a large
// word, 125 .. 127.
inline void mxb3_random_segment(std::mt19937_64& rng, std::uint8_t* segment) {
    for (int i = 1; i < kMxb3SegmentBytes; ++i) { segment[i] = static_cast<std::uint8_t>(rng()); }
    const auto roll = rng() % 64;
    segment[0]      = static_cast<std::uint8_t>(roll == 0   ? 8 + rng() % 4
                                                : roll == 1 ? 125 + rng() % 3
                                                            : 122 + rng() % 3);
}

// One chunk from the segments of its 16 local rows.
inline void mxb3_pack_chunk(const std::uint8_t* const (&rows)[16], std::uint8_t* out) {
    std::memset(out, 0, kMxb3ChunkBytes);
    for (int rho = 0; rho < 16; ++rho) {
        const std::uint8_t* segment = rows[rho];
        const int g                 = rho % 8;
        const int r                 = rho / 8;
        for (int ib = 0; ib < 8; ++ib) {
            for (int k = 0; k < 32; ++k) {
                const int lane      = 4 * g + k / 8;
                const int nibble    = k % 8;
                const unsigned code = mxb3_code(segment, ib, k);
                for (int b = 0; b < 3; ++b) {
                    const bool last  = ib % 4 == 3;
                    const int stream = last ? b : ib % 4;
                    const int bit    = 4 * nibble + (last ? 3 : b);
                    const std::ptrdiff_t byte =
                        std::ptrdiff_t{512} * stream + 16 * lane + 4 * (2 * (ib / 4) + r) + bit / 8;
                    out[byte] =
                        static_cast<std::uint8_t>(out[byte] | (((code >> b) & 1U) << (bit % 8)));
                }
            }
            out[1536 + 16 * g + 8 * r + ib] = segment[1 + ib];
        }
        out[1664 + 2 * g + r] = segment[0];
    }
}

} // namespace ninfer::test::iq_record
