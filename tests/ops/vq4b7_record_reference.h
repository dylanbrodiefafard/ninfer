#pragma once

// Test-side reference of VQ4B7_BOOK16 (tensor-formats.md Section 3.10, storage-layouts.md Section
// 8.9): the values of a 65-byte row segment, a random segment and the packer of a 1040-byte chunk,
// each written field by field from those definitions, with the plane's book table as an argument.
// ops/iq_expert_record_reference.h builds whole records from these. Pure host code.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>

namespace ninfer::test::iq_record {

inline constexpr int kVq4b7SegmentBytes = 65;
inline constexpr int kVq4b7ChunkBytes   = 16 * kVq4b7SegmentBytes;
inline constexpr int kVq4b7TableBytes   = 4096;

// The 7-bit code of weights 4 m .. 4 m + 3 (m < 8) of sub-block ib.
inline unsigned vq4b7_code(const std::uint8_t* segment, int ib, int m) {
    unsigned code = 0;
    for (int b = 0; b < 7; ++b) {
        const int bit = 7 * m + b;
        code |= ((segment[9 + 7 * ib + bit / 8] >> (bit % 8)) & 1U) << b;
    }
    return code;
}

// Weight j (j < 4) of a code times its descriptor's level, before the row factor; byte
// 256 b + 4 i + j of the table is the int8 weight j of entry i of book b.
inline int vq4b7_product(const std::uint8_t* table, unsigned descriptor, unsigned code, int j) {
    const int byte = table[256 * (descriptor % 16) + 4 * (code % 64) + static_cast<unsigned>(j)];
    int value      = byte < 128 ? byte : byte - 256;
    if (code >= 64) { value = -1 - value; }
    if ((descriptor & 16U) != 0 && j >= 2) { value = -1 - value; }
    if ((descriptor & 32U) != 0 && j % 2 == 1) { value = -1 - value; }
    return value * static_cast<int>(5 + descriptor / 64);
}

// The 256 weights of one segment under a plane's book table, exact in double.
inline void vq4b7_dequantize_segment(const std::uint8_t* segment, const std::uint8_t* table,
                                     double* y) {
    const double scale = std::ldexp(1.0 + (segment[0] % 8) / 8.0, segment[0] / 8 - 32);
    for (int ib = 0; ib < 8; ++ib) {
        const unsigned descriptor = segment[1 + ib];
        for (int k = 0; k < 32; ++k) {
            const unsigned code = vq4b7_code(segment, ib, k / 4);
            *y++                = vq4b7_product(table, descriptor, code, k % 4) * scale;
        }
    }
}

// Books of uniform int8 values, every one of them valid.
inline void vq4b7_random_table(std::mt19937_64& rng, std::uint8_t* table) {
    for (int i = 0; i < kVq4b7TableBytes; ++i) { table[i] = static_cast<std::uint8_t>(rng()); }
}

// Uniform descriptors and codes. With such books the base bytes 176 .. 191 (scales 2^-10 .. 2^-8)
// give weights of the size of random MXFP4 segments; one segment in 64 takes one of the eight
// smallest bases and one in 64 a larger one.
inline void vq4b7_random_segment(std::mt19937_64& rng, std::uint8_t* segment) {
    for (int i = 1; i < kVq4b7SegmentBytes; ++i) { segment[i] = static_cast<std::uint8_t>(rng()); }
    const auto roll = rng() % 64;
    segment[0]      = static_cast<std::uint8_t>(roll == 0   ? rng() % 8
                                                : roll == 1 ? 192 + rng() % 16
                                                            : 176 + rng() % 16);
}

// One chunk from the segments of its 16 local rows.
inline void vq4b7_pack_chunk(const std::uint8_t* const (&rows)[16], std::uint8_t* out) {
    std::memset(out, 0, kVq4b7ChunkBytes);
    for (int rho = 0; rho < 16; ++rho) {
        const std::uint8_t* segment = rows[rho];
        const int g                 = rho % 8;
        const int r                 = rho / 8;
        for (int ib = 0; ib < 8; ++ib) {
            for (int m = 0; m < 8; ++m) {
                const int lane      = 4 * g + m / 2;
                const int n         = 2 * ib + m % 2;
                const unsigned code = vq4b7_code(segment, ib, m);
                for (int b = 0; b < 7; ++b) {
                    const int u     = (7 * n + b) / 32;
                    const int bit   = (7 * n + b) % 32;
                    const int piece = u < 2    ? 16 * lane + 4 * (2 * u + r)
                                      : u == 2 ? 512 + 8 * lane + 4 * r
                                               : 768 + 4 * lane + 2 * r;
                    const int byte  = piece + bit / 8;
                    out[byte] =
                        static_cast<std::uint8_t>(out[byte] | (((code >> b) & 1U) << (bit % 8)));
                }
            }
            out[896 + 16 * g + 8 * r + ib] = segment[1 + ib];
        }
        out[1024 + 2 * g + r] = segment[0];
    }
}

} // namespace ninfer::test::iq_record
