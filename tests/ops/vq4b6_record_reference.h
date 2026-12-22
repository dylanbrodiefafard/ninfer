#pragma once

// Test-side reference of VQ4B6_BOOK32 (tensor-formats.md Section 3.9, storage-layouts.md Section
// 8.8): the values of a 57-byte row segment, a random segment and the packer of a 912-byte chunk,
// each written field by field from those definitions, with the plane's book table as an argument.
// ops/iq_expert_record_reference.h builds whole records from these. Pure host code.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>

namespace ninfer::test::iq_record {

inline constexpr int kVq4b6SegmentBytes = 57;
inline constexpr int kVq4b6ChunkBytes   = 16 * kVq4b6SegmentBytes;
inline constexpr int kVq4b6TableBytes   = 4096;

// The 6-bit code of weights 4 m .. 4 m + 3 (m < 8) of sub-block ib.
inline unsigned vq4b6_code(const std::uint8_t* segment, int ib, int m) {
    unsigned code = 0;
    for (int b = 0; b < 6; ++b) {
        const int bit = 6 * m + b;
        code |= ((segment[9 + 6 * ib + bit / 8] >> (bit % 8)) & 1U) << b;
    }
    return code;
}

// Weight j (j < 4) of a code of book b, before its scales; byte 128 b + 4 i + j of the table is the
// int8 weight j of entry i.
inline int vq4b6_value(const std::uint8_t* table, unsigned book, unsigned code, int j) {
    const int byte  = table[128 * book + 4 * (code % 32) + static_cast<unsigned>(j)];
    const int value = byte < 128 ? byte : byte - 256;
    return code >= 32 ? -1 - value : value;
}

// The 256 weights of one segment under a plane's book table, exact in double.
inline void vq4b6_dequantize_segment(const std::uint8_t* segment, const std::uint8_t* table,
                                     double* y) {
    const double scale = std::ldexp(1.0 + (segment[0] % 8) / 8.0, segment[0] / 8 - 32);
    for (int ib = 0; ib < 8; ++ib) {
        const unsigned descriptor = segment[1 + ib];
        const int level           = 7 + static_cast<int>(descriptor >> 5);
        for (int k = 0; k < 32; ++k) {
            const unsigned code = vq4b6_code(segment, ib, k / 4);
            *y++                = vq4b6_value(table, descriptor % 32, code, k % 4) * level * scale;
        }
    }
}

// Books of uniform int8 values, every one of them valid.
inline void vq4b6_random_table(std::mt19937_64& rng, std::uint8_t* table) {
    for (int i = 0; i < kVq4b6TableBytes; ++i) { table[i] = static_cast<std::uint8_t>(rng()); }
}

// Uniform descriptors and codes. With such books the base bytes 168 .. 183 (scales 2^-11 .. 2^-9)
// give weights of the size of random MXFP4 segments; one segment in 64 takes one of the eight
// smallest bases and one in 64 a larger one.
inline void vq4b6_random_segment(std::mt19937_64& rng, std::uint8_t* segment) {
    for (int i = 1; i < kVq4b6SegmentBytes; ++i) { segment[i] = static_cast<std::uint8_t>(rng()); }
    const auto roll = rng() % 64;
    segment[0]      = static_cast<std::uint8_t>(roll == 0   ? rng() % 8
                                                : roll == 1 ? 184 + rng() % 16
                                                            : 168 + rng() % 16);
}

// One chunk from the segments of its 16 local rows.
inline void vq4b6_pack_chunk(const std::uint8_t* const (&rows)[16], std::uint8_t* out) {
    std::memset(out, 0, kVq4b6ChunkBytes);
    for (int rho = 0; rho < 16; ++rho) {
        const std::uint8_t* segment = rows[rho];
        const int g                 = rho % 8;
        const int r                 = rho / 8;
        for (int ib = 0; ib < 8; ++ib) {
            for (int m = 0; m < 8; ++m) {
                const int lane      = 4 * g + m / 2;
                const int n         = 2 * ib + m % 2;
                const unsigned code = vq4b6_code(segment, ib, m);
                for (int b = 0; b < 6; ++b) {
                    const int u    = n < 15 ? n / 5 : b / 2;
                    const int bit  = n < 15 ? 6 * (n % 5) + b : 30 + b % 2;
                    const int word = u < 2 ? 16 * lane + 4 * (2 * u + r) : 512 + 8 * lane + 4 * r;
                    const int byte = word + bit / 8;
                    out[byte] =
                        static_cast<std::uint8_t>(out[byte] | (((code >> b) & 1U) << (bit % 8)));
                }
            }
            out[768 + 16 * g + 8 * r + ib] = segment[1 + ib];
        }
        out[896 + 2 * g + r] = segment[0];
    }
}

} // namespace ninfer::test::iq_record
