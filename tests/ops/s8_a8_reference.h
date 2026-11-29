#pragma once

// Test-owned exact references for the GGML_Q5_K weight codec and the I8G32 activation codec. Both
// are written from the format definitions (ggml dequantize_row_q5_K;
// ninfer/ops/i8g32_activation.h), not from the production kernels, and evaluate in FP64 or exact
// IEEE FP32 host arithmetic.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace ninfer::test::ggml_q5k {

inline constexpr int kSuperK     = 256;
inline constexpr int kBlockBytes = 176;

// The exact value of an IEEE binary16 word (finite words only).
inline double half_value(std::uint16_t bits) {
    const int exponent = (bits >> 10) & 0x1F;
    const int mantissa = bits & 0x3FF;
    if (exponent == 0x1F) { throw std::invalid_argument("Q5_K reference: non-finite FP16"); }
    const double magnitude = exponent == 0
                                 ? std::ldexp(static_cast<double>(mantissa), -24)
                                 : std::ldexp(static_cast<double>(1024 + mantissa), exponent - 25);
    return (bits & 0x8000U) != 0 ? -magnitude : magnitude;
}

// sc_j and m_j of sub-block j (ggml get_scale_min_k4) from the twelve packed scale bytes.
inline void scale_min(const std::uint8_t* packed, int j, int& sc, int& m) {
    if (j < 4) {
        sc = packed[j] & 63;
        m  = packed[j + 4] & 63;
    } else {
        sc = (packed[j + 4] & 0xF) | ((packed[j - 4] >> 6) << 4);
        m  = (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4);
    }
}

// The two terms of element l in [0, 256) of one super-block: (d sc) q and dmin m, each exact.
struct Terms {
    double scaled_code;
    double min;
};

inline Terms terms(const std::uint8_t* block, int l) {
    std::uint16_t d_bits    = 0;
    std::uint16_t dmin_bits = 0;
    std::memcpy(&d_bits, block, 2);
    std::memcpy(&dmin_bits, block + 2, 2);
    const int j = l / 32;
    const int i = l % 32;
    int sc      = 0;
    int m       = 0;
    scale_min(block + 4, j, sc, m);
    const int low  = (block[48 + 32 * (j / 2) + i] >> (4 * (j % 2))) & 0xF;
    const int high = (block[16 + i] >> j) & 1;
    const int q    = low | (high << 4);
    return {half_value(d_bits) * sc * q, half_value(dmin_bits) * m};
}

// The normative FP32 value of element l: (d sc) q - (dmin m) is exact in FP64 (both products have
// at most 22 significant bits), so one conversion rounds once.
inline float weight(const std::uint8_t* block, int l) {
    const Terms t = terms(block, l);
    return static_cast<float>(t.scaled_code - t.min);
}

// The decoded row [k] of row-major super-blocks.
inline void decode_row(const std::uint8_t* row, int k, float* out) {
    for (int b = 0; b < k / kSuperK; ++b) {
        for (int l = 0; l < kSuperK; ++l) {
            out[b * kSuperK + l] = weight(row + static_cast<std::size_t>(b) * kBlockBytes, l);
        }
    }
}

// Random super-blocks: uniform scale, high-bit and nibble bytes; d and dmin positive FP16, normal
// in [2^-14, 2^-6) except one block in sixteen, which takes subnormal values.
inline std::vector<std::uint8_t> random_blocks(std::int64_t rows, int blocks_per_row,
                                               std::uint32_t seed) {
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(rows) * blocks_per_row * kBlockBytes);
    std::mt19937_64 rng(seed);
    for (std::size_t offset = 0; offset < bytes.size(); offset += kBlockBytes) {
        std::uint8_t* block = bytes.data() + offset;
        for (int i = 4; i < kBlockBytes; i += 8) {
            const std::uint64_t word = rng();
            std::memcpy(block + i, &word, static_cast<std::size_t>(std::min(8, kBlockBytes - i)));
        }
        const std::uint64_t r = rng();
        const bool subnormal  = (r & 15U) == 0;
        for (int half = 0; half < 2; ++half) {
            const auto mantissa = static_cast<std::uint16_t>((r >> (8 + 16 * half)) & 0x3FFU);
            const auto exponent = static_cast<std::uint16_t>(1 + ((r >> (4 + 4 * half)) & 7U));
            const std::uint16_t bits =
                subnormal ? static_cast<std::uint16_t>(mantissa | 1U)
                          : static_cast<std::uint16_t>((exponent << 10) | mantissa);
            std::memcpy(block + static_cast<std::ptrdiff_t>(2) * half, &bits, 2);
        }
    }
    return bytes;
}

} // namespace ninfer::test::ggml_q5k

namespace ninfer::test::i8g32 {

// A host I8G32 activation in its group-major device storage order with column capacity T: the codes
// of group g, column t at byte (g T + t) 32 and its (scale, scaled_sum) pair at float 2 (g T + t).
struct HostActivation {
    std::int32_t k = 0;
    std::int32_t t = 0;
    std::vector<std::int8_t> codes;
    std::vector<float> params;

    [[nodiscard]] float scale(std::int32_t row, std::int32_t column) const {
        return params[2 * (static_cast<std::size_t>(row / 32) * t + column)];
    }

    // The represented value of row `row` of column `column`.
    [[nodiscard]] double value(std::int32_t row, std::int32_t column) const {
        return static_cast<double>(
                   codes[(static_cast<std::size_t>(row / 32) * t + column) * 32 + row % 32]) *
               static_cast<double>(scale(row, column));
    }
};

// The exact codec of ninfer/ops/i8g32_activation.h over the FP32 values `v` [K,T], in IEEE FP32
// host arithmetic (division and the final product round once each).
inline HostActivation quantize(const std::vector<float>& v, std::int32_t k, std::int32_t t) {
    if (k <= 0 || k % 32 != 0 || t <= 0 || v.size() != static_cast<std::size_t>(k) * t) {
        throw std::invalid_argument("I8G32 reference: invalid [K,T]");
    }
    HostActivation out;
    out.k = k;
    out.t = t;
    out.codes.resize(v.size());
    out.params.resize(static_cast<std::size_t>(k / 32) * t * 2);
    for (std::int32_t column = 0; column < t; ++column) {
        for (std::int32_t group = 0; group < k / 32; ++group) {
            const std::size_t base =
                static_cast<std::size_t>(column) * k + static_cast<std::size_t>(32) * group;
            const std::size_t slot = static_cast<std::size_t>(group) * t + column;
            float amax             = 0.0F;
            for (int i = 0; i < 32; ++i) { amax = std::fmax(amax, std::fabs(v[base + i])); }
            const float scale = amax / 127.0F;
            int sum           = 0;
            for (int i = 0; i < 32; ++i) {
                int code = 0;
                if (scale != 0.0F) {
                    const float quotient = v[base + i] / scale;
                    code                 = static_cast<int>(std::nearbyint(quotient));
                    code                 = std::min(127, std::max(-127, code));
                }
                out.codes[slot * 32 + i] = static_cast<std::int8_t>(code);
                sum += code;
            }
            out.params[2 * slot]     = scale;
            out.params[2 * slot + 1] = scale * static_cast<float>(sum);
        }
    }
    return out;
}

} // namespace ninfer::test::i8g32
