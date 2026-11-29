#pragma once

// Host oracles of the sparse MQA state codecs, rotary embedding and row layouts
// (include/ninfer/ops/kv_state_codec.h, include/ninfer/ops/sparse_mqa.h), written from the codec
// definitions of tools/reference/deepseek_v4_1_flash/state_codecs.py and forward.py. They share no
// code with the device implementation.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numbers>
#include <vector>

namespace ninfer::test::sparse_mqa {

inline constexpr int kSwaBytes   = 528;
inline constexpr int kMainBytes  = 288;
inline constexpr int kIndexCodes = 64;

// ---- element formats ---------------------------------------------------------------------------

// E4M3 FN rounding of a finite double to nearest, ties to even, saturating at 448.
inline double round_e4m3(double x) {
    const double a = std::fabs(x);
    if (a == 0.0) { return std::copysign(0.0, x); }
    const double e       = std::floor(std::log2(a));
    const double quantum = std::exp2(std::max(e, -6.0) - 3.0);
    const double r       = std::nearbyint(a / quantum) * quantum; // round half to even
    return std::copysign(std::min(r, 448.0), x);
}

// The FN E4M3 byte of an E4M3 value (sign of the value, including -0).
inline std::uint8_t e4m3_byte(double v) {
    const std::uint8_t sign = std::signbit(v) ? 0x80 : 0x00;
    const double a          = std::fabs(v);
    if (a < 0x1p-6) { return static_cast<std::uint8_t>(sign | static_cast<int>(a / 0x1p-9)); }
    const int e = static_cast<int>(std::floor(std::log2(a)));
    const int m = static_cast<int>(std::lround((a / std::exp2(e) - 1.0) * 8.0));
    return static_cast<std::uint8_t>(sign | ((e + 7) << 3) | m);
}

inline double e4m3_value(std::uint8_t b) {
    const int e    = (b >> 3) & 0xF;
    const int m    = b & 7;
    const double a = e == 0 ? m * 0x1p-9 : (1.0 + m / 8.0) * std::exp2(e - 7);
    return (b & 0x80) != 0 ? -a : a;
}

// E2M1 rounding of |x| <= 6 to nearest, ties to even (tie to the even magnitude index).
inline double round_e2m1(double x) {
    const double a       = std::fabs(x);
    const double quantum = a < 2.0 ? 0.5 : (a < 4.0 ? 1.0 : 2.0);
    const double r       = std::nearbyint(a / quantum) * quantum;
    return std::copysign(std::min(r, 6.0), x);
}

inline std::uint8_t e2m1_nibble(double v) {
    static constexpr std::array<double, 8> kValues = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double a                                 = std::fabs(v);
    std::uint8_t index                             = 0;
    for (std::uint8_t i = 0; i < 8; ++i) {
        if (kValues[i] == a) { index = i; }
    }
    return static_cast<std::uint8_t>(index | (std::signbit(v) ? 8 : 0));
}

inline double e2m1_value(std::uint8_t nibble) {
    static constexpr std::array<double, 8> kValues = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double a                                 = kValues[nibble & 7];
    return (nibble & 8) != 0 ? -a : a;
}

// 2^ceil2(v) by the reference's IEEE bit rule, as the UE8M0 byte.
inline std::uint8_t ceil_pow2_byte(float v) {
    const auto bits = std::bit_cast<std::uint32_t>(v);
    return static_cast<std::uint8_t>(((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0 ? 1 : 0));
}

inline double ue8m0_value(std::uint8_t b) { return std::exp2(static_cast<int>(b) - 127); }

// ---- row codecs (input: the FP32 values of the row) --------------------------------------------

// E4M3_UE8M0_G32, 512 elements -> 528 bytes.
inline void encode_swa_row(const float* x, std::uint8_t* row) {
    for (int b = 0; b < 16; ++b) {
        float amax = 0.0F;
        for (int i = 0; i < 32; ++i) { amax = std::max(amax, std::fabs(x[32 * b + i])); }
        amax                  = std::max(amax, 1e-4F);
        const float product   = amax * (1.0F / 448.0F);
        const std::uint8_t sb = ceil_pow2_byte(product);
        const double s        = ue8m0_value(sb);
        for (int i = 0; i < 32; ++i) {
            const double q  = std::clamp(static_cast<double>(x[32 * b + i]) / s, -448.0, 448.0);
            row[32 * b + i] = e4m3_byte(round_e4m3(q));
        }
        row[512 + b] = sb;
    }
}

inline void decode_swa_row(const std::uint8_t* row, double* out) {
    for (int i = 0; i < 512; ++i) { out[i] = e4m3_value(row[i]) * ue8m0_value(row[512 + i / 32]); }
}

// E2M1_E4M3_G16, 512 elements -> 288 bytes.
inline void encode_main_row(const float* x, std::uint8_t* row) {
    std::memset(row, 0, 256);
    for (int b = 0; b < 32; ++b) {
        float amax = 0.0F;
        for (int i = 0; i < 16; ++i) { amax = std::max(amax, std::fabs(x[16 * b + i])); }
        amax                 = std::max(amax, 6.0F * 0x1p-9F);
        const float quotient = amax / 6.0F;
        const double s       = round_e4m3(quotient);
        for (int i = 0; i < 16; ++i) {
            const float q32 = x[16 * b + i] / static_cast<float>(s);
            const double q  = std::clamp(static_cast<double>(q32), -6.0, 6.0);
            const int e     = 16 * b + i;
            row[e / 2] |= static_cast<std::uint8_t>(e2m1_nibble(round_e2m1(q)) << (4 * (e % 2)));
        }
        row[256 + b] = e4m3_byte(s);
    }
}

inline void decode_main_row(const std::uint8_t* row, double* out) {
    for (int e = 0; e < 512; ++e) {
        out[e] = e2m1_value(static_cast<std::uint8_t>(row[e / 2] >> (4 * (e % 2)))) *
                 e4m3_value(row[256 + e / 16]);
    }
}

// E2M1_UE8M0_G32, 128 elements -> 64 code bytes and 4 scale bytes.
inline void encode_mxfp4_row(const float* x, std::uint8_t* codes, std::uint8_t* scales) {
    std::memset(codes, 0, 64);
    for (int b = 0; b < 4; ++b) {
        float amax = 0.0F;
        for (int i = 0; i < 32; ++i) { amax = std::max(amax, std::fabs(x[32 * b + i])); }
        amax                  = std::max(amax, 6.0F * 0x1p-126F);
        const std::uint8_t sb = ceil_pow2_byte(amax * (1.0F / 6.0F));
        const double s        = ue8m0_value(sb);
        for (int i = 0; i < 32; ++i) {
            const double q = std::clamp(static_cast<double>(x[32 * b + i]) / s, -6.0, 6.0);
            const int e    = 32 * b + i;
            codes[e / 2] |= static_cast<std::uint8_t>(e2m1_nibble(round_e2m1(q)) << (4 * (e % 2)));
        }
        scales[b] = sb;
    }
}

inline void decode_mxfp4_row(const std::uint8_t* codes, const std::uint8_t* scales, double* out) {
    for (int e = 0; e < 128; ++e) {
        out[e] = e2m1_value(static_cast<std::uint8_t>(codes[e / 2] >> (4 * (e % 2)))) *
                 ue8m0_value(scales[e / 32]);
    }
}

// ---- rotary embedding --------------------------------------------------------------------------

// Pair frequencies of forward.py rope_freqs: yarn = false is theta 10000 without YaRN.
inline std::array<double, 32> rope_freqs(bool yarn) {
    std::array<double, 32> f{};
    const double base = yarn ? 160000.0 : 10000.0;
    for (int j = 0; j < 32; ++j) { f[j] = std::pow(base, -(2.0 * j) / 64.0); }
    if (!yarn) { return f; }
    const auto corrected = [&](double rotations) {
        return 64.0 * std::log(65536.0 / (rotations * 2.0 * std::numbers::pi)) /
               (2.0 * std::log(base));
    };
    const double low  = std::max(std::floor(corrected(32.0)), 0.0);
    const double high = std::min(std::ceil(corrected(1.0)), 63.0);
    for (int j = 0; j < 32; ++j) {
        const double ramp = std::clamp((j - low) / std::max(high - low, 1e-3), 0.0, 1.0);
        f[j]              = f[j] / 16.0 * ramp + f[j] * (1.0 - ramp);
    }
    return f;
}

// Rotates the trailing 64 of the `dim` values at `position` (inverse: by -angle).
inline void rope(double* x, int dim, double position, const std::array<double, 32>& f,
                 bool inverse = false) {
    double* tail = x + dim - 64;
    for (std::size_t j = 0; j < 32; ++j) {
        const double angle = (inverse ? -1.0 : 1.0) * position * f[j];
        const double c     = std::cos(angle);
        const double s     = std::sin(angle);
        const double a     = tail[2 * j];
        const double b     = tail[2 * j + 1];
        tail[2 * j]        = a * c - b * s;
        tail[2 * j + 1]    = a * s + b * c;
    }
}

inline void rmsnorm(double* x, int dim, const float* weight) {
    double squares = 0.0;
    for (int i = 0; i < dim; ++i) { squares += x[i] * x[i]; }
    const double scale = 1.0 / std::sqrt(squares / dim + 1e-20);
    for (int i = 0; i < dim; ++i) { x[i] = x[i] * scale * weight[i]; }
}

} // namespace ninfer::test::sparse_mqa
