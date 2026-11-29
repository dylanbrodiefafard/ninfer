#pragma once

// Comparison of a produced state row against the FP64 value it encodes, for Ops whose codec input
// is itself computed (the row norms and rotations): the bytes must be the codec of the FP64 value
// except where that value lies within `tolerance` (relative) of a rounding boundary of the code or
// of the block scale, where the neighbouring code is also accepted.

#include "ops/sparse_mqa_reference.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>

namespace ninfer::test::sparse_mqa {

inline constexpr double kCodecBoundaryTolerance = 0x1p-17;

// True when `got` is the rounding of q or, with q within tolerance of their midpoint, an adjacent
// code of it.
template <class Round>
bool code_matches(double q, double got, Round round) {
    const double want = round(q);
    if (got == want) { return true; }
    const double midpoint = 0.5 * (got + want);
    return round(midpoint + 0.25 * (got - want)) == got &&
           std::fabs(q - midpoint) <= kCodecBoundaryTolerance * std::max(std::fabs(q), 0x1p-9);
}

// True when a power-of-two scale byte matches the block maximum: equal to the codec's choice for
// the FP64 maximum, or off by one exponent with the maximum within tolerance of the boundary.
inline bool pow2_scale_matches(double amax, double divisor, double floor_value, std::uint8_t got) {
    const double v     = std::max(amax, floor_value) / divisor;
    const double e     = std::ceil(std::log2(v));
    const double got_e = static_cast<double>(got) - 127.0;
    if (got_e == e) { return true; }
    const double boundary = std::exp2(std::round(std::log2(v)));
    return std::fabs(got_e - e) == 1.0 &&
           std::fabs(v - boundary) <= kCodecBoundaryTolerance * boundary;
}

// E4M3_UE8M0_G32 row of 512 values. Returns the number of failures (0 or 1) and reports one.
inline int check_swa_row(const double* value, const std::uint8_t* row, const std::string& label) {
    for (int b = 0; b < 16; ++b) {
        double amax = 0.0;
        for (int i = 0; i < 32; ++i) { amax = std::max(amax, std::fabs(value[32 * b + i])); }
        if (!pow2_scale_matches(amax, 448.0, 1e-4, row[512 + b])) {
            std::cerr << label << ": block " << b << " scale byte " << int(row[512 + b])
                      << " does not match amax " << amax << '\n';
            return 1;
        }
        const double s = ue8m0_value(row[512 + b]);
        for (int i = 0; i < 32; ++i) {
            const int e    = 32 * b + i;
            const double q = std::clamp(value[e] / s, -448.0, 448.0);
            if (!code_matches(q, e4m3_value(row[e]), round_e4m3)) {
                std::cerr << label << ": element " << e << " code " << e4m3_value(row[e])
                          << " for value " << q << " (scale " << s << ")\n";
                return 1;
            }
        }
    }
    return 0;
}

// E2M1_E4M3_G16 row of 512 values.
inline int check_main_row(const double* value, const std::uint8_t* row, const std::string& label) {
    for (int b = 0; b < 32; ++b) {
        double amax = 0.0;
        for (int i = 0; i < 16; ++i) { amax = std::max(amax, std::fabs(value[16 * b + i])); }
        const double want_s = std::max(amax, 6.0 * 0x1p-9) / 6.0;
        const double s      = e4m3_value(row[256 + b]);
        if (!code_matches(want_s, s, round_e4m3)) {
            std::cerr << label << ": block " << b << " scale " << s << " for " << want_s << '\n';
            return 1;
        }
        for (int i = 0; i < 16; ++i) {
            const int e      = 16 * b + i;
            const double q   = std::clamp(value[e] / s, -6.0, 6.0);
            const double got = e2m1_value(static_cast<std::uint8_t>(row[e / 2] >> (4 * (e % 2))));
            if (!code_matches(q, got, round_e2m1)) {
                std::cerr << label << ": element " << e << " code " << got << " for value " << q
                          << '\n';
                return 1;
            }
        }
    }
    return 0;
}

// E2M1_UE8M0_G32 row of 128 values.
inline int check_mxfp4_row(const double* value, const std::uint8_t* codes,
                           const std::uint8_t* scales, const std::string& label) {
    for (int b = 0; b < 4; ++b) {
        double amax = 0.0;
        for (int i = 0; i < 32; ++i) { amax = std::max(amax, std::fabs(value[32 * b + i])); }
        if (!pow2_scale_matches(amax, 6.0, 6.0 * 0x1p-126, scales[b])) {
            std::cerr << label << ": block " << b << " scale byte " << int(scales[b])
                      << " does not match amax " << amax << '\n';
            return 1;
        }
        const double s = ue8m0_value(scales[b]);
        for (int i = 0; i < 32; ++i) {
            const int e      = 32 * b + i;
            const double q   = std::clamp(value[e] / s, -6.0, 6.0);
            const double got = e2m1_value(static_cast<std::uint8_t>(codes[e / 2] >> (4 * (e % 2))));
            if (!code_matches(q, got, round_e2m1)) {
                std::cerr << label << ": element " << e << " code " << got << " for value " << q
                          << '\n';
                return 1;
            }
        }
    }
    return 0;
}

} // namespace ninfer::test::sparse_mqa
