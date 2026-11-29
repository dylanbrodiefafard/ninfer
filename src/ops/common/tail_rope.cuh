#pragma once

// ninfer::ops::detail - the trailing-64 interleaved rotary embedding of the sparse MQA Ops
// (TailRope in include/ninfer/ops/sparse_mqa.h): the host frequency table and the device angle.

#include "ninfer/ops/sparse_mqa.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace ninfer::ops::detail {

inline constexpr int kTailRopeDims  = 64;
inline constexpr int kTailRopePairs = kTailRopeDims / 2;

// The 32 pair frequencies f_j in FP64, passed to kernels by value.
struct TailRopeFreqs {
    double f[kTailRopePairs];
};

[[nodiscard]] inline TailRopeFreqs tail_rope_freqs(TailRope rope) {
    TailRopeFreqs out{};
    const double base = rope == TailRope::Theta10000 ? 10000.0 : 160000.0;
    for (int j = 0; j < kTailRopePairs; ++j) {
        out.f[j] = std::pow(base, -static_cast<double>(2 * j) / kTailRopeDims);
    }
    if (rope == TailRope::Theta10000) { return out; }
    constexpr double kFactor   = 16.0;
    constexpr double kOriginal = 65536.0;
    const auto corrected       = [base](double rotations) {
        return kTailRopeDims * std::log(kOriginal / (rotations * 2.0 * std::numbers::pi)) /
               (2.0 * std::log(base));
    };
    const double low  = std::max(std::floor(corrected(32.0)), 0.0);
    const double high = std::min(std::ceil(corrected(1.0)), static_cast<double>(kTailRopeDims - 1));
    for (int j = 0; j < kTailRopePairs; ++j) {
        const double ramp = std::clamp((j - low) / std::max(high - low, 1e-3), 0.0, 1.0);
        out.f[j]          = out.f[j] / kFactor * ramp + out.f[j] * (1.0 - ramp);
    }
    return out;
}

#if defined(__CUDACC__)
// cos and sin of position * f_pair: the angle is formed and reduced modulo 2 pi in FP64, then
// evaluated in FP32.
__device__ __forceinline__ void tail_rope_cos_sin(const TailRopeFreqs& freqs, int position,
                                                  int pair, float& cosine, float& sine) {
    constexpr double kTwoPi        = 6.283185307179586476925286766559;
    constexpr double kInverseTwoPi = 0.15915494309189533576888376337251;
    const double angle             = static_cast<double>(position) * freqs.f[pair];
    const double reduced           = fma(-kTwoPi, rint(angle * kInverseTwoPi), angle);
    sincosf(static_cast<float>(reduced), &sine, &cosine);
}
#endif

} // namespace ninfer::ops::detail
