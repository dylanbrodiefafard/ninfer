#pragma once

#include <bit>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIP__)
#    define NINFER_BF16_HD __host__ __device__ __forceinline__
#else
#    define NINFER_BF16_HD inline
#endif

namespace ninfer::ops::detail {

// The BF16 bits of an FP32 value: round to nearest even, overflow to infinity, and a NaN for every
// NaN. The integer addition alone would carry a NaN whose upper mantissa bits are all set into the
// sign bit and return a zero; memory that reads as ones and NVIDIA's own NaN are such values.
NINFER_BF16_HD std::uint16_t bf16_round_nan(float value) {
    const auto bits    = std::bit_cast<std::uint32_t>(value);
    const auto rounded = static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16) & 1U)) >> 16);
    return value != value ? std::uint16_t{0x7FC0} : rounded;
}

} // namespace ninfer::ops::detail

#undef NINFER_BF16_HD
