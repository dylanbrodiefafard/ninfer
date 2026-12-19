#pragma once

#include "core/tensor.h"

#include <cstdint>

namespace ninfer::ops::detail {

struct Fp8WeightGeometry {
    std::uint64_t code_plane_bytes;
    std::uint64_t scale_plane_offset;
    std::uint64_t scale_plane_bytes;
    std::uint64_t required_payload_bytes;
};

// Validates a FP8_E4M3FN_ROW_BF16S weight: codes [N,K] at the payload base and BF16 row scales [N]
// at the next 256-byte boundary. Throws std::invalid_argument (or std::overflow_error) naming
// `operation`.
Fp8WeightGeometry validate_fp8_weight(const Weight& weight, const char* operation);

// Validates a FP8_E4M3FN_G32_UE8M0 weight: codes [N,K] at the payload base and UE8M0 scale bytes
// [N,K/32] row-major at the next 256-byte boundary, K a multiple of 256 so every row's scales are
// 8-byte aligned. The scale bytes' range [10,246] is the converter's precondition and is not
// read here. Throws as validate_fp8_weight.
Fp8WeightGeometry validate_mxfp8_weight(const Weight& weight, const char* operation);

} // namespace ninfer::ops::detail
