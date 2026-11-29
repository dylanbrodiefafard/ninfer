#pragma once

// ninfer::ops::detail - host validation of an I8G32Activation at an Op boundary
// (include/ninfer/ops/i8g32_activation.h).

#include "ninfer/ops/i8g32_activation.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {

// Requires the storage of ninfer/ops/i8g32_activation.h for `input_rows` rows: codes I8
// [32, T, input_rows / 32] with strides {1, 32, codes nb[2]} and group_params FP32
// [2, T, input_rows / 32] with strides {4, 8, params nb[2]}, both group strides covering T
// columns and describing the same column capacity, codes 32-byte aligned (whole columns of a
// group) and group parameters 8-byte aligned (whole (scale, scaled_sum) pairs). Returns T. Throws
// std::invalid_argument naming `op` on any mismatch.
inline std::int32_t validate_i8g32_activation(const I8G32Activation& activation,
                                              std::int32_t input_rows, const char* op) {
    const Tensor& codes  = activation.codes;
    const Tensor& params = activation.group_params;
    const auto fail      = [op](const char* what) {
        throw std::invalid_argument(std::string(op) + ": I8G32 activation " + what);
    };
    if (codes.dtype != DType::I8 || params.dtype != DType::FP32) {
        fail("must be I8 codes with FP32 group parameters");
    }
    if (input_rows <= 0 || (input_rows % kI8G32GroupRows) != 0) {
        fail("input rows must be a positive multiple of 32");
    }
    const std::int32_t groups = input_rows / kI8G32GroupRows;
    const std::int32_t tokens = codes.ne[1];
    if (codes.ne[0] != kI8G32GroupRows || tokens <= 0 || codes.ne[2] != groups ||
        codes.ne[3] != 1 || params.ne[0] != 2 || params.ne[1] != tokens || params.ne[2] != groups ||
        params.ne[3] != 1) {
        fail("must be codes [32, T, K/32] and group parameters [2, T, K/32]");
    }
    const std::int64_t capacity = codes.nb[2] / kI8G32GroupRows;
    if (codes.nb[0] != 1 || codes.nb[1] != kI8G32GroupRows || params.nb[0] != 4 ||
        params.nb[1] != 8 || codes.nb[2] % kI8G32GroupRows != 0 || capacity < tokens ||
        params.nb[2] != capacity * 8) {
        fail("strides must be group-major with one column capacity");
    }
    if (codes.data == nullptr || params.data == nullptr) { fail("data must be non-null"); }
    if ((reinterpret_cast<std::uintptr_t>(codes.data) % 32) != 0 ||
        (reinterpret_cast<std::uintptr_t>(params.data) % 8) != 0) {
        fail("codes must be 32-byte and group parameters 8-byte aligned");
    }
    return tokens;
}

} // namespace ninfer::ops::detail
