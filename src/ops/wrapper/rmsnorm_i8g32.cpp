// ninfer::ops - rmsnorm_i8g32 wrapper: public contract validation.
#include "ninfer/ops/rmsnorm.h"

#include "ops/common/i8g32_activation_check.h"
#include "ops/launcher/rmsnorm_i8g32.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

[[noreturn]] void fail(const char* what) {
    throw std::invalid_argument(std::string("rmsnorm_i8g32: ") + what);
}

bool aligned16(const void* pointer) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) % 16) == 0;
}

struct Range {
    std::uintptr_t begin;
    std::uintptr_t end;
};

Range range(const void* data, std::size_t bytes) {
    const auto begin = reinterpret_cast<std::uintptr_t>(data);
    return {begin, begin + bytes};
}

// The extent of a strided activation plane (a column slice spans from its first group's first
// column to its last group's last column).
Range plane_range(const Tensor& plane) {
    return range(plane.data,
                 static_cast<std::size_t>(plane.nb[2]) * static_cast<std::size_t>(plane.ne[2] - 1) +
                     static_cast<std::size_t>(plane.nb[1]) * static_cast<std::size_t>(plane.ne[1]));
}

bool overlap(Range a, Range b) { return a.begin < b.end && b.begin < a.end; }

} // namespace

void rmsnorm_i8g32(const Tensor& x, const Tensor& weight, float eps, I8G32Activation* i8g32,
                   Tensor* bf16, cudaStream_t stream) {
    const std::int32_t dim = x.ne[0];
    if (x.dtype != DType::FP32 || x.ne[2] != 1 || x.ne[3] != 1 || dim < 256 || dim > 8192 ||
        dim % 256 != 0 || x.ne[1] <= 0 || !x.is_contiguous() || !aligned16(x.data)) {
        fail("x must be contiguous 16-byte-aligned FP32 [D,T], D a multiple of 256 in [256, 8192]");
    }
    if (weight.dtype != DType::FP32 || weight.ne[0] != dim || weight.numel() != dim ||
        !weight.is_contiguous() || !aligned16(weight.data)) {
        fail("weight must be contiguous 16-byte-aligned FP32 [D]");
    }
    if (!(eps > 0.0F) || !std::isfinite(eps)) { fail("eps must be positive and finite"); }
    if (i8g32 == nullptr && bf16 == nullptr) { fail("at least one output is required"); }
    const Range inputs[2] = {range(x.data, x.bytes()), range(weight.data, weight.bytes())};
    Range outputs[3]      = {};
    int output_count      = 0;
    if (i8g32 != nullptr) {
        if (detail::validate_i8g32_activation(*i8g32, dim, "rmsnorm_i8g32") != x.ne[1]) {
            fail("the I8G32 output must have the columns of x");
        }
        outputs[output_count++] = plane_range(i8g32->codes);
        outputs[output_count++] = plane_range(i8g32->group_params);
    }
    if (bf16 != nullptr) {
        if (bf16->dtype != DType::BF16 || bf16->ne[0] != dim || bf16->ne[1] != x.ne[1] ||
            bf16->ne[2] != 1 || bf16->ne[3] != 1 || !bf16->is_contiguous() ||
            !aligned16(bf16->data)) {
            fail("bf16 must be contiguous 16-byte-aligned BF16 [D,T]");
        }
        outputs[output_count++] = range(bf16->data, bf16->bytes());
    }
    for (int i = 0; i < output_count; ++i) {
        for (const Range in : inputs) {
            if (overlap(outputs[i], in)) { fail("an output overlaps an input"); }
        }
        for (int j = i + 1; j < output_count; ++j) {
            if (overlap(outputs[i], outputs[j])) { fail("outputs overlap"); }
        }
    }
    detail::rmsnorm_i8g32_launch(x, weight, eps, i8g32, bf16, stream);
}

} // namespace ninfer::ops
