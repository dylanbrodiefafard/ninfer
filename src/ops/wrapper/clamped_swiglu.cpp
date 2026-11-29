// ninfer::ops - clamped_swiglu_i8g32 wrapper: public contract validation.
#include "ninfer/ops/clamped_swiglu.h"

#include "ops/common/i8g32_activation_check.h"
#include "ops/launcher/i8g32_quantize.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {

void clamped_swiglu_i8g32(const Tensor& gate, const Tensor& up, I8G32Activation& out,
                          cudaStream_t stream) {
    for (const Tensor* t : {&gate, &up}) {
        if (t->dtype != DType::FP32 || t->ne[2] != 1 || t->ne[3] != 1 || t->ne[0] <= 0 ||
            t->ne[1] <= 0 || !t->is_contiguous() || t->data == nullptr ||
            (reinterpret_cast<std::uintptr_t>(t->data) % 16) != 0) {
            throw std::invalid_argument("clamped_swiglu_i8g32: gate and up must be contiguous, "
                                        "16-byte-aligned FP32 [I,T]");
        }
    }
    if (gate.ne[0] != up.ne[0] || gate.ne[1] != up.ne[1]) {
        throw std::invalid_argument("clamped_swiglu_i8g32: gate and up shapes differ");
    }
    const auto* g = static_cast<const std::byte*>(gate.data);
    const auto* u = static_cast<const std::byte*>(up.data);
    if (g < u + up.bytes() && u < g + gate.bytes()) {
        throw std::invalid_argument("clamped_swiglu_i8g32: gate and up overlap");
    }
    if (detail::validate_i8g32_activation(out, gate.ne[0], "clamped_swiglu_i8g32") != gate.ne[1]) {
        throw std::invalid_argument("clamped_swiglu_i8g32: out must have the columns of gate");
    }
    detail::clamped_swiglu_i8g32_launch(gate, up, out, stream);
}

} // namespace ninfer::ops
