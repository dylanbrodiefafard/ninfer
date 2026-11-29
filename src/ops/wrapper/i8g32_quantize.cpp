// ninfer::ops - i8g32_quantize wrapper: public contract validation.
#include "ninfer/ops/i8g32_activation.h"

#include "ops/common/i8g32_activation_check.h"
#include "ops/launcher/i8g32_quantize.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {

void i8g32_quantize(const Tensor& x, I8G32Activation& out, cudaStream_t stream) {
    if ((x.dtype != DType::BF16 && x.dtype != DType::FP32) || x.ne[2] != 1 || x.ne[3] != 1 ||
        x.ne[0] <= 0 || x.ne[1] <= 0) {
        throw std::invalid_argument("i8g32_quantize: x must be BF16 or FP32 [K,T]");
    }
    if (!x.is_contiguous() || x.data == nullptr ||
        (reinterpret_cast<std::uintptr_t>(x.data) % 16) != 0) {
        throw std::invalid_argument("i8g32_quantize: x must be contiguous, non-null and 16-byte "
                                    "aligned");
    }
    if (detail::validate_i8g32_activation(out, x.ne[0], "i8g32_quantize") != x.ne[1]) {
        throw std::invalid_argument("i8g32_quantize: out must have the columns of x");
    }
    detail::i8g32_quantize_launch(x, out, stream);
}

} // namespace ninfer::ops
