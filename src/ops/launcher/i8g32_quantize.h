#pragma once

#include "ninfer/ops/i8g32_activation.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

// x and out are validated by the wrapper (ops/wrapper/i8g32_quantize.cpp).
void i8g32_quantize_launch(const Tensor& x, I8G32Activation& out, cudaStream_t stream);

} // namespace ninfer::ops::detail
