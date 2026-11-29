#pragma once

#include "ninfer/ops/i8g32_activation.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

// Arguments are validated by the wrappers (ops/wrapper/i8g32_quantize.cpp and
// ops/wrapper/clamped_swiglu.cpp).
void i8g32_quantize_launch(const Tensor& x, I8G32Activation& out, cudaStream_t stream);
void clamped_swiglu_i8g32_launch(const Tensor& gate, const Tensor& up, I8G32Activation& out,
                                 cudaStream_t stream);

} // namespace ninfer::ops::detail
