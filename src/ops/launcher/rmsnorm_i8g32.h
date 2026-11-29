#pragma once

// ninfer::ops::detail - private launch entry of rmsnorm_i8g32; arguments are validated by
// ops/wrapper/rmsnorm_i8g32.cpp.

#include "ninfer/ops/i8g32_activation.h"

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void rmsnorm_i8g32_launch(const Tensor& x, const Tensor& weight, float eps, I8G32Activation* i8g32,
                          Tensor* bf16, cudaStream_t stream);

} // namespace ninfer::ops::detail
