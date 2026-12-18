#pragma once

// ninfer::ops::detail - private launch entry of sqrt_softplus_route; arguments are validated by
// ops/wrapper/sqrt_softplus_route.cpp.

#include "ninfer/ops/sqrt_softplus_route.h"

namespace ninfer::ops::detail {

void sqrt_softplus_route_launch(const Tensor& logits, const Tensor& bias, float route_scale,
                                Tensor& ids, Tensor& weights, const Tensor& positions,
                                std::int32_t experts, cudaStream_t stream);

} // namespace ninfer::ops::detail
