#pragma once

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

// The routing profile uses the overflow-safe FP32 softplus before the square root.
__device__ __forceinline__ float sqrt_softplus_score(float x) {
    return sqrtf(fmaxf(x, 0.0F) + log1pf(expf(-fabsf(x))));
}

} // namespace ninfer::ops::detail
