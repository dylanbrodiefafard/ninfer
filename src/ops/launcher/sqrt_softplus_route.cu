#include "ops/launcher/sqrt_softplus_route.h"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/kernel/sqrt_softplus_route.cuh"

namespace ninfer::ops::detail {

void sqrt_softplus_route_launch(const Tensor& logits, const Tensor& bias, float route_scale,
                                Tensor& ids, Tensor& weights, cudaStream_t stream) {
    const std::int32_t columns = logits.ne[1];
    sqrt_softplus_route_kernel<<<static_cast<unsigned>(div_up(columns, kRouteWarpsPerCta)),
                                 kRouteWarpsPerCta * kWarpSize, 0, stream>>>(
        static_cast<const float*>(logits.data), static_cast<const float*>(bias.data), logits.ne[0],
        ids.ne[0], route_scale, columns, static_cast<std::int32_t*>(ids.data),
        static_cast<float*>(weights.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
