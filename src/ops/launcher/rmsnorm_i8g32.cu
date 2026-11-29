#include "ops/launcher/rmsnorm_i8g32.h"

#include "core/device.h"
#include "ops/kernel/rmsnorm_i8g32.cuh"

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr std::int32_t kGridCap = 4096;

} // namespace

void rmsnorm_i8g32_launch(const Tensor& x, const Tensor& weight, float eps, I8G32Activation* i8g32,
                          Tensor* bf16, cudaStream_t stream) {
    const std::int32_t dim     = x.ne[0];
    const std::int32_t columns = x.ne[1];
    rmsnorm_i8g32_kernel<<<static_cast<unsigned>(std::min(columns, kGridCap)),
                           static_cast<unsigned>(dim / 8), 0, stream>>>(
        static_cast<const float*>(x.data), static_cast<const float*>(weight.data), eps, dim,
        columns, i8g32 != nullptr ? static_cast<std::uint8_t*>(i8g32->codes.data) : nullptr,
        i8g32 != nullptr ? static_cast<float2*>(i8g32->group_params.data) : nullptr,
        i8g32 != nullptr ? i8g32->codes.nb[2] / kI8G32GroupRows : 0,
        bf16 != nullptr ? static_cast<__nv_bfloat16*>(bf16->data) : nullptr);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
