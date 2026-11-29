#include "ops/launcher/i8g32_quantize.h"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/kernel/i8g32_quantize.cuh"

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr int kBlock   = 256;
constexpr int kGridCap = 4096;

} // namespace

void i8g32_quantize_launch(const Tensor& x, I8G32Activation& out, cudaStream_t stream) {
    const std::int64_t groups = x.numel() / kI8G32GroupRows;
    const std::int64_t blocks = std::clamp<std::int64_t>(
        div_up(groups * 4, static_cast<std::int64_t>(kBlock)), 1, kGridCap);
    i8g32_quantize_kernel<<<static_cast<int>(blocks), kBlock, 0, stream>>>(
        static_cast<const uint4*>(x.data), static_cast<uint2*>(out.codes.data),
        static_cast<float2*>(out.group_params.data), groups, x.ne[0] / kI8G32GroupRows,
        out.codes.nb[2] / kI8G32GroupRows);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
