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

template <I8G32ProducerLaunch Launch = I8G32ProducerLaunch::Ordered, class Source>
void produce(const Source& source, std::int64_t elements, std::int32_t rows, I8G32Activation& out,
             cudaStream_t stream) {
    const std::int64_t groups = elements / kI8G32GroupRows;
    const std::int64_t blocks = std::clamp<std::int64_t>(
        div_up(groups * 4, static_cast<std::int64_t>(kBlock)), 1, kGridCap);
    i8g32_produce_kernel<Launch><<<static_cast<int>(blocks), kBlock, 0, stream>>>(
        source, static_cast<uint2*>(out.codes.data), static_cast<float2*>(out.group_params.data),
        groups, rows / kI8G32GroupRows, out.codes.nb[2] / kI8G32GroupRows);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void i8g32_quantize_launch(const Tensor& x, I8G32Activation& out, cudaStream_t stream) {
    if (x.dtype == DType::BF16) {
        produce(I8G32Bf16Source{static_cast<const uint4*>(x.data)}, x.numel(), x.ne[0], out,
                stream);
    } else {
        produce(I8G32Fp32Source{static_cast<const float4*>(x.data)}, x.numel(), x.ne[0], out,
                stream);
    }
}

void clamped_swiglu_i8g32_launch(const Tensor& gate, const Tensor& up, I8G32Activation& out,
                                 cudaStream_t stream) {
    produce<I8G32ProducerLaunch::TriggerDependents>(
        I8G32ClampedSwigluSource{static_cast<const float4*>(gate.data),
                                 static_cast<const float4*>(up.data)},
        gate.numel(), gate.ne[0], out, stream);
}

} // namespace ninfer::ops::detail
