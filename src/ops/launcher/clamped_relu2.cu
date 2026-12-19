// ninfer::ops - clamped_relu2 kernel (ninfer/ops/clamped_relu2.h).
#include "ops/launcher/clamped_relu2.h"

#include "core/device.h"
#include "ops/common/math.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr int kThreads = 256;
// Enough CTAs to fill the GPU several times over; larger tensors take a grid-stride loop.
constexpr std::int64_t kMaxBlocks = 4096;

// Grid-stride over 16-byte words: each thread updates whole words of 8 BF16 values in place. Every
// word has one owning thread; no shared memory or synchronization.
__global__ void __launch_bounds__(kThreads) clamped_relu2_kernel(uint4* x, std::int64_t words) {
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * kThreads;
    for (std::int64_t word = static_cast<std::int64_t>(blockIdx.x) * kThreads + threadIdx.x;
         word < words; word += stride) {
        uint4 packed = x[word];
        auto* pairs  = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 values = __bfloat1622float2(pairs[i]);
            pairs[i] = __floats2bfloat162_rn(clamped_relu2(values.x), clamped_relu2(values.y));
        }
        x[word] = packed;
    }
}

} // namespace

void clamped_relu2_launch(std::uint16_t* x, std::int64_t words, cudaStream_t stream) {
    const auto blocks =
        static_cast<unsigned>(std::min(kMaxBlocks, (words + kThreads - 1) / kThreads));
    clamped_relu2_kernel<<<blocks, kThreads, 0, stream>>>(reinterpret_cast<uint4*>(x), words);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
