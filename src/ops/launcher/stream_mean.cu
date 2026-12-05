// Implements: include/ninfer/ops/stream_mean.h
#include "ops/launcher/stream_mean.h"

#include "core/device.h"
#include "ops/kernel/stream_mean.cuh"

#include "ninfer/ops/stream_mean.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

template <int kHidden>
void launch(const Tensor& residual, Tensor& out, cudaStream_t stream) {
    const auto tokens = static_cast<unsigned int>(residual.ne[2]);
    stream_mean_kernel<kHidden><<<tokens, kHidden / kStreamMeanVector, 0, stream>>>(
        static_cast<const uint4*>(residual.data), static_cast<__nv_bfloat16*>(out.data),
        out.nb[1] / static_cast<std::int64_t>(sizeof(__nv_bfloat16)));
}

} // namespace

void stream_mean_launch(const Tensor& residual, Tensor& out, cudaStream_t stream) {
    if (residual.ne[0] == kFlashNextStreamMeanHidden) {
        launch<kFlashNextStreamMeanHidden>(residual, out, stream);
    } else if (residual.ne[0] == kQwen4StreamMeanHidden) {
        launch<kQwen4StreamMeanHidden>(residual, out, stream);
    } else {
        throw std::logic_error("stream_mean: unregistered hidden width reached the launcher");
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
