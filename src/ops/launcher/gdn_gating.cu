// ninfer::ops - gdn_gating launcher: grid/block/stream configuration + kernel launch.
#include "ops/launcher/gdn_gating.h"

#include "ops/common/math.h"
#include "ops/kernel/gdn_gating.cuh"
#include "core/device.h" // CUDA_CHECK

#include "ninfer/ops/gdn_gating.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {

void gdn_gating_launch(const Tensor& a, const Tensor& b, const Tensor& A_log, const Tensor& dt_bias,
                       Tensor& g, Tensor& beta, cudaStream_t stream) {
    const std::int64_t n = g.numel();
    constexpr int kBlock = 256;
    const int grid =
        static_cast<int>(std::max<std::int64_t>(1, div_up(n, static_cast<std::int64_t>(kBlock))));

    gdn_gating_kernel<48><<<grid, kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a.data), static_cast<const __nv_bfloat16*>(b.data), 48,
        static_cast<const float*>(A_log.data), static_cast<const float*>(dt_bias.data),
        static_cast<float*>(g.data), static_cast<float*>(beta.data), n);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

template <int Heads>
void launch_packed(const Tensor& ab, const Tensor& A_log, const Tensor& dt_bias, Tensor& g,
                   Tensor& beta, cudaStream_t stream) {
    const std::int64_t n = g.numel();
    constexpr int kBlock = 256;
    const int grid =
        static_cast<int>(std::max<std::int64_t>(1, div_up(n, static_cast<std::int64_t>(kBlock))));
    const auto* packed = static_cast<const float*>(ab.data);
    gdn_gating_kernel<Heads><<<grid, kBlock, 0, stream>>>(
        packed, packed + Heads, 2 * Heads, static_cast<const float*>(A_log.data),
        static_cast<const float*>(dt_bias.data), static_cast<float*>(g.data),
        static_cast<float*>(beta.data), n);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void gdn_gating_packed_launch(const Tensor& ab, const Tensor& A_log, const Tensor& dt_bias,
                              Tensor& g, Tensor& beta, cudaStream_t stream) {
    switch (ab.ne[0] / 2) {
    case kFlashNextGdnGatingHeads:
        launch_packed<kFlashNextGdnGatingHeads>(ab, A_log, dt_bias, g, beta, stream);
        return;
    case kQwen4GdnGatingHeads:
        launch_packed<kQwen4GdnGatingHeads>(ab, A_log, dt_bias, g, beta, stream);
        return;
    default:
        throw std::logic_error("gdn_gating_packed: unregistered head count reached the launcher");
    }
}

} // namespace ninfer::ops::detail
