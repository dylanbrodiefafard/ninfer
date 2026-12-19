// ninfer::ops - GDP control kernels (ninfer/ops/gdp_control.h).
#include "ops/launcher/gdp_control.h"

#include "core/device.h"
#include "ninfer/ops/gdp_control.h"
#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr int kHeads    = kGdpControlHeads;
constexpr int kBetas    = kGdpControlUpdates * kGdpControlHeads;
constexpr int kRows     = kGdpControlProjectionRows;
constexpr int kGateRows = kGdpControlGateRows;
constexpr int kValueDim = kGdpControlValueDim;
static_assert(kValueDim == 2 * kWarpSize);

// Grid (T), block 96: threads [0,24) write head h's decay g[h,t], threads [24,96) write beta row
// i - 24 of the token. No shared memory or synchronization.
__global__ void __launch_bounds__(kHeads + kBetas)
    gating_kernel(const __nv_bfloat16* __restrict__ projection, const float* __restrict__ a_log,
                  const float* __restrict__ dt_bias, float* __restrict__ g,
                  float* __restrict__ beta) {
    const std::int64_t token  = blockIdx.x;
    const int lane            = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* rows = projection + token * kRows;
    if (lane < kHeads) {
        const float x = __bfloat162float(rows[kGdpControlDecayRow + lane]) + dt_bias[lane];
        g[token * kHeads + lane] = -expf(a_log[lane]) * softplus(x);
    } else {
        const int row              = lane - kHeads;
        beta[token * kBetas + row] = sigmoid(__bfloat162float(rows[kGdpControlBetaRow + row]));
    }
}

// Grid (T), block 768 (24 warps): warp h normalizes head h of the token, lane l owning values
// 2l and 2l + 1. The head's sum of squares is a butterfly reduction that leaves the total in every
// lane; no shared memory or barriers.
__global__ void __launch_bounds__(kHeads* kWarpSize)
    gated_norm_kernel(const __nv_bfloat162* __restrict__ o,
                      const __nv_bfloat162* __restrict__ projection,
                      const __nv_bfloat162* __restrict__ weight, __nv_bfloat162* __restrict__ out) {
    const std::int64_t token = blockIdx.x;
    const int head           = static_cast<int>(threadIdx.x) / kWarpSize;
    const int pair     = head * (kValueDim / 2) + (static_cast<int>(threadIdx.x) & (kWarpSize - 1));
    const float2 value = __bfloat1622float2(o[token * (kGateRows / 2) + pair]);
    const float2 gate  = __bfloat1622float2(projection[token * (kRows / 2) + pair]);
    const float y0     = value.x * silu(gate.x);
    const float y1     = value.y * silu(gate.y);
    const float squares     = warp_sum(fmaf(y0, y0, y1 * y1));
    const float inverse_rms = rsqrtf(squares / static_cast<float>(kValueDim) + kGdpControlNormEps);
    const float2 w          = __bfloat1622float2(weight[pair]);
    out[token * (kGateRows / 2) + pair] =
        __floats2bfloat162_rn(y0 * inverse_rms * w.x, y1 * inverse_rms * w.y);
}

} // namespace

void gdp_gating_launch(const std::uint16_t* projection, const float* a_log, const float* dt_bias,
                       float* g, float* beta, std::int32_t tokens, cudaStream_t stream) {
    gating_kernel<<<tokens, kHeads + kBetas, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(projection), a_log, dt_bias, g, beta);
    CUDA_CHECK(cudaGetLastError());
}

void gdp_gated_norm_launch(const std::uint16_t* o, const std::uint16_t* projection,
                           const std::uint16_t* weight, std::uint16_t* out, std::int32_t tokens,
                           cudaStream_t stream) {
    gated_norm_kernel<<<tokens, kHeads * kWarpSize, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat162*>(o),
        reinterpret_cast<const __nv_bfloat162*>(projection),
        reinterpret_cast<const __nv_bfloat162*>(weight), reinterpret_cast<__nv_bfloat162*>(out));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
