#include "ops/linear_add/nvfp4/nvfp4_linear_add_plan.h"

#include "core/device.h"
#include "ops/linear/nvfp4/nvfp4_config.h"
#include "ops/linear/nvfp4/nvfp4_small_t.cuh"
#include "ops/linear_add/nvfp4/nvfp4_linear_add_epilogue.cuh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace ninfer::ops::detail {
namespace {

using Launch = void (*)(const Tensor&, const Weight&, Tensor&, cudaStream_t);

template <class Geometry, int ActiveTokens>
void launch_exact(const Tensor& x, const Weight& weight, Tensor& residual, cudaStream_t stream) {
    using Schedule = typename Nvfp4LinearSmallTProductionSchedule<Geometry, ActiveTokens>::Type;
    constexpr int kTokenTiles = (ActiveTokens + Schedule::kTokenTile - 1) / Schedule::kTokenTile;
    constexpr int kBlocks     = (Geometry::kOutputRows / Schedule::kRowsPerCta) * kTokenTiles;
    const float inverse       = 1.0F / weight.weight_scale_divisor;
    auto* output              = static_cast<__nv_bfloat16*>(residual.data);
    nvfp4_small_t_kernel<Geometry, ActiveTokens, Schedule>
        <<<kBlocks, Schedule::kThreads, 0, stream>>>(
            Nvfp4PackedActivation<Geometry>{static_cast<const __nv_bfloat16*>(x.data)},
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.scales), inverse,
            Nvfp4AddResidualEpilogue{output, Geometry::kOutputRows},
            Nvfp4ContiguousOutput{output, Geometry::kOutputRows});
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry, std::size_t... Offsets>
constexpr auto make_launchers(std::index_sequence<Offsets...>) {
    return std::array<Launch, sizeof...(Offsets)>{
        &launch_exact<Geometry, kNvfp4FirstSmallT + static_cast<int>(Offsets)>...};
}

// One launcher per A16 width below each projection's W4A4 cutover.
template <class Geometry, std::int32_t FirstW4a4>
void launch_below_cutover(const Tensor& x, const Weight& weight, Tensor& residual,
                          cudaStream_t stream) {
    static constexpr auto kLaunchers =
        make_launchers<Geometry>(std::make_index_sequence<FirstW4a4 - kNvfp4FirstSmallT>{});
    const std::int32_t tokens = x.ne[1];
    if (tokens < kNvfp4FirstSmallT || tokens >= FirstW4a4) {
        throw std::invalid_argument("nvfp4 linear_add SmallT: T is at or above the W4A4 cutover");
    }
    kLaunchers[static_cast<std::size_t>(tokens - kNvfp4FirstSmallT)](x, weight, residual, stream);
}

} // namespace

void nvfp4_linear_add_small_t_launch(const Tensor& x, const Weight& weight, Tensor& residual,
                                     cudaStream_t stream) {
    switch (resolve_nvfp4_problem(weight.n, weight.k)) {
    case Nvfp4Problem::Residual6144:
        launch_below_cutover<Nvfp4Residual6144Geometry, kNvfp4FirstW4a4Residual6144>(
            x, weight, residual, stream);
        return;
    case Nvfp4Problem::Residual17408:
        launch_below_cutover<Nvfp4Residual17408Geometry, kNvfp4FirstW4a4Residual17408>(
            x, weight, residual, stream);
        return;
    case Nvfp4Problem::AttnInput:
    case Nvfp4Problem::GdnInput:
    case Nvfp4Problem::MlpGateUp:
    case Nvfp4Problem::DflashFeature:
    case Nvfp4Problem::DflashQkv:
    case Nvfp4Problem::DflashAttnOut:
    case Nvfp4Problem::DflashConvProj:
    case Nvfp4Problem::DflashSelector:
    case Nvfp4Problem::MtpFc:
    case Nvfp4Problem::FlashNextMixerOut:
    case Nvfp4Problem::FlashNextDflashFeature:
    case Nvfp4Problem::FlashNextDflashQkv:
    case Nvfp4Problem::FlashNextDflashAttnOut:
    case Nvfp4Problem::FlashNextDflashGateUp:
    case Nvfp4Problem::FlashNextDflashDown:
    case Nvfp4Problem::FlashNextDflashConvProj:
    case Nvfp4Problem::FlashNextDflashSelector:
    case Nvfp4Problem::Qwen4DflashFeature:
    case Nvfp4Problem::Qwen4DflashQkv:
    case Nvfp4Problem::Qwen4DflashAttnOut:
    case Nvfp4Problem::Qwen4DflashGateUp:
    case Nvfp4Problem::Qwen4DflashDown:
    case Nvfp4Problem::Qwen4DflashConvProj:
    case Nvfp4Problem::Qwen4DflashSelector:
    case Nvfp4Problem::Mistral5DraftHead:
        break;
    }
    throw std::invalid_argument("nvfp4 linear_add: unsupported problem");
}

} // namespace ninfer::ops::detail
