#include "ops/linear/nvfp4/nvfp4_launch.h"

#include "core/device.h"
#include "ops/linear/nvfp4/nvfp4_config.h"
#include "ops/linear/nvfp4/nvfp4_gemv.cuh"

#include <cuda_bf16.h>

#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

template <class Geometry>
void launch_exact(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Schedule = typename Nvfp4LinearDecodeProductionSchedule<Geometry>::Type;
    if (x.ne[0] != Geometry::kInputRows || x.ne[1] < 1 || out.ne[0] != Geometry::kOutputRows ||
        out.ne[1] != x.ne[1] || weight.n != Geometry::kOutputRows ||
        weight.k != Geometry::kInputRows) {
        throw std::invalid_argument("nvfp4 linear decode: invalid exact problem");
    }

    const Nvfp4ContiguousOutput output{static_cast<__nv_bfloat16*>(out.data),
                                       Geometry::kOutputRows};
    constexpr int kBlocks              = Geometry::kOutputRows / Schedule::kRowsPerCta;
    const float inverse_weight_divisor = 1.0F / weight.weight_scale_divisor;
    nvfp4_gemv_kernel<Geometry, Schedule>
        <<<dim3(kBlocks, x.ne[1]), Schedule::kThreads, 0, stream>>>(
            Nvfp4PackedActivation<Geometry>{static_cast<const __nv_bfloat16*>(x.data)},
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.scales), inverse_weight_divisor,
            Nvfp4IdentityEpilogue{}, output);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_nvfp4_decode(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    switch (resolve_nvfp4_problem(weight.n, weight.k)) {
    case Nvfp4Problem::AttnInput:
        launch_exact<Nvfp4AttnInputGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::GdnInput:
        launch_exact<Nvfp4GdnInputGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::MlpGateUp:
        launch_exact<Nvfp4MlpGateUpGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::Residual6144:
        launch_exact<Nvfp4Residual6144Geometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::Residual17408:
        launch_exact<Nvfp4Residual17408Geometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::DflashFeature:
        launch_exact<Nvfp4DflashFeatureGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::DflashQkv:
        launch_exact<Nvfp4DflashQkvGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::DflashAttnOut:
        launch_exact<Nvfp4DflashAttnOutGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::DflashConvProj:
        launch_exact<Nvfp4DflashConvProjGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::DflashSelector:
        launch_exact<Nvfp4DflashSelectorGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::MtpFc:
        launch_exact<Nvfp4MtpFcGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::FlashNextMixerOut:
        launch_exact<Nvfp4FlashNextMixerOutGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::FlashNextDflashFeature:
        launch_exact<Nvfp4FlashNextDflashFeatureGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::FlashNextDflashQkv:
        launch_exact<Nvfp4FlashNextDflashQkvGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::FlashNextDflashAttnOut:
        launch_exact<Nvfp4FlashNextDflashAttnOutGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::FlashNextDflashGateUp:
        launch_exact<Nvfp4FlashNextDflashGateUpGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::FlashNextDflashDown:
        launch_exact<Nvfp4FlashNextDflashDownGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::FlashNextDflashConvProj:
        launch_exact<Nvfp4FlashNextDflashConvProjGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::FlashNextDflashSelector:
        launch_exact<Nvfp4FlashNextDflashSelectorGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::Qwen4DflashFeature:
        launch_exact<Nvfp4Qwen4DflashFeatureGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::Qwen4DflashQkv:
        launch_exact<Nvfp4Qwen4DflashQkvGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::Qwen4DflashAttnOut:
        launch_exact<Nvfp4Qwen4DflashAttnOutGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::Qwen4DflashGateUp:
        launch_exact<Nvfp4Qwen4DflashGateUpGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::Qwen4DflashDown:
        launch_exact<Nvfp4Qwen4DflashDownGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::Qwen4DflashConvProj:
        launch_exact<Nvfp4Qwen4DflashConvProjGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::Qwen4DflashSelector:
        launch_exact<Nvfp4Qwen4DflashSelectorGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::Mistral5DraftHead:
        launch_exact<Nvfp4Mistral5DraftHeadGeometry>(x, weight, out, stream);
        return;
    }
}

void launch_nvfp4_decode_splitk(const Tensor& embedding, const Tensor& hidden, const Weight& weight,
                                Tensor& out, cudaStream_t stream) {
    using Geometry = Nvfp4MtpFcGeometry;
    using Schedule = typename Nvfp4LinearDecodeProductionSchedule<Geometry>::Type;
    if (embedding.ne[0] != Geometry::kInputRows / 2 || embedding.ne[1] != 1 ||
        hidden.ne[0] != Geometry::kInputRows / 2 || hidden.ne[1] != 1 ||
        out.ne[0] != Geometry::kOutputRows || out.ne[1] != 1 || weight.n != Geometry::kOutputRows ||
        weight.k != Geometry::kInputRows) {
        throw std::invalid_argument("nvfp4 mtp_fc decode: invalid exact problem");
    }
    constexpr int kValuesPerPhase = 32 * Schedule::kValuesPerLane;
    static_assert((Geometry::kInputRows / 2) % kValuesPerPhase == 0);

    const Nvfp4ContiguousOutput output{static_cast<__nv_bfloat16*>(out.data),
                                       Geometry::kOutputRows};
    constexpr int kBlocks              = Geometry::kOutputRows / Schedule::kRowsPerCta;
    const float inverse_weight_divisor = 1.0F / weight.weight_scale_divisor;
    nvfp4_gemv_kernel<Geometry, Schedule><<<kBlocks, Schedule::kThreads, 0, stream>>>(
        Nvfp4SplitKActivation<Geometry>{static_cast<const __nv_bfloat16*>(embedding.data),
                                        static_cast<const __nv_bfloat16*>(hidden.data)},
        static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const std::uint8_t*>(weight.scales), inverse_weight_divisor,
        Nvfp4IdentityEpilogue{}, output);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
