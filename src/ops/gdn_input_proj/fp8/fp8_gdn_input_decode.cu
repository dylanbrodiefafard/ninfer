#include "ops/gdn_input_proj/fp8/fp8_gdn_input_plan.h"

#include "core/device.h"
#include "ops/gdn_input_proj/fp8/fp8_gdn_input_output.cuh"
#include "ops/linear/fp8/fp8_config.h"
#include "ops/linear/fp8/fp8_gemv.cuh"

#include <cuda_bf16.h>

#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

// The Qwen4 [12288,2048] parent takes the Flash-Next [16384,2560] GEMV schedule (four warps of
// two rows, 16-value lanes, phase unroll two): K=2048 is four 512-value warp phases and the 12288
// rows launch 1536 eight-row CTAs.
template <class Geometry>
struct GdnDecodeSchedule {
    using Type = typename Fp8LinearDecodeProductionSchedule<Geometry>::Type;
};

template <>
struct GdnDecodeSchedule<Fp8Qwen4GdnInputGeometry> {
    using Type = Fp8LinearDecodeProductionSchedule<Fp8FlashNextGdnInputGeometry>::Type;
};

template <class Geometry, GdnInputGeometry Layout>
void launch_exact(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                  cudaStream_t stream) {
    using Schedule = typename GdnDecodeSchedule<Geometry>::Type;
    using Output   = Fp8GdnInputOutput<Layout>;
    static_assert(Geometry::kOutputRows == Output::kRows);
    static_assert(Geometry::kInputRows == Layout.input_rows);
    constexpr int kBlocks = Geometry::kOutputRows / Schedule::kRowsPerCta;
    const Output output{static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)};
    fp8_gemv_kernel<Geometry, Schedule><<<kBlocks, Schedule::kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const __nv_bfloat16*>(weight.scales), output);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void fp8_gdn_input_decode_launch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                 cudaStream_t stream) {
    switch (weight.k) {
    case Fp8GdnInputGeometry::kInputRows:
        launch_exact<Fp8GdnInputGeometry, k27bGdnInput>(x, weight, qkv, z, stream);
        return;
    case Fp8FlashNextGdnInputGeometry::kInputRows:
        launch_exact<Fp8FlashNextGdnInputGeometry, kFlashNextGdnInput>(x, weight, qkv, z, stream);
        return;
    case Fp8Qwen4GdnInputGeometry::kInputRows:
        launch_exact<Fp8Qwen4GdnInputGeometry, kQwen4GdnInput>(x, weight, qkv, z, stream);
        return;
    default:
        throw std::invalid_argument("fp8 gdn_input_proj decode: unsupported input rows");
    }
}

} // namespace ninfer::ops::detail
