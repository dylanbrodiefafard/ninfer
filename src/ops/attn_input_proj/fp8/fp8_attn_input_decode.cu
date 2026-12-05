#include "ops/attn_input_proj/fp8/fp8_attn_input_plan.h"

#include "core/device.h"
#include "ops/attn_input_proj/fp8/fp8_attn_input_output.cuh"
#include "ops/linear/fp8/fp8_config.h"
#include "ops/linear/fp8/fp8_gemv.cuh"

#include <cuda_bf16.h>

namespace ninfer::ops::detail {

void fp8_attn_input_decode_launch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                                  Tensor& k, Tensor& v, cudaStream_t stream) {
    visit_fp8_attn_input_parent(weight.k, [&]<class Parent>() {
        using Geometry        = typename Parent::Geometry;
        using Output          = typename Parent::Output;
        using Schedule        = typename Fp8LinearDecodeProductionSchedule<Geometry>::Type;
        constexpr int kBlocks = Geometry::kOutputRows / Schedule::kRowsPerCta;
        fp8_gemv_kernel<Geometry, Schedule><<<kBlocks, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const __nv_bfloat16*>(weight.scales), Output::from(q, gate, k, v));
        CUDA_CHECK(cudaGetLastError());
    });
}

} // namespace ninfer::ops::detail
