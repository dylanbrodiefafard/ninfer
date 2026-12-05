#include "ops/attn_input_proj/nvfp4/nvfp4_attn_input_plan.h"

#include "ops/attn_input_proj/nvfp4/nvfp4_attn_input_output.cuh"
#include "ops/linear/nvfp4/nvfp4_config.h"
#include "ops/linear/nvfp4/nvfp4_w4a8_mma.cuh"

#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

// The W4A8 MMA family with BF16 activations: exact E2M1 x E4M3 weight expansion feeds BF16 MMAs
// that accumulate each output in ascending K order in FP32. Both parents are wider than 6144 rows,
// so the wide path stores whole eight-row vectors from 64- or 128-row tiles (208 or 104 tiles at
// N=13312, 144 or 72 at N=9216), and every vector lies inside one of the four ranges. Its
// 128-column BF16 K tile divides K=2560 and K=2048.
template <class Geometry, class Output>
void launch_exact(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate, Tensor& k,
                  Tensor& v, cudaStream_t stream) {
    static_assert(Geometry::kOutputRows == Output::kParentRows);
    static_assert(Geometry::kOutputRows > 6144);
    launch_nvfp4_w4a8_mma<Geometry>(
        weight, x.ne[1], Nvfp4Bf16Activation{static_cast<const __nv_bfloat16*>(x.data)},
        Nvfp4IdentityEpilogue{},
        Output{static_cast<__nv_bfloat16*>(q.data), static_cast<__nv_bfloat16*>(k.data),
               static_cast<__nv_bfloat16*>(gate.data), static_cast<__nv_bfloat16*>(v.data)},
        stream);
}

} // namespace

void nvfp4_attn_input_a16_mma_launch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                                     Tensor& k, Tensor& v, cudaStream_t stream) {
    if (x.ne[1] < 2) {
        throw std::invalid_argument("nvfp4 attn_input_proj A16 MMA: invalid exact problem");
    }
    if (weight.n == Nvfp4FlashNextAttnInputGeometry::kOutputRows &&
        weight.k == Nvfp4FlashNextAttnInputGeometry::kInputRows) {
        launch_exact<Nvfp4FlashNextAttnInputGeometry, Nvfp4AttentionInput2560Output>(
            x, weight, q, gate, k, v, stream);
        return;
    }
    if (weight.n == Nvfp4Qwen4AttnInputGeometry::kOutputRows &&
        weight.k == Nvfp4Qwen4AttnInputGeometry::kInputRows) {
        launch_exact<Nvfp4Qwen4AttnInputGeometry, Nvfp4AttentionInput2048Output>(x, weight, q, gate,
                                                                                 k, v, stream);
        return;
    }
    throw std::invalid_argument("nvfp4 attn_input_proj A16 MMA: invalid exact problem");
}

} // namespace ninfer::ops::detail
