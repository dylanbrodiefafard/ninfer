#include "ops/linear/s8/s8_a8_plan.h"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/linear/s8/s8_a8_linear.cuh"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

// The decode-band K-split reduction stays within the default 48 KiB of dynamic shared memory.
static_assert(static_cast<std::size_t>(kS8A8SmallTMaxKSplit) * 16 * 8 * kS8A8SmallTMaxTokenTiles *
                  sizeof(float) <=
              48 * 1024);

template <class Weights, int NTiles, int RowWarps, int MaxKSplit, bool Stream, class Out>
void launch_instance(const S8A8LinearArgs& args, const S8A8Launch& launch, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(args.n / (16 * RowWarps)),
                    static_cast<unsigned>(div_up(args.tokens, 8 * NTiles)));
    const dim3 block(static_cast<unsigned>(32 * RowWarps * launch.k_split));
    const std::size_t shared = launch.k_split > 1 ? static_cast<std::size_t>(launch.k_split) *
                                                        RowWarps * 16 * 8 * NTiles * sizeof(float)
                                                  : 0;
    s8_a8_linear_kernel<Weights, NTiles, RowWarps, MaxKSplit, Stream, Out>
        <<<grid, block, shared, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

template <class Weights, class Out, int NTiles>
void launch_small_t(const S8A8LinearArgs& args, const S8A8Launch& launch, cudaStream_t stream) {
    if constexpr (NTiles <= kS8A8SmallTMaxTokenTiles) {
        if (launch.token_tiles == NTiles) {
            launch_instance<Weights, NTiles, 1, kS8A8SmallTMaxKSplit, true, Out>(args, launch,
                                                                                 stream);
            return;
        }
        launch_small_t<Weights, Out, NTiles + 1>(args, launch, stream);
    } else {
        throw std::logic_error("s8_a8_linear: unselected decode-band token tile");
    }
}

template <class Weights, class Out>
void launch_typed(const S8A8LinearArgs& args, const S8A8Launch& launch, cudaStream_t stream) {
    if (launch.row_warps == 1) {
        launch_small_t<Weights, Out, 1>(args, launch, stream);
        return;
    }
    launch_instance<Weights, kS8A8WideTokenTiles, kS8A8WideRowWarps, 1, false, Out>(args, launch,
                                                                                    stream);
}

template <class Weights>
void launch_weights(const S8A8LinearArgs& args, const S8A8Launch& launch, DType out,
                    cudaStream_t stream) {
    if (out == DType::FP32) {
        launch_typed<Weights, float>(args, launch, stream);
    } else {
        launch_typed<Weights, __nv_bfloat16>(args, launch, stream);
    }
}

} // namespace

void s8_a8_linear_launch(const S8A8Problem& problem, const Weight& weight, const I8G32Activation& x,
                         Tensor& out, cudaStream_t stream) {
    const std::int32_t tokens = x.codes.ne[1];
    const S8A8Launch launch   = select_s8_a8_launch(problem, tokens);
    const S8A8LinearArgs args{
        static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const std::uint8_t*>(weight.scales),
        static_cast<const std::int8_t*>(x.codes.data),
        static_cast<const float*>(x.group_params.data),
        x.codes.nb[2],
        x.group_params.nb[2] / static_cast<std::int64_t>(sizeof(float)),
        out.data,
        problem.k,
        problem.n,
        problem.n / problem.groups,
        launch.k_split,
        tokens,
    };
    if (problem.qtype == QType::GGML_Q5_K) {
        launch_weights<S8A8Q5kWeights>(args, launch, out.dtype, stream);
    } else {
        launch_weights<S8A8W8Weights>(args, launch, out.dtype, stream);
    }
}

} // namespace ninfer::ops::detail
