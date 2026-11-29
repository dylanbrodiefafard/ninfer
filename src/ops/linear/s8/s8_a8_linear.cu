#include "ops/linear/s8/s8_a8_plan.h"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/linear/s8/s8_a8_linear.cuh"
#include "ops/linear/s8/s8_a8_staged.cuh"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

// The decode-band K-split reduction stays within the default 48 KiB of dynamic shared memory.
static_assert(static_cast<std::size_t>(kS8A8DecodeMaxKSplit) * 16 * 8 * kS8A8DecodeMaxTokenTiles *
                  sizeof(float) <=
              48 * 1024);

template <class Weights, int NTiles, class Out>
void launch_decode(const S8A8LinearArgs& args, const S8A8Launch& launch, cudaStream_t stream) {
    const std::size_t shared = launch.k_split > 1 ? static_cast<std::size_t>(launch.k_split) * 16 *
                                                        8 * NTiles * sizeof(float)
                                                  : 0;
    s8_a8_linear_kernel<Weights, NTiles, kS8A8DecodeMaxKSplit, Out>
        <<<static_cast<unsigned>(args.n / 16), static_cast<unsigned>(32 * launch.k_split), shared,
           stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

template <class Weights, int NTiles, int RowWarps, int KSplit, class Out>
void launch_staged(const S8A8LinearArgs& args, cudaStream_t stream) {
    using Geometry = S8A8StagedGeometry<NTiles, KSplit>;
    // The ring is reused for the K-split partials after the loop.
    static_assert(static_cast<std::size_t>(KSplit) * RowWarps * 16 * Geometry::kTileTokens *
                      sizeof(float) <=
                  Geometry::kSmemBytes);
    const auto kernel = s8_a8_staged_kernel<Weights, NTiles, RowWarps, KSplit, Out>;
    // Setting the opt-in limit is idempotent and cheap; doing it per launch keeps the launcher free
    // of per-device static state.
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(Geometry::kSmemBytes)));
    const dim3 grid(static_cast<unsigned>(args.n / (16 * RowWarps)),
                    static_cast<unsigned>(div_up(args.tokens, Geometry::kTileTokens)));
    kernel<<<grid, 32 * RowWarps * KSplit, Geometry::kSmemBytes, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

template <class Weights, class Out, int NTiles>
void launch_decode_tiles(const S8A8LinearArgs& args, const S8A8Launch& launch,
                         cudaStream_t stream) {
    if constexpr (NTiles <= kS8A8DecodeMaxTokenTiles) {
        if (launch.token_tiles == NTiles) {
            launch_decode<Weights, NTiles, Out>(args, launch, stream);
            return;
        }
        launch_decode_tiles<Weights, Out, NTiles + 1>(args, launch, stream);
    } else {
        throw std::logic_error("s8_a8_linear: unselected decode-band token tile");
    }
}

template <class Weights, class Out, int NTiles>
void launch_staged_tiles(const S8A8LinearArgs& args, const S8A8Launch& launch,
                         cudaStream_t stream) {
    if constexpr (NTiles <= kS8A8StagedMaxTokenTiles) {
        if (launch.token_tiles == NTiles) {
            if (launch.row_warps == 8 && launch.k_split == 1) {
                launch_staged<Weights, NTiles, 8, 1, Out>(args, stream);
            } else if (launch.row_warps == 4 && launch.k_split == 2) {
                launch_staged<Weights, NTiles, 4, 2, Out>(args, stream);
            } else {
                throw std::logic_error("s8_a8_linear: unselected staged configuration");
            }
            return;
        }
        launch_staged_tiles<Weights, Out, NTiles + 1>(args, launch, stream);
    } else {
        throw std::logic_error("s8_a8_linear: unselected staged token tile");
    }
}

template <class Weights, class Out>
void launch_typed(const S8A8LinearArgs& args, const S8A8Launch& launch, cudaStream_t stream) {
    if (launch.route == S8A8Route::DecodeBand) {
        launch_decode_tiles<Weights, Out, 1>(args, launch, stream);
    } else {
        // The staged route starts above the decode band's widest tile.
        launch_staged_tiles<Weights, Out, kS8A8DecodeMaxTokenTiles + 1>(args, launch, stream);
    }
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
