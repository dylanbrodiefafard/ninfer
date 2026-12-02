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

// `second` is null for a single call.
template <class Weights, int NTiles, class Out>
void launch_decode(const S8A8LinearArgs& args, const S8A8LinearArgs* second,
                   const S8A8Launch& launch, cudaStream_t stream) {
    const std::size_t shared = launch.k_split > 1 ? static_cast<std::size_t>(launch.k_split) * 16 *
                                                        8 * NTiles * sizeof(float)
                                                  : 0;
    const std::int32_t first_tiles = args.n / 16;
    const std::int32_t tiles       = first_tiles + (second != nullptr ? second->n / 16 : 0);
    s8_a8_linear_kernel<Weights, NTiles, kS8A8DecodeMaxKSplit, Out>
        <<<static_cast<unsigned>(tiles), static_cast<unsigned>(32 * launch.k_split), shared,
           stream>>>(args, second != nullptr ? *second : args, first_tiles);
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
void launch_decode_tiles(const S8A8LinearArgs& args, const S8A8LinearArgs* second,
                         const S8A8Launch& launch, cudaStream_t stream) {
    if constexpr (NTiles <= kS8A8DecodeMaxTokenTiles) {
        if (launch.token_tiles == NTiles) {
            launch_decode<Weights, NTiles, Out>(args, second, launch, stream);
            return;
        }
        launch_decode_tiles<Weights, Out, NTiles + 1>(args, second, launch, stream);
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

// A pair (`second` non-null) runs as one decode-band launch, or as one staged launch per weight
// with each weight's own staged configuration (the staged route is bandwidth bound at its widths,
// so a shared launch would gain nothing there).
template <class Weights, class Out>
void launch_typed(const S8A8LinearArgs& args, const S8A8Launch& launch,
                  const S8A8LinearArgs* second, const S8A8Launch* second_launch,
                  cudaStream_t stream) {
    if (launch.route == S8A8Route::DecodeBand) {
        launch_decode_tiles<Weights, Out, 1>(args, second, launch, stream);
        return;
    }
    // The staged route starts above the decode band's widest tile.
    launch_staged_tiles<Weights, Out, kS8A8DecodeMaxTokenTiles + 1>(args, launch, stream);
    if (second != nullptr) {
        launch_staged_tiles<Weights, Out, kS8A8DecodeMaxTokenTiles + 1>(*second, *second_launch,
                                                                        stream);
    }
}

template <class Weights>
void launch_weights(const S8A8LinearArgs& args, const S8A8Launch& launch,
                    const S8A8LinearArgs* second, const S8A8Launch* second_launch, DType out,
                    cudaStream_t stream) {
    if (out == DType::FP32) {
        launch_typed<Weights, float>(args, launch, second, second_launch, stream);
    } else {
        launch_typed<Weights, __nv_bfloat16>(args, launch, second, second_launch, stream);
    }
}

S8A8LinearArgs make_args(const S8A8Problem& problem, const Weight& weight, const I8G32Activation& x,
                         void* out, const S8A8Launch& launch) {
    return {
        static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const std::uint8_t*>(weight.scales),
        static_cast<const std::int8_t*>(x.codes.data),
        static_cast<const float*>(x.group_params.data),
        x.codes.nb[2],
        x.group_params.nb[2] / static_cast<std::int64_t>(sizeof(float)),
        out,
        problem.k,
        problem.n,
        problem.n / problem.groups,
        launch.k_split,
        x.codes.ne[1],
    };
}

void launch_any(const S8A8Problem& problem, const S8A8LinearArgs& args, const S8A8Launch& launch,
                const S8A8LinearArgs* second, const S8A8Launch* second_launch, DType out,
                cudaStream_t stream) {
    if (problem.qtype == QType::GGML_Q5_K) {
        launch_weights<S8A8Q5kWeights>(args, launch, second, second_launch, out, stream);
    } else {
        launch_weights<S8A8W8Weights>(args, launch, second, second_launch, out, stream);
    }
}

} // namespace

void s8_a8_linear_launch(const S8A8Problem& problem, const Weight& weight, const I8G32Activation& x,
                         Tensor& out, cudaStream_t stream) {
    const S8A8Launch launch = select_s8_a8_launch(problem, x.codes.ne[1]);
    launch_any(problem, make_args(problem, weight, x, out.data, launch), launch, nullptr, nullptr,
               out.dtype, stream);
}

void s8_a8_grouped_quantized_launch(const Weight& weight, const I8G32Activation& x,
                                    I8G32Activation& out, cudaStream_t stream) {
    const S8A8Launch launch{S8A8Route::DecodeBand, 1, 2, kQ5kGroupedKSplit};
    const S8A8LinearArgs args = make_args(kQ5kGroupedOutput, weight, x, nullptr, launch);
    s8_a8_grouped_quantized_kernel<<<kQ5kGroupedOutput.n / 32, 32 * kS8A8GroupedQuantizedWarps, 0,
                                     stream>>>(args, static_cast<std::int8_t*>(out.codes.data),
                                               static_cast<float2*>(out.group_params.data),
                                               out.codes.nb[2] / 32);
    CUDA_CHECK(cudaGetLastError());
}

void s8_a8_clamped_swiglu_launch(const Weight& gate, const Weight& up, const I8G32Activation& x,
                                 I8G32Activation& out, cudaStream_t stream) {
    const auto launch = select_s8_a8_launch(kQ5kSwiGluProjection, x.codes.ne[1]);
    const auto g      = make_args(kQ5kSwiGluProjection, gate, x, nullptr, launch);
    const auto u      = make_args(kQ5kSwiGluProjection, up, x, nullptr, launch);
    const auto kernel =
        launch.token_tiles == 1 ? s8_a8_clamped_swiglu_kernel<1> : s8_a8_clamped_swiglu_kernel<2>;
    kernel<<<kQ5kSwiGluProjection.n / 32, 32 * kSwiGluWarps, 0, stream>>>(
        g, u, static_cast<std::int8_t*>(out.codes.data),
        static_cast<float2*>(out.group_params.data), out.codes.nb[2] / 32);
    CUDA_CHECK(cudaGetLastError());
}

void s8_a8_linear_pair_launch(const S8A8Problem& first, const Weight& first_weight,
                              Tensor& first_out, const S8A8Problem& second,
                              const Weight& second_weight, Tensor& second_out,
                              const I8G32Activation& x, cudaStream_t stream) {
    const S8A8Launch first_launch  = select_s8_a8_launch(first, x.codes.ne[1]);
    const S8A8Launch second_launch = select_s8_a8_launch(second, x.codes.ne[1]);
    const S8A8LinearArgs second_args =
        make_args(second, second_weight, x, second_out.data, second_launch);
    launch_any(first, make_args(first, first_weight, x, first_out.data, first_launch), first_launch,
               &second_args, &second_launch, first_out.dtype, stream);
}

} // namespace ninfer::ops::detail
