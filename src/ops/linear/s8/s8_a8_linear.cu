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
template <class Weights, int NTiles, class Out, bool Programmatic>
void launch_decode(const S8A8LinearArgs& args, const S8A8LinearArgs* second,
                   const S8A8Launch& launch, cudaStream_t stream) {
    const std::size_t shared = launch.k_split > 1 ? static_cast<std::size_t>(launch.k_split) * 16 *
                                                        8 * NTiles * sizeof(float)
                                                  : 0;
    const std::int32_t first_tiles = args.n / 16;
    const std::int32_t tiles       = first_tiles + (second != nullptr ? second->n / 16 : 0);
    const auto kernel =
        s8_a8_linear_kernel<Weights, NTiles, kS8A8DecodeMaxKSplit, Out, Programmatic>;
    const dim3 grid(static_cast<unsigned>(tiles));
    const dim3 block(static_cast<unsigned>(32 * launch.k_split));
    const S8A8LinearArgs& other = second != nullptr ? *second : args;
    if constexpr (Programmatic) {
        CUDA_CHECK(
            pdl::launch_dependent({grid, block, shared, stream}, kernel, args, other, first_tiles));
    } else {
        kernel<<<grid, block, shared, stream>>>(args, other, first_tiles);
        CUDA_CHECK(cudaGetLastError());
    }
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

template <class Weights, class Out, int NTiles, bool Programmatic = false>
void launch_decode_tiles(const S8A8LinearArgs& args, const S8A8LinearArgs* second,
                         const S8A8Launch& launch, cudaStream_t stream) {
    if constexpr (NTiles <= kS8A8DecodeMaxTokenTiles) {
        if (launch.token_tiles == NTiles) {
            launch_decode<Weights, NTiles, Out, Programmatic>(args, second, launch, stream);
            return;
        }
        launch_decode_tiles<Weights, Out, NTiles + 1, Programmatic>(args, second, launch, stream);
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
                  cudaStream_t stream, I8G32WeightPrologue prologue) {
    if (launch.route == S8A8Route::DecodeBand) {
        if (prologue == I8G32WeightPrologue::ImmutableWeights) {
            launch_decode_tiles<Weights, Out, 1, true>(args, second, launch, stream);
        } else {
            launch_decode_tiles<Weights, Out, 1>(args, second, launch, stream);
        }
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
                    cudaStream_t stream, I8G32WeightPrologue prologue) {
    if (out == DType::FP32) {
        launch_typed<Weights, float>(args, launch, second, second_launch, stream, prologue);
    } else {
        launch_typed<Weights, __nv_bfloat16>(args, launch, second, second_launch, stream, prologue);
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
                cudaStream_t stream, I8G32WeightPrologue prologue) {
    if (problem.qtype == QType::GGML_Q5_K) {
        launch_weights<S8A8Q5kWeights>(args, launch, second, second_launch, out, stream, prologue);
    } else {
        launch_weights<S8A8W8Weights>(args, launch, second, second_launch, out, stream, prologue);
    }
}

} // namespace

void s8_a8_linear_launch(const S8A8Problem& problem, const Weight& weight, const I8G32Activation& x,
                         Tensor& out, cudaStream_t stream, I8G32WeightPrologue prologue) {
    const S8A8Launch launch = select_s8_a8_launch(problem, x.codes.ne[1]);
    launch_any(problem, make_args(problem, weight, x, out.data, launch), launch, nullptr, nullptr,
               out.dtype, stream, prologue);
}

void s8_a8_grouped_quantized_launch(const Weight& weight, const I8G32Activation& x,
                                    I8G32Activation& out, cudaStream_t stream,
                                    I8G32WeightPrologue prologue) {
    const S8A8Launch launch{S8A8Route::DecodeBand, 1, 2, kQ5kGroupedKSplit};
    const S8A8LinearArgs args = make_args(kQ5kGroupedOutput, weight, x, nullptr, launch);
    const dim3 grid(kQ5kGroupedOutput.n / 32);
    const dim3 block(32 * kS8A8GroupedQuantizedWarps);
    auto* const codes   = static_cast<std::int8_t*>(out.codes.data);
    auto* const params  = static_cast<float2*>(out.group_params.data);
    const auto capacity = out.codes.nb[2] / 32;
    if (prologue == I8G32WeightPrologue::ImmutableWeights) {
        CUDA_CHECK(pdl::launch_dependent({grid, block, 0, stream},
                                         s8_a8_grouped_quantized_kernel<true>, args, codes, params,
                                         capacity));
    } else {
        s8_a8_grouped_quantized_kernel<false>
            <<<grid, block, 0, stream>>>(args, codes, params, capacity);
        CUDA_CHECK(cudaGetLastError());
    }
}

void s8_a8_linear_pair_launch(const S8A8Problem& first, const Weight& first_weight,
                              Tensor& first_out, const S8A8Problem& second,
                              const Weight& second_weight, Tensor& second_out,
                              const I8G32Activation& x, cudaStream_t stream,
                              I8G32WeightPrologue prologue) {
    const S8A8Launch first_launch  = select_s8_a8_launch(first, x.codes.ne[1]);
    const S8A8Launch second_launch = select_s8_a8_launch(second, x.codes.ne[1]);
    const S8A8LinearArgs second_args =
        make_args(second, second_weight, x, second_out.data, second_launch);
    launch_any(first, make_args(first, first_weight, x, first_out.data, first_launch), first_launch,
               &second_args, &second_launch, first_out.dtype, stream, prologue);
}

} // namespace ninfer::ops::detail
