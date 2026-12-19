#include "ops/linear/fp8/fp8_launch.h"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/common/token_slices.h"
#include "ops/linear/fp8/fp8_a16_gemm_mma.cuh"
#include "ops/linear/fp8/fp8_a16_small_t_mma.cuh"
#include "ops/linear/fp8/fp8_config.h"
#include "ops/linear/fp8/fp8_gemv.cuh"
#include "ops/linear/fp8/fp8_output.cuh"
#include "ops/linear/fp8/fp8_small_t.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace ninfer::ops::detail {
namespace {

using Launch = void (*)(const Tensor&, const Weight&, Tensor&, cudaStream_t);

template <class Geometry>
Fp8ContiguousOutput contiguous_output(Tensor& out) {
    return {static_cast<__nv_bfloat16*>(out.data), Geometry::kOutputRows};
}

template <class Geometry>
void launch_decode(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Schedule        = typename Fp8LinearDecodeProductionSchedule<Geometry>::Type;
    constexpr int kBlocks = Geometry::kOutputRows / Schedule::kRowsPerCta;
    fp8_gemv_kernel<Geometry, Schedule><<<kBlocks, Schedule::kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const __nv_bfloat16*>(weight.scales), contiguous_output<Geometry>(out));
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry, int ActiveTokens>
void launch_simt(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Schedule = typename Fp8LinearSmallTProductionSchedule<Geometry, ActiveTokens>::Type;
    static_assert(Schedule::kTokenTile == ActiveTokens);
    constexpr int kBlocks = Geometry::kOutputRows / Schedule::kRowsPerCta;
    fp8_small_t_kernel<Geometry, ActiveTokens, Schedule>
        <<<kBlocks, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const __nv_bfloat16*>(weight.scales), contiguous_output<Geometry>(out));
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry, std::size_t... Offsets>
constexpr auto make_simt_launchers(std::index_sequence<Offsets...>) {
    return std::array<Launch, sizeof...(Offsets)>{
        &launch_simt<Geometry, kFp8FirstSmallT + static_cast<int>(Offsets)>...};
}

template <class Geometry>
constexpr auto kSimtLaunchers = make_simt_launchers<Geometry>(
    std::make_index_sequence<kFp8LinearSmallTMax<Geometry> - kFp8FirstSmallT + 1>{});

// One CTA per 16 output rows (160 at N=2560, 128 at N=2048); columns beyond T are masked. Two K
// staging slots use 48/64/40/56 KiB at tile widths 16/24/32/48, respectively, independent of K.
// The 24- and 48-column tiles opt into dynamic shared memory; K partitions and FP32 reduction are
// unchanged.
template <class Geometry, int TileTokens>
void launch_small_mma(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Schedule =
        typename Fp8FlashNextA16SmallTMmaProductionSchedule<Geometry, TileTokens>::Type;
    launch_fp8_a16_small_t_mma<Geometry, TileTokens, Schedule, Fp8ContiguousOutput, true, true>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(weight.qdata),
        Fp8RowScales{static_cast<const __nv_bfloat16*>(weight.scales)},
        contiguous_output<Geometry>(out), x.ne[1], stream);
}

template <class Geometry, class Schedule, bool FullTokens>
void launch_gemm_slice(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    static_assert((Geometry::kOutputRows % Schedule::kBlockRows) == 0);
    static_assert((Geometry::kInputRows % Schedule::kBlockK) == 0);
    static_assert(Schedule::kSharedBytes <= 48 * 1024);
    constexpr int kRowTiles = Geometry::kOutputRows / Schedule::kBlockRows;
    const int token_tiles   = div_up(x.ne[1], Schedule::kBlockTokens);
    const dim3 grid(static_cast<unsigned>(kRowTiles), static_cast<unsigned>(token_tiles), 1U);
    fp8_a16_gemm_mma_kernel<Geometry, Schedule, FullTokens, Fp8RowScales>
        <<<grid, Schedule::kThreads, Schedule::kSharedBytes, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            Fp8RowScales{static_cast<const __nv_bfloat16*>(weight.scales)},
            contiguous_output<Geometry>(out), x.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

// Splits T only where grid.y would exceed CUDA's limit; a slice that is a whole number of token
// tiles takes the unmasked kernel.
template <class Geometry, class Schedule>
void launch_gemm(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    for_each_token_slice(
        x.ne[1], Schedule::kBlockTokens, [&](std::int32_t offset, std::int32_t count) {
            const Tensor input = x.slice(1, offset, count);
            Tensor output      = out.slice(1, offset, count);
            if ((count % Schedule::kBlockTokens) == 0) {
                launch_gemm_slice<Geometry, Schedule, true>(input, weight, output, stream);
            } else {
                launch_gemm_slice<Geometry, Schedule, false>(input, weight, output, stream);
            }
        });
}

// Widths of at most kSmallMmaMaxTokens tokens, from one token up: the GEMV, the per-T SIMT
// kernels and the small-T MMA at tile widths 16/24/32/48.
constexpr std::int32_t kSmallMmaMaxTokens = 48;

template <class Geometry>
void launch_small(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    if (tokens == 1) {
        launch_decode<Geometry>(x, weight, out, stream);
    } else if (tokens <= kFp8LinearSmallTMax<Geometry>) {
        kSimtLaunchers<Geometry>[static_cast<std::size_t>(tokens - kFp8FirstSmallT)](x, weight, out,
                                                                                     stream);
    } else if (tokens <= 16) {
        launch_small_mma<Geometry, 16>(x, weight, out, stream);
    } else if (tokens <= 24) {
        launch_small_mma<Geometry, 24>(x, weight, out, stream);
    } else if (tokens <= 32) {
        launch_small_mma<Geometry, 32>(x, weight, out, stream);
    } else {
        launch_small_mma<Geometry, kSmallMmaMaxTokens>(x, weight, out, stream);
    }
}

// Widest T served by consecutive small-T launches over 48-token slices (each slice after the first
// reads the weight from L2): the measured crossover with the 32x64 GEMM, which launches one
// 64-token tile per 32 output rows (64 CTAs per tile at N=2048, 80 at N=2560) and costs 47-53 us
// at Qwen4 from T=56 to 192 and 74-79 us at Flash-Next from T=64 to 192. Sliced small-T at Qwen4:
// 26.6 us at T=64, 32.8 at 96 and 47.1 at 144 (GEMM 53.0); at Flash-Next 45.1 us at T=64 and 59.4
// at 96, level at 112.
template <class Geometry>
inline constexpr std::int32_t kSlicedSmallMaxTokens = 0;
template <>
inline constexpr std::int32_t kSlicedSmallMaxTokens<Fp8Qwen4MixerOutGeometry> =
    3 * kSmallMmaMaxTokens;
template <>
inline constexpr std::int32_t kSlicedSmallMaxTokens<Fp8FlashNextMixerOutGeometry> =
    2 * kSmallMmaMaxTokens;

// The Flash-Next routes, measured at [2560,6144], and the Qwen4 [2048,4096] output's sliced
// small-T limit, measured at its own shape. At N=2560 the 160-CTA small-T grid occupies fewer than
// the 5090's 170 SMs (128 CTAs at N=2048). One token tile retains a single weight pass; two K
// stages keep two groups of copies in flight and overlap them with MMA. The 32x64 GEMM tile serves
// widths beyond the sliced small-T limit through T=384 and the 64x64 tile serves larger widths;
// both K tiles divide K of either geometry.
template <class Geometry>
void launch_mixer_out(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Gemm32x64           = Fp8A16GemmSchedule<32, 64, 128, 16, 16, 1, 3>;
    using Gemm64x64           = Fp8A16GemmSchedule<64, 64, 64, 32, 16, 2, 2>;
    const std::int32_t tokens = x.ne[1];
    if (tokens <= kSlicedSmallMaxTokens<Geometry>) {
        for (std::int32_t begin = 0; begin < tokens; begin += kSmallMmaMaxTokens) {
            const std::int32_t count = std::min(kSmallMmaMaxTokens, tokens - begin);
            Tensor output            = out.slice(1, begin, count);
            launch_small<Geometry>(x.slice(1, begin, count), weight, output, stream);
        }
    } else if (tokens <= 384) {
        launch_gemm<Geometry, Gemm32x64>(x, weight, out, stream);
    } else {
        launch_gemm<Geometry, Gemm64x64>(x, weight, out, stream);
    }
}

} // namespace

void launch_fp8_mixer_out(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    if (x.ne[1] <= 0 || !is_fp8_linear_problem(weight.n, weight.k)) {
        throw std::invalid_argument("fp8 mixer output: invalid exact problem");
    }
    switch (resolve_fp8_problem(weight.n, weight.k)) {
    case Fp8Problem::FlashNextMixerOut:
        launch_mixer_out<Fp8FlashNextMixerOutGeometry>(x, weight, out, stream);
        return;
    case Fp8Problem::Qwen4MixerOut:
        launch_mixer_out<Fp8Qwen4MixerOutGeometry>(x, weight, out, stream);
        return;
    case Fp8Problem::AttnInput:
    case Fp8Problem::GdnInput:
    case Fp8Problem::MlpGateUp:
    case Fp8Problem::Vocabulary5120:
    case Fp8Problem::Vocabulary2560:
    case Fp8Problem::Vocabulary2048:
    case Fp8Problem::Residual6144:
    case Fp8Problem::Residual17408:
    case Fp8Problem::FlashNextGdnInput:
        break;
    }
    throw std::invalid_argument("fp8 mixer output: invalid exact problem");
}

} // namespace ninfer::ops::detail
