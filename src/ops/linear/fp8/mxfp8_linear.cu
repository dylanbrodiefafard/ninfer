// A16 routes of the registered MXFP8 Linear problems: the small-T MMA through
// kMxfp8SlicedSmallMaxTokens columns (in consecutive tiles of at most kMxfp8SmallMmaMaxTokens,
// each slice after the first reading the weight from L2), then the A16 GEMM. Both widen every
// code with its 32-column scale to the exact BF16 weight (fp8_a16_codec.cuh).

#include "ops/linear/fp8/fp8_launch.h"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/common/token_slices.h"
#include "ops/linear/fp8/fp8_a16_codec.cuh"
#include "ops/linear/fp8/fp8_a16_gemm_mma.cuh"
#include "ops/linear/fp8/fp8_a16_small_t_mma.cuh"
#include "ops/linear/fp8/fp8_output.cuh"
#include "ops/linear/fp8/mxfp8_config.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

// The Flash-Next and Qwen4 mixer-output GEMM tiles (fp8_a16_mixer_out.cu): 32x64 through
// kMxfp8NarrowGemmMaxTokens and 64x64 beyond; both K tiles divide every registered K. The 1632-row
// GDP gate projection is not a multiple of 64 rows and keeps the 32-row tile at every width.
using Mxfp8A16NarrowGemmSchedule = Fp8A16GemmSchedule<32, 64, 128, 16, 16, 1, 3>;
using Mxfp8A16WideGemmSchedule   = Fp8A16GemmSchedule<64, 64, 64, 32, 16, 2, 2>;

template <class Geometry>
Fp8ContiguousOutput contiguous_output(Tensor& out) {
    return {static_cast<__nv_bfloat16*>(out.data), Geometry::kOutputRows};
}

Fp8GroupScales group_scales(const Weight& weight) {
    return {static_cast<const std::uint8_t*>(weight.scales)};
}

template <class Geometry, int TileTokens>
void launch_small_mma(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Schedule = typename Mxfp8A16SmallTMmaSchedule<Geometry, TileTokens>::Type;
    launch_fp8_a16_small_t_mma<Geometry, TileTokens, Schedule, Fp8ContiguousOutput, true, true>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(weight.qdata),
        group_scales(weight), contiguous_output<Geometry>(out), x.ne[1], stream);
}

// One small-T MMA launch over 1 <= T <= kMxfp8SmallMmaMaxTokens columns.
template <class Geometry>
void launch_small(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    static_assert(kMxfp8SmallMmaMaxTokens == 48);
    const std::int32_t tokens = x.ne[1];
    if (tokens <= 8) {
        launch_small_mma<Geometry, 8>(x, weight, out, stream);
    } else if (tokens <= 16) {
        launch_small_mma<Geometry, 16>(x, weight, out, stream);
    } else if (tokens <= 24) {
        launch_small_mma<Geometry, 24>(x, weight, out, stream);
    } else if (tokens <= 32) {
        launch_small_mma<Geometry, 32>(x, weight, out, stream);
    } else {
        launch_small_mma<Geometry, 48>(x, weight, out, stream);
    }
}

template <class Geometry, class Schedule, bool FullTokens>
void launch_gemm_slice(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    static_assert((Geometry::kOutputRows % Schedule::kBlockRows) == 0);
    static_assert((Geometry::kInputRows % Schedule::kBlockK) == 0);
    constexpr int kSharedBytes = fp8_a16_gemm_shared_bytes<Schedule, Fp8GroupScales>;
    static_assert(kSharedBytes <= 48 * 1024);
    constexpr int kRowTiles = Geometry::kOutputRows / Schedule::kBlockRows;
    const int token_tiles   = div_up(x.ne[1], Schedule::kBlockTokens);
    const dim3 grid(static_cast<unsigned>(kRowTiles), static_cast<unsigned>(token_tiles), 1U);
    fp8_a16_gemm_mma_kernel<Geometry, Schedule, FullTokens, Fp8GroupScales>
        <<<grid, Schedule::kThreads, kSharedBytes, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata), group_scales(weight),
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

template <class Geometry>
void launch_problem(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    if (tokens <= kMxfp8SlicedSmallMaxTokens) {
        for (std::int32_t begin = 0; begin < tokens; begin += kMxfp8SmallMmaMaxTokens) {
            const std::int32_t count = std::min(kMxfp8SmallMmaMaxTokens, tokens - begin);
            Tensor output            = out.slice(1, begin, count);
            launch_small<Geometry>(x.slice(1, begin, count), weight, output, stream);
        }
        return;
    }
    if constexpr ((Geometry::kOutputRows % Mxfp8A16WideGemmSchedule::kBlockRows) == 0) {
        if (tokens > kMxfp8NarrowGemmMaxTokens) {
            launch_gemm<Geometry, Mxfp8A16WideGemmSchedule>(x, weight, out, stream);
            return;
        }
    }
    launch_gemm<Geometry, Mxfp8A16NarrowGemmSchedule>(x, weight, out, stream);
}

} // namespace

void launch_mxfp8_linear(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    if (x.ne[1] <= 0 || !is_mxfp8_linear_problem(weight.n, weight.k)) {
        throw std::invalid_argument("mxfp8 linear: invalid exact problem");
    }
    switch (resolve_mxfp8_problem(weight.n, weight.k)) {
    case Mxfp8Problem::LatentDown:
        launch_problem<Mxfp8LatentDownGeometry>(x, weight, out, stream);
        return;
    case Mxfp8Problem::LatentUp:
        launch_problem<Mxfp8LatentUpGeometry>(x, weight, out, stream);
        return;
    case Mxfp8Problem::SharedUp:
        launch_problem<Mxfp8SharedUpGeometry>(x, weight, out, stream);
        return;
    case Mxfp8Problem::SharedDown:
        launch_problem<Mxfp8SharedDownGeometry>(x, weight, out, stream);
        return;
    case Mxfp8Problem::DenseUp:
        launch_problem<Mxfp8DenseUpGeometry>(x, weight, out, stream);
        return;
    case Mxfp8Problem::DenseDown:
        launch_problem<Mxfp8DenseDownGeometry>(x, weight, out, stream);
        return;
    case Mxfp8Problem::GdpOut:
        launch_problem<Mxfp8GdpOutGeometry>(x, weight, out, stream);
        return;
    case Mxfp8Problem::MtpProject:
        launch_problem<Mxfp8MtpProjectGeometry>(x, weight, out, stream);
        return;
    case Mxfp8Problem::GdpQkv:
        launch_problem<Mxfp8GdpQkvGeometry>(x, weight, out, stream);
        return;
    case Mxfp8Problem::GdpGate:
        launch_problem<Mxfp8GdpGateGeometry>(x, weight, out, stream);
        return;
    case Mxfp8Problem::KeyValue:
        launch_problem<Mxfp8KeyValueGeometry>(x, weight, out, stream);
        return;
    case Mxfp8Problem::Vocabulary:
        launch_problem<Mxfp8VocabularyGeometry>(x, weight, out, stream);
        return;
    }
    throw std::logic_error("mxfp8 linear: an admitted problem has no route");
}

} // namespace ninfer::ops::detail
