#include "ops/gdn_input_proj/fp8/fp8_gdn_input_plan.h"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/common/token_slices.h"
#include "ops/gdn_input_proj/fp8/fp8_gdn_input_output.cuh"
#include "ops/linear/fp8/fp8_a16_gemm_mma.cuh"
#include "ops/linear/fp8/fp8_a16_small_t_mma.cuh"
#include "ops/linear/fp8/fp8_config.h"
#include "ops/linear/fp8/fp8_small_t.cuh"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

// The Qwen4 [12288,2048] parent takes the Flash-Next SIMT schedule of each width T=2..8.
template <class Geometry, int ActiveTokens>
struct GdnSmallTSchedule {
    using Type = typename Fp8LinearSmallTProductionSchedule<Geometry, ActiveTokens>::Type;
};

template <int ActiveTokens>
struct GdnSmallTSchedule<Fp8Qwen4GdnInputGeometry, ActiveTokens> {
    using Type = typename Fp8FlashNextSmallTProductionSchedule<ActiveTokens>::Type;
};

template <class Geometry, GdnInputGeometry Layout, int ActiveTokens>
void launch_exact(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                  cudaStream_t stream) {
    using Schedule = typename GdnSmallTSchedule<Geometry, ActiveTokens>::Type;
    using Output   = Fp8GdnInputOutput<Layout>;
    static_assert(Geometry::kOutputRows == Output::kRows);
    constexpr int kTokenTiles = (ActiveTokens + Schedule::kTokenTile - 1) / Schedule::kTokenTile;
    constexpr int kBlocks     = (Geometry::kOutputRows / Schedule::kRowsPerCta) * kTokenTiles;
    const Output output{static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)};
    fp8_small_t_kernel<Geometry, ActiveTokens, Schedule>
        <<<kBlocks, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const __nv_bfloat16*>(weight.scales), output);
    CUDA_CHECK(cudaGetLastError());
}

// One CTA per 16 parent rows; the kernel masks the columns of the tile beyond T.
template <class Geometry, GdnInputGeometry Layout, int Capacity, class Schedule>
void launch_small_mma(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                      cudaStream_t stream) {
    using Output = Fp8GdnInputOutput<Layout>;
    static_assert(Schedule::kTileTokens == Capacity);
    static_assert(Geometry::kOutputRows == Output::kRows);
    const Output output{static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)};
    launch_fp8_a16_small_t_mma<Geometry, Capacity, Schedule, Output, true>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(weight.qdata),
        Fp8RowScales{static_cast<const __nv_bfloat16*>(weight.scales)}, output, x.ne[1], stream);
}

// [16384,5120]: sixteen K warps (1024-column groups) through 8 columns, eight through 24, four
// from 32.
template <int Capacity>
void launch_small_mma_5120(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                           cudaStream_t stream) {
    constexpr int kKWarps = Capacity <= 8 ? 16 : Capacity <= 24 ? 8 : 4;
    using Schedule        = Fp8A16SmallTMmaSchedule<kKWarps, Capacity, kKWarps == 16 ? 1 : 2>;
    launch_small_mma<Fp8GdnInputGeometry, k27bGdnInput, Capacity, Schedule>(x, weight, qkv, z,
                                                                            stream);
}

// The Flash-Next and Qwen4 parents: eight K64 warps (512-column groups) through the 24-column
// tile and four (256-column groups) beyond, the Flash-Next production schedule; K=2048 is four
// or eight groups, each CTA one 16-row tile.
template <class Geometry, GdnInputGeometry Layout, int Capacity>
void launch_small_mma_composed(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                               cudaStream_t stream) {
    using Schedule =
        typename Fp8FlashNextA16SmallTMmaProductionSchedule<Fp8FlashNextGdnInputGeometry,
                                                            Capacity>::Type;
    static_assert((Geometry::kInputRows % Schedule::kGroupK) == 0);
    launch_small_mma<Geometry, Layout, Capacity, Schedule>(x, weight, qkv, z, stream);
}

// Every GEMM row tile lies inside the q|k|v or z range, so whole-tile stores never straddle the
// two destinations. The final token tile is partial whenever T is not a tile multiple. T is split
// only where grid.y would exceed CUDA's limit; each slice offsets x, qkv, and z by its first
// column.
template <class Geometry, GdnInputGeometry Layout, class Schedule>
void launch_gemm(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                 cudaStream_t stream) {
    using Output = Fp8GdnInputOutput<Layout>;
    static_assert(Geometry::kOutputRows == Output::kRows);
    static_assert(Output::kQkvRows % Schedule::kBlockRows == 0);
    static_assert(Output::kZRows % Schedule::kBlockRows == 0);
    static_assert(Schedule::kSharedBytes <= 48 * 1024);
    for_each_token_slice(
        x.ne[1], Schedule::kBlockTokens, [&](std::int32_t offset, std::int32_t count) {
            const Tensor input = x.slice(1, offset, count);
            Tensor qkv_slice   = qkv.slice(1, offset, count);
            Tensor z_slice     = z.slice(1, offset, count);
            const dim3 grid(Geometry::kOutputRows / Schedule::kBlockRows,
                            static_cast<unsigned>(div_up(count, Schedule::kBlockTokens)));
            const Output output{static_cast<__nv_bfloat16*>(qkv_slice.data),
                                static_cast<__nv_bfloat16*>(z_slice.data)};
            fp8_a16_gemm_mma_kernel<Geometry, Schedule, false, Fp8RowScales>
                <<<grid, Schedule::kThreads, Schedule::kSharedBytes, stream>>>(
                    static_cast<const __nv_bfloat16*>(input.data),
                    static_cast<const std::uint8_t*>(weight.qdata),
                    Fp8RowScales{static_cast<const __nv_bfloat16*>(weight.scales)}, output, count);
            CUDA_CHECK(cudaGetLastError());
        });
}

// [16384,5120], measured on the RTX 5090: SIMT for the latency regime, bounded MMA column
// capacities, then amortized weight decode.
void launch_matrix_5120(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                        cudaStream_t stream) {
    using Geometry         = Fp8GdnInputGeometry;
    constexpr auto kLayout = k27bGdnInput;
    const int columns      = x.ne[1];
    if (columns == 2) return launch_exact<Geometry, kLayout, 2>(x, weight, qkv, z, stream);
    if (columns == 3) return launch_exact<Geometry, kLayout, 3>(x, weight, qkv, z, stream);
    if (columns == 4) return launch_exact<Geometry, kLayout, 4>(x, weight, qkv, z, stream);
    if (columns <= 8) return launch_small_mma_5120<8>(x, weight, qkv, z, stream);
    if (columns <= 16) return launch_small_mma_5120<16>(x, weight, qkv, z, stream);
    if (columns <= 24) return launch_small_mma_5120<24>(x, weight, qkv, z, stream);
    if (columns <= 32) return launch_small_mma_5120<32>(x, weight, qkv, z, stream);
    if (columns <= 64)
        return launch_gemm<Geometry, kLayout, Fp8A16GemmSchedule<32, 64, 128, 16, 16, 1, 3>>(
            x, weight, qkv, z, stream);
    if (columns <= 96)
        return launch_gemm<Geometry, kLayout, Fp8A16GemmSchedule<64, 96, 128, 64, 16, 1, 2>>(
            x, weight, qkv, z, stream);
    return launch_gemm<Geometry, kLayout, Fp8A16GemmSchedule<64, 128, 64, 32, 16, 2, 2>>(
        x, weight, qkv, z, stream);
}

// The composed parents, [16384,2560] (Flash-Next) and [12288,2048] (Qwen4): SIMT through 8
// columns, then a single small-T MMA tile per 16 parent rows through 40. The 40-column tile uses
// four K64 warps and 24 KiB of static shared memory. At T=48 the 64x64 GEMM is faster in the
// Flash-Next full-width verify graph. For 65..128 columns one 128-column GEMM token tile beats
// two 64-column tiles by 9%, while from 129 the 64x64 tile's finer token quantization wins again
// (within 4% of the 128-column tile at T=2048 and 4096). These frontiers are Flash-Next
// measurements on the RTX 5090; Qwen4 takes the same tiles and frontiers unmeasured (every tile
// divides K=2048 and both of its row ranges, 8192 and 4096).
template <class Geometry, GdnInputGeometry Layout>
void launch_matrix_composed(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                            cudaStream_t stream) {
    using Gemm64  = Fp8A16GemmSchedule<64, 64, 64, 32, 16, 2, 2>;
    using Gemm128 = Fp8A16GemmSchedule<64, 128, 64, 64, 16, 2, 2>;
    static_assert(kFp8LinearSmallTMax<Fp8FlashNextGdnInputGeometry> == 8);
    const int columns = x.ne[1];
    if (columns == 2) return launch_exact<Geometry, Layout, 2>(x, weight, qkv, z, stream);
    if (columns == 3) return launch_exact<Geometry, Layout, 3>(x, weight, qkv, z, stream);
    if (columns == 4) return launch_exact<Geometry, Layout, 4>(x, weight, qkv, z, stream);
    if (columns == 5) return launch_exact<Geometry, Layout, 5>(x, weight, qkv, z, stream);
    if (columns == 6) return launch_exact<Geometry, Layout, 6>(x, weight, qkv, z, stream);
    if (columns == 7) return launch_exact<Geometry, Layout, 7>(x, weight, qkv, z, stream);
    if (columns == 8) return launch_exact<Geometry, Layout, 8>(x, weight, qkv, z, stream);
    if (columns <= 16)
        return launch_small_mma_composed<Geometry, Layout, 16>(x, weight, qkv, z, stream);
    if (columns <= 24)
        return launch_small_mma_composed<Geometry, Layout, 24>(x, weight, qkv, z, stream);
    if (columns <= 32)
        return launch_small_mma_composed<Geometry, Layout, 32>(x, weight, qkv, z, stream);
    if (columns <= 40)
        return launch_small_mma_composed<Geometry, Layout, 40>(x, weight, qkv, z, stream);
    if (columns <= 64) return launch_gemm<Geometry, Layout, Gemm64>(x, weight, qkv, z, stream);
    if (columns <= 128) return launch_gemm<Geometry, Layout, Gemm128>(x, weight, qkv, z, stream);
    return launch_gemm<Geometry, Layout, Gemm64>(x, weight, qkv, z, stream);
}

} // namespace

void fp8_gdn_input_matrix_launch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                 cudaStream_t stream) {
    if (x.ne[1] < 2) {
        throw std::invalid_argument("fp8 gdn_input_proj matrix: T must be at least two");
    }
    switch (weight.k) {
    case Fp8GdnInputGeometry::kInputRows:
        launch_matrix_5120(x, weight, qkv, z, stream);
        return;
    case Fp8FlashNextGdnInputGeometry::kInputRows:
        launch_matrix_composed<Fp8FlashNextGdnInputGeometry, kFlashNextGdnInput>(x, weight, qkv, z,
                                                                                 stream);
        return;
    case Fp8Qwen4GdnInputGeometry::kInputRows:
        launch_matrix_composed<Fp8Qwen4GdnInputGeometry, kQwen4GdnInput>(x, weight, qkv, z, stream);
        return;
    default:
        throw std::invalid_argument("fp8 gdn_input_proj matrix: unsupported input rows");
    }
}

} // namespace ninfer::ops::detail
