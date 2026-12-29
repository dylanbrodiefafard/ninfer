// A8 route of the registered MXFP8 Linear problems (mxfp8_a8_plan.h).

#include "ops/linear/fp8/mxfp8_a8_plan.h"

#include "core/device.h"
#include "ops/common/memory.cuh"
#include "ops/common/ue8m0.cuh"
#include "ops/linear/fp8/fp8_output.cuh"
#include "ops/linear/fp8/mxfp8_a8_mma.cuh"
#include "ops/linear/fp8/mxfp8_config.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

constexpr int kQuantizeThreads = 256;

// The MXFP8 activation codec over x viewed as one flat run of T x K values (K % 32 == 0, so a
// 32-value group never spans two tokens): thread i owns values 8 i .. 8 i + 7, four consecutive
// lanes one group. The group's largest magnitude, reduced over its four lanes, gives the UE8M0
// exponent (ue8m0.cuh); each lane writes its eight codes and lane 0 of the group the scale byte.
// `octets` = T K / 8 is a multiple of four, so a group's lanes are active or inactive together and
// the shuffles name exactly their own group.
__global__ __launch_bounds__(kQuantizeThreads) void mxfp8_a8_quantize_kernel(
    const __nv_bfloat16* __restrict__ x, std::uint8_t* __restrict__ codes,
    std::uint8_t* __restrict__ scales, std::int64_t octets) {
    const std::int64_t octet =
        static_cast<std::int64_t>(blockIdx.x) * kQuantizeThreads + threadIdx.x;
    if (octet >= octets) { return; }
    const int lane            = static_cast<int>(threadIdx.x) & 31;
    const unsigned group_mask = 0xFU << (lane & ~3);

    const uint4 packed = load_vec<uint4>(x + octet * 8);
    float values[2][4];
    const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    float amax                   = 0.0F;
#pragma unroll
    for (int word = 0; word < 4; ++word) {
        const float low                      = __uint_as_float(words[word] << 16);
        const float high                     = __uint_as_float(words[word] & 0xFFFF0000U);
        values[word / 2][2 * (word % 2)]     = low;
        values[word / 2][2 * (word % 2) + 1] = high;
        amax                                 = fmaxf(amax, fmaxf(fabsf(low), fabsf(high)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(group_mask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(group_mask, amax, 2));

    const int exponent = ue8m0_group_exponent(amax);
    store_vec(codes + octet * 8,
              make_uint2(encode_e4m3x4(values[0], exponent), encode_e4m3x4(values[1], exponent)));
    if ((lane & 3) == 0) { scales[octet / 4] = static_cast<std::uint8_t>(exponent + kUe8m0Bias); }
}

void launch_quantize(const Tensor& x, Mxfp8A8Workspace workspace, cudaStream_t stream) {
    const std::int64_t octets = static_cast<std::int64_t>(x.ne[0]) * x.ne[1] / 8;
    const std::int64_t blocks = (octets + kQuantizeThreads - 1) / kQuantizeThreads;
    if (blocks > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("mxfp8 A8 quantize: T x K exceeds the grid");
    }
    mxfp8_a8_quantize_kernel<<<static_cast<unsigned>(blocks), kQuantizeThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), workspace.codes, workspace.scales, octets);
    CUDA_CHECK(cudaGetLastError());
}

// 128 tokens x 128 rows per CTA, eight warps of 64 x 32, two K stages (66 KiB), one CTA per SM.
using Mxfp8A8Schedule = Fp8MmaSchedule<128, 128, 128, 2, 4, 2, 1, Cache::cg, Cache::cg,
                                       Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>;

template <class Geometry, bool FullTokens>
void launch_gemm(Mxfp8A8Workspace workspace, const Weight& weight, Tensor& out, std::int32_t tokens,
                 cudaStream_t stream) {
    using Schedule             = Mxfp8A8Schedule;
    constexpr int kSharedBytes = kMxfp8A8SharedBytes<Schedule>;
    constexpr auto kernel =
        mxfp8_a8_mma_kernel<Geometry, Schedule, FullTokens, Fp8ContiguousOutput>;
    static const cudaError_t kConfigured =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes);
    CUDA_CHECK(kConfigured);
    constexpr std::int64_t kRowTiles = Geometry::kOutputRows / Schedule::kBlockRows;
    const std::int64_t blocks =
        kRowTiles * ((tokens + Schedule::kBlockTokens - 1) / Schedule::kBlockTokens);
    kernel<<<static_cast<unsigned>(blocks), Schedule::kThreads, kSharedBytes, stream>>>(
        workspace.codes, workspace.scales, static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const std::uint8_t*>(weight.scales), tokens,
        Fp8ContiguousOutput{static_cast<__nv_bfloat16*>(out.data), Geometry::kOutputRows});
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry>
constexpr bool kA8Geometry = (Geometry::kOutputRows % Mxfp8A8Schedule::kBlockRows) == 0 &&
                             (Geometry::kInputRows % Mxfp8A8Schedule::kBlockK) == 0;

template <class Geometry>
void launch_problem(const Tensor& x, const Weight& weight, Tensor& out, Mxfp8A8Workspace workspace,
                    cudaStream_t stream) {
    if constexpr (kA8Geometry<Geometry>) {
        launch_quantize(x, workspace, stream);
        const std::int32_t tokens = x.ne[1];
        if ((tokens % Mxfp8A8Schedule::kBlockTokens) == 0) {
            launch_gemm<Geometry, true>(workspace, weight, out, tokens, stream);
        } else {
            launch_gemm<Geometry, false>(workspace, weight, out, tokens, stream);
        }
    } else {
        throw std::invalid_argument("mxfp8 A8: the problem has no A8 route");
    }
}

} // namespace

bool mxfp8_a8_problem(std::int32_t output_rows, std::int32_t input_rows) noexcept {
    return is_mxfp8_linear_problem(output_rows, input_rows) &&
           (output_rows % Mxfp8A8Schedule::kBlockRows) == 0 &&
           (input_rows % Mxfp8A8Schedule::kBlockK) == 0;
}

void launch_mxfp8_a8_linear(const Tensor& x, const Weight& weight, Tensor& out,
                            Mxfp8A8Workspace workspace, cudaStream_t stream) {
    if (x.ne[1] <= 0 || !mxfp8_a8_problem(weight.n, weight.k)) {
        throw std::invalid_argument("mxfp8 A8: invalid exact problem");
    }
    if (workspace.codes == nullptr || workspace.scales == nullptr) {
        throw std::invalid_argument("mxfp8 A8 requires caller workspace");
    }
    switch (resolve_mxfp8_problem(weight.n, weight.k)) {
    case Mxfp8Problem::LatentDown:
        launch_problem<Mxfp8LatentDownGeometry>(x, weight, out, workspace, stream);
        return;
    case Mxfp8Problem::LatentUp:
        launch_problem<Mxfp8LatentUpGeometry>(x, weight, out, workspace, stream);
        return;
    case Mxfp8Problem::SharedUp:
        launch_problem<Mxfp8SharedUpGeometry>(x, weight, out, workspace, stream);
        return;
    case Mxfp8Problem::SharedDown:
        launch_problem<Mxfp8SharedDownGeometry>(x, weight, out, workspace, stream);
        return;
    case Mxfp8Problem::DenseUp:
        launch_problem<Mxfp8DenseUpGeometry>(x, weight, out, workspace, stream);
        return;
    case Mxfp8Problem::DenseDown:
        launch_problem<Mxfp8DenseDownGeometry>(x, weight, out, workspace, stream);
        return;
    case Mxfp8Problem::GdpOut:
        launch_problem<Mxfp8GdpOutGeometry>(x, weight, out, workspace, stream);
        return;
    case Mxfp8Problem::MtpProject:
        launch_problem<Mxfp8MtpProjectGeometry>(x, weight, out, workspace, stream);
        return;
    case Mxfp8Problem::GdpQkv:
        launch_problem<Mxfp8GdpQkvGeometry>(x, weight, out, workspace, stream);
        return;
    case Mxfp8Problem::GdpGate:
        launch_problem<Mxfp8GdpGateGeometry>(x, weight, out, workspace, stream);
        return;
    case Mxfp8Problem::KeyValue:
        launch_problem<Mxfp8KeyValueGeometry>(x, weight, out, workspace, stream);
        return;
    case Mxfp8Problem::Vocabulary:
        launch_problem<Mxfp8VocabularyGeometry>(x, weight, out, workspace, stream);
        return;
    }
    throw std::logic_error("mxfp8 A8: an admitted problem has no route");
}

} // namespace ninfer::ops::detail
