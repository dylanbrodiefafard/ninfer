#include "ops/launcher/moe_expert_partition.h"

#include "core/device.h"
#include "ninfer/ops/moe_expert_record.h"
#include "ninfer/ops/moe_helper_contract.h"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/moe_partition.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

using FlashNextPartition =
    MoePartitionGeometry<kMoeHelperExperts, kMoeHelperRoutesPerToken, kMoeHelperMaxTokens>;
static_assert(FlashNextPartition::kMaskWords == kMoeExpertMaskWords &&
              kMoePartitionInactiveExpert == kMoeHelperInactiveExpert &&
              static_cast<int>(MoeMirrorSide::Primary) == 0);

// A compact row is the token's BF16 activation row [2560]: the block strides over the N rows'
// 320 16-byte units, each a coalesced 16-byte copy.
struct Bf16RowPayload {
    struct Args {
        const std::uint16_t* x;
        std::uint16_t* compact_x;
    };

    static constexpr int kRowUnits = kMoeHidden / 8;

    __device__ static void copy(const Args& a, const int* source, int count, int thread,
                                int threads) {
        for (int unit = thread; unit < count * kRowUnits; unit += threads) {
            const int row    = unit / kRowUnits;
            const int offset = 8 * (unit % kRowUnits);
            store_vec(a.compact_x + static_cast<std::int64_t>(row) * kMoeHidden + offset,
                      load_vec<uint4>(a.x + static_cast<std::int64_t>(source[row]) * kMoeHidden +
                                      offset));
        }
    }
};

constexpr int kPrefillJoinThreads    = 256;
constexpr int kJoinElementsPerThread = 8;

// Grid ceil(2560 T / 8 / 256), block 256: thread i adds elements 8 i .. 8 i + 7 of the flat
// [T][2560] partial and helper (2560 is a multiple of 8, so a vector never straddles a token) in
// FP32 and rounds each sum once to BF16 (two float4 and one 16-byte load, one 16-byte store).
__global__ void __launch_bounds__(kPrefillJoinThreads)
    moe_expert_prefill_join_kernel(const float* __restrict__ partial,
                                   const std::uint16_t* __restrict__ helper,
                                   std::uint16_t* __restrict__ y, std::int64_t vectors) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * kPrefillJoinThreads +
                           static_cast<std::int64_t>(threadIdx.x);
    if (i >= vectors) { return; }
    const std::int64_t base = i * kJoinElementsPerThread;
    const float4 a          = load_vec<float4>(partial + base);
    const float4 b          = load_vec<float4>(partial + base + 4);
    const uint4 h           = load_vec<uint4>(helper + base);
    const auto widen        = [](unsigned bits, bool high) {
        return __uint_as_float(high ? (bits & 0xffff0000U) : (bits << 16U));
    };
    uint4 out;
    const float sums[8] = {a.x + widen(h.x, false), a.y + widen(h.x, true),
                           a.z + widen(h.y, false), a.w + widen(h.y, true),
                           b.x + widen(h.z, false), b.y + widen(h.z, true),
                           b.z + widen(h.w, false), b.w + widen(h.w, true)};
    unsigned packed[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const __nv_bfloat162 pair = __floats2bfloat162_rn(sums[2 * k], sums[2 * k + 1]);
        packed[k]                 = *reinterpret_cast<const unsigned*>(&pair);
    }
    out = make_uint4(packed[0], packed[1], packed[2], packed[3]);
    store_vec(y + base, out);
}

} // namespace

void moe_expert_prefill_routes_launch(const std::int32_t* expert_ids, const float* route_weights,
                                      const std::uint32_t* local_experts, std::int32_t* helper_ids,
                                      float* helper_weights, std::int32_t tokens,
                                      cudaStream_t stream) {
    const int entries = tokens * kMoeHelperRoutesPerToken;
    moe_prefill_routes_kernel<kMoeHelperExperts>
        <<<(entries + kMoePrefillRoutesThreads - 1) / kMoePrefillRoutesThreads,
           kMoePrefillRoutesThreads, 0, stream>>>(expert_ids, route_weights, local_experts,
                                                  helper_ids, helper_weights, entries);
    CUDA_CHECK(cudaGetLastError());
}

void moe_expert_prefill_join_launch(const float* partial, const std::uint16_t* helper,
                                    std::uint16_t* y, std::int32_t tokens, cudaStream_t stream) {
    const std::int64_t vectors =
        static_cast<std::int64_t>(tokens) * kMoeHidden / kJoinElementsPerThread;
    moe_expert_prefill_join_kernel<<<static_cast<unsigned>((vectors + kPrefillJoinThreads - 1) /
                                                           kPrefillJoinThreads),
                                     kPrefillJoinThreads, 0, stream>>>(partial, helper, y, vectors);
    CUDA_CHECK(cudaGetLastError());
}

void moe_expert_partition_launch(const std::uint16_t* x, const std::int32_t* expert_ids,
                                 const float* route_weights, const std::uint32_t* local_experts,
                                 const std::uint64_t* expert_ptr, const std::uint64_t* host_ptr,
                                 const std::int32_t* mirror_slots, const std::int32_t* mirror_side,
                                 std::uint32_t* routed_local, std::int32_t* compact_map,
                                 std::uint32_t* compact_count, std::uint16_t* compact_x,
                                 std::int32_t* compact_ids, float* compact_weights,
                                 std::int32_t tokens, cudaStream_t stream) {
    moe_partition_kernel<FlashNextPartition, Bf16RowPayload>
        <<<1, FlashNextPartition::kThreads, 0, stream>>>(
            Bf16RowPayload::Args{x, compact_x}, expert_ids, route_weights, local_experts,
            expert_ptr, host_ptr, mirror_slots, mirror_side, routed_local, compact_map,
            compact_count, compact_ids, compact_weights, tokens);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
