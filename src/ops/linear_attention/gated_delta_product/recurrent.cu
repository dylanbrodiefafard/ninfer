// Sequential recurrence of gated_delta_product (ninfer/ops/gated_delta_product.h).
//
// The kernel shares Gated DeltaNet's register-resident state tile and its transition, normalize
// and readout bodies (gated_delta_net/recurrent.cuh): one GDP Householder update is exactly one
// GDN transition, with the token's log-decay on its first update and log-decay 0 (alpha = 1,
// exact) on the other two.
//
// Short sequences and snapshots map each 16-row state tile to four warps. A warp holds four
// value rows, with each lane owning four adjacent key columns. The prefill schedule maps each
// four-row tile to one warp. Each half warp owns two value rows and each lane holds one
// four-column vector from each half of the key dimension. The smaller groups shorten the FP32
// dot-product reductions and distribute Nano's 24 heads across more SMs. The schedules keep the
// state in registers and use no shared memory. Each tile reads only its own rows before writing,
// so the single-sequence operation may update its initial state in place.

#include "ops/linear_attention/gated_delta_product/launch.h"

#include "core/device.h"
#include "ninfer/ops/gated_delta_product.h"
#include "ops/linear_attention/gated_delta_net/recurrent.cuh"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops::detail::gated_delta_product {
namespace {

using gated_delta_net::apply_gdn_transition;
using gated_delta_net::kBlockDv;
using gated_delta_net::kDvPerWarp;
using gated_delta_net::kNumWarps;
using gated_delta_net::kQkPerLane;
using gated_delta_net::load_qk_lane;
using gated_delta_net::load_raw_qk_lane;
using gated_delta_net::load_value_lane;
using gated_delta_net::normalize_qk_lane;
using gated_delta_net::RawQkLane;
using gated_delta_net::RawValueLane;
using gated_delta_net::readout_and_store;
using gated_delta_net::store_qk_lane;

static_assert(gated_delta_net::kStateDim == kGdpKeyDim);
static_assert(kGdpValueDim % kBlockDv == 0);

constexpr std::int32_t kPrefillMinTokens  = 16;
constexpr int kStateTiles                 = kGdpValueDim / kBlockDv;
constexpr std::int64_t kHeadStateElements = std::int64_t{kGdpKeyDim} * kGdpValueDim;

struct Operands {
    const __nv_bfloat16* q;
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
    const float* g;
    const float* beta;
    __nv_bfloat16* out;
    std::int32_t heads;
    std::int32_t width; // tokens per lane
    float scale;
};

// Where a CTA reads its initial state and writes later states. Single: one state, written after
// the last token. Snapshot: a slot pool, written after every token.
struct SingleState {
    const float* read;
    float* write;
};

struct SnapshotState {
    float* states;
    const std::int32_t* initial_slots;
    const std::int32_t* snapshot_bases;
    std::int64_t slot_stride; // elements per slot, 8192 H
};

using StateTile = float[kDvPerWarp][kQkPerLane];

__device__ __forceinline__ void load_tile(StateTile& state, const float* head_state,
                                          std::uint32_t dv_base, std::uint32_t dqk_base) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        load_qk_lane(state[r], head_state + static_cast<std::int64_t>(dv_base + r) * kGdpKeyDim,
                     dqk_base);
    }
}

__device__ __forceinline__ void store_tile(const StateTile& state, float* head_state,
                                           std::uint32_t dv_base, std::uint32_t dqk_base) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        store_qk_lane(state[r], head_state + static_cast<std::int64_t>(dv_base + r) * kGdpKeyDim,
                      dqk_base);
    }
}

template <typename StateAccess>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    gated_delta_product_recurrent_kernel(Operands op, StateAccess access) {
    constexpr bool kSnapshot = std::is_same_v<StateAccess, SnapshotState>;
    const int lane           = threadIdx.x;
    const std::int32_t head  = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t batch = static_cast<std::int32_t>(blockIdx.y);
    const auto dv_base =
        static_cast<std::uint32_t>(blockIdx.z * kBlockDv + threadIdx.y * kDvPerWarp);
    const auto dqk_base            = static_cast<std::uint32_t>(lane * kQkPerLane);
    const std::int64_t head_offset = static_cast<std::int64_t>(head) * kHeadStateElements;

    __align__(16) StateTile state;
    if constexpr (kSnapshot) {
        load_tile(state,
                  access.states + access.initial_slots[batch] * access.slot_stride + head_offset,
                  dv_base, dqk_base);
    } else {
        load_tile(state, access.read + head_offset, dv_base, dqk_base);
    }

    for (std::int32_t token = 0; token < op.width; ++token) {
        // Head row of this batch lane's token: every per-token operand is indexed from it.
        const std::int64_t row =
            (static_cast<std::int64_t>(batch) * op.width + token) * op.heads + head;
        const float log_decay = op.g[row];
        float update_beta[kGdpUpdates];
        RawQkLane keys[kGdpUpdates];
        RawValueLane values[kGdpUpdates];
#pragma unroll
        for (int j = 0; j < kGdpUpdates; ++j) {
            const std::int64_t update = row * kGdpUpdates + j;
            update_beta[j]            = op.beta[update];
            keys[j]                   = load_raw_qk_lane(op.k + update * kGdpKeyDim, dqk_base);
            values[j] = load_value_lane(op.v + update * kGdpValueDim, lane, dv_base);
        }
        const RawQkLane query = load_raw_qk_lane(op.q + row * kGdpKeyDim, dqk_base);

#pragma unroll
        for (int j = 0; j < kGdpUpdates; ++j) {
            normalize_qk_lane<true>(keys[j].value, lane);
            apply_gdn_transition(state, keys[j].value, values[j].value, j == 0 ? log_decay : 0.0f,
                                 update_beta[j]);
        }
        readout_and_store<true>(state, query, op.out + row * kGdpValueDim, dv_base, lane, op.scale);

        if constexpr (kSnapshot) {
            store_tile(state,
                       access.states + (access.snapshot_bases[batch] + token) * access.slot_stride +
                           head_offset,
                       dv_base, dqk_base);
        }
    }

    if constexpr (!kSnapshot) { store_tile(state, access.write + head_offset, dv_base, dqk_base); }
}

__global__ void __launch_bounds__(kWarpSize, 2)
    gated_delta_product_prefill_kernel(Operands op, SingleState access) {
    constexpr int kGroup    = kWarpSize / 2;
    constexpr int kRows     = kDvPerWarp / 2;
    constexpr int kColumns  = kGdpKeyDim / kGroup;
    constexpr int kVectors  = kColumns / kQkPerLane;
    const int lane          = static_cast<int>(threadIdx.x) % kGroup;
    const int group         = static_cast<int>(threadIdx.x) / kGroup;
    const std::int32_t head = static_cast<std::int32_t>(blockIdx.x);
    const int first_value   = static_cast<int>(blockIdx.z) * kDvPerWarp + group * kRows;
    const auto head_offset  = static_cast<std::int64_t>(head) * kHeadStateElements;
    const auto key_offset   = [lane](int vector) {
        return static_cast<std::uint32_t>((vector * kGroup + lane) * kQkPerLane);
    };
    using Vector = float[kVectors][kQkPerLane];
    __align__(16) Vector state[kRows];
#pragma unroll
    for (int row = 0; row < kRows; ++row) {
#pragma unroll
        for (int vec = 0; vec < kVectors; ++vec) {
            load_qk_lane(state[row][vec],
                         access.read + head_offset + (first_value + row) * kGdpKeyDim,
                         key_offset(vec));
        }
    }
    const auto normalize = [&](const __nv_bfloat16* source, Vector& normalized) {
        float norm = 0.0f;
#pragma unroll
        for (int vec = 0; vec < kVectors; ++vec) {
            const auto raw = load_raw_qk_lane(source, key_offset(vec));
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) {
                normalized[vec][c] = raw.value[c];
                norm += raw.value[c] * raw.value[c];
            }
        }
        const float inv_norm = rsqrtf(warp_sum<kGroup>(norm) + gated_delta_net::kQkL2NormEps);
#pragma unroll
        for (int vec = 0; vec < kVectors; ++vec) {
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) { normalized[vec][c] *= inv_norm; }
        }
    };
    const auto dot = [](const Vector& left, const Vector& right) {
        float partial = 0.0f;
#pragma unroll
        for (int vec = 0; vec < kVectors; ++vec) {
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) { partial += left[vec][c] * right[vec][c]; }
        }
        return warp_sum<kGroup>(partial);
    };
    for (std::int32_t token = 0; token < op.width; ++token) {
        const std::int64_t head_row = static_cast<std::int64_t>(token) * op.heads + head;
#pragma unroll
        for (int step = 0; step < kGdpUpdates; ++step) {
            const auto update = head_row * kGdpUpdates + step;
            const float alpha = step == 0 ? expf(op.g[head_row]) : 1.0f;
            const float beta  = op.beta[update];
            const float v_local =
                lane < kRows ? __bfloat162float(op.v[update * kGdpValueDim + first_value + lane])
                             : 0.0f;
            Vector key;
            normalize(op.k + update * kGdpKeyDim, key);
#pragma unroll
            for (int row = 0; row < kRows; ++row) {
                const float v     = __shfl_sync(kFullWarpMask, v_local, row, kGroup);
                const float delta = beta * (v - alpha * dot(state[row], key));
#pragma unroll
                for (int vec = 0; vec < kVectors; ++vec) {
#pragma unroll
                    for (int c = 0; c < kQkPerLane; ++c) {
                        state[row][vec][c] = alpha * state[row][vec][c] + delta * key[vec][c];
                    }
                }
            }
        }
        Vector query;
        normalize(op.q + head_row * kGdpKeyDim, query);
#pragma unroll
        for (int row = 0; row < kRows; ++row) {
            const float value = dot(state[row], query);
            if (lane == row) {
                op.out[head_row * kGdpValueDim + first_value + row] =
                    __float2bfloat16(value * op.scale);
            }
        }
    }
#pragma unroll
    for (int row = 0; row < kRows; ++row) {
#pragma unroll
        for (int vec = 0; vec < kVectors; ++vec) {
            store_qk_lane(state[row][vec],
                          access.write + head_offset + (first_value + row) * kGdpKeyDim,
                          key_offset(vec));
        }
    }
}

Operands operands(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                  const Tensor& beta, Tensor& out, std::int32_t width) {
    return {static_cast<const __nv_bfloat16*>(q.data),
            static_cast<const __nv_bfloat16*>(k.data),
            static_cast<const __nv_bfloat16*>(v.data),
            static_cast<const float*>(g.data),
            static_cast<const float*>(beta.data),
            static_cast<__nv_bfloat16*>(out.data),
            q.ne[1],
            width,
            1.0f / std::sqrt(static_cast<float>(kGdpKeyDim))};
}

} // namespace

void launch_recurrent(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                      const Tensor& beta, const Tensor& state_in, Tensor& state_out, Tensor& out,
                      cudaStream_t stream) {
    const SingleState access{static_cast<const float*>(state_in.data),
                             static_cast<float*>(state_out.data)};
    const auto input = operands(q, k, v, g, beta, out, q.ne[2]);
    if (q.ne[2] >= kPrefillMinTokens) {
        const dim3 grid(static_cast<unsigned>(q.ne[1]), 1, kGdpValueDim / kDvPerWarp);
        gated_delta_product_prefill_kernel<<<grid, kWarpSize, 0, stream>>>(input, access);
    } else {
        const dim3 grid(static_cast<unsigned>(q.ne[1]), 1, kStateTiles);
        const dim3 block(kWarpSize, kNumWarps, 1);
        gated_delta_product_recurrent_kernel<<<grid, block, 0, stream>>>(input, access);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_recurrent_snapshot(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                               const Tensor& beta, Tensor& states,
                               const Tensor& initial_state_slots, const Tensor& snapshot_base_slots,
                               Tensor& out, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(q.ne[1]), static_cast<unsigned>(q.ne[3]), kStateTiles);
    const dim3 block(kWarpSize, kNumWarps, 1);
    const SnapshotState access{static_cast<float*>(states.data),
                               static_cast<const std::int32_t*>(initial_state_slots.data),
                               static_cast<const std::int32_t*>(snapshot_base_slots.data),
                               kHeadStateElements * states.ne[2]};
    gated_delta_product_recurrent_kernel<<<grid, block, 0, stream>>>(
        operands(q, k, v, g, beta, out, q.ne[2]), access);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail::gated_delta_product
