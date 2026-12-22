#include "ops/launcher/iq_expert_partition.h"

#include "core/device.h"
#include "core/expert_mailbox.cuh"
#include "ninfer/ops/iq_expert_partition.h"
#include "ninfer/ops/iq_expert_record.h"
#include "ops/kernel/iq_pair_round_partition.h"
#include "ops/kernel/iq_rank_routes.cuh"
#include "ops/kernel/moe_partition.cuh"
#include "ops/kernel/partial_check.cuh"

#include <cub/block/block_radix_sort.cuh>

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

using IqPartition =
    MoePartitionGeometry<kIqExpertsPerLayer, kIqExpertRoutesPerToken, kIqPartitionMaxTokens, true>;

constexpr int kGroups          = kIqExpertHidden / 32;
constexpr int kPairThreads     = 128;
constexpr int kPairRankThreads = 32 * kIqPairRouteMaxTokens;
constexpr int kPairKeys        = 2 * kIqExpertsPerLayer;
// One thread per column and one warp per 32-column reach word on the 128-thread route.
static_assert(kPairThreads >= kIqPartitionMaxTokens && kPairThreads / 32 >= iq_pair::kColumnWords);

// One CTA computes the assignment for at most 128 columns and 320 experts. A thread gathers one
// column's routes into shared per-expert incidence masks, and warp ballots form each bank's column
// reach. After a block barrier, threads rank active mirrored experts from those masks. The
// block sorts both possible move keys per expert together; lane 0 scans them and emits
// the three 16-byte-aligned mask planes. The sort pads excess keys with sentinels;
// the prefix scan sees only the first two keys per expert. No pass rereads the route array.
template <int kThreads, bool Mixed>
__device__ void select_pair_partition(const std::int32_t* __restrict__ ids,
                                      const std::uint32_t* __restrict__ eligibility,
                                      IqPairRoundCost cost, std::uint32_t* __restrict__ partition,
                                      int tokens) {
    namespace pair               = iq_pair;
    constexpr int kKeysPerThread = (kPairKeys + kThreads - 1) / kThreads;
    using Sort                   = cub::BlockRadixSort<pair::Key, kThreads, kKeysPerThread>;
    __shared__ typename Sort::TempStorage sort;
    __shared__ pair::Round round;
    __shared__ pair::Key sorted[kPairKeys];
    __shared__ std::uint8_t remaining[kIqPartitionMaxTokens];
    const int thread = static_cast<int>(threadIdx.x);
    const int lane   = thread % 32;
    const int warp   = thread / 32;
    const bool any_copy =
        thread < kIqExpertsPerLayer / 32 &&
        (eligibility[2 * pair::kStride + thread] | eligibility[3 * pair::kStride + thread] |
         eligibility[kIqPairPrimaryCopyPlane * pair::kStride + thread]) != 0;
    if (!__syncthreads_or(any_copy)) {
        if (thread == 0) { pair::write_partition(eligibility, nullptr, {}, partition); }
        return;
    }
    for (int i = thread; i < kIqExpertsPerLayer * pair::kColumnWords; i += kThreads) {
        round.columns[i / pair::kColumnWords][i % pair::kColumnWords] = 0;
    }
    if constexpr (Mixed) {
        if (thread < 3) { round.mixed_reads[thread] = 0; }
    } else {
        if (thread < 3) { round.active[thread] = 0; }
        if (thread == 0) { round.mapped = 0; }
    }
    __syncthreads();
    int degree[2]{};
    if (thread < tokens) {
        int visited[kIqExpertRoutesPerToken];
#pragma unroll
        for (int j = 0; j < kIqExpertRoutesPerToken; ++j) {
            const int expert = pair::clamp_id(ids[thread * kIqExpertRoutesPerToken + j]);
            bool fresh       = true;
#pragma unroll
            for (int p = 0; p < j; ++p) { fresh &= visited[p] != expert; }
            visited[j] = expert;
            if (fresh && expert != kInactiveExpertRoute) {
                atomicOr(&round.columns[expert][warp], std::uint32_t{1} << lane);
                const int side = pair::owner(eligibility, expert);
                if (side != 0) { ++degree[side - 1]; }
            }
        }
        round.degree[0][thread] = static_cast<std::uint8_t>(degree[0]);
        round.degree[1][thread] = static_cast<std::uint8_t>(degree[1]);
    }
    if (warp < pair::kColumnWords) {
        for (int bank = 0; bank < 2; ++bank) {
            const auto reached = __ballot_sync(0xffffffffU, degree[bank] != 0);
            const auto single  = __ballot_sync(0xffffffffU, degree[bank] == 1);
            if (lane == 0) {
                round.reached[bank][warp] = reached;
                round.single[bank][warp]  = single;
            }
        }
    }
    __syncthreads();
    pair::Key keys[kKeysPerThread];
    bool mirrored = false;
#pragma unroll
    for (int i = 0; i < kKeysPerThread; ++i) {
        const int key_index = thread + i * kThreads;
        keys[i]             = pair::kSentinel<Mixed>;
        if (key_index >= kPairKeys) { continue; }
        const bool second = key_index >= kIqExpertsPerLayer;
        const int expert  = key_index % kIqExpertsPerLayer;
        int side          = -1;
        if (pair::any_column(round, expert)) {
            side    = pair::owner(eligibility, expert);
            keys[i] = pair::candidate<Mixed>(round, eligibility, cost, expert, side, second);
        }
        mirrored |= keys[i] != pair::kSentinel<Mixed>;
        // kIqExpertsPerLayer is warp-aligned, so all lanes agree on this branch.
        if constexpr (Mixed) {
            if (!second && side >= 0) {
                atomicAdd(&round.mixed_reads[side], cost.mixed_record_ns[expert * 3 + side]);
            }
        } else if (!second) {
            for (int card = 0; card < 3; ++card) {
                const auto active = __ballot_sync(0xffffffffU, side == card);
                if (lane == 0 && active != 0) { atomicAdd(&round.active[card], __popc(active)); }
            }
            if (cost.host_extra_record_ns != 0) {
                const bool mapped =
                    side == 0 &&
                    pair::contains(eligibility + kIqPairHostOwnerPlane * pair::kStride, expert);
                const auto active = __ballot_sync(0xffffffffU, mapped);
                if (lane == 0 && active != 0) { atomicAdd(&round.mapped, __popc(active)); }
            }
        }
    }
    if (!__syncthreads_or(mirrored)) {
        if (thread == 0) { pair::write_partition(eligibility, nullptr, {}, partition); }
        return;
    }
    // The all-ones sentinel follows every valid key (iq_pair's key bound).
    Sort(sort).SortBlockedToStriped(keys, 0, pair::kSortBits<Mixed>);
    for (int i = 0; i < kKeysPerThread; ++i) {
        const auto index = static_cast<unsigned>(i * kThreads) + threadIdx.x;
        if (index < kPairKeys) { sorted[index] = keys[i]; }
    }
    __syncthreads();
    if (thread == 0) {
        const auto best = pair::choose<Mixed>(round, sorted, kPairKeys, cost, remaining, tokens);
        pair::write_partition<Mixed>(eligibility, sorted, best, partition);
    }
}

template <bool Mixed>
__global__ void __launch_bounds__(kPairThreads)
    pair_round_partition(const std::int32_t* ids, const std::uint32_t* eligibility,
                         IqPairRoundCost cost, std::uint32_t* partition, int tokens) {
    select_pair_partition<kPairThreads, Mixed>(ids, eligibility, cost, partition, tokens);
}

// A compact row is the token's A8 activation in the helper's row-major planes: for every group g,
// the 32 codes (two 16-byte copies from the group-major I8G32 codes) at compact_codes[r][32 g]
// and the group scale at compact_scales[r][g]. The block strides over the N rows' 160 x 2 code
// units, then their 160 scales.
struct I8G32RowPayload {
    struct Args {
        const std::int8_t* codes;
        std::int64_t code_stride; // bytes between groups
        const float* params;
        std::int64_t param_stride; // floats between groups
        std::int8_t* compact_codes;
        float* compact_scales;
    };

    __device__ static void copy(const Args& a, const int* source, int count, int thread,
                                int threads) {
        for (int unit = thread; unit < count * kGroups * 2; unit += threads) {
            const int row    = unit / (kGroups * 2);
            const int group  = (unit / 2) % kGroups;
            const int half   = unit % 2;
            const auto* from = reinterpret_cast<const uint4*>(
                a.codes + group * a.code_stride + 32 * static_cast<std::int64_t>(source[row]) +
                16 * half);
            *reinterpret_cast<uint4*>(a.compact_codes +
                                      static_cast<std::int64_t>(row) * kIqExpertHidden +
                                      32 * group + 16 * half) = __ldg(from);
        }
        for (int unit = thread; unit < count * kGroups; unit += threads) {
            const int row                                                      = unit / kGroups;
            const int group                                                    = unit % kGroups;
            a.compact_scales[static_cast<std::int64_t>(row) * kGroups + group] = __ldg(
                a.params + group * a.param_stride + 2 * static_cast<std::int64_t>(source[row]));
        }
    }
};

struct PairMailboxSlot {
    expert_wire_cuda::DecodeSlot wire;
    ExpertCudaPacketTimes* times;
    std::int32_t* map;
    std::uint32_t* count;
};

PairMailboxSlot pair_slot(const IqPairMailboxBank& bank, std::uint32_t layer) {
    const auto& view = bank.view;
    return {expert_wire_cuda::decode_slot(view, layer),
            view.cuda_times == nullptr ? nullptr : &view.cuda_times->cuda[0][layer], bank.map,
            bank.count};
}

struct PairRequest {
    PairMailboxSlot slot;
    const std::uint32_t* excluded;
    std::int8_t* codes;
    float* scales;
    std::int32_t* ids;
    float* weights;
    bool guarded;
};

struct PairPublish {
    PairRequest request[2];
    const std::uint32_t* eligibility;
    IqPairRoundCost cost;
    std::uint32_t* primary;
};

// Two CTAs, one per mailbox. For T <= 8, the fused route uses eight warps per CTA to rank
// independently into shared arrays; a block barrier makes them visible to partition and pack.
// The preselected route uses four warps and reads global ids/weights. Both CTAs independently
// select the mirror partition when enabled. Only Hot writes the global ranks and primary mask.
// One thread packs its token's six routes. Warp ballots and a block barrier give the stable
// compact index; a shared inverse map lets the block stripe the 16-byte-aligned I8G32-to-A8
// copy directly into the pinned slot. Only the slot leader touches the guard and publication
// word. Every payload writer fences at system scope before the final CTA barrier.
template <bool kMirrors, bool kRank, bool Mixed = false,
          int kThreads = kRank ? kPairRankThreads : kPairThreads>
__global__ void __launch_bounds__(kThreads)
    pair_mailbox_publish(I8G32RowPayload::Args input, const std::int32_t* ids, const float* weights,
                         IqPairRouteSelection router, PairPublish publish, std::uint32_t layer,
                         int tokens) {
    namespace wire      = expert_wire_cuda;
    const auto& request = publish.request[blockIdx.x];
    const int thread    = static_cast<int>(threadIdx.x);
    const int lane      = thread % 32;
    const int warp      = thread / 32;
    wire::Ingress round{};
    if (thread == 0) { round = wire::ingress(request.slot.wire); }

    if constexpr (kRank) {
        // The wrapper admits the fused route selection only at tokens <= kIqPairRouteMaxTokens,
        // the rows IqRankRoutes holds. The no-op clamp states that bound to every reader below.
        tokens = tokens < kIqPairRouteMaxTokens ? tokens : kIqPairRouteMaxTokens;
        __shared__ IqRankRoutes ranked;
        iq_rank_routes(router.logits, router.bias, router.scale, tokens, router.stride,
                       router.experts, ranked);
        __syncthreads();
        if (blockIdx.x == 0 && thread < tokens * IqRankRoutes::kKeep) {
            router.ids[thread]     = ranked.ids[thread];
            router.weights[thread] = ranked.weights[thread];
        }
        ids     = ranked.ids;
        weights = ranked.weights;
    }

    const std::uint32_t* excluded = request.excluded;
    if constexpr (kMirrors) {
        alignas(16)
            __shared__ std::uint32_t partition[kIqPairPartitionPlanes * kIqPairMaskStrideWords];
        select_pair_partition<kThreads, Mixed>(ids, publish.eligibility, publish.cost, partition,
                                               tokens);
        __syncthreads();
        if (blockIdx.x == 0 && thread < IqPartition::kMaskWords) {
            publish.primary[thread] = partition[thread];
        }
        excluded = partition + (1 + blockIdx.x) * kIqPairMaskStrideWords;
    }

    constexpr int kMaxTokens   = kRank ? kIqPairRouteMaxTokens : kIqPartitionMaxTokens;
    constexpr int kBallotWords = (kMaxTokens + 31) / 32;
    __shared__ unsigned ballots[kBallotWords];
    __shared__ int source[kMaxTokens];
    __shared__ bool writable;
    int routes[kIqExpertRoutesPerToken];
    unsigned owned = 0U;
    if (thread < tokens) {
#pragma unroll
        for (int i = 0; i < kIqExpertRoutesPerToken; ++i) {
            const int id     = ids[thread * kIqExpertRoutesPerToken + i];
            const int expert = kRank ? id : iq_pair::clamp_id(id);
            routes[i]        = expert;
            owned |= expert != kInactiveExpertRoute && !iq_pair::contains(excluded, expert)
                         ? (1U << i)
                         : 0U;
        }
    }
    if (warp < kBallotWords) {
        const auto ballot = __ballot_sync(0xffffffffU, owned != 0U);
        if (lane == 0) { ballots[warp] = ballot; }
    }
    if (thread == 0) {
        writable = !request.guarded || wire::claim_writer(request.slot.wire, layer, round.sequence);
    }
    __syncthreads();
    int count = 0;
#pragma unroll
    for (int w = 0; w < kBallotWords; ++w) { count += __popc(ballots[w]); }
    if (thread == 0) { *request.slot.count = static_cast<std::uint32_t>(count); }
    if (thread < tokens) {
        int row = -1;
        if (owned != 0U) {
            if constexpr (kRank) {
                row = __popc(ballots[0] & ((1U << lane) - 1U));
            } else {
                row = __popc(ballots[warp] & ((1U << lane) - 1U));
                for (int w = 0; w < warp; ++w) { row += __popc(ballots[w]); }
            }
            source[row] = thread;
            if (writable) {
#pragma unroll
                for (int i = 0; i < kIqExpertRoutesPerToken; ++i) {
                    const int out    = row * kIqExpertRoutesPerToken + i;
                    const bool local = (owned & (1U << i)) == 0U;
                    request.ids[out] = local ? kInactiveExpertRoute : routes[i];
                    request.weights[out] =
                        local ? 0.0F : weights[thread * kIqExpertRoutesPerToken + i];
                }
            }
        }
        request.slot.map[thread] = row;
    }
    if (!writable) {
        if (thread == 0 && request.slot.times != nullptr) { request.slot.times->publish_end = 0; }
        return;
    }
    __syncthreads();
    input.compact_codes  = request.codes;
    input.compact_scales = request.scales;
    I8G32RowPayload::copy(input, source, count, thread, kThreads);
    __threadfence_system();
    __syncthreads();
    if (thread == 0) {
        wire::publish_request(request.slot.wire, layer, static_cast<std::uint32_t>(tokens),
                              static_cast<std::uint32_t>(count), round);
        if (request.guarded) {
            wire::Sequence(request.slot.wire.request->copy_guard)
                .store(0, cuda::memory_order_release);
        }
        if (request.slot.times != nullptr) { request.slot.times->publish_end = wire::now_ns(); }
    }
}

// Grid ceil(T/256), block 256: one thread owns all six routes of its token, so it can mark the
// token's contribution without atomics, shared memory or synchronization. T <= 4096.
__global__ void __launch_bounds__(kMoePrefillRoutesThreads)
    prefill_routes_with_map(const std::int32_t* __restrict__ ids, const float* __restrict__ weights,
                            const std::uint32_t* __restrict__ excluded,
                            std::int32_t* __restrict__ helper_ids,
                            float* __restrict__ helper_weights,
                            std::int32_t* __restrict__ column_map, int tokens) {
    const int token =
        static_cast<int>(blockIdx.x) * kMoePrefillRoutesThreads + static_cast<int>(threadIdx.x);
    if (token >= tokens) { return; }
    bool present = false;
#pragma unroll
    for (int slot = 0; slot < kIqExpertRoutesPerToken; ++slot) {
        const int i       = token * kIqExpertRoutesPerToken + slot;
        const int expert  = moe_clamped_expert<kIqExpertsPerLayer, true>(ids[i]);
        const bool owned  = expert >= 0 && !moe_bit_set(excluded, expert);
        helper_ids[i]     = owned ? expert : kInactiveExpertRoute;
        helper_weights[i] = owned ? weights[i] : 0.0F;
        present |= owned;
    }
    column_map[token] = present ? token : -1;
}

// iq_expert_prefill_activation: one thread per 16-byte unit. Units [0, T * 320) are the code
// halves (unit u: token u / 320, group (u / 2) % 160, half u % 2), then units of four scales
// (token v / 40, groups 4 (v % 40) .. 4 (v % 40) + 3). Every index stays below 2^31: T <= 4096.
constexpr int kActivationThreads = 256;
constexpr int kScaleUnits        = kGroups / 4;

__global__ void __launch_bounds__(kActivationThreads)
    prefill_activation_kernel(const std::int8_t* __restrict__ codes, std::int64_t code_stride,
                              const float* __restrict__ params, std::int64_t param_stride,
                              std::int8_t* __restrict__ out_codes, float* __restrict__ out_scales,
                              int tokens) {
    const int unit =
        static_cast<int>(blockIdx.x) * kActivationThreads + static_cast<int>(threadIdx.x);
    const int code_units = tokens * kGroups * 2;
    if (unit < code_units) {
        const int token  = unit / (kGroups * 2);
        const int group  = (unit / 2) % kGroups;
        const int half   = unit % 2;
        const auto* from = reinterpret_cast<const uint4*>(
            codes + group * code_stride + 32 * static_cast<std::int64_t>(token) + 16 * half);
        *reinterpret_cast<uint4*>(out_codes + static_cast<std::int64_t>(token) * kIqExpertHidden +
                                  32 * group + 16 * half) = __ldg(from);
        return;
    }
    const int scale_unit = unit - code_units;
    if (scale_unit >= tokens * kScaleUnits) { return; }
    const int token = scale_unit / kScaleUnits;
    const int first = 4 * (scale_unit % kScaleUnits);
    float4 value;
    value.x = __ldg(params + first * param_stride + 2 * static_cast<std::int64_t>(token));
    value.y = __ldg(params + (first + 1) * param_stride + 2 * static_cast<std::int64_t>(token));
    value.z = __ldg(params + (first + 2) * param_stride + 2 * static_cast<std::int64_t>(token));
    value.w = __ldg(params + (first + 3) * param_stride + 2 * static_cast<std::int64_t>(token));
    *reinterpret_cast<float4*>(out_scales + static_cast<std::int64_t>(token) * kGroups + first) =
        value;
}

// iq_expert_join: grid (5120 / (8 x 128), T), block 128; thread i of block (b, t) owns hidden rows
// [8 (128 b + i), +8) of token t: one 16-byte BF16 load and two FP32 float4 read-modify-writes. The
// loaded values are also classified by the optional check.
constexpr int kJoinThreads = 128;
constexpr int kJoinBlocks  = kIqExpertHidden / (8 * kJoinThreads);
static_assert(kJoinBlocks * 8 * kJoinThreads == kIqExpertHidden);

__device__ inline float widen_low(std::uint32_t pair) { return __uint_as_float(pair << 16U); }

__device__ inline float widen_high(std::uint32_t pair) {
    return __uint_as_float(pair & 0xFFFF0000U);
}

__device__ inline void add_partial(uint4 bits, float4& lo, float4& hi) {
    lo.x += widen_low(bits.x);
    lo.y += widen_high(bits.x);
    lo.z += widen_low(bits.y);
    lo.w += widen_high(bits.y);
    hi.x += widen_low(bits.z);
    hi.y += widen_high(bits.z);
    hi.z += widen_low(bits.w);
    hi.w += widen_high(bits.w);
}

__global__ void __launch_bounds__(kJoinThreads)
    join_kernel(const std::uint16_t* __restrict__ remote, int columns,
                const std::int32_t* __restrict__ compact_map, float* __restrict__ y,
                PartialCheck check) {
    const int token = static_cast<int>(blockIdx.y);
    const int c =
        compact_map == nullptr ? token : max(-1, min(__ldg(compact_map + token), columns - 1));
    if (c < 0) { return; }
    const int row =
        8 * (static_cast<int>(blockIdx.x) * kJoinThreads + static_cast<int>(threadIdx.x));
    const uint4 bits = __ldg(reinterpret_cast<const uint4*>(
        remote + static_cast<std::int64_t>(c) * kIqExpertHidden + row));
    auto* out =
        reinterpret_cast<float4*>(y + static_cast<std::int64_t>(token) * kIqExpertHidden + row);
    float4 lo = out[0];
    float4 hi = out[1];
    add_partial(bits, lo, hi);
    out[0] = lo;
    out[1] = hi;
    if (partial_suspect(check, bits)) { count_partial_faults(check, bits); }
}

constexpr int kPairJoinThreads  = 256;
constexpr int kResponseUnits    = kIqExpertHidden / 8; // 16-byte units of BF16.
constexpr int kUnitsPerPairLane = (kResponseUnits + kPairJoinThreads - 1) / kPairJoinThreads;

struct PairResponse {
    PairMailboxSlot slot;
    const uint4* partial;
    PartialCheck check;
};

// On each bank the leader of CTA 0 is the only bounded poller and failure writer, even if that
// token has no row. Other leaders poll just the banks this token reads. A leader acquires the
// word at system scope, then broadcasts its decision before any of the CTA's payload loads.
__device__ void stage_response(const PairResponse& response, std::uint32_t layer, int& row,
                               uint4 (&bits)[kUnitsPerPairLane]) {
    namespace wire = expert_wire_cuda;
    if (threadIdx.x == 0) {
        const bool owner = blockIdx.x == 0;
        const bool timed = owner && response.slot.times != nullptr;
        const auto start = timed ? wire::now_ns() : 0;
        const auto count = *response.slot.count;
        const int map    = response.slot.map[blockIdx.x];
        const bool valid =
            count != 0 &&
            (owner ? wire::acquire_response(response.slot.wire, layer, count)
                   : map >= 0 && wire::observe_response(response.slot.wire, layer, count));
        row = valid ? map : -1;
        if (timed) {
            response.slot.times->acquire_start = start;
            response.slot.times->acquire_end   = count == 0 ? start : wire::now_ns();
        }
    }
    __syncthreads();
    if (row < 0) { return; }
    const auto* source = response.partial + row * kResponseUnits;
#pragma unroll
    for (int i = 0; i < kUnitsPerPairLane; ++i) {
        const int unit = static_cast<int>(threadIdx.x) + i * kPairJoinThreads;
        if (unit < kResponseUnits) { bits[i] = source[unit]; }
    }
}

// One 256-thread CTA per original token, each thread handles up to three aligned vector units
// across its hidden dimension. H1's response is acquired and staged in registers before H2's
// wait starts on that CTA. Shared rows carry both leaders' acquire decisions. The barrier
// between banks preserves the ordered wait attribution on CTA 0, including on SKIP or failure.
// Absent responses do not even touch y. The staged values are classified by each bank's optional
// check, after the sums are stored. Dimensions (T <= 128) bound all offsets below 2^31.
__global__ void __launch_bounds__(kPairJoinThreads)
    pair_mailbox_acquire_join(PairResponse hot, PairResponse cold, std::uint32_t layer, float* y) {
    __shared__ int hot_row, cold_row;
    uint4 hot_bits[kUnitsPerPairLane], cold_bits[kUnitsPerPairLane];
    stage_response(hot, layer, hot_row, hot_bits);
    __syncthreads();
    stage_response(cold, layer, cold_row, cold_bits);
    if (hot_row < 0 && cold_row < 0) { return; }
    auto* out    = reinterpret_cast<float4*>(y + blockIdx.x * kIqExpertHidden);
    bool suspect = false;
#pragma unroll
    for (int i = 0; i < kUnitsPerPairLane; ++i) {
        const int unit = static_cast<int>(threadIdx.x) + i * kPairJoinThreads;
        if (unit < kResponseUnits) {
            float4 lo = out[2 * unit];
            float4 hi = out[2 * unit + 1];
            if (hot_row >= 0) {
                add_partial(hot_bits[i], lo, hi);
                suspect |= partial_suspect(hot.check, hot_bits[i]);
            }
            if (cold_row >= 0) {
                add_partial(cold_bits[i], lo, hi);
                suspect |= partial_suspect(cold.check, cold_bits[i]);
            }
            out[2 * unit]     = lo;
            out[2 * unit + 1] = hi;
        }
    }
    if (!suspect) { return; }
#pragma unroll 1
    for (int i = 0; i < kUnitsPerPairLane; ++i) {
        if (static_cast<int>(threadIdx.x) + i * kPairJoinThreads >= kResponseUnits) { break; }
        if (hot_row >= 0 && partial_suspect(hot.check, hot_bits[i])) {
            count_partial_faults(hot.check, hot_bits[i]);
        }
        if (cold_row >= 0 && partial_suspect(cold.check, cold_bits[i])) {
            count_partial_faults(cold.check, cold_bits[i]);
        }
    }
}

} // namespace

void iq_expert_partition_launch(const std::int8_t* x_codes, std::int64_t x_code_stride,
                                const float* x_params, std::int64_t x_param_stride,
                                const std::int32_t* expert_ids, const float* route_weights,
                                const std::uint32_t* local_experts, std::uint32_t* routed_local,
                                std::int32_t* compact_map, std::uint32_t* compact_count,
                                std::int8_t* compact_codes, float* compact_scales,
                                std::int32_t* compact_ids, float* compact_weights,
                                std::int32_t tokens, cudaStream_t stream) {
    moe_partition_kernel<IqPartition, I8G32RowPayload><<<1, IqPartition::kThreads, 0, stream>>>(
        I8G32RowPayload::Args{x_codes, x_code_stride, x_params, x_param_stride, compact_codes,
                              compact_scales},
        expert_ids, route_weights, local_experts, nullptr, nullptr, nullptr, nullptr, routed_local,
        compact_map, compact_count, compact_ids, compact_weights, tokens);
    CUDA_CHECK(cudaGetLastError());
}

void iq_pair_round_partition_launch(const std::int32_t* expert_ids,
                                    const std::uint32_t* eligibility, IqPairRoundCost cost,
                                    std::uint32_t* partition, std::int32_t tokens,
                                    cudaStream_t stream) {
    if (cost.mixed_record_ns != nullptr) {
        pair_round_partition<true>
            <<<1, kPairThreads, 0, stream>>>(expert_ids, eligibility, cost, partition, tokens);
    } else {
        pair_round_partition<false>
            <<<1, kPairThreads, 0, stream>>>(expert_ids, eligibility, cost, partition, tokens);
    }
    CUDA_CHECK(cudaGetLastError());
}

void iq_pair_mailbox_publish_launch(const I8G32Activation& x, const std::int32_t* expert_ids,
                                    const float* route_weights, IqPairRouteSelection router,
                                    const std::uint32_t* eligibility, IqPairRoundCost cost,
                                    std::uint32_t* primary,
                                    const std::array<const std::uint32_t*, 2>& excluded,
                                    const IqPairMailbox& banks, std::uint32_t layer,
                                    std::int32_t tokens, cudaStream_t stream) {
    PairPublish args{.request = {}, .eligibility = eligibility, .cost = cost, .primary = primary};
    for (std::size_t bank = 0; bank < banks.size(); ++bank) {
        const auto& view   = banks[bank].view;
        const auto& slot   = view.slots[layer];
        args.request[bank] = {
            pair_slot(banks[bank], layer),
            excluded[bank],
            static_cast<std::int8_t*>(slot.activations),
            static_cast<float*>(expert_slot_scales(slot.activations, view.capacity)),
            static_cast<std::int32_t*>(slot.ids),
            static_cast<float*>(slot.weights),
            expert_request_dma(view.import_route, static_cast<std::uint32_t>(tokens))};
    }
    const I8G32RowPayload::Args input{static_cast<const std::int8_t*>(x.codes.data),
                                      x.codes.nb[2],
                                      static_cast<const float*>(x.group_params.data),
                                      x.group_params.nb[2] /
                                          static_cast<std::int64_t>(sizeof(float)),
                                      nullptr,
                                      nullptr};
    if (router.logits != nullptr) {
        if (eligibility == nullptr) {
            pair_mailbox_publish<false, true><<<2, kPairRankThreads, 0, stream>>>(
                input, nullptr, nullptr, router, args, layer, tokens);
        } else if (cost.mixed_record_ns != nullptr) {
            pair_mailbox_publish<true, true, true><<<2, kPairRankThreads, 0, stream>>>(
                input, nullptr, nullptr, router, args, layer, tokens);
        } else {
            pair_mailbox_publish<true, true><<<2, kPairRankThreads, 0, stream>>>(
                input, nullptr, nullptr, router, args, layer, tokens);
        }
    } else if (eligibility == nullptr) {
        pair_mailbox_publish<false, false><<<2, kPairThreads, 0, stream>>>(
            input, expert_ids, route_weights, {}, args, layer, tokens);
    } else if (cost.mixed_record_ns != nullptr) {
        pair_mailbox_publish<true, false, true><<<2, kPairThreads, 0, stream>>>(
            input, expert_ids, route_weights, {}, args, layer, tokens);
    } else {
        pair_mailbox_publish<true, false><<<2, kPairThreads, 0, stream>>>(
            input, expert_ids, route_weights, {}, args, layer, tokens);
    }
    CUDA_CHECK(cudaGetLastError());
}

void iq_pair_mailbox_acquire_join_launch(const IqPairMailbox& banks, std::uint32_t layer, float* y,
                                         std::int32_t tokens,
                                         const std::array<PartialCheck, 2>& checks,
                                         cudaStream_t stream) {
    const auto response = [&](std::size_t bank) {
        return PairResponse{pair_slot(banks[bank], layer),
                            static_cast<const uint4*>(banks[bank].view.slots[layer].partial),
                            checks[bank]};
    };
    pair_mailbox_acquire_join<<<static_cast<unsigned>(tokens), kPairJoinThreads, 0, stream>>>(
        response(0), response(1), layer, y);
    CUDA_CHECK(cudaGetLastError());
}

void iq_expert_prefill_routes_launch(const std::int32_t* expert_ids, const float* route_weights,
                                     const std::uint32_t* local_experts, std::int32_t* helper_ids,
                                     float* helper_weights, std::int32_t* column_map,
                                     std::int32_t tokens, cudaStream_t stream) {
    if (column_map != nullptr) {
        prefill_routes_with_map<<<(tokens + kMoePrefillRoutesThreads - 1) /
                                      kMoePrefillRoutesThreads,
                                  kMoePrefillRoutesThreads, 0, stream>>>(
            expert_ids, route_weights, local_experts, helper_ids, helper_weights, column_map,
            tokens);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int entries = tokens * kIqExpertRoutesPerToken;
    moe_prefill_routes_kernel<kIqExpertsPerLayer, true>
        <<<(entries + kMoePrefillRoutesThreads - 1) / kMoePrefillRoutesThreads,
           kMoePrefillRoutesThreads, 0, stream>>>(expert_ids, route_weights, local_experts,
                                                  helper_ids, helper_weights, entries);
    CUDA_CHECK(cudaGetLastError());
}

void iq_expert_prefill_activation_launch(const std::int8_t* codes, std::int64_t code_stride,
                                         const float* params, std::int64_t param_stride,
                                         std::int8_t* out_codes, float* out_scales,
                                         std::int32_t tokens, cudaStream_t stream) {
    const int units = tokens * (kGroups * 2 + kScaleUnits);
    prefill_activation_kernel<<<(units + kActivationThreads - 1) / kActivationThreads,
                                kActivationThreads, 0, stream>>>(
        codes, code_stride, params, param_stride, out_codes, out_scales, tokens);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

// CTA l marks layer l's routed experts in a shared bitset (atomicOr); after a block barrier,
// threads stride over expert IDs and increment counts[l][e] when bit e is set.
// Entry indices stay below 6 * 4096.
constexpr int kRouteCountThreads = 256;

__global__ void __launch_bounds__(kRouteCountThreads)
    route_count_kernel(const std::int32_t* expert_ids, std::int64_t layer_stride, int entries,
                       int stride, std::int64_t* counts, const std::int32_t* offsets) {
    __shared__ unsigned routed[kIqExpertsPerLayer / 32];
    const int layer = static_cast<int>(blockIdx.x);
    if (threadIdx.x < kIqExpertsPerLayer / 32) { routed[threadIdx.x] = 0U; }
    __syncthreads();
    const std::int32_t* ids = expert_ids + layer * layer_stride;
    for (int i = static_cast<int>(threadIdx.x); i < entries; i += kRouteCountThreads) {
        const int expert = moe_clamped_expert<kIqExpertsPerLayer, true>(__ldg(ids + i));
        if (expert >= 0) { atomicOr(&routed[expert / 32], 1U << (expert % 32)); }
    }
    __syncthreads();
    const int first = offsets != nullptr ? offsets[layer] : layer * stride;
    const int end   = offsets != nullptr ? offsets[layer + 1] : first + stride;
    if (first < 0 || first > end || (offsets != nullptr && end > stride)) { return; }
    for (int expert = static_cast<int>(threadIdx.x);
         expert < kIqExpertsPerLayer && expert < end - first; expert += kRouteCountThreads) {
        if (((routed[expert / 32] >> (expert % 32)) & 1U) != 0U) { ++counts[first + expert]; }
    }
}

} // namespace

void iq_expert_route_counts_launch(const std::int32_t* expert_ids, std::int64_t layer_stride,
                                   std::int32_t tokens, std::int32_t layers, std::int32_t stride,
                                   std::int64_t* counts, const std::int32_t* offsets,
                                   cudaStream_t stream) {
    route_count_kernel<<<static_cast<unsigned>(layers), kRouteCountThreads, 0, stream>>>(
        expert_ids, layer_stride, kIqExpertRoutesPerToken * tokens, stride, counts, offsets);
    CUDA_CHECK(cudaGetLastError());
}

void iq_expert_join_launch(const std::uint16_t* remote, std::int32_t columns,
                           const std::int32_t* compact_map, float* y, std::int32_t tokens,
                           const PartialCheck& check, cudaStream_t stream) {
    join_kernel<<<dim3(kJoinBlocks, static_cast<unsigned>(tokens)), kJoinThreads, 0, stream>>>(
        remote, columns, compact_map, y, check);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
