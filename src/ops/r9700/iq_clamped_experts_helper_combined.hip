// Combined projection kernels of iq_clamped_experts_helper on the R9700: one gate|up and one down
// launch for all codecs of a mixed call. They have their own translation unit (see
// iq_clamped_experts_helper_kernels.cuh).
//
// Grids and block shapes are those of the homogeneous schedule: (36 row blocks, S slots) with
// GateUpShape and (80 row blocks, S slots) with DownShape, S = combined_slots(max_tokens). The group
// kernel deals the S slots of a row block to the codecs that have items (deal_slots). A workgroup
// finds its codec once and then runs that codec's item loop, so no value of one codec's decode is
// live in another's. A codec's list is the one the separate mixed launches read.
//
// Local memory holds the layout of the workgroup's own codec, in an allocation of the largest one.
// The down kernel joins contributions and publishes the completion signal as the homogeneous down
// kernel does. Slots without an item skip the projection, but write zero rows and count themselves.

#include "ninfer/ops/iq_expert_record.h"
#include "ops/r9700/iq_clamped_experts_helper_kernels.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace ninfer::ops {
namespace {

using Buckets = std::make_index_sequence<kIqBuckets>;

template <template <class, int> class Lds, int Cap, std::size_t... Bucket>
constexpr std::size_t largest_lds(std::index_sequence<Bucket...>) {
    return std::max({sizeof(Lds<Codec<combined_codec(Bucket)>, Cap>)...});
}

template <int Cap, std::size_t... Bucket>
constexpr int fewest_gate_up_waves(std::index_sequence<Bucket...>) {
    return std::min({kGateUpWaves<combined_codec(Bucket), Cap>...});
}

template <int Cap, std::size_t... Bucket>
constexpr int fewest_down_waves(std::index_sequence<Bucket...>) {
    return std::min({kDownWaves<combined_codec(Bucket), Cap>...});
}

// A workgroup's part of the call: items first, first + step, ... of the `items` in its bucket's list.
struct Part {
    int bucket; // kIqBuckets without an item
    int base;   // the bucket's first item in the projection's list
    int items;
    int first;
    int step;
};

__device__ __forceinline__ Part part_of(const Params& p, int projection, int slot) {
    const int lists = projection * kIqBuckets;
    Part part{kIqBuckets, 0, 0, 0, 1};
    int begin = 0;
#pragma unroll
    for (int bucket = 0; bucket < kIqBuckets; ++bucket) {
        const int dealt = static_cast<int>(*constant(p.control + kMixedSlots + lists + bucket));
        if (slot >= begin && slot < begin + dealt) {
            part.bucket = bucket;
            part.first  = slot - begin;
            part.step   = dealt;
        }
        begin += dealt;
    }
    part.bucket = __builtin_amdgcn_readfirstlane(part.bucket);
    if (part.bucket < kIqBuckets) {
        part.items = static_cast<int>(*constant(p.control + lists + part.bucket));
        part.base  = static_cast<int>(*constant(p.control + kMixedCounts + lists + part.bucket));
    }
    return part;
}

// Calls run<codec>() for the codec of `bucket`, and nothing for kIqBuckets.
template <class Run, std::size_t... Bucket>
__device__ __forceinline__ void with_codec(int bucket, Run&& run, std::index_sequence<Bucket...>) {
    static_cast<void>(((bucket == static_cast<int>(Bucket)
                            ? (run.template operator()<combined_codec(Bucket)>(), true)
                            : false) ||
                       ...));
}

template <IqExpertCodec CodecId, int Cap>
__device__ __forceinline__ void gate_up_part(GateUpLds<Codec<CodecId>, Cap>& lds, const Params& p,
                                             int row_block, const Part& part) {
    using C          = Codec<CodecId>;
    const auto* list = constant(p.items) + part.base;
    TableStage<C, GateUpShape::kThreads, (Cap > 1)> tables;
    Item next = load_item(list + part.first);
    if constexpr (!kPlaneBooks<C>) { tables.load(); }
    bool pending = true;
    for (int i = part.first; i < part.items; i += part.step) {
        const Item item = next;
        if (i + part.step < part.items) { next = load_item(list + i + part.step); }
        const GlobalBytes plane =
            global_bytes(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(item.record)));
        if constexpr (kPlaneBooks<C>) {
            tables.load(plane + std::size_t{kIqGateUpTiles} * kIqGateUpKb * C::kBytes);
        }
        if (item.tokens == 1) {
            gate_up_item_ksplit<CodecId, Cap, 1, Path::Simt>(lds, p, row_block, item.first, 1,
                                                             plane, tables, pending);
        } else if constexpr (Cap > 1) {
            gate_up_w8<CodecId, Cap>(lds, p, row_block, item.first, item.tokens, plane, tables,
                                     pending);
        }
        pending = kPlaneBooks<C>;
        lds_barrier(); // the item's LDS reads precede the next item's writes
    }
}

template <IqExpertCodec CodecId, int Cap>
__device__ __forceinline__ void down_part(DownLds<Codec<CodecId>, Cap>& lds, const Params& p,
                                          int row_block, const Part& part) {
    using C          = Codec<CodecId>;
    const auto* list = constant(p.down_items) + part.base;
    TableStage<C, DownShape::kThreads, (Cap > 1)> tables;
    Item next = load_item(list + part.first);
    if constexpr (!kPlaneBooks<C>) { tables.load(); }
    // The item after `next`, loaded an item ahead as in down_kernel.
    Item after{};
    if (part.first + part.step < part.items) { after = load_item(list + part.first + part.step); }
    bool pending = true;
    for (int i = part.first; i < part.items; i += part.step) {
        const Item item = next;
        const bool more = i + part.step < part.items;
        next            = after;
        if (i + 2 * part.step < part.items) { after = load_item(list + i + 2 * part.step); }
        const GlobalBytes plane = down_plane(item, 0);
        if constexpr (kPlaneBooks<C>) {
            tables.load(plane + std::size_t{kIqDownTiles} * kIqDownKb * C::kBytes);
        }
        // IQ1_M goes without the touch of the next item's first chunk: with it, the Simt loop of caps
        // 4 and 5 reaches the 120 VGPRs of its occupancy target, and the compiler then waits for the
        // table reads of every sub-block in turn.
        const GlobalBytes follow =
            more && CodecId != IqExpertCodec::Iq1M
                ? down_plane(next, 0) + wave_chunk_offset<CodecId>(row_block)
                : nullptr;
        if (item.tokens == 1) {
            down_item_ksplit<CodecId, Cap, 1, Path::Simt>(lds, p, row_block, item.first, 1, plane,
                                                          follow, tables, pending);
        } else if constexpr (Cap > 1) {
            down_w8<CodecId, Cap>(lds, p, row_block, item.first, item.tokens, plane, follow, tables,
                                  pending);
        }
        pending = kPlaneBooks<C>;
        lds_barrier(); // the item's LDS reads precede the next item's writes
    }
    // The joins follow all of the part's projections, so that no item waits for one.
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = part.first; i < part.items; i += part.step) {
        const Item item = load_item(list + i);
        if (tid < item.tokens) { lds.entry[tid] = p.order[item.first + tid]; }
        down_merge(lds, p, item.tokens, row_block);
        lds_barrier(); // the join's LDS reads precede the next one's writes
    }
}

template <int Cap>
__global__ void __launch_bounds__(GateUpShape::kThreads) __attribute__((
    amdgpu_waves_per_eu(fewest_gate_up_waves<Cap>(Buckets{}), fewest_gate_up_waves<Cap>(Buckets{}))))
    combined_gate_up_kernel(const Params p) {
    __shared__ alignas(16) std::byte storage[largest_lds<GateUpLds, Cap>(Buckets{})];
    const Part part = part_of(p, 0, static_cast<int>(blockIdx.y));
    with_codec(
        part.bucket,
        [&]<IqExpertCodec CodecId>() {
            gate_up_part<CodecId, Cap>(*reinterpret_cast<GateUpLds<Codec<CodecId>, Cap>*>(storage),
                                       p, static_cast<int>(blockIdx.x), part);
        },
        Buckets{});
}

template <int Cap>
__global__ void __launch_bounds__(DownShape::kThreads) __attribute__((
    amdgpu_waves_per_eu(fewest_down_waves<Cap>(Buckets{}), fewest_down_waves<Cap>(Buckets{}))))
    combined_down_kernel(const Params p) {
    __shared__ alignas(16) std::byte storage[largest_lds<DownLds, Cap>(Buckets{})];
    __shared__ int s_last;
    const int row_block = static_cast<int>(blockIdx.x);
    const Part part     = part_of(p, 1, static_cast<int>(blockIdx.y));
    with_codec(
        part.bucket,
        [&]<IqExpertCodec CodecId>() {
            down_part<CodecId, Cap>(*reinterpret_cast<DownLds<Codec<CodecId>, Cap>*>(storage), p,
                                    row_block, part);
        },
        Buckets{});
    const int tid = static_cast<int>(threadIdx.x);
    write_zero_rows(p, tid, row_block);
    // The counts of a mixed call start kMixedOffset words into the workspace's control block, whose
    // word kFinishedCount counts finished down workgroups in either schedule.
    finish_down(p, tid, p.control - kMixedOffset + kFinishedCount, s_last);
}

template <int Cap>
const void* combined_entry(bool down) {
    return down ? reinterpret_cast<const void*>(&combined_down_kernel<Cap>)
                : reinterpret_cast<const void*>(&combined_gate_up_kernel<Cap>);
}

} // namespace

const void* iq_combined_kernel(bool down, int item_cap) {
    switch (item_cap) {
    case 1:
        return combined_entry<1>(down);
    case 2:
        return combined_entry<2>(down);
    case 3:
        return combined_entry<3>(down);
    case 4:
        return combined_entry<4>(down);
    case 5:
        return combined_entry<5>(down);
    case 6:
        return combined_entry<6>(down);
    case 7:
        return combined_entry<7>(down);
    case 8:
        return combined_entry<8>(down);
    default:
        return nullptr;
    }
}

} // namespace ninfer::ops
