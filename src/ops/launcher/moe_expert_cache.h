#pragma once

#include "ninfer/ops/moe_expert_record.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// One slot pool as the kernels see it: fixed slot s < fixed_count lives at base + s *
// record_bytes, flex slot s >= fixed_count at flex_address[s - fixed_count]. count (fixed plus
// flex) == 0 marks a pool without slots, whose pointers are null; flex_address is null when
// count == fixed_count. Admit's CLOCK visits only [clock_first, count), 0 <= clock_first <= count.
struct MoeExpertSlotPoolArgs {
    std::uint64_t base                = 0;
    std::uint64_t record_bytes        = 0;
    const std::uint64_t* flex_address = nullptr;
    std::int32_t* owner               = nullptr;
    std::uint8_t* referenced          = nullptr;
    std::int32_t fixed_count          = 0;
    std::int32_t count                = 0;
    std::int32_t clock_first          = 0;
};

// The replacement policy of one admit: reference counters capped at reference_limit (1 = CLOCK
// bits) and, when counts is not null, the frequency state over `layers` layers (counts I32
// [512,layers], lookups I32 [1]); filter applies the frequency admission filter (requires counts).
struct MoeAdmitPolicyArgs {
    std::int32_t reference_limit = 1;
    bool filter                  = false;
    std::int32_t* counts         = nullptr;
    std::int32_t* lookups        = nullptr;
    std::int32_t halving_lookups = 0;
    std::int32_t layers          = 0;
};

// The cache's mirror state (MoeMirrorState): domain is null (no mirrors) or the U32 [L,16]
// bitsets of every layer (Flash-Next only), and then activity is its I32 [3] activity, whose
// kMoeMirrorPlacementOpen entry the kernels read and whose kMoeMirrorSlots entry they keep.
struct MoeMirrorStateArgs {
    const std::uint32_t* domain = nullptr;
    std::int32_t* activity      = nullptr;
};

// The mirrors of an admit (MoeCacheMirrors): the state, whose domain row `layer` protects the
// routed mirrors' slots; counted adds the routed mirror records to the frequency state (and to its
// halving lookups while the activity's kMoeMirrorPaces entry is nonzero) and, when counters is not
// null, to its two U64 sums (routed mirror records, resident ones).
// primary_weight weighs an eligible miss against a mirror victim (MoeCacheMirrors). A non-null
// domain requires the frequency state (MoeAdmitPolicyArgs::counts).
struct MoeAdmitMirrorArgs {
    MoeMirrorStateArgs state;
    bool counted                = false;
    std::uint64_t* counters     = nullptr;
    std::int32_t primary_weight = 1;
};

// The launchers trust the wrapper's validation (a registered geometry, shapes, alignment,
// disjointness, layer range). With E = geometry.experts and k = geometry.top_k, the tables are
// [E,L] layer-major (slot_index I32, the others U64); id_count is k T; counters is null or the I64
// [2,2] (kind, codec) counters, summed as U64; eligible is null or the layer's U32 [E/32]
// eligibility bitset. route_counts is null or I64 [E,L], incremented once per routed-set entry
// before eligibility filtering. mirrors.state.domain is null unless the geometry is Flash-Next.
void moe_expert_cache_admit_launch(const MoeGeometry& geometry, const std::int32_t* ids,
                                   std::int32_t id_count, std::uint64_t* expert_ptr,
                                   const std::uint64_t* host_ptr, std::uint64_t* fill_ptr,
                                   std::int32_t* slot_index, MoeExpertSlotPoolArgs pool0,
                                   MoeExpertSlotPoolArgs pool1, std::int32_t* clock_hands,
                                   std::int32_t layer, MoeAdmitPolicyArgs policy,
                                   std::uint64_t* counters, const std::uint32_t* eligible,
                                   std::uint64_t* route_counts, MoeAdmitMirrorArgs mirrors,
                                   cudaStream_t stream);

// Flash-Next only (E = 512, F3 flex slots). Refill state is {layer-major record code, absolute F3
// slot}, or {-1,-1}. Select reserves
// owner -2 without publishing the selected record; the source/destination columns hold at most
// one fill. eligible is null or the U32 [L,16] primary bitsets; mirrors.domain is null or the
// mirror state (then eligible is not null), with mirror_min_count >= 1 and primary_weight in [1,
// kMoeCacheMaxPrimaryWeight]. A replaced owner is evicted through expert_ptr and
// slot_index.
void moe_expert_cache_refill_select_launch(
    std::uint64_t* expert_ptr, const std::uint64_t* host_ptr, std::int32_t* slot_index,
    const std::int32_t* counts, std::int32_t records, MoeExpertSlotPoolArgs pool,
    std::int32_t* state, std::uint64_t* source, std::uint64_t* destination,
    const std::uint32_t* eligible, MoeMirrorStateArgs mirrors, std::int32_t mirror_min_count,
    std::int32_t primary_weight, cudaStream_t stream);
void moe_expert_cache_refill_publish_launch(std::uint64_t* expert_ptr,
                                            const std::uint64_t* host_ptr, std::int32_t* slot_index,
                                            MoeExpertSlotPoolArgs pool, std::int32_t* state,
                                            const std::uint64_t* source, MoeMirrorStateArgs mirrors,
                                            cudaStream_t stream);
// Returns a reserved mirror slot (source[0] a codec tag only) empty and counts it out of
// mirrors.activity; any other state is left unchanged.
void moe_expert_cache_refill_release_mirror_launch(MoeExpertSlotPoolArgs pool, std::int32_t* state,
                                                   const std::uint64_t* source,
                                                   MoeMirrorStateArgs mirrors, cudaStream_t stream);

// Flash-Next only: moe_expert_residency_commit over `count` entries (I64 [8,count]); local,
// eligible and the mirror domain are U32 bitsets over every layer, `pools` the cache's two pools.
void moe_expert_residency_commit_launch(std::uint64_t* expert_ptr, std::uint64_t* host_ptr,
                                        std::int32_t* slot_index,
                                        const MoeExpertSlotPoolArgs (&pools)[2],
                                        std::uint32_t* domain, std::int32_t* activity,
                                        std::uint32_t* local, std::uint32_t* eligible,
                                        const std::int64_t* entries, std::int32_t count,
                                        std::int32_t* error, cudaStream_t stream);

// Whether moe_expert_cache_lend_launch borrows (owner -2, evicting) or returns (owner -1).
enum class MoeCacheLend : std::uint8_t { Borrow, Return };

// Lends slots [first, first + count) of `pool`, an absolute slot range. expert_ptr, host_ptr
// and slot_index are the tables a borrow evicts through, null for a return; a borrow with a
// mirror state counts the mirrors it evicts out of it. Owner codes index the tables directly, so
// the kernel serves every geometry.
void moe_expert_cache_lend_launch(MoeExpertSlotPoolArgs pool, std::uint64_t* expert_ptr,
                                  const std::uint64_t* host_ptr, std::int32_t* slot_index,
                                  MoeMirrorStateArgs mirrors, std::int32_t first,
                                  std::int32_t count, MoeCacheLend lend, cudaStream_t stream);

// source_ptr names mapped host or device records (codec in bit 0); blocks is in [1, 1024].
void moe_expert_cache_fill_launch(const MoeGeometry& geometry, const std::uint64_t* source_ptr,
                                  const std::uint64_t* fill_ptr, std::int32_t layer,
                                  std::int32_t blocks, cudaStream_t stream);

// expert_ptr and host_ptr are the layer's columns; window_base is 0 when window_bytes is 0.
void moe_expert_cache_window_launch(const MoeGeometry& geometry, const std::uint64_t* expert_ptr,
                                    const std::uint64_t* host_ptr, std::uint64_t window_base,
                                    std::uint64_t window_bytes, std::uint64_t* window_ptr,
                                    cudaStream_t stream);

// expert_ptr and host_ptr are the layer's columns; predicted is I32 [k,tokens]; staging_base is 0
// when budget_bytes is 0 and nothing can be placed; eligible is null or the layer's U32 [E/32]
// eligibility bitset.
void moe_expert_cache_stage_launch(const MoeGeometry& geometry, const std::int32_t* predicted,
                                   std::int32_t tokens, std::int32_t candidates,
                                   const std::uint64_t* expert_ptr, const std::uint64_t* host_ptr,
                                   std::uint64_t staging_base, std::uint64_t budget_bytes,
                                   std::uint64_t* stage_ptr, std::uint64_t* source,
                                   const std::uint32_t* eligible, cudaStream_t stream);

// fill_ptr is the layer's column.
void moe_expert_cache_defer_launch(const MoeGeometry& geometry, const std::uint64_t* fill_ptr,
                                   const std::uint64_t* stage_ptr, std::uint64_t* deferred,
                                   cudaStream_t stream);

void moe_expert_cache_commit_launch(const MoeGeometry& geometry, std::uint64_t* expert_ptr,
                                    std::uint64_t* fill_ptr, std::int32_t layer,
                                    cudaStream_t stream);

} // namespace ninfer::ops::detail
