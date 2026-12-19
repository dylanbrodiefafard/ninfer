#include "ops/launcher/moe_expert_cache.h"

#include "core/device.h"
#include "ninfer/ops/moe_expert_cache.h"
#include "ops/common/warp.cuh"
#include "ops/launcher/moe_geometry.h"

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr int kAdmitThreads = 1024;
constexpr int kAdmitWarps   = kAdmitThreads / kWarpSize;
static_assert(kAdmitWarps <= kWarpSize);
static_assert(kMoeCacheCodecTags == 2);

// Per-geometry constants of the kernels below, as class constants device code can read (it cannot
// call MoeGeometry's host functions). E experts give E / 32 mask words and E / 32 expert warps;
// kRecordBytes[c] is the record size of codec c, and kSmallestRecord the smallest record a table
// of the geometry can name (Flash-Next F3G32, Qwen4 NVFP4G16).
template <class Geometry>
struct CacheShape {
    static constexpr MoeGeometry G    = Geometry::kValue;
    static constexpr int kExperts     = G.experts;
    static constexpr int kMaskWords   = G.experts / kWarpSize;
    static constexpr int kExpertWarps = G.experts / kWarpSize;
    static constexpr std::uint64_t kNvfp4RecordBytes =
        static_cast<std::uint64_t>(G.record_bytes(MoeExpertCodec::Nvfp4G16));
    static constexpr std::uint64_t kF3RecordBytes =
        static_cast<std::uint64_t>(G.record_bytes(MoeExpertCodec::F3G32));
    static constexpr bool kF3Records = G.f3_records();
    static constexpr std::uint64_t kSmallestRecord =
        kF3Records ? kF3RecordBytes : kNvfp4RecordBytes;
    static_assert(G.experts % kWarpSize == 0 && G.experts <= kAdmitThreads);
    static_assert(G.base_codec() == MoeExpertCodec::Nvfp4G16);
    static_assert(kNvfp4RecordBytes % 16 == 0 && kF3RecordBytes % 16 == 0);

    // Record bytes of the codec tag in bit 0 of a table entry; without F3 records every entry's
    // tag is Nvfp4G16 (the Ops' precondition).
    __device__ static std::uint64_t record_bytes(std::uint64_t entry) {
        return kF3Records && (entry & 1U) != 0 ? kF3RecordBytes : kNvfp4RecordBytes;
    }
};

constexpr std::uint64_t kCodecTagMask = 1;

constexpr int kRefillThreads      = 1024;
constexpr std::uint64_t kNoVictim = ~std::uint64_t{0};

__device__ __forceinline__ bool bit_set(const std::uint32_t* bits, int code) {
    return ((bits[code / 32] >> (code % 32)) & 1U) != 0;
}

// Candidate key: larger is better. Count in the high word, the complement of the record code in
// the low word, so the maximum is the greatest count with ties to the lower code; 0 is "none",
// since every real key has a nonzero low word (codes are below 2^31).
__device__ __forceinline__ std::uint64_t candidate_key(int count, int code) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(count)) << 32) |
           (0xffffffffU - static_cast<std::uint32_t>(code));
}

__device__ __forceinline__ int candidate_code(std::uint64_t key) {
    return static_cast<int>(0xffffffffU - static_cast<std::uint32_t>(key));
}

// One 1024-thread CTA strides over the flex slots and layer-major records. Five shared tree
// reductions (one barrier per step) combine the best candidate and the coldest occupied slot of
// each class, and the highest empty slot. Keeping the classes separate lets each key pack an
// unweighted count (nonnegative I32) above a 32-bit tie-breaker (complemented code, or slot), so
// the 64-bit keys order exactly; thread 0 then applies the weight to the two winners of each
// pair in I64 (at most 1024 * (2^32 - 1)) and writes the reservation, the eviction and the
// mirror slot count, the only writer in this launch. Ops sharing this metadata run in stream
// order. No warp-synchronous assumptions.
__global__ void __launch_bounds__(kRefillThreads)
    moe_expert_cache_refill_select_kernel(std::uint64_t* expert_ptr, const std::uint64_t* host_ptr,
                                          std::int32_t* slot_index, const std::int32_t* counts,
                                          std::int32_t records, MoeExpertSlotPoolArgs pool,
                                          std::int32_t* state, std::uint64_t* source,
                                          std::uint64_t* destination, const std::uint32_t* eligible,
                                          MoeMirrorStateArgs mirrors, int mirror_min_count,
                                          int primary_weight) {
    const std::uint32_t* mirror_domain = mirrors.domain;
    const bool mirror_candidates =
        mirror_domain != nullptr && mirrors.activity[kMoeMirrorPlacementOpen] != 0;
    __shared__ std::uint64_t primary_key[kRefillThreads];
    __shared__ std::uint64_t mirror_key[kRefillThreads];
    __shared__ std::uint64_t cold_primary[kRefillThreads];
    __shared__ std::uint64_t cold_mirror[kRefillThreads];
    __shared__ int empty_high[kRefillThreads];
    const int t      = static_cast<int>(threadIdx.x);
    std::uint64_t pk = 0;
    std::uint64_t mk = 0;
    std::uint64_t cp = kNoVictim;
    std::uint64_t cm = kNoVictim;
    int high         = -1;
    for (auto i = static_cast<unsigned>(t);
         i < static_cast<unsigned>(pool.count - pool.fixed_count); i += kRefillThreads) {
        const int s     = pool.fixed_count + static_cast<int>(i);
        const int owner = pool.owner[s];
        if (owner == kMoeCacheEmptySlot) {
            high = max(high, s);
        } else if (owner >= 0 && mirror_domain != nullptr) {
            const std::uint64_t key =
                (static_cast<std::uint64_t>(static_cast<std::uint32_t>(counts[owner])) << 32) |
                static_cast<std::uint32_t>(s);
            if (bit_set(mirror_domain, owner)) {
                cm = min(cm, key);
            } else if (mirror_candidates) {
                cp = min(cp, key);
            }
        }
    }
    for (auto i = static_cast<unsigned>(t); i < static_cast<unsigned>(records);
         i += kRefillThreads) {
        const int code = static_cast<int>(i);
        if ((host_ptr[code] & 1U) == 0 || slot_index[code] != kMoeCacheNoSlot) { continue; }
        const int count = counts[code];
        if (eligible == nullptr || bit_set(eligible, code)) {
            const std::uint64_t key = candidate_key(count, code);
            pk                      = key > pk ? key : pk;
        } else if (mirror_candidates && mirror_domain != nullptr && bit_set(mirror_domain, code) &&
                   count >= mirror_min_count) {
            const std::uint64_t key = candidate_key(count, code);
            mk                      = key > mk ? key : mk;
        }
    }
    primary_key[t]  = pk;
    mirror_key[t]   = mk;
    cold_primary[t] = cp;
    cold_mirror[t]  = cm;
    empty_high[t]   = high;
    for (int e = t; e < kMoeExperts; e += kRefillThreads) {
        source[e]      = 0;
        destination[e] = 0;
    }
    __syncthreads();
    for (int stride = kRefillThreads / 2; stride > 0; stride /= 2) {
        if (t < stride) {
            const int o     = t + stride;
            primary_key[t]  = max(primary_key[t], primary_key[o]);
            mirror_key[t]   = max(mirror_key[t], mirror_key[o]);
            cold_primary[t] = min(cold_primary[t], cold_primary[o]);
            cold_mirror[t]  = min(cold_mirror[t], cold_mirror[o]);
            empty_high[t]   = max(empty_high[t], empty_high[o]);
        }
        __syncthreads();
    }
    if (t == 0) {
        const int primary_code = primary_key[0] != 0 ? candidate_code(primary_key[0]) : -1;
        const int mirror_code  = mirror_key[0] != 0 ? candidate_code(mirror_key[0]) : -1;
        const auto primary_value =
            primary_code < 0
                ? -1
                : std::int64_t{primary_weight} * static_cast<std::int64_t>(primary_key[0] >> 32);
        const auto mirror_value =
            mirror_code < 0 ? -1 : static_cast<std::int64_t>(mirror_key[0] >> 32);
        const bool take_mirror = mirror_value > primary_value;
        const int code         = take_mirror ? mirror_code : primary_code;
        int slot               = code >= 0 ? empty_high[0] : -1;
        if (code >= 0 && slot < 0 &&
            (cold_primary[0] != kNoVictim || cold_mirror[0] != kNoVictim)) {
            const auto p  = cold_primary[0];
            const auto m  = cold_mirror[0];
            const auto pv = std::int64_t{primary_weight} * static_cast<std::int64_t>(p >> 32);
            const auto mv = static_cast<std::int64_t>(m >> 32);
            const bool evict_mirror =
                p == kNoVictim ||
                (m != kNoVictim && (mv < pv || (mv == pv && std::uint32_t(m) < std::uint32_t(p))));
            const auto victim_value = evict_mirror ? mv : pv;
            if (max(primary_value, mirror_value) > victim_value + kMoeCacheReplacementMargin) {
                slot = static_cast<int>(static_cast<std::uint32_t>(evict_mirror ? m : p));
                const int evicted   = pool.owner[slot];
                expert_ptr[evicted] = host_ptr[evicted];
                slot_index[evicted] = kMoeCacheNoSlot;
                if (evict_mirror) { --mirrors.activity[kMoeMirrorSlots]; }
            }
        }
        // A reserved mirror counts as a mirror slot until it publishes, and from then on.
        if (slot >= 0 && take_mirror) { ++mirrors.activity[kMoeMirrorSlots]; }
        state[0] = slot >= 0 ? code : -1;
        state[1] = slot;
        if (slot >= 0) {
            pool.owner[slot]      = kMoeCacheBorrowedSlot;
            pool.referenced[slot] = 0;
            source[0]             = host_ptr[code];
            // A helper-bank record has only a codec tag in host_ptr. Reserve its slot without
            // asking the mapped-host fill kernel to copy it; the caller transfers it separately.
            if ((source[0] & ~kCodecTagMask) != 0) {
                destination[0] = pool.flex_address[slot - pool.fixed_count];
            }
        }
    }
}

// One thread publishes one completed reservation. Stream order excludes concurrent metadata
// writers; the copy's event precedes this launch. No shared memory or synchronization is needed.
// A reservation publishes only while its record is still where select found it: a tail record
// at the host address select copied from, a mirror in the domain.
__global__ void
moe_expert_cache_refill_publish_kernel(std::uint64_t* expert_ptr, const std::uint64_t* host_ptr,
                                       std::int32_t* slot_index, MoeExpertSlotPoolArgs pool,
                                       std::int32_t* state, const std::uint64_t* source,
                                       MoeMirrorStateArgs mirrors) {
    const int code = state[0];
    const int slot = state[1];
    if (code < 0) { return; }
    const std::uint64_t selected = source[0];
    const bool mirror            = mirrors.domain != nullptr && (selected & ~kCodecTagMask) == 0;
    const bool placed  = mirror ? bit_set(mirrors.domain, code) : host_ptr[code] == selected;
    const bool publish = placed && slot_index[code] == kMoeCacheNoSlot;
    if (mirror && !publish) { --mirrors.activity[kMoeMirrorSlots]; }
    if (publish) {
        pool.owner[slot]      = code;
        pool.referenced[slot] = 1;
        slot_index[code]      = slot;
        expert_ptr[code]      = pool.flex_address[slot - pool.fixed_count] | 1U;
    } else {
        pool.owner[slot]      = kMoeCacheEmptySlot;
        pool.referenced[slot] = 0;
    }
    state[0] = -1;
    state[1] = -1;
}

// One thread releases a mirror reservation (state {code, slot} with code in the domain). Stream
// order after select excludes concurrent writers of the slot, the state and the activity count.
__global__ void moe_expert_cache_refill_release_mirror_kernel(MoeExpertSlotPoolArgs pool,
                                                              std::int32_t* state,
                                                              const std::uint64_t* source,
                                                              MoeMirrorStateArgs mirrors) {
    const int code = state[0];
    // The select's source classifies the reservation; a commit may have changed the domain since.
    if (code < 0 || (source[0] & ~kCodecTagMask) != 0) { return; }
    const int slot        = state[1];
    pool.owner[slot]      = kMoeCacheEmptySlot;
    pool.referenced[slot] = 0;
    --mirrors.activity[kMoeMirrorSlots];
    state[0] = -1;
    state[1] = -1;
}

template <class Geometry>
struct AdmitShared {
    using Shape = CacheShape<Geometry>;
    // Bit e of the E-bit set: expert e is routed by this call (after eligibility filtering,
    // the call's routed set U).
    unsigned routed[Shape::kMaskWords];
    // Bit e: expert e is a routed mirror record (V of MoeCacheMirrors): protected, and counted
    // when the call counts mirror lookups.
    unsigned mirror_routed[Shape::kMaskWords];
    // Misses of each pool in ascending expert id, and their count.
    int misses[kMoeCacheCodecTags][Shape::kExperts];
    int miss_count[kMoeCacheCodecTags];
    // Per-warp miss counts, turned into exclusive offsets, while the miss lists are built.
    int miss_offset[kMoeCacheCodecTags][Shape::kExpertWarps];
    // Per-warp counts of routed experts of each pool (the Lookups counter).
    int lookups[kMoeCacheCodecTags][Shape::kExpertWarps];
    // Block scan of one CLOCK window: per-warp exclusive offsets and the window total.
    int scan_offset[kAdmitWarps];
    int scan_total;
    // Window index of the last victim the window takes.
    int last_victim;
    // Lookups of the call (both pools) and whether it halves the frequency counts.
    int lookup_total[kMoeCacheCodecTags];
    int halve;
};

__device__ __forceinline__ unsigned lanes_below(int lane) { return (1U << lane) - 1U; }

// address(slot) of the pool contract: the fixed array below fixed_count, the flex table above.
__device__ __forceinline__ std::uint64_t slot_address(const MoeExpertSlotPoolArgs& pool, int slot) {
    return slot < pool.fixed_count
               ? pool.base + static_cast<std::uint64_t>(slot) * pool.record_bytes
               : pool.flex_address[slot - pool.fixed_count];
}

constexpr int kResidencyThreads = 128;

// One CTA; thread t commits entries t, t + 128, ... Codes are distinct, so each thread owns its
// records' table, slot index and slot entries; bitset words and the mirror count are shared
// between entries of nearby codes and change through atomics. The error word takes the first
// failing entry's index plus one that reaches it.
__global__ void __launch_bounds__(kResidencyThreads)
    moe_expert_residency_commit_kernel(std::uint64_t* expert_ptr, std::uint64_t* host_ptr,
                                       std::int32_t* slot_index, MoeExpertSlotPoolArgs nvfp4,
                                       MoeExpertSlotPoolArgs f3, std::uint32_t* domain,
                                       std::int32_t* activity, std::uint32_t* local,
                                       std::uint32_t* eligible, const std::int64_t* entries,
                                       int count, std::int32_t* error) {
    for (int i = static_cast<int>(threadIdx.x); i < count; i += kResidencyThreads) {
        const std::int64_t* entry =
            entries + static_cast<std::ptrdiff_t>(i) * kMoeResidencyEntryWords;
        const auto word = [entry](MoeResidencyEntryWord w) { return entry[static_cast<int>(w)]; };
        const int code  = static_cast<int>(word(MoeResidencyEntryWord::Code));
        const auto expected_host =
            static_cast<std::uint64_t>(word(MoeResidencyEntryWord::ExpectedHost));
        const std::uint64_t tag           = expected_host & kCodecTagMask;
        const MoeExpertSlotPoolArgs& pool = tag == 0 ? nvfp4 : f3;
        const int slot                    = slot_index[code];
        const std::uint64_t expected_expert =
            slot >= 0 ? (slot_address(pool, slot) | tag)
                      : static_cast<std::uint64_t>(word(MoeResidencyEntryWord::ExpectedExpert));
        if (host_ptr[code] != expected_host || expert_ptr[code] != expected_expert ||
            (slot >= 0 && pool.owner[slot] != code)) {
            atomicCAS(error, 0, i + 1);
            continue;
        }
        const unsigned bit   = 1U << (code % 32);
        const int word_index = code / 32;
        if (slot >= 0) {
            pool.owner[slot]      = kMoeCacheEmptySlot;
            pool.referenced[slot] = 0;
            slot_index[code]      = kMoeCacheNoSlot;
        }
        expert_ptr[code]         = static_cast<std::uint64_t>(word(MoeResidencyEntryWord::Expert));
        host_ptr[code]           = static_cast<std::uint64_t>(word(MoeResidencyEntryWord::Host));
        const std::int64_t flags = word(MoeResidencyEntryWord::Bits);
        // Returns the word before the update: other entries' threads update the same words, so
        // the pre-commit bit is read only through this atomic.
        const auto assign = [&](std::uint32_t* bits, std::int64_t flag) {
            return (flags & flag) != 0 ? atomicOr(bits + word_index, bit)
                                       : atomicAnd(bits + word_index, ~bit);
        };
        assign(local, kMoeResidencyLocal);
        assign(eligible, kMoeResidencyEligible);
        const bool was_mirror = (assign(domain, kMoeResidencyMirror) & bit) != 0;
        if (slot >= 0 && was_mirror) { atomicSub(activity + kMoeMirrorSlots, 1); }
    }
}

template <class Geometry>
__device__ __forceinline__ bool is_routed(const AdmitShared<Geometry>& shared, int expert) {
    return ((shared.routed[expert / kWarpSize] >> (expert % kWarpSize)) & 1U) != 0;
}

template <class Geometry>
__device__ __forceinline__ bool is_mirror_routed(const AdmitShared<Geometry>& shared, int expert) {
    return ((shared.mirror_routed[expert / kWarpSize] >> (expert % kWarpSize)) & 1U) != 0;
}

// Exclusive rank of flag among the block's threads in thread order; the window total is left in
// shared.scan_total. Contains two block barriers; every thread of the block calls it.
template <class Geometry>
__device__ int block_exclusive_rank(bool flag, AdmitShared<Geometry>& shared, int lane, int warp) {
    const unsigned ballot = __ballot_sync(kFullWarpMask, flag);
    if (lane == 0) { shared.scan_offset[warp] = __popc(ballot); }
    __syncthreads();
    if (warp == 0) {
        const int count = lane < kAdmitWarps ? shared.scan_offset[lane] : 0;
        int inclusive   = count;
#pragma unroll
        for (int offset = 1; offset < kWarpSize; offset *= 2) {
            const int below = __shfl_up_sync(kFullWarpMask, inclusive, offset);
            if (lane >= offset) { inclusive += below; }
        }
        if (lane < kAdmitWarps) { shared.scan_offset[lane] = inclusive - count; }
        if (lane == kWarpSize - 1) { shared.scan_total = inclusive; }
    }
    __syncthreads();
    return shared.scan_offset[warp] + __popc(ballot & lanes_below(lane));
}

// Admits the misses of one pool by CLOCK over its range [clock_first, count) of M slots, `window`
// = min(1024, M) consecutive hand positions at a time. Thread i examines position hand + i,
// wrapped into the range, so a window visits each slot at most once and never a slot below
// clock_first. Within a window only the visited slot itself changes its candidacy (not protected
// and a zero reference counter), so the window's first `need` candidates in hand order are exactly
// the victims a one-slot-at-a-time CLOCK takes, and the counters it decrements are those of the
// unprotected slots before the last victim (the whole window when it takes fewer than `need`).
// The frequency filter pairs the k-th miss with the k-th candidate, as the sequential policy
// does, and decides each pair independently; a rejected pair leaves its slot unchanged. A pair
// whose victim holds a mirror is decided by the weighted comparison instead (MoeCacheMirrors).
// Termination: every window that holds an unprotected slot either pairs a miss with a candidate
// or decrements a counter, and both are bounded (misses, and K per slot since a victim's counter
// restarts only on a slot that is protected from then on). A window without an unprotected slot
// changes nothing. Protection only grows during the call, so M consecutive positions without an
// unprotected slot (one lap, `blocked`) prove that every slot of the range is protected: the
// remaining misses are not admitted and the hand returns to the position after the last victim,
// where the sequential policy, which checks for an unprotected slot before each miss, leaves it.
// A range that lent or reserved slots fill therefore costs one lap per call, not K + 1 laps of
// the whole pool. Global writes of one window are visible to the next after its final barrier (the
// __syncthreads_or that also tells every thread whether the window held an unprotected slot). The
// slot_index entries a window writes are distinct: each evicted owner holds one victim slot of the
// window, each admitted miss is a distinct non-resident expert, and the two sets are disjoint.
template <class Geometry>
__device__ void admit_pool(AdmitShared<Geometry>& shared, int tag,
                           const MoeExpertSlotPoolArgs& pool, std::uint64_t* expert_ptr,
                           const std::uint64_t* host_ptr, std::uint64_t* fill_ptr,
                           std::int32_t* slot_index, std::int32_t* clock_hands, int layer,
                           const MoeAdmitPolicyArgs& policy, const MoeAdmitMirrorArgs& mirrors) {
    const int misses = shared.miss_count[tag];
    const int first  = pool.clock_first;
    const int range  = pool.count - first;
    if (misses == 0 || range == 0) { return; }
    const int thread       = static_cast<int>(threadIdx.x);
    const int lane         = thread % kWarpSize;
    const int warp         = thread / kWarpSize;
    const int window       = range < kAdmitThreads ? range : kAdmitThreads;
    constexpr int kExperts = CacheShape<Geometry>::kExperts;
    const int layer_base   = layer * kExperts;
    const std::int64_t lap = static_cast<std::int64_t>(range);
    // The slot `steps` <= window positions after `slot` within the range: slot - first + steps <
    // 2 M, which needs 64 bits for M near 2^31, and one modulo wraps it.
    const auto advance = [first, lap](int slot, std::int64_t steps) {
        return first + static_cast<int>((slot - first + steps) % lap);
    };

    int hand     = clock_hands[tag];
    int resume   = hand;
    int assigned = 0;
    // Positions, in whole windows, since the last window that held an unprotected slot.
    std::int64_t blocked = 0;
    while (assigned < misses) {
        const bool active     = thread < window;
        std::int64_t position = static_cast<std::int64_t>(hand) + thread;
        if (position >= pool.count) { position -= lap; }
        int owner        = kMoeCacheEmptySlot;
        bool unprotected = false;
        int reference    = 0;
        if (active) {
            owner = pool.owner[position];
            // A routed mirror is protected like a routed eligible expert: this layer's local
            // partial may read it. Other mirrors are ordinary candidates.
            unprotected = owner == kMoeCacheEmptySlot ||
                          (owner >= 0 && (owner / kExperts != layer ||
                                          (!is_routed(shared, owner % kExperts) &&
                                           !is_mirror_routed(shared, owner % kExperts))));
            reference   = pool.referenced[position];
        }
        const bool referenced = reference != 0;
        const bool candidate  = unprotected && !referenced;
        const int rank        = block_exclusive_rank(candidate, shared, lane, warp);
        const int need        = misses - assigned;
        const int found       = shared.scan_total < need ? shared.scan_total : need;
        if (candidate && rank == found - 1) { shared.last_victim = thread; }
        __syncthreads();
        const int last  = found > 0 ? shared.last_victim : -1;
        const int limit = found == need ? last : window;
        if (unprotected && referenced && thread < limit) {
            pool.referenced[position] = static_cast<std::uint8_t>(reference - 1);
        }
        if (candidate && rank < need) {
            const int expert = shared.misses[tag][assigned + rank];
            const int code   = layer_base + expert;
            // The filter pairs miss `rank` with this victim; a rejected miss leaves the slot. A
            // mirror victim always meets the weighted comparison (MoeCacheMirrors; the wrapper
            // admits mirrors only with the frequency state).
            const bool mirror_victim = owner >= 0 && mirrors.state.domain != nullptr &&
                                       policy.counts != nullptr &&
                                       bit_set(mirrors.state.domain, owner);
            const bool admit =
                mirror_victim
                    ? static_cast<std::int64_t>(mirrors.primary_weight) * policy.counts[code] >
                          std::int64_t{policy.counts[owner]} + kMoeCacheReplacementMargin
                    : !policy.filter || policy.counts == nullptr || owner < 0 ||
                          policy.counts[code] > policy.counts[owner];
            if (admit) {
                const int slot = static_cast<int>(position);
                if (owner >= 0) {
                    expert_ptr[owner] = host_ptr[owner];
                    slot_index[owner] = kMoeCacheNoSlot;
                }
                // Several victims of one window may hold mirrors.
                if (mirror_victim) { atomicSub(&mirrors.state.activity[kMoeMirrorSlots], 1); }
                pool.owner[slot]      = code;
                pool.referenced[slot] = 1;
                slot_index[code]      = slot;
                fill_ptr[code]        = slot_address(pool, slot);
            }
        }
        // Every thread derives the same loop state from shared values.
        if (found > 0) { resume = advance(hand, last + 1); }
        assigned += found;
        hand = advance(hand, window);
        if (assigned == misses) { hand = resume; }
        // Ends the window: its writes become visible, its shared values may be reused, and every
        // thread learns whether it held an unprotected slot.
        blocked = __syncthreads_or(unprotected ? 1 : 0) != 0 ? 0 : blocked + window;
        if (blocked >= lap) {
            hand = resume;
            break;
        }
    }
    if (thread == 0) { clock_hands[tag] = hand; }
}

// Grid 1, block 1024, at a geometry of E experts (Flash-Next 512, Qwen4 256). Every thread reads
// the mirror activity first (one uniform word pair): while it is {0, 0} the call runs with the
// mirror arguments cleared, exactly as an admit without mirrors. Phase 1 marks the routed set in a
// shared E-bit mask (shared atomics, so repeated ids need no ordering). Thread e < E increments
// route_counts[e,layer], when given, from that full set. With an eligibility bitset, threads
// 0..E/32-1 intersect the mask word by word after its route-count readers finish (first keeping,
// with mirrors, the full set's intersection with the layer's mirror row); every later phase, CLOCK
// protection included, reads only those filtered masks.
// Phase 2: thread e < E classifies a routed expert as a hit
// (increments the reference counter of its slot, slot_index[e], up to the limit; distinct hits
// own distinct slots) or a miss of its pool; warp ballots and per-warp offsets give the
// ascending miss lists, and thread c < 2 sums pool c's per-warp
// counts and, when counters is not null, adds its lookups and misses (the only writer of those
// two counters in the grid); with active mirrors two __syncthreads_count barriers give every
// thread the call's counted mirror lookups and hits, which thread 0 adds to the mirror counters
// (one __syncthreads otherwise). Phase 3 (frequency state
// only): thread e counts its routed or counted mirror expert, thread 0 advances the lookups since
// the last halving by the routed lookups (and, when they pace it, the mirror lookups), and after
// a barrier every thread halves
// a strided share of the counts when the period is reached. Phase 4 runs CLOCK for pool 0 then pool
// 1 (admit_pool), reading the counts after the barrier that ends phase 3's writes; routed mirrors'
// slots are protected, and each evicted mirror decrements the mirror slot count atomically (one
// window may evict several). Barriers separate the phases; all global state lives in the
// arguments.
template <class Geometry>
__global__ void __launch_bounds__(kAdmitThreads) moe_expert_cache_admit_kernel(
    const std::int32_t* __restrict__ ids, int id_count, std::uint64_t* __restrict__ expert_ptr,
    const std::uint64_t* __restrict__ host_ptr, std::uint64_t* __restrict__ fill_ptr,
    std::int32_t* __restrict__ slot_index, MoeExpertSlotPoolArgs pool0, MoeExpertSlotPoolArgs pool1,
    std::int32_t* clock_hands, int layer, MoeAdmitPolicyArgs policy, std::uint64_t* counters,
    const std::uint32_t* __restrict__ eligible, std::uint64_t* route_counts,
    MoeAdmitMirrorArgs mirror_args) {
    using Shape                    = CacheShape<Geometry>;
    constexpr int kExperts         = Shape::kExperts;
    constexpr int kRoutedMaskWords = Shape::kMaskWords;
    constexpr int kExpertWarps     = Shape::kExpertWarps;
    __shared__ AdmitShared<Geometry> shared;
    const int thread = static_cast<int>(threadIdx.x);
    const int lane   = thread % kWarpSize;
    const int warp   = thread / kWarpSize;
    // Uniform across the block. Inactive mirrors (MoeMirrorState) hold no slot and rank nothing.
    const MoeMirrorStateArgs& state = mirror_args.state;
    const bool mirrors_active =
        state.domain != nullptr &&
        (state.activity[kMoeMirrorPlacementOpen] != 0 || state.activity[kMoeMirrorSlots] != 0);
    const MoeAdmitMirrorArgs mirrors = mirrors_active ? mirror_args : MoeAdmitMirrorArgs{};

    if (thread < kRoutedMaskWords) {
        shared.routed[thread]        = 0;
        shared.mirror_routed[thread] = 0;
    }
    __syncthreads();
    for (std::int64_t index = thread; index < id_count; index += kAdmitThreads) {
        const int expert = ids[index];
        atomicOr(&shared.routed[expert / kWarpSize], 1U << (expert % kWarpSize));
    }
    __syncthreads();
    if (route_counts != nullptr && thread < kExperts && is_routed(shared, thread)) {
        // Thread e owns this layer's entry; calls sharing route_counts are stream ordered.
        ++route_counts[layer * kExperts + thread];
    }
    if (eligible != nullptr) {
        // All full-set readers must finish before these threads overwrite the shared mask.
        // Both optional pointers are uniform across the CTA.
        if (route_counts != nullptr) { __syncthreads(); }
        if (thread < kRoutedMaskWords) {
            // The same thread reads the full word before filtering it, so no barrier between.
            if (mirrors.state.domain != nullptr) {
                shared.mirror_routed[thread] =
                    shared.routed[thread] & mirrors.state.domain[layer * kRoutedMaskWords + thread];
            }
            shared.routed[thread] &= eligible[thread];
        }
        __syncthreads();
    }

    bool miss[kMoeCacheCodecTags]   = {false, false};
    bool lookup[kMoeCacheCodecTags] = {false, false};
    if (thread < kExperts && is_routed(shared, thread)) {
        const int entry             = layer * kExperts + thread;
        const std::uint64_t address = expert_ptr[entry];
        const std::uint64_t host    = host_ptr[entry];
        // Without F3 records every record is NVFP4G16 in pool 0, whatever the entry's tag bit.
        const int tag =
            CacheShape<Geometry>::kF3Records ? static_cast<int>(host & kCodecTagMask) : 0;
        lookup[tag] = true;
        if (address == host) {
            miss[tag] = true;
        } else {
            const MoeExpertSlotPoolArgs& pool = tag == 0 ? pool0 : pool1;
            const int slot                    = slot_index[entry];
            const int reference               = pool.referenced[slot];
            pool.referenced[slot]             = static_cast<std::uint8_t>(
                reference < policy.reference_limit ? reference + 1 : reference);
        }
    }
    const bool mirror_lookup =
        mirrors.counted && thread < kExperts && is_mirror_routed(shared, thread);
    const bool mirror_hit = mirror_lookup && expert_ptr[layer * kExperts + thread] !=
                                                 host_ptr[layer * kExperts + thread];
    unsigned ballot[kMoeCacheCodecTags];
#pragma unroll
    for (int tag = 0; tag < kMoeCacheCodecTags; ++tag) {
        ballot[tag]                  = __ballot_sync(kFullWarpMask, miss[tag]);
        const unsigned lookup_ballot = __ballot_sync(kFullWarpMask, lookup[tag]);
        if (lane == 0 && warp < kExpertWarps) {
            shared.miss_offset[tag][warp] = __popc(ballot[tag]);
            shared.lookups[tag][warp]     = __popc(lookup_ballot);
        }
    }
    int mirror_lookups = 0;
    int mirror_hits    = 0;
    if (mirrors.state.domain != nullptr) {
        // Both counts are block barriers: they also publish the per-warp values above.
        mirror_lookups = __syncthreads_count(mirror_lookup ? 1 : 0);
        mirror_hits    = __syncthreads_count(mirror_hit ? 1 : 0);
    } else {
        __syncthreads();
    }
    if (thread == 0 && mirrors.counters != nullptr) {
        mirrors.counters[0] += static_cast<std::uint64_t>(mirror_lookups);
        mirrors.counters[1] += static_cast<std::uint64_t>(mirror_hits);
    }
    if (thread < kMoeCacheCodecTags) {
        int total   = 0;
        int lookups = 0;
        for (int w = 0; w < kExpertWarps; ++w) {
            const int count               = shared.miss_offset[thread][w];
            shared.miss_offset[thread][w] = total;
            total += count;
            lookups += shared.lookups[thread][w];
        }
        shared.miss_count[thread]   = total;
        shared.lookup_total[thread] = lookups;
        if (counters != nullptr) {
            // Unsigned sums, so the contract's wrap modulo 2^64 is defined.
            std::uint64_t* codec = counters + kMoeCacheCounterKinds * thread;
            codec[static_cast<int>(MoeCacheCounter::Lookups)] +=
                static_cast<std::uint64_t>(lookups);
            codec[static_cast<int>(MoeCacheCounter::Misses)] += static_cast<std::uint64_t>(total);
        }
    }
    __syncthreads();
    if (policy.counts != nullptr) {
        // Frequency: count the call's routed experts and counted mirrors, then halve every count
        // when the lookups since the last halving reach the period (routed ones, plus mirror ones
        // only when they pace it). Thread e owns entry e of the layer here.
        if (lookup[0] || lookup[1] || mirror_lookup) {
            std::int32_t& count = policy.counts[layer * kExperts + thread];
            if (count < 0x7fffffff) { ++count; }
        }
        if (thread == 0) {
            const bool paces = mirrors.counted && mirrors.state.activity[kMoeMirrorPaces] != 0;
            const int seen   = *policy.lookups + shared.lookup_total[0] + shared.lookup_total[1] +
                               (paces ? mirror_lookups : 0);
            shared.halve     = seen >= policy.halving_lookups ? 1 : 0;
            *policy.lookups  = shared.halve != 0 ? 0 : seen;
        }
        __syncthreads();
        if (shared.halve != 0) {
            const int entries = policy.layers * kExperts;
            for (int entry = thread; entry < entries; entry += kAdmitThreads) {
                policy.counts[entry] >>= 1;
            }
        }
    }
#pragma unroll
    for (int tag = 0; tag < kMoeCacheCodecTags; ++tag) {
        if (miss[tag]) {
            shared.misses[tag][shared.miss_offset[tag][warp] +
                               __popc(ballot[tag] & lanes_below(lane))] = thread;
        }
    }
    __syncthreads();

    admit_pool(shared, 0, pool0, expert_ptr, host_ptr, fill_ptr, slot_index, clock_hands, layer,
               policy, mirrors);
    admit_pool(shared, 1, pool1, expert_ptr, host_ptr, fill_ptr, slot_index, clock_hands, layer,
               policy, mirrors);
}

// Grid 1, block E: thread e publishes entry e of the layer's fill table, keeping the codec tag
// of the host address the entry holds until then.
template <class Geometry>
__global__ void __launch_bounds__(Geometry::kValue.experts)
    moe_expert_cache_commit_kernel(std::uint64_t* __restrict__ expert_ptr,
                                   std::uint64_t* __restrict__ fill_ptr, int layer) {
    const int entry          = layer * Geometry::kValue.experts + static_cast<int>(threadIdx.x);
    const std::uint64_t slot = fill_ptr[entry];
    if (slot != 0) {
        expert_ptr[entry] = slot | (expert_ptr[entry] & kCodecTagMask);
        fill_ptr[entry]   = 0;
    }
}

constexpr int kFillThreads = 256;
constexpr int kFillUnroll  = 4;
static_assert(kFillThreads / kWarpSize <= kWarpSize);

// The tables hold record and slot addresses as integers by contract.
__device__ __forceinline__ uint4* table_word(std::uint64_t bits) {
    return reinterpret_cast<uint4*>(bits); // NOLINT(performance-no-int-to-ptr)
}

// Grid `blocks` CTAs (one per SM, or a few for a staging fill), block 256. With P = E / 256 fill
// entries per thread (Flash-Next 2, Qwen4 1), thread t owns entries P t .. P t + P - 1 of the
// layer's column; a warp scan and a scan of the eight warp totals give word_prefix[e], the first
// 16-byte word of pending record e in the concatenation of pending records (ascending e), with
// word_prefix[E] the total. After the barrier, global word index
// w = (blockIdx * 256 + thread) + k * gridDim * 256 strides over the total, kFillUnroll words per
// iteration with their loads issued before any store. The tables are only read, so CTAs never
// synchronize with each other.
template <class Geometry>
__global__ void __launch_bounds__(kFillThreads)
    moe_expert_cache_fill_kernel(const std::uint64_t* __restrict__ source_ptr,
                                 const std::uint64_t* __restrict__ fill_ptr, int layer) {
    using Shape                         = CacheShape<Geometry>;
    constexpr int kExperts              = Shape::kExperts;
    constexpr int kFillEntriesPerThread = kExperts / kFillThreads;
    static_assert(kExperts % kFillThreads == 0);
    __shared__ std::uint64_t word_prefix[kExperts + 1];
    __shared__ std::uint64_t source[kExperts];
    __shared__ std::uint64_t target[kExperts];
    __shared__ std::uint64_t warp_total[kFillThreads / kWarpSize];
    const int thread = static_cast<int>(threadIdx.x);
    const int lane   = thread % kWarpSize;
    const int warp   = thread / kWarpSize;

    std::uint64_t words[kFillEntriesPerThread];
    std::uint64_t mine = 0;
#pragma unroll
    for (int i = 0; i < kFillEntriesPerThread; ++i) {
        const int expert                   = kFillEntriesPerThread * thread + i;
        const int entry                    = layer * kExperts + expert;
        const std::uint64_t slot           = fill_ptr[entry];
        const std::uint64_t record_address = source_ptr[entry];
        const std::uint64_t record         = Shape::record_bytes(record_address);
        words[i]                           = slot != 0 ? record / 16 : 0;
        source[expert]                     = record_address & ~kCodecTagMask;
        target[expert]                     = slot;
        mine += words[i];
    }
    std::uint64_t inclusive = mine;
#pragma unroll
    for (int offset = 1; offset < kWarpSize; offset *= 2) {
        const std::uint64_t below = __shfl_up_sync(kFullWarpMask, inclusive, offset);
        if (lane >= offset) { inclusive += below; }
    }
    if (lane == kWarpSize - 1) { warp_total[warp] = inclusive; }
    __syncthreads();
    std::uint64_t before = inclusive - mine;
    for (int w = 0; w < warp; ++w) { before += warp_total[w]; }
#pragma unroll
    for (int i = 0; i < kFillEntriesPerThread; ++i) {
        word_prefix[kFillEntriesPerThread * thread + i] = before;
        before += words[i];
    }
    if (thread == kFillThreads - 1) { word_prefix[kExperts] = before; }
    __syncthreads();

    const std::uint64_t total  = word_prefix[kExperts];
    const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * kFillThreads;
    for (std::uint64_t first = static_cast<std::uint64_t>(blockIdx.x) * kFillThreads + thread;
         first < total; first += stride * kFillUnroll) {
        uint4 value[kFillUnroll];
        uint4* destination[kFillUnroll];
#pragma unroll
        for (int k = 0; k < kFillUnroll; ++k) {
            const std::uint64_t word = first + static_cast<std::uint64_t>(k) * stride;
            destination[k]           = nullptr;
            if (word < total) {
                // The record holding `word`: the last e with word_prefix[e] <= word. Records with
                // no pending fill have equal prefixes, so the search lands on a pending record.
                int low  = 0;
                int high = kExperts;
                while (high - low > 1) {
                    const int mid = (low + high) / 2;
                    if (word_prefix[mid] <= word) {
                        low = mid;
                    } else {
                        high = mid;
                    }
                }
                const std::uint64_t offset = (word - word_prefix[low]) * 16;
                // The source record (mapped host or staged VRAM) is immutable while this copy runs.
                value[k]       = __ldcs(table_word(source[low] + offset));
                destination[k] = table_word(target[low] + offset);
            }
        }
#pragma unroll
        for (int k = 0; k < kFillUnroll; ++k) {
            if (destination[k] != nullptr) { *destination[k] = value[k]; }
        }
    }
}

// Grid 1, block E: thread e takes n_e (0 for a resident expert); a warp scan of the 64-bit
// sizes and a scan of the E / 32 warp totals in shared memory give the exclusive prefix p_e. One
// barrier separates the warp totals' writes from their reads.
template <class Geometry>
__global__ void __launch_bounds__(Geometry::kValue.experts)
    moe_expert_cache_window_kernel(const std::uint64_t* __restrict__ expert_ptr,
                                   const std::uint64_t* __restrict__ host_ptr,
                                   std::uint64_t window_base, std::uint64_t window_bytes,
                                   std::uint64_t* __restrict__ window_ptr) {
    using Shape = CacheShape<Geometry>;
    __shared__ std::uint64_t warp_total[Shape::kExpertWarps];
    const int expert = static_cast<int>(threadIdx.x);
    const int lane   = expert % kWarpSize;
    const int warp   = expert / kWarpSize;

    const std::uint64_t host  = host_ptr[expert];
    const bool streamed       = expert_ptr[expert] == host;
    const std::uint64_t bytes = !streamed ? 0 : Shape::record_bytes(host);
    std::uint64_t inclusive   = bytes;
#pragma unroll
    for (int offset = 1; offset < kWarpSize; offset *= 2) {
        const std::uint64_t below = __shfl_up_sync(kFullWarpMask, inclusive, offset);
        if (lane >= offset) { inclusive += below; }
    }
    if (lane == kWarpSize - 1) { warp_total[warp] = inclusive; }
    __syncthreads();
    std::uint64_t prefix = inclusive - bytes;
    for (int w = 0; w < warp; ++w) { prefix += warp_total[w]; }
    window_ptr[expert] =
        streamed && prefix + bytes <= window_bytes ? window_base + prefix : std::uint64_t{0};
}

// W_j = kStageWeightScale / (4 + j): 1 / (4 + j) scaled by lcm(4..13), exact for j in [0,10), so
// for every rank j < k of both geometries (k = 10 and 8).
constexpr unsigned kStageWeightScale = 360360;
// The largest score: kMoeStageMaxTokens tokens each giving one expert all ten weights.
static_assert(static_cast<unsigned long long>(kMoeStageMaxTokens) *
                      (kStageWeightScale / 4 + kStageWeightScale / 5 + kStageWeightScale / 6 +
                       kStageWeightScale / 7 + kStageWeightScale / 8 + kStageWeightScale / 9 +
                       kStageWeightScale / 10 + kStageWeightScale / 11 + kStageWeightScale / 12 +
                       kStageWeightScale / 13) <=
                  0xffffffffULL,
              "stage scores must fit U32");
constexpr std::uint64_t kNotPlaced = ~std::uint64_t{0};

// Grid 1, block E; thread e owns expert e. Phases, separated by block barriers:
//   1. score[e] = 0;
//   2. the block strides over the k T (token, rank) pairs, adding W_j to score[id] with shared
//      U32 atomics (integer, so the sums are exact in any order);
//   3. thread e reads its table entries; a candidate (non-resident and, with an eligibility bitset,
//      eligible) keeps its score as its key, any other expert
//      writes key 0 (a candidate's score is positive). It sets offset[e] = kNotPlaced and, as a
//      candidate, counts the keys ahead of it (larger, or equal at a lower expert): its rank r,
//      where it writes order[r] = e and bytes[r] = n_e. Every thread reads all E keys in the same
//      order, so each read is a shared-memory broadcast;
//   4. thread 0 walks order[0..count) while the remaining budget can hold the geometry's smallest
//      record, placing each record that fits at the running offset: offset[e] = used;
//   5. thread e writes stage_ptr[e] and source[e].
// key aliases score: thread e reads score[e] and writes key[e] = score[e] or 0 at the same index,
// and the other threads read keys only after the next barrier.
template <class Geometry>
__global__ void __launch_bounds__(Geometry::kValue.experts)
    moe_expert_cache_stage_kernel(const std::int32_t* __restrict__ predicted, int tokens,
                                  int candidates, const std::uint64_t* __restrict__ expert_ptr,
                                  const std::uint64_t* __restrict__ host_ptr,
                                  std::uint64_t staging_base, std::uint64_t budget_bytes,
                                  std::uint64_t* __restrict__ stage_ptr,
                                  std::uint64_t* __restrict__ source,
                                  const std::uint32_t* __restrict__ eligible) {
    using Shape                 = CacheShape<Geometry>;
    constexpr int kExperts      = Shape::kExperts;
    constexpr int kStageThreads = kExperts;
    constexpr int kTopK         = Shape::G.top_k;
    static_assert(kTopK <= 10, "the stage weights are exact for ranks below 10");
    __shared__ unsigned key[kExperts];
    __shared__ int order[kExperts];
    __shared__ unsigned bytes[kExperts];
    __shared__ std::uint64_t offset[kExperts];
    const int expert = static_cast<int>(threadIdx.x);

    key[expert] = 0;
    __syncthreads();
    const int pairs = candidates * tokens;
    for (int pair = expert; pair < pairs; pair += kStageThreads) {
        const int token = pair / candidates;
        const int rank  = pair - token * candidates;
        const int id    = predicted[token * kTopK + rank];
        if (id >= 0 && id < kExperts) {
            atomicAdd(&key[id], kStageWeightScale / static_cast<unsigned>(4 + rank));
        }
    }
    __syncthreads();

    const std::uint64_t host     = host_ptr[expert];
    const std::uint64_t resident = expert_ptr[expert];
    const bool streamed          = resident == host;
    const bool admissible =
        eligible == nullptr || ((eligible[expert / 32] >> (expert % 32)) & 1U) != 0;
    const unsigned score = streamed && admissible ? key[expert] : 0U;
    key[expert]          = score;
    offset[expert]       = kNotPlaced;
    const int count      = __syncthreads_count(score != 0U ? 1 : 0);
    if (score != 0U) {
        int rank = 0;
        for (int other = 0; other < kExperts; ++other) {
            const unsigned theirs = key[other];
            rank += theirs > score || (theirs == score && other < expert) ? 1 : 0;
        }
        order[rank] = expert;
        bytes[rank] = static_cast<unsigned>(Shape::record_bytes(host));
    }
    __syncthreads();

    if (expert == 0) {
        std::uint64_t used = 0;
        for (int rank = 0; rank < count && budget_bytes - used >= Shape::kSmallestRecord; ++rank) {
            if (used + bytes[rank] <= budget_bytes) {
                offset[order[rank]] = used;
                used += bytes[rank];
            }
        }
    }
    __syncthreads();

    const std::uint64_t placed = offset[expert];
    const std::uint64_t stage  = placed == kNotPlaced ? 0 : staging_base + placed;
    stage_ptr[expert]          = stage;
    source[expert]             = stage != 0 ? stage | (host & kCodecTagMask) : host;
}

// Grid 1, block E: thread e writes entry e. No shared memory or barriers.
template <class Geometry>
__global__ void __launch_bounds__(Geometry::kValue.experts)
    moe_expert_cache_defer_kernel(const std::uint64_t* __restrict__ fill_ptr,
                                  const std::uint64_t* __restrict__ stage_ptr,
                                  std::uint64_t* __restrict__ deferred) {
    const int expert         = static_cast<int>(threadIdx.x);
    const std::uint64_t slot = fill_ptr[expert];
    deferred[expert]         = slot != 0 ? slot : stage_ptr[expert];
}

constexpr int kLendThreads = 256;

// Grid ceil(count / 256), block 256: thread i of the grid owns slot first + i of the range, an
// absolute slot index of either region. Slots are distinct and every owner code occurs in at most
// one slot, so each table entry evicted belongs to exactly one thread; no shared memory, no
// barriers. The mirror slot count is the one word several threads (of any CTA) update, with
// atomic subtractions.
__global__ void __launch_bounds__(kLendThreads)
    moe_expert_cache_lend_kernel(MoeExpertSlotPoolArgs pool, std::uint64_t* __restrict__ expert_ptr,
                                 const std::uint64_t* __restrict__ host_ptr,
                                 std::int32_t* __restrict__ slot_index, MoeMirrorStateArgs mirrors,
                                 int first, int count, MoeCacheLend lend) {
    const int index = static_cast<int>(blockIdx.x) * kLendThreads + static_cast<int>(threadIdx.x);
    if (index >= count) { return; }
    const int slot = first + index;
    if (lend == MoeCacheLend::Borrow) {
        const int owner = pool.owner[slot];
        if (owner >= 0) {
            expert_ptr[owner] = host_ptr[owner];
            slot_index[owner] = kMoeCacheNoSlot;
            if (mirrors.domain != nullptr && bit_set(mirrors.domain, owner)) {
                atomicSub(&mirrors.activity[kMoeMirrorSlots], 1);
            }
        }
        pool.owner[slot] = kMoeCacheBorrowedSlot;
    } else {
        pool.owner[slot] = kMoeCacheEmptySlot;
    }
    pool.referenced[slot] = 0;
}

} // namespace

void moe_expert_cache_window_launch(const MoeGeometry& geometry, const std::uint64_t* expert_ptr,
                                    const std::uint64_t* host_ptr, std::uint64_t window_base,
                                    std::uint64_t window_bytes, std::uint64_t* window_ptr,
                                    cudaStream_t stream) {
    dispatch_moe_geometry(
        kMoeExpertCacheGeometries, geometry, "moe_expert_cache_window", [&]<class Geometry>() {
            moe_expert_cache_window_kernel<Geometry><<<1, Geometry::kValue.experts, 0, stream>>>(
                expert_ptr, host_ptr, window_base, window_bytes, window_ptr);
        });
    CUDA_CHECK(cudaGetLastError());
}

void moe_expert_cache_stage_launch(const MoeGeometry& geometry, const std::int32_t* predicted,
                                   std::int32_t tokens, std::int32_t candidates,
                                   const std::uint64_t* expert_ptr, const std::uint64_t* host_ptr,
                                   std::uint64_t staging_base, std::uint64_t budget_bytes,
                                   std::uint64_t* stage_ptr, std::uint64_t* source,
                                   const std::uint32_t* eligible, cudaStream_t stream) {
    dispatch_moe_geometry(
        kMoeExpertCacheGeometries, geometry, "moe_expert_cache_stage", [&]<class Geometry>() {
            moe_expert_cache_stage_kernel<Geometry><<<1, Geometry::kValue.experts, 0, stream>>>(
                predicted, tokens, candidates, expert_ptr, host_ptr, staging_base, budget_bytes,
                stage_ptr, source, eligible);
        });
    CUDA_CHECK(cudaGetLastError());
}

void moe_expert_cache_fill_launch(const MoeGeometry& geometry, const std::uint64_t* source_ptr,
                                  const std::uint64_t* fill_ptr, std::int32_t layer,
                                  std::int32_t blocks, cudaStream_t stream) {
    dispatch_moe_geometry(
        kMoeExpertCacheGeometries, geometry, "moe_expert_cache_fill", [&]<class Geometry>() {
            moe_expert_cache_fill_kernel<Geometry>
                <<<blocks, kFillThreads, 0, stream>>>(source_ptr, fill_ptr, layer);
        });
    CUDA_CHECK(cudaGetLastError());
}

void moe_expert_cache_admit_launch(const MoeGeometry& geometry, const std::int32_t* ids,
                                   std::int32_t id_count, std::uint64_t* expert_ptr,
                                   const std::uint64_t* host_ptr, std::uint64_t* fill_ptr,
                                   std::int32_t* slot_index, MoeExpertSlotPoolArgs pool0,
                                   MoeExpertSlotPoolArgs pool1, std::int32_t* clock_hands,
                                   std::int32_t layer, MoeAdmitPolicyArgs policy,
                                   std::uint64_t* counters, const std::uint32_t* eligible,
                                   std::uint64_t* route_counts, MoeAdmitMirrorArgs mirrors,
                                   cudaStream_t stream) {
    dispatch_moe_geometry(
        kMoeExpertCacheGeometries, geometry, "moe_expert_cache_admit", [&]<class Geometry>() {
            moe_expert_cache_admit_kernel<Geometry><<<1, kAdmitThreads, 0, stream>>>(
                ids, id_count, expert_ptr, host_ptr, fill_ptr, slot_index, pool0, pool1,
                clock_hands, layer, policy, counters, eligible, route_counts, mirrors);
        });
    CUDA_CHECK(cudaGetLastError());
}

void moe_expert_cache_refill_select_launch(
    std::uint64_t* expert_ptr, const std::uint64_t* host_ptr, std::int32_t* slot_index,
    const std::int32_t* counts, std::int32_t records, MoeExpertSlotPoolArgs pool,
    std::int32_t* state, std::uint64_t* source, std::uint64_t* destination,
    const std::uint32_t* eligible, MoeMirrorStateArgs mirrors, std::int32_t mirror_min_count,
    std::int32_t primary_weight, cudaStream_t stream) {
    moe_expert_cache_refill_select_kernel<<<1, kRefillThreads, 0, stream>>>(
        expert_ptr, host_ptr, slot_index, counts, records, pool, state, source, destination,
        eligible, mirrors, mirror_min_count, primary_weight);
    CUDA_CHECK(cudaGetLastError());
}

void moe_expert_cache_refill_publish_launch(std::uint64_t* expert_ptr,
                                            const std::uint64_t* host_ptr, std::int32_t* slot_index,
                                            MoeExpertSlotPoolArgs pool, std::int32_t* state,
                                            const std::uint64_t* source, MoeMirrorStateArgs mirrors,
                                            cudaStream_t stream) {
    moe_expert_cache_refill_publish_kernel<<<1, 1, 0, stream>>>(expert_ptr, host_ptr, slot_index,
                                                                pool, state, source, mirrors);
    CUDA_CHECK(cudaGetLastError());
}

void moe_expert_cache_refill_release_mirror_launch(MoeExpertSlotPoolArgs pool, std::int32_t* state,
                                                   const std::uint64_t* source,
                                                   MoeMirrorStateArgs mirrors,
                                                   cudaStream_t stream) {
    moe_expert_cache_refill_release_mirror_kernel<<<1, 1, 0, stream>>>(pool, state, source,
                                                                       mirrors);
    CUDA_CHECK(cudaGetLastError());
}

void moe_expert_cache_lend_launch(MoeExpertSlotPoolArgs pool, std::uint64_t* expert_ptr,
                                  const std::uint64_t* host_ptr, std::int32_t* slot_index,
                                  MoeMirrorStateArgs mirrors, std::int32_t first,
                                  std::int32_t count, MoeCacheLend lend, cudaStream_t stream) {
    const int blocks = (count + kLendThreads - 1) / kLendThreads;
    moe_expert_cache_lend_kernel<<<blocks, kLendThreads, 0, stream>>>(
        pool, expert_ptr, host_ptr, slot_index, mirrors, first, count, lend);
    CUDA_CHECK(cudaGetLastError());
}

void moe_expert_cache_defer_launch(const MoeGeometry& geometry, const std::uint64_t* fill_ptr,
                                   const std::uint64_t* stage_ptr, std::uint64_t* deferred,
                                   cudaStream_t stream) {
    dispatch_moe_geometry(
        kMoeExpertCacheGeometries, geometry, "moe_expert_cache_defer", [&]<class Geometry>() {
            moe_expert_cache_defer_kernel<Geometry>
                <<<1, Geometry::kValue.experts, 0, stream>>>(fill_ptr, stage_ptr, deferred);
        });
    CUDA_CHECK(cudaGetLastError());
}

void moe_expert_cache_commit_launch(const MoeGeometry& geometry, std::uint64_t* expert_ptr,
                                    std::uint64_t* fill_ptr, std::int32_t layer,
                                    cudaStream_t stream) {
    dispatch_moe_geometry(
        kMoeExpertCacheGeometries, geometry, "moe_expert_cache_commit", [&]<class Geometry>() {
            moe_expert_cache_commit_kernel<Geometry>
                <<<1, Geometry::kValue.experts, 0, stream>>>(expert_ptr, fill_ptr, layer);
        });
    CUDA_CHECK(cudaGetLastError());
}

void moe_expert_residency_commit_launch(std::uint64_t* expert_ptr, std::uint64_t* host_ptr,
                                        std::int32_t* slot_index,
                                        const MoeExpertSlotPoolArgs (&pools)[2],
                                        std::uint32_t* domain, std::int32_t* activity,
                                        std::uint32_t* local, std::uint32_t* eligible,
                                        const std::int64_t* entries, std::int32_t count,
                                        std::int32_t* error, cudaStream_t stream) {
    moe_expert_residency_commit_kernel<<<1, kResidencyThreads, 0, stream>>>(
        expert_ptr, host_ptr, slot_index, pools[0], pools[1], domain, activity, local, eligible,
        entries, count, error);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
