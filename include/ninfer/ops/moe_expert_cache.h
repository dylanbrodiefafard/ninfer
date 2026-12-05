#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/moe_helper_contract.h"
#include "ninfer/ops/moe_experts.h"
#include "ninfer/ops/moe_route.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <cstdint>
#include <optional>

namespace ninfer::ops {

// Geometry. Every Op of this family runs at a registered MoeGeometry
// (ninfer/ops/moe_expert_record.h) with E routed experts per layer and k per token: Flash-Next E =
// 512, k = 10; Qwen4 E = 256, k = 8. The Op selects it from the row count E of its expert tables
// (expert_ptr, host_ptr, fill_ptr, source_ptr; a column Op from its I64 [E] columns) and rejects
// any other E. Owner codes are l * E + e, bitsets are I32 [E/32] per layer (Flash-Next 16, Qwen4 8
// words), and a record of codec c has record_bytes(c) = geometry.record_bytes(c) bytes (Qwen4
// records are NVFP4G16 only). The expert-helper machinery exists only at Flash-Next:
// moe_expert_cache_refill_select, moe_expert_cache_refill_publish,
// moe_expert_cache_refill_release_mirror, moe_expert_residency_commit and every MoeCacheMirrors /
// MoeMirrorState argument require E = 512.

// One slot pool per record codec, indexed by MoeExpertCodec (bit 0 of a record address).
inline constexpr std::int32_t kMoeCacheCodecTags = 2;
inline constexpr std::int32_t kMoeCacheEmptySlot = -1;
// Owner of a protected slot that holds no admitted record and is never a CLOCK victim: a slot
// lent out by moe_expert_cache_borrow (until returned), a refill reservation (until published),
// or a slot whose record the cache's owner pins there permanently (MoeExpertSlotPool).
inline constexpr std::int32_t kMoeCacheBorrowedSlot = -2;
// MoeExpertCache::slot_index entry of an expert that no slot holds.
inline constexpr std::int32_t kMoeCacheNoSlot = -1;
// Largest reference_limit (the reference counters are U8).
inline constexpr std::int32_t kMoeCacheMaxReferenceLimit = 255;
// Largest MoeExpertFrequency::halving_lookups: lookups plus one call's routed set (at most E <=
// 512) fits I32.
inline constexpr std::int32_t kMoeCacheMaxHalvingLookups = 0x7fffffff - kFlashNextMoe.experts;
static_assert(static_cast<int>(MoeExpertCodec::Nvfp4G16) == 0 &&
              static_cast<int>(MoeExpertCodec::F3G32) == 1);

// Kinds of moe_expert_cache_admit's optional counters I64 [2,2]: counters[kind + 2 c] counts
// events of codec c.
enum class MoeCacheCounter : std::int32_t { Lookups = 0, Misses = 1 };
inline constexpr std::int32_t kMoeCacheCounterKinds = 2;

/**
 * One size class of the device expert cache: N = F + X slots of record_bytes each, in two regions.
 *
 *   fixed slots s in [0, F): F = slots.bytes / record_bytes slots of one contiguous array,
 *              address(s) = slots.data + s * record_bytes;
 *   flex slots s in [F, N): X = flex_address.ne[0] slots at address(s) = flex_address[s - F]
 *              (I64 [X] holding U64 device addresses), memory that another owner lends to the
 *              cache while it holds nothing of its own, such as paged-KV pages without live KV;
 *   owner      I32 [N]: the owner code l * E + e of the record (expert e of layer l) held in
 *              slot s, -1 (kMoeCacheEmptySlot) when the slot is empty, or -2
 *              (kMoeCacheBorrowedSlot) while moe_expert_cache_borrow lends it out, while a refill
 *              reserves it, or for as long as the cache's owner pins a record there (below);
 *   referenced U8  [N]: the slot's CLOCK reference counter, in [0, reference_limit];
 *   clock_first: the first slot of the CLOCK range [clock_first, N), 0 <= clock_first <= N: the
 *              only slots moe_expert_cache_admit visits for a victim. 0 is the whole pool;
 *              clock_first = N admits nothing. Only admit reads it.
 *
 * Pinning: a cache whose owner keeps records in fixed slots for good gives each such slot owner -2
 * for its lifetime and names the slot in the record's expert_ptr entry, with no owner code and so
 * no slot_index entry naming it; the owner keeps those records outside the eligible domain of
 * every admit and stage. Owner -2 already makes the slot protected; clock_first = F also keeps
 * CLOCK from visiting the pinned slots at all, so a hand never spends windows on them.
 *
 * Slot order is the CLOCK order, and moe_expert_cache_borrow lends runs of it within one region;
 * it does not follow addresses. record_bytes is a nonzero multiple of 256 (kMoeRecordAlignment),
 * slots.data is 256-byte aligned and slots.bytes is F * record_bytes, or slots is {nullptr, 0}
 * (F = 0); a pool without flex slots has null flex_address data (X = 0). Every flex address is
 * 256-byte aligned and names record_bytes bytes, disjoint from every other slot and from every
 * table, record and metadata array the Ops use (the device addresses cannot be checked on the
 * host; a violation is undefined behavior). flex_address is read only, and only by admit for a
 * slot it assigns; its contents, X and the slot order stay fixed while the views are in use (a
 * captured graph bakes them in), and lending a flex slot changes its owner state, never its
 * address. moe_expert_cache_fill writes record_bytes(c) bytes into a slot of pool c,
 * so a production pool uses at least that stride (exactly it in the target). A pool without slots
 * (N = 0) has null owner and referenced data, its record_bytes is ignored, and its records are
 * never admitted. N < 2^31. Non-owning views; this Op family never reads or writes the slot bytes
 * except moe_expert_cache_fill, which writes them.
 */
struct MoeExpertSlotPool {
    DeviceSpan slots;
    std::size_t record_bytes = 0;
    Tensor flex_address;
    Tensor owner;
    Tensor referenced;
    std::int32_t clock_first = 0;
};

/** The slots of a pool that moe_expert_cache_borrow and moe_expert_cache_return address. */
enum class MoeCacheSlotRegion : std::uint8_t {
    // Slots [0, F): their bytes are contiguous, so a borrowed run is one streaming window.
    Fixed,
    // Slots [F, N): lent back to the owner of their memory while it needs the bytes.
    Flex,
};

/**
 * Per-expert lookup frequencies for the admission filter, over L layers:
 *
 *   counts   I32 [E,L]: counts[e,l] is the number of admit calls of layer l whose routed set
 *            held e since the counters were zeroed, halved (floor) at every halving;
 *   lookups  I32 [1]: lookups (routed-set elements, every layer) since the last halving.
 *
 * Every counts value is in [0, 2^31 - 1] and lookups in [0, halving_lookups). A halving happens
 * when lookups reaches halving_lookups, in [1, kMoeCacheMaxHalvingLookups] (2^31 - 513, so that
 * lookups plus one call's routed set fits I32): every count is shifted right by one and lookups
 * restarts at 0. The caller zeroes both tensors before the first admit.
 */
struct MoeExpertFrequency {
    Tensor counts;
    Tensor lookups;
    std::int32_t halving_lookups = 0;
};

/**
 * The complete device state of the expert cache, global across layers: pools[c] holds records
 * of codec c; slot_index I32 [E,L] (contiguous, column l = layer l) is the inverse of the
 * owners: slot_index[e,l] = s when slot s of pool tag(host_ptr[e,l]) has owner l * E + e, and
 * kMoeCacheNoSlot (-1) when no slot does; clock_hands I32 [2] is the next CLOCK position of each
 * pool, an absolute slot index in its CLOCK range [clock_first, N) when that range is nonempty
 * (admit neither reads nor writes the hand of a pool with an empty range); reference_limit in
 * [1, kMoeCacheMaxReferenceLimit] caps the reference counters (1 is CLOCK's reference bit, K > 1
 * GCLOCK with counters up to K); frequency, when its counts are present (data not null), counts
 * every admit's lookups and enables MoeCacheAdmission::FrequencyFilter.
 */
struct MoeExpertCache {
    MoeExpertSlotPool pools[kMoeCacheCodecTags];
    Tensor slot_index;
    Tensor clock_hands;
    std::int32_t reference_limit = 1;
    MoeExpertFrequency frequency;
};

/** Whether an admit adds its routed mirror records to the frequency state (MoeCacheMirrors). */
enum class MoeMirrorLookups : std::uint8_t {
    // Count them: the call's routes are decode/verification routes that rank mirror candidates.
    // Whether they also advance the halving period is device state (kMoeMirrorPaces), so a
    // captured admit follows a placement that is settled only after capture.
    Counted,
    // Do not count them (prefill): the domain still protects routed mirrors and weighs mirror
    // victims.
    Ignored,
};

// Entries of MoeMirrorState::activity.
inline constexpr std::int32_t kMoeMirrorPlacementOpen   = 0;
inline constexpr std::int32_t kMoeMirrorSlots           = 1;
inline constexpr std::int32_t kMoeMirrorPaces           = 2;
inline constexpr std::int32_t kMoeMirrorActivityEntries = 3;

/**
 * The mirror state of the cache: records that its pools may hold only as mirrors, copies of a
 * record that another device keeps as its master (the expert helper's bank,
 * docs/maintainer/qwen3.8-flash-next-expert-helper.md), and how many slots hold one. Only
 * moe_expert_cache_refill_select places a mirror (and the caller, before any Op runs); admit
 * eviction, KV reclaims (moe_expert_cache_borrow), refill replacement and
 * moe_expert_residency_commit remove it.
 *
 *   domain   I32 [E/32,L] holding U32 bitsets: bit e % 32 of word e / 32 of row l set when record
 *            (l, e) is a mirror record. Contiguous; only the caller and
 *            moe_expert_residency_commit write it, between Op calls in stream order. No admit's
 *            eligible bitset of any layer intersects it (precondition), so every routed record
 *            is in at most one domain.
 *   activity I32 [3], contiguous:
 *            activity[kMoeMirrorPlacementOpen] is nonzero while the caller lets refill place
 *            mirrors. Only the caller writes it, between Op calls in stream order; the Ops only
 *            read it.
 *            activity[kMoeMirrorSlots] = S, the slots whose owner is a mirror record plus the
 *            slot of a pending refill reservation of one. The Ops keep S exact whenever they
 *            receive this state: admit subtracts every mirror it evicts, refill select adds the
 *            mirror it reserves and subtracts the mirror it evicts, borrow subtracts every mirror
 *            it evicts, publish turns a mirror reservation into that mirror's slot or, when the
 *            record left the domain, subtracts it, release subtracts a mirror reservation it
 *            withdraws, and moe_expert_residency_commit subtracts a mirror whose flex copy it
 *            releases. The caller sets S for the mirrors it places itself and passes the state to
 *            every borrow of a range that can hold a mirror.
 *
 *            activity[kMoeMirrorPaces] is nonzero when an admit's counted mirror lookups also
 *            advance the frequency halving period (MoeCacheMirrors). Only the caller writes it,
 *            between Op calls in stream order; only admit with Counted lookups reads it.
 *
 * The mirrors are inactive while the first two entries are zero: no slot holds a mirror and refill
 * places none, so admit takes no mirror step (MoeCacheMirrors) and moe_expert_partition uses its
 * static split. A caller that closes placement once no mirror is worth a copy therefore pays
 * nothing for the mirror machinery after the last mirror leaves.
 */
struct MoeMirrorState {
    Tensor domain;
    Tensor activity;
};

/**
 * The mirrors of moe_expert_cache_admit, over the cache's MoeMirrorState:
 *
 *   state    the domain and activity (MoeMirrorState).
 *   lookups  whether admit counts the call's routed mirror records (below).
 *   counters I64 [2] or null; with Counted lookups, counters[0] += the routed mirror records of
 *            the call and counters[1] += those of them resident in a slot (the mirror hits),
 *            modulo 2^64. Requires Counted lookups.
 *   primary_weight W in [1, kMoeCacheMaxPrimaryWeight]: the benefit of one use of a resident
 *            primary (eligible) record relative to one use of a mirror. The values of primary
 *            and mirror records are W times their count and their count, respectively.
 *
 * Effects on moe_expert_cache_admit, with V = R intersected with row `layer` of domain (the
 * call's routed mirror records, taken before eligibility filtering): the slot of every v in V is
 * protected like the slot of a routed eligible expert; every other mirror-held slot is a CLOCK
 * candidate, with the weighted filter below. Hits never raise a mirror's reference counter
 * (V is outside U), so CLOCK reaches unreferenced mirrors before referenced eligible records. When
 * the CLOCK victim of miss u holds a mirror o, u is admitted only when
 * W * counts[u] > counts[o] + kMoeCacheReplacementMargin
 * (counts after step 2; this replaces the FrequencyFilter comparison for that pair, under either
 * admission, and requires the frequency state); otherwise slot s is left unchanged and the hand
 * stays advanced, as for a filtered miss. With Counted lookups, frequency step 2 also counts every
 * v in V. Its lookups total grows by |U| while activity[kMoeMirrorPaces] is zero, so the halving
 * period stays paced by the cache's own lookups and mirror traffic (which can outnumber them many
 * times over) does not age the eligible records' counts faster, and by |U| + |V| while it is
 * nonzero (a cache whose own lookups never advance the period). V takes no part in hits, misses,
 * admission or the Lookups/Misses counters, whether its records are resident or not.
 * Every mirror the call evicts decrements activity[kMoeMirrorSlots].
 *
 * The call reads the activity when it starts. While the mirrors are inactive,
 * the call is exactly the call without mirrors: no slot holds a mirror, so no protection or
 * weighted comparison applies, and V is not counted (neither the frequency state nor the
 * counters change for it), since no refill can rank a mirror candidate before placement opens.
 */
struct MoeCacheMirrors {
    MoeMirrorState state;
    MoeMirrorLookups lookups = MoeMirrorLookups::Ignored;
    Tensor counters;
    std::int32_t primary_weight = 1;
};

// Largest MoeCacheMirrors / MoeRefillMirrors primary_weight; weighted counts are compared in 64
// bits.
inline constexpr std::int32_t kMoeCacheMaxPrimaryWeight = 1024;
// Leave a one-unit deadband in weighted count space to avoid replacing on ties or a one-unit
// advantage. Refill applies this to all its swaps; demand applies it only to mirror victims.
inline constexpr std::int32_t kMoeCacheReplacementMargin = 1;

/** Which misses moe_expert_cache_admit admits into the pools. */
enum class MoeCacheAdmission : std::uint8_t {
    // Every miss for which an unprotected slot exists (a mirror victim still applies the
    // MoeCacheMirrors weight).
    EveryMiss,
    // A miss only when its frequency count exceeds that of the CLOCK victim's owner (a TinyLFU
    // filter); an empty victim slot always admits. Requires cache.frequency.
    FrequencyFilter,
};

/**
 * Op: moe_expert_cache_admit
 *
 * Math / indexing:
 *   Tables over L layers (I64 holding U64 bit patterns; column l is layer l):
 *     expert_ptr [E,L]  the record address moe_experts reads expert e of layer l from: the
 *                         mapped host record host_ptr[e,l], or address(s) | c of the slot s of
 *                         pool c that holds it, with c = tag(host_ptr[e,l]) = host_ptr[e,l] & 1;
 *     host_ptr   [E,L]  the device-mapped host record of every expert, codec in bit 0; read
 *                         only;
 *     fill_ptr   [E,L]  the untagged slot address moe_expert_cache_fill copies the record to,
 *                         or 0 for no fill.
 *   With R the set of ids in ids [k,T], U = R intersected with the eligible experts when
 *   eligible is given (otherwise U = R), and l = layer, a slot of a pool is "protected" when its
 *   owner is -2 (lent, reserved or pinned) or l * E + u for some u in U (slots taken below
 *   become protected), and K = cache.reference_limit. Then:
 *   1. Hit: each u in U with expert_ptr[u,l] != host_ptr[u,l] sets referenced[s] =
 *      min(referenced[s] + 1, K) for the slot s = slot_index[u,l] that holds it (1 when K = 1).
 *   2. Frequency (when cache.frequency is present): counts[u,l] = min(counts[u,l] + 1, 2^31 - 1)
 *      for every u in U, then lookups += |U|; when lookups >= halving_lookups, every count of
 *      every layer is halved (floor) and lookups = 0.
 *   3. Miss: each u in U with expert_ptr[u,l] == host_ptr[u,l], in ascending u, in pool c =
 *      tag(host_ptr[u,l]) with CLOCK range [b, N) (b = clock_first) of M = N - b slots: if M = 0
 *      or every slot of the range is protected, u is not admitted and the pool is unchanged.
 *      Otherwise CLOCK picks a victim: repeat { s = hand; hand = b + (hand - b + 1) mod M; if s is
 *      protected continue; if referenced[s] > 0 { referenced[s] -= 1; continue } stop }; with
 *      b = 0 this is CLOCK over the whole pool. A slot below b is never visited, so it is never a
 *      victim and its counter changes only through hits. With
 *      MoeCacheAdmission::FrequencyFilter, when owner[s] = o >= 0 and
 *      counts[u,l] <= counts[o mod E, o / E] (after step 2), u is not admitted and slot s is
 *      left unchanged (the hand stays advanced). Otherwise, when owner[s] = o >= 0,
 *      expert_ptr[o mod E, o / E] = host_ptr[o mod E, o / E] and slot_index[o mod E,
 *      o / E] = -1; then owner[s] = l * E + u, referenced[s] = 1, slot_index[u,l] = s and
 *      fill_ptr[u,l] = address(s), a fixed or a flex slot alike.
 *   expert_ptr[u,l] of an admitted miss keeps its host address until moe_expert_cache_commit; a
 *   miss that is not admitted is read by moe_experts through its mapped host record.
 *   4. Counters (when counters is given), with the classification of steps 1 and 3 taken on
 *      entry:
 *      counters[Lookups + 2 c] += the number of u in U with tag(host_ptr[u,l]) = c, and
 *      counters[Misses + 2 c] += the number of those with expert_ptr[u,l] == host_ptr[u,l],
 *      admitted or not. U is a set: an expert routed by several (token, k) pairs of the call
 *      counts once, matching the one record read per miss that the fill or moe_experts makes.
 *      The sums wrap modulo 2^64; the caller zeroes the counters when it starts a measurement.
 *   5. Route counts (when route_counts is given): route_counts[r,l] += 1 for every r in R,
 *      independent of eligibility, residency and admission, wrapping modulo 2^64.
 *   Eligibility (the expert-helper split, docs/maintainer/qwen3.8-flash-next-expert-helper.md):
 *   eligible is layer l's bitset, bit e % 32 of word e / 32 set when expert e may be cached (a
 *   local expert). An ineligible routed expert is outside U for steps 1-4: no hit, lookup,
 *   frequency count, miss or protection. Route counts in step 5 still include it. Without
 *   eligible every expert is eligible, which is the unrestricted Op.
 *   Mirrors (MoeCacheMirrors, requires eligible and the frequency state): while they are active,
 *   the slots of routed mirror records are protected in step 3, a miss whose victim holds a
 *   mirror is admitted only under the primary_weight comparison (and decrements the mirror slot
 *   count), and with counted lookups the routed mirror records enter step 2 and the mirror
 *   counters; while they are inactive, none of this applies.
 *
 * Logical shapes:
 *   ids I32 [k,T], T >= 1 with k T < 2^31, every id in [0,E); expert_ptr, host_ptr and
 *   fill_ptr I64 [E,L], L >= 1 with E L < 2^31; 0 <= layer < L; counters, when not null,
 *   contiguous I64 [2,2] (kind, codec); frequency counts, when present, contiguous I32 [E,L]
 *   with lookups contiguous I32 [1]; cache.slot_index contiguous I32 [E,L]; eligible, when not
 *   null, contiguous I32 [E/32] holding U32 bit patterns (kMoeExpertMaskWords), read only;
 *   route_counts, when not null, contiguous I64 [E,L]. Both optional tensors are disjoint from
 *   every other operand.
 *
 * Supported domain:
 *   Exact integer and address arithmetic. On entry the state is consistent: every fill_ptr entry
 *   is 0; every referenced value is in [0, K]; each hand lies in its pool's CLOCK range when that
 *   range is nonempty (the host checks only 0 <= clock_first <= N); every owner code occurs in at
 *   most one slot, of pool c = tag(host_ptr[e,l]) for owner code l * E + e, and slot_index is
 *   the inverse of the owners (MoeExpertCache); expert_ptr[e,l] is address(slot_index[e,l]) | c
 *   when slot_index[e,l] >= 0 and host_ptr[e,l] otherwise, except for pinned records
 *   (MoeExpertSlotPool), which no call's eligible bitset includes; host records lie outside every
 *   pool. Violations (device values the Op cannot check on the host) are undefined behavior.
 *
 * Effects:
 *   Writes expert_ptr only for evicted owners (any layer), slot_index only for evicted owners and
 *   admitted misses, fill_ptr only in column layer, owner, referenced and clock_hands of the
 *   pools, the frequency state when present, counters and route_counts when given, and with
 *   mirrors their counters and activity[kMoeMirrorSlots]; nothing else. Between admit and
 *   commit an admitted miss already has its slot_index entry while its expert_ptr entry still
 *   names the host record.
 *   ids and host_ptr are read only. The state is consistent again after the commit. Invariants
 *   the schedule relies on:
 *   - a slot evicted by this call is never read by this layer's moe_experts: its owner is not
 *     routed here and its table entry already names the host record;
 *   - pools are global across layers: a victim may belong to any layer, whose earlier kernels
 *     precede this call in stream order and whose next call reads the host record;
 *   - a slot is published in expert_ptr only by moe_expert_cache_commit, which runs after the
 *     moe_expert_cache_fill that wrote it.
 *   Required order per layer call, with no other admit in between: (1) admit; (2)
 *   moe_expert_cache_fill, on the same stream or on a second stream that waits for an event
 *   recorded after admit; (3) either commit and then moe_experts with this layer's column of
 *   expert_ptr as its expert table (reading every admitted record from its slot), or that
 *   moe_experts with a MoeExpertsDeferral of this layer's fill_ptr column (or of its
 *   moe_expert_cache_defer merge with a staging column, which reads the fill column before commit)
 *   and an event recorded after the fill, and then commit. Commit always follows the fill. All
 *   tensors and pool metadata are pairwise disjoint device memory. Calls sharing counters or
 *   route_counts run in stream order (one stream): the single CTA adds each counter, and thread
 *   e increments route_counts[e,layer], with plain read-modify-writes; no atomics are needed.
 *
 * Workspace: none.
 *
 * Execution:
 *   Asynchronous on stream with a fixed launch shape and no host round trip; graph-capturable
 *   for fixed T, layer and views. Deterministic. Invalid arguments throw std::invalid_argument.
 *   A pool's CLOCK work scales with its range M, not with N: once every slot of the range is
 *   protected (lent and reserved slots fill it, or the call's own misses take the rest), the call
 *   gives up its remaining misses after visiting each slot of the range once more.
 */
void moe_expert_cache_admit(const Tensor& ids, Tensor& expert_ptr, const Tensor& host_ptr,
                            Tensor& fill_ptr, const MoeExpertCache& cache, std::int32_t layer,
                            MoeCacheAdmission admission, cudaStream_t stream,
                            Tensor* counters = nullptr, const Tensor* eligible = nullptr,
                            Tensor* route_counts           = nullptr,
                            const MoeCacheMirrors* mirrors = nullptr);

/**
 * Refill's mirror state, with domain disjoint from eligible. Select reads the placement gate
 * and maintains the mirror-slot count. primary_weight is as in MoeCacheMirrors; min_count >= 1
 * is the live frequency a nonresident mirror needs to be a candidate (2 is the second counted
 * lookup since the counts were last halved).
 */
struct MoeRefillMirrors {
    MoeMirrorState state;
    std::int32_t min_count      = 1;
    std::int32_t primary_weight = 1;
};

/**
 * Op: moe_expert_cache_refill_select / moe_expert_cache_refill_publish /
 *     moe_expert_cache_refill_release_mirror
 *
 * Select reserves one F3 flex slot for one nonresident F3 record. A record is nonresident when
 * slot_index is -1; counts are the live frequency counts. Candidates come in two classes:
 *
 *   primary: the F3 records in eligible (all records without eligible), any count;
 *   mirror:  with placement open, the F3 records of the mirror domain with count >= min_count.
 *
 * Primary value is primary_weight * count; mirror value is count (compared in I64). Pick the
 * greatest-value candidate (ties to primary, then lower layer-major code). Place it into the
 * highest empty flex slot if one exists. Otherwise, with mirrors, pick the occupied flex slot
 * of least value (ties to lower slot); only mirror owners are considered when placement is
 * closed. Replace its owner only if the candidate exceeds its value by more than
 * kMoeCacheReplacementMargin. Eviction restores expert_ptr[o] = host_ptr[o] and
 * slot_index[o] = -1, and decrements activity[kMoeMirrorSlots] if o was a mirror. With no
 * suitable candidate or slot, do not reserve anything.
 *
 * Without a candidate or slot, state = {-1,-1}; otherwise state = {code,slot}, owner[slot] = -2
 * and referenced[slot] = 0, and a selected mirror record adds 1 to activity[kMoeMirrorSlots]
 * (its reservation counts as a mirror slot from here on). The selected record's own table and
 * slot_index entries do not change: demand may independently admit a primary record while the
 * copy is pending (never a mirror record, which is outside admit's domain). source and destination
 * are zeroed I64 [E] columns except entry 0, which holds host_ptr[code] and, for a mapped host
 * record, the selected slot's untagged address. moe_expert_cache_fill(source, destination, 0)
 * copies that record exactly. For a mirror whose host entry is only a codec tag, destination
 * stays zero (no mapped fill); the caller must copy bank record code into flex slot slot before
 * publishing.
 *
 * Publish follows that copy and all prior cache operations. For a nonempty state the reservation
 * is valid when the record is still nonresident and still where select found it: for a primary
 * reservation (source[0] names a record address) host_ptr[code] == source[0], for a mirror
 * reservation (source[0] is a codec tag only) code is still in mirrors.domain. A valid
 * reservation publishes: owner[slot] = code, referenced[slot] = 1, slot_index[code] = slot and
 * expert_ptr[code] = address(slot) | 1. Otherwise (demand admitted the record meanwhile, or
 * moe_expert_residency_commit moved it) the reserved slot is returned empty, and an invalid
 * mirror reservation subtracts 1 from activity[kMoeMirrorSlots]. In every case state becomes
 * {-1,-1}. Empty state is a no-op. Counts and hands do not change. This is independent of
 * demand's fill_ptr and commit columns. mirrors is the state select received (null when it had
 * none); source is the column select wrote, unchanged since.
 *
 * Release withdraws a mirror reservation whose record was never copied into its slot, for a
 * caller that must settle the reservation before that copy can run. A mirror reservation is one
 * whose source[0] is a codec tag only (select found no host record), whatever the record's
 * domain bit is now. For one, owner[slot] = kMoeCacheEmptySlot, referenced[slot] = 0,
 * activity[kMoeMirrorSlots] -= 1 and state becomes {-1,-1}; otherwise nothing changes, so a
 * primary reservation (whose fill follows select on the device) is left for publish. An owner
 * that select evicted to make room stays evicted. Release follows select in stream order, and no
 * copy into the slot may be pending or follow it.
 *
 * Shapes/domain: expert_ptr, host_ptr, cache and its frequency state as for admit; state
 * contiguous I32 [2]; source, destination contiguous I64 [E]; optional eligible contiguous I32
 * [E/32,L] holding U32 bits; mirrors requires eligible. All operands and pool metadata are pairwise
 * disjoint. Select requires settled demand fills, no outstanding refill reservation, no pending
 * reader of any flex slot's record (an evicted owner's slot is rewritten by the copy), and
 * consistent cache state; publish requires the reservation still protected (owner -2) and its
 * copy complete. No borrow/return touches that slot between select and publish. Other demand
 * admissions may run between them. All views and slot addresses stay stable. Exact; no
 * workspace; one CTA of 1024 threads; asynchronous, deterministic, graph-capturable. Invalid
 * host-visible arguments throw std::invalid_argument.
 */
void moe_expert_cache_refill_select(Tensor& expert_ptr, const Tensor& host_ptr,
                                    const MoeExpertCache& cache, Tensor& state, Tensor& source,
                                    Tensor& destination, cudaStream_t stream,
                                    const Tensor* eligible          = nullptr,
                                    const MoeRefillMirrors* mirrors = nullptr);
void moe_expert_cache_refill_publish(Tensor& expert_ptr, const Tensor& host_ptr,
                                     const MoeExpertCache& cache, Tensor& state,
                                     const Tensor& source, cudaStream_t stream,
                                     const MoeMirrorState* mirrors = nullptr);
void moe_expert_cache_refill_release_mirror(const MoeExpertCache& cache, Tensor& state,
                                            const Tensor& source, const MoeMirrorState& mirrors,
                                            cudaStream_t stream);

/**
 * Op: moe_expert_cache_borrow / moe_expert_cache_return
 *
 * Lends the slots s0 + [first, first + count) of pool c = tag(codec) out of the cache, where s0 =
 * 0 for MoeCacheSlotRegion::Fixed and s0 = F for MoeCacheSlotRegion::Flex: a fixed run's bytes,
 * slots.data + first * record_bytes onward, form one streaming window; a flex run goes back to the
 * owner of the memory behind its addresses. borrow evicts each slot's owner o >= 0
 * (expert_ptr[o mod E, o / E] = host_ptr[o mod E, o / E] and slot_index[o mod E, o /
 * E] = -1) and sets owner = kMoeCacheBorrowedSlot and referenced = 0. While borrowed a slot is
 * protected: no admit takes it, and nothing reads it through the tables. return gives the slots
 * back empty (owner = kMoeCacheEmptySlot, referenced = 0). With mirrors (the cache's
 * MoeMirrorState, required whenever the range can hold a mirror), every evicted owner in the
 * domain subtracts 1 from activity[kMoeMirrorSlots] (an atomic subtraction, since the range's
 * threads evict concurrently). Nothing else changes; the hand stays where it is. Eviction loses
 * no record: the immutable source is the host store or, for mirrors, the helper bank.
 *
 * Preconditions: 1 <= count and first + count <= F (Fixed) or X (Flex) of the pool, which the host
 * checks; for borrow no slot of the range is borrowed, for return every slot of it is; the cache
 * state is consistent (admit's domain) and no fill is pending. expert_ptr and host_ptr are I64
 * [E,L] and cache.slot_index I32 [E,L] as for admit, pairwise disjoint and disjoint from the
 * pool's owner and referenced arrays and from the mirror state. The caller orders every reader of
 * an evicted record before borrow and every other user of the lent bytes between borrow and return
 * (stream order or events). Grid-stride over the range; no workspace; asynchronous and graph-
 * capturable; invalid arguments (as far as the host can see them) throw std::invalid_argument.
 */
void moe_expert_cache_borrow(Tensor& expert_ptr, const Tensor& host_ptr,
                             const MoeExpertCache& cache, MoeExpertCodec codec,
                             MoeCacheSlotRegion region, std::int32_t first, std::int32_t count,
                             cudaStream_t stream, const MoeMirrorState* mirrors = nullptr);

void moe_expert_cache_return(const MoeExpertCache& cache, MoeExpertCodec codec,
                             MoeCacheSlotRegion region, std::int32_t first, std::int32_t count,
                             cudaStream_t stream);

// Words of one moe_expert_residency_commit entry (I64 each).
inline constexpr std::int32_t kMoeResidencyEntryWords = 8;
// Index of each word of an entry.
enum class MoeResidencyEntryWord : std::int32_t {
    Code           = 0, // record code l * E + e
    ExpectedExpert = 1, // expert_ptr of the durable copy before the commit
    ExpectedHost   = 2, // host_ptr before the commit
    Expert         = 3, // expert_ptr after the commit
    Host           = 4, // host_ptr after the commit
    Bits           = 5, // MoeResidencyBit flags after the commit
};
// Flags of the Bits word: membership of the record after the commit.
inline constexpr std::int64_t kMoeResidencyLocal    = 1; // local: the primary computes it
inline constexpr std::int64_t kMoeResidencyEligible = 2; // admit/stage/refill eligible
inline constexpr std::int64_t kMoeResidencyMirror   = 4; // mirror domain
// Largest entry count of one commit.
inline constexpr std::int32_t kMoeResidencyMaxEntries = 4096;

/**
 * Op: moe_expert_residency_commit
 *
 * Moves records between durable locations of a tiered expert cache
 * (docs/maintainer/qwen3.8-flash-next-adaptive-residency.md §17.3): each entry names a record
 * whose bytes already sit at their new durable location, and the Op rewrites the record's table
 * entries and memberships in one stream-ordered step. For entry i of entries (I64 [8,n], word w of
 * entry i at w + 8 i, MoeResidencyEntryWord) with code r, slot s = slot_index[r] and c = tag(host
 * expected):
 *
 *   1. Pre-state check: host_ptr[r] == ExpectedHost and expert_ptr[r] == ExpectedExpert when
 *      s = -1, or expert_ptr[r] == address(s) | c of pool c and owner[s] == r when s >= 0 (a
 *      flex copy). On a mismatch the entry changes nothing and, when error[0] is 0, it becomes
 *      1 + the index of one failing entry (whichever thread stores first). The Op never clears
 *      error; the caller zeroes it before the call.
 *   2. Flex release: when s >= 0, owner[s] = kMoeCacheEmptySlot, referenced[s] = 0 and
 *      slot_index[r] = -1; when r is in the mirror domain before this commit,
 *      activity[kMoeMirrorSlots] -= 1.
 *   3. expert_ptr[r] = Expert, host_ptr[r] = Host, and bit r of local, eligible and
 *      mirrors.domain (U32 bitsets, bit e % 32 of word e / 32 of row l) set from the Bits flags
 *      kMoeResidencyLocal, kMoeResidencyEligible and kMoeResidencyMirror, cleared otherwise.
 *
 * Every other value is unchanged. Entries with a failed check are skipped; the others commit.
 *
 * Preconditions (the host cannot check the device words): entry codes are distinct and in
 * [0, E L); Expert and Host carry the codec tag of the record and are consistent tables of the
 * cache (expert_ptr == host_ptr for a mapped or helper-held record, a pinned fixed slot otherwise);
 * no demand fill is pending; a refill reservation of an entry's record is left untouched, for
 * publish or release to settle against the record's new residency; every reader of
 * the old addresses is ordered by the caller (stream order or events); after the commit no admit's
 * eligible set intersects the mirror domain. The Op never reads or writes record bytes.
 *
 * Shapes: expert_ptr and host_ptr I64 [E,L] and cache.slot_index I32 [E,L] as for admit;
 * local, eligible and mirrors.domain contiguous I32 [E/32,L]; mirrors.activity I32 [3]; entries
 * contiguous I64 [8,n] with 1 <= n <= kMoeResidencyMaxEntries; error contiguous I32 [1]. All
 * pairwise disjoint and disjoint from the pools' metadata. One CTA of 128 threads, entries
 * strided over threads (bit and count updates are atomic); asynchronous, graph-capturable, no
 * workspace. Invalid host-visible arguments throw std::invalid_argument.
 */
void moe_expert_residency_commit(Tensor& expert_ptr, Tensor& host_ptr, const MoeExpertCache& cache,
                                 const MoeMirrorState& mirrors, Tensor& local, Tensor& eligible,
                                 const Tensor& entries, Tensor& error, cudaStream_t stream);

/**
 * CTAs of one moe_expert_cache_fill launch for a device with `multiprocessors` SMs: one per SM.
 * On the RTX 5090 at PCIe Gen5 x16 one CTA per SM copies at the mapped-read roof: 47-49 GB/s for
 * 16 to 512 F3 records and 45 GB/s for three, against 51-54 GB/s for a copy-engine cudaMemcpy of
 * the same bytes. Two or four CTAs per SM, or 2, 8 or 16 loads in flight per thread, measure the
 * same or up to 3 GB/s less except at three records, so the fill's resident CTAs leave each SM
 * room for the kernels that run beside it.
 */
[[nodiscard]] constexpr std::int32_t moe_expert_cache_fill_blocks(std::int32_t multiprocessors) {
    return multiprocessors;
}

/**
 * CTAs of a staging fill (the records moe_expert_cache_stage places), which copies while another
 * layer's dense kernels run. On the RTX 5090 at PCIe Gen5 x16, 12 CTAs copy F3 records at 44-52
 * GB/s, within reach of the mapped-read roof, while 4 CTAs fall below it; the other SMs stay free
 * for the kernels beside the copy.
 */
inline constexpr std::int32_t kMoeStagingFillBlocks = 12;

/**
 * Op: moe_expert_cache_fill
 *
 * For every e in [0,E) with fill_ptr[e,layer] != 0, copies the record_bytes(c) bytes
 * of the source record at source_ptr[e,layer] with its codec tag c = source_ptr[e,layer] & 1
 * cleared, to the destination address fill_ptr[e,layer]. A source record is device-mapped pinned
 * host memory or device memory, read the same way: a host table, or the source column of
 * moe_expert_cache_stage, which names staged VRAM copies of host records. Writes only those
 * destination bytes; the tables are read only. The copy is exact.
 *
 * Shapes: source_ptr and fill_ptr are disjoint I64 [E,L] as for moe_expert_cache_admit's tables,
 * 0 <= layer < L. Column layer of fill_ptr comes from moe_expert_cache_admit (fixed or flex slots
 * of the codec's pool), moe_expert_cache_window (window placements) or moe_expert_cache_stage
 * (staging placements), the last two passed with a source column as single-layer tables: every
 * nonzero entry is a 256-byte aligned destination holding at least record_bytes(c)
 * bytes, disjoint from every other entry's destination, from every source record read and from
 * every table, and no enqueued work reads or writes those destinations until this call completes;
 * every source record read stays unchanged until then. The schedule guarantees this: admit assigns
 * only slots whose owners this layer does not route, commit and a moe_experts deferral wait for
 * this call, a window or staging span is refilled only after its previous readers are done, and a
 * staged source is rewritten only by a later staging fill.
 *
 * Grid: `blocks` CTAs of 256 threads (moe_expert_cache_fill_blocks(SM count) when not given, a
 * value in [1, 1024] otherwise), independent of how many fills are pending, so the launch is
 * graph-capturable and an empty column costs one table scan per CTA. Each CTA reads the column's
 * E fill entries and forms in shared memory the exclusive prefix of the pending records' 16-byte
 * words, the records concatenated in ascending e. The grid strides over that word range with four
 * independent 16-byte loads in flight per thread (consecutive threads take consecutive words, so a
 * warp reads 512 contiguous source bytes per load except where its words straddle two records),
 * finds each word's record by binary search of the prefix, and stores the word at the same offset
 * of its destination. Pending fills of the whole layer therefore share every CTA, and mapped reads
 * keep enough bytes in flight to run at PCIe rate.
 *
 * No workspace; asynchronous on stream, deterministic, and graph-capturable for fixed views, layer
 * and grid. Invalid arguments throw std::invalid_argument.
 */
void moe_expert_cache_fill(const Tensor& source_ptr, const Tensor& fill_ptr, std::int32_t layer,
                           cudaStream_t stream, std::optional<std::int32_t> blocks = std::nullopt);

/**
 * Op: moe_expert_cache_window
 *
 * Places one layer's non-resident records in a streaming window, for a chunk that routes to nearly
 * every expert and admits none. With l = layer, let N be the experts e in ascending order whose
 * expert_ptr[e,l] == host_ptr[e,l] (not resident in a slot), n_e = record_bytes(c) for
 * c = tag(host_ptr[e,l]), and p_e = sum of n_e' over the e' in N below e. Then window_ptr[e] =
 * window.data + p_e for e in N with p_e + n_e <= window.bytes, and 0 for every other e (resident,
 * or past the window, which leaves the record on its mapped host address). The placed records
 * therefore pack the window from its start in ascending e, each 256-byte aligned (record sizes are
 * multiples of 256).
 *
 * Shapes: expert_ptr and host_ptr I64 [E,L] as for moe_expert_cache_admit, 0 <= layer < L;
 * window_ptr contiguous I64 [E], 8-byte aligned, disjoint from both tables; window.data
 * 256-byte aligned, or null with window.bytes == 0 (every entry 0). The tables are read only.
 *
 * Consumers: window_ptr has the layout of a fill_ptr column, so moe_expert_cache_fill with
 * host_ptr's column l and window_ptr as single-layer tables copies the placed records, and
 * moe_experts reads them through a MoeExpertsDeferral of window_ptr after that fill.
 *
 * Grid: one CTA of E threads; thread e computes n_e for a non-resident e and the block scan of
 * the E sizes gives p_e. Exact; deterministic; asynchronous on stream and graph-capturable for
 * fixed views, layer and window. Invalid arguments throw std::invalid_argument.
 */
void moe_expert_cache_window(const Tensor& expert_ptr, const Tensor& host_ptr, std::int32_t layer,
                             DeviceSpan window, Tensor& window_ptr, cudaStream_t stream);

// Predicted tokens moe_expert_cache_stage accepts: its U32 expert scores cannot overflow up to
// this extent, which covers every decode and verification round.
inline constexpr std::int32_t kMoeStageMaxTokens = 8192;

/**
 * Op: moe_expert_cache_stage
 *
 * Chooses which non-resident records of layer l = layer a staging fill copies into VRAM before the
 * layer routes, from a prediction of its routes. With c = candidates and the exact integer weights
 * W_j = 360360 / (4 + j), j in [0,10) (that is, 1 / (4 + j) scaled by lcm(4..13) = 360360):
 *
 *   score[e]   = sum of W_j over every (j, t) with j < c, t < T and predicted[j,t] = e (ids outside
 *                [0,E) contribute nothing);
 *   resident e : expert_ptr[e,l] != host_ptr[e,l];
 *   eligible e : the bit of e in eligible (bit e % 32 of word e / 32), or every e without it;
 *   candidates : every non-resident eligible e with score[e] > 0, in descending score, ties to the
 *                lower e;
 *   placement  : with used = 0, each candidate e in that order, of n_e = record_bytes(
 *                tag(host_ptr[e,l])) bytes, is placed at offset used when used + n_e <=
 *                budget_bytes (then used += n_e) and is skipped otherwise;
 *   stage_ptr[e] = staging.data + the offset of a placed e, else 0;
 *   source[e]    = stage_ptr[e] | tag(host_ptr[e,l]) for a placed e, else host_ptr[e,l].
 *
 * The weights rank an expert by summed reciprocal ranks, so an expert several tokens predict, or
 * one predicted first, comes before one predicted once at a late rank; integer weights make the
 * order exact. Placed records are 256-byte aligned (record sizes are multiples of 256).
 *
 * Consumers:
 *   1. moe_expert_cache_fill with host_ptr's column l and stage_ptr as single-layer tables copies
 *      the placed records into the staging span (the staging fill);
 *   2. after the staging fill, source is the source column of moe_expert_cache_fill for the
 *      layer's admitted misses (fill_ptr's column l from moe_expert_cache_admit), which copies a
 *      staged record from VRAM and any other from its host record;
 *   3. moe_expert_cache_defer merges stage_ptr into the layer's deferral, through which
 *      moe_experts reads the staged records that admit did not admit.
 *   Placement uses the residency on entry. Every source entry names bytes equal to the host
 *   record, so the admitted fill is exact for any admission; when the schedule changes no
 *   residency of layer l between this call and the layer's admit, every staged record moe_experts
 *   reads through the deferral is a miss, since admit never evicts a routed expert. This Op reads
 *   the tables and writes neither, so admit, commit and the replacement state evolve exactly as
 *   without staging. stage_ptr, source and the staging bytes stay unchanged until those consumers
 *   complete.
 *
 * Logical shapes: predicted I32 [k,T], 1 <= T <= 8192 (kMoeStageMaxTokens), contiguous;
 * 1 <= candidates <= k; expert_ptr and host_ptr I64 [E,L] as for
 * moe_expert_cache_admit, 0 <= layer < L; stage_ptr and source contiguous I64 [E], 8-byte
 * aligned; staging.data 256-byte aligned with budget_bytes <= staging.bytes, or null with
 * staging.bytes == budget_bytes == 0 (nothing is placed); eligible, when not null, contiguous I32
 * [E/32] holding layer l's U32 bitset as for moe_expert_cache_admit. Every tensor and the staging
 * span are pairwise disjoint; the tables, predicted and eligible are read only.
 *
 * Grid: one CTA of E threads. Integer shared-memory atomics accumulate the scores (exact and
 * independent of order); thread e then ranks its candidate by counting the candidates ahead of it,
 * one thread walks the ranked candidates while a record still fits, and thread e writes entry e of
 * both outputs. Deterministic; no workspace; asynchronous on stream and graph-capturable for fixed
 * views, layer, candidates, staging and budget. Invalid arguments throw std::invalid_argument.
 */
void moe_expert_cache_stage(const Tensor& predicted, std::int32_t candidates,
                            const Tensor& expert_ptr, const Tensor& host_ptr, std::int32_t layer,
                            DeviceSpan staging, std::size_t budget_bytes, Tensor& stage_ptr,
                            Tensor& source, cudaStream_t stream, const Tensor* eligible = nullptr);

/**
 * Op: moe_expert_cache_defer
 *
 * The deferral slots of a staged layer's moe_experts (MoeExpertsDeferral::slots): for every e in
 * [0,E), deferred[e] = fill_ptr[e,layer] when it is nonzero (an admitted miss, read from the slot
 * its fill writes), else stage_ptr[e] (a staged record, or 0 for an expert read through the expert
 * table). moe_experts with expert_ptr's column layer as its table then reads every routed expert
 * from bytes equal to its host record: hits from their slots, admitted misses from their slots,
 * staged misses from the staging span, and the rest from their mapped host records, so its output
 * equals the unstaged call's bit for bit (the deferral contract). The deferral's ready event
 * follows both the admitted fill and the staging fill.
 *
 * Shapes: fill_ptr I64 [E,L] as for moe_expert_cache_admit, 0 <= layer < L, its column final
 * (after the layer's admit); stage_ptr from moe_expert_cache_stage of the same layer, which
 * completes before this call (stream order or an event); stage_ptr and deferred stay unchanged
 * until the layer's moe_experts completes; deferred contiguous I64 [E]; the three pairwise
 * disjoint and 8-byte aligned. One CTA of E threads, thread e writing entry e. Exact; no
 * workspace; asynchronous and graph-capturable for fixed views and layer; invalid arguments throw
 * std::invalid_argument.
 */
void moe_expert_cache_defer(const Tensor& fill_ptr, std::int32_t layer, const Tensor& stage_ptr,
                            Tensor& deferred, cudaStream_t stream);

/**
 * Op: moe_expert_cache_commit
 *
 * For every e in [0,E) with fill_ptr[e,layer] != 0: expert_ptr[e,layer] = fill_ptr[e,layer] |
 * (expert_ptr[e,layer] & 1) (the record's codec, carried by its host address until now) and
 * fill_ptr[e,layer] = 0. Nothing else changes. expert_ptr and fill_ptr are disjoint I64 [E,L]
 * as for moe_expert_cache_admit, 0 <= layer < L. Runs after the moe_expert_cache_fill that wrote
 * the slots completes (same stream, or ordered after it by an event), and after every read of
 * the fill column (a moe_experts deferral or moe_expert_cache_defer). No workspace; asynchronous
 * and graph-capturable; invalid arguments throw std::invalid_argument.
 */
void moe_expert_cache_commit(Tensor& expert_ptr, Tensor& fill_ptr, std::int32_t layer,
                             cudaStream_t stream);

} // namespace ninfer::ops
