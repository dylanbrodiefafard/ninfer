// ninfer::ops - moe_expert_cache wrapper: implements the public api, validates parameters, and
// dispatches to the launcher. Host-compiled; never includes the kernel header.
#include "ninfer/ops/moe_expert_cache.h"

#include "core/device.h"
#include "core/dtype.h"
#include "ninfer/ops/moe_helper_contract.h"
#include "ops/launcher/moe_expert_cache.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops {
namespace {

bool contiguous_2d(const Tensor& t, DType dtype, std::size_t alignment) {
    return t.dtype == dtype && t.ne[0] >= 1 && t.ne[1] >= 1 && t.ne[2] == 1 && t.ne[3] == 1 &&
           t.is_contiguous() && t.data != nullptr &&
           (reinterpret_cast<std::uintptr_t>(t.data) % alignment) == 0;
}

struct ByteRange {
    std::uintptr_t begin = 0;
    std::size_t bytes    = 0;
};

ByteRange range_of(const Tensor& t) {
    return {reinterpret_cast<std::uintptr_t>(t.data), t.bytes()};
}

// Throws unless every range lies within the address space and no two ranges overlap.
void require_disjoint(const std::vector<ByteRange>& ranges, const char* message) {
    for (const ByteRange& range : ranges) {
        if (range.bytes > std::numeric_limits<std::uintptr_t>::max() - range.begin) {
            throw std::invalid_argument(message);
        }
    }
    for (std::size_t a = 0; a < ranges.size(); ++a) {
        for (std::size_t b = a + 1; b < ranges.size(); ++b) {
            if (ranges[a].begin < ranges[b].begin + ranges[b].bytes &&
                ranges[b].begin < ranges[a].begin + ranges[a].bytes) {
                throw std::invalid_argument(message);
            }
        }
    }
}

static_assert(kMoeExpertMaskWords * 32 == kFlashNextMoe.experts);

// The registered geometry whose expert count is `experts` (a table's row count), or null.
const MoeGeometry* geometry_of_experts(std::int32_t experts) {
    if (experts == kFlashNextMoe.experts) { return &kFlashNextMoe; }
    if (experts == kQwen4Moe.experts) { return &kQwen4Moe; }
    return nullptr;
}

// Words of a per-layer expert bitset at a geometry: E / 32.
std::int32_t mask_words(const MoeGeometry& geometry) { return geometry.experts / 32; }

// The expert-helper machinery (refill, residency commit, mirrors) exists only at Flash-Next.
void require_flash_next(const MoeGeometry& geometry, const std::string& op, const char* what) {
    if (geometry != kFlashNextMoe) {
        throw std::invalid_argument(op + ": " + what + " exist only at the Flash-Next geometry");
    }
}

// Validates an optional eligibility bitset (contiguous I32 [E/32], 4-byte aligned), appends its
// range for the disjointness check, and returns its words, or null when absent.
const std::uint32_t* validate_eligible(const Tensor* eligible, const MoeGeometry& geometry,
                                       const char* op, std::vector<ByteRange>& ranges) {
    if (eligible == nullptr) { return nullptr; }
    if (!contiguous_2d(*eligible, DType::I32, sizeof(std::int32_t)) ||
        eligible->ne[0] != mask_words(geometry) || eligible->ne[1] != 1) {
        throw std::invalid_argument(std::string(op) + ": eligible must be contiguous I32 [E/32]");
    }
    ranges.push_back(range_of(*eligible));
    return static_cast<const std::uint32_t*>(eligible->data);
}

// Validates a mirror state (MoeMirrorState, Flash-Next only, so its callers have checked the
// geometry): the domain contiguous I32 [16,L] and the activity contiguous I32 [3], both 4-byte
// aligned. Appends both ranges for the disjointness check.
detail::MoeMirrorStateArgs validate_mirror_state(const MoeMirrorState& state, std::int32_t layers,
                                                 const std::string& op,
                                                 std::vector<ByteRange>& ranges) {
    const Tensor& domain   = state.domain;
    const Tensor& activity = state.activity;
    if (!contiguous_2d(domain, DType::I32, sizeof(std::int32_t)) ||
        domain.ne[0] != kMoeExpertMaskWords || domain.ne[1] != layers) {
        throw std::invalid_argument(op + ": the mirror domain must be contiguous I32 [16,L]");
    }
    if (!contiguous_2d(activity, DType::I32, sizeof(std::int32_t)) ||
        activity.ne[0] != kMoeMirrorActivityEntries || activity.ne[1] != 1) {
        throw std::invalid_argument(op + ": the mirror activity must be contiguous I32 [3]");
    }
    ranges.push_back(range_of(domain));
    ranges.push_back(range_of(activity));
    return {.domain   = static_cast<const std::uint32_t*>(domain.data),
            .activity = static_cast<std::int32_t*>(activity.data)};
}

bool table_of(const Tensor& t, DType dtype, const MoeGeometry& geometry, std::int32_t layers) {
    return contiguous_2d(t, dtype, dtype_size(dtype)) && t.ne[0] == geometry.experts &&
           t.ne[1] == layers;
}

bool table(const Tensor& t, const MoeGeometry& geometry, std::int32_t layers) {
    return table_of(t, DType::I64, geometry, layers);
}

// A validated table's registered geometry (selected by its row count E; never null) and layer
// count L.
struct TableShape {
    const MoeGeometry* geometry;
    std::int32_t layers;
};

// Validates an I64 [E,L] table at a registered E and 0 <= layer < L.
TableShape validate_table(const Tensor& table_view, std::int32_t layer, const std::string& op,
                          const std::string& name) {
    const MoeGeometry* geometry = geometry_of_experts(table_view.ne[0]);
    const std::int32_t layers   = table_view.ne[1];
    if (geometry == nullptr || !table(table_view, *geometry, layers)) {
        throw std::invalid_argument(op + ": " + name +
                                    " must be contiguous I64 [E,L], E = 512 (Flash-Next) or 256 "
                                    "(Qwen4)");
    }
    if (layers > std::numeric_limits<std::int32_t>::max() / geometry->experts) {
        throw std::invalid_argument(op + ": E L must fit int32");
    }
    if (layer < 0 || layer >= layers) {
        throw std::invalid_argument(op + ": layer must lie in [0,L)");
    }
    return {geometry, layers};
}

// Validates two tables of equal E and L (named `first` and `second`) and the layer index.
TableShape validate_tables(const Tensor& first_table, const Tensor& second_table,
                           std::int32_t layer, const std::string& op, const char* first,
                           const char* second) {
    const TableShape shape = validate_table(first_table, layer, op, first);
    if (!table(second_table, *shape.geometry, shape.layers)) {
        throw std::invalid_argument(op + ": " + first + " and " + second +
                                    " must be contiguous I64 [E,L] of equal E and L");
    }
    return shape;
}

// Validates a contiguous I64 [E] column.
void validate_column(const Tensor& column, const MoeGeometry& geometry, const std::string& op,
                     const char* name) {
    if (!contiguous_2d(column, DType::I64, sizeof(std::uint64_t)) ||
        column.ne[0] != geometry.experts || column.ne[1] != 1) {
        throw std::invalid_argument(op + ": " + name + " must be contiguous I64 [E]");
    }
}

// Validates a pool's geometry and metadata views (MoeExpertSlotPool); the flex addresses are
// device values and stay the caller's precondition.
detail::MoeExpertSlotPoolArgs validate_pool(const MoeExpertSlotPool& pool, const std::string& op) {
    const bool no_fixed = pool.slots.data == nullptr && pool.slots.bytes == 0;
    const bool no_flex  = pool.flex_address.data == nullptr;
    if (no_fixed && no_flex) {
        if (pool.owner.data != nullptr || pool.referenced.data != nullptr ||
            pool.clock_first != 0) {
            throw std::invalid_argument(
                op + ": a pool without slots has null owner and referenced and clock_first 0");
        }
        return {};
    }
    if (pool.record_bytes == 0 || pool.record_bytes % kMoeRecordAlignment != 0) {
        throw std::invalid_argument(op + ": pool record_bytes must be a nonzero multiple of 256");
    }
    if (!no_fixed &&
        (pool.slots.data == nullptr ||
         reinterpret_cast<std::uintptr_t>(pool.slots.data) % kMoeRecordAlignment != 0 ||
         pool.slots.bytes == 0 || pool.slots.bytes % pool.record_bytes != 0)) {
        throw std::invalid_argument(op + ": pool slots must be a 256-byte aligned whole number of "
                                         "records, or null and empty");
    }
    const std::size_t fixed = pool.slots.bytes / pool.record_bytes;
    std::size_t flex        = 0;
    if (!no_flex) {
        const Tensor& table = pool.flex_address;
        if (table.dtype != DType::I64 || table.ne[0] < 1 || table.ne[1] != 1 || table.ne[2] != 1 ||
            table.ne[3] != 1 || !table.is_contiguous() ||
            (reinterpret_cast<std::uintptr_t>(table.data) % sizeof(std::uint64_t)) != 0) {
            throw std::invalid_argument(op + ": pool flex_address must be contiguous I64 [X]");
        }
        flex = static_cast<std::size_t>(table.ne[0]);
    }
    if (fixed + flex > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument(op + ": pool slot count must fit int32");
    }
    const auto slots     = static_cast<std::int32_t>(fixed + flex);
    const auto vector_of = [slots](const Tensor& t, DType dtype) {
        return t.dtype == dtype && t.ne[0] == slots && t.ne[1] == 1 && t.ne[2] == 1 &&
               t.ne[3] == 1 && t.is_contiguous() && t.data != nullptr &&
               (reinterpret_cast<std::uintptr_t>(t.data) % dtype_size(dtype)) == 0;
    };
    if (!vector_of(pool.owner, DType::I32) || !vector_of(pool.referenced, DType::U8)) {
        throw std::invalid_argument(op +
                                    ": pool owner and referenced must be contiguous I32 [N] and "
                                    "U8 [N], N = slots.bytes / record_bytes + X");
    }
    if (pool.clock_first < 0 || pool.clock_first > slots) {
        throw std::invalid_argument(op + ": pool clock_first must lie in [0, N]");
    }
    return {reinterpret_cast<std::uint64_t>(pool.slots.data),
            pool.record_bytes,
            static_cast<const std::uint64_t*>(pool.flex_address.data),
            static_cast<std::int32_t*>(pool.owner.data),
            static_cast<std::uint8_t*>(pool.referenced.data),
            static_cast<std::int32_t>(fixed),
            slots,
            pool.clock_first};
}

// The pool's metadata ranges for the disjointness check: owner, referenced, flex_address and the
// fixed slot bytes, those that exist.
void append_pool_ranges(const MoeExpertSlotPool& pool, std::vector<ByteRange>& ranges) {
    if (pool.owner.data == nullptr) { return; }
    if (pool.slots.data != nullptr) {
        ranges.push_back({reinterpret_cast<std::uintptr_t>(pool.slots.data), pool.slots.bytes});
    }
    if (pool.flex_address.data != nullptr) { ranges.push_back(range_of(pool.flex_address)); }
    ranges.push_back(range_of(pool.owner));
    ranges.push_back(range_of(pool.referenced));
}

std::int32_t* validate_slot_index(const MoeExpertCache& cache, const MoeGeometry& geometry,
                                  std::int32_t layers, const std::string& op) {
    if (!table_of(cache.slot_index, DType::I32, geometry, layers)) {
        throw std::invalid_argument(op + ": slot_index must be contiguous I32 [E,L]");
    }
    return static_cast<std::int32_t*>(cache.slot_index.data);
}

// The replacement policy of an admit over L layers, after validating the cache's reference limit
// and frequency state.
detail::MoeAdmitPolicyArgs validate_policy(const MoeExpertCache& cache, const MoeGeometry& geometry,
                                           std::int32_t layers, MoeCacheAdmission admission) {
    if (cache.reference_limit < 1 || cache.reference_limit > kMoeCacheMaxReferenceLimit) {
        throw std::invalid_argument("moe_expert_cache_admit: reference_limit must lie in [1, " +
                                    std::to_string(kMoeCacheMaxReferenceLimit) + "]");
    }
    detail::MoeAdmitPolicyArgs policy;
    policy.reference_limit         = cache.reference_limit;
    const MoeExpertFrequency& freq = cache.frequency;
    if (freq.counts.data != nullptr) {
        if (!table_of(freq.counts, DType::I32, geometry, layers) ||
            !contiguous_2d(freq.lookups, DType::I32, sizeof(std::int32_t)) ||
            freq.lookups.ne[0] != 1 || freq.lookups.ne[1] != 1 || freq.halving_lookups < 1 ||
            freq.halving_lookups > kMoeCacheMaxHalvingLookups) {
            throw std::invalid_argument(
                "moe_expert_cache_admit: frequency counts must be contiguous I32 [E,L], "
                "lookups I32 [1] and halving_lookups in [1, 2^31 - 513]");
        }
        policy.counts          = static_cast<std::int32_t*>(freq.counts.data);
        policy.lookups         = static_cast<std::int32_t*>(freq.lookups.data);
        policy.halving_lookups = freq.halving_lookups;
        policy.layers          = layers;
    }
    policy.filter = admission == MoeCacheAdmission::FrequencyFilter;
    if (policy.filter && policy.counts == nullptr) {
        throw std::invalid_argument("moe_expert_cache_admit: the frequency filter needs the "
                                    "cache's frequency state");
    }
    return policy;
}

// Shared checked refill views (Flash-Next only). Selection reads the live frequency table, and both
// phases mutate only the F3 pool and the explicitly named reservation/table state.
detail::MoeExpertSlotPoolArgs validate_refill(const Tensor& host, const MoeExpertCache& cache,
                                              const Tensor& state, std::vector<ByteRange>& ranges) {
    const TableShape shape = validate_table(host, 0, "moe_expert_cache_refill", "host_ptr");
    require_flash_next(*shape.geometry, "moe_expert_cache_refill", "refills");
    (void)validate_slot_index(cache, *shape.geometry, shape.layers, "moe_expert_cache_refill");
    if (!contiguous_2d(state, DType::I32, sizeof(std::int32_t)) || state.ne[0] != 2 ||
        state.ne[1] != 1) {
        throw std::invalid_argument("moe_expert_cache_refill: state must be contiguous I32 [2]");
    }
    ranges = {range_of(host), range_of(cache.slot_index), range_of(state)};
    for (const auto& pool : cache.pools) { append_pool_ranges(pool, ranges); }
    return validate_pool(cache.pools[static_cast<int>(MoeExpertCodec::F3G32)],
                         "moe_expert_cache_refill");
}

} // namespace

void moe_expert_cache_refill_select(Tensor& expert_ptr, const Tensor& host_ptr,
                                    const MoeExpertCache& cache, Tensor& state, Tensor& source,
                                    Tensor& destination, cudaStream_t stream,
                                    const Tensor* eligible, const MoeRefillMirrors* mirrors) {
    std::vector<ByteRange> ranges;
    const auto pool   = validate_refill(host_ptr, cache, state, ranges);
    const auto layers = host_ptr.ne[1];
    (void)validate_tables(expert_ptr, host_ptr, 0, "moe_expert_cache_refill", "expert_ptr",
                          "host_ptr");
    ranges.push_back(range_of(expert_ptr));
    const auto policy =
        validate_policy(cache, kFlashNextMoe, layers, MoeCacheAdmission::FrequencyFilter);
    validate_column(source, kFlashNextMoe, "moe_expert_cache_refill", "source");
    validate_column(destination, kFlashNextMoe, "moe_expert_cache_refill", "destination");
    ranges.push_back(range_of(source));
    ranges.push_back(range_of(destination));
    ranges.push_back(range_of(cache.frequency.counts));
    ranges.push_back(range_of(cache.frequency.lookups));
    const std::uint32_t* mask = nullptr;
    if (eligible != nullptr) {
        if (!contiguous_2d(*eligible, DType::I32, sizeof(std::int32_t)) ||
            eligible->ne[0] != kMoeExpertMaskWords || eligible->ne[1] != layers) {
            throw std::invalid_argument("moe_expert_cache_refill: eligible must be I32 [16,L]");
        }
        ranges.push_back(range_of(*eligible));
        mask = static_cast<const std::uint32_t*>(eligible->data);
    }
    detail::MoeMirrorStateArgs mirror_state;
    std::int32_t mirror_min_count = 1;
    if (mirrors != nullptr) {
        if (eligible == nullptr || mirrors->min_count < 1 || mirrors->primary_weight < 1 ||
            mirrors->primary_weight > kMoeCacheMaxPrimaryWeight) {
            throw std::invalid_argument(
                "moe_expert_cache_refill: mirrors need eligible, a min_count >= 1 and a "
                "primary_weight in [1, 1024]");
        }
        mirror_state =
            validate_mirror_state(mirrors->state, layers, "moe_expert_cache_refill", ranges);
        mirror_min_count = mirrors->min_count;
    }
    require_disjoint(ranges, "moe_expert_cache_refill: operands overlap");
    detail::moe_expert_cache_refill_select_launch(
        static_cast<std::uint64_t*>(expert_ptr.data),
        static_cast<const std::uint64_t*>(host_ptr.data),
        static_cast<std::int32_t*>(cache.slot_index.data), policy.counts, kMoeExperts * layers,
        pool, static_cast<std::int32_t*>(state.data), static_cast<std::uint64_t*>(source.data),
        static_cast<std::uint64_t*>(destination.data), mask, mirror_state, mirror_min_count,
        mirrors != nullptr ? mirrors->primary_weight : 1, stream);
}

void moe_expert_cache_refill_publish(Tensor& expert_ptr, const Tensor& host_ptr,
                                     const MoeExpertCache& cache, Tensor& state,
                                     const Tensor& source, cudaStream_t stream,
                                     const MoeMirrorState* mirrors) {
    std::vector<ByteRange> ranges;
    const auto pool           = validate_refill(host_ptr, cache, state, ranges);
    const std::int32_t layers = validate_tables(expert_ptr, host_ptr, 0, "moe_expert_cache_refill",
                                                "expert_ptr", "host_ptr")
                                    .layers;
    validate_column(source, kFlashNextMoe, "moe_expert_cache_refill", "source");
    ranges.push_back(range_of(expert_ptr));
    ranges.push_back(range_of(source));
    detail::MoeMirrorStateArgs mirror_state;
    if (mirrors != nullptr) {
        mirror_state = validate_mirror_state(*mirrors, layers, "moe_expert_cache_refill", ranges);
    }
    require_disjoint(ranges, "moe_expert_cache_refill: operands overlap");
    detail::moe_expert_cache_refill_publish_launch(
        static_cast<std::uint64_t*>(expert_ptr.data),
        static_cast<const std::uint64_t*>(host_ptr.data),
        static_cast<std::int32_t*>(cache.slot_index.data), pool,
        static_cast<std::int32_t*>(state.data), static_cast<const std::uint64_t*>(source.data),
        mirror_state, stream);
}

void moe_expert_cache_refill_release_mirror(const MoeExpertCache& cache, Tensor& state,
                                            const Tensor& source, const MoeMirrorState& mirrors,
                                            cudaStream_t stream) {
    const std::string op = "moe_expert_cache_refill_release_mirror";
    // The slot index fixes L for the mirror domain; the Op reads no table.
    const std::int32_t layers = cache.slot_index.ne[1];
    if (layers < 1) { throw std::invalid_argument(op + ": slot_index must be I32 [512,L]"); }
    (void)validate_slot_index(cache, kFlashNextMoe, layers, op);
    if (!contiguous_2d(state, DType::I32, sizeof(std::int32_t)) || state.ne[0] != 2 ||
        state.ne[1] != 1) {
        throw std::invalid_argument(op + ": state must be contiguous I32 [2]");
    }
    validate_column(source, kFlashNextMoe, op, "source");
    std::vector<ByteRange> ranges{range_of(state), range_of(source)};
    for (const auto& pool : cache.pools) { append_pool_ranges(pool, ranges); }
    const auto pool = validate_pool(cache.pools[static_cast<int>(MoeExpertCodec::F3G32)], op);
    const auto mirror_state = validate_mirror_state(mirrors, layers, op, ranges);
    require_disjoint(ranges, "moe_expert_cache_refill_release_mirror: operands overlap");
    detail::moe_expert_cache_refill_release_mirror_launch(
        pool, static_cast<std::int32_t*>(state.data),
        static_cast<const std::uint64_t*>(source.data), mirror_state, stream);
}

void moe_expert_cache_admit(const Tensor& ids, Tensor& expert_ptr, const Tensor& host_ptr,
                            Tensor& fill_ptr, const MoeExpertCache& cache, std::int32_t layer,
                            MoeCacheAdmission admission, cudaStream_t stream, Tensor* counters,
                            const Tensor* eligible, Tensor* route_counts,
                            const MoeCacheMirrors* mirrors) {
    const TableShape shape = validate_tables(expert_ptr, fill_ptr, layer, "moe_expert_cache_admit",
                                             "expert_ptr", "fill_ptr");
    const MoeGeometry& geometry = *shape.geometry;
    const std::int32_t layers   = shape.layers;
    if (!contiguous_2d(ids, DType::I32, sizeof(std::int32_t)) || ids.ne[0] != geometry.top_k) {
        throw std::invalid_argument("moe_expert_cache_admit: ids must be contiguous I32 [k,T]");
    }
    const std::int64_t id_count = ids.numel();
    if (id_count > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument("moe_expert_cache_admit: k * T must fit int32");
    }
    if (!table(host_ptr, geometry, layers)) {
        throw std::invalid_argument(
            "moe_expert_cache_admit: host_ptr must be contiguous I64 [E,L]");
    }
    const detail::MoeExpertSlotPoolArgs pool0 =
        validate_pool(cache.pools[0], "moe_expert_cache_admit");
    const detail::MoeExpertSlotPoolArgs pool1 =
        validate_pool(cache.pools[1], "moe_expert_cache_admit");
    const Tensor& hands = cache.clock_hands;
    if (hands.dtype != DType::I32 || hands.ne[0] != kMoeCacheCodecTags || hands.ne[1] != 1 ||
        hands.ne[2] != 1 || hands.ne[3] != 1 || !hands.is_contiguous() || hands.data == nullptr ||
        (reinterpret_cast<std::uintptr_t>(hands.data) % sizeof(std::int32_t)) != 0) {
        throw std::invalid_argument("moe_expert_cache_admit: clock_hands must be I32 [2]");
    }

    const detail::MoeAdmitPolicyArgs policy = validate_policy(cache, geometry, layers, admission);
    std::int32_t* const slot_index =
        validate_slot_index(cache, geometry, layers, "moe_expert_cache_admit");

    std::vector<ByteRange> ranges{range_of(ids),      range_of(expert_ptr),
                                  range_of(host_ptr), range_of(fill_ptr),
                                  range_of(hands),    range_of(cache.slot_index)};
    if (policy.counts != nullptr) {
        ranges.push_back(range_of(cache.frequency.counts));
        ranges.push_back(range_of(cache.frequency.lookups));
    }
    if (counters != nullptr) {
        if (!contiguous_2d(*counters, DType::I64, sizeof(std::int64_t)) ||
            counters->ne[0] != kMoeCacheCounterKinds || counters->ne[1] != kMoeCacheCodecTags) {
            throw std::invalid_argument("moe_expert_cache_admit: counters must be I64 [2,2]");
        }
        ranges.push_back(range_of(*counters));
    }
    const std::uint32_t* const eligible_bits =
        validate_eligible(eligible, geometry, "moe_expert_cache_admit", ranges);
    if (route_counts != nullptr) {
        if (!table(*route_counts, geometry, layers)) {
            throw std::invalid_argument(
                "moe_expert_cache_admit: route_counts must be contiguous I64 [E,L]");
        }
        ranges.push_back(range_of(*route_counts));
    }
    detail::MoeAdmitMirrorArgs mirror_args;
    if (mirrors != nullptr) {
        constexpr const char* kOp = "moe_expert_cache_admit";
        require_flash_next(geometry, kOp, "mirrors");
        const bool counted = mirrors->lookups == MoeMirrorLookups::Counted;
        if (eligible == nullptr || (mirrors->counters.data != nullptr && !counted)) {
            throw std::invalid_argument(std::string(kOp) +
                                        ": mirrors need eligible, and mirror counters need "
                                        "counted lookups");
        }
        if (policy.counts == nullptr || mirrors->primary_weight < 1 ||
            mirrors->primary_weight > kMoeCacheMaxPrimaryWeight) {
            throw std::invalid_argument(std::string(kOp) +
                                        ": mirrors need the frequency state and a "
                                        "primary_weight in [1, 1024]");
        }
        mirror_args.state          = validate_mirror_state(mirrors->state, layers, kOp, ranges);
        mirror_args.counted        = counted;
        mirror_args.primary_weight = mirrors->primary_weight;
        if (mirrors->counters.data != nullptr) {
            const Tensor& sums = mirrors->counters;
            if (!contiguous_2d(sums, DType::I64, sizeof(std::int64_t)) || sums.ne[0] != 2 ||
                sums.ne[1] != 1) {
                throw std::invalid_argument(std::string(kOp) +
                                            ": mirror counters must be contiguous I64 [2]");
            }
            ranges.push_back(range_of(sums));
            mirror_args.counters = static_cast<std::uint64_t*>(sums.data);
        }
    }
    for (const MoeExpertSlotPool& pool : cache.pools) { append_pool_ranges(pool, ranges); }
    require_disjoint(
        ranges, "moe_expert_cache_admit: tables, slots, pool metadata, counters, route counts, the "
                "eligibility bitset and the mirror state must be disjoint");

    detail::moe_expert_cache_admit_launch(
        geometry, static_cast<const std::int32_t*>(ids.data), static_cast<std::int32_t>(id_count),
        static_cast<std::uint64_t*>(expert_ptr.data),
        static_cast<const std::uint64_t*>(host_ptr.data),
        static_cast<std::uint64_t*>(fill_ptr.data), slot_index, pool0, pool1,
        static_cast<std::int32_t*>(hands.data), layer, policy,
        counters == nullptr ? nullptr : static_cast<std::uint64_t*>(counters->data), eligible_bits,
        route_counts == nullptr ? nullptr : static_cast<std::uint64_t*>(route_counts->data),
        mirror_args, stream);
}

namespace {

// Borrows (with the tables and, when given, the mirror state) or returns (expert_ptr, host_ptr
// and mirrors null) a run of one region.
void lend(Tensor* expert_ptr, const Tensor* host_ptr, const MoeMirrorState* mirrors,
          const MoeExpertCache& cache, MoeExpertCodec codec, MoeCacheSlotRegion region,
          std::int32_t first, std::int32_t count, detail::MoeCacheLend lend_kind,
          cudaStream_t stream) {
    const bool borrow = lend_kind == detail::MoeCacheLend::Borrow;
    const std::string op(borrow ? "moe_expert_cache_borrow" : "moe_expert_cache_return");
    const MoeExpertSlotPool& view            = cache.pools[static_cast<std::size_t>(codec)];
    const detail::MoeExpertSlotPoolArgs pool = validate_pool(view, op);
    const bool fixed                         = region == MoeCacheSlotRegion::Fixed;
    const std::int32_t region_first          = fixed ? 0 : pool.fixed_count;
    const std::int32_t region_slots = fixed ? pool.fixed_count : pool.count - pool.fixed_count;
    if (count < 1 || first < 0 || first > region_slots - count) {
        throw std::invalid_argument(op + ": the slot range must be nonempty and lie in the " +
                                    (fixed ? "fixed" : "flex") + " slots of the pool");
    }
    std::vector<ByteRange> ranges{range_of(view.owner), range_of(view.referenced)};
    std::int32_t* slot_index = nullptr;
    detail::MoeMirrorStateArgs mirror_state;
    if (borrow) {
        const MoeGeometry* geometry = geometry_of_experts(expert_ptr->ne[0]);
        const std::int32_t layers   = expert_ptr->ne[1];
        if (geometry == nullptr || !table(*expert_ptr, *geometry, layers) ||
            !table(*host_ptr, *geometry, layers)) {
            throw std::invalid_argument(
                op + ": expert_ptr and host_ptr must be contiguous I64 [E,L] of equal E and L, "
                     "E = 512 (Flash-Next) or 256 (Qwen4)");
        }
        slot_index = validate_slot_index(cache, *geometry, layers, op);
        ranges.push_back(range_of(*expert_ptr));
        ranges.push_back(range_of(*host_ptr));
        ranges.push_back(range_of(cache.slot_index));
        if (mirrors != nullptr) {
            require_flash_next(*geometry, op, "mirrors");
            mirror_state = validate_mirror_state(*mirrors, layers, op, ranges);
        }
    }
    require_disjoint(
        ranges, (op + ": tables, pool metadata and the mirror state must be disjoint").c_str());
    detail::moe_expert_cache_lend_launch(
        pool, borrow ? static_cast<std::uint64_t*>(expert_ptr->data) : nullptr,
        borrow ? static_cast<const std::uint64_t*>(host_ptr->data) : nullptr, slot_index,
        mirror_state, region_first + first, count, lend_kind, stream);
}

} // namespace

void moe_expert_cache_borrow(Tensor& expert_ptr, const Tensor& host_ptr,
                             const MoeExpertCache& cache, MoeExpertCodec codec,
                             MoeCacheSlotRegion region, std::int32_t first, std::int32_t count,
                             cudaStream_t stream, const MoeMirrorState* mirrors) {
    lend(&expert_ptr, &host_ptr, mirrors, cache, codec, region, first, count,
         detail::MoeCacheLend::Borrow, stream);
}

void moe_expert_cache_return(const MoeExpertCache& cache, MoeExpertCodec codec,
                             MoeCacheSlotRegion region, std::int32_t first, std::int32_t count,
                             cudaStream_t stream) {
    lend(nullptr, nullptr, nullptr, cache, codec, region, first, count,
         detail::MoeCacheLend::Return, stream);
}

void moe_expert_cache_fill(const Tensor& source_ptr, const Tensor& fill_ptr, std::int32_t layer,
                           cudaStream_t stream, std::optional<std::int32_t> blocks) {
    const TableShape shape = validate_tables(source_ptr, fill_ptr, layer, "moe_expert_cache_fill",
                                             "source_ptr", "fill_ptr");
    require_disjoint({range_of(source_ptr), range_of(fill_ptr)},
                     "moe_expert_cache_fill: source_ptr and fill_ptr must be disjoint");
    constexpr std::int32_t kMaxFillBlocks = 1024;
    if (blocks.has_value() && (*blocks < 1 || *blocks > kMaxFillBlocks)) {
        throw std::invalid_argument("moe_expert_cache_fill: blocks must lie in [1, 1024]");
    }
    std::int32_t grid = 0;
    if (blocks.has_value()) {
        grid = *blocks;
    } else {
        int device_id = 0;
        CUDA_CHECK(cudaGetDevice(&device_id));
        int multiprocessors = 0;
        CUDA_CHECK(
            cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device_id));
        grid = moe_expert_cache_fill_blocks(multiprocessors);
    }
    detail::moe_expert_cache_fill_launch(
        *shape.geometry, static_cast<const std::uint64_t*>(source_ptr.data),
        static_cast<const std::uint64_t*>(fill_ptr.data), layer, grid, stream);
}

void moe_expert_cache_window(const Tensor& expert_ptr, const Tensor& host_ptr, std::int32_t layer,
                             DeviceSpan window, Tensor& window_ptr, cudaStream_t stream) {
    const MoeGeometry& geometry =
        *validate_tables(expert_ptr, host_ptr, layer, "moe_expert_cache_window", "expert_ptr",
                         "host_ptr")
             .geometry;
    validate_column(window_ptr, geometry, "moe_expert_cache_window", "window_ptr");
    const bool empty = window.data == nullptr && window.bytes == 0;
    if (!empty && (window.data == nullptr ||
                   reinterpret_cast<std::uintptr_t>(window.data) % kMoeRecordAlignment != 0)) {
        throw std::invalid_argument(
            "moe_expert_cache_window: the window must be 256-byte aligned, or null and empty");
    }
    std::vector<ByteRange> ranges{range_of(expert_ptr), range_of(host_ptr), range_of(window_ptr)};
    if (!empty) { ranges.push_back({reinterpret_cast<std::uintptr_t>(window.data), window.bytes}); }
    require_disjoint(ranges, "moe_expert_cache_window: tables, window_ptr and window must be "
                             "disjoint");
    const std::size_t column =
        static_cast<std::size_t>(layer) * static_cast<std::size_t>(geometry.experts);
    detail::moe_expert_cache_window_launch(
        geometry, static_cast<const std::uint64_t*>(expert_ptr.data) + column,
        static_cast<const std::uint64_t*>(host_ptr.data) + column,
        reinterpret_cast<std::uint64_t>(window.data), window.bytes,
        static_cast<std::uint64_t*>(window_ptr.data), stream);
}

void moe_expert_cache_stage(const Tensor& predicted, std::int32_t candidates,
                            const Tensor& expert_ptr, const Tensor& host_ptr, std::int32_t layer,
                            DeviceSpan staging, std::size_t budget_bytes, Tensor& stage_ptr,
                            Tensor& source, cudaStream_t stream, const Tensor* eligible) {
    const std::string op("moe_expert_cache_stage");
    const MoeGeometry& geometry =
        *validate_tables(expert_ptr, host_ptr, layer, op, "expert_ptr", "host_ptr").geometry;
    if (!contiguous_2d(predicted, DType::I32, sizeof(std::int32_t)) ||
        predicted.ne[0] != geometry.top_k || predicted.ne[1] > kMoeStageMaxTokens) {
        throw std::invalid_argument(op + ": predicted must be contiguous I32 [k,T], 1 <= T <= " +
                                    std::to_string(kMoeStageMaxTokens));
    }
    if (candidates < 1 || candidates > geometry.top_k) {
        throw std::invalid_argument(op + ": candidates must lie in [1,k]");
    }
    validate_column(stage_ptr, geometry, op, "stage_ptr");
    validate_column(source, geometry, op, "source");
    const bool empty = staging.data == nullptr;
    if (empty ? staging.bytes != 0 || budget_bytes != 0
              : reinterpret_cast<std::uintptr_t>(staging.data) % kMoeRecordAlignment != 0 ||
                    budget_bytes > staging.bytes) {
        throw std::invalid_argument(op + ": the staging span must be 256-byte aligned and hold "
                                         "the budget, or be null with a zero budget");
    }
    std::vector<ByteRange> ranges{range_of(predicted), range_of(expert_ptr), range_of(host_ptr),
                                  range_of(stage_ptr), range_of(source)};
    if (!empty) {
        ranges.push_back({reinterpret_cast<std::uintptr_t>(staging.data), staging.bytes});
    }
    const std::uint32_t* const eligible_bits =
        validate_eligible(eligible, geometry, op.c_str(), ranges);
    require_disjoint(ranges, (op + ": tensors and the staging span must be disjoint").c_str());
    const std::size_t column =
        static_cast<std::size_t>(layer) * static_cast<std::size_t>(geometry.experts);
    detail::moe_expert_cache_stage_launch(
        geometry, static_cast<const std::int32_t*>(predicted.data), predicted.ne[1], candidates,
        static_cast<const std::uint64_t*>(expert_ptr.data) + column,
        static_cast<const std::uint64_t*>(host_ptr.data) + column,
        reinterpret_cast<std::uint64_t>(staging.data), budget_bytes,
        static_cast<std::uint64_t*>(stage_ptr.data), static_cast<std::uint64_t*>(source.data),
        eligible_bits, stream);
}

void moe_expert_cache_defer(const Tensor& fill_ptr, std::int32_t layer, const Tensor& stage_ptr,
                            Tensor& deferred, cudaStream_t stream) {
    const std::string op("moe_expert_cache_defer");
    const MoeGeometry& geometry = *validate_table(fill_ptr, layer, op, "fill_ptr").geometry;
    validate_column(stage_ptr, geometry, op, "stage_ptr");
    validate_column(deferred, geometry, op, "deferred");
    require_disjoint({range_of(fill_ptr), range_of(stage_ptr), range_of(deferred)},
                     (op + ": fill_ptr, stage_ptr and deferred must be disjoint").c_str());
    detail::moe_expert_cache_defer_launch(geometry,
                                          static_cast<const std::uint64_t*>(fill_ptr.data) +
                                              static_cast<std::size_t>(layer) *
                                                  static_cast<std::size_t>(geometry.experts),
                                          static_cast<const std::uint64_t*>(stage_ptr.data),
                                          static_cast<std::uint64_t*>(deferred.data), stream);
}

void moe_expert_cache_commit(Tensor& expert_ptr, Tensor& fill_ptr, std::int32_t layer,
                             cudaStream_t stream) {
    const MoeGeometry& geometry =
        *validate_tables(expert_ptr, fill_ptr, layer, "moe_expert_cache_commit", "expert_ptr",
                         "fill_ptr")
             .geometry;
    require_disjoint({range_of(expert_ptr), range_of(fill_ptr)},
                     "moe_expert_cache_commit: expert_ptr and fill_ptr must be disjoint");
    detail::moe_expert_cache_commit_launch(geometry, static_cast<std::uint64_t*>(expert_ptr.data),
                                           static_cast<std::uint64_t*>(fill_ptr.data), layer,
                                           stream);
}

void moe_expert_residency_commit(Tensor& expert_ptr, Tensor& host_ptr, const MoeExpertCache& cache,
                                 const MoeMirrorState& mirrors, Tensor& local, Tensor& eligible,
                                 const Tensor& entries, Tensor& error, cudaStream_t stream) {
    const std::string op   = "moe_expert_residency_commit";
    const TableShape shape = validate_tables(expert_ptr, host_ptr, 0, op, "expert_ptr", "host_ptr");
    require_flash_next(*shape.geometry, op, "residency commits");
    const std::int32_t layers      = shape.layers;
    std::int32_t* const slot_index = validate_slot_index(cache, kFlashNextMoe, layers, op);
    std::vector<ByteRange> ranges{range_of(expert_ptr), range_of(host_ptr),
                                  range_of(cache.slot_index)};
    detail::MoeExpertSlotPoolArgs pools[kMoeCacheCodecTags];
    for (std::size_t tag = 0; tag < kMoeCacheCodecTags; ++tag) {
        pools[tag] = validate_pool(cache.pools[tag], op);
        append_pool_ranges(cache.pools[tag], ranges);
    }
    const detail::MoeMirrorStateArgs mirror_state =
        validate_mirror_state(mirrors, layers, op, ranges);
    for (const Tensor* bits : {&local, &eligible}) {
        if (!contiguous_2d(*bits, DType::I32, sizeof(std::int32_t)) ||
            bits->ne[0] != kMoeExpertMaskWords || bits->ne[1] != layers) {
            throw std::invalid_argument(op + ": local and eligible must be contiguous I32 [16,L]");
        }
        ranges.push_back(range_of(*bits));
    }
    if (!contiguous_2d(entries, DType::I64, sizeof(std::int64_t)) ||
        entries.ne[0] != kMoeResidencyEntryWords || entries.ne[1] < 1 ||
        entries.ne[1] > kMoeResidencyMaxEntries) {
        throw std::invalid_argument(op + ": entries must be contiguous I64 [8,n], n in [1, 4096]");
    }
    if (!contiguous_2d(error, DType::I32, sizeof(std::int32_t)) || error.ne[0] != 1 ||
        error.ne[1] != 1) {
        throw std::invalid_argument(op + ": error must be contiguous I32 [1]");
    }
    ranges.push_back(range_of(entries));
    ranges.push_back(range_of(error));
    require_disjoint(ranges, "moe_expert_residency_commit: operands overlap");
    detail::moe_expert_residency_commit_launch(
        static_cast<std::uint64_t*>(expert_ptr.data), static_cast<std::uint64_t*>(host_ptr.data),
        slot_index, pools, static_cast<std::uint32_t*>(mirrors.domain.data), mirror_state.activity,
        static_cast<std::uint32_t*>(local.data), static_cast<std::uint32_t*>(eligible.data),
        static_cast<const std::int64_t*>(entries.data), entries.ne[1],
        static_cast<std::int32_t*>(error.data), stream);
}

} // namespace ninfer::ops
