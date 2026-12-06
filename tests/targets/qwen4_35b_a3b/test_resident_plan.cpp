// plan_resident_experts at the Qwen4-35B-A3B geometry: which routed records the resident placement
// leaves in host memory for a measured budget, and when startup must fail instead.

#include "targets/qwen4/impl/runtime/graph_memory.h"
#include "targets/qwen4/impl/runtime/resident_experts.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace fn = ninfer::targets::qwen4_35b_a3b;

namespace {

constexpr std::size_t kRecords = static_cast<std::size_t>(fn::kLayers) * fn::kMoeExperts;
constexpr auto kRecordBytes =
    static_cast<std::size_t>(fn::expert_record_bytes(ninfer::ops::MoeExpertCodec::Nvfp4G16));

bool fail(std::string_view message) {
    std::cerr << message << '\n';
    return false;
}

bool in_tail(const fn::ResidentExpertPlan& plan, std::size_t record) {
    return (plan.tail[record / 32] >> (record % 32) & 1U) != 0;
}

// The planner's whole contract for one budget: the tail is exactly the `tail` coldest records by
// `prior` and every byte adds up.
bool expect_tail(const fn::ResidentExpertPlan& plan, std::span<const std::uint32_t> prior,
                 std::size_t tail) {
    std::size_t count              = 0;
    std::uint32_t hottest_tail     = 0;
    std::uint32_t coldest_resident = std::numeric_limits<std::uint32_t>::max();
    for (std::size_t record = 0; record < kRecords; ++record) {
        if (in_tail(plan, record)) {
            ++count;
            hottest_tail = std::max(hottest_tail, prior[record]);
        } else {
            coldest_resident = std::min(coldest_resident, prior[record]);
        }
    }
    // The prior is a permutation, so no tail record may be as hot as a resident one.
    if (count != 0 && count != kRecords && hottest_tail >= coldest_resident) {
        return fail("the tail holds a record hotter than a resident one");
    }
    if (count != tail || plan.tail_records != static_cast<std::int32_t>(tail) ||
        plan.tail_bytes != tail * kRecordBytes ||
        plan.resident_bytes != (kRecords - tail) * kRecordBytes ||
        (tail == 0) != (plan.tail_mapping_bytes == 0)) {
        return fail("the plan's tail differs from the expected coldest records");
    }
    return true;
}

// The independent closed form of the shortest feasible tail when free memory is `short_bytes`
// below every record plus the headroom: k records cover the shortfall and the mapping of a store
// that packs them, kExpertHostChunkBytes / record bytes per pinned chunk.
std::size_t tail_mapping_bytes(std::size_t records) {
    const std::size_t per_chunk = fn::kExpertHostChunkBytes / kRecordBytes;
    std::size_t bytes           = 0;
    for (std::size_t left = records; left != 0;) {
        const std::size_t chunk = std::min(left, per_chunk);
        bytes += fn::host_registration_device_bytes(chunk * kRecordBytes);
        left -= chunk;
    }
    return bytes;
}

std::size_t minimal_tail(std::size_t short_bytes) {
    std::size_t records = 0;
    while (records * kRecordBytes < short_bytes + tail_mapping_bytes(records)) { ++records; }
    return records;
}

bool rejects(std::span<const ninfer::ops::MoeExpertCodec> codecs,
             std::span<const std::uint32_t> prior, std::size_t free_bytes,
             std::optional<std::size_t> requested_bytes) {
    try {
        static_cast<void>(fn::plan_resident_experts(codecs, prior, free_bytes, requested_bytes));
    } catch (const fn::StartupMemoryError&) { return true; }
    return false;
}

} // namespace

int main() {
    const std::vector<ninfer::ops::MoeExpertCodec> codecs(kRecords,
                                                          ninfer::ops::MoeExpertCodec::Nvfp4G16);
    // A prior unlike record order: record r has count (r * 7919) % kRecords, a permutation, so
    // the coldest prefix is not a run of low indices.
    std::vector<std::uint32_t> prior(kRecords);
    for (std::size_t record = 0; record < kRecords; ++record) {
        prior[record] = static_cast<std::uint32_t>(record * 7919 % kRecords);
    }
    const std::size_t all_bytes = kRecords * kRecordBytes;
    const std::size_t headroom  = fn::kPostCaptureHeadroomBytes;

    // Exactly enough for every record beside the headroom, then shortfalls whose tails fit one
    // pinned chunk, and one that needs three.
    for (const std::size_t short_bytes :
         {std::size_t{0}, std::size_t{1}, std::size_t{4} << 30, std::size_t{10} << 30}) {
        const fn::ResidentExpertPlan plan = fn::plan_resident_experts(
            codecs, prior, all_bytes + headroom - short_bytes, std::nullopt);
        const std::size_t tail = minimal_tail(short_bytes);
        if (plan.tail_mapping_bytes != tail_mapping_bytes(tail) ||
            !expect_tail(plan, prior, tail)) {
            std::cerr << "shortfall " << short_bytes << " bytes\n";
            return 1;
        }
    }
    // A requested budget caps the resident bytes regardless of free memory.
    if (!expect_tail(fn::plan_resident_experts(codecs, prior, all_bytes * 2, 600 * kRecordBytes),
                     prior, kRecords - 600)) {
        return 1;
    }
    // Startup fails when the headroom does not fit, when a request exceeds what is free beside it,
    // and when even a zero record budget leaves no room for the whole tail's mapping.
    if (!rejects(codecs, prior, headroom - 1, std::nullopt) ||
        !rejects(codecs, prior, all_bytes, all_bytes) || !rejects(codecs, prior, headroom, 0)) {
        std::cerr << "an infeasible budget did not fail startup\n";
        return 1;
    }
    std::cout << "resident plan: minimal coldest tails for four shortfalls and a requested cap\n";
    return 0;
}
