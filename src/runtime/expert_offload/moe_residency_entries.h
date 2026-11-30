#pragma once

// The MoE record family's (Qwen3.8-Flash-Next) device encoding of the durable residency
// (docs/maintainer/qwen3.8-flash-next-adaptive-residency.md §17.2-§17.3): the record classes are
// the codec tags, a record's durable location implies its expert_table and host_table entries and
// its local, admission and mirror-domain bits, and a committed move becomes one
// ops::moe_expert_residency_commit entry. Pure host functions over an ExpertDirectory whose
// classes are MoE codecs; ExpertResidency owns the tables they describe.

#include "runtime/expert_offload/expert_directory.h"

#include "ninfer/ops/moe_expert_cache.h"
#include "ninfer/ops/moe_expert_record.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::runtime::expert_offload {

// The MoE classes: one per codec tag (NVFP4 0, F3 1), with their record bytes.
inline constexpr std::size_t kMoeExpertClasses = ops::kMoeCacheCodecTags;
inline constexpr std::array<std::size_t, kMoeExpertClasses> kMoeClassBytes{
    static_cast<std::size_t>(ops::kMoeNvfp4RecordBytes),
    static_cast<std::size_t>(ops::kMoeF3RecordBytes)};

[[nodiscard]] constexpr ExpertRecordClass moe_record_class(ops::MoeExpertCodec codec) noexcept {
    return static_cast<ExpertRecordClass>(codec);
}

[[nodiscard]] constexpr ops::MoeExpertCodec moe_codec(ExpertRecordClass record_class) noexcept {
    return static_cast<ops::MoeExpertCodec>(record_class);
}

// Empty RAM slots per codec that adaptive residency adds to the host pool (one pinned chunk):
// each exchange in flight holds at most two, and freed slots wait for their fences.
inline constexpr std::int32_t kMoeRamSlackSlots = 8;
// Bytes of that chunk: kMoeRamSlackSlots records of each codec, F3 slots first.
inline constexpr std::size_t kMoeRamSlackBytes =
    static_cast<std::size_t>(kMoeRamSlackSlots) *
    static_cast<std::size_t>(ops::kMoeF3RecordBytes + ops::kMoeNvfp4RecordBytes);

// One ops::moe_expert_residency_commit entry (MoeResidencyEntryWord order).
using ExpertCommitEntry = std::array<std::int64_t, ops::kMoeResidencyEntryWords>;

// The table entries a durable location implies (ExpertResidency's expert_table and host_table):
// P slot | codec and codec only in P, RAM address | codec in both in RAM, codec only in both in H.
// A flex copy may override the expert entry on the device; the directory does not track flex
// copies.
[[nodiscard]] std::uint64_t moe_expert_entry(ExpertRecordClass record_class,
                                             ExpertLocation location, std::uint64_t address);
[[nodiscard]] std::uint64_t moe_host_entry(ExpertRecordClass record_class, ExpertLocation location,
                                           std::uint64_t address);
// moe_expert_entry and moe_host_entry of the record's durable slot.
[[nodiscard]] std::uint64_t moe_durable_expert_entry(const ExpertDirectory& directory,
                                                     std::int32_t code);
[[nodiscard]] std::uint64_t moe_durable_host_entry(const ExpertDirectory& directory,
                                                   std::int32_t code);

// The residency bits (kMoeResidencyLocal, Eligible, Mirror) of a record of `record_class` at
// `location`: the 5090 computes P and RAM records, its cache admits F3 records in RAM, and the
// mirror domain is the F3 records in H.
[[nodiscard]] std::int64_t moe_residency_bits(ExpertRecordClass record_class,
                                              ExpertLocation location);
[[nodiscard]] bool moe_mirror_record(const ExpertDirectory& directory, std::int32_t code);

// Device bitsets U32 [L,16] (bit e % 32 of word e / 32 of row l) of the records the 5090 computes
// (P union RAM), of those its cache may admit (F3 in RAM) and of the mirror domain (F3 in H). Each
// span holds records / 32 words; std::invalid_argument otherwise.
void moe_write_bitsets(const ExpertDirectory& directory, std::span<std::uint32_t> local,
                       std::span<std::uint32_t> eligible, std::span<std::uint32_t> mirror);

// The commit Op's entry of one committed move: the pre-state it checks and the post-state it
// writes.
[[nodiscard]] ExpertCommitEntry moe_commit_entry(const ExpertCommit& commit);

} // namespace ninfer::runtime::expert_offload
