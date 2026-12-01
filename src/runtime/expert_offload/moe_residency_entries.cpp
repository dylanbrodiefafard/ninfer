#include "runtime/expert_offload/moe_residency_entries.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::runtime::expert_offload {
namespace {

std::uint64_t tag_of(ExpertRecordClass record_class) {
    if (index_of(record_class) >= kMoeExpertClasses) {
        throw std::invalid_argument("MoE residency: a record class is not a codec tag");
    }
    return static_cast<std::uint64_t>(index_of(record_class));
}

void set_bit(std::span<std::uint32_t> bits, std::size_t entry) {
    bits[entry / 32] |= std::uint32_t{1} << (entry % 32);
}

} // namespace

std::uint64_t moe_expert_entry(ExpertRecordClass record_class, ExpertLocation location,
                               std::uint64_t address) {
    const std::uint64_t tag = tag_of(record_class);
    return location == ExpertLocation::Helper ? tag : address | tag;
}

std::uint64_t moe_host_entry(ExpertRecordClass record_class, ExpertLocation location,
                             std::uint64_t address) {
    const std::uint64_t tag = tag_of(record_class);
    return location == ExpertLocation::Ram ? address | tag : tag;
}

std::uint64_t moe_durable_expert_entry(const ExpertDirectory& directory, std::int32_t code) {
    const ExpertSlotId id = directory.slot_of(code);
    return moe_expert_entry(id.record_class, id.location, directory.slot(id).address);
}

std::uint64_t moe_durable_host_entry(const ExpertDirectory& directory, std::int32_t code) {
    const ExpertSlotId id = directory.slot_of(code);
    return moe_host_entry(id.record_class, id.location, directory.slot(id).address);
}

std::int64_t moe_residency_bits(ExpertRecordClass record_class, ExpertLocation location) {
    const bool f3 = moe_codec(record_class) == ops::MoeExpertCodec::F3G32;
    static_cast<void>(tag_of(record_class));
    switch (location) {
    case ExpertLocation::Primary:
        return ops::kMoeResidencyLocal;
    case ExpertLocation::Ram:
        return ops::kMoeResidencyLocal | (f3 ? ops::kMoeResidencyEligible : 0);
    case ExpertLocation::Helper:
        return f3 ? ops::kMoeResidencyMirror : 0;
    }
    throw std::logic_error("MoE residency: unknown location");
}

bool moe_mirror_record(const ExpertDirectory& directory, std::int32_t code) {
    const ExpertSlotId id = directory.slot_of(code);
    return (moe_residency_bits(id.record_class, id.location) & ops::kMoeResidencyMirror) != 0;
}

void moe_write_bitsets(const ExpertDirectory& directory, std::span<std::uint32_t> local,
                       std::span<std::uint32_t> eligible, std::span<std::uint32_t> mirror) {
    const auto records      = static_cast<std::size_t>(directory.records());
    const std::size_t words = records / 32;
    if (records % 32 != 0 || local.size() != words || eligible.size() != words ||
        mirror.size() != words) {
        throw std::invalid_argument("MoE residency: bitsets must hold records / 32 words");
    }
    for (const std::span<std::uint32_t> bits : {local, eligible, mirror}) {
        std::fill(bits.begin(), bits.end(), 0U);
    }
    for (std::size_t code = 0; code < records; ++code) {
        const ExpertSlotId id  = directory.slot_of(static_cast<std::int32_t>(code));
        const std::int64_t own = moe_residency_bits(id.record_class, id.location);
        if ((own & ops::kMoeResidencyLocal) != 0) { set_bit(local, code); }
        if ((own & ops::kMoeResidencyEligible) != 0) { set_bit(eligible, code); }
        if ((own & ops::kMoeResidencyMirror) != 0) { set_bit(mirror, code); }
    }
}

ExpertCommitEntry moe_commit_entry(const ExpertCommit& commit) {
    ExpertCommitEntry entry{};
    const auto set = [&entry](ops::MoeResidencyEntryWord word, std::uint64_t value) {
        entry[static_cast<std::size_t>(word)] = static_cast<std::int64_t>(value);
    };
    set(ops::MoeResidencyEntryWord::Code, static_cast<std::uint64_t>(commit.code));
    set(ops::MoeResidencyEntryWord::ExpectedExpert,
        moe_expert_entry(commit.record_class, commit.from.location, commit.from_address));
    set(ops::MoeResidencyEntryWord::ExpectedHost,
        moe_host_entry(commit.record_class, commit.from.location, commit.from_address));
    set(ops::MoeResidencyEntryWord::Expert,
        moe_expert_entry(commit.record_class, commit.to.location, commit.to_address));
    set(ops::MoeResidencyEntryWord::Host,
        moe_host_entry(commit.record_class, commit.to.location, commit.to_address));
    entry[static_cast<std::size_t>(ops::MoeResidencyEntryWord::Bits)] =
        moe_residency_bits(commit.record_class, commit.to.location);
    return entry;
}

} // namespace ninfer::runtime::expert_offload
