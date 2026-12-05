#include "targets/qwen4/impl/runtime/expert_directory.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {
namespace {

using ops::MoeExpertCodec;

constexpr std::size_t index_of(ExpertLocation location) {
    return static_cast<std::size_t>(location);
}

constexpr std::size_t index_of(MoeExpertCodec codec) { return static_cast<std::size_t>(codec); }

constexpr std::uint64_t tag_of(MoeExpertCodec codec) { return static_cast<std::uint64_t>(codec); }

// The slot `id` names in `pools`, const or not.
template <typename PoolsRef>
auto& slot_in(PoolsRef& pools, ExpertSlotId id) {
    auto& pool = pools.at(index_of(id.location)).at(index_of(id.codec));
    if (id.index < 0 || static_cast<std::size_t>(id.index) >= pool.size()) {
        throw std::out_of_range("ExpertDirectory: slot index out of range");
    }
    return pool[static_cast<std::size_t>(id.index)];
}

void set_bit(std::span<std::uint32_t> bits, std::size_t entry) {
    bits[entry / 32] |= std::uint32_t{1} << (entry % 32);
}

} // namespace

ExpertDirectory::ExpertDirectory(std::span<const MoeExpertCodec> codecs, Pools pools)
    : codecs_(codecs.begin(), codecs.end()), pools_(std::move(pools)), slot_of_(codecs.size()),
      busy_(codecs.size(), false) {
    if (codecs_.empty() || codecs_.size() % kMoeExperts != 0 ||
        codecs_.size() / kMoeExperts > static_cast<std::size_t>(kLayers)) {
        throw std::invalid_argument(
            "ExpertDirectory: codecs must hold L * experts entries, L <= layers");
    }
    for (const MoeExpertCodec codec : codecs_) {
        if (codec != MoeExpertCodec::Nvfp4G16 && codec != MoeExpertCodec::F3G32) {
            throw std::invalid_argument("ExpertDirectory: unknown expert codec");
        }
    }
    std::vector<bool> placed(codecs_.size(), false);
    for (std::size_t location = 0; location < kExpertLocations; ++location) {
        for (std::size_t tag = 0; tag < kExpertCodecs; ++tag) {
            const std::vector<ExpertSlot>& pool = pools_[location][tag];
            for (std::size_t index = 0; index < pool.size(); ++index) {
                const ExpertSlot& slot = pool[index];
                const bool ram         = location == index_of(ExpertLocation::Ram);
                if (slot.address == 0 || slot.address % ops::kMoeRecordAlignment != 0 ||
                    (slot.host != nullptr) != ram || slot.busy) {
                    throw std::invalid_argument(
                        "ExpertDirectory: a slot needs a nonzero 256-byte aligned address, a "
                        "host address exactly in RAM, and no busy mark");
                }
                if (slot.record < 0) { continue; }
                const auto code = static_cast<std::size_t>(slot.record);
                if (code >= codecs_.size() || placed[code] || index_of(codecs_[code]) != tag) {
                    throw std::invalid_argument(
                        "ExpertDirectory: a slot names an unknown, repeated or other-codec record");
                }
                placed[code]   = true;
                slot_of_[code] = {.location = static_cast<ExpertLocation>(location),
                                  .codec    = static_cast<MoeExpertCodec>(tag),
                                  .index    = static_cast<std::int32_t>(index)};
            }
        }
    }
    for (std::size_t code = 0; code < placed.size(); ++code) {
        if (!placed[code]) {
            throw std::invalid_argument("ExpertDirectory: record " + std::to_string(code) +
                                        " has no durable slot");
        }
    }
}

std::size_t ExpertDirectory::checked(std::int32_t code) const {
    if (code < 0 || static_cast<std::size_t>(code) >= codecs_.size()) {
        throw std::out_of_range("ExpertDirectory: record code out of range");
    }
    return static_cast<std::size_t>(code);
}

MoeExpertCodec ExpertDirectory::codec(std::int32_t code) const { return codecs_[checked(code)]; }

ExpertSlotId ExpertDirectory::slot_of(std::int32_t code) const { return slot_of_[checked(code)]; }

std::span<const ExpertSlot> ExpertDirectory::pool(ExpertLocation location,
                                                  MoeExpertCodec codec) const {
    return pools_.at(index_of(location)).at(index_of(codec));
}

const ExpertSlot& ExpertDirectory::slot(ExpertSlotId id) const { return slot_in(pools_, id); }

ExpertSlot& ExpertDirectory::mutable_slot(ExpertSlotId id) { return slot_in(pools_, id); }

std::uint64_t ExpertDirectory::entry_at(std::int32_t code, ExpertSlotId id) const {
    const std::uint64_t tag = tag_of(codec(code));
    return id.location == ExpertLocation::Helper ? tag : slot(id).address | tag;
}

std::uint64_t ExpertDirectory::durable_expert_entry(std::int32_t code) const {
    return entry_at(code, slot_of(code));
}

std::uint64_t ExpertDirectory::host_entry(std::int32_t code) const {
    const ExpertSlotId id = slot_of(code);
    return id.location == ExpertLocation::Ram ? slot(id).address | tag_of(id.codec)
                                              : tag_of(id.codec);
}

std::int64_t ExpertDirectory::bits_at(std::int32_t code, ExpertLocation location) const {
    const bool f3 = codec(code) == MoeExpertCodec::F3G32;
    switch (location) {
    case ExpertLocation::Primary:
        return ops::kMoeResidencyLocal;
    case ExpertLocation::Ram:
        return ops::kMoeResidencyLocal | (f3 ? ops::kMoeResidencyEligible : 0);
    case ExpertLocation::Helper:
        return f3 ? ops::kMoeResidencyMirror : 0;
    }
    throw std::logic_error("ExpertDirectory: unknown location");
}

bool ExpertDirectory::mirror_record(std::int32_t code) const {
    return (bits_at(code, location(code)) & ops::kMoeResidencyMirror) != 0;
}

void ExpertDirectory::write_bitsets(std::span<std::uint32_t> local,
                                    std::span<std::uint32_t> eligible,
                                    std::span<std::uint32_t> mirror) const {
    const std::size_t words = codecs_.size() / 32;
    if (local.size() != words || eligible.size() != words || mirror.size() != words) {
        throw std::invalid_argument("ExpertDirectory: bitsets must hold L * 16 words");
    }
    for (const std::span<std::uint32_t> bits : {local, eligible, mirror}) {
        std::fill(bits.begin(), bits.end(), 0U);
    }
    for (std::size_t code = 0; code < codecs_.size(); ++code) {
        const auto record      = static_cast<std::int32_t>(code);
        const std::int64_t own = bits_at(record, location(record));
        if ((own & ops::kMoeResidencyLocal) != 0) { set_bit(local, code); }
        if ((own & ops::kMoeResidencyEligible) != 0) { set_bit(eligible, code); }
        if ((own & ops::kMoeResidencyMirror) != 0) { set_bit(mirror, code); }
    }
}

bool ExpertDirectory::busy(std::int32_t code) const { return busy_[checked(code)]; }

void ExpertDirectory::set_busy(std::int32_t code, bool busy) { busy_[checked(code)] = busy; }

ExpertSlotId ExpertDirectory::reserve(ExpertLocation location, MoeExpertCodec codec) {
    std::vector<ExpertSlot>& pool = pools_.at(index_of(location)).at(index_of(codec));
    for (std::size_t index = 0; index < pool.size(); ++index) {
        if (pool[index].record < 0 && !pool[index].busy) {
            pool[index].busy = true;
            return {
                .location = location, .codec = codec, .index = static_cast<std::int32_t>(index)};
        }
    }
    return {.location = location, .codec = codec, .index = -1};
}

void ExpertDirectory::reserve_occupied(ExpertSlotId id, std::int32_t record) {
    ExpertSlot& target = mutable_slot(id);
    if (target.record != record || target.busy) {
        throw std::logic_error("ExpertDirectory: the slot to reserve does not hold the record or "
                               "is already held");
    }
    target.busy = true;
}

ExpertCommitEntry ExpertDirectory::commit(std::int32_t code, ExpertSlotId from, ExpertSlotId to) {
    const std::size_t at = checked(code);
    ExpertSlot& source   = mutable_slot(from);
    ExpertSlot& target   = mutable_slot(to);
    if (slot_of_[at] != from || source.record != code || !target.busy || target.record >= 0 ||
        to.codec != codecs_[at] || to.location == from.location) {
        throw std::logic_error("ExpertDirectory: record " + std::to_string(code) +
                               " does not match the move's recorded pre-state");
    }
    ExpertCommitEntry entry{};
    const auto set = [&entry](ops::MoeResidencyEntryWord word, std::uint64_t value) {
        entry[static_cast<std::size_t>(word)] = static_cast<std::int64_t>(value);
    };
    set(ops::MoeResidencyEntryWord::Code, static_cast<std::uint64_t>(code));
    set(ops::MoeResidencyEntryWord::ExpectedExpert, durable_expert_entry(code));
    set(ops::MoeResidencyEntryWord::ExpectedHost, host_entry(code));
    // The source slot stays busy (fenced) until release; the target stays held by the exchange.
    source.record = -1;
    source.busy   = true;
    target.record = code;
    slot_of_[at]  = to;
    set(ops::MoeResidencyEntryWord::Expert, durable_expert_entry(code));
    set(ops::MoeResidencyEntryWord::Host, host_entry(code));
    entry[static_cast<std::size_t>(ops::MoeResidencyEntryWord::Bits)] = bits_at(code, to.location);
    return entry;
}

void ExpertDirectory::release(ExpertSlotId id) {
    ExpertSlot& target = mutable_slot(id);
    if (!target.busy) { throw std::logic_error("ExpertDirectory: releasing an idle slot"); }
    target.busy = false;
}

void ExpertDirectory::validate() const {
    std::vector<int> seen(codecs_.size(), 0);
    for (std::size_t location = 0; location < kExpertLocations; ++location) {
        for (std::size_t tag = 0; tag < kExpertCodecs; ++tag) {
            const std::vector<ExpertSlot>& pool = pools_[location][tag];
            for (std::size_t index = 0; index < pool.size(); ++index) {
                const std::int32_t record = pool[index].record;
                if (record < 0) { continue; }
                const auto code       = checked(record);
                const ExpertSlotId id = slot_of_[code];
                if (++seen[code] != 1 || index_of(id.location) != location ||
                    index_of(id.codec) != tag || static_cast<std::size_t>(id.index) != index ||
                    index_of(codecs_[code]) != tag) {
                    throw std::logic_error("ExpertDirectory: record " + std::to_string(code) +
                                           " is not exactly at its slot");
                }
            }
        }
    }
    for (std::size_t code = 0; code < seen.size(); ++code) {
        if (seen[code] != 1) {
            throw std::logic_error("ExpertDirectory: record " + std::to_string(code) +
                                   " has no durable slot");
        }
    }
}

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
