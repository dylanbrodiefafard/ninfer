#include "runtime/expert_offload/expert_directory.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::runtime::expert_offload {
namespace {

constexpr std::size_t index_of(ExpertLocation location) {
    return static_cast<std::size_t>(location);
}

// The slot `id` names in `pools`, const or not.
template <typename PoolsRef>
auto& slot_in(PoolsRef& pools, ExpertSlotId id) {
    auto& pool = pools.at(index_of(id.location)).at(index_of(id.record_class));
    if (id.index < 0 || static_cast<std::size_t>(id.index) >= pool.size()) {
        throw std::out_of_range("ExpertDirectory: slot index out of range");
    }
    return pool[static_cast<std::size_t>(id.index)];
}

} // namespace

ExpertDirectory::ExpertDirectory(std::span<const ExpertRecordClass> classes,
                                 std::span<const std::size_t> class_bytes, Pools pools)
    : classes_(classes.begin(), classes.end()),
      class_bytes_(class_bytes.begin(), class_bytes.end()), pools_(std::move(pools)),
      slot_of_(classes.size()), busy_(classes.size(), false) {
    if (classes_.empty() || class_bytes_.empty() ||
        class_bytes_.size() > std::size_t{1} << (8 * sizeof(ExpertRecordClass))) {
        throw std::invalid_argument("ExpertDirectory: needs records and 1 to 256 classes");
    }
    for (const std::size_t bytes : class_bytes_) {
        if (bytes == 0 || bytes % 8 != 0) {
            throw std::invalid_argument("ExpertDirectory: class bytes must be a nonzero multiple "
                                        "of 8");
        }
    }
    for (const ExpertRecordClass record_class : classes_) {
        if (index_of(record_class) >= class_bytes_.size()) {
            throw std::invalid_argument("ExpertDirectory: a record names an unknown class");
        }
    }
    std::vector<bool> placed(classes_.size(), false);
    for (std::size_t location = 0; location < kExpertLocations; ++location) {
        if (pools_[location].size() != class_bytes_.size()) {
            throw std::invalid_argument("ExpertDirectory: every location needs one pool per "
                                        "class");
        }
        for (std::size_t c = 0; c < class_bytes_.size(); ++c) {
            const std::vector<ExpertSlot>& pool = pools_[location][c];
            for (std::size_t index = 0; index < pool.size(); ++index) {
                const ExpertSlot& slot = pool[index];
                const bool ram         = location == index_of(ExpertLocation::Ram);
                if (slot.address == 0 || slot.address % kExpertSlotAlignment != 0 ||
                    (slot.host != nullptr) != ram || slot.busy) {
                    throw std::invalid_argument(
                        "ExpertDirectory: a slot needs a nonzero 256-byte aligned address, a "
                        "host address exactly in RAM, and no busy mark");
                }
                if (slot.record < 0) { continue; }
                const auto code = static_cast<std::size_t>(slot.record);
                if (code >= classes_.size() || placed[code] || index_of(classes_[code]) != c) {
                    throw std::invalid_argument(
                        "ExpertDirectory: a slot names an unknown, repeated or other-class record");
                }
                placed[code]   = true;
                slot_of_[code] = {.location     = static_cast<ExpertLocation>(location),
                                  .record_class = static_cast<ExpertRecordClass>(c),
                                  .index        = static_cast<std::int32_t>(index)};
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
    if (code < 0 || static_cast<std::size_t>(code) >= classes_.size()) {
        throw std::out_of_range("ExpertDirectory: record code out of range");
    }
    return static_cast<std::size_t>(code);
}

ExpertRecordClass ExpertDirectory::record_class(std::int32_t code) const {
    return classes_[checked(code)];
}

ExpertSlotId ExpertDirectory::slot_of(std::int32_t code) const { return slot_of_[checked(code)]; }

std::span<const ExpertSlot> ExpertDirectory::pool(ExpertLocation location,
                                                  ExpertRecordClass record_class) const {
    return pools_.at(index_of(location)).at(index_of(record_class));
}

const ExpertSlot& ExpertDirectory::slot(ExpertSlotId id) const { return slot_in(pools_, id); }

ExpertSlot& ExpertDirectory::mutable_slot(ExpertSlotId id) { return slot_in(pools_, id); }

bool ExpertDirectory::busy(std::int32_t code) const { return busy_[checked(code)]; }

void ExpertDirectory::set_busy(std::int32_t code, bool busy) { busy_[checked(code)] = busy; }

ExpertSlotId ExpertDirectory::reserve(ExpertLocation location, ExpertRecordClass record_class) {
    std::vector<ExpertSlot>& pool = pools_.at(index_of(location)).at(index_of(record_class));
    for (std::size_t index = 0; index < pool.size(); ++index) {
        if (pool[index].record < 0 && !pool[index].busy) {
            pool[index].busy = true;
            return {.location     = location,
                    .record_class = record_class,
                    .index        = static_cast<std::int32_t>(index)};
        }
    }
    return {.location = location, .record_class = record_class, .index = -1};
}

void ExpertDirectory::reserve_occupied(ExpertSlotId id, std::int32_t record) {
    ExpertSlot& target = mutable_slot(id);
    if (target.record != record || target.busy) {
        throw std::logic_error("ExpertDirectory: the slot to reserve does not hold the record or "
                               "is already held");
    }
    target.busy = true;
}

ExpertCommit ExpertDirectory::commit(std::int32_t code, ExpertSlotId from, ExpertSlotId to) {
    const std::size_t at = checked(code);
    ExpertSlot& source   = mutable_slot(from);
    ExpertSlot& target   = mutable_slot(to);
    if (slot_of_[at] != from || source.record != code || !target.busy || target.record >= 0 ||
        to.record_class != classes_[at] || to.location == from.location) {
        throw std::logic_error("ExpertDirectory: record " + std::to_string(code) +
                               " does not match the move's recorded pre-state");
    }
    // The source slot stays busy (fenced) until release; the target stays held by the exchange.
    source.record = -1;
    source.busy   = true;
    target.record = code;
    slot_of_[at]  = to;
    return {.code         = code,
            .record_class = classes_[at],
            .from         = from,
            .to           = to,
            .from_address = source.address,
            .to_address   = target.address};
}

void ExpertDirectory::release(ExpertSlotId id) {
    ExpertSlot& target = mutable_slot(id);
    if (!target.busy) { throw std::logic_error("ExpertDirectory: releasing an idle slot"); }
    target.busy = false;
}

void ExpertDirectory::validate() const {
    std::vector<int> seen(classes_.size(), 0);
    for (std::size_t location = 0; location < kExpertLocations; ++location) {
        for (std::size_t c = 0; c < class_bytes_.size(); ++c) {
            const std::vector<ExpertSlot>& pool = pools_[location][c];
            for (std::size_t index = 0; index < pool.size(); ++index) {
                const std::int32_t record = pool[index].record;
                if (record < 0) { continue; }
                const auto code       = checked(record);
                const ExpertSlotId id = slot_of_[code];
                if (++seen[code] != 1 || index_of(id.location) != location ||
                    index_of(id.record_class) != c || static_cast<std::size_t>(id.index) != index ||
                    index_of(classes_[code]) != c) {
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

} // namespace ninfer::runtime::expert_offload
