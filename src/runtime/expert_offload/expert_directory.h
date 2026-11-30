#pragma once

// The durable residency of the routed-expert records under adaptive residency
// (docs/maintainer/qwen3.8-flash-next-adaptive-residency.md §17.2-§17.3): every record has exactly
// one durable copy, in a slot of the RTX 5090's fixed pools (P), of the R9700 bank (H) or of the
// pinned host pool (RAM). The directory is the host's record of that placement, of every slot's
// occupant and of the slots and records an unfinished exchange holds (busy). Slots are grouped by
// record class: records of one class have one byte size and one codec, so they can trade slots.
// The directory is family-neutral; how a durable location becomes device table entries belongs to
// the family's table owner (the MoE family: moe_residency_entries.h and ExpertResidency;
// DeepSeek-V4.1-Flash: its ExpertPlacement). Pure host code; device state and copies belong to its
// owner.

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::runtime::expert_offload {

// A moved record failed an integrity or pre-state check on the device or in a copy: execution
// cannot continue with the residency the host believes.
class ExpertMoveError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

enum class ExpertLocation : std::uint8_t { Primary = 0, Helper = 1, Ram = 2 };

// Whether a Program keeps its startup placement (Static) or moves records between P, H and RAM
// while serving (Adaptive; --expert-residency).
enum class ExpertResidencyMode : std::uint8_t { Static, Adaptive };

inline constexpr std::size_t kExpertLocations = 3;

// Every slot address is aligned to this many bytes (the MoE and IQ record alignment).
inline constexpr std::uint64_t kExpertSlotAlignment = 256;

// A record class, an index below ExpertDirectory::classes(): the MoE family's classes are its codec
// tags (NVFP4 0, F3 1), the IQ family's its layer codec pairs.
enum class ExpertRecordClass : std::uint8_t {};

[[nodiscard]] constexpr std::size_t index_of(ExpertRecordClass record_class) noexcept {
    return static_cast<std::size_t>(record_class);
}

// One durable slot: record bytes of its pool's class at `address` (untagged, 256-byte aligned): a
// CUDA device address in P, an R9700 device address in H, the CUDA-mapped address of pinned host
// memory in RAM, where `host` is the same memory's host address (null elsewhere). record is the
// occupant's code, -1 when the slot is empty.
struct ExpertSlot {
    std::uint64_t address = 0;
    std::byte* host       = nullptr;
    std::int32_t record   = -1;
    bool busy             = false;
};

// A slot by location, record class and index in that pool.
struct ExpertSlotId {
    ExpertLocation location        = ExpertLocation::Primary;
    ExpertRecordClass record_class = ExpertRecordClass{0};
    std::int32_t index             = -1;

    friend bool operator==(const ExpertSlotId&, const ExpertSlotId&) = default;
};

// One committed move, family-neutral: record `code` of `record_class` left slot `from` (at
// from_address) for slot `to` (at to_address). The family's table owner derives its device entries
// (pre-state and post-state) from it.
struct ExpertCommit {
    std::int32_t code              = -1;
    ExpertRecordClass record_class = ExpertRecordClass{0};
    ExpertSlotId from;
    ExpertSlotId to;
    std::uint64_t from_address = 0;
    std::uint64_t to_address   = 0;
};

class ExpertDirectory {
public:
    // Slot pools by location and class: pools[location][class], one pool per class at every
    // location.
    using Pools = std::array<std::vector<std::vector<ExpertSlot>>, kExpertLocations>;

    // classes is every record's class, record code order (layer-major); class_bytes[c] the
    // record bytes of class c, a nonzero multiple of 8. Every class is below class_bytes.size(),
    // every location has one pool per class, every record occupies exactly one slot of its class's
    // pools, no slot is busy, every RAM slot has a host address and no other slot has one, and
    // every address is nonzero and 256-byte aligned; std::invalid_argument otherwise.
    ExpertDirectory(std::span<const ExpertRecordClass> classes,
                    std::span<const std::size_t> class_bytes, Pools pools);

    [[nodiscard]] std::int32_t records() const noexcept {
        return static_cast<std::int32_t>(classes_.size());
    }

    // Classes, and the record bytes of one.
    [[nodiscard]] std::size_t classes() const noexcept { return class_bytes_.size(); }

    [[nodiscard]] std::size_t class_bytes(ExpertRecordClass record_class) const {
        return class_bytes_.at(index_of(record_class));
    }

    [[nodiscard]] ExpertRecordClass record_class(std::int32_t code) const;

    [[nodiscard]] std::size_t record_bytes(std::int32_t code) const {
        return class_bytes(record_class(code));
    }

    [[nodiscard]] ExpertSlotId slot_of(std::int32_t code) const;

    [[nodiscard]] ExpertLocation location(std::int32_t code) const {
        return slot_of(code).location;
    }

    [[nodiscard]] const ExpertSlot& slot(ExpertSlotId id) const;
    [[nodiscard]] std::span<const ExpertSlot> pool(ExpertLocation location,
                                                   ExpertRecordClass record_class) const;

    // Exclusivity of exchanges (§17.3): a busy record or slot belongs to an unfinished exchange.
    [[nodiscard]] bool busy(std::int32_t code) const;
    void set_busy(std::int32_t code, bool busy);
    // Reserves an empty, idle slot of the pool: it becomes busy and the caller owns it until
    // commit or release. Returns an invalid id (index -1) when none is free.
    [[nodiscard]] ExpertSlotId reserve(ExpertLocation location, ExpertRecordClass record_class);
    // Reserves the given slot, which must hold `record` and be idle (the slot the exchange's
    // demoted record frees, reserved before its move begins); std::logic_error otherwise.
    void reserve_occupied(ExpertSlotId id, std::int32_t record);

    // Commits the move of `code` from `from` to `to`: from must be the record's slot and to a busy,
    // empty slot of the record's class at another location (std::logic_error otherwise, the host
    // pre-state check). The record then occupies `to`, which stays busy; `from` becomes empty
    // and stays busy until release, after its fence. Returns the move, which the table owner turns
    // into device entries.
    [[nodiscard]] ExpertCommit commit(std::int32_t code, ExpertSlotId from, ExpertSlotId to);
    // Ends the exchange's hold on a slot (std::logic_error unless it is busy).
    void release(ExpertSlotId id);

    // Throws std::logic_error naming the first violation of: every record occupies exactly the
    // slot slot_of names, of its own class; no slot names a record twice.
    void validate() const;

private:
    [[nodiscard]] std::size_t checked(std::int32_t code) const;
    [[nodiscard]] ExpertSlot& mutable_slot(ExpertSlotId id);

    std::vector<ExpertRecordClass> classes_;
    std::vector<std::size_t> class_bytes_;
    Pools pools_;
    std::vector<ExpertSlotId> slot_of_;
    std::vector<bool> busy_;
};

} // namespace ninfer::runtime::expert_offload
