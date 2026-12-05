#pragma once

// The durable residency of the routed-expert records in helper mode
// (docs/maintainer/qwen3.8-flash-next-adaptive-residency.md §17.2-§17.3): every record has exactly
// one durable copy, in a slot of the RTX 5090's fixed pools (P), of the R9700 bank (H) or of the
// pinned host pool (RAM). The directory is the host's record of that placement, of every slot's
// occupant and of the slots and records an unfinished exchange holds (busy). It derives the
// memberships the device Ops read (local, admission-eligible, mirror domain) and the table entries
// a record's durable location implies, and it turns a completed copy into the entry of
// ops::moe_expert_residency_commit. Pure host code; device state and copies belong to its owner.

#include "targets/qwen4/impl/config.h"

#include "ninfer/ops/moe_expert_cache.h"
#include "ninfer/ops/moe_expert_record.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

// A moved record failed an integrity or pre-state check on the device or in a copy: execution
// cannot continue with the residency the host believes.
class ExpertMoveError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

enum class ExpertLocation : std::uint8_t { Primary = 0, Helper = 1, Ram = 2 };

// Whether a helper Program keeps its startup placement (Static) or moves records between P, H and
// RAM while serving (Adaptive; --expert-residency).
enum class ExpertResidencyMode : std::uint8_t { Static, Adaptive };

// Empty RAM slots per codec that adaptive residency adds to the host pool (one pinned chunk):
// each exchange in flight holds at most two, and freed slots wait for their fences.
inline constexpr std::int32_t kExpertRamSlackSlots = 8;
// Bytes of that chunk: kExpertRamSlackSlots records of each codec, F3 slots first.
inline constexpr std::size_t kExpertRamSlackBytes =
    static_cast<std::size_t>(kExpertRamSlackSlots) *
    static_cast<std::size_t>(expert_record_bytes(ops::MoeExpertCodec::F3G32) +
                             expert_record_bytes(ops::MoeExpertCodec::Nvfp4G16));
inline constexpr std::size_t kExpertLocations = 3;
inline constexpr std::size_t kExpertCodecs    = ops::kMoeCacheCodecTags;

// One durable slot: record bytes of its pool's codec at `address` (untagged, 256-byte aligned): a
// CUDA device address in P, an R9700 device address in H, the CUDA-mapped address of pinned host
// memory in RAM, where `host` is the same memory's host address (null elsewhere). record is the
// occupant's code, -1 when the slot is empty.
struct ExpertSlot {
    std::uint64_t address = 0;
    std::byte* host       = nullptr;
    std::int32_t record   = -1;
    bool busy             = false;
};

// A slot by location, codec and index in that pool.
struct ExpertSlotId {
    ExpertLocation location   = ExpertLocation::Primary;
    ops::MoeExpertCodec codec = ops::MoeExpertCodec::Nvfp4G16;
    std::int32_t index        = -1;

    friend bool operator==(const ExpertSlotId&, const ExpertSlotId&) = default;
};

// One ops::moe_expert_residency_commit entry (MoeResidencyEntryWord order).
using ExpertCommitEntry = std::array<std::int64_t, ops::kMoeResidencyEntryWords>;

class ExpertDirectory {
public:
    // Slot pools by location and codec: pools[location][codec].
    using Pools = std::array<std::array<std::vector<ExpertSlot>, kExpertCodecs>, kExpertLocations>;

    // codecs is every record's codec, layer-major [L * 512] with 1 <= L <= 48. Every record must
    // occupy exactly one slot of its codec's pools, no slot is busy, every RAM slot has a host
    // address and no other slot has one, and every address is nonzero and 256-byte aligned;
    // std::invalid_argument otherwise.
    ExpertDirectory(std::span<const ops::MoeExpertCodec> codecs, Pools pools);

    [[nodiscard]] std::int32_t records() const noexcept {
        return static_cast<std::int32_t>(codecs_.size());
    }

    [[nodiscard]] std::int32_t layers() const noexcept { return records() / kMoeExperts; }

    [[nodiscard]] ops::MoeExpertCodec codec(std::int32_t code) const;
    [[nodiscard]] ExpertSlotId slot_of(std::int32_t code) const;

    [[nodiscard]] ExpertLocation location(std::int32_t code) const {
        return slot_of(code).location;
    }

    [[nodiscard]] const ExpertSlot& slot(ExpertSlotId id) const;
    [[nodiscard]] std::span<const ExpertSlot> pool(ExpertLocation location,
                                                   ops::MoeExpertCodec codec) const;

    // The table entries the record's durable location implies (ExpertResidency's expert_table and
    // host_table): P slot | codec and codec only in P, RAM address | codec in both in RAM, codec
    // only in both in H. A flex copy may override the expert entry on the device; the directory
    // does not track flex copies.
    [[nodiscard]] std::uint64_t durable_expert_entry(std::int32_t code) const;
    [[nodiscard]] std::uint64_t host_entry(std::int32_t code) const;

    // Device bitsets U32 [L,16] (bit e % 32 of word e / 32 of row l) of the records the 5090
    // computes (P union RAM), of those its cache may admit (F3 in RAM) and of the mirror domain
    // (F3 in H). Each span holds L * 16 words; std::invalid_argument otherwise.
    void write_bitsets(std::span<std::uint32_t> local, std::span<std::uint32_t> eligible,
                       std::span<std::uint32_t> mirror) const;
    [[nodiscard]] bool mirror_record(std::int32_t code) const;

    // Exclusivity of exchanges (§17.3): a busy record or slot belongs to an unfinished exchange.
    [[nodiscard]] bool busy(std::int32_t code) const;
    void set_busy(std::int32_t code, bool busy);
    // Reserves an empty, idle slot of the pool: it becomes busy and the caller owns it until
    // commit or release. Returns an invalid id (index -1) when none is free.
    [[nodiscard]] ExpertSlotId reserve(ExpertLocation location, ops::MoeExpertCodec codec);
    // Reserves the given slot, which must hold `record` and be idle (the slot the exchange's
    // demoted record frees, reserved before its move begins); std::logic_error otherwise.
    void reserve_occupied(ExpertSlotId id, std::int32_t record);

    // Commits the move of `code` from `from` to `to`: from must be the record's slot and to a busy,
    // empty slot of the record's codec at another location (std::logic_error otherwise, the host
    // pre-state check). The record then occupies `to`, which stays busy; `from` becomes empty
    // and stays busy until release, after its fence. Returns the device entry: the pre-state the
    // Op checks and the post-state it writes.
    [[nodiscard]] ExpertCommitEntry commit(std::int32_t code, ExpertSlotId from, ExpertSlotId to);
    // Ends the exchange's hold on a slot (std::logic_error unless it is busy).
    void release(ExpertSlotId id);

    // Throws std::logic_error naming the first violation of: every record occupies exactly the
    // slot slot_of names, of its own codec; no slot names a record twice.
    void validate() const;

private:
    [[nodiscard]] std::size_t checked(std::int32_t code) const;
    [[nodiscard]] ExpertSlot& mutable_slot(ExpertSlotId id);
    [[nodiscard]] std::uint64_t entry_at(std::int32_t code, ExpertSlotId id) const;
    [[nodiscard]] std::int64_t bits_at(std::int32_t code, ExpertLocation location) const;

    std::vector<ops::MoeExpertCodec> codecs_;
    Pools pools_;
    std::vector<ExpertSlotId> slot_of_;
    std::vector<bool> busy_;
};

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
