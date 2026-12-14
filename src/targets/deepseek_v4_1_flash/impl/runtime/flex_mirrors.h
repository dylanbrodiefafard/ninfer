#pragma once

#include "targets/deepseek_v4_1_flash/impl/config.h"

#include "core/arena.h"
#include "runtime/expert_offload/expert_directory.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash {

using FlexExtentRanges = std::array<DeviceSpan, 3 * kKvSources>;

struct FlexMirrorRecord {
    runtime::expert_offload::ExpertRecordClass record_class{};
    // Zero for records without a durable helper owner.
    std::size_t bytes = 0;
    bool cold_bank    = false;
};

struct PrimaryMirrorEdit {
    std::size_t record;
    std::byte* before;
    std::byte* after;
};

// The borrow and single-refill transaction only needs helper-to-host and host-to-primary DMA.
// The endpoint owns the borrowed staging and the role/stream-qualified completion ticket. Every
// operation may throw; poll returns false only when the single issued slice is still outstanding.
class FlexMirrorIo {
public:
    virtual ~FlexMirrorIo()                                                       = default;
    virtual void read(std::size_t record, std::size_t offset, std::size_t bytes)  = 0;
    virtual void write(std::byte* address, std::size_t offset, std::size_t bytes) = 0;
    [[nodiscard]] virtual bool poll()                                             = 0;
    virtual void wait()                                                           = 0;
    virtual void verify_staging(std::size_t record)                               = 0;
    // Settle all table edits before returning. Published forwards are already joined; no
    // table entries may be changed asynchronously beyond this boundary.
    virtual void publish(std::span<const PrimaryMirrorEdit> edits) = 0;
};

enum class FlexRefillPhase : std::uint8_t { Decode, Idle };

// The primary flex slot directory borrows KV ranges independently of the durable banks.
// Once seeded and uploaded, every method runs on the inference worker at settled boundaries.
// The caller synchronizes KV readers before lending an entirely free extent or reclaiming loans.
class FlexMirrors {
public:
    static constexpr std::size_t kSliceBytes = 1U << 20;

    FlexMirrors(std::span<const FlexExtentRanges> extents,
                std::span<const FlexMirrorRecord> records, std::span<const std::uint64_t> prior);

    [[nodiscard]] bool empty() const noexcept { return slots_.empty(); }

    [[nodiscard]] std::byte* address(std::size_t record) const;

    [[nodiscard]] std::size_t published() const noexcept { return published_; }

    [[nodiscard]] bool refilling() const noexcept { return refill_.has_value(); }

    // A pair exchange cannot touch a flex-held record or share its staging with a refill.
    void rebind_unmirrored(std::size_t record, FlexMirrorRecord replacement);

    // `counts` is a lifetime distinct-routed-record snapshot, including all executed verify
    // columns and excluding prefill. New traffic replaces the startup prior by lookup volume.
    void observe(std::span<const std::int64_t> counts);
    // An adaptive pair already decays the same counts for durable moves and peer copies.
    void observe_scores(std::span<const double> scores);

    // At most one new slice can start per call, and only with credit. May retire a ticket or
    // publish a completed copy without credit. Returns whether the phase has work for later
    // polls. The cold bank is idle-only; no service call is made with a prefill pending.
    [[nodiscard]] bool service(FlexMirrorIo& io, FlexRefillPhase phase, bool credit);

    // Wait out the one issued slice before prefill (not the whole record). Abandon cold staging
    // so an idle-only copy cannot block later live service. Does not publish any copy.
    void pause_for_prefill(FlexMirrorIo& io);

    // Settle and discard any destination in extents [0, highest] and unpublish all their visible
    // copies. Only after this returns may the KV pool restore the reclaimed extents.
    void reclaim_through(std::size_t highest, FlexMirrorIo& io);
    // The KV pool has withheld the whole extent and ordered later mirror writes after its uses.
    void lend(std::size_t extent);
    void check_failure() const;

private:
    struct Slot {
        std::byte* address;
        runtime::expert_offload::ExpertRecordClass record_class;
        std::optional<std::size_t> record;
    };

    struct Extent {
        std::size_t first_slot = 0, end_slot = 0;
        bool lent = true;
    };

    struct Refill {
        std::size_t slot, record;
        std::size_t offset = 0, slice_bytes = 0;
        bool writing = false;
    };

    [[nodiscard]] std::optional<Refill> select(FlexRefillPhase phase) const;
    void remove(std::size_t slot);

    void request_search() noexcept { search_.fill(true); }

    static void settle_slice(Refill& refill) noexcept;

    std::vector<FlexMirrorRecord> records_;
    std::vector<std::optional<std::size_t>> slot_of_;
    std::vector<Extent> extents_;
    std::vector<Slot> slots_;
    std::vector<std::int64_t> counts_;
    std::vector<double> scores_;
    std::optional<Refill> refill_;
    std::array<bool, 2> search_{true, true};
    std::size_t published_ = 0;
    std::exception_ptr failure_;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
