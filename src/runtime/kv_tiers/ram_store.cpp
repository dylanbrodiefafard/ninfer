#include "runtime/kv_tiers/ram_store.h"

#include <algorithm>
#include <vector>

namespace ninfer::runtime::kv_tiers {

RamStoreResult store_in_ram(KVRamCache& ram, KVDiskCache* disk, const RamCaptureSource& source,
                            bool may_block, std::span<const std::uint64_t> keep) {
    for (;;) {
        const RamCaptureResult result = ram.capture(source);
        switch (result.status) {
        case RamCaptureStatus::Captured:
            return {RamStoreOutcome::Captured, result.entry_id};
        case RamCaptureStatus::Oversize:
            return {RamStoreOutcome::Oversize, 0};
        case RamCaptureStatus::Dropped:
            return {RamStoreOutcome::Dropped, 0};
        case RamCaptureStatus::NeedsEviction:
            break;
        }
        if (disk != nullptr) {
            const RamReclaim reclaimed = disk->reclaim_ram_entry(may_block, keep);
            if (reclaimed == RamReclaim::Evicted || reclaimed == RamReclaim::Retry) { continue; }
            if (reclaimed == RamReclaim::Pending) { return {RamStoreOutcome::Deferred, 0}; }
            ram.record_drop();
            return {RamStoreOutcome::Dropped, 0};
        }
        if (ram.retired_fence_pending()) {
            if (!may_block) { return {RamStoreOutcome::Deferred, 0}; }
            if (ram.wait_retired_copies()) { continue; }
        }
        const std::vector<std::uint64_t> victims = ram.unpinned_ids();
        const auto victim = std::find_if(victims.begin(), victims.end(), [&](std::uint64_t id) {
            return std::find(keep.begin(), keep.end(), id) == keep.end();
        });
        if (victim == victims.end()) {
            if (source.system_prompt && ram.evict_system_prompt()) { continue; }
            ram.record_drop();
            return {RamStoreOutcome::Dropped, 0};
        }
        if (!may_block && !ram.copies_ready(*victim)) { return {RamStoreOutcome::Deferred, 0}; }
        ram.wait_entry_copies(*victim);
        static_cast<void>(ram.evict_one_unpinned(*victim));
    }
}

} // namespace ninfer::runtime::kv_tiers
