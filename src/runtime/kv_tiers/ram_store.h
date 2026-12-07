#pragma once

// The RAM tier's capture with room-making: the one eviction rule every target that stores
// complete continuations applies when the tier is full.

#include "runtime/kv_tiers/kv_disk_cache.h"
#include "runtime/kv_tiers/kv_ram_cache.h"

#include <cstdint>
#include <span>

namespace ninfer::runtime::kv_tiers {

enum class RamStoreOutcome : std::uint8_t {
    Captured, // the entry is indexed as RamStoreResult::entry_id
    Oversize, // the tier can never hold it; nothing is stored or recorded
    Deferred, // making room needs a copy or disk spill still in flight; nothing is stored
    Dropped,  // no room can be made; the drop is recorded
};

struct RamStoreResult {
    RamStoreOutcome outcome = RamStoreOutcome::Dropped;
    std::uint64_t entry_id  = 0;
};

// Captures `source` into `ram`, making room while the tier reports NeedsEviction: with a disk
// tier through KVDiskCache::reclaim_ram_entry (which spills before it frees), without one by
// evicting the oldest unclaimed, unpinned entry that is not in `keep`, after the fences of
// retired blocks; a system-prompt capture may also evict a system-prompt entry. Without
// `may_block` nothing waits: room that needs a pending copy or spill yields Deferred. A
// std::bad_alloc from the tiers propagates; the caller records the drop.
[[nodiscard]] RamStoreResult store_in_ram(KVRamCache& ram, KVDiskCache* disk,
                                          const RamCaptureSource& source, bool may_block,
                                          std::span<const std::uint64_t> keep);

} // namespace ninfer::runtime::kv_tiers
