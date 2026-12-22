#pragma once

// The host KV tiers of one Engine as its Program drives them: the RAM tier, the optional SSD tier
// behind it, the pending disk restore's ticket and the copy-hold cancellation fence. A target's
// EngineProgram forwards the executor's tier surface here and keeps only what is target
// semantics: what an entry holds (its capture source and restore target) and how a plan matches.

#include "core/cuda_event.h"
#include "runtime/kv_tiers/kv_disk_cache.h"
#include "runtime/kv_tiers/kv_ram_cache.h"
#include "runtime/kv_tiers/ram_store.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>

namespace ninfer::runtime::kv_tiers {

class HostTiers {
public:
    // Opens a RAM tier of `ram_bytes` holding at most `system_prompt_limit` system-prompt entries
    // (KVRamCache) and, with `disk`, the SSD tier behind it (its `ram` member is set here).
    // Propagates the tiers' construction failures, among them a FINGERPRINT mismatch of the disk
    // directory.
    HostTiers(std::size_t ram_bytes, std::uint32_t system_prompt_limit,
              std::optional<DiskOpenConfig> disk);
    // The disk tier, which reads the RAM tier, stops first.
    ~HostTiers();

    HostTiers(const HostTiers&)            = delete;
    HostTiers& operator=(const HostTiers&) = delete;
    HostTiers(HostTiers&&)                 = delete;
    HostTiers& operator=(HostTiers&&)      = delete;

    [[nodiscard]] KVRamCache& ram() noexcept { return *ram_; }

    // Null without the SSD tier.
    [[nodiscard]] KVDiskCache* disk() noexcept { return disk_.get(); }

    // store_in_ram, then a captured entry other than a system prompt (system-prompt entries stay
    // RAM-only) is noted for spilling to the SSD tier (under its source's disk_entry_id, so the
    // disk tier extends that entry) and, unless the tiers are shutting down, the idle spill is
    // requested.
    [[nodiscard]] RamStoreResult store(const RamCaptureSource& source, bool may_block,
                                       std::span<const std::uint64_t> keep);

    // Starts a disk restore (KVDiskCache::restore_device) whose ticket the next
    // wait_copies_on_compute releases. std::logic_error while another restore is pending.
    void restore_disk(std::uint64_t entry_id, const DiskRestoreTarget& target);

    [[nodiscard]] std::uint64_t pending_disk_ticket() const noexcept { return pending_ticket_; }

    [[nodiscard]] bool ram_restore_ready(std::uint64_t entry_id) const;
    [[nodiscard]] bool disk_restore_ready(std::uint64_t entry_id) const;
    [[nodiscard]] bool reclaim_pending() const;
    void claim_ram(std::uint64_t entry_id);
    void release_ram(std::uint64_t entry_id);
    // Consumes the restored entry (the request continues it) or releases it for later restores.
    // A system-prompt entry is never consumed: every conversation of that system turn restores it.
    void finish_ram_restore(std::uint64_t entry_id, bool consume);
    [[nodiscard]] bool claim_disk(std::uint64_t entry_id, PrefixHash128 hash_f,
                                  std::uint32_t frontier, std::uint32_t reuse_base,
                                  PrefixReusePath reuse, std::uint64_t committed_generation);
    void release_disk(std::uint64_t entry_id);
    void invalidate_disk(std::uint64_t entry_id);
    void consume_disk(std::uint64_t entry_id);
    // Reads ahead the first `pages` (at most two) pages of a planned disk restore.
    void prefetch_disk(std::uint64_t entry_id, std::uint32_t pages);
    void pump_disk_restore(cudaStream_t stream);
    void cancel_disk_restore();
    // Starts cancelling the copy hold's restore; `copy_stream` carries its device copies.
    void begin_copy_hold_cancel(cudaStream_t copy_stream);
    [[nodiscard]] bool copy_hold_cancel_settled() const;
    void discard_ram_capture(std::uint64_t ram_id);
    void set_cache_idle(bool idle);

    // Shutdown: begin_shutdown() stops idle spills and the pending restore and returns whether
    // an SSD tier will keep the entries; the caller then stores what it retains, and
    // finish_shutdown writes every RAM entry the SSD tier does not hold and syncs it.
    [[nodiscard]] bool begin_shutdown();
    void finish_shutdown();
    // Instead of finish_shutdown, when no state that is not yet on disk may be persisted: drops
    // every queued or unfinished spill (KVDiskCache::abandon_spills), then syncs the entries the
    // disk tier already holds.
    void abandon_shutdown();

    [[nodiscard]] bool shutting_down() const noexcept { return shutdown_; }

    [[nodiscard]] KvRamSnapshot ram_snapshot() const noexcept { return ram_->snapshot(); }

    [[nodiscard]] KvRamCopySeconds harvest_ram_copy_seconds();
    [[nodiscard]] std::optional<KvDiskSnapshot> try_disk_snapshot() const;
    [[nodiscard]] KvDiskCopySeconds harvest_disk_copy_seconds();
    [[nodiscard]] bool ram_copies_ready() const;
    [[nodiscard]] bool disk_copies_ready() const;
    [[nodiscard]] bool disk_restore_failed() const;
    // Orders `compute` after every pending RAM copy and the pending disk restore's copies, and
    // releases that restore's ticket.
    void wait_copies_on_compute(cudaStream_t compute);
    void wait_ram_copies();
    void wait_disk_copies();

    [[nodiscard]] std::uint64_t ram_index_version() const noexcept { return ram_->index_version(); }

    [[nodiscard]] std::uint64_t disk_index_version() const noexcept {
        return disk_ ? disk_->index_version() : 0;
    }

private:
    std::unique_ptr<KVRamCache> ram_;
    std::unique_ptr<KVDiskCache> disk_;
    std::uint64_t pending_ticket_ = 0;
    bool shutdown_                = false;
    CudaEvent copy_cancel_{cudaEventDisableTiming};
};

} // namespace ninfer::runtime::kv_tiers
