#include "runtime/kv_tiers/host_tiers.h"

#include "core/device.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace ninfer::runtime::kv_tiers {

HostTiers::HostTiers(std::size_t ram_bytes, std::uint32_t system_prompt_limit,
                     std::optional<DiskOpenConfig> disk)
    : ram_(std::make_unique<KVRamCache>(ram_bytes, system_prompt_limit)) {
    if (disk) {
        disk->ram = ram_.get();
        disk_     = std::make_unique<KVDiskCache>(std::move(*disk));
    }
}

HostTiers::~HostTiers() {
    disk_.reset();
    ram_.reset();
}

RamStoreResult HostTiers::store(const RamCaptureSource& source, bool may_block,
                                std::span<const std::uint64_t> keep) {
    const RamStoreResult stored = store_in_ram(*ram_, disk_.get(), source, may_block, keep);
    if (stored.outcome == RamStoreOutcome::Captured && disk_ && !source.system_prompt) {
        disk_->note_ram_resident(stored.entry_id, source.disk_entry_id);
        if (!shutdown_) { disk_->request_idle_spill(); }
    }
    return stored;
}

void HostTiers::restore_disk(std::uint64_t entry_id, const DiskRestoreTarget& target) {
    if (!disk_ || pending_ticket_ != 0) {
        throw std::logic_error("KV disk restore needs the disk tier and no pending restore");
    }
    pending_ticket_ = disk_->restore_device(entry_id, target);
}

bool HostTiers::ram_restore_ready(std::uint64_t entry_id) const {
    return ram_->copies_ready(entry_id);
}

bool HostTiers::disk_restore_ready(std::uint64_t entry_id) const {
    return !disk_ || disk_->restore_setup_ready(entry_id);
}

bool HostTiers::reclaim_pending() const { return disk_ && disk_->ram_reclaim_pending(); }

void HostTiers::claim_ram(std::uint64_t entry_id) { ram_->claim(entry_id); }

void HostTiers::release_ram(std::uint64_t entry_id) { ram_->release(entry_id); }

void HostTiers::finish_ram_restore(std::uint64_t entry_id, bool consume) {
    if (consume && !ram_->is_system_prompt(entry_id)) {
        ram_->consume(entry_id);
        if (disk_) { disk_->forget_ram_resident(entry_id); }
    } else {
        ram_->release_restored(entry_id);
    }
}

bool HostTiers::claim_disk(std::uint64_t entry_id, PrefixHash128 hash_f, std::uint32_t frontier,
                           std::uint32_t reuse_base, PrefixReusePath reuse,
                           std::uint64_t committed_generation) {
    return disk_ &&
           disk_->claim(entry_id, hash_f, frontier, reuse_base, reuse, committed_generation);
}

void HostTiers::release_disk(std::uint64_t entry_id) { disk_->release(entry_id); }

void HostTiers::invalidate_disk(std::uint64_t entry_id) { disk_->invalidate_entry(entry_id); }

void HostTiers::consume_disk(std::uint64_t entry_id) { disk_->consume(entry_id); }

void HostTiers::prefetch_disk(std::uint64_t entry_id, std::uint32_t pages) {
    if (disk_) { disk_->prefetch_window(entry_id, std::min(2U, pages), 0); }
}

void HostTiers::pump_disk_restore(cudaStream_t stream) {
    if (disk_) { disk_->pump_restore(stream); }
}

void HostTiers::cancel_disk_restore() {
    if (!disk_) { return; }
    disk_->cancel_restore();
    if (pending_ticket_ != 0) { disk_->release_restore_ticket(std::exchange(pending_ticket_, 0)); }
}

void HostTiers::begin_copy_hold_cancel(cudaStream_t copy_stream) {
    if (disk_) { disk_->begin_cancel_restore(); }
    CUDA_CHECK(cudaEventRecord(copy_cancel_.get(), copy_stream));
}

bool HostTiers::copy_hold_cancel_settled() const {
    const cudaError_t status = cudaEventQuery(copy_cancel_.get());
    if (status == cudaErrorNotReady) { return false; }
    CUDA_CHECK(status);
    return !disk_ || disk_->restore_cancel_settled();
}

void HostTiers::discard_ram_capture(std::uint64_t ram_id) {
    if (ram_id == 0) { return; }
    if (disk_) { disk_->abandon_ram_spill(ram_id); }
    ram_->discard(ram_id);
}

void HostTiers::set_cache_idle(bool idle) {
    if (disk_) { disk_->set_cache_idle(idle); }
}

bool HostTiers::begin_shutdown() {
    if (shutdown_) { return false; }
    shutdown_ = true;
    if (!disk_) { return false; }
    cancel_disk_restore();
    return true;
}

void HostTiers::finish_shutdown() {
    disk_->flush_not_durable_ram();
    disk_->wait_idle_and_fsync();
}

void HostTiers::abandon_shutdown() {
    disk_->abandon_spills();
    disk_->wait_idle_and_fsync();
}

KvRamCopySeconds HostTiers::harvest_ram_copy_seconds() { return ram_->harvest_copy_seconds(); }

std::optional<KvDiskSnapshot> HostTiers::try_disk_snapshot() const {
    return disk_ ? disk_->try_snapshot() : std::optional{KvDiskSnapshot{}};
}

KvDiskCopySeconds HostTiers::harvest_disk_copy_seconds() {
    return disk_ ? disk_->harvest_copy_seconds() : KvDiskCopySeconds{};
}

bool HostTiers::ram_copies_ready() const { return ram_->pending_copies_ready(); }

bool HostTiers::disk_copies_ready() const { return !disk_ || disk_->copies_ready(); }

bool HostTiers::disk_restore_failed() const { return disk_ && disk_->restore_failed(); }

void HostTiers::wait_copies_on_compute(cudaStream_t compute) {
    ram_->wait_pending_copies_on_stream(compute);
    if (disk_) {
        disk_->wait_copies_on_stream(compute, pending_ticket_);
        if (pending_ticket_ != 0) {
            disk_->release_restore_ticket(std::exchange(pending_ticket_, 0));
        }
    }
}

void HostTiers::wait_ram_copies() { ram_->wait_pending_copies(); }

void HostTiers::wait_disk_copies() {
    if (disk_) { disk_->wait_copies(pending_ticket_); }
}

} // namespace ninfer::runtime::kv_tiers
