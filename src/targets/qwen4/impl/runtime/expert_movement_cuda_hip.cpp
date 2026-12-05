#include "targets/qwen4/impl/runtime/expert_movement_cuda_hip.h"

#include "targets/qwen4/impl/runtime/expert_residency.h"

#include <array>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {
namespace {

static_assert(ExpertMovementDevice::kMaxCommitEntries <= ExpertResidency::kMaxCommits);

// NOLINTNEXTLINE(performance-no-int-to-ptr): directory slots hold device addresses.
void* device_pointer(std::uint64_t address) { return reinterpret_cast<void*>(address); }

bool event_complete(cudaEvent_t event) {
    const cudaError_t status = cudaEventQuery(event);
    if (status == cudaErrorNotReady) { return false; }
    CUDA_CHECK(status);
    return true;
}

std::size_t records_of(const ExpertMovementCudaHip::Resources& resources) {
    if (resources.residency == nullptr || resources.helper == nullptr ||
        resources.residency->directory() == nullptr || !resources.release_ram) {
        throw std::invalid_argument("ExpertMovementCudaHip: incomplete resources");
    }
    const auto records = static_cast<std::size_t>(resources.residency->directory()->records());
    if (resources.route_counts.bytes() != records * sizeof(std::int64_t) ||
        resources.residency->cache().slot_index.bytes() != records * sizeof(std::int32_t)) {
        throw std::invalid_argument(
            "ExpertMovementCudaHip: route_counts and slot_index need one entry per record");
    }
    return records;
}

} // namespace

ExpertMovementCudaHip::ExpertMovementCudaHip(Resources resources)
    : resources_(std::move(resources)),
      counts_snapshot_(records_of(resources_) * sizeof(std::int64_t)),
      slots_snapshot_(records_of(resources_) * sizeof(std::int32_t)) {
    // The x4 copies read and write the RAM pool by DMA from the R9700.
    for (const std::span<std::byte> chunk : resources_.ram_chunks) {
        registrations_.push_back(resources_.helper->register_host(chunk));
    }
}

ExpertMovementCudaHip::~ExpertMovementCudaHip() {
    // A sticky CUDA fault is reported by execution; teardown cannot propagate it.
    static_cast<void>(cudaStreamSynchronize(movement_stream_.get()));
    if (!resources_.helper->drain_bulk_copies()) {
        // The R9700 may still copy into or out of the pool: keep its memory and both runtimes'
        // registrations until process exit.
        for (auto& registration : registrations_) {
            [[maybe_unused]] HipHostRegistration* const leaked = registration.release();
        }
        resources_.release_ram();
        std::fprintf(stderr, "expert movement retaining the RAM pool after a failed x4 drain\n");
    }
}

ExpertMovementCudaHip::Work& ExpertMovementCudaHip::work(Ticket ticket) {
    const auto found = work_.find(ticket);
    if (found == work_.end()) {
        throw std::logic_error("ExpertMovementCudaHip: unknown or retired ticket");
    }
    return found->second;
}

ExpertMovementDevice::Ticket ExpertMovementCudaHip::record(std::span<const cudaStream_t> streams) {
    Work entry;
    for (cudaStream_t stream : streams) {
        entry.events.push_back(std::make_unique<CudaEvent>(cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(entry.events.back()->get(), stream));
    }
    const auto ticket = static_cast<Ticket>(next_ticket_++);
    work_.emplace(ticket, std::move(entry));
    return ticket;
}

ExpertMovementDevice::Ticket ExpertMovementCudaHip::track(ExpertHelper::BankCopyId bank) {
    const auto ticket  = static_cast<Ticket>(next_ticket_++);
    work_[ticket].bank = bank;
    return ticket;
}

ExpertMovementDevice::Ticket ExpertMovementCudaHip::copy(ExpertMoveEdge edge,
                                                         const ExpertSlot& from,
                                                         const ExpertSlot& to, std::size_t bytes) {
    cudaStream_t movement = movement_stream_.get();
    switch (edge) {
    case ExpertMoveEdge::PrimaryToRam:
        CUDA_CHECK(cudaMemcpyAsync(to.host, device_pointer(from.address), bytes,
                                   cudaMemcpyDeviceToHost, movement));
        return record(std::array{movement});
    case ExpertMoveEdge::RamToPrimary:
        CUDA_CHECK(cudaStreamWaitEvent(movement, committed_.get(), 0));
        if (resources_.poison_freed) {
            CUDA_CHECK(cudaMemsetAsync(device_pointer(to.address), 0xFF, bytes, movement));
        }
        CUDA_CHECK(cudaMemcpyAsync(device_pointer(to.address), from.host, bytes,
                                   cudaMemcpyHostToDevice, movement));
        return record(std::array{movement});
    case ExpertMoveEdge::HelperToRam:
        return track(resources_.helper->begin_bank_copy(ExpertHelper::BankCopy::ToHost,
                                                        from.address, to.host, bytes));
    case ExpertMoveEdge::RamToHelper:
        return track(resources_.helper->begin_bank_copy(ExpertHelper::BankCopy::ToBank, to.address,
                                                        from.host, bytes));
    }
    throw std::logic_error("ExpertMovementCudaHip: unknown edge");
}

std::int32_t ExpertMovementCudaHip::x4_copies_in_flight() const {
    return resources_.helper->bulk_copies_in_flight();
}

bool ExpertMovementCudaHip::done(Ticket ticket) {
    const Work& entry = work(ticket);
    if (entry.bank) { return resources_.helper->bank_copy_done(*entry.bank); }
    for (const std::unique_ptr<CudaEvent>& event : entry.events) {
        if (!event_complete(event->get())) { return false; }
    }
    return true;
}

void ExpertMovementCudaHip::retire(Ticket ticket) {
    if (work_.erase(ticket) == 0) {
        throw std::logic_error("ExpertMovementCudaHip: retiring an unknown ticket");
    }
}

void ExpertMovementCudaHip::commit(std::span<const ExpertCommitEntry> entries,
                                   std::span<const Ticket> after, cudaStream_t stream) {
    for (const Ticket ticket : after) {
        for (const std::unique_ptr<CudaEvent>& event : work(ticket).events) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, event->get(), 0));
        }
    }
    resources_.residency->commit_moves(entries, stream);
    CUDA_CHECK(cudaEventRecord(committed_.get(), stream));
}

void ExpertMovementCudaHip::write_bank_entry(std::int32_t code, std::uint64_t entry,
                                             std::optional<Ticket> after) {
    std::optional<ExpertHelper::BankCopyId> copy;
    if (after) {
        copy = work(*after).bank;
        if (!copy) {
            throw std::logic_error("ExpertMovementCudaHip: a bank entry follows a non-x4 ticket");
        }
    }
    resources_.helper->write_bank_entry(code, entry, copy);
}

ExpertMovementDevice::Ticket ExpertMovementCudaHip::fence_host_readers(cudaStream_t stream) {
    return record(std::array{stream, resources_.fill_stream, resources_.copy_stream});
}

ExpertMovementDevice::Ticket ExpertMovementCudaHip::snapshot(cudaStream_t stream) {
    const Tensor slot_index = resources_.residency->cache().slot_index;
    CUDA_CHECK(cudaMemcpyAsync(slots_snapshot_.data(), slot_index.data, slots_snapshot_.size(),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(counts_snapshot_.data(), resources_.route_counts.data,
                               counts_snapshot_.size(), cudaMemcpyDeviceToHost, stream));
    return record(std::array{stream});
}

std::span<const std::int64_t> ExpertMovementCudaHip::snapshot_counts() const {
    return {static_cast<const std::int64_t*>(counts_snapshot_.data()),
            counts_snapshot_.size() / sizeof(std::int64_t)};
}

std::span<const std::int32_t> ExpertMovementCudaHip::snapshot_slots() const {
    return {static_cast<const std::int32_t*>(slots_snapshot_.data()),
            slots_snapshot_.size() / sizeof(std::int32_t)};
}

void ExpertMovementCudaHip::synchronize() noexcept {
    static_cast<void>(cudaStreamSynchronize(movement_stream_.get()));
}

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
