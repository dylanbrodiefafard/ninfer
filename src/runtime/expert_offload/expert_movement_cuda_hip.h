#pragma once

// The device work of adaptive expert residency's executor on the RTX 5090 and the R9700
// (docs/maintainer/qwen3.8-flash-next-adaptive-residency.md §17.3, §17.5): Gen5 record copies on
// a CUDA movement stream, x4 record copies and bank-table entries through the hot ExpertHelper
// (when the Program has one), the table commits through the family's ExpertResidencyTables,
// CUDA-event fences on the streams that read mapped host records, and the epoch snapshots.
// Compiled with the HIP expert helper.

#include "core/cuda_event.h"
#include "runtime/expert_offload/expert_helper.h"
#include "runtime/expert_offload/expert_helper_set.h"
#include "runtime/expert_offload/expert_movement.h"
#include "runtime/expert_offload/expert_residency_tables.h"

#include "core/arena.h"
#include "core/hip_device.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::runtime::expert_offload {

class ExpertMovementCudaHip final : public ExpertMovementDevice {
public:
    // The Program-owned resources. tables holds the tables the commits write and the flex
    // cache's slot_index, if any; it outlives every call but not this object, whose destructor
    // does not touch it. helpers, null for a Program without a helper (no H records, so no x4
    // edge or bank entry is ever asked for), holds the banks and the x4 streams and has
    // registered the RAM pool with HIP (ExpertHelperSet::register_ram_pool); it outlives this
    // object. The bank copies use the hot helper, the one whose bank the residency directory
    // names. route_counts is the Forward's lifetime decode/verification lookup table (I64, one
    // per record in record code order); fill_stream and copy_stream (null where the family has
    // none) are the streams besides the service stream that copy from mapped host records.
    // poison_freed fills a P slot with 0xFF bytes before a copy reuses it.
    struct Resources {
        ExpertResidencyTables* tables = nullptr;
        ExpertHelperSet* helpers      = nullptr;
        Tensor route_counts;
        cudaStream_t fill_stream = nullptr;
        cudaStream_t copy_stream = nullptr;
        bool poison_freed        = false;
    };

    // Throws std::invalid_argument for incomplete resources.
    explicit ExpertMovementCudaHip(Resources resources);
    // Synchronizes the movement stream and drains every helper's x4 copies; when a drain fails (a
    // HIP error or an expired deadline) an R9700 may still copy into or out of the RAM pool, so it
    // has the helper set retain its helpers, its registrations and the pool's memory
    // (ExpertHelperSet::retain_on_teardown). Without a helper only the movement stream is
    // synchronized.
    ~ExpertMovementCudaHip() override;
    ExpertMovementCudaHip(const ExpertMovementCudaHip&)            = delete;
    ExpertMovementCudaHip& operator=(const ExpertMovementCudaHip&) = delete;
    ExpertMovementCudaHip(ExpertMovementCudaHip&&)                 = delete;
    ExpertMovementCudaHip& operator=(ExpertMovementCudaHip&&)      = delete;

    [[nodiscard]] Ticket copy(ExpertMoveEdge edge, const ExpertSlot& from, const ExpertSlot& to,
                              std::size_t bytes) override;
    [[nodiscard]] std::int32_t x4_copies_in_flight() const override;
    [[nodiscard]] bool done(Ticket ticket) override;
    void retire(Ticket ticket) override;
    void commit(std::span<const ExpertCommit> moves, std::span<const Ticket> after,
                cudaStream_t stream) override;
    void write_bank_entry(std::int32_t code, std::uint64_t bank_address,
                          std::optional<Ticket> after) override;
    [[nodiscard]] Ticket fence_host_readers(cudaStream_t stream) override;
    [[nodiscard]] Ticket snapshot(cudaStream_t stream) override;
    [[nodiscard]] std::span<const std::int64_t> snapshot_counts() const override;
    [[nodiscard]] std::span<const std::int32_t> snapshot_slots() const override;
    void synchronize() noexcept override;

private:
    // A ticket's work: CUDA events recorded after it (one per stream it spans), or an x4 copy.
    struct Work {
        std::vector<std::unique_ptr<CudaEvent>> events;
        std::optional<ExpertHelper::BankCopyId> bank;
    };

    [[nodiscard]] Ticket record(std::span<const cudaStream_t> streams);
    // The hot helper; std::logic_error without one.
    [[nodiscard]] ExpertHelper& helper() const;
    [[nodiscard]] Ticket track(ExpertHelper::BankCopyId bank);
    [[nodiscard]] Work& work(Ticket ticket);

    Resources resources_;
    CudaStream movement_stream_;
    std::map<Ticket, Work> work_;
    std::uint64_t next_ticket_ = 0;
    // Recorded on the service stream after every commit; a copy into a P slot waits on it.
    CudaEvent committed_{cudaEventDisableTiming};
    PinnedHostBuffer counts_snapshot_;
    // The slot_index snapshot of slot_records_ entries (0 without a flex cache; the buffer then
    // holds one unused byte).
    PinnedHostBuffer slots_snapshot_;
    std::size_t slot_records_ = 0;
};

} // namespace ninfer::runtime::expert_offload
