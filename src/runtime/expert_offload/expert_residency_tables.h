#pragma once

// The device side of a durable expert residency that adaptive residency's executor
// (ExpertMovementCudaHip) changes: the tables and bitsets a family's expert Ops read, owned by the
// family's table owner (the MoE family: ExpertResidency; DeepSeek-V4.1-Flash: its
// ExpertPlacement). One implementation per family, not a plugin interface.

#include "core/tensor.h"
#include "runtime/expert_offload/expert_directory.h"

#include <cuda_runtime_api.h> // cudaStream_t

#include <cstddef>
#include <span>

namespace ninfer::runtime::expert_offload {

class ExpertResidencyTables {
public:
    // Most moves one commit_moves call takes.
    static constexpr std::size_t kMaxCommits = 64;

    ExpertResidencyTables()                                        = default;
    virtual ~ExpertResidencyTables()                               = default;
    ExpertResidencyTables(const ExpertResidencyTables&)            = delete;
    ExpertResidencyTables& operator=(const ExpertResidencyTables&) = delete;
    ExpertResidencyTables(ExpertResidencyTables&&)                 = delete;
    ExpertResidencyTables& operator=(ExpertResidencyTables&&)      = delete;

    // Applies committed moves (ExpertDirectory::commit results, distinct records, 1 to
    // kMaxCommits) on `stream`, a stream ordered after every round that read the old entries and
    // before every round that reads the new ones. Checks the pre-state against the device tables
    // or their authoritative host shadow and returns after the updates are visible on the device.
    // Throws ExpertMoveError on a mismatch, std::invalid_argument for an empty or oversized batch.
    virtual void commit_moves(std::span<const ExpertCommit> moves, cudaStream_t stream) = 0;

    // The flex cache's slot of every record (I32, one per record: >= 0 while a flex slot holds a
    // copy), or a tensor with null data for a family without one.
    [[nodiscard]] virtual Tensor flex_slot_index() const = 0;
};

} // namespace ninfer::runtime::expert_offload
