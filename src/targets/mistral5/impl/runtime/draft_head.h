#pragma once

// The device memory of the MTP draft head (MtpWeights::draft_head), which only draft steps read.
// The model keeps the head in mapped pinned host memory; this region holds the device copy those
// steps read, or, while the Program parks the drafter (runtime/generation/drafter_parking.h),
// routed-expert records in copy slots of the residency (expert_residency.h). On Nano it is 432 MiB,
// 136 records, and an upload takes about 8 ms.

#include "targets/mistral5/impl/config.h"
#include "targets/mistral5/impl/model_view.h"

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <span>
#include <vector>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

class DraftHead {
public:
    // Allocates the region, rounded up to whole records, without uploading `host`, the head in
    // device-mapped pinned host memory, which must outlive this object. Throws
    // std::invalid_argument for a weight without a payload and propagates allocation failures.
    explicit DraftHead(const Weight& host);

    // The head as draft steps read it. Its contents are the head's only between upload() and the
    // first write to slot_addresses() that follows.
    [[nodiscard]] const Weight& weight() const noexcept { return weight_; }

    // The region as disjoint, 256-byte aligned addresses of one routed-expert record each.
    [[nodiscard]] std::span<std::byte* const> slot_addresses() const noexcept { return slots_; }

    // Enqueues the copy of the head into the region on `stream`. The caller orders `stream` after
    // every earlier use of the region.
    void upload(cudaStream_t stream) const;

    [[nodiscard]] std::size_t bytes() const noexcept { return region_.bytes; }

private:
    const void* host_ = nullptr;
    DeviceBuffer region_;
    Weight weight_;
    std::vector<std::byte*> slots_;
};

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
