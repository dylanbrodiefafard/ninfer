#pragma once

#include "targets/deepseek_v4_1_flash/impl/runtime/flex_mirrors.h"

#include "core/cuda_event.h"
#include "runtime/expert_offload/expert_helper.h"

#include <variant>

namespace ninfer::runtime::expert_offload {
class ExpertHelperSet;
}

namespace ninfer::targets::deepseek_v4_1_flash {

class ExpertPlacement;

// A single host-staged IQ readback and CUDA fill. The set owns the registered staging and
// immutable helper banks. Program settles CUDA writes before destroying this endpoint and its
// backing. The set drains or retains its own HIP DMA backing.
class PrimaryFlexCopy final : public FlexMirrorIo {
public:
    PrimaryFlexCopy(ExpertPlacement& placement, runtime::expert_offload::ExpertHelperSet& helpers,
                    const DeviceContext& device);
    // Called by Program before destroying either backing allocation. On a failed drain, the
    // set retains staging and the caller must retain the destination KV pool.
    [[nodiscard]] bool settle_for_teardown() noexcept;

    void read(std::size_t record, std::size_t offset, std::size_t bytes) override;
    void write(std::byte* address, std::size_t offset, std::size_t bytes) override;
    [[nodiscard]] bool poll() override;
    void wait() override;
    void verify_staging(std::size_t record) override;
    void publish(std::span<const PrimaryMirrorEdit> edits) override;

    // The forward that produced this count snapshot has joined on the primary stream.
    void observe(const DeviceBuffer& route_counts);

    [[nodiscard]] std::uint64_t submitted_slices() const noexcept { return submitted_slices_; }

    // Read back every address/mask table and each published mirror's encoded bytes.
    [[nodiscard]] std::size_t verify() const;

private:
    struct HelperRead {
        runtime::expert_offload::ExpertHelperRole bank;
        runtime::expert_offload::ExpertHelper::BankCopyId ticket;
        std::size_t record, offset, bytes;
    };

    struct PrimaryWrite {};

    void require_idle() const;

    ExpertPlacement& placement_;
    runtime::expert_offload::ExpertHelperSet& helpers_;
    const DeviceContext& device_;
    std::span<std::byte> staging_;
    std::array<std::vector<std::uint64_t>, kMaxExpertHelpers> bank_shadow_;
    std::array<std::uint64_t, 2> staged_sums_{};
    std::uint64_t submitted_slices_ = 0;
    CudaEvent written_{cudaEventDisableTiming};
    std::variant<std::monostate, HelperRead, PrimaryWrite> ticket_;
    PinnedHostBuffer counts_;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
