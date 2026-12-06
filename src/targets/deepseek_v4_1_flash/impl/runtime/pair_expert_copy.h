#pragma once

#include "targets/deepseek_v4_1_flash/impl/runtime/pair_residency.h"

#include "core/cuda_event.h"
#include "core/device.h"
#include "runtime/expert_offload/expert_helper_set.h"

#include <array>
#include <bitset>
#include <chrono>
#include <optional>
#include <span>

namespace ninfer::targets::deepseek_v4_1_flash {

class ExpertPlacement;

// Pair residency's hardware endpoint. Both helpers and the primary share one pinned staging
// record with flex; Program serializes their refills. No asynchronous work survives publication.
class PairExpertCopy final : public PairResidencyIo {
public:
    using ExpertDeviceRecordCopy = runtime::expert_offload::ExpertDeviceRecordCopy;

    PairExpertCopy(ExpertPlacement& placement, runtime::expert_offload::ExpertHelperSet& helpers,
                   const DeviceContext& device, std::span<const std::uint64_t> prior,
                   double half_life_lookups, std::uint64_t epoch_rounds);

    [[nodiscard]] bool sample_round() const noexcept;
    // One stamp set per bank in helper order, for Forward::set_round_stamps; owned by this object.
    [[nodiscard]] std::span<ExpertCudaRoundTimes> device_stamps() const noexcept;
    void enqueue_timing_readback();
    void note_round(runtime::expert_offload::RoundShape shape, bool sampled);
    [[nodiscard]] bool service(PairResidency::Boundary boundary, const DeviceBuffer& counts,
                               bool credit);

    [[nodiscard]] std::uint64_t rounds() const noexcept { return rounds_; }

    [[nodiscard]] std::uint64_t submitted_slices() const noexcept { return submitted_slices_; }

    void pause(PairResidency::Pause phase);
    void check_failure() const;

    void settle_for_teardown() noexcept;
    [[nodiscard]] std::int32_t verify();

    void read(const ExpertDeviceRecordCopy& copy, ReadFrom from, std::size_t offset,
              std::size_t bytes) override;
    void write(const ExpertDeviceRecordCopy& copy, std::size_t offset, std::size_t bytes) override;
    [[nodiscard]] bool poll() override;
    void wait() override;
    void verify(const ExpertDeviceRecordCopy& copy) override;
    [[nodiscard]] std::vector<PairRecord> snapshot() const override;
    void publish(std::vector<PairRecord> next) override;

private:
    void reset_timing() noexcept;

    struct Ticket {
        PairSide side;
        std::optional<runtime::expert_offload::ExpertHelper::BankCopyId> bank;
        bool writing;
        std::optional<std::chrono::steady_clock::time_point> cuda_deadline;
    };

    ExpertPlacement& placement_;
    runtime::expert_offload::ExpertHelperSet& helpers_;
    const DeviceContext& device_;
    std::span<std::byte> staging_;
    PinnedHostBuffer counts_;
    DeviceBuffer device_stamps_;
    PinnedHostBuffer stamps_;
    CudaEvent cuda_done_{cudaEventDisableTiming};
    std::optional<Ticket> ticket_;
    std::array<std::bitset<static_cast<std::size_t>(kLayers) * kExperts>, kPairSides> moved_{};
    PairResidency residency_;
    std::array<runtime::expert_offload::RoundEnds, kMaxExpertHelpers> ends_{};
    PairLayerBusyNs busy_{};

    struct PacketCounts {
        std::uint64_t empty = 0, single = 0;
    };

    std::array<std::array<PacketCounts, kMaxExpertHelpers>, kLayers> c1_packets_{};
    std::array<double, kMaxExpertHelpers> c1_fixed_sum_{};
    std::array<std::uint64_t, kMaxExpertHelpers> c1_fixed_samples_{};
    // The last qualified estimate by side survives resets of the observation window.
    std::array<std::optional<double>, kPairSides> c1_fixed_ns_{};
    std::uint64_t c1_rounds_ = 0;
    std::uint64_t epoch_rounds_;
    std::uint64_t rounds_ = 0, last_counts_ = 0, measured_ = 0, submitted_slices_ = 0;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
