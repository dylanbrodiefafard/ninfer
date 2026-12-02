#pragma once

#include "targets/deepseek_v4_1_flash/impl/config.h"

#include "core/arena.h"
#include "core/device.h"
#include "runtime/expert_offload/round_timing.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <ostream>

namespace ninfer::runtime::expert_offload {
class ExpertHelper;
}

namespace ninfer::targets::deepseek_v4_1_flash {

class ExpertPlacement;
class Forward;

// Optional diagnostics of joined helper rounds. The Program owns this before capturing its
// graphs and destroys it after them. It brackets the forward (not prefill, CPU ingress, or
// sampled-token readback) on the primary stream, and settles before any residency commits.
class DecodeRoundTiming {
public:
    // Null unless NINFER_DEEPSEEK_ROUND_TIMING is set to the number of forwards to skip.
    // A malformed value throws std::invalid_argument; device allocation errors propagate.
    [[nodiscard]] static std::unique_ptr<DecodeRoundTiming>
    from_environment(const DeviceContext& device, std::int32_t max_columns);

    [[nodiscard]] ExpertCudaRoundTimes* device_stamps() const noexcept {
        return static_cast<ExpertCudaRoundTimes*>(device_stamps_.p);
    }

    // Returns true for a measured round, which must enqueue its readback and settle once.
    [[nodiscard]] bool begin();
    // Throws std::logic_error if columns is outside the allocated readback capacity.
    void enqueue_readback(const Forward& forward, std::int32_t columns, cudaStream_t stream);
    // Requires both devices to have joined the round and the executed placement to be live.
    void settle(runtime::expert_offload::RoundShape shape,
                const runtime::expert_offload::ExpertHelper& helper,
                const ExpertPlacement& experts);
    void write_report(std::ostream& out) const;

private:
    static constexpr std::array<std::uint64_t, 4> kReuseWindows{1, 4, 16, 64};

    struct LayerGroup {
        std::uint64_t samples = 0;
        std::uint64_t lookups = 0;
        double local_us       = 0.0;
        double wait_us        = 0.0;
    };

    struct TailStats {
        // Per layer, grouped by whether the local branch read at least one mapped record.
        std::array<LayerGroup, kLayers> resident{}, mapped{};
        std::uint64_t zero_tail_rounds = 0;
        double zero_tail_us            = 0.0;
        std::uint64_t reuse_lookups    = 0;
        std::array<std::uint64_t, kReuseWindows.size()> reused{};
    };

    DecodeRoundTiming(const DeviceContext& device, std::int32_t max_columns, std::uint64_t skip);

    const std::int32_t max_columns_;
    std::uint64_t skip_;
    CudaEventTimer timer_;
    DeviceBuffer device_stamps_;
    PinnedHostBuffer stamps_, routes_;
    runtime::expert_offload::RoundEnds ends_;
    runtime::expert_offload::RoundTimingLedger ledger_;
    std::map<runtime::expert_offload::RoundShape, TailStats> tail_stats_;
    // Most recent measured decode/verify round that looked up this record while it was in RAM.
    std::array<std::uint64_t, static_cast<std::size_t>(kLayers) * kExperts> last_tail_round_{};
    std::uint64_t round_ = 0;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
