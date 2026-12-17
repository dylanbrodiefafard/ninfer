#pragma once

#include "targets/deepseek_v4_1_flash/impl/config.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/expert_helper_pci.h"
#include "runtime/expert_offload/round_timing.h"

#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <ostream>
#include <span>
#include <vector>

namespace ninfer::runtime::expert_offload {
class ExpertHelperSet;
}

namespace ninfer::targets::deepseek_v4_1_flash {

class ExpertPlacement;
class Forward;

// Optional diagnostics of joined helper rounds. The Program owns this before capturing its
// graphs and destroys it after them. It brackets the forward (not prefill, CPU ingress, or
// sampled-token readback) on the primary stream, and settles before any residency commits.
class DecodeRoundTiming {
public:
    // Null unless NINFER_DEEPSEEK_ROUND_TIMING is set to the number of forwards to skip
    // or to "attribution" (all forwards, with per-round routes on a static pair).
    // A malformed value throws std::invalid_argument; device allocation errors propagate.
    [[nodiscard]] static std::unique_ptr<DecodeRoundTiming>
    from_environment(const DeviceContext& device, std::int32_t max_columns, std::size_t banks);

    [[nodiscard]] static bool attribution_enabled() noexcept;

    [[nodiscard]] std::span<ExpertCudaRoundTimes> device_stamps() const noexcept {
        return {static_cast<ExpertCudaRoundTimes*>(device_stamps_.p), bank_count_};
    }

    // Returns true for a measured round, which must enqueue its readback and settle once.
    [[nodiscard]] bool begin();
    // Throws std::logic_error if columns is outside the allocated readback capacity.
    void enqueue_readback(const Forward& forward, std::int32_t columns, cudaStream_t stream);
    // Requires the primary and all helper banks to have joined, with the executed placement live.
    void settle(runtime::expert_offload::RoundShape shape,
                const runtime::expert_offload::ExpertHelperSet& helpers,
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

    struct BankTiming {
        runtime::expert_offload::RoundEnds ends;
        runtime::expert_offload::RoundTimingLedger ledger;
    };

    // Per-round CUDA spans, in 10-us bins. The last bin includes all samples >= 20 ms.
    static constexpr std::uint64_t kBinNs     = 10'000;
    static constexpr std::size_t kOverflowBin = 2'000;

    struct PairLatency {
        std::array<std::array<std::uint64_t, kOverflowBin + 1>, 3> bins{};
        std::uint64_t valid   = 0;
        std::uint64_t invalid = 0;
    };

    void collect_pair_latency(runtime::expert_offload::RoundShape shape,
                              std::span<const ExpertCudaRoundTimes, 2> stamps);

    struct AttributedRound {
        runtime::expert_offload::RoundShape shape;
        float forward_ms;
        std::array<double, kMaxExpertHelpers> wait_us;
        runtime::expert_offload::TailDemand tail;
        // Executed side (primary, Hot, Cold), including helper-mode padding routes.
        std::array<std::array<std::bitset<kExperts>, 3>, kLayers> layers;
    };

    void attribute(AttributedRound& round, std::span<const std::int32_t> routes,
                   const runtime::expert_offload::ExpertHelperSet& helpers) const;

    DecodeRoundTiming(const DeviceContext& device, std::int32_t max_columns, std::uint64_t skip,
                      std::size_t banks, bool attribution);

    const std::int32_t max_columns_;
    const std::size_t bank_count_;
    std::uint64_t skip_;
    const bool attribution_;
    std::vector<AttributedRound> attributed_;
    CudaEventTimer timer_;
    DeviceBuffer device_stamps_;
    PinnedHostBuffer stamps_, routes_;
    std::array<BankTiming, kMaxExpertHelpers> banks_;
    std::map<runtime::expert_offload::RoundShape, TailStats> tail_stats_;
    std::map<runtime::expert_offload::RoundShape, PairLatency> pair_latency_;
    std::uint64_t pair_last_acquire_ns_ = 0;
    // Most recent measured decode/verify round that looked up this record while it was in RAM.
    std::array<std::uint64_t, static_cast<std::size_t>(kLayers) * kExperts> last_tail_round_{};
    std::uint64_t round_ = 0;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
