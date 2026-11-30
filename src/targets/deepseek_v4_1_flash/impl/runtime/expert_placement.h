#pragma once

// The static bring-up placement of the routed experts (plans/deepseek-v4.1-flash.md Section 4.5):
// the most looked-up records per byte in RTX 5090 slots, every other record in one pinned host
// tail that the expert Op reads through the device mapping. Each record has exactly one copy. The
// DSpark drafter's records, when the artifact carries them, all live in device memory (Section
// 3.2: drafting needs no host or helper reads).

#include "targets/deepseek_v4_1_flash/impl/config.h"
#include "targets/deepseek_v4_1_flash/impl/load/model.h"

#include "core/arena.h"
#include "core/device.h"
#include "ninfer/ops/iq_clamped_experts.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash {

// Which records go to the device: the plan alone, so it can be computed and checked on the host.
struct ExpertPlacementPlan {
    // device[layer * 192 + expert]
    std::vector<bool> device;
    std::uint64_t device_bytes = 0;
    std::uint64_t host_bytes   = 0;
    std::array<std::int32_t, kLayers> device_records{};
};

/**
 * Ranks every record by its compiled lookup count per record byte (count descending; ties to the
 * lower layer, then the lower expert) and admits records to the device in rank order while their
 * bytes fit `device_budget_bytes`; a record that does not fit is skipped and later smaller records
 * may still fit. `counts` is [40 * 192] (runtime/expert_route_counts.h).
 */
[[nodiscard]] ExpertPlacementPlan plan_expert_placement(std::span<const std::uint64_t> counts,
                                                        std::uint64_t device_budget_bytes);

/**
 * The placed records and the per-layer address tables the expert Op reads. Construction
 * allocates the device slots and the pinned host tail, then reads every record once from the
 * artifact (artifact::Reader::stream, direct I/O) into its placement: device records through the
 * pinned read slots and `device.load_stream`, host records by a host copy. It returns after every
 * copy has completed. With the DSpark companion (files.dspark), its 3 x 64 MXFP4 records are read
 * the same way into one further device allocation outside the plan's budget (dspark_bytes()).
 * Throws artifact::ArtifactError on a file mismatch and propagates I/O,
 * allocation and CUDA failures. The tables and records are immutable afterwards; the object
 * must outlive every enqueued expert Op that reads them.
 */
class ExpertPlacement {
public:
    ExpertPlacement(const ExpertRecordFiles& files, const ExpertPlacementPlan& plan,
                    DeviceContext& device);

    ExpertPlacement(const ExpertPlacement&)            = delete;
    ExpertPlacement& operator=(const ExpertPlacement&) = delete;

    [[nodiscard]] const ops::IqExpertTable& table(std::int32_t layer) const {
        return tables_.at(static_cast<std::size_t>(layer));
    }

    [[nodiscard]] const ExpertPlacementPlan& plan() const noexcept { return plan_; }

    // The DSpark stage's table (Dspark routing); std::logic_error without the companion.
    [[nodiscard]] const ops::IqExpertTable& dspark_table(std::int32_t stage) const;

    // Device bytes the DSpark records take (0 without the companion).
    [[nodiscard]] static std::uint64_t dspark_bytes(const ExpertRecordFiles& files) noexcept;

private:
    ExpertPlacementPlan plan_;
    DeviceBuffer device_records_;
    DeviceBuffer dspark_records_;
    std::unique_ptr<PinnedHostBuffer> host_records_;
    // I64 [40 * 192 + 3 * 64]: record addresses, layer-major, then the DSpark stages'.
    DeviceBuffer addresses_;
    std::array<ops::IqExpertTable, kLayers> tables_{};
    std::optional<std::array<ops::IqExpertTable, kDsparkStages>> dspark_tables_;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
