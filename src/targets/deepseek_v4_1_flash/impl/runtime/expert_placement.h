#pragma once

// The static placement of the routed experts (plans/deepseek-v4.1-flash.md Sections 4.5, 7.3 and
// 7.4): every record has exactly one copy, in an RTX 5090 slot, in the bank of the one R9700
// expert helper, or in one pinned host tail that the 5090's expert Op reads through the device
// mapping. Without a helper (bring-up) the most looked-up records per byte fill the 5090 slots;
// with one, a solver over the speed model's rates balances the two GPUs' per-round expert time.
// The DSpark drafter's records, when the artifact carries them, all live in 5090 memory (Section
// 3.2: drafting needs no host or helper reads).

#include "targets/deepseek_v4_1_flash/impl/config.h"
#include "targets/deepseek_v4_1_flash/impl/load/model.h"

#include "core/arena.h"
#include "core/device.h"
#include "ninfer/ops/iq_clamped_experts.h"

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
#    include "runtime/expert_offload/expert_helper_set.h"
#    include "runtime/expert_offload/expert_model.h"
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::runtime::expert_offload {
class ExpertHelperSet;
}

namespace ninfer::targets::deepseek_v4_1_flash {

// Where one record lives.
enum class ExpertTier : std::uint8_t { Device, Helper, Host };

// The records of every tier: the plan alone, so it can be computed and checked on the host.
struct ExpertPlacementPlan {
    // tiers[layer * 192 + expert]
    std::vector<ExpertTier> tiers;
    std::uint64_t device_bytes = 0;
    std::uint64_t helper_bytes = 0;
    std::uint64_t host_bytes   = 0;
    std::array<std::int32_t, kLayers> device_records{};
    std::array<std::int32_t, kLayers> helper_records{};
};

/**
 * Bring-up placement, without a helper. Ranks every record by its compiled lookup count per
 * record byte (count descending; ties to the lower layer, then the lower expert) and admits
 * records to the device in rank order while their bytes fit `device_budget_bytes`; a record that
 * does not fit is skipped and later smaller records may still fit. Every other record goes to the
 * host tail. `counts` is [40 * 192] (runtime/expert_route_counts.h).
 */
[[nodiscard]] ExpertPlacementPlan plan_expert_placement(std::span<const std::uint64_t> counts,
                                                        std::uint64_t device_budget_bytes);

// The speed model's inputs of the helper placement (plan Section 7.1): the expert read rates of
// the 5090, the R9700 and the host tail (mapped reads over the 5090's link), the helper exchange's
// latency per layer and its link rate, the 5090's shared-expert time per round, and the decode
// rounds the placement serves, each a column count with its share of decode time.
struct HelperPlacementModel {
    struct Round {
        std::int32_t columns;
        double weight;
    };

    double device_bytes_per_second = 1.2e12;
    double helper_bytes_per_second = 0.45e12;
    double host_bytes_per_second   = 45e9;
    double exchange_seconds        = 30e-6;
    double link_bytes_per_second   = 6.5e9;
    double shared_expert_seconds   = 0.68e-3;
    std::array<Round, 4> rounds{{{1, 0.62}, {4, 0.22}, {8, 0.12}, {12, 0.04}}};
};

/**
 * One-helper placement. A record's lookup probability per column is q = 6 count / (the layer's
 * total count), and a round of C columns reads it with probability h(C) = 1 - (1 - q)^C (distinct
 * hits: a record is read once per round however many columns route to it). Every tier's busy time
 * per round is the bytes it reads, sum h(C) bytes, over its rate; the 5090's also counts the host
 * tail and the shared expert, the helper's the exchange of 40 layers and the link time of C
 * columns of 5,808 bytes up (the 5,760-byte A8 activation and 48 bytes of routes) and
 * 10,240 down per layer. The objective is the decode-share-weighted
 * sum over the model's rounds of the busier GPU's time.
 *
 *  1. The tail takes the records of lowest weighted hit probability (sum of weight h(C); ties to
 *     the higher index) until the rest fits device_budget_bytes + helper_budget_bytes.
 *  2. The rest, ranked by weighted hit probability (descending; ties to the lower index), splits
 *     into a hottest prefix and a coldest suffix on the 5090, which fill its budget, and the
 *     middle in the helper bank, which must fit the helper's budget. The prefix length minimizing
 *     the objective is chosen (the longest on a tie), so the 5090 holds the hottest records
 *     exactly while the helper is the busier GPU. When record granularity leaves no prefix
 *     length whose middle fits, the coldest resident record joins the tail and step 2 repeats.
 *
 * Throws std::invalid_argument when counts is not [40 * 192].
 */
[[nodiscard]] ExpertPlacementPlan
plan_helper_expert_placement(std::span<const std::uint64_t> counts,
                             std::uint64_t device_budget_bytes, std::uint64_t helper_budget_bytes,
                             const HelperPlacementModel& model = {});

// The placement's modelled per-round times of the weighted rounds: the 5090's and the helper's
// busy seconds and the round's share of lookups served by each tier.
struct HelperPlacementTimes {
    std::int32_t columns  = 0;
    double device_seconds = 0, helper_seconds = 0;
    double device_share = 0, helper_share = 0, host_share = 0;
};

[[nodiscard]] std::vector<HelperPlacementTimes>
model_helper_placement(const ExpertPlacementPlan& plan, std::span<const std::uint64_t> counts,
                       const HelperPlacementModel& model = {});

// The three durable owners in the bifurcated layout. No pinned tail or mirrors.
enum class PairExpertTier : std::uint8_t { Primary, Hot, Cold };

struct PairExpertPlacement {
    std::vector<PairExpertTier> tiers;    // [40, 192], layer-major
    std::array<std::uint64_t, 3> bytes{}; // by PairExpertTier
};

struct PairExpertPlacementModel {
    struct Helper {
        double read_bytes_per_second;
        double link_bytes_per_second;
        double exchange_seconds; // fixed per decode layer, excluding its wire time
    };

    double primary_read_bytes_per_second = 1.2e12;
    double primary_link_bytes_per_second = 26e9;    // CPU Gen5 x8, both mailboxes
    double shared_expert_seconds         = 0.68e-3; // per decode round
    Helper hot{0.45e12, 26e9, 30e-6};               // CPU Gen5 x8
    Helper cold{0.45e12, 6.5e9, 30e-6};             // chipset Gen4 x4
    std::array<HelperPlacementModel::Round, 4> rounds = HelperPlacementModel{}.rounds;
    double prefill_columns_per_decode_round           = 2.0; // upper bound before decode cap

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    // Use the independently resolved, qualified PCIe paths, with provisional effective payload
    // efficiency. The caller may replace these bounds with measured concurrent payload rates.
    [[nodiscard]] static PairExpertPlacementModel
    for_links(const PciLinkPath& primary, const ExpertHelperRoleAssignment& helpers);
#endif
};

/**
 * S10 two-helper placement with usable byte budgets in Primary, Hot, Cold order. Rank records
 * by the one-helper distinct-hit score, then seed with a P prefix and maximal P suffix and the
 * feasible global hot/cold cut minimizing the sum of per-layer critical paths. Prefill can
 * cost at most 1% of the fastest band's decode time. Equal costs keep the longest P prefix,
 * then the greatest hot-bank end. With P fixed, try adding cold suffixes per layer in marginal
 * cost/byte order (ties: first layer, then shortest extension), and accept only a feasible
 * split with lower combined cost and at least 6% lower modelled decode time than the band.
 * Throws std::invalid_argument for an invalid model/count shape or no feasible ranked seed.
 */
[[nodiscard]] PairExpertPlacement plan_iq_helper_pair(std::span<const std::uint64_t> counts,
                                                      const std::array<std::uint64_t, 3>& budgets,
                                                      const PairExpertPlacementModel& model = {});

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
// The expert-offload runtime's view of the routed experts: the IQ family with every layer's codec
// pair, and `counts` as the placement counts (borrowed).
[[nodiscard]] runtime::expert_offload::ExpertOffloadModel
expert_offload_model(std::span<const std::uint64_t> counts);
#endif

/**
 * The placed records and the per-layer address tables and local-expert bitsets the 5090's expert
 * Ops read. Construction allocates the device slots and the pinned host tail, then reads every
 * record once from the artifact (artifact::Reader::stream, direct I/O) into its placement: device
 * records through the pinned read slots and `device.load_stream`, host records by a host copy and
 * helper records, part by part (the gate|up plane, then the down plane), by the helper's upload
 * DMA from the same read slots (ExpertHelperSet::place registers them, and finish_upload verifies
 * every part's checksum). With the DSpark companion (files.dspark), its 3 x 64 MXFP4 records are
 * read the same way into one further device allocation outside the plan's budget
 * (dspark_bytes()). It returns after every copy has completed. Helper records need a
 * `helpers` set (std::invalid_argument otherwise). Throws artifact::ArtifactError on a file
 * mismatch and propagates I/O, allocation, CUDA and HIP failures. The tables, bitsets and
 * records are immutable afterwards; the object must outlive every enqueued expert Op that reads
 * them, and `helpers` must outlive the object.
 */
class ExpertPlacement {
public:
    // `counts` are the placement counts the helper's model view carries (expert_offload_model).
    ExpertPlacement(const ExpertRecordFiles& files, const ExpertPlacementPlan& plan,
                    DeviceContext& device,
                    runtime::expert_offload::ExpertHelperSet* helpers = nullptr,
                    std::span<const std::uint64_t> counts             = {});

    ExpertPlacement(const ExpertPlacement&)            = delete;
    ExpertPlacement& operator=(const ExpertPlacement&) = delete;

    // The layer's record table: device and host records' addresses, 0 for helper records (the
    // local bitset keeps the expert Op from reading them).
    [[nodiscard]] const ops::IqExpertTable& table(std::int32_t layer) const {
        return tables_.at(static_cast<std::size_t>(layer));
    }

    // The layer's local experts, I32 [6] U32 bit patterns (ops::kIqExpertMaskWords): the records
    // in a 5090 slot or the host tail.
    [[nodiscard]] Tensor local_experts(std::int32_t layer) const;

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
    // I64 [40 * 192 + 3 * 64]: record addresses, layer-major, then the DSpark stages'; U32
    // [40, 8]: local-expert bitsets, six words per layer at a 32-byte stride.
    DeviceBuffer addresses_;
    DeviceBuffer local_experts_;
    std::array<ops::IqExpertTable, kLayers> tables_{};
    std::optional<std::array<ops::IqExpertTable, kDsparkStages>> dspark_tables_;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
