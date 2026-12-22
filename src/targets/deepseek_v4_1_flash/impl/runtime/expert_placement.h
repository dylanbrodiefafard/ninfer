#pragma once

// Every routed record has one durable owner: a primary slot, helper bank, or pinned host tail.
// A pair has no host tail. Static mirrors can copy any other GPU; adaptive helper mirrors
// copy the peer. The adaptive pair
// rotates same-class spares and publishes durable and mirror tables at settled boundaries.
// The DSpark drafter's records, when the artifact carries them, all live in 5090 memory (Section
// 3.2: drafting needs no host or helper reads) and stay outside residency. With adaptive residency
// (Section 4.5, --expert-residency adaptive) the placement is also the IQ family's durable
// residency: an ExpertDirectory over the 5090 slots, the helper bank and the host tail plus a
// pinned slack, whose committed moves rewrite the 5090's record table and local bitsets.

#include "targets/deepseek_v4_1_flash/impl/config.h"
#include "targets/deepseek_v4_1_flash/impl/load/model.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/pair_balance.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/expert_helper_pci.h"
#include "ninfer/ops/iq_clamped_experts.h"
#include "ninfer/ops/iq_expert_partition.h"
#include "runtime/expert_offload/expert_directory.h"
#include "runtime/expert_offload/expert_residency_tables.h"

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
#include <variant>
#include <vector>

namespace ninfer::runtime::expert_offload {
class ExpertHelperSet;
enum class ExpertHelperRole : std::uint8_t;
} // namespace ninfer::runtime::expert_offload

namespace ninfer::targets::deepseek_v4_1_flash {

// One helper column: A8 codes and FP32 scales, six IDs and weights, and the BF16 response.
inline constexpr std::int64_t kIqHelperColumnWireBytes =
    std::int64_t{kHidden} + std::int64_t{kHidden / 32} * 4 + std::int64_t{2} * 4 * kRoutes +
    std::int64_t{2} * kHidden;

class State;
class FlexMirrors;
struct PrimaryMirrorEdit;

// The routed records' classes (runtime::expert_offload::ExpertRecordClass): the eight layer codec
// pairs, so a record trades slots only with a record of its own codec pair and byte size.
inline constexpr std::array<ops::IqExpertCodecPair, 8> kExpertClassPairs{{
    {ops::IqExpertCodec::Iq1M, ops::IqExpertCodec::Iq1M},
    {ops::IqExpertCodec::Iq1M, ops::IqExpertCodec::Iq2Xxs},
    {ops::IqExpertCodec::Iq2Xxs, ops::IqExpertCodec::Iq1M},
    {ops::IqExpertCodec::Iq2Xxs, ops::IqExpertCodec::Iq2Xxs},
    {ops::IqExpertCodec::Iq2Xs, ops::IqExpertCodec::Iq1M},
    {ops::IqExpertCodec::Iq2Xxs, ops::IqExpertCodec::Iq2Xs},
    {ops::IqExpertCodec::Iq2Xs, ops::IqExpertCodec::Iq2Xxs},
    {ops::IqExpertCodec::Iq2Xs, ops::IqExpertCodec::Iq2Xs},
}};

// The record class of a layer's records: the index of its codec pair in kExpertClassPairs.
[[nodiscard]] runtime::expert_offload::ExpertRecordClass expert_record_class(std::int32_t layer);

// Empty host slots per class that adaptive residency adds to the host pool (one pinned chunk):
// each exchange in flight holds at most one (DeepSeek plans no P <-> H exchange), and a freed slot
// waits for its fence, so four cover the in-flight limits.
inline constexpr std::int32_t kExpertRamSlackSlots = 4;

// Where one record lives.
enum class ExpertTier : std::uint8_t { Device, Helper, Host, ColdHelper };

// The records of every tier: the plan alone, so it can be computed and checked on the host.
struct ExpertPlacementPlan {
    // Layer-major in the selected router's active-row order.
    std::vector<ExpertTier> tiers;
    // Optional upload-only peer mirrors, indexed by destination bank, then record code.
    std::array<std::vector<bool>, kMaxExpertHelpers> mirrors;
    std::array<std::uint64_t, kMaxExpertHelpers> mirror_bytes{};
    std::uint64_t device_bytes      = 0;
    std::uint64_t helper_bytes      = 0;
    std::uint64_t host_bytes        = 0;
    std::uint64_t cold_helper_bytes = 0;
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
 * total count), and a round of C columns routes to it with probability h(C) = 1 - (1 - q)^C.
 * The model charges one record per hit, regardless of assignments or jobs. Every tier's busy time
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

// The three durable owners of the pair. Mirrors do not change this ownership.
enum class PairExpertTier : std::uint8_t { Primary, Hot, Cold };

enum class ExpertPairPlacementMode : std::uint8_t {
    RankedBand,
    Interleaved,
    SymmetricMirrors,
    RankedMirrors,
    LayerBalanced,
};

// Whether the mode fills the helpers' remaining space with copies ranked by relieved service.
[[nodiscard]] constexpr bool stocks_ranked_mirrors(ExpertPairPlacementMode mode) noexcept {
    return mode == ExpertPairPlacementMode::RankedMirrors ||
           mode == ExpertPairPlacementMode::LayerBalanced;
}

struct PairExpertPlacement {
    std::vector<PairExpertTier> tiers;    // [40, 192], layer-major
    std::array<std::uint64_t, 3> bytes{}; // durable bytes by PairExpertTier
    std::array<std::vector<bool>, kMaxExpertHelpers> mirrors;
    std::array<std::uint64_t, kMaxExpertHelpers> mirror_bytes{};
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
    // Incremental cost per device launch, paid whether or not the round routes to the kernel. On
    // the R9700 an eligible but unrouted codec, two launches, added 4.6 us to a call of 4 tokens
    // and 5.1 us to one of 8 (2026-12-21). The 5090 value is provisional.
    std::array<double, 3> mixed_projection_launch_seconds{1e-6, 2.5e-6, 2.5e-6};
    // The mixed helper launches a merge and, only for decode/verify, a completion publisher; the
    // pair added 3.2 us at 4 tokens and 3.9 us at 8 over the homogeneous schedule.
    std::array<double, 2> mixed_helper_epilogue_launch_seconds{1.8e-6, 1.8e-6};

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
 * Interleaved modes keep the ranked seed's primary set and assign remote records in rank
 * order to the less occupied fitting bank (ties to Hot). SymmetricMirrors seeds peer-only
 * copies for movement. RankedMirrors keeps the link-aware durable assignment for prefill
 * and packs copies of nonlocal records by their expected source service per encoded byte.
 * LayerBalanced also keeps the seed's primary set and packs the same kind of copies, but gives
 * each remote record, in rank order, to the fitting bank with the lower resulting expected busy
 * time in the record's layer (reads, reached exchanges and wire at each helper's rates; ties to
 * Hot). It fits whenever the banks' budgets exceed the remote records' bytes by at least the
 * largest record.
 * Throws std::invalid_argument for an invalid model/count shape or infeasible placement.
 */
[[nodiscard]] PairExpertPlacement
plan_iq_helper_pair(std::span<const std::uint64_t> counts,
                    const std::array<std::uint64_t, 3>& budgets,
                    const PairExpertPlacementModel& model = {},
                    ExpertPairPlacementMode mode          = ExpertPairPlacementMode::RankedBand);

// The primary budget and the pair's link model are known before registration. A pair samples
// its bank budgets only after the upload pool has been registered on both devices.
// P5-only placement input. A same-content legacy/marked comparison fixes exact router-row
// assignment, not just matching capacities. Startup recomputes the complete byte ledger.
struct ExpertPairAssignment {
    std::vector<PairExpertTier> owners;
    std::array<std::vector<bool>, kMaxExpertHelpers> mirrors;
};

struct ExpertHelperStartup {
    std::uint64_t primary_budget_bytes;
    PairExpertPlacementModel pair_model;
    ExpertPairPlacementMode mode;
    std::uint64_t helper_margin_bytes; // usable_bank_bytes
    std::optional<DeepSeekExpertPairBudget> fixed_budget;
    const ExpertPairAssignment* pinned = nullptr;
};

[[nodiscard]] ExpertPlacementPlan make_expert_placement_plan(const PairExpertPlacement& pair);

// The exact host-side inputs to startup's address tables, route masks and upload dispatch.
// The primary and each bank pack their own records in layer-major order. Remote records leave
// zero entries in the primary address table. Helper masks exclude all other tiers, including
// the peer bank; prefill request indices are dense per bank and absent on unowned layers.
struct ExpertOwnership {
    static constexpr auto kMaskStrideWords = ops::kIqPairMaskStrideWords;
    using Masks                            = std::array<std::uint32_t, kLayers * kMaskStrideWords>;
    using Eligibility =
        std::array<std::uint32_t, kLayers * kMaskStrideWords * ops::kIqPairEligibilityPlanes>;

    struct Bank {
        std::vector<bool> durable;
        Masks excluded{};
        std::array<bool, kLayers> prefill_layers{};
    };

    std::vector<std::uint64_t> offsets;
    Masks local{};
    Eligibility eligibility{};
    std::array<Bank, kMaxExpertHelpers> banks;
};

enum class LayerSpan : std::uint8_t { All, Encoder, Decoder };

// Bank-local request sequences, indexed by span and absolute model layer. A phase never
// depends on which columns route to the bank or on the presence of mirror copies.
struct PrefillSchedule {
    static constexpr std::int32_t kNoRequest = -1;
    std::array<std::array<std::int32_t, kLayers>, kMaxExpertHelpers> requests{};
    std::array<std::uint32_t, kMaxExpertHelpers> counts{};

    bool operator==(const PrefillSchedule&) const = default;
};

[[nodiscard]] std::array<PrefillSchedule, 3> prefill_schedules(const ExpertOwnership& ownership);

// Price all active rows together, including extras, in primary/Hot/Cold order. Counts are
// in the bound router's compact order. Reserve the Hot mirror floor before searching for a
// no-tail durable cut, then stock mirrors from remaining helper space. Throws if unfunded.
// Records that ExpertRecordFiles::primary_only names stay on the primary. A typed inventory prices
// every record by both planes' codecs on each GPU and by the launches its codecs open there, and a
// final pass applies each layer's best move or exchange: between the helpers only for
// LayerBalanced, which keeps the primary's records.
//
// A helper pays an added codec's launches in every round once a layer has one of its planes there,
// which costs more than a rarely routed record or two save. Records with a codec that no layer uses
// by default (MXFP4, MXB3) therefore leave the primary only in the layers with the most idle bytes
// of them, in as many layers as make the modelled decode round shortest.
[[nodiscard]] ExpertPlacementPlan
plan_decomp_placement(const ExpertRecordFiles& files, std::span<const std::uint64_t> counts,
                      const std::array<std::uint64_t, 3>& budgets,
                      const PairExpertPlacementModel& model,
                      ExpertPairPlacementMode mode = ExpertPairPlacementMode::RankedMirrors);

// The placement model's critical-path time of a decode round, weighted over the model's rounds, and
// of a prefill column, for the durable owners of a decomp plan. Copies are not modelled.
struct PairPlacementTimes {
    double decode_seconds             = 0;
    double prefill_seconds_per_column = 0;
};

[[nodiscard]] PairPlacementTimes model_decomp_placement(const ExpertRecordFiles& files,
                                                        const ExpertPlacementPlan& plan,
                                                        std::span<const std::uint64_t> counts,
                                                        const PairExpertPlacementModel& model);

// Every selected durable record, mirror and the Hot mirror floor must fit the usable budgets.
void require_profile_capacity(const ExpertPlacementPlan& plan,
                              const std::array<std::uint64_t, 3>& budgets, std::string_view profile,
                              std::uint64_t hot_mirror_min_bytes);

[[nodiscard]] ExpertOwnership expert_ownership(const ExpertPlacementPlan& plan,
                                               std::size_t helper_count,
                                               const ExpertRecordFiles* files = nullptr);

// The file ranges startup streams, in one pass, and where each plane goes. A range holds the planes
// of consecutive physical slots; plane j of range i belongs to record runs[i].slots[j], counted in
// compact active-row order with the DSpark stages' records after the target's. A down plane starts
// `down_offset` bytes into its record.
struct ExpertUploadPlan {
    struct Run {
        std::vector<std::size_t> slots;
        std::size_t down_offset;
        bool down;
    };

    std::vector<Run> runs;
    std::vector<artifact::StreamRange> ranges;
    ExpertOwnership::Masks native{}; // rows with both planes MXFP4
    std::array<bool, kLayers> has_native{};
};

[[nodiscard]] ExpertUploadPlan plan_expert_upload(const ExpertRecordFiles& files);

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
// What a typed inventory's Ops read beside the record addresses: per router row, at a stride of
// kWideRouterStride rows per layer, the codec tag and the read service on Primary, Hot and Cold;
// and per layer the primary's schedule with its launch bounds, and the round cost without its
// device pointer.
struct MixedDispatch {
    struct Layer {
        bool mixed  = false;
        bool native = false;           // the primary owns whole MXFP4 records
        ops::IqExpertCodecPair codecs; // of the homogeneous schedule
        ops::IqCodecCounts gate_up{}, down{};
        ops::IqPairRoundCost cost{};
    };

    ops::IqCodecSlots slots; // of tags
    std::vector<std::int32_t> tags;
    std::vector<std::uint32_t> service_ns;
    std::array<Layer, kLayers> layers{};
};

[[nodiscard]] MixedDispatch plan_mixed_dispatch(const ExpertRecordFiles& files,
                                                const ExpertPlacementPlan& plan,
                                                const PairExpertPlacementModel& model);

// The expert-offload runtime's view of the routed experts: the IQ family with every layer's codec
// pair, and `counts` as the placement counts (borrowed).
[[nodiscard]] runtime::expert_offload::ExpertOffloadModel
expert_offload_model(std::span<const std::uint64_t> counts,
                     const ExpertRecordFiles* files = nullptr);

// IQ bank budget less `margin_bytes` of free VRAM that stays unallocated; throws if the helper
// reserve does not fit. ExpertHelper bounds the one contiguous bank allocation separately.
[[nodiscard]] std::uint64_t
usable_bank_bytes(const std::optional<runtime::expert_offload::ExpertBankBudget>& bank,
                  std::uint64_t margin_bytes);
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
 * mismatch and propagates I/O, allocation, CUDA and HIP failures.
 *
 * Durable tables are immutable with static residency; optional flex publishes only primary
 * copies. Adaptive residency computes startup checksums. Interim layouts allocate pinned slack
 * and use commit_moves; an adaptive pair allocates unpublished class spares and uses publish_pair.
 * The object must outlive every enqueued expert Op. A helper set that registers ram_chunks()
 * must unregister them before destruction or retain the backing if it cannot be drained.
 */
class ExpertPlacement final : public runtime::expert_offload::ExpertResidencyTables {
public:
    // An ExpertHelperStartup requests planning from the supplied set's usable budgets.
    // `counts` are the placement counts the helper model view carries (expert_offload_model).
    ExpertPlacement(const ExpertRecordFiles& files,
                    std::variant<ExpertPlacementPlan, ExpertHelperStartup> placement,
                    DeviceContext& device, runtime::expert_offload::ExpertResidencyMode residency,
                    runtime::expert_offload::ExpertHelperSet* helpers = nullptr,
                    std::span<const std::uint64_t> counts             = {},
                    std::size_t registration_reserve_bytes = 0, const State* flex_pool = nullptr);
    // Keeps the host pool's memory when release_on_teardown was called.
    ~ExpertPlacement() override;

    // The layer's record table: device and host records' addresses, 0 for helper records (the
    // local bitset keeps the expert Op from reading them).
    // Per-layer tables use the 320-row allocation stride to align every captured view.
    static constexpr std::size_t kMixedMetadataRows = std::size_t{kLayers} * kWideRouterStride;
    static constexpr std::size_t kMixedMetadataBytes =
        kMixedMetadataRows * 4 * sizeof(std::uint32_t);

    [[nodiscard]] bool mixed_inventory() const noexcept { return row_codecs_.p != nullptr; }

    [[nodiscard]] const ops::IqExpertTable& table(std::int32_t layer) const {
        return tables_.at(static_cast<std::size_t>(layer));
    }

    // The layer's local experts, I32 [10] U32 bit patterns (ops::kIqExpertMaskWords): the records
    // in a 5090 slot or the host tail.
    [[nodiscard]] Tensor local_experts(std::int32_t layer) const;

    // IQ partition selection excludes these experts from this helper. Pair-only, role order.
    [[nodiscard]] Tensor helper_excluded(std::size_t bank, std::int32_t layer) const;

    // Stable device address of the layer's durable and mirror masks; the primary-copy plane
    // changes only at settled boundaries. Absent when dispatch needs no mirror support.
    [[nodiscard]] Tensor mirror_eligibility(std::int32_t layer) const;

    // A durable-only round can skip the mirror partition entirely.
    [[nodiscard]] bool has_active_mirrors() const noexcept;

    [[nodiscard]] const ops::IqPairRoundCost& pair_round_cost(std::int32_t layer) const {
        return pair_costs_.at(static_cast<std::size_t>(layer));
    }

    struct PrefillTicket {
        runtime::expert_offload::ExpertHelperRole role;
        std::uint32_t request;
        std::uint32_t layer;
    };

    // A request number is local to its helper role and this sub-chunk. An unowned layer has
    // no ticket. Throws for a role or layer outside this placement.
    [[nodiscard]] std::optional<PrefillTicket>
    prefill_ticket(LayerSpan span, runtime::expert_offload::ExpertHelperRole role,
                   std::int32_t layer) const;

    [[nodiscard]] std::span<const std::uint32_t> prefill_request_counts(LayerSpan span) const {
        return std::span(prefill_schedules_.at(static_cast<std::size_t>(span)).counts)
            .first(helper_count_);
    }

    [[nodiscard]] const ExpertPlacementPlan& plan() const noexcept { return plan_; }

    // Whether record `record` (layer * 192 + expert) lives in the pinned host tail now: its
    // directory location with adaptive residency, its plan tier otherwise.
    [[nodiscard]] bool host_resident(std::int32_t record) const;

    // Seeded flex slots borrow physical spans of `flex_pool`, which outlives this placement.
    // With an adaptive pair, flex candidates follow the durable owner after each exchange.
    [[nodiscard]] FlexMirrors* primary_mirrors() const noexcept { return primary_mirrors_.get(); }

    [[nodiscard]] std::span<const PairRecord> pair_records() const noexcept {
        return pair_records_;
    }

    [[nodiscard]] std::span<const ops::IqPairRoundCost> pair_costs() const noexcept {
        return pair_costs_;
    }

    [[nodiscard]] std::uint64_t pair_spare_base(PairSide side) const;
    [[nodiscard]] static std::array<std::size_t, kExpertClassPairs.size()> pair_class_bytes();

    // The mover has completed all writes and joined readers. Restore neither map on failure:
    // the Program is poisoned and must not admit any forward after partial publication.
    void publish_pair(std::vector<PairRecord> next,
                      runtime::expert_offload::ExpertHelperSet& helpers, cudaStream_t stream);

    // Called only when the primary DMA cannot be joined during teardown.
    void retain_primary_on_teardown() noexcept;

    [[nodiscard]] std::size_t fixed_primary_bytes() const noexcept { return device_records_.bytes; }

    [[nodiscard]] std::uint64_t fixed_helper_bytes() const noexcept {
        return plan_.helper_bytes + plan_.cold_helper_bytes + plan_.mirror_bytes[0] +
               plan_.mirror_bytes[1] + pair_spare_bytes_ * kMaxExpertHelpers;
    }

    [[nodiscard]] std::span<const std::uint64_t> part_checksums() const noexcept {
        return checksums_;
    }

    // The caller has joined all readers and completed the copy for any new address. Observe
    // both CUDA table writes before returning; the caller can then release a retired slot.
    void set_primary_mirrors(std::span<const PrimaryMirrorEdit> edits, cudaStream_t stream);

    // The DSpark stage's table (Dspark routing); std::logic_error without the companion.
    [[nodiscard]] const ops::IqExpertTable& dspark_table(std::int32_t stage) const;

    // Device bytes the DSpark records take (0 without the companion).
    [[nodiscard]] static std::uint64_t dspark_bytes(const ExpertRecordFiles& files) noexcept;

    // Host bytes of the adaptive slack chunk.
    [[nodiscard]] static std::uint64_t slack_bytes() noexcept;

    // Adaptive residency only (null otherwise): the durable residency. The movement executor
    // changes it; every move it commits must reach commit_moves.
    [[nodiscard]] runtime::expert_offload::ExpertDirectory* directory() noexcept {
        return directory_ ? &*directory_ : nullptr;
    }

    [[nodiscard]] const runtime::expert_offload::ExpertDirectory* directory() const noexcept {
        return directory_ ? &*directory_ : nullptr;
    }

    // Adaptive residency: every record's startup checksum, record code order (handed over once).
    [[nodiscard]] std::vector<std::uint64_t> take_checksums();

    // Adaptive residency: the host pool's pinned chunks (the tail, when it holds records, and the
    // slack) for ExpertHelperSet::register_ram_pool.
    [[nodiscard]] std::vector<std::span<std::byte>> ram_chunks() const;

    // After a failed helper teardown: the destructor keeps the host pool's memory, which an R9700
    // may still copy into or out of, until process exit.
    void release_on_teardown() noexcept { retain_host_ = true; }

    // ExpertResidencyTables: checks each move's pre-state against the table shadow, applies the
    // moves to the shadows of the record table (address, 0 for a helper record) and the local
    // bitsets, uploads both through pinned staging on `stream` and synchronizes it. The device
    // tables are written only here, so the shadow is the device state; a mismatch is an executor
    // bug and throws ExpertMoveError. std::invalid_argument for an empty or oversized batch or a
    // static placement.
    void commit_moves(std::span<const runtime::expert_offload::ExpertCommit> moves,
                      cudaStream_t stream) override;

    // No flex cache: a tensor with null data.
    [[nodiscard]] Tensor flex_slot_index() const override { return {}; }

    // Qualification: throws ExpertMoveError unless the device tables and masks match the
    // adaptive directory or the static flex shadows (copied after the stream's queued work).
    void verify_tables(cudaStream_t stream) const;

private:
    ExpertPlacementPlan plan_;
    std::vector<PairRecord> pair_records_;
    std::array<std::uint64_t, kPairSides> pair_spare_base_{};
    std::size_t pair_spare_bytes_ = 0;
    DeviceBuffer eligibility_;
    ExpertOwnership::Eligibility eligibility_shadow_{};
    std::unique_ptr<FlexMirrors> primary_mirrors_;
    std::array<ops::IqPairRoundCost, kLayers> pair_costs_{};
    DeviceBuffer device_records_;
    DeviceBuffer dspark_records_;
    std::unique_ptr<PinnedHostBuffer> host_records_;
    // Adaptive residency: the slack chunk, the directory, the checksums, the shadows of the
    // target's record table and local bitsets (the layout of addresses_ and local_experts_) and
    // the staging their uploads copy from.
    std::unique_ptr<PinnedHostBuffer> slack_;
    std::optional<runtime::expert_offload::ExpertDirectory> directory_;
    std::vector<std::uint64_t> checksums_;
    std::vector<std::int64_t> table_shadow_;
    std::vector<std::uint32_t> local_shadow_;
    std::unique_ptr<PinnedHostBuffer> commit_staging_;
    bool retain_host_ = false;
    // I64 [40 * 192 + 3 * 64]: record addresses, layer-major, then the DSpark stages'; U32
    // [40, 8]: bitsets, six words per layer at a 32-byte stride.
    DeviceBuffer addresses_;
    DeviceBuffer local_experts_;
    DeviceBuffer native_experts_, row_codecs_, row_read_costs_;
    std::array<DeviceBuffer, kMaxExpertHelpers> helper_excluded_;
    std::array<PrefillSchedule, 3> prefill_schedules_{};
    std::size_t helper_count_ = 0;
    std::array<ops::IqExpertTable, kLayers> tables_{};
    std::optional<std::array<ops::IqExpertTable, kDsparkStages>> dspark_tables_;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
