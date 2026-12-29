#pragma once

// Chooses the home of every routed expert of the Mistral 5 family with an expert helper
// (expert_placement.h): the one place its durable copy lives, fixed at startup
// (plans/mistral5-nano-helper.md, Section 3.1). Host only: no CUDA, no HIP, no I/O.

#include "targets/mistral5/impl/config.h"
#include "targets/mistral5/impl/runtime/expert_placement.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

// Records are numbered layer-major: record = routed layer * experts + expert, the MTP head's layer
// last (Geometry::mtp_routed_layer).
inline constexpr std::int64_t kTrunkRecords =
    std::int64_t{Geometry::moe_blocks} * Geometry::moe.experts;
inline constexpr std::int64_t kRoutedRecords =
    std::int64_t{Geometry::routed_layers} * Geometry::moe.experts;

using mistral5::ExpertHome;
using mistral5::ExpertPlacement;

inline constexpr std::size_t kMaxExpertHelpers = 2;

// The home of helper `helper`'s records; helper < kMaxExpertHelpers.
[[nodiscard]] constexpr ExpertHome helper_home(std::size_t helper) noexcept {
    return helper == 0 ? ExpertHome::Helper0 : ExpertHome::Helper1;
}

// The helper whose bank holds a record at home `home`, or none.
[[nodiscard]] constexpr std::optional<std::size_t> helper_of(ExpertHome home) noexcept {
    if (home == ExpertHome::Helper0) { return 0; }
    if (home == ExpertHome::Helper1) { return 1; }
    return std::nullopt;
}

// One helper as the planner sees it: the records its bank holds, and its part of the helpers' work
// relative to the others (any positive scale; it matters only with several helpers).
struct ExpertHelperShare {
    std::int64_t records = 0;
    double work          = 1.0;
};

struct ExpertPlacementInputs {
    // Per trunk record, the share of columns that route to it, finite and >= 0 (expert_use).
    std::span<const double> use;
    // Disabled: no pass routes through the MTP head's layer. Its records then get the home Host and
    // are not to be loaded.
    MtpExecution mtp = MtpExecution::Enabled;
    // Records at home on the RTX 5090, the MTP head's included when it is enabled.
    std::int64_t primary_records = 0;
    std::span<const ExpertHelperShare> helpers;
    // Helper records with a second copy in host memory, at most.
    std::int64_t host_copies = 0;
};

// The share of columns that route to each trunk record, from lookup counts per trunk record
// (layer-major [moe_blocks, experts]). Every column routes to top_k experts of every layer, so a
// layer's counts divided by (their sum / top_k) are its shares; a layer without counts gives equal
// shares. Throws std::invalid_argument for another size.
[[nodiscard]] std::vector<double> expert_use(std::span<const std::uint64_t> counts);

/**
 * Gives every record its home, deterministically:
 *
 *   Primary  the MTP head's records when it is enabled, then trunk records up to primary_records.
 *            Every trunk slot goes to the layer whose records outside the RTX 5090 have the highest
 *            summed use at that point (the lower layer on a tie), and takes that layer's most used
 *            remaining record. The layers thus end with about the same expected number of routes
 *            outside the RTX 5090, since the slowest layer of a round is what the round waits for.
 *   Helper   the most used of the other trunk records, until the banks are full. A record goes to
 *            the helper with free space whose work in the record's layer, relative to its share, is
 *            the smallest with the record added, so that the helpers finish a layer together.
 *   Host     the rest, the tail.
 *
 * host_copy marks the most used helper records, up to host_copies. Records of equal use rank by
 * their number. Throws std::invalid_argument for a wrong or invalid `use`, more helpers than
 * kMaxExpertHelpers, a negative count, a share of work that is not positive, or primary_records
 * outside [the enabled MTP head's records, every routed record].
 */
[[nodiscard]] ExpertPlacement plan_expert_placement(const ExpertPlacementInputs& inputs);

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
