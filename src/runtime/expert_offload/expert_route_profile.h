#pragma once

#include <array>
#include <cstdint>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <string_view>
#include <vector>

namespace ninfer::runtime::expert_offload {

// Where a lookup's record sat at the end of its movement epoch (adaptive residency): a 5090 fixed
// slot, a flex-slot copy of a helper record, a flex-slot copy of a host record, the helper bank,
// or host memory read through its mapping.
enum class ExpertServedFrom : std::uint8_t { Primary, Mirror, TailFlex, Helper, Mapped };
inline constexpr std::size_t kExpertServedFromClasses = 5;

// One movement epoch of adaptive residency: its decode/verify rounds, its lookups by where each
// record sat at the epoch's end (ExpertServedFrom order), the exchanges completed during it
// (P <-> RAM, H <-> RAM, P <-> H) and whether the criticality gate was open for its plan.
struct ExpertMovementEpoch {
    std::uint64_t rounds = 0;
    std::array<std::uint64_t, kExpertServedFromClasses> lookups{};
    std::array<std::int64_t, 3> exchanges{};
    bool gate_open = true;
    // The policy's decayed RAM lookups per record class (the MoE family: NVFP4, F3) that a flex
    // slot served and that a mapped read served after this epoch, so h = flex / (flex + mapped),
    // and the zips the epoch's plan ended at a non-positive modelled gain.
    std::vector<double> ram_flex, ram_mapped;
    std::int64_t cost_stops = 0;
};

// Adaptive residency's telemetry in a snapshot: cumulative counters since startup, the epochs
// completed since the previous snapshot and every record's location now (0 P, 1 H, 2 RAM,
// layer-major).
struct ExpertMovementTelemetry {
    bool gate_open      = true;
    std::int64_t epochs = 0, commits = 0, dropped = 0;
    std::int64_t hysteresis_stops = 0, cost_stops = 0, guarded = 0, claimed = 0;
    std::int64_t gate_closed_epochs = 0;
    std::array<std::int64_t, 3> started{}, completed{}; // P <-> RAM, H <-> RAM, P <-> H
    std::array<std::int64_t, 4> copies{}, bytes{};      // P->RAM, RAM->P, H->RAM, RAM->H
    std::vector<ExpertMovementEpoch> recent_epochs;
    std::vector<std::uint8_t> locations;
};

// The checkpoint identity a snapshot names and its routed-expert geometry: Flash-Next's 48 layers
// of 512 experts, DeepSeek's 40 of 192. The names are static strings.
struct ExpertRouteProfileShape {
    std::string_view model_id;
    std::string_view weights_id;
    std::size_t layers  = 0;
    std::size_t experts = 0;
};

// One record codec's decode/verify lookups and the misses among them: lookups of records that were
// not resident on either GPU (Flash-Next: the primary's demand misses; DeepSeek: lookups of
// records in the pinned host tail). `name` is a static string.
struct ExpertCodecLookups {
    std::string_view name;
    std::uint64_t lookups = 0;
    std::uint64_t misses  = 0;
};

// Lifetime decode/verify routed-set totals, layer-major [shape.layers, shape.experts] (owned; the
// shape's and codecs' names are static strings), and
// the per-codec totals in the target's codec order (Flash-Next: nvfp4, f3g32; DeepSeek: iq).
// Prefill is excluded; rejected verification proposals are included. `movement` is present with
// Flash-Next's adaptive residency only.
struct ExpertRouteProfile {
    ExpertRouteProfileShape shape;
    std::vector<std::uint64_t> decode_lookups;
    std::vector<ExpertCodecLookups> codecs;
    std::uint64_t miss_bytes = 0;
    std::uint64_t rounds     = 0;
    std::optional<ExpertMovementTelemetry> movement;
    // When present, these IDs define the ordered (possibly ragged) keep and count slices.
    std::vector<std::vector<std::int32_t>> source_ids;
    std::string_view checkpoint;
    std::string_view expert_profile;
    // Optional diagnostic identity of the target's fixed dispatch placement, not of its keep.
    std::optional<std::uint64_t> static_placement_digest;
};

// Reserve a private timestamped per-start directory beside the stem and return it (empty when
// the stem is empty, i.e. disabled). The directory holds the start's snapshot history.
[[nodiscard]] std::filesystem::path reserve_expert_route_profile(const std::filesystem::path& stem);

// Publish one cumulative snapshot of the start as `routes-<sequence, 6 digits>-<unix seconds>.json`
// in `directory`. The zero-padded sequence, not the timestamp (wall clock, which can step
// backwards), orders the files. The file is fsynced, then renamed into place; rename replaces an
// existing file, so history is kept only because a single Program owns the unique per-start
// directory and passes a strictly increasing `sequence`. Counts that do not fill the profile's
// shape (and movement locations that do not), or an I/O failure, throw, remove the temporary file
// and publish nothing; earlier snapshots stay intact.
void write_expert_route_profile(const std::filesystem::path& directory, std::uint64_t sequence,
                                const ExpertRouteProfile& profile, double uptime_s);

} // namespace ninfer::runtime::expert_offload
