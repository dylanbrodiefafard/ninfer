#pragma once

// The slow policy of adaptive expert residency
// (docs/maintainer/qwen3.8-flash-next-adaptive-residency.md §17.4): volume-decayed
// decode/verification lookup rates per record, seeded from the profile that made the startup
// placement, and the exchanges that move the durable placement toward its per-class rank target
// (P the hottest, then H, then RAM) under hysteresis, a guard against moving a record twice in
// quick succession, and a criticality gate on P <-> H. A record class (ExpertRecordClass) groups
// records that can trade slots: the MoE family's codecs, the IQ family's layer codec pairs. Pure
// host code: the executor (ExpertMovement) feeds it epoch counts and runs what it plans.
// tools/parity/qwen3_8_flash_next/movement_replay.py restates the same rules offline.

#include "runtime/expert_offload/expert_directory.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::runtime::expert_offload {

// Startup parameters (ProgramOptions::expert_movement). Lookups are decode/verification
// routed-set lookups (one per record per layer call), the unit of the targets' decode route
// counts. The defaults are Flash-Next's; a target sets its own where its traffic differs.
struct ExpertMovementParams {
    // Volume, in lookups, over which a rate decays by half: about 15-30 minutes of production
    // traffic (751M lookups in 5.7 h).
    double half_life_lookups = 33554432.0;
    // A pair (r up, v down) qualifies while rate(r) >= hysteresis * rate(v) + margin_lookups.
    double hysteresis     = 1.25;
    double margin_lookups = 16.0;
    // A record that committed a move within this many lookups of volume does not move again.
    double guard_lookups = 33554432.0 / 4;
    // Decode rounds per epoch, and the exchanges one epoch may plan per queue.
    std::int32_t epoch_rounds    = 64;
    std::int32_t epoch_exchanges = 64;
    // Starts per settled boundary, and the exchanges in flight per queue: gen5_in_flight P <-> RAM
    // exchanges; x4_in_flight H <-> RAM and P <-> H exchanges (through all their phases), which
    // also bounds the x4 copies in flight, mirror readbacks included.
    std::int32_t gen5_starts    = 1;
    std::int32_t gen5_in_flight = 2;
    std::int32_t x4_starts      = 1;
    std::int32_t x4_in_flight   = 1;
    // P <-> H exchanges start only while the R9700's busy time exceeds the 5090's by this fraction.
    bool criticality_gate     = true;
    double criticality_margin = 0.05;
    // Whether P <-> H exchanges are planned at all. A target whose startup placement balances the
    // two GPUs' expert time without a per-round timing signal to gate them turns them off, so
    // the policy only trades P and H records with RAM.
    bool primary_helper_exchanges = true;
    // Per-lookup cost of a record at each location (ExpertLocation order), microseconds. The RAM
    // entry is the mapped host read; a RAM record that a flex slot holds costs the P entry (see
    // ExpertMovementPolicy::cost_us).
    std::array<double, kExpertLocations> cost_us{1.7, 4.5, 42.0};
    // CPU checksum of every copy into RAM before its commit.
    bool verify_moves = true;
    // Qualification only: fill every slot with 0xFF bytes as it passes its fence (RAM) or just
    // before the copy that reuses it (P), so a reader the fences missed computes non-finite
    // values.
    bool poison_freed = false;
    // Qualification only, 0 for none: the refill copy stream waits this many microseconds
    // (core/stream_delay.h) in front of every refill copy, so with a delay longer than a round
    // the copy still reads its source slot when later boundaries commit, and a read of a freed
    // slot that a fence missed lands after its poisoning. The other readers of mapped host records
    // (rounds and their staging) settle within their round.
    std::uint32_t reader_delay_us = 0;

    // Throws std::invalid_argument for a nonpositive half-life or epoch, hysteresis below 1, a
    // negative margin or guard, a negative limit, a nonpositive in-flight limit, or costs that are
    // not increasing from P to H to RAM.
    void validate() const;
};

// One epoch's lookups of the records located in RAM, per record class (one entry per class):
// those whose record a flex slot held (served locally) and the rest (served by a mapped host
// read).
struct ExpertRamLookups {
    std::vector<std::int64_t> flex;
    std::vector<std::int64_t> mapped;
};

enum class ExpertExchangeKind : std::uint8_t { PrimaryRam, HelperRam, PrimaryHelper };

// One planned exchange: `up` takes `down`'s location and `down` takes `up`'s (same class).
struct ExpertExchange {
    ExpertExchangeKind kind = ExpertExchangeKind::PrimaryRam;
    std::int32_t up         = -1;
    std::int32_t down       = -1;
    double gain             = 0.0;

    friend bool operator==(const ExpertExchange&, const ExpertExchange&) = default;
};

// An epoch's plan: the Gen5 queue (P <-> RAM) and the x4 queue (H <-> RAM, P <-> H), each in
// start order, and why other pairs were dropped.
struct ExpertMovementPlan {
    std::vector<ExpertExchange> gen5;
    std::vector<ExpertExchange> x4;
    std::int64_t hysteresis_stops = 0; // zips that ended at the hysteresis test
    std::int64_t cost_stops       = 0; // zips that ended at a non-positive modelled gain
    std::int64_t guarded          = 0; // records left out of a zip by the guard
    std::int64_t claimed          = 0; // candidates dropped because a record was taken
    bool gate_closed              = false;
};

class ExpertMovementPolicy {
public:
    // prior holds the startup profile's counts, one per record in record code order (nonempty);
    // rate_r = prior_r * half_life / sum(prior) (all zero for an all-zero profile). classes is the
    // directory's class count (at least 1).
    ExpertMovementPolicy(const ExpertMovementParams& params, std::span<const std::uint64_t> prior,
                         std::size_t classes);

    // One epoch's lookups per record (nonnegative, one per record): rate <- rate *
    // 2^(-D / half_life) + counts with D the epoch's total, and the volume advances by D. `ram`
    // splits the lookups of the epoch's RAM records by class into flex-held and mapped
    // (nonnegative, one entry per class); its totals decay with the rates and set the per-class
    // RAM cost.
    void observe(std::span<const std::int64_t> counts, const ExpertRamLookups& ram);

    // Per-lookup cost of a record of `record_class` that sits at `location` now, microseconds:
    // the table's entry, except that a RAM record costs h * cost_us[P] + (1 - h) * cost_us[RAM]
    // with h the decayed fraction of that class's RAM lookups that a flex slot served (0 before
    // any: the mapped read). h is a class ratio of the epoch-end flex state, not a per-record one.
    [[nodiscard]] double cost_us(ExpertLocation location, ExpertRecordClass record_class) const;

    // The decayed RAM lookups of `record_class` that a flex slot served (flex) and that a mapped
    // read served (mapped); h is flex / (flex + mapped).
    [[nodiscard]] double ram_flex_lookups(ExpertRecordClass record_class) const {
        return flex_ram_.at(index_of(record_class));
    }

    [[nodiscard]] double ram_mapped_lookups(ExpertRecordClass record_class) const {
        return mapped_ram_.at(index_of(record_class));
    }

    [[nodiscard]] std::size_t classes() const noexcept { return flex_ram_.size(); }

    // The exchanges toward the rank target, skipping busy records and, with gate_open false or
    // primary_helper_exchanges off, the P <-> H pairs. Per class and pair (hi, lo) in the order (P,
    // RAM), (H, RAM), (P, H): lo's records hottest first (rate descending, code ascending) and hi's
    // coldest first (rate ascending, code descending), both without busy or guarded records, are
    // zipped until a pair fails the hysteresis test or the cost test; each accepted pair is a
    // candidate whose gain is the modelled drop in lookup cost of the swap, rate_up * (cost_lo -
    // cost_hi) - rate_down * (enter_lo - cost_hi): `up` leaves lo at the class's current lo cost,
    // `down` enters lo at its mapped cost for RAM (a record that just arrived is not flex-held) and
    // its table cost for H. The zip ends at the first pair whose gain is not positive (pairs only
    // get worse along it), and a pair of locations whose `up` saves nothing per lookup plans
    // nothing. All candidates are taken in (gain descending, up ascending, down ascending) order
    // while neither record is claimed and the queue holds fewer than epoch_exchanges.
    [[nodiscard]] ExpertMovementPlan plan(const ExpertDirectory& directory, bool gate_open) const;

    // Starts the guard of a record whose move committed.
    void note_moved(std::int32_t code);

    [[nodiscard]] double rate(std::int32_t code) const;

    [[nodiscard]] double volume() const noexcept { return volume_; }

    [[nodiscard]] const ExpertMovementParams& params() const noexcept { return params_; }

private:
    ExpertMovementParams params_;
    std::vector<double> rate_;
    std::vector<double> last_move_;
    std::vector<double> flex_ram_;   // per class: decayed RAM lookups served by flex slots
    std::vector<double> mapped_ram_; // per class: decayed RAM lookups read through mapping
    double volume_ = 0.0;
};

} // namespace ninfer::runtime::expert_offload
