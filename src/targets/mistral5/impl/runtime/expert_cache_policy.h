#pragma once

// The adaptive expert cache's policy (plans/mistral5-nano-helper.md, Section 3.2): which records'
// copies occupy the primary's cache slots. Host bookkeeping only, without CUDA, files or a geometry
// dependency. The residency owns the memory, the device tables and every transfer and carries out
// the plans; tools/parity/mistral5_nano/expert_cache_replay.cpp runs the same class over recorded
// routes.
//
// Every record has one home, fixed at startup. A slot only holds a copy, so no operation can lose a
// record and dropping a copy moves no data. A copy's value is the time it saves per round,
//
//   V(r) = u(r) x saved time per use(home(r), band),   u(r) = A(r) / R,
//
// where a use is a decode or verification round that routes r at least once, and A(r) and R sum the
// uses of r and the rounds with weights that halve every half_life_columns trunk columns.
//
// That long average decides what to copy in the background and how many extents are worth having.
// What stays is decided by the use expected in the next round, because routes also repeat from one
// token to the next, which the long average cannot see:
//
//   K(r) = (a u(r) + b w(r)) x saved time per use,
//
// where w is the same average with a half-life of recent_half_life_rounds. a and b are the least
// squares prediction of the next round's uses, fitted to the running traffic for each class of
// records: b is 0 where nothing repeats. With repeat_ratio they are constants instead.
//
// A background copy that displaces another needs the greater V, by what the copy costs, and the
// greater K. With V alone against K, two records whose routes pause in turn would displace each
// other for ever.
//
// With balance_layers mirrors follow the balance of each layer instead of the width of the rounds.
// A layer ends with the slower card. An expert less on the helper shortens it while the helper is
// the slower one, and lengthens it by the primary's time for the expert while the primary is. With
// b the measured share of recent rounds in which the primary waited for the helper,
//
//   saved time per use = max(0, b x time per expert on the helper
//                               - (1 - b) x time per expert on the primary).
//
// It is 0 at b = primary / (primary + helper), the balance: below it every mirror of the layer
// costs time. There a controller per layer hands mirrored records back to the helper, an eighth of
// them at a time, and above the balance it takes them again; within a deadband around it nothing
// changes. The records that it hands back rest: they stay resident until other copies want their
// slots.
//
// With multiple helpers this controller treats their join as one dependency. Bank ownership and
// the startup work split remain fixed; only the fraction of mirrors computed locally changes.
// b and the share belong to a band of round widths. A mirror's worth is the mean of the above over
// a longer time and all widths, so a layer keeps its copies through a short change of the load.
//
// The Flash-Next flex slots rank by the same kind of product, a weighted decayed count with one use
// of deadband (src/targets/qwen4/impl/runtime/flex_value.h, ops::kMoeCacheReplacementMargin), but
// inside device Ops on that cache's CLOCK state. This class differs in what it decides: the weight
// follows the round's columns and does not fall to 1 for host records, decay is smooth, a
// background copy must repay its transfer instead of having a second use, and a KV reclaim loses
// the least valuable copies of the whole cache.

#include "targets/mistral5/impl/runtime/expert_placement.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::targets::mistral5 {

// Bands of a round's packed trunk columns: 1, 2-3, 4-8, 9-16, 17-32, 33 and more.
inline constexpr std::size_t kExpertBands = 6;
[[nodiscard]] std::size_t expert_band(double columns) noexcept;

// Microseconds that one use of a copy saves, per home and band. Primary's row is ignored. The
// defaults are derived, not measured (plan, Section 3.2).
struct ExpertSavings {
    using Row = std::array<double, kExpertBands>;
    std::array<Row, kExpertHomes> us{Row{}, Row{200, 200, 200, 200, 200, 200},
                                     Row{0, 2, 4, 4, 4, 4}, Row{0, 2, 4, 4, 4, 4}};
};

struct ExpertCacheConfig {
    std::int32_t layers  = 0;
    std::int32_t experts = 0; // per layer
    // Slots [0, fixed_slots) always belong to the cache. Extent x holds slots
    // fixed_slots + [x, x + 1) * slots_per_extent, which the KV pool can take.
    std::int32_t fixed_slots      = 256;
    std::int32_t extents          = 0;
    std::int32_t slots_per_extent = 0;
    // Slots kept empty between rounds for the tail records the next round reads.
    std::int32_t ready_slots = 32;
    // The most fixed slots one prefill takes for staging.
    std::int32_t staging_slots = 128;
    double half_life_columns   = 4096.0;
    // Short, because the long average covers everything that lasts.
    double recent_half_life_rounds = 1.0;
    // b / a, with a + b = 1; unset fits both to the traffic.
    std::optional<double> repeat_ratio;
    // Time that one background copy adds to the rounds beside it.
    double fill_cost_us = 64.0;
    // Whether helper records without a copy in host RAM can have mirrors, too, copied from the
    // helper's bank through host memory, and what such a copy adds to the rounds beside it.
    bool bank_mirrors        = false;
    double bank_fill_cost_us = 128.0;
    // Lets mirrors follow each layer's measured balance (RoundUse::waits_us), in place of
    // ExpertSavings' rows for the helpers. Times per distinct expert of a round are in us. A wait
    // counts from min_wait_us on, which is more than a read over the link and a step of the
    // device's timer take together. The deadband is in b.
    bool balance_layers = false;
    // With concurrent returns enabled, isolate mirror evidence by transport and packed width.
    std::optional<std::uint32_t> concurrent_min_width;
    double helper_expert_us      = 5.3;
    double primary_expert_us     = 2.0;
    double min_wait_us           = 3.0;
    double wait_half_life_rounds = 128.0;
    // Of what a mirror's use is worth: longer, so that a short time of narrow rounds, whose layers
    // need no mirrors, does not cost wide rounds their copies.
    double worth_half_life_rounds = 4096.0;
    double balance_deadband       = 0.08;
    // Uses by which a background copy must beat the copy it displaces, in V and in K.
    double deadband_uses = 1.0;
    // Uses charged to a record that a round has just read, when it competes to stay. At 1 a record
    // without an earlier use never stays.
    double arrival_charge_uses = 1.0;
    // The least value of a record that counts towards demand_extents().
    double demand_min_us = 0.22;
    // Whether a background copy of a tail record may displace another copy. Else it only fills a
    // slot that is empty beyond the ready ones, and tail records enter a full cache by demand
    // alone.
    bool tail_fills_displace = true;
    // Background copies in flight at most: after a round that read a tail record, and otherwise.
    std::int32_t fills_after_reads = 1;
    std::int32_t fills_after_quiet = 4;
    // Mean columns per round of the traffic that the starting estimate describes.
    double start_columns = 3.0;
};

// One settled decode or verification round: the routed ids of every layer in turn, each
// [top_k, columns] in any order.
struct RoundUse {
    std::int32_t columns = 0;
    std::span<const std::int32_t> expert_ids;
    // Per layer the primary's wait for the helpers' answer; empty when it was not measured.
    std::span<const float> waits_us;
};

// Where a record read on demand lands: slot -1 when it is not kept. `dropped` is the record whose
// copy gave up the slot, or -1 for an empty slot.
struct CacheClaim {
    std::int32_t slot    = -1;
    std::int32_t dropped = -1;
};

struct CacheMove {
    std::int32_t record = -1;
    std::int32_t from   = -1;
    std::int32_t to     = -1;
};

struct CacheFill {
    std::int32_t record = -1;
    std::int32_t slot   = -1;

    friend bool operator==(const CacheFill&, const CacheFill&) = default;
};

// Work for the residency, in this order: change the table entries of dropped and moved records, let
// the compute stream wait for the cancelled copies, run the moves inside the primary's memory, then
// start the fills from host RAM. Sources and destinations of the moves are disjoint. A cancelled
// fill is still being written when the plan is made; the policy has forgotten it and expects no
// fill_done.
struct CachePlan {
    std::vector<std::int32_t> dropped;
    std::vector<CacheFill> cancelled;
    std::vector<CacheMove> moves;
    std::vector<CacheFill> fills;
};

struct ExpertCacheStats {
    std::uint64_t demand_copies = 0; // tail reads that landed in a slot
    std::uint64_t mapped_reads  = 0; // tail reads that got none
    std::uint64_t replaced      = 0; // copies that gave their slot to a demand copy
    std::uint64_t fills         = 0; // background copies started
    std::uint64_t moves         = 0;
    std::uint64_t kv_drops      = 0; // copies lost to reclaims
};

/**
 * Not thread-safe. During a round only begin_layer, claim_demand, the pins and the const functions
 * may be called; the others belong to the boundary after it, when no reader of the expert tables is
 * left but a prefill, whose copies are pinned.
 *
 * From begin_layer or begin_published_round to settlement, plan_fills, reclaim, give_back and
 * begin_staging throw std::logic_error. A published round also forbids releasing staging slots.
 *
 * After every call: a record has at most one slot, and slot_of is the inverse of record_of; no
 * Primary record has one, and no helper record without a host copy unless bank_mirrors is set;
 * claim_demand drops only copies of earlier layers that the round did not use; a slot being filled
 * is no victim, no source or destination of a move and no ready or staging slot, and only
 * `cancelled` ends its fill early; a pinned copy keeps its slot; settle, reclaim and begin_staging
 * leave at least ready_slots slots empty unless filling, pinned and staging slots occupy the rest.
 *
 * Copies and claims take the fixed slots first and then the highest extents, which the KV pool
 * takes last.
 */
class ExpertCachePolicy {
public:
    // column_rates: empty, or per record the share of trunk columns that route to it, which gives
    // the starting estimate of u. Every extent starts held, every slot empty. Throws
    // std::invalid_argument for sizes that do not match, values out of range, or a fixed part
    // smaller than ready_slots + staging_slots.
    ExpertCachePolicy(const ExpertCacheConfig& config, ExpertPlacement placement,
                      const ExpertSavings& savings, std::span<const double> column_rates);

    [[nodiscard]] ExpertHome home_of(std::int32_t record) const {
        return placement_.home.at(static_cast<std::size_t>(record));
    }

    // The slot from which kernels read `record`, or -1.
    [[nodiscard]] std::int32_t slot_of(std::int32_t record) const;
    // The record resident in `slot`, or -1.
    [[nodiscard]] std::int32_t record_of(std::int32_t slot) const;

    // A published round has no demand layers, but its operands still own their slots.
    void begin_published_round();

    [[nodiscard]] bool published_round() const noexcept { return published_round_; }

    void require_settled() const;

    // Layer `layer` of the round routes `expert_ids`, in any order and repeated as routed. The
    // layers of a round follow each other in ascending order, and every reader of an earlier
    // layer's copies has finished: that is what lets claim_demand drop them. Throws
    // std::logic_error for a layer out of order.
    void begin_layer(std::int32_t layer, std::span<const std::int32_t> expert_ids);

    // A slot for a tail record that the present layer reads and that is not resident: a ready one,
    // or that of the least valuable copy of an earlier layer that this round did not use, if the
    // record is worth more to keep. Without one, or while a background copy of the record is under
    // way, the record is read through its mapped address and not kept. It becomes resident at
    // settle; until then the caller knows its slot. Throws std::invalid_argument for another record
    // or a second claim.
    [[nodiscard]] CacheClaim claim_demand(std::int32_t record);

    // In place of claim_demand, for a round that must not queue a copy: the present layer reads the
    // record through its mapped address. settle may copy it afterwards. Throws
    // std::invalid_argument for a record that claim_demand would not take.
    void read_in_place(std::int32_t record);

    // Keeps the copy resident in `slot` there until unpin_all, for a prefill that reads it while
    // rounds go on. reclaim and begin_staging throw std::logic_error while any copy is pinned.
    // Throws std::invalid_argument for a slot without a resident copy.
    void pin(std::int32_t slot);
    void unpin_all() noexcept;

    // Counts the round, makes its demand copies resident, opens the ready slots again by dropping
    // the least valuable copies if no other slot is empty, and plans background copies up to
    // max_fills in flight and the configured number. A record claimed in this round stays only if
    // it is worth more, by arrival_charge_uses, than what would go in its place. On the same
    // condition the records read in place get a background copy, before all others and while fewer
    // than max_read_fills are in flight.
    // Account route frequency before pricing; this does not read or change slot ownership.
    void count_round(const RoundUse& round);
    // After count_round, use the completed fills and observed waits to decide the next generation.
    [[nodiscard]] CachePlan settle_counted(std::span<const float> waits_us, std::int32_t max_fills,
                                           std::int32_t max_read_fills);
    [[nodiscard]] CachePlan settle(const RoundUse& round, std::int32_t max_fills,
                                   std::int32_t max_read_fills = 0);

    // Background copies alone, up to `max_fills` in flight: startup, and an engine without active
    // requests.
    [[nodiscard]] CachePlan plan_fills(std::int32_t max_fills);

    // The background copy into `slot` has finished; its record is resident from here on.
    void fill_done(std::int32_t slot);

    // Takes held extents, each named once, for the KV pool. Their most valuable copies move to
    // slots elsewhere, so the copies lost are the least valuable of the whole cache, and no record
    // moves twice.
    [[nodiscard]] CachePlan reclaim(std::span<const std::int32_t> extents);
    // Returns lent extents, each named once, empty.
    void give_back(std::span<const std::int32_t> extents);

    // Takes min(count, staging_slots) fixed slots for a prefill and names them in `slots`: empty
    // ones, then those of the least valuable copies, then ones being filled. Valuable copies move
    // elsewhere as in reclaim. Throws std::logic_error while staging slots are taken.
    [[nodiscard]] CachePlan begin_staging(std::int32_t count, std::vector<std::int32_t>& slots);
    void end_staging();

    // Extents worth taking from idle chats: the records worth demand_min_us, resident or not and
    // without those that only bank_mirrors makes copyable, less
    // the fixed part, smoothed over about 64 rounds and steady against changes below one extent.
    [[nodiscard]] std::int32_t demand_extents() const noexcept { return demand_extents_; }

    // How many eighths of a layer's mirrors the primary computes, and whether `record`, if it has a
    // mirror, is among them. Always all without balance_layers. Changes in settle.
    static constexpr std::int32_t kMirrorShares = 8;
    [[nodiscard]] std::int32_t mirror_share(std::int32_t layer) const;
    [[nodiscard]] bool mirror_computes(std::int32_t record) const;

    // At a settled boundary, before publishing this round's routing masks.
    void select_return_band(std::int32_t columns) noexcept;

    // Expected uses per round, and the time per round a copy saves in the present band.
    [[nodiscard]] double uses(std::int32_t record) const;
    [[nodiscard]] double value_us(std::int32_t record) const;
    // The time that a copy is expected to save in the next round, by which copies stay.
    [[nodiscard]] double keep_us(std::int32_t record) const;

    [[nodiscard]] std::int32_t slots() const noexcept {
        return static_cast<std::int32_t>(owner_.size());
    }

    // Slots neither lent to the KV pool nor used for staging.
    [[nodiscard]] std::int32_t held_slots() const noexcept;
    [[nodiscard]] bool extent_held(std::int32_t extent) const;

    [[nodiscard]] const ExpertCacheStats& stats() const noexcept { return stats_; }

private:
    enum class SlotState : std::uint8_t { Empty, Filling, Arriving, Resident, Staging, Lent };

    // A slot's copy or a candidate record with its value.
    struct Ranked {
        double value;
        std::int32_t record;
        std::int32_t slot;
    };

    // Whether a is worth keeping before b: the greater value, then the tail record, then the lower
    // record number.
    [[nodiscard]] bool better(const Ranked& a, const Ranked& b) const;
    [[nodiscard]] double raw_value(std::size_t record) const;
    // K(r) times rounds_: as of the last settled round, or as the present one will leave it if it
    // does not use r, or does.
    enum class Present : std::uint8_t { Settled, Unused, Used };
    [[nodiscard]] double keep_value(std::size_t record, Present present) const;
    void fit_repeats();
    // The time that a use of a copy of the record saves.
    [[nodiscard]] double saved_us(std::size_t record) const;
    // Moves every layer's share of computing mirrors towards its balance.
    void balance(std::span<const float> waits_us);
    // Frees the slot of the least valuable copy that claim_demand may drop for `record`, if any.
    [[nodiscard]] std::int32_t replace_for(std::int32_t record);
    void set_columns(double mean_columns);
    void require_unpinned() const;
    // The `count` least valuable resident copies that are not pinned, worst first.
    [[nodiscard]] std::vector<Ranked> worst(std::size_t count) const;
    void open_ready(CachePlan& plan);
    void add_fills(CachePlan& plan, std::int32_t limit);
    // Background copies of the records read in place that are worth a slot.
    void add_read_fills(CachePlan& plan, std::int32_t limit);
    void require_absent_tail(std::int32_t record) const;
    // Empties `slots` into `state`, moving the copies worth keeping.
    [[nodiscard]] CachePlan vacate(std::span<const std::int32_t> slots, SlotState state);
    void place(std::int32_t record, std::int32_t slot, SlotState state);
    void clear(std::int32_t slot, SlotState state);
    void set_state(std::int32_t slot, SlotState state);

    [[nodiscard]] std::int32_t count_of(SlotState state) const noexcept {
        return state_count_[static_cast<std::size_t>(state)];
    }

    [[nodiscard]] std::int32_t extent_slot(std::int32_t extent) const noexcept {
        return config_.fixed_slots + extent * config_.slots_per_extent;
    }

    void check_record(std::int32_t record) const;
    // The slots of `extents`, which are all held or all lent.
    [[nodiscard]] std::vector<std::int32_t> extent_slots(std::span<const std::int32_t> extents,
                                                         bool held) const;

    static constexpr std::size_t kMeanRounds = 64;

    ExpertCacheConfig config_;
    ExpertPlacement placement_;
    ExpertSavings savings_;
    // Times rounds_, what a copy of the record must save per round to repay its transfer.
    [[nodiscard]] double repaid(std::size_t record) const;
    // Whether a copyable record has no copy in host RAM.
    [[nodiscard]] bool from_bank(std::size_t record) const;

    // Per record: a home that can have a copy, else Primary, so its saved time is 0.
    std::vector<ExpertHome> source_;
    std::vector<std::int32_t> copyable_; // the records with such a home
    // A(r) and R times the present weight of a use, which grows instead of every sum shrinking.
    std::vector<double> uses_;
    double rounds_ = 0.0;
    double weight_ = 1.0;
    // The same for the short average, of the records in copyable_ only.
    double recent_growth_ = 1.0; // of recent_weight_ per round
    std::vector<double> recent_uses_;
    double recent_rounds_ = 0.0;
    double recent_weight_ = 1.0;

    // Decayed sums over records and rounds for the prediction x = a u + b w of whether the next
    // round uses a record, and its solution. Each round adds one layer in kFitStride.
    struct RepeatFit {
        double uu = 0.0, uw = 0.0, ww = 0.0, ux = 0.0, wx = 0.0;
        double a = 1.0, b = 0.0;
    };

    static constexpr std::size_t kFitStride  = 4;
    static constexpr std::int64_t kFitRounds = 64; // before the first solution is used
    std::array<RepeatFit, 2> fits_{};              // tail records, mirrors
    std::int64_t fitted_rounds_ = 0;
    std::array<double, kExpertHomes> saved_us_{}; // of the present band

    struct LayerBalance {
        struct Band {
            double waits        = 1.0; // b, until rounds tell
            double rounds       = 0.0; // since the share changed
            std::int32_t shares = kMirrorShares;
            double saved_us     = 0.0; // per use of a mirror, averaged over worth_half_life_rounds
        };

        std::array<Band, 2 * kExpertBands> bands; // serial, then concurrent
        double serial_saved_us = 0.0; // shared across bands when concurrent mode is disabled
    };

    std::size_t return_band_ = 0;

    std::vector<LayerBalance> balance_;
    double balanced_         = 0.0; // the b at which a mirror costs what it saves
    double half_life_rounds_ = 0.0;
    // Columns of the last kMeanRounds rounds, a ring.
    std::array<std::int32_t, kMeanRounds> recent_{};
    std::size_t recent_count_    = 0;
    std::size_t recent_next_     = 0;
    std::int64_t recent_columns_ = 0;

    std::vector<std::int32_t> slot_;  // per record: its resident or filling slot, or -1
    std::vector<std::int32_t> owner_; // per slot: its record, or -1
    std::vector<SlotState> state_;
    std::array<std::int32_t, 6> state_count_{};
    std::vector<std::int32_t> preference_; // the slots, the one KV takes last first
    std::vector<std::int32_t> claimed_;    // Arriving slots
    std::vector<std::int32_t> in_place_;   // records of read_in_place since the last settle
    std::vector<std::uint8_t> is_claimed_; // per slot, while its arrival competes to stay
    std::vector<std::int32_t> pins_;       // the pinned slots
    std::vector<std::uint8_t> is_pinned_;  // per slot
    std::vector<std::uint64_t> routed_;    // bit per expert, a layer's scratch in count_round
    bool published_round_ = false;
    std::int32_t layer_   = -1;      // begin_layer's, -1 between rounds
    std::vector<std::uint8_t> used_; // per record, by the round so far
    // The copies that claims of this round may drop, a heap with the worst on top: those of the
    // layers before victim_layers_ that the round did not use. Claims that find no empty slot
    // extend it up to their own layer.
    std::vector<Ranked> victims_;
    std::int32_t victim_layers_  = 0;
    std::int64_t worthy_         = 0;     // records worth demand_min_us at the last add_fills
    bool read_tail_              = false; // a tail read since the last settle
    double smooth_demand_        = 0.0;
    std::int32_t demand_extents_ = 0;
    ExpertCacheStats stats_;
};

} // namespace ninfer::targets::mistral5
