#include "targets/mistral5/impl/runtime/expert_cache_policy.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <bit>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::mistral5 {
namespace {

// The weight of a use is divided out of every sum when it passes this.
constexpr double kWeightLimit = 0x1p40;
// A smoothed demand below this many extents is none once no record asks for one.
constexpr double kNoDemand = 0.05;

void require(bool ok, const char* message) {
    if (!ok) { throw std::invalid_argument(std::string("expert cache: ") + message); }
}

// Of the two fits_, the one of a copyable record.
std::size_t fit_of(ExpertHome source) { return source == ExpertHome::Host ? 0 : 1; }

bool nonnegative(double value) { return std::isfinite(value) && value >= 0.0; }

// The `limit` first items by the strict order `before`, in order, of those offered. A round asks
// for a few of thousands, startup and a reclaim for thousands.
template <class Item, class Before>
class First {
public:
    First(std::size_t limit, Before before) : limit_(limit), before_(before) {}

    void offer(const Item& item) {
        if (limit_ == 0) { return; }
        if (limit_ > kSmall) {
            items_.push_back(item);
            return;
        }
        if (items_.size() == limit_) {
            if (!before_(item, items_.back())) { return; }
            items_.pop_back();
        }
        items_.insert(std::ranges::upper_bound(items_, item, before_), item);
    }

    [[nodiscard]] std::vector<Item> take() {
        if (limit_ > kSmall) {
            const auto kept = static_cast<std::ptrdiff_t>(std::min(limit_, items_.size()));
            std::ranges::partial_sort(items_, items_.begin() + kept, before_);
            items_.resize(static_cast<std::size_t>(kept));
        }
        return std::move(items_);
    }

private:
    static constexpr std::size_t kSmall = 48;

    std::size_t limit_;
    Before before_;
    std::vector<Item> items_;
};

} // namespace

std::size_t expert_band(double columns) noexcept {
    constexpr std::array<double, kExpertBands - 1> kLast{1.0, 3.0, 8.0, 16.0, 32.0};
    std::size_t band = 0;
    while (band < kLast.size() && columns > kLast[band] + 0.5) { ++band; }
    return band;
}

ExpertCachePolicy::ExpertCachePolicy(const ExpertCacheConfig& config, ExpertPlacement placement,
                                     const ExpertSavings& savings,
                                     std::span<const double> column_rates)
    : config_(config), placement_(std::move(placement)), savings_(savings) {
    require(config.layers > 0 && config.experts > 0, "no records");
    require(config.extents >= 0 && config.slots_per_extent >= 0 && config.ready_slots >= 0 &&
                config.staging_slots >= 0 && config.fills_after_reads >= 0 &&
                config.fills_after_quiet >= 0,
            "a negative count");
    require(config.fixed_slots >= config.ready_slots + config.staging_slots,
            "the fixed part is smaller than the ready and staging slots");
    require(std::isfinite(config.half_life_columns) && config.half_life_columns > 0.0 &&
                std::isfinite(config.recent_half_life_rounds) &&
                config.recent_half_life_rounds > 0.0 && std::isfinite(config.start_columns) &&
                config.start_columns >= 1.0 && nonnegative(config.repeat_ratio.value_or(0.0)) &&
                nonnegative(config.fill_cost_us) && nonnegative(config.bank_fill_cost_us) &&
                nonnegative(config.deadband_uses) && nonnegative(config.arrival_charge_uses) &&
                std::isfinite(config.demand_min_us) && config.demand_min_us > 0.0,
            "invalid half-life, repeat ratio, start columns, copy cost, deadband or least demand");
    const auto records =
        static_cast<std::size_t>(config.layers) * static_cast<std::size_t>(config.experts);
    require(placement_.home.size() == records && placement_.host_copy.size() == records &&
                (column_rates.empty() || column_rates.size() == records),
            "the placement and the rates need one entry per record");
    for (const ExpertSavings::Row& row : savings.us) {
        require(std::ranges::all_of(row, nonnegative), "a negative or non-finite saving");
    }

    source_.assign(records, ExpertHome::Primary);
    for (std::size_t r = 0; r < records; ++r) {
        const ExpertHome home = placement_.home[r];
        if (home == ExpertHome::Host ||
            (home != ExpertHome::Primary && (placement_.host_copy[r] || config.bank_mirrors))) {
            source_[r] = home;
            copyable_.push_back(static_cast<std::int32_t>(r));
        }
    }
    if (config.balance_layers) {
        require(nonnegative(config.helper_expert_us) && nonnegative(config.primary_expert_us) &&
                    config.helper_expert_us + config.primary_expert_us > 0.0 &&
                    nonnegative(config.min_wait_us) && nonnegative(config.balance_deadband) &&
                    std::isfinite(config.wait_half_life_rounds) &&
                    config.wait_half_life_rounds > 0.0,
                "invalid balance of the layers");
        require(std::isfinite(config.worth_half_life_rounds) && config.worth_half_life_rounds > 0.0,
                "invalid half-life of a mirror's worth");
        LayerBalance prior{.bands = {}, .serial_saved_us = config.helper_expert_us};
        for (auto& band : prior.bands) { band.saved_us = config.helper_expert_us; }
        balance_.assign(static_cast<std::size_t>(config.layers), prior);
        balanced_ = config.primary_expert_us / (config.primary_expert_us + config.helper_expert_us);
    }
    recent_growth_ = std::exp2(1.0 / config.recent_half_life_rounds);
    if (config.repeat_ratio) {
        for (RepeatFit& fit : fits_) {
            fit.a = 1.0 / (1.0 + *config.repeat_ratio);
            fit.b = *config.repeat_ratio / (1.0 + *config.repeat_ratio);
        }
    }
    // As after a long run at start_columns columns per round.
    rounds_ = config.half_life_columns / (config.start_columns * std::numbers::ln2);
    uses_.assign(records, 0.0);
    recent_uses_.assign(records, 0.0);
    used_.assign(records, 0);
    for (std::size_t r = 0; r < column_rates.size(); ++r) {
        require(nonnegative(column_rates[r]) && column_rates[r] <= 1.0, "a rate outside [0, 1]");
        uses_[r] = rounds_ * (1.0 - std::pow(1.0 - column_rates[r], config.start_columns));
    }
    set_columns(config.start_columns);

    const auto slots = static_cast<std::size_t>(config.fixed_slots) +
                       static_cast<std::size_t>(config.extents) *
                           static_cast<std::size_t>(config.slots_per_extent);
    slot_.assign(records, -1);
    routed_.assign((static_cast<std::size_t>(config.experts) + 63) / 64, 0);
    owner_.assign(slots, -1);
    is_claimed_.assign(slots, 0);
    is_pinned_.assign(slots, 0);
    state_.assign(slots, SlotState::Empty);
    preference_.resize(slots);
    std::iota(preference_.begin(), preference_.end(), 0);
    std::ranges::reverse(
        std::span(preference_).first(static_cast<std::size_t>(config.fixed_slots)));
    std::ranges::reverse(
        std::span(preference_).subspan(static_cast<std::size_t>(config.fixed_slots)));
    state_count_[static_cast<std::size_t>(SlotState::Empty)] = static_cast<std::int32_t>(slots);
}

// --- Values -------------------------------------------------------------------------------------

double ExpertCachePolicy::saved_us(std::size_t record) const {
    const ExpertHome source = source_[record];
    if (!config_.balance_layers || source == ExpertHome::Host || source == ExpertHome::Primary) {
        return saved_us_[static_cast<std::size_t>(source)];
    }
    const auto& layer = balance_[record / static_cast<std::size_t>(config_.experts)];
    return config_.concurrent_min_width ? layer.bands[return_band_].saved_us
                                        : layer.serial_saved_us;
}

std::int32_t ExpertCachePolicy::mirror_share(std::int32_t layer) const {
    require(layer >= 0 && layer < config_.layers, "layer out of range");
    return config_.balance_layers
               ? balance_[static_cast<std::size_t>(layer)].bands[return_band_].shares
               : kMirrorShares;
}

bool ExpertCachePolicy::mirror_computes(std::int32_t record) const {
    // The eighths of a layer mix its hot and cold experts, and a change of the share moves one.
    const auto expert = static_cast<std::uint32_t>(record % config_.experts);
    const auto eighth = static_cast<std::int32_t>((expert * 2654435761U) >> 29U);
    static_assert(kMirrorShares == 8);
    return eighth < mirror_share(record / config_.experts);
}

void ExpertCachePolicy::balance(std::span<const float> waits_us) {
    if (balance_.empty() || waits_us.empty()) { return; }
    require(waits_us.size() == balance_.size(), "one wait per layer");
    const double kept       = std::exp2(-1.0 / config_.wait_half_life_rounds);
    const double kept_worth = std::exp2(-1.0 / config_.worth_half_life_rounds);
    for (std::size_t layer = 0; layer < balance_.size(); ++layer) {
        auto& evidence = balance_[layer];
        auto& b        = evidence.bands[return_band_];
        b.waits = kept * b.waits + (waits_us[layer] > config_.min_wait_us ? 1.0 - kept : 0.0);
        b.rounds += 1.0;
        const double worth = std::max(0.0, b.waits * config_.helper_expert_us -
                                               (1.0 - b.waits) * config_.primary_expert_us);
        double& saved      = config_.concurrent_min_width ? b.saved_us : evidence.serial_saved_us;
        saved              = kept_worth * saved + (1.0 - kept_worth) * worth;
        // The effect of the last change shows first.
        if (b.rounds < config_.wait_half_life_rounds) { continue; }
        const std::int32_t change = b.waits > balanced_ + config_.balance_deadband   ? 1
                                    : b.waits < balanced_ - config_.balance_deadband ? -1
                                                                                     : 0;
        const std::int32_t next   = std::clamp(b.shares + change, 0, kMirrorShares);
        if (next == b.shares) { continue; }
        b.shares = next;
        b.rounds = 0.0;
    }
}

double ExpertCachePolicy::raw_value(std::size_t record) const {
    return uses_[record] * saved_us(record);
}

double ExpertCachePolicy::keep_value(std::size_t r, Present present) const {
    const RepeatFit& fit = fits_[fit_of(source_[r])];
    double recent        = recent_uses_[r];
    double rounds        = recent_rounds_;
    if (present != Present::Settled) {
        const double weight = recent_weight_ * recent_growth_;
        recent += present == Present::Used ? weight : 0.0;
        rounds += weight;
    }
    // Before the first round there is no recent use to weigh.
    const double repeat = fit.b > 0.0 && rounds > 0.0 ? fit.b * recent / rounds * rounds_ : 0.0;
    return (fit.a * uses_[r] + repeat) * saved_us(r);
}

void ExpertCachePolicy::fit_repeats() {
    if (++fitted_rounds_ < kFitRounds || config_.repeat_ratio) { return; }
    for (RepeatFit& fit : fits_) {
        fit.a                    = 1.0;
        fit.b                    = 0.0;
        const double determinant = fit.uu * fit.ww - fit.uw * fit.uw;
        // The averages of a class without varied traffic do not tell the two apart.
        constexpr double kSingular = 1e-9;
        if (determinant <= kSingular * fit.uu * fit.ww) { continue; }
        const double b = (fit.wx * fit.uu - fit.ux * fit.uw) / determinant;
        if (b <= 0.0) { continue; }
        const double a = (fit.ux * fit.ww - fit.wx * fit.uw) / determinant;
        fit.a          = std::max(0.0, a);
        fit.b          = a > 0.0 ? b : fit.wx / fit.ww;
    }
}

double ExpertCachePolicy::uses(std::int32_t record) const {
    check_record(record);
    return uses_[static_cast<std::size_t>(record)] / rounds_;
}

double ExpertCachePolicy::value_us(std::int32_t record) const {
    check_record(record);
    return raw_value(static_cast<std::size_t>(record)) / rounds_;
}

double ExpertCachePolicy::keep_us(std::int32_t record) const {
    check_record(record);
    return keep_value(static_cast<std::size_t>(record), Present::Settled) / rounds_;
}

bool ExpertCachePolicy::better(const Ranked& a, const Ranked& b) const {
    if (a.value != b.value) { return a.value > b.value; }
    const bool a_tail = source_[static_cast<std::size_t>(a.record)] == ExpertHome::Host;
    const bool b_tail = source_[static_cast<std::size_t>(b.record)] == ExpertHome::Host;
    if (a_tail != b_tail) { return a_tail; }
    return a.record < b.record;
}

void ExpertCachePolicy::select_return_band(std::int32_t columns) noexcept {
    if (!config_.concurrent_min_width) { return; }
    const bool concurrent = static_cast<std::uint32_t>(columns) >= *config_.concurrent_min_width;
    return_band_          = expert_band(columns) + (concurrent ? kExpertBands : 0);
}

void ExpertCachePolicy::set_columns(double mean_columns) {
    half_life_rounds_ = config_.half_life_columns / mean_columns;
    const auto band   = expert_band(mean_columns);
    if (!config_.concurrent_min_width) { return_band_ = band; }
    for (std::size_t home = 1; home < kExpertHomes; ++home) {
        saved_us_[home] = savings_.us[home][band];
    }
}

void ExpertCachePolicy::count_round(const RoundUse& round) {
    const auto layers = static_cast<std::size_t>(config_.layers);
    require(round.columns > 0 && !round.expert_ids.empty() &&
                round.expert_ids.size() % (layers * static_cast<std::size_t>(round.columns)) == 0,
            "a round needs the routed ids of every layer and column");
    require(std::ranges::all_of(round.expert_ids,
                                [&](std::int32_t e) { return e >= 0 && e < config_.experts; }),
            "a routed id out of range");
    // Predictions for this round from everything before it. The first round has no short average.
    const auto fit_layer    = static_cast<std::size_t>(fitted_rounds_) % kFitStride;
    const auto experts      = static_cast<std::size_t>(config_.experts);
    const double per_round  = 1.0 / rounds_;
    const double per_recent = recent_rounds_ > 0.0 ? 1.0 / recent_rounds_ : 0.0;
    const double kept       = std::exp2(-round.columns / config_.half_life_columns);
    for (RepeatFit& fit : fits_) {
        for (double* sum : {&fit.uu, &fit.uw, &fit.ww, &fit.ux, &fit.wx}) { *sum *= kept; }
    }
    for (std::size_t layer = fit_layer; layer < layers; layer += kFitStride) {
        for (std::size_t r = layer * experts; r < (layer + 1) * experts; ++r) {
            if (source_[r] == ExpertHome::Primary) { continue; }
            const double u = uses_[r] * per_round;
            const double w = recent_uses_[r] * per_recent;
            RepeatFit& fit = fits_[fit_of(source_[r])];
            fit.uu += u * u;
            fit.uw += u * w;
            fit.ww += w * w;
        }
    }
    double shrunk        = 1.0; // by which stored uses are divided before this round's are added
    double recent_shrunk = 1.0;

    weight_ *= std::exp2(round.columns / config_.half_life_columns);
    if (weight_ > kWeightLimit) {
        for (double& uses : uses_) { uses /= weight_; }
        rounds_ /= weight_;
        shrunk  = weight_;
        weight_ = 1.0;
    }
    rounds_ += weight_;
    recent_weight_ *= recent_growth_;
    if (recent_weight_ > kWeightLimit) {
        for (double& uses : recent_uses_) { uses /= recent_weight_; }
        recent_rounds_ /= recent_weight_;
        recent_shrunk  = recent_weight_;
        recent_weight_ = 1.0;
    }
    recent_rounds_ += recent_weight_;
    const auto count_use = [&](std::size_t layer, std::size_t r) {
        uses_[r] += weight_;
        if (source_[r] == ExpertHome::Primary) { return; }
        if (layer % kFitStride == fit_layer) {
            RepeatFit& fit = fits_[fit_of(source_[r])];
            fit.ux += (uses_[r] - weight_) * shrunk * per_round;
            fit.wx += recent_uses_[r] * recent_shrunk * per_recent;
        }
        recent_uses_[r] += recent_weight_;
    };
    const std::size_t per_layer = round.expert_ids.size() / layers;
    for (std::size_t layer = 0; layer < layers; ++layer) {
        for (const std::int32_t expert : round.expert_ids.subspan(layer * per_layer, per_layer)) {
            const auto e = static_cast<std::size_t>(expert);
            routed_[e / 64] |= std::uint64_t{1} << (e % 64);
        }
        for (std::size_t word = 0; word < routed_.size(); ++word) {
            for (std::uint64_t bits = std::exchange(routed_[word], 0); bits != 0;
                 bits &= bits - 1) {
                count_use(layer, layer * experts + word * 64 +
                                     static_cast<std::size_t>(std::countr_zero(bits)));
            }
        }
    }
    fit_repeats();
    if (recent_count_ == kMeanRounds) {
        recent_columns_ -= recent_[recent_next_];
    } else {
        ++recent_count_;
    }
    recent_[recent_next_] = round.columns;
    recent_next_          = (recent_next_ + 1) % kMeanRounds;
    recent_columns_ += round.columns;
    set_columns(static_cast<double>(recent_columns_) / static_cast<double>(recent_count_));
    select_return_band(round.columns);
}

// --- Slots --------------------------------------------------------------------------------------

void ExpertCachePolicy::set_state(std::int32_t slot, SlotState state) {
    SlotState& present = state_[static_cast<std::size_t>(slot)];
    --state_count_[static_cast<std::size_t>(present)];
    ++state_count_[static_cast<std::size_t>(state)];
    present = state;
}

void ExpertCachePolicy::place(std::int32_t record, std::int32_t slot, SlotState state) {
    const auto r                           = static_cast<std::size_t>(record);
    slot_[r]                               = slot;
    owner_[static_cast<std::size_t>(slot)] = record;
    set_state(slot, state);
}

void ExpertCachePolicy::clear(std::int32_t slot, SlotState state) {
    const auto s = static_cast<std::size_t>(slot);
    if (owner_[s] >= 0) {
        slot_[static_cast<std::size_t>(owner_[s])] = -1;
        owner_[s]                                  = -1;
    }
    set_state(slot, state);
}

std::int32_t ExpertCachePolicy::held_slots() const noexcept {
    return slots() - count_of(SlotState::Lent) - count_of(SlotState::Staging);
}

std::vector<ExpertCachePolicy::Ranked> ExpertCachePolicy::worst(std::size_t count) const {
    const auto worse = [this](const Ranked& a, const Ranked& b) { return better(b, a); };
    First<Ranked, decltype(worse)> copies(count, worse);
    if (count == 0) { return copies.take(); }
    for (std::size_t s = 0; s < owner_.size(); ++s) {
        if (state_[s] != SlotState::Resident || is_pinned_[s] != 0) { continue; }
        const auto r = static_cast<std::size_t>(owner_[s]);
        double value = keep_value(r, Present::Settled);
        if (is_claimed_[s] != 0) { value -= config_.arrival_charge_uses * weight_ * saved_us(r); }
        copies.offer({value, owner_[s], static_cast<std::int32_t>(s)});
    }
    return copies.take();
}

// --- Decisions ----------------------------------------------------------------------------------

void ExpertCachePolicy::require_settled() const {
    if (layer_ >= 0 || published_round_) {
        throw std::logic_error("expert cache: the present round is not settled");
    }
}

void ExpertCachePolicy::begin_published_round() {
    require_settled();
    published_round_ = true;
}

void ExpertCachePolicy::require_unpinned() const {
    if (!pins_.empty()) {
        throw std::logic_error("expert cache: a prefill still reads copies of the cache");
    }
}

void ExpertCachePolicy::pin(std::int32_t slot) {
    require(record_of(slot) >= 0, "only a resident copy is pinned");
    std::uint8_t& pinned = is_pinned_[static_cast<std::size_t>(slot)];
    if (std::exchange(pinned, std::uint8_t{1}) == 0) { pins_.push_back(slot); }
}

void ExpertCachePolicy::unpin_all() noexcept {
    for (const std::int32_t slot : pins_) { is_pinned_[static_cast<std::size_t>(slot)] = 0; }
    pins_.clear();
}

void ExpertCachePolicy::begin_layer(std::int32_t layer, std::span<const std::int32_t> expert_ids) {
    require(layer >= 0 && layer < config_.layers, "layer out of range");
    require(std::ranges::all_of(expert_ids,
                                [&](std::int32_t e) { return e >= 0 && e < config_.experts; }),
            "a routed id out of range");
    if (published_round_ || layer <= layer_) {
        throw std::logic_error("expert cache: demand layers require an ordered host round");
    }
    layer_ = layer;
    for (const std::int32_t expert : expert_ids) {
        used_[static_cast<std::size_t>(layer) * static_cast<std::size_t>(config_.experts) +
              static_cast<std::size_t>(expert)] = 1;
    }
}

std::int32_t ExpertCachePolicy::replace_for(std::int32_t record) {
    const auto worse_on_top = [&](const Ranked& a, const Ranked& b) { return better(a, b); };
    for (std::int32_t victim = victim_layers_ * config_.experts; victim < layer_ * config_.experts;
         ++victim) {
        const auto v            = static_cast<std::size_t>(victim);
        const std::int32_t slot = slot_[v];
        if (slot < 0 || used_[v] != 0 ||
            state_[static_cast<std::size_t>(slot)] != SlotState::Resident) {
            continue;
        }
        victims_.push_back({keep_value(v, Present::Unused), victim, slot});
        std::ranges::push_heap(victims_, worse_on_top);
    }
    victim_layers_ = layer_;
    // A copy may have been pinned since it became a candidate; it is none for the rest of the
    // round.
    while (!victims_.empty() && is_pinned_[static_cast<std::size_t>(victims_.front().slot)] != 0) {
        std::ranges::pop_heap(victims_, worse_on_top);
        victims_.pop_back();
    }
    const double arriving = keep_value(static_cast<std::size_t>(record), Present::Used);
    if (victims_.empty() || victims_.front().value >= arriving) { return -1; }
    std::ranges::pop_heap(victims_, worse_on_top);
    const Ranked victim = victims_.back();
    victims_.pop_back();
    clear(victim.slot, SlotState::Empty);
    ++stats_.replaced;
    return victim.record;
}

void ExpertCachePolicy::require_absent_tail(std::int32_t record) const {
    check_record(record);
    const auto r = static_cast<std::size_t>(record);
    require(source_[r] == ExpertHome::Host, "only a tail record is read on demand");
    require(record / config_.experts == layer_ && used_[r] != 0,
            "the present layer does not route the record");
    require(slot_[r] < 0 || state_[static_cast<std::size_t>(slot_[r])] == SlotState::Filling,
            "the record is resident or claimed already");
}

void ExpertCachePolicy::read_in_place(std::int32_t record) {
    require_absent_tail(record);
    read_tail_ = true;
    in_place_.push_back(record);
    ++stats_.mapped_reads;
}

CacheClaim ExpertCachePolicy::claim_demand(std::int32_t record) {
    require_absent_tail(record);
    const auto r = static_cast<std::size_t>(record);
    read_tail_   = true;
    CacheClaim claim;
    if (slot_[r] < 0 && count_of(SlotState::Empty) == 0) { claim.dropped = replace_for(record); }
    if (slot_[r] >= 0 || count_of(SlotState::Empty) == 0) {
        ++stats_.mapped_reads;
        return claim;
    }
    claim.slot = *std::ranges::find_if(preference_, [&](std::int32_t s) {
        return state_[static_cast<std::size_t>(s)] == SlotState::Empty;
    });
    place(record, claim.slot, SlotState::Arriving);
    claimed_.push_back(claim.slot);
    ++stats_.demand_copies;
    return claim;
}

void ExpertCachePolicy::open_ready(CachePlan& plan) {
    const std::int32_t missing = config_.ready_slots - count_of(SlotState::Empty);
    if (missing <= 0) { return; }
    for (const Ranked& copy : worst(static_cast<std::size_t>(missing))) {
        plan.dropped.push_back(copy.record);
        clear(copy.slot, SlotState::Empty);
    }
}

bool ExpertCachePolicy::from_bank(std::size_t record) const {
    return source_[record] != ExpertHome::Host && !placement_.host_copy[record];
}

double ExpertCachePolicy::repaid(std::size_t record) const {
    return (from_bank(record) ? config_.bank_fill_cost_us : config_.fill_cost_us) /
           half_life_rounds_ * rounds_;
}

void ExpertCachePolicy::add_fills(CachePlan& plan, std::int32_t limit) {
    // All values here are times rounds_.
    const double worthy = config_.demand_min_us * rounds_;
    const auto before   = [this](const Ranked& a, const Ranked& b) { return better(a, b); };
    // The absent records most likely needed next, of those that repay their copy in the long run.
    First<Ranked, decltype(before)> best(
        static_cast<std::size_t>(std::max(0, limit - count_of(SlotState::Filling))), before);
    worthy_                   = 0;
    std::int32_t empty_beyond = count_of(SlotState::Empty) - config_.ready_slots;
    const auto may_displace   = [&](std::int32_t record) {
        return config_.tail_fills_displace ||
               source_[static_cast<std::size_t>(record)] != ExpertHome::Host;
    };
    for (const std::int32_t record : copyable_) {
        const auto r       = static_cast<std::size_t>(record);
        const double value = raw_value(r);
        // Mirrors from the banks use what is free, but move no chat out of the way.
        worthy_ += value >= worthy && !from_bank(r) ? 1 : 0;
        if (value > repaid(r) && slot_[r] < 0 && (empty_beyond > 0 || may_displace(record))) {
            best.offer({keep_value(r, Present::Settled), record, -1});
        }
    }
    const std::vector<Ranked> candidates = best.take();
    if (candidates.empty()) { return; }
    std::size_t next = 0;
    for (const std::int32_t slot : preference_) {
        if (empty_beyond <= 0 || next == candidates.size()) { break; }
        if (state_[static_cast<std::size_t>(slot)] != SlotState::Empty) { continue; }
        plan.fills.push_back({candidates[next].record, slot});
        place(candidates[next++].record, slot, SlotState::Filling);
        --empty_beyond;
    }
    const std::vector<Ranked> victims = worst(candidates.size() - next);
    // The deadband depends on the candidate's class, so a later candidate can pass where an
    // earlier one failed against the same victim.
    for (std::size_t v = 0; next < candidates.size() && v < victims.size(); ++next) {
        const Ranked& candidate = candidates[next];
        if (!may_displace(candidate.record)) { continue; }
        const double deadband =
            config_.deadband_uses * weight_ * saved_us(static_cast<std::size_t>(candidate.record));
        const double lead = raw_value(static_cast<std::size_t>(candidate.record)) -
                            raw_value(static_cast<std::size_t>(victims[v].record));
        if (candidate.value - victims[v].value <= deadband ||
            lead <= std::max(repaid(static_cast<std::size_t>(candidate.record)), deadband)) {
            continue;
        }
        plan.dropped.push_back(victims[v].record);
        clear(victims[v].slot, SlotState::Empty);
        plan.fills.push_back({candidate.record, victims[v].slot});
        place(candidate.record, victims[v].slot, SlotState::Filling);
        ++v;
    }
    stats_.fills += plan.fills.size();
}

void ExpertCachePolicy::add_read_fills(CachePlan& plan, std::int32_t limit) {
    for (const std::int32_t record : in_place_) {
        if (count_of(SlotState::Filling) >= limit) { break; }
        const auto r = static_cast<std::size_t>(record);
        if (slot_[r] >= 0) { continue; }
        std::int32_t slot = -1;
        if (count_of(SlotState::Empty) > config_.ready_slots) {
            slot = *std::ranges::find_if(preference_, [&](std::int32_t s) {
                return state_[static_cast<std::size_t>(s)] == SlotState::Empty;
            });
        } else {
            const std::vector<Ranked> victim = worst(1);
            const double arriving            = keep_value(r, Present::Settled) -
                                               config_.arrival_charge_uses * weight_ * saved_us(r);
            if (victim.empty() || victim.front().value >= arriving) { continue; }
            slot = victim.front().slot;
            plan.dropped.push_back(victim.front().record);
            clear(slot, SlotState::Empty);
        }
        plan.fills.push_back({record, slot});
        place(record, slot, SlotState::Filling);
        ++stats_.fills;
    }
    in_place_.clear();
}

CachePlan ExpertCachePolicy::settle(const RoundUse& round, std::int32_t max_fills,
                                    std::int32_t max_read_fills) {
    count_round(round);
    return settle_counted(round.waits_us, max_fills, max_read_fills);
}

CachePlan ExpertCachePolicy::settle_counted(std::span<const float> waits_us, std::int32_t max_fills,
                                            std::int32_t max_read_fills) {
    for (const std::int32_t slot : claimed_) {
        set_state(slot, SlotState::Resident);
        is_claimed_[static_cast<std::size_t>(slot)] = 1;
    }
    balance(waits_us);
    CachePlan plan;
    open_ready(plan);
    for (const std::int32_t slot : claimed_) { is_claimed_[static_cast<std::size_t>(slot)] = 0; }
    claimed_.clear();
    add_read_fills(plan, max_read_fills);
    add_fills(plan, std::min(max_fills,
                             read_tail_ ? config_.fills_after_reads : config_.fills_after_quiet));
    read_tail_ = false;
    std::ranges::fill(used_, std::uint8_t{0});
    layer_ = -1;
    victims_.clear();
    victim_layers_ = 0;

    if (config_.slots_per_extent > 0) {
        const auto beyond_fixed = static_cast<double>(worthy_ - config_.fixed_slots);
        const double wanted     = std::max(0.0, beyond_fixed) / config_.slots_per_extent;
        smooth_demand_ += (wanted - smooth_demand_) / static_cast<double>(kMeanRounds);
        // The mean only approaches 0, and one extent would remain for ever.
        if (wanted == 0.0 && smooth_demand_ < kNoDemand) { smooth_demand_ = 0.0; }
        if (std::abs(smooth_demand_ - demand_extents_) >= 1.0) {
            demand_extents_ =
                std::min(config_.extents, static_cast<std::int32_t>(std::ceil(smooth_demand_)));
        }
    }
    published_round_ = false;
    return plan;
}

CachePlan ExpertCachePolicy::plan_fills(std::int32_t max_fills) {
    require_settled();
    CachePlan plan;
    add_fills(plan, max_fills);
    return plan;
}

void ExpertCachePolicy::fill_done(std::int32_t slot) {
    require(slot >= 0 && slot < slots() &&
                state_[static_cast<std::size_t>(slot)] == SlotState::Filling,
            "no copy is under way into this slot");
    place(owner_[static_cast<std::size_t>(slot)], slot, SlotState::Resident);
}

CachePlan ExpertCachePolicy::vacate(std::span<const std::int32_t> slots, SlotState state) {
    CachePlan plan;
    std::vector<bool> leaving(owner_.size(), false);
    for (const std::int32_t slot : slots) {
        const auto s = static_cast<std::size_t>(slot);
        leaving[s]   = true;
        if (state_[s] == SlotState::Filling) {
            plan.cancelled.push_back({owner_[s], slot});
            clear(slot, SlotState::Empty);
        }
    }
    // The slots outside that can hold copies, less the ready ones, take the most valuable copies
    // of all.
    std::int32_t outside = 0;
    for (std::size_t s = 0; s < owner_.size(); ++s) {
        outside +=
            !leaving[s] && (state_[s] == SlotState::Resident || state_[s] == SlotState::Empty) ? 1
                                                                                               : 0;
    }
    const std::int32_t kept = std::max(0, outside - config_.ready_slots);
    const std::int32_t lost = count_of(SlotState::Resident) - kept;
    if (lost > 0) {
        for (const Ranked& copy : worst(static_cast<std::size_t>(lost))) {
            plan.dropped.push_back(copy.record);
            clear(copy.slot, SlotState::Empty);
        }
    }
    // Every copy still inside has an empty slot outside.
    auto to = preference_.begin();
    for (const std::int32_t from : slots) {
        const auto f = static_cast<std::size_t>(from);
        if (state_[f] == SlotState::Resident) {
            while (leaving[static_cast<std::size_t>(*to)] ||
                   state_[static_cast<std::size_t>(*to)] != SlotState::Empty) {
                ++to;
            }
            const std::int32_t record = owner_[f];
            plan.moves.push_back({.record = record, .from = from, .to = *to});
            clear(from, SlotState::Empty);
            place(record, *to, SlotState::Resident);
        }
        clear(from, state);
    }
    stats_.moves += plan.moves.size();
    return plan;
}

CachePlan ExpertCachePolicy::reclaim(std::span<const std::int32_t> extents) {
    require_settled();
    require_unpinned();
    CachePlan plan = vacate(extent_slots(extents, true), SlotState::Lent);
    stats_.kv_drops += plan.dropped.size();
    return plan;
}

void ExpertCachePolicy::give_back(std::span<const std::int32_t> extents) {
    require_settled();
    for (const std::int32_t slot : extent_slots(extents, false)) {
        set_state(slot, SlotState::Empty);
    }
}

CachePlan ExpertCachePolicy::begin_staging(std::int32_t count, std::vector<std::int32_t>& slots) {
    require(count >= 0, "a negative number of staging slots");
    require_settled();
    require_unpinned();
    if (count_of(SlotState::Staging) != 0) {
        throw std::logic_error("expert cache: a prefill already holds the staging slots");
    }
    slots.resize(static_cast<std::size_t>(config_.fixed_slots));
    std::iota(slots.begin(), slots.end(), 0);
    const auto rank = [&](std::int32_t slot) {
        switch (state_[static_cast<std::size_t>(slot)]) {
        case SlotState::Empty:
            return 0;
        case SlotState::Resident:
            return 1;
        default:
            return 2;
        }
    };
    std::ranges::stable_sort(slots, [&](std::int32_t a, std::int32_t b) {
        if (rank(a) != rank(b)) { return rank(a) < rank(b); }
        if (rank(a) != 1) { return false; }
        const auto copy = [&](std::int32_t slot) {
            const std::int32_t record = owner_[static_cast<std::size_t>(slot)];
            return Ranked{keep_value(static_cast<std::size_t>(record), Present::Settled), record,
                          slot};
        };
        return better(copy(b), copy(a));
    });
    slots.resize(static_cast<std::size_t>(std::min(count, config_.staging_slots)));
    return vacate(slots, SlotState::Staging);
}

void ExpertCachePolicy::end_staging() {
    if (published_round_) { require_settled(); }
    for (std::int32_t slot = 0; slot < config_.fixed_slots; ++slot) {
        if (state_[static_cast<std::size_t>(slot)] == SlotState::Staging) {
            set_state(slot, SlotState::Empty);
        }
    }
}

// --- Views and checks ---------------------------------------------------------------------------

std::int32_t ExpertCachePolicy::slot_of(std::int32_t record) const {
    check_record(record);
    const std::int32_t slot = slot_[static_cast<std::size_t>(record)];
    return slot >= 0 && state_[static_cast<std::size_t>(slot)] == SlotState::Resident ? slot : -1;
}

std::int32_t ExpertCachePolicy::record_of(std::int32_t slot) const {
    require(slot >= 0 && slot < slots(), "slot out of range");
    const auto s = static_cast<std::size_t>(slot);
    return state_[s] == SlotState::Resident ? owner_[s] : -1;
}

bool ExpertCachePolicy::extent_held(std::int32_t extent) const {
    require(extent >= 0 && extent < config_.extents && config_.slots_per_extent > 0,
            "extent out of range");
    return state_[static_cast<std::size_t>(extent_slot(extent))] != SlotState::Lent;
}

void ExpertCachePolicy::check_record(std::int32_t record) const {
    require(record >= 0 && static_cast<std::size_t>(record) < uses_.size(), "record out of range");
}

std::vector<std::int32_t> ExpertCachePolicy::extent_slots(std::span<const std::int32_t> extents,
                                                          bool held) const {
    std::vector<bool> named(static_cast<std::size_t>(config_.extents), false);
    std::vector<std::int32_t> slots;
    for (const std::int32_t extent : extents) {
        if (extent_held(extent) != held) {
            throw std::logic_error("expert cache: extent " + std::to_string(extent) +
                                   (held ? " is already lent" : " is already held"));
        }
        require(!named[static_cast<std::size_t>(extent)], "an extent named twice");
        named[static_cast<std::size_t>(extent)] = true;
        for (std::int32_t slot = extent_slot(extent); slot < extent_slot(extent + 1); ++slot) {
            slots.push_back(slot);
        }
    }
    return slots;
}

} // namespace ninfer::targets::mistral5
