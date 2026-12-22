#include "runtime/expert_offload/expert_helper_set.h"

#include "core/arena.h"
#include "core/hip_device.h"
#include "ninfer/ops/moe_expert_record.h"
#include "runtime/expert_offload/expert_helper_device.h"
#include "runtime/expert_offload/expert_model.h"
#include "runtime/expert_offload/helper_round_coordination.h"
#include "runtime/expert_offload/moe_residency_entries.h"
#include "runtime/expert_offload/round_geometry.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <exception>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::runtime::expert_offload {
namespace {

// Helper VRAM the MoE family's RAM pool registration takes for a host tail of `tail_bytes`: the
// store packs records into chunks of at most kExpertHostChunkBytes, so it has at most one chunk
// per started span of that size less the largest record, and the slack is one more chunk.
std::size_t moe_pool_registration(const ExpertHelper& helper, std::size_t tail_bytes) {
    constexpr std::size_t kSpan =
        kExpertHostChunkBytes - static_cast<std::size_t>(ops::kMoeNvfp4RecordBytes);
    const std::size_t chunks = (tail_bytes + kSpan - 1) / kSpan + 1;
    return helper.registration_bytes(tail_bytes + kMoeRamSlackBytes, chunks);
}

// The MoE helper placement covers every record of every layer, and its routing counts are the
// same shape.
std::vector<ops::MoeExpertCodec> codec_map(const ExpertOffloadModel& model) {
    const MoeExpertRecords& moe = moe_records(model);
    const std::size_t records   = expert_record_count(model);
    if (moe.codecs.size() != records ||
        moe.layers.size() != static_cast<std::size_t>(kMoeOffloadLayers) ||
        model.placement_counts.size() != records) {
        throw std::invalid_argument("expert helper needs all 48 expert layers and their counts");
    }
    return {moe.codecs.begin(), moe.codecs.end()};
}

constexpr std::size_t kHot  = 0;
constexpr std::size_t kCold = 1;

ExpertHelperRole role_of(std::size_t index) {
    return index == kHot ? ExpertHelperRole::Hot : ExpertHelperRole::Cold;
}
} // namespace

ExpertHelperSet::ExpertHelperSet(const ExpertOffloadModel& model,
                                 const ExpertHelperSetOptions& options, void* cuda_stream)
    : instances_(options.instances), residency_(options.residency) {
    const bool shared = options.instances == ExpertHelperInstances::SharedDeviceTest;
    if (shared ? options.pcis.size() != 1 || options.roles
               : options.pcis.empty() || options.pcis.size() > kMaxExpertHelpers ||
                     options.roles.has_value() != (options.pcis.size() == kMaxExpertHelpers)) {
        throw std::logic_error("expert helper set: one or two addresses, roles exactly with two, "
                               "and one address for the shared-device test");
    }
    count_ = shared ? kMaxExpertHelpers : options.pcis.size();
    if (shared) {
        pcis_ = {options.pcis[0], options.pcis[0]};
        description_ =
            "expert-helper set: two-instance test on " + options.pcis[0] + " (hot, then cold)";
    } else if (options.roles) {
        pcis_        = {options.pcis[options.roles->hot], options.pcis[options.roles->cold()]};
        description_ = targets::describe(*options.roles, options.pcis);
    } else {
        pcis_[kHot]  = options.pcis[0];
        description_ = "expert-helper set: " + options.pcis[0] + " (hot)";
    }
    const auto decode = count_ == kMaxExpertHelpers && !moe_family(model)
                            ? ExpertDecodeStorage::Direct
                            : ExpertDecodeStorage::Staged;
    for (std::size_t index = 0; index < count_; ++index) {
        attributed(index, [&] {
            helpers_[index] = std::make_unique<ExpertHelper>(
                model, pcis_[index], role_of(index), options.lanes, options.round_width,
                options.prefill_tokens, options.pipeline, options.sides, options.residency, decode,
                cuda_stream);
        });
    }
    if (options.partial_magnitude_limit) {
        partials_ = std::make_unique<PartialFaultMonitor>(
            count_, helpers_[kHot]->cuda_view().rounds[0].mailbox.geometry.layers,
            *options.partial_magnitude_limit);
    }
    if (count_ == kMaxExpertHelpers) { std::fprintf(stderr, "%s\n", description_.c_str()); }
}

ExpertHelperSet::~ExpertHelperSet() {
    // Every helper joins before any is destroyed: a helper's copies may use a shared range that
    // the other's failure would otherwise leave registered over freed memory, or unregister under.
    cancel_and_drain();
    bool settled = !retain_;
    for (std::size_t index = 0; index < count_; ++index) {
        settled = helpers_[index]->settle_for_teardown() && settled;
    }
    if (settled) {
        for (std::size_t index = count_; index-- > 0;) { helpers_[index].reset(); }
        ram_registrations_.clear();
        upload_registration_.reset();
        return;
    }
    for (auto& helper : helpers_) {
        [[maybe_unused]] ExpertHelper* const leaked = helper.release();
    }
    for (auto& registration : ram_registrations_) {
        [[maybe_unused]] HipSharedHostRegistration* const leaked = registration.release();
    }
    [[maybe_unused]] HipSharedHostRegistration* const upload = upload_registration_.release();
    [[maybe_unused]] auto* const readback_registration       = iq_readback_registration_.release();
    [[maybe_unused]] auto* const readback                    = iq_readback_.release();
    [[maybe_unused]] auto* const partials                    = partials_.release();
    if (retain_backing_) { retain_backing_(); }
    std::fprintf(stderr,
                 "expert helper set retaining %zu helpers, %zu RAM-pool registrations and their "
                 "backing memory until process exit after a failed join or drain\n",
                 count_, ram_registrations_.size());
}

ExpertHelper& ExpertHelperSet::helper(ExpertHelperRole role) const {
    const std::size_t index = role == ExpertHelperRole::Hot ? kHot : kCold;
    if (index >= count_) { throw std::logic_error("expert helper set has no cold helper"); }
    return *helpers_[index];
}

template <class Step>
void ExpertHelperSet::attributed(std::size_t owner, Step&& step) {
    std::array<std::size_t, kMaxExpertHelpers> before{};
    for (std::size_t index = 0; index < count_; ++index) {
        if (index != owner && helpers_[index]) {
            before[index] = helpers_[index]->free_device_bytes();
        }
    }
    std::forward<Step>(step)();
    for (std::size_t index = 0; index < count_; ++index) {
        if (index == owner || !helpers_[index]) { continue; }
        const std::size_t after = helpers_[index]->free_device_bytes();
        if (after > before[index]) {
            throw HipError("expert helper " + pcis_[index] + " free VRAM grew during a startup " +
                           "step of helper " + pcis_[owner] +
                           "; restart with the helper devices otherwise idle");
        }
        if (instances_ == ExpertHelperInstances::SharedDeviceTest) {
            helpers_[index]->add_foreign_use(before[index] - after);
        } else {
            helpers_[index]->add_registration_use(before[index] - after);
        }
    }
    // Sampling binds the other device; later HIP work need not rebind, so the hot one is current.
    if (helpers_[kHot]) { helpers_[kHot]->bind_device(); }
}

ExpertHelperSet::Plan ExpertHelperSet::plan_banks(const ExpertOffloadModel& model,
                                                  const ExpertSlotPlan& fixed,
                                                  std::size_t primary_flex_slots) const {
    const auto codecs   = codec_map(model);
    const bool adaptive = residency_ == ExpertResidencyMode::Adaptive;
    if (count_ == 1) {
        // A smaller bank leaves a larger tail to register, so the bank and the registration
        // reserve it implies are a fixed point. The reserve only grows, by a fraction of the
        // bank it takes, so the iteration ends quickly.
        const ExpertHelper& helper = hot();
        std::size_t registration   = 0;
        for (int iteration = 0; iteration < 32; ++iteration) {
            const std::optional<ExpertBankBudget> budget = helper.bank_budget(registration);
            if (!budget) { break; }
            ExpertHelperPlacement candidate =
                plan_expert_helper(codecs, model.placement_counts, fixed.slots, budget->free_bytes,
                                   budget->reserve_bytes, primary_flex_slots);
            if (!adaptive) { return {.placement = std::move(candidate)}; }
            const std::size_t needed =
                moe_pool_registration(helper, candidate.tail_bytes[0] + candidate.tail_bytes[1]);
            if (needed <= registration) {
                return {.placement = std::move(candidate), .registration_bytes = {registration, 0}};
            }
            registration = needed;
        }
        throw HipError("expert helper " + pcis_[kHot] +
                       " cannot reserve the RAM pool's registration beside its bank");
    }
    // Two helpers leave T empty, so the RAM pool is the adaptive slack alone, which both helpers
    // map: each budget reserves its registration.
    Plan plan;
    std::array<ExpertBankBudget, kMaxExpertHelpers> budgets{};
    for (std::size_t index = 0; index < count_; ++index) {
        // register_ram_pool charges a shared device's registration once, to the hot instance.
        const bool charged =
            adaptive && (index == kHot || instances_ != ExpertHelperInstances::SharedDeviceTest);
        const std::size_t registration = charged ? moe_pool_registration(*helpers_[index], 0) : 0;
        const std::optional<ExpertBankBudget> budget = helpers_[index]->bank_budget(registration);
        if (!budget) {
            throw HipError("expert helper " + pcis_[index] +
                           " has no free VRAM beyond its non-record reserve");
        }
        budgets[index] =
            instances_ == ExpertHelperInstances::SharedDeviceTest
                ? ExpertBankBudget{.free_bytes = budget->reserve_bytes + kExpertHelperTestBankBytes,
                                   .reserve_bytes = budget->reserve_bytes}
                : *budget;
        plan.registration_bytes[index] = registration;
    }
    plan.placement = plan_expert_helper_pair(codecs, model.placement_counts, fixed.slots,
                                             budgets[kHot], budgets[kCold], primary_flex_slots);
    return plan;
}

ExpertHelperPlacement ExpertHelperSet::plan(const ExpertOffloadModel& model,
                                            const ExpertSlotPlan& fixed_primary,
                                            std::size_t primary_flex_slots) const {
    return plan_banks(model, fixed_primary, primary_flex_slots).placement;
}

void ExpertHelperSet::place(const ExpertOffloadModel& model, const ExpertSlotPlan& fixed_primary,
                            std::size_t primary_flex_slots, std::span<std::byte> upload_source,
                            std::size_t upload_fences) {
    if (placed_) { throw std::logic_error("expert helper placement is already set"); }
    Plan plan = plan_banks(model, fixed_primary, primary_flex_slots);
    // Every helper's bank and the record pass rest on the tiers' invariant.
    plan.placement.validate(moe_records(model).codecs);
    const ExpertHelperPlacement& placement = placement_.emplace(std::move(plan.placement));
    const ExpertSlotPlan& primary          = primary_.emplace(fixed_primary);
    std::array<std::vector<bool>, kMaxExpertHelpers> banks;
    for (std::size_t index = 0; index < count_; ++index) {
        const ExpertPlacementTier tier =
            index == kHot ? ExpertPlacementTier::Helper : ExpertPlacementTier::ColdHelper;
        banks[index].resize(expert_record_count(model));
        for (std::size_t i = 0; i < banks[index].size(); ++i) {
            banks[index][i] = placement.tier(i) == tier;
        }
    }
    place_banks(model, banks, primary_flex_slots, plan.registration_bytes, upload_source,
                upload_fences);
    // P, H and T per codec (NVFP4/F3): counts, bytes and CALIB route share, and with two helpers
    // the cold bank (T is then empty). P fills the fixed slots; the F3 records of T are admitted
    // into the flex slots, and the F3 records of the banks (the mirror domain) can compete with
    // the tail for cache-held flex slots.
    std::string cold;
    if (placement.cold) {
        const ExpertColdBank& bank = *placement.cold;
        std::ostringstream out;
        out << " cold=" << bank.counts[0] << '/' << bank.counts[1] << " (" << bank.bytes[0] << '/'
            << bank.bytes[1] << " B, " << bank.routes << ')';
        cold = out.str();
    }
    std::fprintf(
        stderr,
        "expert-helper tiers P=%d/%d (%zu/%zu B, %llu routes) H=%d/%d (%zu/%zu B, %llu) "
        "T=%d/%d (%zu/%zu B, %llu) of %llu routes; fixed-slots=%d/%d flex-slots-F3=%zu "
        "admit-F3=%d mirror-domain-F3=%d full-coverage=%d bank-order=%s%s\n",
        placement.primary_counts[0], placement.primary_counts[1], placement.primary_bytes[0],
        placement.primary_bytes[1], static_cast<unsigned long long>(placement.primary_routes),
        placement.helper_counts[0], placement.helper_counts[1], placement.helper_bytes[0],
        placement.helper_bytes[1], static_cast<unsigned long long>(placement.helper_routes),
        placement.tail_counts[0], placement.tail_counts[1], placement.tail_bytes[0],
        placement.tail_bytes[1], static_cast<unsigned long long>(placement.tail_routes),
        static_cast<unsigned long long>(placement.total_routes), primary.slots[0], primary.slots[1],
        primary_flex_slots, placement.admission_count, placement.mirror_count,
        placement.full_coverage,
        placement.bank_order == ExpertBankOrder::Nvfp4First ? "nvfp4-first" : "ratio",
        cold.c_str());
    const auto toolchain = expert_helper_toolchain();
    std::fprintf(stderr,
                 "expert-helper HIP-clang=%.*s primary-flex-F3=%zu remaining-codecs=%d/%d\n",
                 static_cast<int>(toolchain.size()), toolchain.data(), primary_flex_slots,
                 placement.remaining_counts[0], placement.remaining_counts[1]);
    // The hot (or only) helper's bank per layer.
    for (std::size_t l = 0; l < static_cast<std::size_t>(kMoeOffloadLayers); ++l) {
        std::fprintf(
            stderr, "expert-helper layer=%zu counts=%d/%d codec-bytes=%zu/%zu\n", l,
            placement.layer_counts[l][0], placement.layer_counts[l][1],
            static_cast<std::size_t>(placement.layer_counts[l][0]) * ops::kMoeNvfp4RecordBytes,
            static_cast<std::size_t>(placement.layer_counts[l][1]) * ops::kMoeF3RecordBytes);
    }
}

void ExpertHelperSet::prepare_upload(std::span<std::byte> upload_source) {
    if (placed_ || upload_registration_) {
        throw std::logic_error("expert helper upload source is already prepared");
    }
    // Registered as the hot helper's step: on a shared device the cold instance counts it as
    // foreign, on a distinct one as its own registration use.
    attributed(kHot, [&] {
        upload_registration_ = std::make_unique<HipSharedHostRegistration>(
            upload_source.data(), upload_source.size(),
            std::span<const HipDevice* const>(devices().data(), count_));
    });
    // The check's VRAM is freed again before each helper's placement measurement.
    qualify_aliases(*upload_registration_);
}

void ExpertHelperSet::prepare_iq_readback(std::size_t record_bytes) {
    if (placed_ || iq_readback_ || record_bytes < 4096 || record_bytes % 4096 != 0) {
        throw std::logic_error("expert helper: invalid IQ readback staging");
    }
    iq_readback_   = std::make_unique<PinnedHostBuffer>(record_bytes, 4096);
    const auto all = devices();
    attributed(kHot, [&] {
        iq_readback_registration_ = std::make_unique<HipSharedHostRegistration>(
            iq_readback_->data(), iq_readback_->size(), std::span(all).first(count_));
    });
    qualify_aliases(*iq_readback_registration_);
}

std::span<std::byte> ExpertHelperSet::iq_readback_staging() const noexcept {
    return iq_readback_registration_ ? iq_readback_registration_->host() : std::span<std::byte>{};
}

void ExpertHelperSet::place_banks(
    const ExpertOffloadModel& model, const std::array<std::vector<bool>, kMaxExpertHelpers>& banks,
    std::size_t primary_flex_slots,
    const std::array<std::size_t, kMaxExpertHelpers>& registration_bytes,
    std::span<std::byte> upload_source, std::size_t upload_fences, std::size_t iq_spare_bytes,
    std::span<const std::vector<bool>> iq_durable) {
    if (!upload_registration_) {
        prepare_upload(upload_source);
    } else if (upload_registration_->host().data() != upload_source.data() ||
               upload_registration_->host().size() != upload_source.size()) {
        throw std::invalid_argument(
            "expert helper placement must reuse its prepared upload source");
    }
    placed_ = true;
    for (std::size_t index = 0; index < count_; ++index) {
        attributed(index, [&] {
            helpers_[index]->place(model, banks[index], primary_flex_slots,
                                   registration_bytes[index], upload_source, upload_fences,
                                   iq_readback_staging(), iq_spare_bytes,
                                   iq_durable.empty() ? nullptr : &iq_durable[index]);
        });
    }
}

const ExpertHelperPlacement& ExpertHelperSet::placement() const {
    if (!placement_) { throw std::logic_error("expert helper placement before place"); }
    return *placement_;
}

const ExpertSlotPlan& ExpertHelperSet::primary_plan() const {
    if (!primary_) { throw std::logic_error("expert helper primary plan before place"); }
    return *primary_;
}

void ExpertHelperSet::finish_upload() {
    for (std::size_t index = 0; index < count_; ++index) { helpers_[index]->finish_upload(); }
    // Each helper's service baseline is sampled without the registration's page tables.
    upload_registration_.reset();
    for (std::size_t index = 0; index < count_; ++index) { helpers_[index]->begin_service(); }
}

void ExpertHelperSet::release_upload() noexcept {
    for (std::size_t index = 0; index < count_; ++index) { helpers_[index]->release_upload(); }
    upload_registration_.reset();
}

void ExpertHelperSet::register_ram_pool(std::span<const std::span<std::byte>> chunks,
                                        std::function<void()> retain_backing) {
    if (residency_ != ExpertResidencyMode::Adaptive || !placed_ || retain_backing_ ||
        !retain_backing) {
        throw std::logic_error("the RAM pool is registered once, after placement, with adaptive "
                               "residency and a retention callback");
    }
    retain_backing_ = std::move(retain_backing);
    const auto all  = devices();
    const std::span<const HipDevice* const> mapped(all.data(), count_);
    // The helpers whose device no earlier helper shares: each such device is sampled and charged
    // once.
    const std::size_t sampled = instances_ == ExpertHelperInstances::SharedDeviceTest ? 1 : count_;
    for (const std::span<std::byte> chunk : chunks) {
        std::array<std::size_t, kMaxExpertHelpers> before{};
        for (std::size_t index = 0; index < sampled; ++index) {
            before[index] = helpers_[index]->free_device_bytes();
        }
        ram_registrations_.push_back(
            std::make_unique<HipSharedHostRegistration>(chunk.data(), chunk.size(), mapped));
        for (std::size_t index = 0; index < sampled; ++index) {
            const std::size_t after = helpers_[index]->free_device_bytes();
            helpers_[index]->charge_host_registration(before[index] > after ? before[index] - after
                                                                            : 0);
        }
    }
    for (const auto& registration : ram_registrations_) { qualify_aliases(*registration); }
    hot().bind_device();
}

bool ExpertHelperSet::drain_bulk_copies() noexcept {
    bool drained = true;
    for (std::size_t index = 0; index < count_; ++index) {
        drained = helpers_[index]->drain_bulk_copies() && drained;
    }
    return drained;
}

std::array<const HipDevice*, kMaxExpertHelpers> ExpertHelperSet::devices() const noexcept {
    std::array<const HipDevice*, kMaxExpertHelpers> result{};
    for (std::size_t index = 0; index < count_; ++index) {
        result[index] = &helpers_[index]->device();
    }
    return result;
}

void ExpertHelperSet::qualify_aliases(const HipSharedHostRegistration& registration) {
    for (std::size_t index = 0; index < count_; ++index) {
        helpers_[index]->qualify_host_alias(registration.host(), registration.alias(index));
    }
    hot().bind_device();
}

void ExpertHelperSet::begin_round(std::int32_t rows, std::int32_t width, HelperRoundSplit split,
                                  ColdLaunch cold) {
    begin_partials("decode");
    const auto helpers = std::span(helpers_).first(count_);
    helper_round::start_all(helpers, [&](std::size_t index) {
        check_start_fault(index);
        round_sequences_[index] = helpers_[index]->start_round(rows, width, split);
    });
    helper_round::launch(helpers, kHot, helper_round::LaunchBoundary::BeforePrimary,
                         [&] { launch_checked(kHot); });
    if (cold == ColdLaunch::BeforePrimary && count_ == kMaxExpertHelpers) {
        helper_round::launch(helpers, kCold, helper_round::LaunchBoundary::BeforePrimary, [&] {
            launch_checked(kCold);
            hot().bind_device();
        });
    }
}

void ExpertHelperSet::launch_cold_round() {
    if (count_ < kMaxExpertHelpers) { return; }
    helper_round::launch(std::span(helpers_).first(count_), kCold,
                         helper_round::LaunchBoundary::AfterPrimary,
                         [&] { launch_checked(kCold); });
    // The Program's later HIP work on the hot helper expects its device current.
    hot().bind_device();
}

void ExpertHelperSet::run_prefill_round(std::span<const std::uint32_t> requests,
                                        const std::function<void()>& enqueue) {
    if (requests.size() != count_) {
        throw std::invalid_argument("expert helper set: a prefill round needs one request count "
                                    "per helper");
    }
    check_failure();
    begin_partials("prefill");
    std::array<ExpertHelper*, kMaxExpertHelpers> participants{};
    for (std::size_t i = 0; i < count_; ++i) { participants[i] = helpers_[i].get(); }
    try {
        helper_round::prefill(
            std::span(participants).first(count_), requests,
            [&](std::size_t role) {
                check_start_fault(role);
                round_sequences_[role] = helpers_[role]->begin_prefill_round(requests[role]);
            },
            enqueue, [](ExpertHelper& helper) { helper.seal_prefill_round(); },
            [&](auto active, auto roles) {
                helper_round::finish(
                    active, [&](std::size_t index) noexcept { return join_checked(roles[index]); });
                if (count_ == kMaxExpertHelpers) { hot().bind_device(); }
                require_valid_partials();
            });
    } catch (...) {
        examine_failed_round();
        throw;
    }
}

void ExpertHelperSet::finish_round(std::chrono::nanoseconds* join_phase_elapsed) {
    using Clock        = std::chrono::steady_clock;
    const auto started = join_phase_elapsed != nullptr ? Clock::now() : Clock::time_point{};
    helper_round::finish(std::span(helpers_).first(count_), [&](std::size_t role) noexcept {
        const bool joined = join_checked(role);
        if (join_phase_elapsed != nullptr && role + 1 == count_) {
            *join_phase_elapsed = Clock::now() - started;
        }
        return joined;
    });
    if (count_ == kMaxExpertHelpers) { hot().bind_device(); }
    require_valid_partials();
}

ops::PartialCheck ExpertHelperSet::partial_check(ExpertHelperRole role, std::uint32_t layer) const {
    if (!partials_) { throw std::logic_error("expert helper set validates no partials"); }
    return partials_->check(role == ExpertHelperRole::Hot ? kHot : kCold, layer);
}

void ExpertHelperSet::begin_partials(std::string_view phase) {
    if (data_fault_) { throw ExpertHelperDataFault(*data_fault_); }
    round_phase_ = phase;
    round_sequences_.fill(0);
}

void ExpertHelperSet::require_valid_partials() {
    if (!partials_ || !partials_->raised()) { return; }
    record_partial_faults(true);
    check_failure(); // Throws the fault just recorded.
}

void ExpertHelperSet::forget_data_fault() {
    if (partials_) { partials_->clear(); }
    data_fault_.reset();
}

void ExpertHelperSet::examine_failed_round() noexcept {
    if (data_fault_ || !partials_ || !partials_->raised()) { return; }
    // Without every drain the primary's stream may still wait, and a counter copy would too.
    record_partial_faults(std::ranges::all_of(
        std::span(helpers_).first(count_), [](const auto& helper) { return helper->drained(); }));
}

void ExpertHelperSet::record_partial_faults(bool primary_joined) {
    // Poison before the counters are read: a failed read must not license the round either.
    data_fault_.emplace("expert helper data fault in a " + std::string(round_phase_) +
                        " round; its counters could not be read");
    std::optional<PartialFaultReport> report;
    if (primary_joined) {
        try {
            report = partials_->report();
        } catch (const std::exception& error) {
            data_fault_.emplace(std::string(data_fault_->what()) + ": " + error.what());
        }
    }
    if (report) {
        for (std::size_t index = 0; index < count_; ++index) {
            const PartialFaultReport::Card& card = report->cards[index];
            if (!card.origin) { continue; }
            DataFaultCounters& counters = data_fault_counters_[index];
            if (card.at_origin.nonfinite != 0) { counters.nonfinite_rounds.fetch_add(1); }
            if (card.at_origin.out_of_range != 0) { counters.out_of_range_rounds.fetch_add(1); }
        }
        data_fault_.emplace(partial_fault_message(*report, {.phase = round_phase_,
                                                            .pcis  = {pcis_[kHot], pcis_[kCold]},
                                                            .sequences = round_sequences_}));
    }
    std::fprintf(stderr, "%s; execution is poisoned\n", data_fault_->what());
}

bool ExpertHelperSet::recheck_records() {
    check_failure();
    bool any = false;
    for (std::size_t index = 0; index < count_; ++index) {
        ExpertBankCheck* const bank = helpers_[index]->bank_check();
        if (bank == nullptr) { continue; }
        any = true;
        helpers_[index]->bind_device();
        const auto outcome = bank->step();
        if (!outcome) { continue; }
        DataFaultCounters& counters = data_fault_counters_[index];
        counters.rechecked_parts.fetch_add(1);
        if (outcome->matches) { continue; }
        const ExpertBankPart& part = *outcome->part;
        const auto layer           = std::ranges::upper_bound(layer_begins_, part.record) - 1;
        const std::string where    = "expert helper data fault in resident memory: card " +
                                     pcis_[index] + (index == kHot ? " (hot)" : " (cold)") +
                                     " layer=" + std::to_string(layer - layer_begins_.begin()) +
                                     " record=" + std::to_string(part.record - *layer) +
                                     " part=" + std::to_string(part.part) +
                                     " failed its upload checksum";
        // Poison before the second read, which may fail.
        data_fault_.emplace(where);
        const auto verdict =
            recheck_verdict(bank->matches_in_memory(part), counters.transient_reads.load());
        if (verdict == RecheckVerdict::Damaged) {
            counters.damaged_records.fetch_add(1);
            data_fault_.emplace(where +
                                "; a second read fails too, so the stored bytes are damaged");
        } else {
            const std::uint64_t reads = counters.transient_reads.fetch_add(1) + 1;
            data_fault_.emplace(where +
                                "; a second read from memory matches, so the first was wrong (" +
                                std::to_string(reads) + " of at most " +
                                std::to_string(kMaxTransientReads - 1) + " tolerated)");
        }
        const bool poisoned = verdict != RecheckVerdict::Continue;
        std::fprintf(stderr, "%s; execution %s\n", data_fault_->what(),
                     poisoned ? "is poisoned" : "continues");
        if (poisoned) { throw ExpertHelperDataFault(*data_fault_); }
        data_fault_.reset();
    }
    if (any) { hot().bind_device(); }
    return any;
}

std::vector<ExpertHelperFaultStats> ExpertHelperSet::data_faults() const {
    std::vector<ExpertHelperFaultStats> stats;
    for (std::size_t index = 0; partials_ && index < count_; ++index) {
        const DataFaultCounters& counters = data_fault_counters_[index];
        stats.push_back({.card                = pcis_[index],
                         .nonfinite_rounds    = counters.nonfinite_rounds.load(),
                         .out_of_range_rounds = counters.out_of_range_rounds.load(),
                         .damaged_records     = counters.damaged_records.load(),
                         .transient_reads     = counters.transient_reads.load(),
                         .rechecked_parts     = counters.rechecked_parts.load()});
    }
    return stats;
}

bool ExpertHelperSet::join_checked(std::size_t role) noexcept {
    const bool joined  = helpers_[role]->join_helper_streams();
    const bool faulted = take_fault(role, RoundFault::Join);
    // Give the simulated join fault the same local abort as a runtime failure.
    if (faulted) { helpers_[role]->abort_round(ExpertHostAbort::Runtime); }
    return joined && !faulted;
}

void ExpertHelperSet::cancel_and_drain() noexcept {
    helper_round::cancel_and_drain(std::span(helpers_).first(count_));
    examine_failed_round();
}

void ExpertHelperSet::check_failure() const {
    if (data_fault_) { throw ExpertHelperDataFault(*data_fault_); }
    for (std::size_t index = 0; index < count_; ++index) {
        if (count_ == 1) {
            helpers_[index]->check_failure();
            continue;
        }
        try {
            helpers_[index]->check_failure();
        } catch (const HipError& error) {
            throw HipError(std::string(index == kHot ? "hot" : "cold") + " expert helper " +
                           pcis_[index] + ": " + error.what());
        }
    }
}

void ExpertHelperSet::inject_round_fault(ExpertHelperRole role, RoundFault fault) {
    static_cast<void>(helper(role));
    faults_[role == ExpertHelperRole::Hot ? kHot : kCold] = fault;
}

void ExpertHelperSet::check_start_fault(std::size_t index) {
    if (take_fault(index, RoundFault::Start)) { throw injected_failure(index, RoundFault::Start); }
}

void ExpertHelperSet::set_prefill_submit_probe(
    std::function<void(ExpertHelperRole, std::uint32_t)> probe) {
    prefill_submit_probe_ = std::move(probe);
}

void ExpertHelperSet::check_prefill_submit_fault(ExpertHelperRole role, std::uint32_t layer) {
    if (prefill_submit_probe_) { prefill_submit_probe_(role, layer); }
    const auto index = static_cast<std::size_t>(role);
    if (take_fault(index, RoundFault::PrefillSubmit)) {
        throw injected_failure(index, RoundFault::PrefillSubmit);
    }
}

void ExpertHelperSet::launch_checked(std::size_t index) {
    if (take_fault(index, RoundFault::Launch)) {
        throw injected_failure(index, RoundFault::Launch);
    }
    helpers_[index]->launch_round();
}

bool ExpertHelperSet::take_fault(std::size_t index, RoundFault fault) noexcept {
    if (faults_[index] != fault) { return false; }
    faults_[index].reset();
    return true;
}

HipError ExpertHelperSet::injected_failure(std::size_t index, RoundFault fault) {
    return HipError(std::string("expert helper set: injected ") +
                    (fault == RoundFault::Start           ? "start"
                     : fault == RoundFault::Launch        ? "launch"
                     : fault == RoundFault::PrefillSubmit ? "prefill submit"
                                                          : "join") +
                    " failure of the " + (index == kHot ? "hot" : "cold") + " helper");
}

std::string ExpertHelperSet::describe() const { return description_; }
} // namespace ninfer::runtime::expert_offload
