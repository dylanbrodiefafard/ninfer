#include "runtime/expert_helper_set.h"

#include "core/hip_device.h"
#include "load/binder.h"
#include "ninfer/ops/moe_expert_record.h"
#include "runtime/expert_helper_device.h"
#include "runtime/expert_helper_profile.h"

#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::targets::qwen3_8_flash_next {
namespace {
std::vector<ops::MoeExpertCodec> codec_map(const ExpertRecordSource& records) {
    if (records.layers() != 48) {
        throw std::invalid_argument("expert helper needs all 48 expert layers");
    }
    return {records.codecs().begin(), records.codecs().end()};
}

constexpr std::size_t kHot  = 0;
constexpr std::size_t kCold = 1;

ExpertHelperRole role_of(std::size_t index) {
    return index == kHot ? ExpertHelperRole::Hot : ExpertHelperRole::Cold;
}
} // namespace

ExpertHelperSet::ExpertHelperSet(const LoadedModel& model, const ExpertHelperSetOptions& options,
                                 void* cuda_stream)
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
    for (std::size_t index = 0; index < count_; ++index) {
        attributed(index, [&] {
            helpers_[index] = std::make_unique<ExpertHelper>(
                model, pcis_[index], role_of(index), options.lanes, options.round_width,
                options.prefill_tokens, options.pipeline, options.sides, options.residency,
                cuda_stream);
        });
    }
    if (count_ == kMaxExpertHelpers) { std::fprintf(stderr, "%s\n", description_.c_str()); }
}

ExpertHelperSet::~ExpertHelperSet() = default;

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
        helpers_[index]->add_foreign_use(before[index] - after);
    }
    // Sampling binds the other device; later HIP work need not rebind, so the hot one is current.
    if (helpers_[kHot]) { helpers_[kHot]->bind_device(); }
}

ExpertHelperSet::Plan ExpertHelperSet::plan_banks(const LoadedModel& model,
                                                  const ExpertSlotPlan& fixed,
                                                  std::size_t primary_flex_slots) const {
    const auto codecs   = codec_map(model.expert_records());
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
                plan_expert_helper(codecs, kExpertHelperCalibCounts, fixed.slots,
                                   budget->free_bytes, budget->reserve_bytes, primary_flex_slots);
            if (!adaptive) { return {.placement = std::move(candidate)}; }
            const std::size_t needed =
                helper.registration_bytes(candidate.tail_bytes[0] + candidate.tail_bytes[1]);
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
        const std::size_t registration = adaptive ? helpers_[index]->registration_bytes(0) : 0;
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
    plan.placement = plan_expert_helper_pair(codecs, kExpertHelperCalibCounts, fixed.slots,
                                             budgets[kHot], budgets[kCold], primary_flex_slots);
    return plan;
}

ExpertHelperPlacement ExpertHelperSet::plan(const LoadedModel& model,
                                            const ExpertSlotPlan& fixed_primary,
                                            std::size_t primary_flex_slots) const {
    return plan_banks(model, fixed_primary, primary_flex_slots).placement;
}

void ExpertHelperSet::place(const LoadedModel& model, const ExpertSlotPlan& fixed_primary,
                            std::size_t primary_flex_slots, std::span<std::byte> upload_source,
                            std::size_t upload_fences) {
    if (placement_) { throw std::logic_error("expert helper placement is already set"); }
    Plan plan = plan_banks(model, fixed_primary, primary_flex_slots);
    // Every helper's bank and the record pass rest on the tiers' invariant.
    plan.placement.validate(model.expert_records().codecs());
    const ExpertHelperPlacement& placement = placement_.emplace(std::move(plan.placement));
    const ExpertSlotPlan& primary          = primary_.emplace(fixed_primary);
    // Registered under the hot helper's device, as the hot helper's step: ROCm registrations are
    // process-wide, so on a shared device the cold instance does not count it again.
    attributed(kHot, [&] {
        hot().bind_device();
        upload_registration_ =
            std::make_unique<HipHostRegistration>(upload_source.data(), upload_source.size());
    });
    for (std::size_t index = 0; index < count_; ++index) {
        attributed(index, [&] {
            helpers_[index]->place(model, placement, primary_flex_slots,
                                   plan.registration_bytes[index], upload_source, upload_fences);
        });
    }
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
    for (std::size_t l = 0; l < 48; ++l) {
        std::fprintf(
            stderr, "expert-helper layer=%zu counts=%d/%d codec-bytes=%zu/%zu\n", l,
            placement.layer_counts[l][0], placement.layer_counts[l][1],
            static_cast<std::size_t>(placement.layer_counts[l][0]) * ops::kMoeNvfp4RecordBytes,
            static_cast<std::size_t>(placement.layer_counts[l][1]) * ops::kMoeF3RecordBytes);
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

std::string ExpertHelperSet::describe() const { return description_; }
} // namespace ninfer::targets::qwen3_8_flash_next
