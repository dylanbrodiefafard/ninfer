#pragma once

#include "core/expert_helper_pci.h"
#include "runtime/expert_helper.h"
#include "runtime/expert_helper_placement.h"
#include "runtime/expert_directory.h"
#include "runtime/expert_residency.h"
#include "runtime/expert_side_table.h"
#include "runtime/helper_round_split.h"
#include "targets/expert_helper_roles.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>

namespace ninfer {
class HipHostRegistration;
}

namespace ninfer::targets::qwen3_8_flash_next {
class LoadedModel;

// Qualification only (Flash-Next tests): PerDevice runs one helper per address. SharedDeviceTest
// runs two helper instances, hot then cold, on the device of a single address, each planned with
// the fixed kExpertHelperTestBankBytes bank budget, so the two-helper startup runs on one card.
enum class ExpertHelperInstances : std::uint8_t { PerDevice, SharedDeviceTest };

// The bank budget of each SharedDeviceTest instance. Two such banks and both instances' reserves
// fit one 34.2 GB R9700, and at a 64K-token KV pool the 26.1 GB complement of P splits into a full
// hot bank and a nonempty cold bank.
inline constexpr std::size_t kExpertHelperTestBankBytes = 14'000'000'000;

struct ExpertHelperSetOptions {
    // One or two admitted addresses (exactly one with SharedDeviceTest), in command-line order.
    std::span<const std::string> pcis;
    // The role assignment admission resolved: present exactly with two PerDevice addresses.
    const std::optional<ExpertHelperRoleAssignment>& roles;
    ExpertHelperInstances instances = ExpertHelperInstances::PerDevice;
    // ExpertHelper's construction arguments, shared by every helper.
    std::int32_t lanes           = 1;
    std::int32_t round_width     = 1;
    std::uint32_t prefill_tokens = kHelperPrefillMaxTokens;
    HelperPipeline pipeline      = HelperPipeline::Enabled;
    const ExpertSideTable& sides;
    ExpertResidencyMode residency = ExpertResidencyMode::Static;
};

/**
 * The Program's expert helpers and the placement of every routed record across the 5090 and
 * their banks. One helper is the hot role and holds H exactly as a single helper always has; a
 * second helper is the cold role and holds the cold bank of plan_expert_helper_pair, which leaves
 * no host tail.
 *
 * Construction builds the helpers one after the other, hot first, before Forward captures its
 * graphs. Each helper measures its own non-record device memory from free-VRAM samples
 * (ExpertHelper); around every construction and placement step of one helper the set samples the
 * other helper's device and records each drop as that helper's foreign use, so neither helper
 * counts the other's allocations as its own, also when both instances share one device.
 *
 * plan() is pure (no device storage) and place() plans the same placement once more, then hands
 * it to each helper's place(), which allocates and describes that helper's bank. One helper plans
 * with its measured budget and the RAM pool's registration fixed point; two plan with
 * plan_expert_helper_pair from both measured budgets, or with kExpertHelperTestBankBytes each in
 * SharedDeviceTest. place() registers the upload source with HIP once for every helper's uploader
 * (a second registration of a host range fails on ROCm), and finish_upload or release_upload ends
 * it after every helper's upload has joined.
 *
 * Errors: invalid options throw std::invalid_argument or std::logic_error, planning throws
 * plan_expert_helper's and plan_expert_helper_pair's errors (ExpertColdBankEmpty included), and
 * device failures, a free-VRAM growth during another helper's step included, throw HipError. The
 * LoadedModel and the CUDA stream outlive the set.
 */
class ExpertHelperSet {
public:
    ExpertHelperSet(const LoadedModel& model, const ExpertHelperSetOptions& options,
                    void* cuda_stream);
    ~ExpertHelperSet();
    ExpertHelperSet(const ExpertHelperSet&)            = delete;
    ExpertHelperSet& operator=(const ExpertHelperSet&) = delete;

    // 1 or 2.
    [[nodiscard]] std::size_t size() const noexcept { return count_; }

    // The helper of `role`; std::logic_error for Cold in a one-helper set.
    [[nodiscard]] ExpertHelper& helper(ExpertHelperRole role) const;

    [[nodiscard]] ExpertHelper& hot() const noexcept { return *helpers_[0]; }

    // The placement place() makes for fixed_primary and primary_flex_slots (the 5090's F3 flex
    // slots), without allocating device storage. The Program sizes the fixed pools with the same
    // inputs it later passes to place(), so the sizing plans the placement place() makes.
    [[nodiscard]] ExpertHelperPlacement plan(const LoadedModel& model,
                                             const ExpertSlotPlan& fixed_primary,
                                             std::size_t primary_flex_slots) const;
    // Called once, after capture and before uploading any records: plans, registers
    // upload_source (the record pass's read slots, upload_fences of them, which must outlive the
    // upload) and places every helper's bank in role order.
    void place(const LoadedModel& model, const ExpertSlotPlan& fixed_primary,
               std::size_t primary_flex_slots, std::span<std::byte> upload_source,
               std::size_t upload_fences);
    // Require place.
    [[nodiscard]] const ExpertHelperPlacement& placement() const;
    [[nodiscard]] const ExpertSlotPlan& primary_plan() const;

    // ExpertHelper::finish_upload of every helper in role order, the end of the upload source's
    // registration, then ExpertHelper::begin_service of every helper.
    void finish_upload();
    // ExpertHelper::release_upload of every helper, then the end of the registration; a no-op
    // once finish_upload has run.
    void release_upload() noexcept;

    // One line for logs and the two-helper refusal: each helper's role and address, and with
    // PerDevice roles the role rule's path capacities.
    [[nodiscard]] std::string describe() const;

private:
    struct Plan {
        ExpertHelperPlacement placement;
        // The RAM pool's registration each helper's budget reserves, by role.
        std::array<std::size_t, kMaxExpertHelpers> registration_bytes{};
    };

    [[nodiscard]] Plan plan_banks(const LoadedModel& model, const ExpertSlotPlan& fixed,
                                  std::size_t primary_flex_slots) const;
    // Runs one startup step of the helper of role index `owner` (its construction or placement)
    // and charges every drop of another helper's free VRAM during it to that helper as foreign
    // use (HipError if it grew).
    template <class Step>
    void attributed(std::size_t owner, Step&& step);

    ExpertHelperInstances instances_;
    ExpertResidencyMode residency_;
    std::size_t count_ = 0;
    // Each helper's address by role index (0 hot, 1 cold), and describe()'s line.
    std::array<std::string, kMaxExpertHelpers> pcis_;
    std::string description_;
    std::optional<ExpertHelperPlacement> placement_;
    std::optional<ExpertSlotPlan> primary_;
    // Destroyed after the helpers, whose uploaders join their streams before it ends.
    std::unique_ptr<HipHostRegistration> upload_registration_;
    std::array<std::unique_ptr<ExpertHelper>, kMaxExpertHelpers> helpers_;
};
} // namespace ninfer::targets::qwen3_8_flash_next
