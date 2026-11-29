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
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer {
class HipSharedHostRegistration;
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
 * other helper's device. When both instances share one device, each drop there is the stepping
 * instance's allocation and is recorded as the other's foreign use, which its measured use
 * excludes. On distinct devices the only VRAM a step can take on the other device is the page
 * tables of the host memory it registers (a mailbox, a mirror staging buffer or a shared range),
 * which every device maps: that drop stays the other helper's own use, so its placement check
 * charges it to its reserve. The hot helper's mailbox and probe registrations, made before the
 * cold helper's construction began, are already outside the cold helper's initial free-VRAM
 * sample.
 *
 * plan() is pure (no device storage) and place() plans the same placement once more, then hands
 * it to each helper's place(), which allocates and describes that helper's bank. One helper plans
 * with its measured budget and the RAM pool's registration fixed point; two plan with
 * plan_expert_helper_pair from both measured budgets, or with kExpertHelperTestBankBytes each in
 * SharedDeviceTest.
 *
 * Shared host ranges. ROCm registrations are process-wide and a second registration of a range
 * fails, so every host range more than one helper maps is registered once by the set
 * (HipSharedHostRegistration), with its alias resolved under every helper device and checked by
 * each helper's startup alias nonce: the record pass's read slots, from place() until
 * finish_upload or release_upload, and with adaptive residency every RAM-pool chunk, from
 * register_ram_pool until destruction. The backing memory of both is owned outside the set and
 * outlives it. Mailboxes and mirror staging stay registered per helper (ExpertHelper).
 *
 * Teardown: the movement executor (ExpertMovementCudaHip) is destroyed first and drains every
 * helper's x4 copies; the set then joins every helper (ExpertHelper::settle_for_teardown) before
 * destroying any, destroys the helpers (cold first), and ends its registrations last. When a drain
 * failed (retain_on_teardown) or any helper fails to join, the set instead retains every helper,
 * every registration and, through register_ram_pool's retain_backing, the backing memory under
 * them until process exit.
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
    // The teardown described above. Never throws.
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
    // upload and which nothing may read or write during this call) for every helper device, runs
    // every helper's alias nonce on it and places every helper's bank in role order.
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

    // Adaptive residency, once, after finish_upload and before any round or residency copy, while
    // nothing reads or writes the chunks: registers every RAM-pool chunk (the host store's and the
    // slack's; any number, none included) once for every helper device, charges each device's
    // measured cost to its helper's registration reserve (ExpertHelper::charge_host_registration;
    // on a shared device once, to the hot instance) and runs every helper's alias nonce on each
    // chunk. retain_backing keeps the chunks' memory until process exit; the set calls it when its
    // teardown retains the registrations. The chunks and what retain_backing keeps outlive the
    // set. std::logic_error outside adaptive residency, before place, when repeated or without
    // retain_backing; HipError from registration, the reserve check or the nonce.
    void register_ram_pool(std::span<const std::span<std::byte>> chunks,
                           std::function<void()> retain_backing);
    // Teardown: ExpertHelper::drain_bulk_copies of every helper, each attempted; false when any
    // failed. Never throws.
    [[nodiscard]] bool drain_bulk_copies() noexcept;

    // After a failed drain: destruction retains every helper, registration and backing.
    void retain_on_teardown() noexcept { retain_ = true; }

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
    // Runs one startup step of the helper of role index `owner` (its construction or placement,
    // or the read slots' registration) and charges every drop of another helper's free VRAM
    // during it to that helper: as foreign use on a shared device, as registration use on a
    // distinct one (HipError if it grew).
    template <class Step>
    void attributed(std::size_t owner, Step&& step);
    // Every helper's device, by role index (one device twice in SharedDeviceTest).
    [[nodiscard]] std::array<const HipDevice*, kMaxExpertHelpers> devices() const noexcept;
    // Every helper's alias nonce of `registration`.
    void qualify_aliases(const HipSharedHostRegistration& registration);

    ExpertHelperInstances instances_;
    ExpertResidencyMode residency_;
    std::size_t count_ = 0;
    // Each helper's address by role index (0 hot, 1 cold), and describe()'s line.
    std::array<std::string, kMaxExpertHelpers> pcis_;
    std::string description_;
    std::optional<ExpertHelperPlacement> placement_;
    std::optional<ExpertSlotPlan> primary_;
    // Ended after every helper's upload joined (finish_upload, release_upload).
    std::unique_ptr<HipSharedHostRegistration> upload_registration_;
    // The RAM pool's registrations and what keeps their backing when teardown retains them.
    std::vector<std::unique_ptr<HipSharedHostRegistration>> ram_registrations_;
    std::function<void()> retain_backing_;
    bool retain_ = false;
    std::array<std::unique_ptr<ExpertHelper>, kMaxExpertHelpers> helpers_;
};
} // namespace ninfer::targets::qwen3_8_flash_next
