#pragma once

#include "core/expert_helper_pci.h"
#include "runtime/expert_offload/expert_helper.h"
#include "runtime/expert_offload/expert_helper_placement.h"
#include "runtime/expert_offload/expert_directory.h"
#include "runtime/expert_offload/expert_residency.h"
#include "runtime/expert_offload/expert_side_table.h"
#include "runtime/expert_offload/helper_round_split.h"
#include "runtime/expert_offload/partial_fault.h"
#include "runtime/contract/types.h"
#include "targets/expert_helper_roles.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer {
class HipSharedHostRegistration;
class PinnedHostBuffer;
} // namespace ninfer

namespace ninfer::runtime::expert_offload {
struct ExpertOffloadModel;

// Qualification only (target real tests): PerDevice runs one helper per address. SharedDeviceTest
// runs two helper instances, hot then cold, on the device of a single address, each planned with
// the fixed kExpertHelperTestBankBytes bank budget, so the two-helper startup runs on one card.
enum class ExpertHelperInstances : std::uint8_t { PerDevice, SharedDeviceTest };

// Qualification only (SharedDeviceTest): the round case that ends the two-instance round
// qualification. Each leaves a helper poisoned for good, so one startup runs exactly one of them:
// a cold launch failure after the round began, a cold-only expired request wait, or a join fault of
// the hot helper that aborts the cold helper's round.
enum class ExpertHelperTwoInstanceEnd : std::uint8_t { ColdLaunch, ColdDeadline, CrossAbort };

// The bank budget of each SharedDeviceTest instance. Two such banks and both instances' reserves
// fit one 34.2 GB R9700, and at a 64K-token KV pool the 26.1 GB complement of P splits into a full
// hot bank and a nonempty cold bank.
inline constexpr std::size_t kExpertHelperTestBankBytes = 14'000'000'000;

struct ExpertHelperSetOptions {
    // One or two admitted addresses (exactly one with SharedDeviceTest), in command-line order.
    std::span<const std::string> pcis;
    // The role assignment admission resolved: present exactly with two PerDevice addresses.
    const std::optional<targets::ExpertHelperRoleAssignment>& roles;
    ExpertHelperInstances instances = ExpertHelperInstances::PerDevice;
    // ExpertHelper's construction arguments, shared by every helper.
    std::int32_t lanes           = 1;
    std::int32_t round_width     = 1;
    std::uint32_t prefill_tokens = kHelperPrefillMaxTokens;
    HelperPipeline pipeline      = HelperPipeline::Enabled;
    const ExpertSideTable& sides;
    ExpertResidencyMode residency = ExpertResidencyMode::Static;
    // Present when the caller's joins take partial_check: the largest plausible magnitude of a
    // partial (ops::PartialCheck::magnitude_limit).
    std::optional<std::uint16_t> partial_magnitude_limit{};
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
 * helper's x4 copies; the set then drains every round (cancel_and_drain) and joins every helper
 * (ExpertHelper::settle_for_teardown) before
 * destroying any, destroys the helpers (cold first), and ends its registrations last. When a drain
 * failed (retain_on_teardown) or any helper fails to join, the set instead retains every helper,
 * every registration and, through register_ram_pool's retain_backing, the backing memory under
 * them until process exit.
 *
 * Errors: invalid options throw std::invalid_argument or std::logic_error, planning throws
 * plan_expert_helper's and plan_expert_helper_pair's errors (ExpertColdBankEmpty included), and
 * device failures, a free-VRAM growth during another helper's step included, throw HipError. The
 * CUDA stream outlives the set; `model` is read only during the calls that take it.
 */
class ExpertHelperSet {
public:
    ExpertHelperSet(const ExpertOffloadModel& model, const ExpertHelperSetOptions& options,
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
    [[nodiscard]] ExpertHelperPlacement plan(const ExpertOffloadModel& model,
                                             const ExpertSlotPlan& fixed_primary,
                                             std::size_t primary_flex_slots) const;
    // Called once, after capture and before uploading any records, for the MoE family: plans,
    // registers upload_source (the record pass's read slots, upload_fences of them, which must
    // outlive the upload and which nothing may read or write during this call) for every helper
    // device, runs every helper's alias nonce on it and places every helper's bank in role order.
    void place(const ExpertOffloadModel& model, const ExpertSlotPlan& fixed_primary,
               std::size_t primary_flex_slots, std::span<std::byte> upload_source,
               std::size_t upload_fences);
    // Custom pair placement may register and qualify the upload source before sampling its
    // budgets. place must reuse the exact range; release_upload ends it, even if planning fails.
    void prepare_upload(std::span<std::byte> upload_source);
    // Static IQ flex, once before bank budgeting/placement. Owns a CUDA-pinned record staging
    // registered with every helper. Startup tests each alias; teardown retains it on failed
    // bulk drain. The borrower must join CUDA consumers before this set is destroyed.
    void prepare_iq_readback(std::size_t record_bytes);
    [[nodiscard]] std::span<std::byte> iq_readback_staging() const noexcept;
    // The same, once, for IQ banks planned by the target. `durable` supplies one full record
    // mask per role; durable ownership is disjoint. `mirrors` has one mask per role (empty for
    // none); a copy requires a pair of distinct devices and an owner outside its bank.
    // Adaptive copies require a peer owner; for static IQ an absent owner denotes the primary.
    // Optional
    // equal-sized IQ spare tails are reserved on both banks for staged moves. The
    // physical bank and upload checks cover the union. Invalid masks throw std::invalid_argument.
    // Each registration reserve covers that role's RAM pool registration (zero unless adaptive);
    // repeated placement or a wrong number of role entries throws std::logic_error. No flex slots.
    void place(const ExpertOffloadModel& model, std::span<const std::vector<bool>> durable,
               std::span<const std::vector<bool>> mirrors,
               std::span<const std::size_t> registration_bytes, std::span<std::byte> upload_source,
               std::size_t upload_fences, std::size_t iq_spare_bytes = 0);
    // MoE family only; require the MoE place.
    [[nodiscard]] const ExpertHelperPlacement& placement() const;
    [[nodiscard]] const ExpertSlotPlan& primary_plan() const;

    // ExpertHelper::finish_upload of every helper in role order, the end of the upload source's
    // registration, then ExpertHelper::begin_service of every helper.
    void finish_upload();
    // ExpertHelper::release_upload of every helper, then the end of the registration; a no-op
    // once finish_upload has run.
    void release_upload() noexcept;

    // Adaptive residency, once, after either place and finish_upload and before any round or
    // residency copy, while nothing reads or writes the chunks: registers every RAM-pool chunk
    // (the host store's and the slack's; any number, none included) once for every helper
    // device, charges each device's measured cost to its helper's registration reserve
    // (ExpertHelper::charge_host_registration; on a shared device once, to the hot instance) and
    // runs every helper's alias nonce on each chunk. retain_backing keeps the chunks' memory until
    // process exit; the set calls it when its teardown retains the registrations. The chunks and
    // what retain_backing keeps outlive the set. std::logic_error outside adaptive residency,
    // before place, when repeated or without retain_backing; HipError from registration, the
    // reserve check or the nonce.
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

    // Rounds. Every round runs on every helper; each helper's mailbox keeps its own sequence and
    // watchdog (ExpertMailbox), which disarms once every response word of that helper's round is
    // published or at its own join, so neither helper's completion ends the other's deadline.
    // Only the set acts across helpers, through the failure rules below.
    //
    enum class ColdLaunch : std::uint8_t { BeforePrimary, AfterPrimary };
    // Before primary round submission: starts every mailbox in role order, then launches Hot
    // and, with BeforePrimary, Cold. A start or launch failure cancels and drains every started
    // round before propagating. A successful start leaves Hot's device current.
    void begin_round(std::int32_t rows, std::int32_t width, HelperRoundSplit split,
                     ColdLaunch cold = ColdLaunch::AfterPrimary);
    // Only for AfterPrimary: launches Cold once after primary submission; a no-op with one
    // helper. A primary graph can overlap the launch with work before it publishes its first
    // request. If the launch throws, Cold's mailbox is aborted immediately so outstanding
    // primary acquires can drain. The caller then cancels and drains the set. Success leaves
    // Hot's device current.
    void launch_cold_round();
    // Starts, enqueues and settles a DMA prefill round. Zero requests excludes that role; the
    // enqueue still runs when neither participates. Exceptions after start abort every active
    // mailbox before any blocking drain. The caller owns any staging outside the transaction.
    void run_prefill_round(std::span<const std::uint32_t> requests,
                           const std::function<void()>& enqueue);
    // Queries CUDA status and joins HIP streams for each helper in role order, then finishes
    // each helper's round in role order (joins the CUDA stream and checks the outcome). A runtime
    // fault detected during a helper's join phase aborts every other helper's round
    // (ExpertHostAbort::OtherHelper) before the CUDA stream is joined. When a finish fails, every
    // helper not yet finished has its round aborted the same way if the failure poisoned the
    // failed helper, or cancelled if it was benign, so it drains at once instead of at its
    // deadlines. Every helper is joined. An observed runtime join failure takes precedence;
    // otherwise a local failure outranks a propagated peer abort or cancellation. No output of
    // a failed round is licensed. A helper whose HIP join
    // waits on 5090 work that waits on the other helper is still bounded only by the 5090's layer
    // deadline or that helper's watchdog. With two helpers a successful finish leaves the hot
    // device current, as launch_cold_round does.
    // If requested, reports host wall time through the last helper's join check, including CUDA
    // status queries, HIP stream waits, and host coordination. Excludes CUDA stream joins and
    // the final Hot device bind.
    void finish_round(std::chrono::nanoseconds* join_phase_elapsed = nullptr);
    // Exception and teardown path: cancels every helper's active round, then drains them in role
    // order (ExpertHelper::cancel_and_drain); a helper whose drain leaves it poisoned aborts the
    // rounds of the helpers after it before their drains, as finish_round does. Benign
    // cancellation leaves every helper reusable. If a join of the round found damaged values, the
    // set is then poisoned as finish_round would have (data_faulted), beside whatever failure led
    // here. Never throws.
    //
    // Current HIP device. Cancelling and aborting a round only store to the mailbox's mapped
    // lines and make no HIP call; each drain's joins bind the device of the stream they join, so
    // afterwards the current device is the last drained helper's. No later call relies on it:
    // every ExpertHelper call that issues HIP work binds its helper's device first, and the
    // Program binds the hot device before it constructs a HIP object, which takes the current
    // device (Flash-Next: Program::verify_expert_residency).
    void cancel_and_drain() noexcept;
    // The first poisoned helper's failure in role order (ExpertHelper::check_failure); with two
    // helpers the HipError names the helper's role and address. A set poisoned by damaged partials
    // throws its ExpertHelperDataFault. There is no fallback: a poisoned helper fails every later
    // round of the set.
    void check_failure() const;

    // Validation of the partials (requires partial_magnitude_limit, std::logic_error otherwise).
    // The caller passes partial_check(role, layer) to the Op that joins that helper's partial of
    // the layer. finish_round and run_prefill_round then read one host word after they joined the
    // round. If a join found a non-finite or implausibly large value they log each card, layer
    // and round sequence to stderr, count the round (data_faults), poison the set for good and
    // throw ExpertHelperDataFault: no output of the round is licensed. A round that fails for
    // another reason propagates that failure and is examined all the same: run_prefill_round does
    // it itself, a decode round's caller by cancel_and_drain. A join adds only published partials
    // or, after a failed acquire, staging that is zero or was examined before, so a finding is
    // real.
    [[nodiscard]] ops::PartialCheck partial_check(ExpertHelperRole role, std::uint32_t layer) const;

    // Qualification only, at a settled boundary after the injected damage has been undone: forgets
    // the data fault and the findings behind it, so that one process can test several faults. The
    // counters of data_faults stay.
    void forget_data_fault();

    // Whether damaged helper data poisoned the set.
    [[nodiscard]] bool data_faulted() const noexcept { return data_fault_.has_value(); }

    // One step of the resident recheck, at a boundary without a round: for every helper with a
    // bank_check it takes the outcome of the part its last step queued and queues the next, without
    // waiting. A part that no longer matches its upload checksum is read once more from memory,
    // which waits for a few dozen checksum kernels. If the bytes are wrong again it is handled as a
    // damaged partial is: logged with card, layer and record, counted, and poisoning the set
    // through an ExpertHelperDataFault. If they are intact the read is logged and counted as
    // transient, and the card's kMaxTransientReads-th such read poisons the set too. Returns
    // whether any helper has a bank to recheck.
    bool recheck_records();

    // Per helper in role order: its address, the rounds in which its partial was damaged at the
    // first damaged layer, and the outcome of the resident rechecks. Callable from any thread.
    [[nodiscard]] std::vector<ExpertHelperFaultStats> data_faults() const;
    // Qualification only, once per injection, for the helper of `role` (std::logic_error for Cold
    // in a one-helper set): the next decode or prefill start (Start) or the
    // next launch (Launch) throws HipError in place of that call; the next finish_round's join of
    // its HIP streams (Join) reports a runtime fault once the streams have joined, so the set
    // aborts its round (ExpertHostAbort::Runtime, the abort a faulted join makes) and every other
    // helper's round (ExpertHostAbort::OtherHelper). Unlike a real join fault, the injected one
    // leaves the streams joined, so teardown need not retain the helper.
    enum class RoundFault : std::uint8_t { Start, Launch, Join, PrefillSubmit };
    void inject_round_fault(ExpertHelperRole role, RoundFault fault);
    // Qualification only. Install at an idle boundary, before the worker starts. The probe
    // runs before publication, and may arm the existing one-shot submit fault on that worker.
    void set_prefill_submit_probe(std::function<void(ExpertHelperRole, std::uint32_t)> probe);
    void check_prefill_submit_fault(ExpertHelperRole role, std::uint32_t layer);

private:
    struct Plan {
        ExpertHelperPlacement placement;
        // The RAM pool's registration each helper's budget reserves, by role.
        std::array<std::size_t, kMaxExpertHelpers> registration_bytes{};
    };

    [[nodiscard]] Plan plan_banks(const ExpertOffloadModel& model, const ExpertSlotPlan& fixed,
                                  std::size_t primary_flex_slots) const;
    // Both place forms after planning: registers the upload source for every helper device,
    // qualifies its aliases and places each helper's bank with its registration reserve.
    void place_banks(const ExpertOffloadModel& model,
                     const std::array<std::vector<bool>, kMaxExpertHelpers>& banks,
                     std::size_t primary_flex_slots,
                     const std::array<std::size_t, kMaxExpertHelpers>& registration_bytes,
                     std::span<std::byte> upload_source, std::size_t upload_fences,
                     std::size_t iq_spare_bytes                    = 0,
                     std::span<const std::vector<bool>> iq_durable = {});
    // Runs one startup step of the helper of role index `owner` (its construction or placement,
    // or the read slots' registration) and charges every drop of another helper's free VRAM
    // during it to that helper: as foreign use on a shared device, as registration use on a
    // distinct one (HipError if it grew).
    template <class Step>
    void attributed(std::size_t owner, Step&& step);
    // Before a round of `phase` ("decode" or "prefill") starts: throws an earlier data fault.
    void begin_partials(std::string_view phase);
    // After a round joined without error: throws if a join found damaged values.
    void require_valid_partials();
    // After every helper of a failed round has drained: poisons the set if a join found damaged
    // values. Terminates if memory for the diagnosis runs out, since the fault must not be lost.
    void examine_failed_round() noexcept;
    // Poisons the set with the monitor's findings, counting and logging them.
    void record_partial_faults(bool primary_joined);
    // Every helper's device, by role index (one device twice in SharedDeviceTest).
    [[nodiscard]] std::array<const HipDevice*, kMaxExpertHelpers> devices() const noexcept;
    // Every helper's alias nonce of `registration`.
    void qualify_aliases(const HipSharedHostRegistration& registration);
    void check_start_fault(std::size_t index);
    void launch_checked(std::size_t index);
    // True, clearing it, when `fault` is pending for role index `index`.
    [[nodiscard]] bool take_fault(std::size_t index, RoundFault fault) noexcept;
    // The HipError an injected fault of role index `index` throws (Start and Launch).
    [[nodiscard]] static HipError injected_failure(std::size_t index, RoundFault fault);

    ExpertHelperInstances instances_;
    ExpertResidencyMode residency_;
    std::size_t count_ = 0;
    // Each helper's address by role index (0 hot, 1 cold), and describe()'s line.
    std::array<std::string, kMaxExpertHelpers> pcis_;
    std::string description_;
    // Set by either place form; placement_ and primary_ only by the MoE one.
    bool placed_ = false;
    std::optional<ExpertHelperPlacement> placement_;
    std::optional<ExpertSlotPlan> primary_;
    // Ended after every helper's upload joined (finish_upload, release_upload).
    std::unique_ptr<HipSharedHostRegistration> upload_registration_;
    std::unique_ptr<PinnedHostBuffer> iq_readback_;
    std::unique_ptr<HipSharedHostRegistration> iq_readback_registration_;
    // The RAM pool's registrations and what keeps their backing when teardown retains them.
    std::vector<std::unique_ptr<HipSharedHostRegistration>> ram_registrations_;
    std::function<void()> retain_backing_;
    bool retain_ = false;
    // Pending qualification faults by role index (inject_round_fault).
    std::array<std::optional<RoundFault>, kMaxExpertHelpers> faults_{};
    std::function<void(ExpertHelperRole, std::uint32_t)> prefill_submit_probe_;
    [[nodiscard]] bool join_checked(std::size_t role) noexcept;

    // Null without partial validation. The primary's joins write to it, so it outlives the
    // helpers' last drain and is retained with them.
    std::unique_ptr<PartialFaultMonitor> partials_;
    // The active round's phase, and its mailbox sequence by role index; zero for a helper outside
    // it.
    std::string_view round_phase_;
    std::array<std::uint64_t, kMaxExpertHelpers> round_sequences_{};
    std::optional<ExpertHelperDataFault> data_fault_;
    // The first record index of every layer, for naming a damaged record (IQ family).
    std::vector<std::size_t> layer_begins_;

    struct DataFaultCounters {
        std::atomic<std::uint64_t> nonfinite_rounds{0};
        std::atomic<std::uint64_t> out_of_range_rounds{0};
        std::atomic<std::uint64_t> damaged_records{0};
        std::atomic<std::uint64_t> transient_reads{0};
        std::atomic<std::uint64_t> rechecked_parts{0};
    };

    std::array<DataFaultCounters, kMaxExpertHelpers> data_fault_counters_;

    std::array<std::unique_ptr<ExpertHelper>, kMaxExpertHelpers> helpers_;
};
} // namespace ninfer::runtime::expert_offload
