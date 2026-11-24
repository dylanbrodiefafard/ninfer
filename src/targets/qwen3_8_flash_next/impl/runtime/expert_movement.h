#pragma once

// Adaptive expert residency's executor (docs/maintainer/qwen3.8-flash-next-adaptive-residency.md
// §17.3-§17.5): runs exchanges of records between the RTX 5090's fixed slots (P), the R9700 bank
// (H) and the pinned host pool (RAM) at settled boundaries, one primitive move at a time (reserve,
// copy, complete, commit, fence, free), and drives the policy's epochs. Helper Programs with
// adaptive residency only; compiled with the HIP expert helper.

#include "runtime/cuda_event.h"
#include "runtime/expert_directory.h"
#include "runtime/expert_movement_policy.h"
#include "runtime/expert_route_profile.h"
#include "runtime/round_timing.h"

#include "core/arena.h"
#include "core/hip_device.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::targets::qwen3_8_flash_next {

class ExpertHelper;
class ExpertResidency;

// What one service call found and did, cumulative since startup (telemetry).
struct ExpertMovementStats {
    std::int64_t epochs = 0;
    std::array<std::int64_t, 3> started{};   // by ExpertExchangeKind
    std::array<std::int64_t, 3> completed{}; // by ExpertExchangeKind
    std::int64_t commits = 0, dropped = 0;
    std::int64_t hysteresis_stops = 0, guarded = 0, claimed = 0;
    std::int64_t gate_closed_epochs = 0;
    // Copies and bytes per edge: P->RAM, RAM->P, H->RAM, RAM->H (Gen5 for the first two).
    std::array<std::int64_t, 4> copies{};
    std::array<std::int64_t, 4> bytes{};
};

class ExpertMovement {
public:
    // The Program-owned resources the executor uses. residency holds the directory (with the
    // RAM pool's slack slots), helper the bank; both outlive every service call, and the
    // executor's destructor touches neither. ram_chunks are every pinned chunk of the RAM pool,
    // which the executor registers with HIP; release_ram leaks them (and their CUDA
    // registrations) when a teardown drain fails. checksums holds every record's startup
    // checksum (expert_record_checksum), layer-major. route_counts is the Forward's lifetime
    // decode/verification lookup table (I64 [512,48]); fill_stream and copy_stream are the
    // streams besides the service stream that copy from mapped host records.
    struct Resources {
        ExpertResidency* residency = nullptr;
        ExpertHelper* helper       = nullptr;
        std::vector<std::span<std::byte>> ram_chunks;
        std::function<void()> release_ram;
        std::vector<std::uint64_t> checksums;
        Tensor route_counts;
        cudaStream_t fill_stream = nullptr;
        cudaStream_t copy_stream = nullptr;
        // Whether epochs are kept for take_telemetry (a route profile is written).
        bool record_epochs = false;
    };

    // prior: the startup profile's counts (ExpertMovementPolicy). Throws std::invalid_argument for
    // invalid parameters or resources; registration failures propagate.
    ExpertMovement(const ExpertMovementParams& params, std::span<const std::uint64_t> prior,
                   Resources resources);
    ~ExpertMovement();
    ExpertMovement(const ExpertMovement&)            = delete;
    ExpertMovement& operator=(const ExpertMovement&) = delete;

    // A settled decode or verification round: counts toward the epoch and, for a valid helper
    // round, toward the criticality gate's busy sums.
    void note_round(const RoundSides& sides);

    // One settled boundary, on `stream` (ordered after every round, joined into the compute
    // stream after the call): polls copies, commits completed moves, starts copies whose fences
    // passed, frees fenced slots, takes epoch snapshots and starts planned exchanges within the
    // rate limits. Returns whether work is outstanding (exchanges, fences or a snapshot), so the
    // caller keeps polling an idle server. CUDA failures throw; HIP failures throw HipError and
    // poison the helper; integrity failures throw ExpertMoveError.
    [[nodiscard]] bool service(cudaStream_t stream);

    // Queues an exchange as if the policy had planned it (scripted qualification). It starts at
    // a later service when its records are idle, still at the locations its kind names, and of
    // one codec; otherwise it is dropped.
    void request(const ExpertExchange& exchange);

    [[nodiscard]] const ExpertMovementStats& stats() const noexcept { return stats_; }

    [[nodiscard]] std::uint64_t checksum(std::int32_t code) const {
        return resources_.checksums.at(static_cast<std::size_t>(code));
    }

    [[nodiscard]] const ExpertMovementPolicy& policy() const noexcept { return policy_; }

    // The route-profile telemetry: cumulative counters, the epochs completed since the previous
    // call (which it hands over) and every record's location now.
    [[nodiscard]] ExpertMovementTelemetry take_telemetry();
    // Puts back the epochs of a telemetry whose snapshot could not be written, ahead of newer ones.
    void restore_epochs(std::vector<ExpertMovementEpoch> epochs);

    [[nodiscard]] bool idle() const noexcept;
    // Waits for the CUDA movement copies queued so far; teardown only (errors are not reported).
    void synchronize() noexcept;

private:
    struct Exchange;
    struct Fence;

    // Whether `plan` can start now, must wait for slack that pending exchanges and fences will
    // free, or can never start as planned (its records moved, are busy or the slack will not
    // return).
    enum class StartCheck : std::uint8_t { Ready, AwaitSlack, Invalid };
    [[nodiscard]] StartCheck check_start(const ExpertExchange& plan) const;
    void start(const ExpertExchange& plan);
    void advance(Exchange& exchange, cudaStream_t stream);
    void verify_ram_copy(std::int32_t code, ExpertSlotId slot) const;
    void fence_ram(ExpertSlotId slot, cudaStream_t stream);
    void poll_epoch(cudaStream_t stream);
    void start_planned();

    ExpertMovementPolicy policy_;
    Resources resources_;
    CudaStream movement_stream_;
    std::vector<std::unique_ptr<HipHostRegistration>> registrations_;
    std::deque<ExpertExchange> gen5_queue_, x4_queue_;
    std::vector<std::unique_ptr<Exchange>> exchanges_;
    std::vector<std::unique_ptr<Fence>> fences_;
    // Epoch snapshots of route_counts and of the cache's slot_index (which records a flex slot
    // holds) with the directory's locations at the same boundary, the previous counts, the
    // rounds since, the snapshot epoch's rounds and the completed exchanges at its start, and the
    // epochs completed since take_telemetry.
    PinnedHostBuffer snapshot_;
    PinnedHostBuffer slot_snapshot_;
    std::vector<ExpertLocation> snapshot_locations_;
    std::vector<std::int64_t> previous_;
    std::uint64_t snapshot_rounds_ = 0;
    std::array<std::int64_t, 3> completed_at_epoch_{};
    std::vector<ExpertMovementEpoch> recent_epochs_;
    CudaEvent snapshot_done_{cudaEventDisableTiming};
    bool snapshot_pending_     = false;
    std::int32_t epoch_rounds_ = 0;
    // Criticality gate sums over the epoch's valid helper rounds, and the gate in force.
    double busy_5090_us_ = 0.0, busy_r9700_us_ = 0.0;
    bool gate_open_ = true;
    ExpertMovementStats stats_;
};

} // namespace ninfer::targets::qwen3_8_flash_next
