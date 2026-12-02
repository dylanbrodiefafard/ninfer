#pragma once

// Adaptive expert residency's executor (docs/maintainer/qwen3.8-flash-next-adaptive-residency.md
// §17.3-§17.5): runs exchanges of records between the RTX 5090's fixed slots (P), the R9700 bank
// (H) and the pinned host pool (RAM) at settled boundaries, one primitive move at a time (reserve,
// copy, complete, commit, fence, free), and drives the policy's epochs. The executor is host
// logic over the directory; every copy, fence, table commit and snapshot it needs goes through
// ExpertMovementDevice (ExpertMovementCudaHip in a Program). Programs with adaptive residency
// only (Flash-Next with its helper; DeepSeek-V4.1-Flash with or without one); compiled with the HIP
// expert helper.

#include "runtime/expert_offload/expert_directory.h"
#include "runtime/expert_offload/expert_movement_policy.h"
#include "runtime/expert_offload/expert_route_profile.h"
#include "runtime/expert_offload/round_timing.h"

#include <cuda_runtime_api.h> // cudaStream_t

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::runtime::expert_offload {

// The copy edges of §17.3, in ExpertMovementStats order. No edge copies between the cards.
enum class ExpertMoveEdge : std::uint8_t { PrimaryToRam, RamToPrimary, HelperToRam, RamToHelper };

// The device work of the executor: record copies on the §17.3 edges, the commit of moved records
// into the device tables, the fence of freed RAM slots and the epoch snapshots. Work is named by
// tickets that the executor polls at boundaries and never waits on. Every call happens on the
// executor's thread. Errors throw; a HIP error or an x4 copy past its deadline throws HipError and
// poisons the helper.
class ExpertMovementDevice {
public:
    // One queued copy, fence or snapshot, unique for the device's lifetime. A ticket is polled
    // until done, may then be named by commit or write_bank_entry, and is retired once.
    enum class Ticket : std::uint64_t {};

    // Largest entry count of one commit call.
    static constexpr std::size_t kMaxCommitEntries = 64;

    ExpertMovementDevice()                                       = default;
    virtual ~ExpertMovementDevice()                              = default;
    ExpertMovementDevice(const ExpertMovementDevice&)            = delete;
    ExpertMovementDevice& operator=(const ExpertMovementDevice&) = delete;
    ExpertMovementDevice(ExpertMovementDevice&&)                 = delete;
    ExpertMovementDevice& operator=(ExpertMovementDevice&&)      = delete;

    // Queues the copy of `bytes` record bytes from slot `from` to slot `to` along `edge` (the
    // slots of ExpertDirectory, of the edge's source and destination locations). Gen5 edges are
    // FIFO on the CUDA movement stream, and a RamToPrimary copy first waits for every commit
    // queued before it: the fence of the P slot it fills. x4 edges are FIFO on the R9700's x4
    // stream with its other bulk copies, so a copy into a bank slot follows every earlier read
    // of it. Never waits.
    [[nodiscard]] virtual Ticket copy(ExpertMoveEdge edge, const ExpertSlot& from,
                                      const ExpertSlot& to, std::size_t bytes) = 0;
    // x4 copies in flight, mirror readbacks included: a HelperToRam copy until done reports it
    // complete, a RamToHelper copy until write_bank_entry names it.
    [[nodiscard]] virtual std::int32_t x4_copies_in_flight() const = 0;
    // Whether the ticket's work has completed; polls, never waits.
    [[nodiscard]] virtual bool done(Ticket ticket) = 0;
    // Ends the executor's use of a ticket (std::logic_error for an unknown one); it does not
    // change x4_copies_in_flight.
    virtual void retire(Ticket ticket) = 0;

    // On `stream`, ordered after every round that read the old table entries: waits for the
    // copies `after` (done RamToPrimary copies), then has the family's table owner apply the
    // moves (ExpertResidencyTables::commit_moves; at most kMaxCommitEntries), synchronously
    // checked. Throws ExpertMoveError when the device refused a move.
    virtual void commit(std::span<const ExpertCommit> moves, std::span<const Ticket> after,
                        cudaStream_t stream) = 0;
    // Queues before the next round the R9700 bank-table entry of `code`: its bank slot's address
    // for a record committed into H, 0 for one committed out of it (the helper encodes the entry
    // for its family). With `after` (a done RamToHelper copy) the round that reads the entry
    // observes that copy's bytes.
    virtual void write_bank_entry(std::int32_t code, std::uint64_t bank_address,
                                  std::optional<Ticket> after) = 0;
    // A ticket done once every stream that reads mapped host records (`stream`, and for the MoE
    // family the demand fill stream and the refill copy stream) has passed the work queued on it
    // so far: the fence of a RAM slot freed by a commit queued before it.
    [[nodiscard]] virtual Ticket fence_host_readers(cudaStream_t stream) = 0;
    // Queues on `stream` the copy of the lifetime decode/verification route counts (one per
    // record, record code order) and, where the family has a flex cache, of its slot_index (the
    // same order; snapshot_slots is empty without one). Once the ticket is done, snapshot_counts
    // and snapshot_slots hold them until the next snapshot.
    [[nodiscard]] virtual Ticket snapshot(cudaStream_t stream)                  = 0;
    [[nodiscard]] virtual std::span<const std::int64_t> snapshot_counts() const = 0;
    [[nodiscard]] virtual std::span<const std::int32_t> snapshot_slots() const  = 0;
    // Waits for the Gen5 copies queued so far; teardown only (errors are not reported).
    virtual void synchronize() noexcept = 0;
};

// What one service call found and did, cumulative since startup (telemetry).
struct ExpertMovementStats {
    std::int64_t epochs = 0;
    std::array<std::int64_t, 3> started{};   // by ExpertExchangeKind
    std::array<std::int64_t, 3> completed{}; // by ExpertExchangeKind
    std::int64_t commits = 0, dropped = 0;
    std::int64_t hysteresis_stops = 0, cost_stops = 0, guarded = 0, claimed = 0;
    std::int64_t gate_closed_epochs = 0;
    // Copies and bytes per edge (ExpertMoveEdge order).
    std::array<std::int64_t, 4> copies{};
    std::array<std::int64_t, 4> bytes{};
};

class ExpertMovement {
public:
    // directory is the Program's durable placement, with the RAM pool's slack slots; it outlives
    // every call, and the destructor does not touch it. device carries out the executor's device
    // work; the executor owns it and destroys it after its own state. checksums holds every
    // record's startup checksum (expert_record_checksum), record code order; with
    // ExpertMovementParams::verify_moves off it may be empty.
    struct Resources {
        ExpertDirectory* directory = nullptr;
        std::unique_ptr<ExpertMovementDevice> device;
        std::vector<std::uint64_t> checksums;
        // Whether epochs are kept for take_telemetry (a route profile is written).
        bool record_epochs = false;
    };

    // prior: the startup profile's counts, one per directory record (ExpertMovementPolicy). Throws
    // std::invalid_argument for invalid parameters or resources.
    ExpertMovement(const ExpertMovementParams& params, std::span<const std::uint64_t> prior,
                   Resources resources);
    ~ExpertMovement();
    ExpertMovement(const ExpertMovement&)            = delete;
    ExpertMovement& operator=(const ExpertMovement&) = delete;

    // Counts a settled decode or verification forward without contributing timing to the gate.
    void note_round() noexcept { ++epoch_rounds_; }

    // Counts the forward and adds a valid helper round's busy times to the gate's epoch sums.
    void note_round(const RoundSides& sides);

    // One settled boundary, on `stream` (ordered after every round, joined into the compute
    // stream after the call): polls copies, commits completed moves, starts copies whose fences
    // passed, frees fenced slots, takes epoch snapshots and starts planned exchanges within the
    // rate limits. Returns whether work is outstanding (exchanges, fences or a snapshot), so the
    // caller keeps polling an idle server. Device failures propagate (ExpertMovementDevice);
    // a copy into RAM that fails its checksum throws ExpertMoveError, as does a refused commit.
    [[nodiscard]] bool service(cudaStream_t stream);

    // Queues an exchange as if the policy had planned it (scripted qualification). It starts at
    // a later service when its records are idle, still at the locations its kind names, and of
    // one class; otherwise it is dropped.
    void request(const ExpertExchange& exchange);

    [[nodiscard]] const ExpertMovementStats& stats() const noexcept { return stats_; }

    // The record's startup checksum; std::logic_error without checksums.
    [[nodiscard]] std::uint64_t checksum(std::int32_t code) const;

    [[nodiscard]] const ExpertMovementPolicy& policy() const noexcept { return policy_; }

    // The route-profile telemetry: cumulative counters, the epochs completed since the previous
    // call (which it hands over) and every record's location now.
    [[nodiscard]] ExpertMovementTelemetry take_telemetry();
    // Puts back the epochs of a telemetry whose snapshot could not be written, ahead of newer ones.
    void restore_epochs(std::vector<ExpertMovementEpoch> epochs);

    [[nodiscard]] bool idle() const noexcept;
    // Waits for the Gen5 copies queued so far; teardown only (errors are not reported).
    void synchronize() noexcept;

private:
    struct Exchange;
    using Ticket = ExpertMovementDevice::Ticket;

    // A RAM slot freed by a commit, released once its fence ticket is done.
    struct Fence {
        ExpertSlotId slot;
        Ticket ticket;
    };

    // Whether `plan` can start now, must wait for slack that pending exchanges and fences will
    // free, or can never start as planned (its records moved, are busy or the slack will not
    // return).
    enum class StartCheck : std::uint8_t { Ready, AwaitSlack, Invalid };
    [[nodiscard]] StartCheck check_start(const ExpertExchange& plan) const;
    void start(const ExpertExchange& plan);
    void verify_ram_copy(std::int32_t code, ExpertSlotId slot) const;
    void fence_ram(ExpertSlotId slot, cudaStream_t stream);
    void poll_epoch(cudaStream_t stream);
    void start_planned();

    ExpertMovementPolicy policy_;
    Resources resources_;
    std::deque<ExpertExchange> gen5_queue_, x4_queue_;
    std::vector<std::unique_ptr<Exchange>> exchanges_;
    std::vector<Fence> fences_;
    // The pending epoch snapshot with the directory's locations at the same boundary, the
    // previous counts, the rounds since, the snapshot epoch's rounds and the completed exchanges
    // at its start, and the epochs completed since take_telemetry.
    std::optional<Ticket> snapshot_;
    std::vector<ExpertLocation> snapshot_locations_;
    std::vector<std::int64_t> previous_;
    std::uint64_t snapshot_rounds_ = 0;
    std::array<std::int64_t, 3> completed_at_epoch_{};
    std::vector<ExpertMovementEpoch> recent_epochs_;
    std::int32_t epoch_rounds_ = 0;
    // Criticality gate sums over the epoch's valid helper rounds, and the gate in force.
    double busy_5090_us_ = 0.0, busy_r9700_us_ = 0.0;
    bool gate_open_ = true;
    ExpertMovementStats stats_;
};

} // namespace ninfer::runtime::expert_offload
