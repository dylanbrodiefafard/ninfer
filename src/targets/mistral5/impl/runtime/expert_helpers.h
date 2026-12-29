#pragma once

// The expert helpers as the forward pass drives them (plans/mistral5-nano-helper.md, Sections 3.4
// and 3.5): for each trunk MoE layer, the tokens' latent inputs and routes go out before the mixer
// runs and FP32 partial sums come back after the local experts. Implemented for the R9700 by
// ExpertHelperSet (expert_helper.h) in a HIP-enabled build; this header needs no HIP, so the
// forward pass is the same code in every build.

#include "targets/mistral5/impl/leaf_namespace.h"

#include "core/expert_mailbox_protocol.h"
#include "core/kfd_queue_evictions.h"
#include "core/tensor.h"
#include "ninfer/ops/moe_expert_partition.h"
#include "ninfer/types.h"
#include "targets/mistral5/impl/runtime/expert_bank_reader.h"
#include "targets/mistral5/impl/runtime/expert_placement.h"
#include "targets/mistral5/impl/runtime/routed_expert_store.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>

namespace ninfer {
class ExpertStallWatch;
}

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

struct ExpertRecordFile;

/**
 * One or more helpers run as one: every call goes to each helper in order, and a receive returns
 * one partial sum per helper in that order, so the join adds them in a fixed order.
 *
 * Rounds. begin_round or begin_prefill opens a round; then every trunk layer in order sends and
 * receives, all queued on the given streams, and finish joins the round on every card. The devices
 * need nothing from the host between begin and finish.
 *
 * One round of each kind of traffic, a decode or verification round and a prefill round, may be
 * open at once. Each has its own calls and state, so the two may come from two threads: one thread
 * at a time for a kind, and no round open during bank_records, load and check_banks.
 *
 * Prefill answers arrive on a stream of their own, `answers`, so that a copy over the link runs
 * beside the compute stream's work. kPrefillAnswers of them can be held at once.
 *
 * Order, the caller's part: `stream` waits for a layer's send before its receive (an event, when
 * they are on different streams), and a layer's sends follow the previous layer's receives. A
 * prefill layer queues the sends of all its sub-chunks before its first receive, because streams
 * may share a hardware queue, where a wait blocks the work behind it. For the same reason the
 * caller queues whatever `answers` waits for before the receive that waits. The compute stream
 * waits for every prefill receive before it reads the answer, so a layer's sends, ordered after
 * that stream, still follow the previous layer's receives.
 *
 * Failures. A failed round throws from finish, or from the next begin of its kind, and the helpers
 * stay unusable for that kind: no part of a round is computed elsewhere instead. The caller ends
 * the other kind's round. A helper that stops making progress, including during a join after its
 * last response, ends the process instead (ExpertMailbox::finish).
 */
class ExpertHelpers {
public:
    // Prefill answers in device memory at once: sub-chunk s uses buffer s % kPrefillAnswers. Two
    // let one arrive while the compute stream works towards the join of the other.
    static constexpr std::size_t kPrefillAnswers = 2;

    ExpertHelpers()                                = default;
    ExpertHelpers(const ExpertHelpers&)            = delete;
    ExpertHelpers& operator=(const ExpertHelpers&) = delete;
    virtual ~ExpertHelpers()                       = default;

    // At least 1 and at most ops::kMoeJoinMaxHelpers.
    [[nodiscard]] virtual std::size_t count() const noexcept = 0;

    // The traffic-specific watch for waits on the shared primary. Only the traffic owner sets
    // its phase; a dependent host join may sample its progress.
    [[nodiscard]] virtual ExpertStallWatch* stall_watch(ExpertTraffic /*traffic*/) noexcept {
        return nullptr;
    }

    // Startup, once: how many records helper `helper`'s bank can hold, then load, which fills every
    // bank with the records at home there. No round may begin before it.
    [[nodiscard]] virtual std::int64_t bank_records(std::size_t helper) const                   = 0;
    virtual void load(const ExpertRecordFile& file, const mistral5::ExpertPlacement& placement) = 0;

    // Between rounds, on an idle Engine: compares the next few bank records of every helper with
    // what load() read, without waiting. Call again soon while it returns true, the pass over the
    // banks is not over; after false the next call starts another pass. A round may begin at any
    // time and waits for at most the records in flight. Throws std::runtime_error (HipError) for a
    // record that changed.
    [[nodiscard]] virtual bool check_banks() = 0;

    // Reads of helper `helper`'s bank, or null when the helpers were started without them
    // (ExpertHelpersOptions::bank_reads).
    [[nodiscard]] virtual ExpertBankReader* bank_reader(std::size_t /*helper*/) { return nullptr; }

    // Opens a decode or verification round of `tokens` columns, sent on `side` and received on
    // `stream`. Throws std::invalid_argument for more columns than the helpers were built for.
    virtual void begin_round(std::uint32_t tokens, cudaStream_t stream, cudaStream_t side) = 0;
    // Sends layer `layer`'s latent inputs x BF16 [768,T] and routes, ids I32 [10,T] and weights
    // FP32 [10,T]. elsewhere[h] is the I32 [16] bitset of the experts helper h does not compute.
    virtual void send(std::uint32_t layer, const Tensor& x, const Tensor& ids,
                      const Tensor& weights, std::span<const Tensor> elsewhere,
                      cudaStream_t side) = 0;
    // The layer's partial sums for ops::moe_expert_join, in device memory in `stream` order. The
    // views stay valid until the next send.
    [[nodiscard]] virtual std::span<const ops::MoeHelperPartial>
    receive(std::uint32_t layer, std::uint32_t tokens, cudaStream_t stream) = 0;

    // Opens a prefill round over `sub_chunks` sub-chunks of every layer, sent on `link` and
    // received on `answers`; `stream` is the compute stream, which finish joins.
    virtual void begin_prefill(std::uint32_t sub_chunks, cudaStream_t stream, cudaStream_t link,
                               cudaStream_t answers) = 0;
    // Selects a sub-chunk's routes on `side`; send_prefill, on `link`, waits for it.
    virtual void select_prefill(std::uint32_t sub_chunk, const Tensor& ids, const Tensor& weights,
                                std::span<const Tensor> elsewhere, cudaStream_t side) = 0;
    virtual void send_prefill(std::uint32_t layer, std::uint32_t sub_chunk, const Tensor& x,
                              cudaStream_t link)                                      = 0;
    // As receive, in `answers` order. The views and the memory behind them stay valid until the
    // next receive_prefill of a sub-chunk with the same buffer, whose copy the caller orders after
    // their last reader.
    [[nodiscard]] virtual std::span<const ops::MoeHelperPartial>
    receive_prefill(std::uint32_t layer, std::uint32_t sub_chunk, std::uint32_t tokens,
                    cudaStream_t answers) = 0;

    // Joins the open round of `traffic` on every card and throws its first failure.
    virtual void finish(ExpertTraffic traffic) = 0;

    // With ExpertHelpersOptions::round_waits, else nothing: queues the transfer of the open decode
    // round's wait times to the host. The round waits for it, so it belongs behind the round's last
    // receive, at its end, beside the copy of its results.
    virtual void fetch_round_waits(cudaStream_t /*stream*/) {}

    // Of the last finished decode round: per trunk layer time spent waiting for helper answers,
    // in microseconds. Empty when not fetched. Valid until the next finish.
    [[nodiscard]] virtual std::span<const float> round_waits_us() const { return {}; }

    // Packed width actually submitted to a concurrent receive in the latest decode round, or 0.
    [[nodiscard]] virtual std::uint32_t concurrent_return_width() const noexcept { return 0; }

    // Settled CUDA stamps in trunk layer order, from the same fetch as round_waits_us.
    [[nodiscard]] virtual std::span<const ExpertCudaPacketTimes>
    round_packet_times(std::size_t /*helper*/) const {
        return {};
    }

    // How often the driver stopped this helper's queues since startup, by trigger, or nothing
    // if the driver does not report those events. Any thread; helper < count().
    [[nodiscard]] virtual std::optional<KfdQueueEvictionCounts>
    queue_evictions(std::size_t /*helper*/) noexcept {
        return std::nullopt;
    }

    // Between rounds, on an idle Engine, about once a second: ends the process
    // (unrecoverable_failure) when the driver has suspended a helper's queues and not restored
    // them for kKfdSuspendRestoreBound (kfd_suspend_lost), as after the reset of any AMD GPU of
    // the host. Such a helper can neither answer a round nor be joined or released, and an idle
    // Engine would otherwise learn it from its next request. While a round is open, its mailbox's
    // watchdog does the same. The call also lets the log note other long stops of the queues,
    // which end nothing. False when no helper's driver reports its queue events, so that further
    // calls are useless.
    [[nodiscard]] virtual bool check_queues() noexcept { return false; }

    // Fatal host exception on this traffic's owner thread. Stop watching the abandoned round
    // without joining it. Stand-ins without a device mailbox have nothing to abandon.
    virtual void abandon(ExpertTraffic /*traffic*/) noexcept {}

    // Exception path: ends every wait of the open round of `traffic` and joins every card's streams
    // of it.
    virtual void cancel_and_drain(ExpertTraffic traffic) noexcept = 0;
};

// What the Program needs of its helpers at startup.
struct ExpertHelpersOptions {
    std::span<const std::string> pci; // normalized domain:bus:device.function, one per helper
    std::int32_t lanes          = 1;  // decode rounds of 1 to lanes rows
    std::int32_t round_width    = 1;  // of 1 to round_width columns each
    std::int32_t prefill_tokens = 1;  // of the widest prefill step
    // FP32 [28][512][3], the trunk's matrix scales in layer order.
    std::span<const float> matrix_scales;
    bool prefill_yields           = true;  // ExpertHelperOptions::prefill_yields
    bool bank_reads               = false; // ExpertHelperOptions::bank_reads
    bool round_waits              = false; // ExpertHelperOptions::round_waits
    ExpertHelperDispatch dispatch = ExpertHelperDispatch::Serial;
    ExpertHelperReturn return_mode;
};

// Starts the R9700s (ExpertHelper's constructor) without their banks. HIP-enabled builds only.
[[nodiscard]] std::unique_ptr<ExpertHelpers>
start_expert_helpers(const ExpertHelpersOptions& options, cudaStream_t stream);

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
