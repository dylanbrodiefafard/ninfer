#pragma once

// The R9700 expert helpers of the Mistral 5 family (plans/mistral5-nano-helper.md, Sections 3.4 and
// 3.5). A helper holds the records at home on it for the whole life of the Program, receives the
// latent inputs and routes of the tokens that use them, and returns FP32 partial sums. It never
// sees the expert cache: a route whose record has a mirror on the RTX 5090 is simply missing from
// its packet. No HIP headers; the queued operations are in expert_helper_device.h.

#include "targets/mistral5/impl/model_view.h"
#include "targets/mistral5/impl/runtime/expert_helper_link.h"
#include "targets/mistral5/impl/runtime/expert_helpers.h"
#include "targets/mistral5/impl/runtime/expert_placement_planner.h"

#include "core/expert_mailbox.h"
#include "core/tensor.h"
#include "ninfer/ops/moe_expert_partition.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

// What a helper needs to know before it can be built.
struct ExpertHelperOptions {
    std::string pci; // normalized domain:bus:device.function
    // The packed columns of every decode or verification round the Program can run, each in
    // [1, kHelperRoundTokens].
    std::vector<std::uint32_t> round_tokens;
    // The most columns of a prefill sub-chunk, at most kHelperPrefillMaxTokens.
    std::uint32_t prefill_tokens = 0;
    // FP32 [28][512][3], the trunk's matrix scales (MoeExpertBank::matrix_scales, layer-major).
    std::span<const float> matrix_scales;
    // Rounds before prefill on the card: the rounds' queue has the high priority, and a prefill's
    // expert kernels leave their places while a round's expert Op runs. Results are the same.
    bool prefill_yields = true;
    // Whether the bank can be read while serving (ExpertBankReader), through kExpertBankCopies
    // records of private anonymous host memory that CUDA pins and both cards reach.
    bool bank_reads = false;
    // Whether decode rounds measure how long the RTX 5090 waits for each layer's answer.
    bool round_waits    = false;
    bool paired_receive = false;
};

struct ExpertHelperMemory {
    std::size_t free_at_start_bytes = 0;
    std::size_t overhead_bytes      = 0; // everything but the bank, as measured
    std::size_t bank_bytes          = 0;
    std::size_t mailbox_bytes       = 0; // pinned host memory
    double upload_seconds           = 0.0;
};

/**
 * One R9700: its bank and two links to it, one for the decode and verification rounds and one for
 * the prefill rounds. A link is a mailbox, HIP queues and a program with its own staging.
 *
 * Life. Construction refuses to start without the driver settings of require_hip_driver_memory(),
 * before any HIP call, then builds each mailbox and exchanges a test packet, instantiates every
 * round's graph, runs each kernel once and measures what that took. bank_records() then says how
 * many records fit, and load() fills the bank. Rounds follow.
 *
 * Rounds. begin_round or begin_prefill opens a round and queues the helper's side, then every trunk
 * layer runs split, publish and receive on the RTX 5090's streams, and finish joins every stream of
 * the round on both cards. The host takes part in no step between begin and finish. All operands
 * are read on the devices. A round and a prefill round may be open at once, on different CUDA
 * streams and called from two threads; both programs then share the card's compute units.
 *
 * Order. The caller makes each receive wait for its publish (an event between the two streams), and
 * each publish wait for the receive that last used its mailbox entry: the same layer order on both
 * streams, and for prefill the previous layer's receives before the next layer's publishes. A
 * prefill layer queues every publish before its first receive, and makes each receive wait for the
 * last reader of its answer buffer.
 *
 * Failures. A failed round throws from finish (or from the begin that finds the helper failed) and
 * leaves that link unusable; nothing is computed elsewhere instead. The other link's round is not
 * cancelled: its owner does that. Calls for one kind of traffic come from one thread at a time, and
 * every call without a kind from the only thread that then uses the object. The constructing
 * thread's CUDA device is the RTX 5090.
 */
class ExpertHelper {
public:
    // Bank records per step of the bank check. The checksum kernel is one workgroup, so a record
    // takes far longer than its bytes need at the card's full bandwidth, and a round that begins
    // meanwhile waits for the whole step.
    static constexpr std::size_t kCheckRecords = 8;

    // `stream` is the compute stream, used for the test exchange. Throws HipError for the driver
    // settings, the device or a failed exchange, and std::invalid_argument for the options.
    ExpertHelper(const ExpertHelperOptions& options, cudaStream_t stream);
    // Cancels the open rounds and joins both cards before any storage goes.
    ~ExpertHelper();
    ExpertHelper(const ExpertHelper&)            = delete;
    ExpertHelper& operator=(const ExpertHelper&) = delete;

    // The records that fit beside the measured overhead.
    [[nodiscard]] std::int64_t bank_records() const noexcept;

    // Reads the records at home `home` from the artifact into the bank, checks each against the
    // bytes read, and licenses rounds. Once. Throws std::invalid_argument when they do not fit,
    // artifact::ArtifactError on a failed read and HipError for a transfer or a record that arrived
    // changed.
    void load(const ExpertRecordFile& file, const mistral5::ExpertPlacement& placement,
              mistral5::ExpertHome home);

    // ExpertHelpers::check_banks for this helper.
    [[nodiscard]] bool check_bank();

    // ExpertHelpers::fetch_round_waits and round_waits_us for this helper.
    void fetch_round_waits(cudaStream_t stream);
    [[nodiscard]] std::span<const float> round_waits_us() const noexcept;

    // ExpertHelpers::bank_reader for this helper.
    [[nodiscard]] ExpertBankReader* bank_reader() noexcept;

    // The driver's stops of this process's queues as this helper's card reports them, by trigger
    // (KfdQueueEvictions::count). Any thread.
    [[nodiscard]] std::optional<KfdQueueEvictionCounts> queue_evictions() noexcept;

    // ExpertHelpers::check_queues for this helper.
    [[nodiscard]] bool check_queues() noexcept;

    // Opens a round of `tokens` columns whose requests are published on `publish` and received on
    // `stream`.
    void begin_round(std::uint32_t tokens, cudaStream_t stream, cudaStream_t publish);
    // Splits and publishes layer `layer`'s request on `publish`: the latent inputs x BF16 [768,T]
    // and routes ids I32 [10,T], weights FP32 [10,T] of the tokens with an expert outside
    // `elsewhere` I32 [16], the experts this helper does not compute.
    void send(std::uint32_t layer, const Tensor& x, const Tensor& ids, const Tensor& weights,
              const Tensor& elsewhere, cudaStream_t publish);
    // Waits on `stream` for the layer's answer and copies it into device memory. The views stay
    // valid until the next send, which `publish` must order after their last reader.
    [[nodiscard]] ops::MoeHelperPartial receive(std::uint32_t layer, std::uint32_t tokens,
                                                cudaStream_t stream);

    // Opens a prefill round over `sub_chunks` sub-chunks per layer, in [1, kHelperPrefillEntries],
    // whose answers are received on `answers`. The mailbox knows only `stream` and `link`, so
    // finish and cancel_and_drain join `answers` before the mailbox ends the round: no wait of this
    // round may outlive it.
    void begin_prefill(std::uint32_t sub_chunks, cudaStream_t stream, cudaStream_t link,
                       cudaStream_t answers);
    // Selects sub-chunk `sub_chunk`'s routes to this helper on `side`.
    void select_prefill(std::uint32_t sub_chunk, const Tensor& ids, const Tensor& weights,
                        const Tensor& elsewhere, cudaStream_t side);
    // Copies the sub-chunk's inputs x BF16 [768,T] and selected routes into the ring and publishes
    // them on `link`, and queues the helper's side of the request.
    void send_prefill(std::uint32_t layer, std::uint32_t sub_chunk, const Tensor& x,
                      cudaStream_t link);
    // As receive, for a sub-chunk of `tokens` columns, into buffer sub_chunk % kPrefillAnswers;
    // valid until the next receive_prefill into it.
    [[nodiscard]] ops::MoeHelperPartial receive_prefill(std::uint32_t layer,
                                                        std::uint32_t sub_chunk,
                                                        std::uint32_t tokens, cudaStream_t answers);

    // Joins the helper's streams of the open round; false when that or the round failed, which
    // finish then reports.
    [[nodiscard]] bool join(ExpertTraffic traffic) noexcept;
    [[nodiscard]] ExpertStallWatch* stall_watch(ExpertTraffic traffic) noexcept;
    // Joins the round on both cards and throws the first failure. A no-op without an open round,
    // except that a failed helper throws.
    void finish(ExpertTraffic traffic);
    // Ends the open round at once because another helper's part of it failed.
    void abort(ExpertTraffic traffic) noexcept;
    void abandon(ExpertTraffic traffic) noexcept;
    // Exception path: cancels the open round and joins both cards.
    void cancel_and_drain(ExpertTraffic traffic) noexcept;

    [[nodiscard]] const ExpertHelperMemory& memory() const noexcept;

    // Device memory on the RTX 5090 that a helper with these extents takes.
    [[nodiscard]] static std::size_t primary_bytes(std::uint32_t round_capacity,
                                                   std::uint32_t prefill_tokens);

private:
    friend class ExpertHelperSet;
    struct Impl;
    class BankReader;
    std::unique_ptr<Impl> impl_;
};

/**
 * The R9700s of one Program. When one fails, the others' waits end at once and finish throws the
 * first cause.
 */
class ExpertHelperSet final : public ExpertHelpers {
public:
    // One to kMaxExpertHelpers loaded or unloaded helpers; paired requires two.
    ExpertHelperSet(std::vector<std::unique_ptr<ExpertHelper>> helpers,
                    ExpertHelperDispatch dispatch, ExpertHelperReturn return_mode);

    [[nodiscard]] ExpertHelper& at(std::size_t helper) { return *helpers_.at(helper); }

    [[nodiscard]] std::size_t count() const noexcept override { return helpers_.size(); }

    [[nodiscard]] std::int64_t bank_records(std::size_t helper) const override {
        return helpers_.at(helper)->bank_records();
    }

    void load(const ExpertRecordFile& file, const mistral5::ExpertPlacement& placement) override;
    [[nodiscard]] bool check_banks() override;

    [[nodiscard]] ExpertBankReader* bank_reader(std::size_t helper) override {
        return helpers_.at(helper)->bank_reader();
    }

    void begin_round(std::uint32_t tokens, cudaStream_t stream, cudaStream_t side) override;
    void send(std::uint32_t layer, const Tensor& x, const Tensor& ids, const Tensor& weights,
              std::span<const Tensor> elsewhere, cudaStream_t side) override;
    [[nodiscard]] std::span<const ops::MoeHelperPartial>
    receive(std::uint32_t layer, std::uint32_t tokens, cudaStream_t stream) override;

    void begin_prefill(std::uint32_t sub_chunks, cudaStream_t stream, cudaStream_t link,
                       cudaStream_t answers) override;
    void select_prefill(std::uint32_t sub_chunk, const Tensor& ids, const Tensor& weights,
                        std::span<const Tensor> elsewhere, cudaStream_t side) override;
    void send_prefill(std::uint32_t layer, std::uint32_t sub_chunk, const Tensor& x,
                      cudaStream_t link) override;
    [[nodiscard]] std::span<const ops::MoeHelperPartial>
    receive_prefill(std::uint32_t layer, std::uint32_t sub_chunk, std::uint32_t tokens,
                    cudaStream_t answers) override;

    void finish(ExpertTraffic traffic) override;
    [[nodiscard]] ExpertStallWatch* stall_watch(ExpertTraffic traffic) noexcept override;

    void fetch_round_waits(cudaStream_t stream) override;

    [[nodiscard]] std::span<const float> round_waits_us() const override { return round_waits_us_; }

    [[nodiscard]] std::uint32_t concurrent_return_width() const noexcept override {
        return concurrent_return_width_;
    }

    [[nodiscard]] std::span<const ExpertCudaPacketTimes>
    round_packet_times(std::size_t helper) const override;

    [[nodiscard]] std::optional<KfdQueueEvictionCounts>
    queue_evictions(std::size_t helper) noexcept override;

    [[nodiscard]] bool check_queues() noexcept override;

    void abandon(ExpertTraffic traffic) noexcept override;
    void cancel_and_drain(ExpertTraffic traffic) noexcept override;

private:
    template <class Begin>
    void begin_all(ExpertTraffic traffic, Begin&& begin);

    void send_paired(std::uint32_t layer, const Tensor& x, const Tensor& ids, const Tensor& weights,
                     std::span<const Tensor> elsewhere, cudaStream_t side);

    std::vector<std::unique_ptr<ExpertHelper>> helpers_;
    const ExpertHelperDispatch dispatch_;
    const ExpertHelperReturn return_mode_;
    bool concurrent_receive_               = false;
    std::uint32_t concurrent_return_width_ = 0;
    // Destroy the observers before the mailboxes they sample.
    std::array<std::optional<ExpertMailboxStallGroup>, 2> stall_groups_;
    // One partial per helper: of a round's latest receive, and of the prefill receives, in the one
    // of their buffer.
    std::vector<ops::MoeHelperPartial> round_partials_;
    std::array<std::vector<ops::MoeHelperPartial>, kPrefillAnswers> prefill_partials_;
    std::vector<float> round_waits_us_;
    std::vector<bool> checked_; // per helper: its part of check_banks' present pass is over
};

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
