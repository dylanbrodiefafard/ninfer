#pragma once

#include "core/expert_mailbox.h"
#include "runtime/expert_helper_placement.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

namespace ninfer::targets::qwen3_8_flash_next {
class LoadedModel;
struct ExpertSlotPlan;

struct ExpertHelperMemory {
    std::size_t free_at_start_bytes = 0, reserve_bytes = kHelperReserveBytes;
    std::size_t record_bytes = 0, nonrecord_device_bytes = 0;
    // Of the non-record bytes, the prefill workspace and planes on the helper.
    std::size_t prefill_device_bytes = 0;
    std::size_t cuda_device_bytes = 0, mailbox_host_bytes = 0;
    std::array<std::int32_t, 2> record_counts{};
};

struct ExpertHelperCudaView {
    ExpertMailboxView mailbox;
    // Layer-major U32[48,16] device bitsets. local_eligibility is P union T, the routes the 5090
    // always computes; admission_eligibility is the F3 records of T, the only records its cache
    // admits or stages (every P record is pinned, every NVFP4 record of T stays mapped). The
    // mirror domain, the F3 records of H, belongs to the cache (ExpertResidency::mirror_state).
    const std::uint32_t* local_eligibility;
    const std::uint32_t* admission_eligibility;
    // U32[16]: the current layer's routed local set, P union T union the resident mirrors, that
    // moe_expert_partition writes and moe_experts_local_partial reads (stream ordered per layer).
    std::uint32_t* routed_local;
    float* local_partial;
    float* remote_partial;
    // Prefill link panels, all for `prefill_tokens` columns. The sub-chunk's activation codes and
    // scales (A8 only), its helper route planes, the landing buffer of the helper's BF16
    // partial and two rings (indexed by request parity) of the FP32 local partial and the
    // hyper-connection write scales a deferred join still needs.
    std::uint32_t prefill_tokens;
    std::uint8_t* prefill_codes;
    float* prefill_scales;
    std::int32_t* prefill_ids;
    float* prefill_weights;
    std::uint16_t* prefill_remote;
    std::array<float*, kExpertPrefillRing> prefill_partial;
    std::array<float*, kExpertPrefillRing> prefill_write_scale;
    // Compact VRAM sources: partition writes these, then core owns the guarded mapped copy.
    std::uint16_t* compact_x;
    std::int32_t* compact_ids;
    float* compact_weights;
    std::int32_t* compact_map;
    std::uint32_t* compact_count;
};

inline constexpr std::uint32_t kHelperPrefillMaxTokens = 4096;

// How ExpertHelper::mirror_readback treats an unfinished readback: Poll returns null at once,
// Wait sleeps until it finishes. Both throw once its deadline has passed.
enum class MirrorReadback : std::uint8_t { Poll, Wait };

// One immutable placement and one serialized round owner for this Program. Construct the link
// before Forward captures its graphs; the addresses are final, but the graphs cannot run yet.
// place allocates the HIP bank and publishes eligibility once the primary fixed budget is known.
// The Program streams records to their destinations, then finish_upload licenses execution.
// round_width is the startup-fixed packed columns per request of the widest round, in [1,
// kDflashWidth]: the DFlash2 chain width K + 1 of the configured draft ceiling, or 1 without
// speculation. CUDA/HIP stream owners and the LoadedModel outlive it. Destruction cancels/joins
// before destroying graphs or any GPU storage. Internal activation is startup-only; flag-off
// construction never calls this class.
class ExpertHelper {
public:
    // prefill_tokens is the widest prefill sub-chunk, in [49, kHelperPrefillMaxTokens].
    ExpertHelper(std::string_view pci, std::int32_t lanes, std::int32_t round_width,
                 std::uint32_t prefill_tokens, void* cuda_stream);
    // The placement place() makes for fixed_primary, without allocating: a deterministic function
    // of the model's codecs, the compiled routing counts, fixed_primary and the helper's free VRAM
    // at construction. The Program sizes the fixed pools with it before placing.
    [[nodiscard]] ExpertHelperPlacement plan(const LoadedModel& model,
                                             const ExpertSlotPlan& fixed_primary) const;
    // Called once, after capture and before uploading any records.
    void place(const LoadedModel& model, const ExpertSlotPlan& fixed_primary,
               std::size_t primary_flex_slots);
    ~ExpertHelper();
    ExpertHelper(const ExpertHelper&)            = delete;
    ExpertHelper& operator=(const ExpertHelper&) = delete;
    // CUDA panel bytes for decode/verify rounds of up to max_tokens in [1, kExpertMailboxMaxTokens]
    // columns and prefill requests of prefill_tokens.
    [[nodiscard]] static std::size_t cuda_device_bytes(std::uint32_t max_tokens,
                                                       std::uint32_t prefill_tokens);
    // Packed columns of the widest round: lanes * round_width; throws std::invalid_argument for
    // lanes outside [1, kMaxLanes] or round_width outside [1, kDflashWidth].
    [[nodiscard]] static std::uint32_t round_capacity(std::int32_t lanes, std::int32_t round_width);
    [[nodiscard]] const ExpertSlotPlan& primary_plan() const noexcept;
    [[nodiscard]] const ExpertHelperPlacement& placement() const noexcept;
    [[nodiscard]] ExpertHelperCudaView cuda_view() const noexcept;
    [[nodiscard]] ExpertHelperMemory memory() const noexcept;
    // Startup record upload. upload_record queues the record with layer-major index
    // `layer * 512 + expert` of the helper's bank (std::logic_error unless the placement gives it
    // to the helper); the span is copied before the call returns, and calls are thread-safe.
    // finish_upload joins the transfers and verifies every record against its CPU checksum, once
    // every helper-owned record was queued.
    void upload_record(std::int32_t index, std::span<const std::byte> bytes);
    void finish_upload();
    // Mirror readback: begin queues the D2H of one immutable F3 bank record (index in the mirror
    // domain, std::logic_error otherwise) on a HIP copy stream of its own into one
    // 1,996,800-byte host buffer pinned by both runtimes. It never waits for the mailbox stream
    // and the mailbox never waits for it. Readbacks run in call order; a caller must not begin
    // one while a CUDA copy may still read the bytes of the previous one. mirror_readback
    // returns the buffer once the latest readback finished, or null while it runs in Poll mode.
    // The oldest readback not yet seen finished has the decode round's 30 s mailbox deadline:
    // past it, either call throws HipError and poisons the helper (check_failure throws from
    // then on), so a hung R9700 fails the Engine instead of stalling it.
    void begin_mirror_readback(std::int32_t index);
    [[nodiscard]] const void* mirror_readback(MirrorReadback mode);
    // No CPU per-layer work. begin launches the pre-instantiated 48-layer HIP graph before CUDA A.
    // finish joins both streams and reports any first error before callers may license output.
    [[nodiscard]] std::uint64_t begin_round(std::uint32_t tokens);
    void finish_round();
    // Prefill round of `requests` requests, one per layer and sub-chunk in publication order.
    // submit_prefill enqueues, on the CUDA stream, the DMA of the sub-chunk's planes and the
    // request header, then queues the helper's end of the request; collect_prefill enqueues the
    // wait for its response and the DMA of its BF16 partial into `result`. Ring entry
    // request % 2 is reused by request + 2, so the caller collects request k before submitting
    // request k + 2. finish_round joins both runtimes; a failed round poisons the helper.
    [[nodiscard]] std::uint64_t begin_prefill_round(std::uint32_t requests);
    void submit_prefill(const ExpertPrefillShape& shape, const void* activations,
                        const void* scales, const void* ids, const void* weights);
    void collect_prefill(const ExpertPrefillShape& shape, void* result);
    void seal_prefill_round();
    // Idle-boundary check used by every Forward entry point; poisoned state cannot be reused.
    void check_failure() const;
    void cancel_round() noexcept;
    // Host abort: joins both runtimes and retires execution tracking. Benign cancellation
    // leaves reusable idle storage; real failures remain visible through check_failure().
    void cancel_and_drain() noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace ninfer::targets::qwen3_8_flash_next
