#pragma once

#include "core/expert_mailbox_protocol.h"
#include "core/hip_device.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace ninfer {
// The fatal Host failure a host abort latches (ExpertMailbox::abort): Runtime when the mailbox's
// own round faulted on the host (its helper's graph launch failed after the 5090 began the
// round), OtherHelper when the round ends because the round of another helper's mailbox, begun
// with it for the same 5090 round, failed.
enum class ExpertHostAbort : std::uint8_t { Runtime, OtherHelper };

class ExpertMailbox {
public:
    // CUDA context and the selected HIP context must already exist. No expert-store registration.
    // geometry is the payload dimensions (expert_mailbox_geometry_valid, std::invalid_argument
    // otherwise); capacity is the primary decode ring's packet capacity (the widest round);
    // split_capacity is the split ring's capacity. Both are bounded by kExpertMailboxMaxTokens
    // (split_capacity = 0: every round is unsplit and no split ring is allocated).
    // prefill is the prefill ring ({}: none), std::invalid_argument for an impossible one.
    // import_route is fixed for both decode rings; it does not affect prefill. request_wait bounds
    // a decode import's wait for its request, and the round ends kExpertDecodeRoundMarginNs later.
    ExpertMailbox(const ExpertMailboxGeometry& geometry, std::uint32_t capacity,
                  std::uint32_t split_capacity, const ExpertPrefillRing& prefill,
                  ExpertImportRoute import_route        = ExpertImportRoute::Split48,
                  std::chrono::nanoseconds request_wait = std::chrono::nanoseconds{
                      kExpertRequestWaitNs});
    ~ExpertMailbox();
    ExpertMailbox(const ExpertMailbox&)            = delete;
    ExpertMailbox& operator=(const ExpertMailbox&) = delete;
    // The split ring's views exist only with a split ring (std::logic_error otherwise).
    [[nodiscard]] ExpertMailboxView cuda_view(ExpertDecodeRing ring) const;
    [[nodiscard]] ExpertMailboxView hip_view(ExpertDecodeRing ring) const;
    [[nodiscard]] ExpertPrefillView host_prefill_view() const noexcept;
    [[nodiscard]] ExpertPrefillView cuda_prefill_view() const noexcept;
    [[nodiscard]] ExpertPrefillView hip_prefill_view() const noexcept;
    [[nodiscard]] std::size_t bytes() const noexcept;
    // The split ring's packet capacity; 0 when the mailbox has no split ring.
    [[nodiscard]] std::uint32_t split_capacity() const noexcept;
    // Host alias of the HIP timestamps the last joined decode round wrote (ExpertHipRoundTimes).
    // Valid only at an idle, drained boundary (std::logic_error otherwise); the next begin lets
    // the helper rewrite it.
    [[nodiscard]] const ExpertHipRoundTimes& hip_round_times() const;
    // Host alias of `ring` (request headers and payload planes of the last joined decode round),
    // under the same boundary rule as hip_round_times; std::logic_error for a missing split ring.
    [[nodiscard]] const ExpertMailboxView& host_view(ExpertDecodeRing ring) const;
    [[nodiscard]] static std::size_t allocation_bytes(const ExpertMailboxGeometry& geometry,
                                                      std::uint32_t capacity,
                                                      std::uint32_t split_capacity,
                                                      const ExpertPrefillRing& prefill);
    [[nodiscard]] const ExpertMailboxGeometry& geometry() const noexcept;
    // Decode round of `tokens` packed columns. first_tokens 0 sends every layer's request on the
    // primary ring (tokens <= capacity); otherwise the round is split, the primary ring carrying
    // packets of first_tokens columns and the split ring packets of tokens - first_tokens columns
    // (each within its ring's capacity), and the round completes when both rings' responses of
    // every geometry layer are published. Single host owner, idle boundary only; flags are never
    // reset. Stream owners must outlive this mailbox. GPU submissions follow begin; finish joins
    // both before slot/ingress reuse. cuda_stream runs the round's acquires in order, or the graph
    // that contains them. publish_stream is the CUDA stream of the publishes if it is another one
    // (null: cuda_stream); finish joins it too, because its copies write the slots. With a publish
    // stream, or a publish branch in a captured graph, the caller makes each layer's acquire wait
    // for that layer's publish (an event, captured as a graph edge). Unordered, both may share a
    // hardware queue with the acquire first, which then blocks its own publish until its deadline.
    // The edge costs no overlap: the acquire needs the answer to that request.
    [[nodiscard]] std::uint64_t begin(std::uint32_t tokens, std::uint32_t first_tokens,
                                      void* cuda_stream, const HipStream& hip_stream,
                                      void* publish_stream = nullptr);
    // Prefill round of `requests` ring requests (one per layer and sub-chunk, in publication
    // order), under the 300 s round deadline; otherwise as begin. Requires a prefill ring.
    // `outstanding` is the most requests the caller's schedule has published at any time before it
    // acquires the oldest of them. The ring needs an entry for each (std::invalid_argument
    // otherwise): with fewer, a publish would overwrite a request in use, or wait on its stream for
    // an acquire queued behind it. The caller keeps every publish ahead, in host submission order,
    // of the first acquire that needs a response, and queues each export before the next import:
    // streams may share a hardware queue, where a wait blocks the work behind it. A publish on
    // another stream than the acquires is ordered by the caller after the acquire whose entry it
    // reuses.
    // Finish drains both HIP streams even when only part of a round was submitted.
    [[nodiscard]] std::uint64_t begin_prefill(std::uint32_t requests, std::uint32_t outstanding,
                                              void* cuda_stream, const HipStream& hip_stream,
                                              const HipStream& response_stream,
                                              void* publish_stream = nullptr);
    // Benign cancellation of the active round. Decode waits stop on it; prefill ticket waits
    // keep their ring slots leased and still end only on their tickets, their deadlines, or a
    // fatal failure or host abort of the round.
    void cancel() noexcept;
    // Host abort of the active round, by its single host owner, for a cause the device sides
    // cannot see. It latches `cause` as the round's Host failure unless a fatal Host failure (the
    // watchdog's deadline) is latched already, then writes the abort and cancellation lines, so
    // every decode wait and prefill ticket wait of the round ends at once instead of at its
    // deadline. The round stays active: finish joins both runtimes and throws the latched
    // failure, and the mailbox stays poisoned (cancel_and_drain does not recover it). A no-op at
    // an idle boundary.
    void abort(ExpertHostAbort cause) noexcept;
    // Exception/teardown path: request cancellation and join. If both joins succeed and only
    // cancellation was latched, clear its device codes/seals at idle for reuse. Fatal errors
    // remain sticky; failed runtime joins retain backing until process exit. No output from
    // the discarded round is licensed.
    void cancel_and_drain() noexcept;
    // Coarse watchdog: past the round deadline (120 s decode, 300 s prefill) it latches a Host
    // Deadline and aborts the round, which ends every mailbox ticket and response wait; a runtime
    // fault seen while joining aborts it the same way before the other join. Throws HipError with
    // the latched sequence/layer/side after both join attempts, never licenses failed output. A
    // cancelled finish throws to prevent output licensing; cancel_and_drain may then recover benign
    // host cancellation. Protocol, deadline, helper and runtime failures stay sticky.
    void finish();
    // The first phase of finish, for an owner that joins several mailboxes' helpers before the
    // shared CUDA stream: samples the CUDA stream, joins both HIP streams of the active round
    // (aborting the round on a runtime fault, as finish does) and returns false when either join
    // or the sample found a runtime fault. finish then joins only the CUDA stream and reports the
    // outcome. Repeated calls return the recorded outcome; true at an idle boundary.
    [[nodiscard]] bool join_helper_streams() noexcept;
    [[nodiscard]] ExpertWireFailure failure() const;
    // For best-effort fault attribution while draining a helper set: never reads active wire
    // records. None means that no settled failure is available.
    [[nodiscard]] ExpertWireError settled_error() const noexcept;
    // At an idle boundary: true when a fatal failure is latched or a runtime join failed, so no
    // drain can make the mailbox reusable. A benign Cancelled record that recovery could not clear
    // also refuses begin but is not counted. False while a round is active.
    [[nodiscard]] bool poisoned() const noexcept;
    // True at idle/joined boundaries. After a failed drain, enclosing owners must also be retained.
    [[nodiscard]] bool drained() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Startup-only exact nonce exchange qualifying both aliases, every payload plane of the mailbox's
// geometry in both directions and the transfer of 64-bit publication words with both halves
// nonzero before graph capture/readiness, on the primary ring and, when present, on both rings of
// a split round. The exchange does not race, so it does
// not qualify single-copy atomicity of racing reads (the mailbox test's word-atomicity fuzz does).
// Leaves the mailbox idle; failures poison it.
void qualify_expert_mailbox(ExpertMailbox& mailbox, void* cuda_stream, const HipStream& hip_stream);

// Capturable raw transfers on the ring `view` names. These own no expert semantics. Input/output
// are CUDA VRAM planes. Publish is one CTA and uses the current ingress sequence; `tokens` is the
// columns of the packet the captured graph sends on the view's ring (in [1, view.capacity],
// std::invalid_argument otherwise), which must equal expert_packet_tokens of the ingress line: a
// mismatch, including a ring without a packet this round, or a count above tokens publishes a
// Failed word, for which the helper's import records Protocol. A publish may run beside an acquire
// of another layer. `scales` is the request's FP32 scale plane [N, scale_bytes / 4]
// when the view's geometry has one (ignored otherwise). Fixed-width DMA packets
// (expert_request_dma) take the writer-guard handshake that excludes the helper's request DMA.
// Acquire spreads the response copy over ceil(capacity / 4) CTAs of four columns, each acquiring
// the publication word before it reads; it skips N=0 without polling/reading a response. Both
// aliases and `partial` hold [N, result_bytes] bytes. With a non-null view.cuda_times,
// publish stamps the packet's publish_end after its release store and the acquire's first CTA
// stamps acquire_start at entry and acquire_end once its wait ends (at entry for N=0).
void expert_mailbox_cuda_publish(ExpertMailboxView view, std::uint32_t layer, const void* x,
                                 const void* scales, const void* ids, const void* weights,
                                 const std::uint32_t* count, std::uint32_t tokens, void* stream);
void expert_mailbox_cuda_acquire(ExpertMailboxView view, std::uint32_t layer,
                                 const std::uint32_t* count, void* partial, void* stream);
// Qualification only: expert_mailbox_cuda_publish whose writer, once it has read the ingress line
// and, for a fixed-width DMA packet, claimed the writer guard, waits `hold` (1 to
// 1,000,000 us, std::invalid_argument otherwise) on the global timer before its first payload
// store. On the request-DMA route the guard stays claimed meanwhile, so a helper import that stops
// in that window (cancellation, deadline) seals the slot and waits for the writer to finish.
void expert_mailbox_cuda_publish_held(ExpertMailboxView view, std::uint32_t layer, const void* x,
                                      const void* scales, const void* ids, const void* weights,
                                      const std::uint32_t* count, std::uint32_t tokens,
                                      std::chrono::microseconds hold, void* stream);

// HIP side of a round, in stream order per layer L and ring: expert_mailbox_hip_import(L) acquires
// request L of the view's ring, whose packet must have `tokens` columns, into caller-owned VRAM
// staging (x, the scale plane when the geometry has one, ids and weights; count is always zero on
// SKIP/error,
// and downstream Op kernels must consume it) and stages, in the caller-owned VRAM word
// *publication, response L's publication word (expert_decode_word: Failed when the import failed
// or was cancelled). The helper Op then writes rows [0, count) of response L in place through the
// slot's HIP partial alias and, as its completion signal, release-stores *publication into the
// response word at system scope after its last payload store. count and publication are read by the
// Op, rewritten by the next import. Mapped packets use ceil(T / 4) activation CTAs and a route
// CTA; each copies only populated rows. A fixed-width DMA packet uses one CTA followed by DMA of
// all T request rows, whatever the compact count. The Op's completion signal
// serves calls of at most ops::kMoeHelperPersistentMaxTokens; a wider round's helper call is
// followed by expert_mailbox_hip_publish, which publishes response L the same way. The import's
// request acquirer stamps import_start at entry and import_acquired when its wait ends.
void expert_mailbox_hip_import(ExpertMailboxView view, std::uint32_t layer, void* x, void* scales,
                               void* ids, void* weights, std::uint32_t* count,
                               std::uint64_t* publication, std::uint32_t tokens,
                               const HipStream& stream);
// Publishes response `layer` of a round whose helper call takes no completion signal (more than
// ops::kMoeHelperPersistentMaxTokens columns): one thread, queued after that call in stream order,
// release-stores *publication (the import's staged publication word) into the response word at
// system scope, which also writes back every earlier kernel's mapped payload stores.
void expert_mailbox_hip_publish(ExpertMailboxView view, std::uint32_t layer,
                                const std::uint64_t* publication, std::uint32_t tokens,
                                const HipStream& stream);
// One thread, queued after the round's last helper call or publish in stream order: a system-scope
// fence that writes back every earlier timestamp and payload store, then the round-end stamp
// (ExpertHipRoundTimes::round_end). It publishes nothing the protocol reads.
void expert_mailbox_hip_round_end(ExpertMailboxView view, const HipStream& stream);
// Startup qualification's stand-in for the helper Op: writes rows [0, *count) of a VRAM partial
// into response `layer`'s payload through the HIP alias with plain stores, then publishes it with
// the Op's completion signal (a system-scope release store of *publication).
void expert_mailbox_hip_store_partial(ExpertMailboxView view, std::uint32_t layer,
                                      const void* partial, const std::uint32_t* count,
                                      const std::uint64_t* publication, std::uint32_t tokens,
                                      const HipStream& stream);
// Exact bounded per-record byte checksum; result is one U64 per span, no expert mathematics.
void expert_mailbox_hip_checksum(const void* data, std::size_t bytes, std::uint64_t* result,
                                 const HipStream& stream);

// Prefill ring transfers (one request per layer and sub-chunk, ExpertMailbox::begin_prefill).
// Shape of one prefill ring request: its round-local index, layer, token count n in
// [1, ring.tokens] and its activation form (the geometry's A8 form if it has one, or with
// prefill_a16 the A16 form of activation_bytes BF16 bytes and no scales). Both ends of a request
// must use the same shape.
struct ExpertPrefillShape {
    std::uint32_t request, layer, tokens;
    ExpertPrefillForm form;
};

// The A16 form of a geometry with prefill_a16.
[[nodiscard]] constexpr ExpertPrefillForm
expert_prefill_a16(const ExpertMailboxGeometry& geometry) noexcept {
    return {.activation_bytes = geometry.activation_bytes, .scale_bytes = 0};
}

// True when the shape fits a ring of `capacity` tokens per entry over `geometry`'s layers and
// names one of the activation forms the geometry's planes hold. Both ends reject any other shape
// before queueing work.
[[nodiscard]] constexpr bool expert_prefill_shape_valid(const ExpertPrefillShape& shape,
                                                        const ExpertMailboxGeometry& geometry,
                                                        std::uint32_t capacity) noexcept {
    const auto is = [&shape](const ExpertPrefillForm& form) {
        return shape.form.activation_bytes == form.activation_bytes &&
               shape.form.scale_bytes == form.scale_bytes;
    };
    const bool a8  = !expert_prefill_form_absent(geometry.prefill_a8) && is(geometry.prefill_a8);
    const bool a16 = geometry.prefill_a16 && is(expert_prefill_a16(geometry));
    return shape.tokens != 0 && shape.tokens <= capacity && shape.layer < geometry.layers &&
           shape.request < kExpertPrefillMaxRequests && (a8 || a16);
}

// CUDA end of one prefill request, on `stream`: DMA of the VRAM planes into the ring entry's
// pinned request payload (activations [n, form.activation_bytes], scales [n, form.scale_bytes]
// when the form has them, route ids I32 [n, routes] and weights FP32 [n, routes]), then one kernel
// that release-publishes the header (Failed after a latched error or cancellation). The acquire
// waits for the matching response (bounded by kExpertPrefillWaitNs and ended early only by a fatal
// failure or host abort of the round, not by cancellation; a failure latches its error and the
// round must not be licensed) and then DMA-copies [n, result_bytes] bytes into `result`. The copy
// runs even after a failed wait, so the bytes of a failed round are unspecified and never
// licensed. Planes are 16-byte aligned. If supplied, `wait_ns` is a device scalar written by
// the acquire kernel, excluding the result DMA. The next publish on this stream is ordered
// after that DMA, not merely after the acquire.
void expert_mailbox_cuda_prefill_publish(ExpertPrefillView view, const ExpertPrefillShape& shape,
                                         const void* activations, const void* scales,
                                         const void* ids, const void* weights, void* stream);

// Optional device aliases of a preallocated host-visible capture entry. The route plane has
// room for shape.tokens * view.geometry.routes IDs. Read only after the CUDA stream joins.
struct ExpertPrefillCapture {
    struct Headers {
        ExpertWireHeader request, response;
    };

    Headers* headers  = nullptr;
    std::int32_t* ids = nullptr;
};

void expert_mailbox_cuda_prefill_acquire(ExpertPrefillView view, const ExpertPrefillShape& shape,
                                         void* result, void* stream,
                                         std::uint64_t* wait_ns       = nullptr,
                                         ExpertPrefillCapture capture = {});

// HIP end: import waits (bounded) for the request, writes *count = n (0 after a failure), then
// DMA-copies the payload planes into VRAM; export DMA-copies the response rows from `result` into
// the ring entry and release-publishes the response (Failed after a latched error or when *count is
// not n). Between them the caller runs the expert Op, which reads *count. Unlike the decode
// ring's in-place response, the prefill response is DMA-staged: its n-row payload is far
// larger than a decode round's, and one host-enqueued copy moves it at link bandwidth.
void expert_mailbox_hip_prefill_import(ExpertPrefillView view, const ExpertPrefillShape& shape,
                                       void* activations, void* scales, void* ids, void* weights,
                                       std::uint32_t* count, const HipStream& stream);
void expert_mailbox_hip_prefill_export(ExpertPrefillView view, const ExpertPrefillShape& shape,
                                       const void* result, const std::uint32_t* count,
                                       const HipStream& stream);

} // namespace ninfer
