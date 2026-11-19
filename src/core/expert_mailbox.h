#pragma once

#include "core/expert_mailbox_protocol.h"
#include "core/hip_device.h"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace ninfer {
class ExpertMailbox {
public:
    // CUDA context and the selected HIP context must already exist. No expert-store registration.
    // capacity is the decode round's token capacity in [1,48]; prefill_capacity is the token
    // capacity of one prefill ring entry (0: no prefill ring).
    ExpertMailbox(std::uint32_t capacity, std::uint32_t prefill_capacity);
    ~ExpertMailbox();
    ExpertMailbox(const ExpertMailbox&)            = delete;
    ExpertMailbox& operator=(const ExpertMailbox&) = delete;
    [[nodiscard]] ExpertMailboxView cuda_view() const noexcept;
    [[nodiscard]] ExpertMailboxView hip_view() const noexcept;
    [[nodiscard]] ExpertPrefillView cuda_prefill_view() const noexcept;
    [[nodiscard]] ExpertPrefillView hip_prefill_view() const noexcept;
    [[nodiscard]] std::size_t bytes() const noexcept;
    [[nodiscard]] static std::size_t allocation_bytes(std::uint32_t capacity,
                                                      std::uint32_t prefill_capacity);
    // Single host owner, idle boundary only; flags are never reset. Stream owners must outlive
    // this mailbox. GPU submissions follow begin; finish joins both before slot/ingress reuse.
    [[nodiscard]] std::uint64_t begin(std::uint32_t tokens, void* cuda_stream,
                                      const HipStream& hip_stream);
    // Prefill round of `requests` ring requests (one per layer and sub-chunk, in publication
    // order), under the 300 s round deadline; otherwise as begin. Requires a prefill ring.
    [[nodiscard]] std::uint64_t begin_prefill(std::uint32_t requests, void* cuda_stream,
                                              const HipStream& hip_stream);
    void cancel() noexcept;
    // Exception/teardown path: request cancellation and join. If both joins succeed and only
    // cancellation was latched, clear its device codes/seals at idle for reuse. Fatal errors
    // remain sticky; failed runtime joins retain backing until process exit. No output from
    // the discarded round is licensed.
    void cancel_and_drain() noexcept;
    // Coarse watchdog: 30 s until host cancellation, then drain bounded GPU polls. Throws HipError
    // with the latched sequence/layer/side after both join attempts, never licenses failed output.
    // A cancelled finish throws to prevent output licensing; cancel_and_drain may then recover
    // benign host cancellation. Protocol, deadline, helper and runtime failures stay sticky.
    void finish();
    [[nodiscard]] ExpertWireFailure failure() const;
    // True at idle/joined boundaries. After a failed drain, enclosing owners must also be retained.
    [[nodiscard]] bool drained() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Startup-only exact nonce exchange qualifying both aliases, payload directions and 64-bit
// sequence atomics before graph capture/readiness. Leaves the mailbox idle; failures poison it.
void qualify_expert_mailbox(ExpertMailbox& mailbox, void* cuda_stream, const HipStream& hip_stream);

// Capturable raw transfers. These own no expert semantics. Input/output are CUDA VRAM planes.
// acquire/copy skips N=0 without polling/reading a response. Publish uses current ingress sequence.
void expert_mailbox_cuda_publish(ExpertMailboxView view, std::uint32_t layer, const void* x,
                                 const void* ids, const void* weights, const std::uint32_t* count,
                                 void* stream);
void expert_mailbox_cuda_acquire(ExpertMailboxView view, std::uint32_t layer,
                                 const std::uint32_t* count, void* partial, void* stream);

// Shape of one prefill ring request: its round-local index, layer, token count n in
// [1, prefill_capacity] and activation bytes per token (5120 BF16, or 2560 E4M3 codes with FP32
// row scales). Both ends of a request must use the same shape.
struct ExpertPrefillShape {
    std::uint32_t request, layer, tokens;
    std::size_t activation_row_bytes;
    bool row_scales;
};

// CUDA end of one prefill request, on `stream`: DMA of the VRAM planes into the ring entry's
// pinned request payload (activations [n, activation_row_bytes], scales [n] FP32 when
// row_scales, routes [n,10] x 8 bytes), then one kernel that release-publishes the header (Failed
// after a latched error or cancellation). The acquire waits for the matching response (bounded
// by kExpertPrefillWaitNs; a failure latches its error and the round must not be licensed) and
// then DMA-copies BF16 [n,2560] into `result`. The copy runs even after a failed wait, so the
// bytes of a failed round are unspecified and never licensed. Planes are 16-byte aligned.
void expert_mailbox_cuda_prefill_publish(ExpertPrefillView view, const ExpertPrefillShape& shape,
                                         const void* activations, const void* scales,
                                         const void* routes, void* stream);
void expert_mailbox_cuda_prefill_acquire(ExpertPrefillView view, const ExpertPrefillShape& shape,
                                         void* result, void* stream);

// HIP end: import waits (bounded) for the request, writes *count = n (0 after a failure), then
// DMA-copies the payload planes into VRAM; export DMA-copies BF16 [n,2560] from `result` into the
// ring entry and release-publishes the response (Failed after a latched error or when *count is
// not n). Between them the
// caller runs the expert Op, which reads *count.
void expert_mailbox_hip_prefill_import(ExpertPrefillView view, const ExpertPrefillShape& shape,
                                       void* activations, void* scales, void* routes,
                                       std::uint32_t* count, const HipStream& stream);
void expert_mailbox_hip_prefill_export(ExpertPrefillView view, const ExpertPrefillShape& shape,
                                       const void* result, const std::uint32_t* count,
                                       const HipStream& stream);

// HIP import/export use caller-owned VRAM staging. count is always zero on SKIP/error; downstream
// Op kernels must consume it. T48 fixed-capacity DMA is ordered between acquire/publish kernels.
void expert_mailbox_hip_import(ExpertMailboxView view, std::uint32_t layer, void* x, void* ids,
                               void* weights, std::uint32_t* count, std::uint32_t tokens,
                               const HipStream& stream);
void expert_mailbox_hip_export(ExpertMailboxView view, std::uint32_t layer, const void* partial,
                               const std::uint32_t* count, std::uint32_t tokens,
                               const HipStream& stream);
// Raw metadata layout transform: zip two U32 planes of ten fields per compact row into U64
// entries (low word from first, high word from second). No ID/weight interpretation.
void expert_mailbox_hip_interleave(const void* first, const void* second, void* pairs,
                                   const std::uint32_t* count, const HipStream& stream);
// Exact bounded per-record byte checksum; result is one U64 per span, no expert mathematics.
void expert_mailbox_hip_checksum(const void* data, std::size_t bytes, std::uint64_t* result,
                                 const HipStream& stream);

} // namespace ninfer
