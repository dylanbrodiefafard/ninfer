#pragma once

#include "core/expert_mailbox_protocol.h"

#include <cuda/atomic>
#include <cuda_runtime.h>

namespace ninfer::expert_wire_cuda {
using Sequence = cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>;
using Error    = cuda::atomic_ref<ExpertWireError, cuda::thread_scope_system>;

__device__ inline std::uint64_t now_ns() {
    std::uint64_t result;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(result));
    return result;
}

// The round's ingress line, host-written before either runtime's graph launches and constant
// until both join: the raw values, read once by a leader (one mapped round trip). Nothing derived
// from them is computed at the read, so their latency overlaps whatever the leader issues next
// until the first use (expert_packet_tokens gives the ring's packet width).
struct Ingress {
    std::uint64_t sequence;
    std::uint32_t tokens, first_tokens;
};

__device__ inline Ingress ingress(const ExpertWireLines& view) {
    return {view.control->sequence, view.control->tokens, view.control->first_tokens};
}

__device__ inline void fail(const ExpertWireLines& view, ExpertDecodeRing ring, std::uint32_t layer,
                            ExpertWireError code) {
    // Only the acquire kernels write this side's line, one leader each (observe_response never
    // calls this), and one stream or graph chain serializes them: the line has a single writer. A
    // publish may run beside an acquire, so it never writes the line and reports through its
    // packet. Cancellation is drain control, not a fatal diagnosis. A later fatal cause may replace
    // cancellation on this side; peer records are never written and fatal records stay sticky.
    const auto own    = Error(view.failure->code).load(cuda::memory_order_acquire);
    const auto peer   = Error(view.peer_failure->code).load(cuda::memory_order_acquire);
    const auto benign = [](ExpertWireError value) {
        return value == ExpertWireError::None || value == ExpertWireError::Cancelled;
    };
    if ((own == ExpertWireError::None && peer == ExpertWireError::None) ||
        (code != ExpertWireError::Cancelled && benign(own) && benign(peer))) {
        view.failure->side     = ExpertWireSide::Cuda;
        view.failure->sequence = view.control->sequence;
        view.failure->layer    = layer;
        view.failure->ring     = ring;
        Error(view.failure->code).store(code, cuda::memory_order_release);
    }
}

// The wire addresses of one decode slot, without passing the rest of the ring to the kernel.
struct DecodeSlot : ExpertWireLines {
    ExpertDecodeHeader* request;
    ExpertDecodeHeader* response;
    std::uint32_t capacity;
    ExpertDecodeRing ring;
};

__host__ __device__ inline DecodeSlot decode_slot(const ExpertMailboxView& view,
                                                  std::uint32_t layer) {
    return {{view.control, view.cancellation, view.failure, view.peer_failure},
            view.slots[layer].request,
            view.slots[layer].response,
            view.capacity,
            view.ring};
}

// A decode slot's failure names its ring; a prefill entry's names the primary ring.
__device__ inline void fail(const DecodeSlot& view, std::uint32_t layer, ExpertWireError code) {
    fail(view, view.ring, layer, code);
}

__device__ inline void fail(const ExpertPrefillView& view, std::uint32_t layer,
                            ExpertWireError code) {
    fail(view, ExpertDecodeRing::Primary, layer, code);
}

// Drain flags only: no data they guard is read on their account, so relaxed loads suffice, and
// all three are issued before any is compared (one mapped round trip, not three serialized
// acquires).
__device__ inline bool cancelled(const ExpertWireLines& view, std::uint64_t sequence) {
    const auto cancel = Sequence(view.cancellation->sequence).load(cuda::memory_order_relaxed);
    const auto own    = Error(view.failure->code).load(cuda::memory_order_relaxed);
    const auto peer   = Error(view.peer_failure->code).load(cuda::memory_order_relaxed);
    return (cancel == sequence) | (own != ExpertWireError::None) | (peer != ExpertWireError::None);
}

// Drain flags of the prefill ticket waits: the host's abort of this round or a fatal code on
// either failure line, never benign cancellation. Relaxed loads issued together, as above.
__device__ inline bool aborted(const ExpertWireLines& view, std::uint64_t sequence) {
    const auto host_abort = Sequence(view.cancellation->abort).load(cuda::memory_order_relaxed);
    const auto own        = Error(view.failure->code).load(cuda::memory_order_relaxed);
    const auto peer       = Error(view.peer_failure->code).load(cuda::memory_order_relaxed);
    const bool own_fatal = expert_wire_fatal(own), peer_fatal = expert_wire_fatal(peer);
    return (host_abort == sequence) | own_fatal | peer_fatal;
}

// Leader only, Split48 at or above kExpertMailboxDmaTokens (never Mapped). Before any payload
// store, claims the slot's writer guard for `round`. Store -> system fence ->
// peer load is the two-single-writer exclusion handshake: if HIP has already observed a failed
// import and sealed the slot, CUDA observes that seal before any store; otherwise HIP's seal waits
// for the guard to clear. Writability depends on the seal alone: a cancelled round's packet may be
// written, since nothing licenses it and the seal joins the writer. An unwritable slot is released
// at once and the packet is never published; HIP recorded the cause before it sealed the slot.
__device__ inline bool claim_writer(const DecodeSlot& view, std::uint64_t sequence) {
    Sequence(view.request->copy_guard).store(sequence, cuda::memory_order_seq_cst);
    __threadfence_system();
    const auto seal = Sequence(view.response->copy_guard).load(cuda::memory_order_seq_cst);
    if (seal == sequence) {
        Sequence(view.request->copy_guard).store(0, cuda::memory_order_release);
        return false;
    }
    return true;
}

// Leader only, after every payload writer's system fence and the CTA barrier: publishes request
// `layer` of `round` for the packet of `tokens` columns (the captured graph's) with `count`
// compact columns, as one release store of its publication word. A packet is invalid when the
// round's ingress packet is not `tokens`, the ring's slots are narrower, or count exceeds tokens;
// it is then published Failed, so that HIP's import records Protocol and drains instead of waiting
// out its deadline. N == 0 publishes Skip, which the prequeued helper graph must still consume.
__device__ inline void publish_request(const DecodeSlot& view, std::uint32_t layer,
                                       std::uint32_t tokens, std::uint32_t count, Ingress round) {
    const bool invalid =
        (expert_packet_tokens(view.ring, round.tokens, round.first_tokens) != tokens) |
        (tokens > view.capacity) | (count > tokens);
    const auto word =
        invalid
            ? expert_decode_word(round.sequence, layer, ExpertDecodeStatus::Failed, 0, 0)
            : expert_decode_word(round.sequence, layer,
                                 count == 0 ? ExpertDecodeStatus::Skip : ExpertDecodeStatus::Work,
                                 tokens, count);
    Sequence(view.request->word).store(word, cuda::memory_order_release);
}

// Response states a polling leader distinguishes. Published: a valid Work word of this round for
// the expected count. Drained: a drain flag (cancellation or a failure code) was set in the poll
// that ended the wait, or the word is Failed, whose cause HIP recorded before publishing it.
// Invalid: this round's word describes another packet than `count` columns of the ring's packet.
// Expired: the caller's wait budget passed.
enum class ResponseWait : std::uint32_t { Published, Drained, Invalid, Expired };

// Leader only: polls response `layer` until its word carries this round's sequence, a drain flag
// is set or the caller's expiry predicate fires after a miss. On a match, `accept` can reject
// an observation past a hard deadline; it receives whether this is the first probe. Ingress
// loads and the peeled first poll are issued together; the ring's width is derived only after a
// match. Each poll issues the word and drain-flag loads together, one mapped round trip. A
// drain flag loaded with the matching word still drains, so no payload of a round the host has
// already cancelled is read. The matched word is classified without another load: it carries the
// response's layer, status, columns and count. On Published the system acquire fence makes the
// matching relaxed load the response acquire (PTX fence-based acquire pattern), so the payload
// reads that follow observe the publisher's stores.
template <class Expired, class Accept>
__device__ inline ResponseWait poll_response(const DecodeSlot& view, std::uint32_t layer,
                                             std::uint32_t count, Expired expired, Accept accept) {
    bool first_probe    = true;
    auto* const header  = view.response;
    const Ingress round = ingress(view);
    auto seen           = Sequence(header->word).load(cuda::memory_order_relaxed);
    auto stop           = cancelled(view, round.sequence);
    for (;; seen = Sequence(header->word).load(cuda::memory_order_relaxed),
            stop = cancelled(view, round.sequence)) {
        if (stop) { return ResponseWait::Drained; }
        if (expert_decode_sequence(seen) == round.sequence) {
            if (!accept(first_probe)) { return ResponseWait::Expired; }
            if (expert_decode_failed(seen)) { return ResponseWait::Drained; }
            const std::uint32_t packet =
                expert_packet_tokens(view.ring, round.tokens, round.first_tokens);
            if (count > packet || !expert_decode_packet_valid(seen, layer, packet) ||
                expert_decode_compact(seen) != count) {
                return ResponseWait::Invalid;
            }
            break;
        }
        if (expired()) { return ResponseWait::Expired; }
        first_probe = false;
        __nanosleep(64);
    }
    cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
    return ResponseWait::Published;
}

__device__ inline ResponseWait wait_response(const DecodeSlot& view, std::uint32_t layer,
                                             std::uint32_t count, std::uint64_t wait_ns) {
    const auto start = wait_ns != 0 ? now_ns() : 0;
    return poll_response(
        view, layer, count, [&] { return wait_ns != 0 && now_ns() - start >= wait_ns; },
        [](bool) { return true; });
}

// Leader of the first acquiring CTA only, the layer's single CUDA failure writer. Caller
// broadcasts the result with a CTA barrier before any payload reader runs. A Drained wait records
// Cancelled, a no-op beside an existing record (HIP's cause of a Failed word in particular).
__device__ inline bool record_response(const DecodeSlot& view, std::uint32_t layer,
                                       ResponseWait result) {
    switch (result) {
    case ResponseWait::Published:
        return true;
    case ResponseWait::Drained:
        fail(view, layer, ExpertWireError::Cancelled);
        return false;
    case ResponseWait::Invalid:
        fail(view, layer, ExpertWireError::Protocol);
        return false;
    case ResponseWait::Expired:
        fail(view, layer, ExpertWireError::Deadline);
        return false;
    }
    return false;
}

// Leader of every other acquiring CTA: the same wait and checks, but no deadline and no failure
// record. The first CTA is active whenever another is (count >= 1), and every way its leader
// stops early (protocol, cancellation, deadline) leaves a cancellation or failure code that
// cancelled() observes, so this wait ends within that leader's deadline. Caller broadcasts the
// result with a CTA barrier before any payload reader runs.
__device__ inline bool observe_response(const DecodeSlot& view, std::uint32_t layer,
                                        std::uint32_t count) {
    return wait_response(view, layer, count, 0) == ResponseWait::Published;
}

// One thread. Release-publishes prefill request `shape.request` after its payload DMA completed
// in stream order. In a round that already stopped the packet is Failed; the import then finds the
// same drain flag, which was visible before the ticket, and records the cancellation.
__device__ inline void publish_prefill_request(ExpertPrefillView view, std::uint32_t entry,
                                               std::uint32_t layer, std::uint32_t tokens,
                                               std::uint64_t ticket) {
    __threadfence_system();
    auto* header           = view.slots[entry].request;
    header->version        = kExpertWireVersion;
    header->layer          = layer;
    header->tokens         = tokens;
    header->compact_tokens = tokens;
    const bool stop        = cancelled(view, view.control->sequence);
    header->status         = stop ? ExpertWireStatus::Failed : ExpertWireStatus::Work;
    Sequence(header->sequence).store(ticket, cuda::memory_order_release);
}

// One thread. Each queued acquire has a queued HIP export. Benign cancellation cannot release
// the slot: the following result DMA and the request reuse must wait for HIP to finish its
// payload accesses, so the wait ends only on its ticket, its own kExpertPrefillWaitNs deadline
// (which poisons the round), or an aborted() round. A poisoned round is never recovered, and its
// backing is freed only after both runtimes join, so an aborted wait may let the remaining
// queued copies race on payload bytes nothing licenses. Without that exit, a helper that stopped
// answering would cost one full deadline per queued request instead of one per round. The
// relaxed polls become the ticket's acquire through the system fence after the match.
__device__ inline bool acquire_prefill_response(ExpertPrefillView view, std::uint32_t entry,
                                                std::uint32_t layer, std::uint32_t tokens,
                                                std::uint64_t ticket) {
    const std::uint64_t start    = now_ns();
    const std::uint64_t sequence = view.control->sequence;
    auto* header                 = view.slots[entry].response;
    for (;;) {
        const auto seen = Sequence(header->sequence).load(cuda::memory_order_relaxed);
        const bool stop = aborted(view, sequence);
        if (seen == ticket) { break; }
        if (stop) {
            // A no-op beside a fatal record; after a host abort it names the stopped layer.
            fail(view, layer, ExpertWireError::Cancelled);
            return false;
        }
        if (now_ns() - start >= kExpertPrefillWaitNs) {
            fail(view, layer, ExpertWireError::Deadline);
            return false;
        }
        __nanosleep(256);
    }
    cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
    const auto status  = header->status;
    const bool matches = header->version == kExpertWireVersion && header->layer == layer &&
                         header->tokens == tokens && header->compact_tokens == tokens;
    if (cancelled(view, sequence) || (matches && status == ExpertWireStatus::Cancelled)) {
        fail(view, layer, ExpertWireError::Cancelled);
    } else if (!matches || status != ExpertWireStatus::Work) {
        fail(view, layer, ExpertWireError::Protocol);
    } else {
        return true;
    }
    return false;
}
} // namespace ninfer::expert_wire_cuda
