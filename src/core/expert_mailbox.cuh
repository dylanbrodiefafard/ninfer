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
// until both join. A polling or publishing leader reads it once (one mapped round trip) and
// passes the values on. `tokens` is the columns of the packet the view's ring carries this round
// (expert_packet_tokens; 0 when the ring carries none).
struct Ingress {
    std::uint64_t sequence;
    std::uint32_t tokens;
};

__device__ inline Ingress ingress(const ExpertMailboxView& view) {
    const auto sequence = view.control->sequence;
    const auto tokens = view.control->tokens, first = view.control->first_tokens;
    return {sequence, expert_packet_tokens(view.ring, tokens, first)};
}

__device__ inline void fail(const ExpertWireLines& view, ExpertDecodeRing ring, std::uint32_t layer,
                            ExpertWireError code) {
    // One CUDA stream and one failure-writing leader per serialized kernel (observe_response
    // never calls this): the line has a single writer.
    // Cancellation is drain control, not a fatal diagnosis. A later fatal cause may replace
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

// A decode slot's failure names its ring; a prefill entry's names the primary ring.
__device__ inline void fail(const ExpertMailboxView& view, std::uint32_t layer,
                            ExpertWireError code) {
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

// CTA collective before any mapped payload store. The leader reads the ingress line into the
// shared `round`, which the barrier publishes to every thread. Serializes an in-flight CUDA
// writer against the HIP failure seal, so unconditional fixed DMA cannot race a late failed
// publication.
__device__ inline bool begin_request(const ExpertMailboxView& view, std::uint32_t layer,
                                     Ingress& round) {
    __shared__ bool writable;
    if (threadIdx.x == 0) {
        round               = ingress(view);
        const auto sequence = round.sequence;
        // Store→system fence→peer load is the two-single-writer exclusion handshake. If HIP
        // has already observed idle and sealed, CUDA must observe that seal before any store.
        Sequence(view.slots[layer].request->copy_guard).store(sequence, cuda::memory_order_seq_cst);
        __threadfence_system();
        const auto seal =
            Sequence(view.slots[layer].response->copy_guard).load(cuda::memory_order_seq_cst);
        writable = (seal != sequence) & !cancelled(view, sequence);
        if (!writable) {
            Sequence(view.slots[layer].request->copy_guard).store(0, cuda::memory_order_release);
            fail(view, layer, ExpertWireError::Cancelled);
        }
    }
    __syncthreads();
    return writable;
}

// CTA collective, exactly one 256-thread block per slot. Called after every payload writer has
// finished its vector/scalar stores. Every writer fences; the barrier precedes leader release.
// N==0 transmits only a SKIP header, and must still be consumed by the prequeued helper graph.
__device__ inline void publish_request(const ExpertMailboxView& view, std::uint32_t layer,
                                       std::uint32_t count, Ingress round) {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        auto* header           = view.slots[layer].request;
        header->version        = kExpertWireVersion;
        header->layer          = layer;
        header->tokens         = round.tokens;
        header->compact_tokens = count;
        // A ring without a packet this round (tokens 0) cannot publish, nor can a packet wider
        // than the ring's slots.
        const bool invalid =
            (count > round.tokens) | (round.tokens == 0) | (round.tokens > view.capacity);
        if (invalid) { fail(view, layer, ExpertWireError::Protocol); }
        header->status = (invalid || cancelled(view, round.sequence))
                             ? ExpertWireStatus::Failed
                             : (count == 0 ? ExpertWireStatus::Skip : ExpertWireStatus::Work);
        Sequence(header->sequence).store(round.sequence, cuda::memory_order_release);
        Sequence(header->copy_guard).store(0, cuda::memory_order_release);
    }
}

// Leader only, after the sequence matched: the header must describe exactly this layer's Work
// response of the ring's packet for count compact tokens. Reads nothing but the header.
// Every field is loaded before any comparison (non-short-circuit &), so the loads issue together.
__device__ inline bool response_matches(const ExpertWireHeader& header, std::uint32_t layer,
                                        std::uint32_t count, Ingress round) {
    const auto version = header.version, at = header.layer, tokens = header.tokens,
               compact = header.compact_tokens;
    const auto status  = header.status;
    return (version == kExpertWireVersion) & (at == layer) & (tokens == round.tokens) &
           (compact == count) & (status == ExpertWireStatus::Work);
}

// Response states a polling leader distinguishes.
enum class ResponseWait : std::uint32_t { Published, Stopped, Expired };

// Leader only: polls response `layer` until its sequence is this round's, a drain flag is set
// (Stopped) or, when bounded, the layer deadline passes (Expired). Each poll issues the sequence
// and drain-flag loads together, one mapped round trip; the system acquire fence after a match
// makes the matching relaxed load the response acquire (PTX fence-based acquire pattern), so
// header and payload reads that follow observe the publisher's stores.
__device__ inline ResponseWait wait_response(const ExpertMailboxView& view, std::uint32_t layer,
                                             Ingress round, bool bounded) {
    const std::uint64_t start = now_ns();
    auto* header              = view.slots[layer].response;
    for (;;) {
        const auto seen = Sequence(header->sequence).load(cuda::memory_order_relaxed);
        const bool stop = cancelled(view, round.sequence);
        if (seen == round.sequence) { break; }
        if (stop) { return ResponseWait::Stopped; }
        if (bounded && now_ns() - start >= kExpertLayerDeadlineNs) { return ResponseWait::Expired; }
        __nanosleep(64);
    }
    cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
    return ResponseWait::Published;
}

// Leader of the first acquiring CTA only, the layer's single CUDA failure writer. Caller
// broadcasts the result with a CTA barrier before any payload reader runs.
__device__ inline bool acquire_response(const ExpertMailboxView& view, std::uint32_t layer,
                                        std::uint32_t count, Ingress round) {
    if (count > round.tokens) {
        fail(view, layer, ExpertWireError::Protocol);
        return false;
    }
    switch (wait_response(view, layer, round, true)) {
    case ResponseWait::Stopped:
        fail(view, layer, ExpertWireError::Cancelled);
        return false;
    case ResponseWait::Expired:
        fail(view, layer, ExpertWireError::Deadline);
        return false;
    case ResponseWait::Published:
        break;
    }
    // The drain-flag and header loads all issue before either result is tested.
    const bool stop    = cancelled(view, round.sequence);
    const bool matches = response_matches(*view.slots[layer].response, layer, count, round);
    if (stop) {
        fail(view, layer, ExpertWireError::Cancelled);
        return false;
    }
    if (!matches) {
        fail(view, layer, ExpertWireError::Protocol);
        return false;
    }
    return true;
}

// Leader of every other acquiring CTA: the same acquire and checks, but no deadline and no
// failure record. The first CTA is active whenever another is (count >= 1), and every way its
// leader stops early (protocol, cancellation, deadline) leaves a cancellation or failure code
// that cancelled() observes, so this wait ends within that leader's deadline. Caller broadcasts
// the result with a CTA barrier before any payload reader runs.
__device__ inline bool observe_response(const ExpertMailboxView& view, std::uint32_t layer,
                                        std::uint32_t count, Ingress round) {
    if (count > round.tokens ||
        wait_response(view, layer, round, false) != ResponseWait::Published) {
        return false;
    }
    const bool stop    = cancelled(view, round.sequence);
    const bool matches = response_matches(*view.slots[layer].response, layer, count, round);
    return !stop && matches;
}

// One thread. Release-publishes prefill request `shape.request` after its payload DMA completed
// in stream order.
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
    if (stop) { fail(view, layer, ExpertWireError::Cancelled); }
    header->status = stop ? ExpertWireStatus::Failed : ExpertWireStatus::Work;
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
__device__ inline void acquire_prefill_response(ExpertPrefillView view, std::uint32_t entry,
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
            return;
        }
        if (now_ns() - start >= kExpertPrefillWaitNs) {
            fail(view, layer, ExpertWireError::Deadline);
            return;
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
    }
}
} // namespace ninfer::expert_wire_cuda
