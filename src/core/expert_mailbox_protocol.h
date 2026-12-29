#pragma once

// Wire-only descriptor shared by CUDA and HIP translation units. No runtime headers, handles,
// host resource owners, expert IDs or placement policy enter this boundary.
#include <cstddef>
#include <cstdint>

namespace ninfer {
// Version 6 widens the decode publication word's column and compact-count fields to eight bits.
inline constexpr std::uint32_t kExpertWireVersion = 6;
// Expert layers one mailbox can serve: the publication word's layer field and the slot table of a
// ring view. A mailbox allocates slots for its geometry's layers only.
inline constexpr std::uint32_t kExpertMailboxMaxLayers = 48;
// Packed columns of the widest round: sixteen requests of eight columns.
inline constexpr std::uint32_t kExpertMailboxMaxTokens = 128;
// Split48 uses fixed-width DMA from 48 columns on. Mapped copies only the populated prefix at
// all widths and uses one mapped poller, to avoid full-width transfers on a constrained link.
inline constexpr std::uint32_t kExpertMailboxDmaTokens = 48;
enum class ExpertImportRoute : std::uint8_t { Split48, Mapped };

// Largest activation row of one request column or prefill token of a geometry.
inline constexpr std::size_t kExpertMailboxMaxActivationBytes = 5120;
// Route entries per column a geometry may carry (an I32 expert id and an FP32 weight each).
inline constexpr std::uint32_t kExpertMailboxMaxRoutes = 10;
// Largest response row of a geometry, and largest FP32 scale row of a request column.
inline constexpr std::size_t kExpertMailboxMaxResultBytes = 10240;
inline constexpr std::size_t kExpertMailboxMaxScaleBytes  = 640;
// Bounds of a decode round's waits. The 5090's ordered acquire waits this long from CTA entry
// for a layer's response, so a helper that stopped answering is found within it. KFD can stop a
// healthy helper's queues for several seconds while the kernel moves memory that the card has
// mapped, and the bound must outlast that.
inline constexpr std::uint64_t kExpertResponseWaitNs = 20'000'000'000ULL;
// A helper waits this long for a layer's request. The 5090 publishes none while its forward waits
// for rows from disk. Linux aborts a stuck NVMe command after 30 s and resets the drive after 60 s
// (nvme_timeout with the default io_timeout), so the bound leaves 30 s for the reset and the retry.
inline constexpr std::uint64_t kExpertRequestWaitNs = 90'000'000'000ULL;
// A helper that seals a request slot waits this long for the writer that already claimed it.
inline constexpr std::uint64_t kExpertSealWaitNs = 5'000'000'000ULL;
// The host ends a decode round this long after the request wait of its first layer could expire.
// The margin holds one response wait and one seal wait, so a device records its own cause first.
inline constexpr std::uint64_t kExpertDecodeRoundMarginNs = 30'000'000'000ULL;

// The activation form of one prefill ring request: activation bytes and FP32 scale bytes per
// token (scale bytes 0: no scale plane; both 0: the geometry has no such form).
struct ExpertPrefillForm {
    std::uint32_t activation_bytes;
    std::uint32_t scale_bytes;
};

// The payload dimensions of one mailbox, fixed at construction by the expert family it carries.
// Per decode column a request holds `activation_bytes` of activations, `scale_bytes` of FP32
// activation scales (0: none) and `routes` route entries in two planes (I32 ids, then FP32
// weights); a response holds `result_bytes` of partial sums. The transport moves the activations
// and partials as bytes; their element types (BF16 or 8-bit codes, BF16 or FP32) belong to the
// family. A prefill token's request takes one of the geometry's activation forms (the A8 form
// `prefill_a8` if it has one, and with prefill_a16 `activation_bytes` of BF16 without scales) and
// the same route planes; its response is `result_bytes` too. Passed by value to the transfer
// kernels inside every view.
struct ExpertMailboxGeometry {
    std::uint32_t layers;
    std::uint32_t routes;
    std::uint32_t activation_bytes;
    std::uint32_t scale_bytes;
    std::uint32_t result_bytes;
    ExpertPrefillForm prefill_a8;
    bool prefill_a16;
};

// Bytes per column of one route plane.
[[nodiscard]] constexpr std::size_t expert_route_plane_bytes(const ExpertMailboxGeometry& g) {
    return std::size_t{4} * g.routes;
}

[[nodiscard]] constexpr bool expert_prefill_form_absent(const ExpertPrefillForm& form) {
    return form.activation_bytes == 0 && form.scale_bytes == 0;
}

// The geometries the transfer kernels serve: 1..48 layers, 1..10 routes, activations of whole
// 128-byte units up to 5120 bytes (the scale plane that follows them stays 128-byte aligned), a
// scale plane of whole 16-byte units up to 640 bytes, a response of 3072, 5120 or 10240 bytes (the
// widths the acquire kernel is instantiated for), and at least one prefill form. An A8 form has
// whole 16-byte activation units with scales of 4 to 640 bytes in whole 4-byte units.
[[nodiscard]] constexpr bool expert_mailbox_geometry_valid(const ExpertMailboxGeometry& g) {
    const bool columns = g.layers >= 1 && g.layers <= kExpertMailboxMaxLayers && g.routes >= 1 &&
                         g.routes <= kExpertMailboxMaxRoutes && g.activation_bytes >= 128 &&
                         g.activation_bytes % 128 == 0 &&
                         g.activation_bytes <= kExpertMailboxMaxActivationBytes &&
                         g.scale_bytes % 16 == 0 && g.scale_bytes <= kExpertMailboxMaxScaleBytes &&
                         (g.result_bytes == 3072 || g.result_bytes == 5120 ||
                          g.result_bytes == kExpertMailboxMaxResultBytes);
    const bool a8      = g.prefill_a8.activation_bytes >= 16 &&
                         g.prefill_a8.activation_bytes % 16 == 0 &&
                         g.prefill_a8.activation_bytes <= kExpertMailboxMaxActivationBytes &&
                         g.prefill_a8.scale_bytes >= 4 && g.prefill_a8.scale_bytes % 4 == 0 &&
                         g.prefill_a8.scale_bytes <= kExpertMailboxMaxScaleBytes;
    return columns && (a8 || (g.prefill_a16 && expert_prefill_form_absent(g.prefill_a8)));
}

// Prefill link: one ring of E request/response entries, fixed at construction, shared by every
// layer and sub-chunk of a prefill round. A request is named by its round-local index k; entry
// k % E is reused by request k + E, which the producer publishes only after the response of request
// k was consumed. A schedule that publishes every sub-chunk of a layer before it acquires the first
// response therefore needs one entry per sub-chunk (ExpertMailbox::begin_prefill checks it).
inline constexpr std::uint32_t kExpertPrefillMaxEntries = 4;

// The prefill ring of one mailbox: `entries` entries (1 to kExpertPrefillMaxEntries) of `tokens`
// tokens each. Both are 0 for a mailbox without a prefill ring.
struct ExpertPrefillRing {
    std::uint32_t tokens  = 0;
    std::uint32_t entries = 0;
};

inline constexpr std::uint64_t kExpertPrefillWaitNs  = 30'000'000'000ULL;
inline constexpr std::uint64_t kExpertPrefillRoundNs = 300'000'000'000ULL;
// Request indices of one prefill round fit the low 20 bits of its tickets.
inline constexpr std::uint32_t kExpertPrefillMaxRequests = (1U << 20) - 1;
// Round sequences (decode and prefill share one counter) stay below this bound, the width of the
// decode publication word's sequence field; prefill tickets (round << 20) fit 64 bits with room.
inline constexpr unsigned kExpertDecodeSequenceShift = 24;
inline constexpr std::uint64_t kExpertSequenceLimit  = std::uint64_t{1}
                                                       << (64 - kExpertDecodeSequenceShift);

// The header sequence that publishes request `request` of the round whose control sequence is
// `round`. Distinct across requests and rounds, so a stale ring entry never matches.
#if defined(__CUDACC__) || defined(__HIPCC__)
#    define NINFER_WIRE_HOST_DEVICE __host__ __device__
#else
#    define NINFER_WIRE_HOST_DEVICE
#endif
[[nodiscard]] NINFER_WIRE_HOST_DEVICE constexpr bool
expert_request_dma(ExpertImportRoute route, std::uint32_t tokens) noexcept {
    return route == ExpertImportRoute::Split48 && tokens >= kExpertMailboxDmaTokens;
}

[[nodiscard]] NINFER_WIRE_HOST_DEVICE constexpr std::uint64_t
expert_prefill_ticket(std::uint64_t round, std::uint32_t request) noexcept {
    return (round << 20) | (static_cast<std::uint64_t>(request) + 1);
}

// Status of a prefill ring header. Cancelled is a response status: the acquired ticket carries
// the cancellation cause even if the primary has not observed the host cancellation line.
enum class ExpertWireStatus : std::uint32_t { Work = 1, Failed = 3, Cancelled = 4 };
// Status of a decode packet, the 2-bit status field of its publication word (raw 0 is invalid).
// A request is Failed only when its CUDA writer found the packet invalid, for which the HIP import
// records Protocol; a response is Failed only when its HIP import failed or was cancelled and
// recorded the cause.
enum class ExpertDecodeStatus : std::uint32_t { Work = 1, Skip = 2, Failed = 3 };
// The two decode rings. A decode round of T packed columns either sends each layer's request on
// the primary ring alone (one packet of T columns), or splits its columns into a first packet of
// F columns on the primary ring and a second of T - F columns on the split ring, the same layer's
// slot in each.
enum class ExpertDecodeRing : std::uint32_t { Primary = 0, Split = 1 };
// OtherHelper is host-only: the host aborted this mailbox's round because the round of another
// helper's mailbox, begun with it for the same 5090 round, failed (ExpertMailbox::abort); no
// device writes it.
enum class ExpertWireError : std::uint32_t {
    None,
    Cancelled,
    Deadline,
    Protocol,
    Helper,
    Runtime,
    OtherHelper
};
enum class ExpertWireSide : std::uint32_t { Cuda = 1, Hip = 2, Host = 3 };

// Every error but cancellation poisons the round and the mailbox.
[[nodiscard]] NINFER_WIRE_HOST_DEVICE constexpr bool
expert_wire_fatal(ExpertWireError code) noexcept {
    return code != ExpertWireError::None && code != ExpertWireError::Cancelled;
}

// Each sequence has exactly one writer. Payload/status fields are protected by release/acquire
// of sequence; host never changes them while a round is active. Cancellation has its own line.
// After successful joins the host may clear benign cancellation codes and copy guards, never
// sequence flags or publication words. Each GPU owns its failure record while active; fatal causes
// supersede only cancellation, and are retained across rounds.
// A prefill ring entry's request or response header.
struct alignas(128) ExpertWireHeader {
    std::uint64_t sequence;
    // The request's tokens; `compact_tokens` equals it.
    std::uint32_t version, layer, tokens, compact_tokens;
    ExpertWireStatus status;
};

// A decode slot's request or response header: one publication word, written by one aligned 64-bit
// system-scope release store that publishes the packet (expert_decode_word), so a consumer's
// polling load returns the sequence and every field it checks at once. Correctness depends on
// 8-byte single-copy atomicity of a racing read across both PCIe links (an aligned QW is one TLP);
// the mailbox test's word-atomicity fuzz qualifies it. Never written as part of a vector access.
struct alignas(128) ExpertDecodeHeader {
    std::uint64_t word;
    // Raw DMA exclusion, not a packet flag: only Split48 at or above kExpertMailboxDmaTokens uses
    // it; Mapped has no request DMA at any width. Request: CUDA's writer-active sequence (0 idle).
    // Response: HIP's failed-source seal sequence (0 unsealed). Separate single writers use
    // system sequentially-consistent stores/loads, not unsupported mapped-host atomic RMW.
    std::uint64_t copy_guard;
};

// Decode publication word: bits 63..24 the round sequence (< kExpertSequenceLimit), 23..18 the
// layer, 17..16 the ExpertDecodeStatus, 15..8 the packet's columns (expert_packet_tokens) and 7..0
// the compact count N <= columns. Every field is masked to its width, so an out-of-range input
// never changes another field. A Failed word carries zero columns and count.
inline constexpr unsigned kExpertDecodeLayerShift       = 18;
inline constexpr unsigned kExpertDecodeStatusShift      = 16;
inline constexpr unsigned kExpertDecodeColumnsShift     = 8;
inline constexpr std::uint64_t kExpertDecodeLayerMask   = 0x3f;
inline constexpr std::uint64_t kExpertDecodeStatusMask  = 0x3;
inline constexpr std::uint64_t kExpertDecodeColumnsMask = 0xff;
inline constexpr std::uint64_t kExpertDecodeCompactMask = 0xff;
static_assert(kExpertMailboxMaxTokens <= kExpertDecodeColumnsMask &&
              kExpertMailboxMaxTokens <= kExpertDecodeCompactMask &&
              kExpertMailboxMaxLayers <= kExpertDecodeLayerMask + 1);

[[nodiscard]] NINFER_WIRE_HOST_DEVICE constexpr std::uint64_t
expert_decode_word(std::uint64_t sequence, std::uint32_t layer, ExpertDecodeStatus status,
                   std::uint32_t columns, std::uint32_t compact) noexcept {
    return (sequence << kExpertDecodeSequenceShift) |
           ((layer & kExpertDecodeLayerMask) << kExpertDecodeLayerShift) |
           ((static_cast<std::uint64_t>(status) & kExpertDecodeStatusMask)
            << kExpertDecodeStatusShift) |
           ((columns & kExpertDecodeColumnsMask) << kExpertDecodeColumnsShift) |
           (compact & kExpertDecodeCompactMask);
}

[[nodiscard]] NINFER_WIRE_HOST_DEVICE constexpr std::uint64_t
expert_decode_sequence(std::uint64_t word) noexcept {
    return word >> kExpertDecodeSequenceShift;
}

[[nodiscard]] NINFER_WIRE_HOST_DEVICE constexpr std::uint32_t
expert_decode_layer(std::uint64_t word) noexcept {
    return static_cast<std::uint32_t>((word >> kExpertDecodeLayerShift) & kExpertDecodeLayerMask);
}

// The raw status field; 0 names no ExpertDecodeStatus.
[[nodiscard]] NINFER_WIRE_HOST_DEVICE constexpr std::uint32_t
expert_decode_status(std::uint64_t word) noexcept {
    return static_cast<std::uint32_t>((word >> kExpertDecodeStatusShift) & kExpertDecodeStatusMask);
}

[[nodiscard]] NINFER_WIRE_HOST_DEVICE constexpr std::uint32_t
expert_decode_columns(std::uint64_t word) noexcept {
    return static_cast<std::uint32_t>((word >> kExpertDecodeColumnsShift) &
                                      kExpertDecodeColumnsMask);
}

[[nodiscard]] NINFER_WIRE_HOST_DEVICE constexpr std::uint32_t
expert_decode_compact(std::uint64_t word) noexcept {
    return static_cast<std::uint32_t>(word & kExpertDecodeCompactMask);
}

// The compact count of a Work or Skip word that describes exactly `layer`'s packet of `columns`
// columns: N <= columns, Skip exactly when N is zero. Anything else, including a Failed word, is
// not a valid packet (a consumer that must tell Failed apart checks expert_decode_failed first).
[[nodiscard]] NINFER_WIRE_HOST_DEVICE constexpr bool
expert_decode_packet_valid(std::uint64_t word, std::uint32_t layer,
                           std::uint32_t columns) noexcept {
    const std::uint32_t compact = expert_decode_compact(word);
    const std::uint32_t status  = expert_decode_status(word);
    const auto expected = static_cast<std::uint32_t>(compact == 0 ? ExpertDecodeStatus::Skip
                                                                  : ExpertDecodeStatus::Work);
    return expert_decode_layer(word) == layer && expert_decode_columns(word) == columns &&
           compact <= columns && status == expected;
}

[[nodiscard]] NINFER_WIRE_HOST_DEVICE constexpr bool
expert_decode_failed(std::uint64_t word) noexcept {
    return expert_decode_status(word) == static_cast<std::uint32_t>(ExpertDecodeStatus::Failed);
}

// The round's ingress line. `tokens` is a decode round's packed columns T (a prefill round's
// ring-entry capacity); `first_tokens` is F, the columns of the primary ring's packet of a round
// split over both rings, or 0 for a round on the primary ring alone.
struct alignas(128) ExpertWireControl {
    std::uint64_t sequence;
    std::uint32_t tokens;
    std::uint32_t first_tokens;
};

// Columns of the packet `ring` carries in a decode round of `tokens` columns whose primary packet
// has `first_tokens` (0: unsplit). Zero means the ring carries no packet in that round, so a
// request or response on it can never match.
[[nodiscard]] NINFER_WIRE_HOST_DEVICE constexpr std::uint32_t
expert_packet_tokens(ExpertDecodeRing ring, std::uint32_t tokens,
                     std::uint32_t first_tokens) noexcept {
    if (first_tokens == 0) { return ring == ExpertDecodeRing::Primary ? tokens : 0; }
    if (first_tokens >= tokens) { return 0; }
    return ring == ExpertDecodeRing::Primary ? first_tokens : tokens - first_tokens;
}

// Host-written drain lines, compared against the round's control sequence. `sequence` is benign
// cancellation: decode waits stop on it, but prefill ticket waits do not, because a queued copy's
// ring slot stays leased until its ticket arrives. `abort` names a round the host has already
// poisoned (round watchdog deadline or failed runtime join); it, like a fatal code on either
// failure line, ends every wait, since a poisoned round's slots are never reused.
struct alignas(128) ExpertWireCancellation {
    std::uint64_t sequence;
    std::uint64_t abort;
};

// The first fatal record of a side. `ring` names the decode ring of the failing slot; prefill-ring
// failures record Primary, which the round's kind tells apart.
struct alignas(128) ExpertWireFailure {
    ExpertWireError code;
    ExpertWireSide side;
    std::uint64_t sequence;
    std::uint32_t layer;
    ExpertDecodeRing ring;
};

static_assert(sizeof(ExpertWireHeader) == 128 && sizeof(ExpertDecodeHeader) == 128);
static_assert(sizeof(ExpertWireControl) == 128);
static_assert(sizeof(ExpertWireCancellation) == 128);
static_assert(sizeof(ExpertWireFailure) == 128);

// Device timestamps of a decode round, rewritten by every round and read by the host only after
// both runtimes joined it. Each field has one writer thread on one side. The CUDA fields are
// %globaltimer nanoseconds and the HIP fields gfx1201 constant wall-clock ticks
// (hipDeviceAttributeWallClockRate). The two clocks are not aligned, so only differences within
// one side are meaningful. Fields of a ring that carried no packet keep an older round's values.
// The CUDA stamps go to caller-owned device memory, which the caller copies to the host with its
// other end-of-round results: a mapped store would make each acquire kernel, which otherwise
// only loads, wait at its end for a posted PCIe write. The HIP stamps go to the mailbox's mapped
// region directly; those kernels already end with mapped stores.
struct ExpertCudaPacketTimes {
    // The end of request publication (zero if a seal prevented the release store), and the
    // response acquire kernel's entry and wait end (both at entry for a packet with no remote
    // route).
    std::uint64_t publish_end, acquire_start, acquire_end;
    // Concurrent receive only: wait from tile zero's poll entry to observation, zero if the
    // first probe found the reply or the packet had no work. It excludes the payload copy.
    std::uint64_t exposed_wait_ns;
};

struct ExpertHipPacketTimes {
    // The import kernel's entry and the end of its wait for the request.
    std::uint64_t import_start, import_acquired;
};

// Indexed [ring][layer].
struct ExpertCudaRoundTimes {
    ExpertCudaPacketTimes cuda[2][kExpertMailboxMaxLayers];
};

struct alignas(128) ExpertHipRoundTimes {
    ExpertHipPacketTimes hip[2][kExpertMailboxMaxLayers];
    // The end of the HIP round graph: after the last layer's response publication.
    std::uint64_t round_end;
};

// Runtime-neutral aliases: these addresses are valid only on the named runtime. For a ring of
// capacity C and geometry g, the request planes are the activations [C, g.activation_bytes]
// with, when g.scale_bytes != 0, the FP32 scales [C, g.scale_bytes] directly after them
// (expert_slot_scales), the I32 ids [C, g.routes] and the FP32 weights [C, g.routes]; the response
// payload `partial` is [C, g.result_bytes] bytes. All bases are 128-byte aligned.
struct ExpertMailboxSlot {
    ExpertDecodeHeader* request;
    ExpertDecodeHeader* response;
    void* activations;
    void* ids;
    void* weights;
    void* partial;
    // CPU aliases serve host-enqueued request DMA for Split48 at or above kExpertMailboxDmaTokens,
    // never Mapped or kernel dereference.
    void* host_activations = nullptr;
    void* host_ids         = nullptr;
    void* host_weights     = nullptr;
};

// The scale plane of a slot whose activation plane starts at `activations` in a ring of
// `capacity` columns: it follows the activations, whose bytes are a multiple of 128. It is part of
// the slot, so a view need not carry a pointer per slot (the view is a kernel argument).
[[nodiscard]] NINFER_WIRE_HOST_DEVICE inline void*
expert_slot_scales(const ExpertMailboxGeometry& geometry, void* activations,
                   std::uint32_t capacity) noexcept {
    return static_cast<unsigned char*>(activations) +
           std::size_t{capacity} * geometry.activation_bytes;
}

// One prefill ring entry for a ring of capacity n tokens and geometry g. Request planes:
// `activations` holds n rows of the geometry's widest form (A16 BF16, or the A8 form's codes),
// `scales` the A8 form's FP32 scales [n, g.prefill_a8.scale_bytes / 4], `ids` and `weights` the n x
// g.routes helper route entries (I32 expert id or the inactive id -1, FP32 weight); `result`
// receives [n, g.result_bytes] bytes. Every plane is 128-byte aligned. CUDA and HIP aliases
// address the same pinned memory; the host_* CPU aliases are only for DMA enqueue, never kernel
// dereference.
struct ExpertPrefillSlot {
    ExpertWireHeader* request;
    ExpertWireHeader* response;
    void* activations;
    void* scales;
    void* ids;
    void* weights;
    void* result;
    void* host_activations = nullptr;
    void* host_scales      = nullptr;
    void* host_ids         = nullptr;
    void* host_weights     = nullptr;
    void* host_result      = nullptr;
};

// The control, cancellation and failure lines both rings share. `failure` is the calling side's
// own record and `peer_failure` the other side's.
struct ExpertWireLines {
    ExpertWireControl* control;
    ExpertWireCancellation* cancellation;
    ExpertWireFailure* failure;
    ExpertWireFailure* peer_failure;
};

// Device-only paired receive state. The verdict arbitrates a tile-zero acquire against a
// nonzero tile expiring. The first helper also counts completed copies to start the second
// helper's ordered allowance; no tile waits for that count to advance.
struct ExpertCudaReceiveState {
    enum class Verdict : std::uint32_t { Pending, Ready, Expired };
    Verdict verdict;
    std::uint32_t completed_tiles;
    std::uint64_t panel_done_ns;
};

// One decode ring: one slot per layer of its geometry (slots past geometry.layers are null), each
// sized for `capacity` packet columns. Both rings share the lines. Passed by value to kernels, so
// it must stay below the 4 KiB kernel argument limit both runtimes share; the prefill ring has its
// own view.
struct ExpertMailboxView : ExpertWireLines {
    ExpertMailboxSlot slots[kExpertMailboxMaxLayers];
    // The round timestamps both rings share; the kernels write the view's ring's entries.
    // cuda_times (CUDA views only) is caller-owned device memory, null for no stamps (the
    // mailbox's own views); hip_times (HIP and host views) is the mailbox's mapped region.
    ExpertCudaRoundTimes* cuda_times;
    // Optional CUDA-only state, one per layer, reset by publish for paired receive.
    ExpertCudaReceiveState* cuda_receive_state;
    ExpertHipRoundTimes* hip_times;
    // HIP-only VRAM words, one per layer of this ring on the Mapped import route.
    std::uint64_t* import_flags;
    // How long a decode import waits for its request.
    std::uint64_t request_wait_ns;
    ExpertMailboxGeometry geometry;
    std::uint32_t capacity;
    ExpertDecodeRing ring;
    ExpertImportRoute import_route;
};

static_assert(sizeof(ExpertMailboxView) <= 4096);

// Prefill ring and its shared lines; request k uses slots[k % ring.entries]. Slots past
// ring.entries are null.
struct ExpertPrefillView : ExpertWireLines {
    ExpertPrefillSlot slots[kExpertPrefillMaxEntries];
    ExpertMailboxGeometry geometry;
    ExpertPrefillRing ring;
};
} // namespace ninfer
