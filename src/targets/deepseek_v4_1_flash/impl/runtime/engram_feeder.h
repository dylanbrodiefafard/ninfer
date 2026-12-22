#pragma once

#include "ninfer/targets/deepseek_v4_1_flash/checkpoint.h"

// The Engram row feeder (plans/deepseek-v4.1-flash.md Section 4.4): the host hash of each column's
// 48 table rows (24 per Engram layer), gathered from the external IQ4_NL tier file through the
// core row store with an optional RAM tier of its highest-ranked rows, staged in pinned host
// memory for the forward's Engram projections.

#include "targets/deepseek_v4_1_flash/impl/config.h"
#include "targets/deepseek_v4_1_flash/impl/engram/hash.h"

#include "core/arena.h"
#include "core/cuda_event.h"
#include "core/paged_row_store.h"
#include "core/tensor.h"
#include "ninfer/ops/engram.h"
#include "ninfer/types.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash {

/**
 * Owns the tier file's row store and the pinned staging of up to `max_tokens` columns.
 *
 * Construction reads the header page (docs/maintainer/deepseek-v4.1-flash-artifact.md Section 7)
 * and requires the documented format, version, codec and geometry, a body that fits the file, and
 * the model's addressing `binding` and checkpoint's source SHA-256. A mismatched table is
 * rejected before CUDA allocation or row reads, with a std::runtime_error naming the file. With
 * ram_capacity_bytes > 0 it then loads the first
 * min(PagedRowStore::resident_slots(ram_capacity_bytes), hot rows) entries of the hot-row section
 * as the resident tier (one sequential read). The hash is borrowed and must outlive the object.
 *
 * Every gather runs as a host callback of one transfer stream, which serializes access to the row
 * store. Each module's H2D copy depends only on the gathers before it, and the compute stream (or,
 * in a prefill, the enqueuing thread) waits separately at each consumer. One owner binds the row
 * IDs: prepare() for a decode or verification round, enqueue_prefill() for a prefill sub-chunk,
 * each once the previous forward has joined or drained. While a sub-chunk's forward runs,
 * read_ahead() may bind and gather the next one's rows into the other of two host slots; the next
 * enqueue_prefill() uploads them, so no round of another kind may come between.
 */
class EngramFeeder {
public:
    EngramFeeder(const std::filesystem::path& tier, const std::string& binding,
                 Checkpoint checkpoint, const EngramHash& hash, std::uint64_t ram_capacity_bytes,
                 std::int32_t max_tokens);

    EngramFeeder(const EngramFeeder&)            = delete;
    EngramFeeder& operator=(const EngramFeeder&) = delete;

    // One lane's columns of a gather: the lane's last tokens (at most three, oldest first) and the
    // tokens the columns append.
    struct Segment {
        std::span<const std::int32_t> history;
        std::span<const std::int32_t> tokens;
    };

    /**
     * Hashes each segment's columns as positions |history| .. |history| + T_s - 1 of the
     * sequence history ++ tokens. The segments are consecutive columns, `tokens` in total,
     * in [1,max_tokens]. No input spans are retained. Propagates hash argument errors.
     */
    void prepare(std::span<const Segment> segments, std::int32_t tokens);

    using Ready = std::array<cudaEvent_t, kEngramLayerIds.size()>;

    // Prefill: hashes and gathers the segment's rows, unless read_ahead() already did, and uploads
    // each module to its U8 [3456, T] view after the work `compute` holds now. Wait for each
    // returned event, on compute or on the host, before consuming that module, and call
    // settle_prefill() once compute has finished the forward. Throws std::logic_error when the rows
    // read ahead are another segment's, and propagates hash argument errors.
    [[nodiscard]] Ready
    enqueue_prefill(const Segment& segment,
                    const std::array<Tensor, kEngramLayerIds.size()>& device_rows,
                    cudaStream_t compute);

    // Hashes the rows of the sub-chunk that the next enqueue_prefill() names and starts their
    // gathers behind the current uploads. The segment's token storage must stay unchanged until
    // that call. One segment at a time; std::logic_error otherwise.
    void read_ahead(const Segment& segment);

    // After compute has joined the current sub-chunk's uploads: propagates its I/O failure, before
    // the caller publishes any state of the forward, and returns the host time of its hashing and
    // gathers.
    [[nodiscard]] std::chrono::nanoseconds settle_prefill() const;

    // Decode and verify: forks from `compute`, gathers both modules and uploads each to its
    // U8 [3456, T] view. Join each returned event on compute before consuming that module.
    // Capture depends only on the fixed addresses and shape, and replay uses prepare()'s IDs.
    [[nodiscard]] Ready enqueue(const std::array<Tensor, kEngramLayerIds.size()>& device_rows,
                                std::int32_t tokens, cudaStream_t compute);

    // After the compute stream joins both uploads, propagates any I/O failure before the decode or
    // verification round can publish its result. On an exceptional path of any forward, drain both
    // streams instead, which also discards rows read ahead.
    void check_failure() const;
    void drain(cudaStream_t compute) noexcept;

    // After a successful decode/verification gather has joined, record its host service time.
    void record_decode_gather() noexcept { decode_gathers_.observe(slots_.front().elapsed); }

    // The host service time of that round's gathers.
    [[nodiscard]] std::chrono::nanoseconds decode_gather_time() const noexcept {
        return slots_.front().elapsed;
    }

    // Read from any thread without joining the feeder or reading its working state.
    [[nodiscard]] EngramStats metrics() const noexcept;

    // Rows the resident tier holds (0 without one).
    [[nodiscard]] std::int64_t resident_rows() const noexcept { return resident_rows_; }

    // The tier file's content identity: its header's format, version, row codec, artifact binding
    // and source table (name, bytes, SHA-256) as canonical JSON, which determine every row's value.
    [[nodiscard]] const std::string& content_identity() const noexcept { return content_identity_; }

private:
    struct OpenedTier;
    EngramFeeder(OpenedTier tier, const EngramHash& hash, std::uint64_t ram_capacity_bytes,
                 std::int32_t max_tokens);

    // One forward's row IDs and staged rows. Between the enqueue of its gathers and the join of
    // its last upload, only the transfer stream's callbacks touch it.
    struct Slot {
        explicit Slot(std::int32_t max_tokens);

        PinnedHostBuffer staging;
        std::vector<std::int64_t> rows;
        std::size_t rows_per_module = 0;
        std::exception_ptr failure;
        std::chrono::nanoseconds elapsed{};
    };

    struct Gather {
        EngramFeeder* feeder;
        Slot* slot;
        std::size_t rows_per_module;
    };

    template <std::size_t Module>
    static void CUDART_CB gather_module(void* payload) noexcept;

    void bind(Slot& slot, std::span<const Segment> segments, std::int32_t tokens);
    void bind_prefill(std::size_t slot, const Segment& segment);
    void enqueue_gather(std::size_t module, Gather& gather);
    // Copies a module's gathered rows and records its ready event, both on the transfer stream.
    void upload(const Gather& gather, std::size_t module, const Tensor& device_rows);

    const EngramHash& hash_;
    std::int32_t max_tokens_;
    std::unique_ptr<PagedRowStore> store_;
    std::int64_t resident_rows_ = 0;
    std::string content_identity_;
    // Captured graphs hold the first slot's addresses, so decode and verification always use it;
    // prefill sub-chunks alternate.
    std::array<Slot, 2> slots_;
    std::size_t prefill_slot_ = 0; // of the current sub-chunk
    // Tokens of the segment whose rows the other slot holds or is gathering.
    std::optional<std::span<const std::int32_t>> ahead_;
    // Fixed payload addresses for graph replay; one per enqueued column count.
    std::vector<Gather> gathers_;
    std::array<Gather, 2> prefill_gathers_{};
    StallHistogram decode_gathers_;
    CudaEvent forked_{cudaEventDisableTiming};
    std::array<CudaEvent, kEngramLayerIds.size()> ready_{CudaEvent(cudaEventDisableTiming),
                                                         CudaEvent(cudaEventDisableTiming)};
    CudaStream transfer_;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
