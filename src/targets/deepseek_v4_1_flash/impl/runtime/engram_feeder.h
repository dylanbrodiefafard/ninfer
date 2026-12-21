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
 * One owner binds the row IDs with prepare() at a settled round boundary. Prefill gathers
 * synchronously; decode and verification enqueue two gathers on a CUDA host branch, serializing
 * access to the row cache. Each module's H2D copy depends only on its own gather, and the compute
 * stream waits separately at each consumer. A round must join or drain before rebinding.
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

    // Prefill: gathers both modules in one store call, propagating I/O failures, and returns
    // their [2][T][3456] pinned bytes. Do not prepare again until the caller's H2D is finished.
    [[nodiscard]] std::span<const std::uint8_t> gather_now();

    using Ready = std::array<cudaEvent_t, kEngramLayerIds.size()>;
    // Decode and verify: forks from `compute`, gathers both modules and uploads each to its
    // U8 [3456, T] view. Join each returned event on compute before consuming that module.
    // Capture depends only on the fixed addresses and shape, and replay uses prepare()'s IDs.
    [[nodiscard]] Ready enqueue(const std::array<Tensor, kEngramLayerIds.size()>& device_rows,
                                std::int32_t tokens, cudaStream_t compute);

    // After the compute stream joins both uploads, propagates any I/O failure before the round
    // can publish its result. On an exceptional enqueue path, drain both streams instead.
    void check_failure() const;
    void drain(cudaStream_t compute) noexcept;

    // After a successful decode/verification gather has joined, record its host service time.
    void record_decode_gather() noexcept { decode_gathers_.observe(gather_elapsed_); }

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

    struct Gather {
        EngramFeeder* feeder;
        std::size_t rows_per_module;
    };

    template <std::size_t Module>
    static void CUDART_CB gather_module(void* payload) noexcept;

    const EngramHash& hash_;
    std::int32_t max_tokens_;
    std::unique_ptr<PagedRowStore> store_;
    std::int64_t resident_rows_ = 0;
    std::string content_identity_;
    PinnedHostBuffer staging_;
    std::size_t rows_per_module_ = 0;
    std::vector<std::int64_t> rows_;
    // Fixed payload addresses for graph replay; one per enqueued column count.
    std::vector<Gather> gathers_;
    std::exception_ptr failure_;
    // Written by the serial host callbacks and read by the owner after the existing compute join.
    std::chrono::nanoseconds gather_elapsed_{};
    StallHistogram decode_gathers_;
    CudaEvent forked_{cudaEventDisableTiming};
    std::array<CudaEvent, kEngramLayerIds.size()> ready_{CudaEvent(cudaEventDisableTiming),
                                                         CudaEvent(cudaEventDisableTiming)};
    CudaStream transfer_;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
