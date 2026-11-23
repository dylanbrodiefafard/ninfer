#pragma once

#include "core/hip_device.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <vector>

namespace ninfer::targets::qwen3_8_flash_next {
struct ExpertHelperUploadStats {
    std::size_t bytes = 0, records = 0;
    // Wall time from the uploader's construction to the end of finish(): the whole record pass
    // the caller ran in between (reading, other destinations and waiting included), not the
    // transfer time of these records alone.
    double elapsed_seconds = 0;
};

/**
 * Streams exact immutable expert records into one helper bank, in any order and from any thread.
 *
 * The uploader expects `records` records. add() takes record number `ordinal` < records, either
 * supported codec's exact span, and its 256-byte-aligned destination offset in the bank; each
 * ordinal arrives exactly once. It copies the span into one of exactly two 16 MiB HIP-pinned
 * staging buffers (an event guards each reuse), queues the H2D copy and a GPU per-record U64
 * checksum on the stream, and returns once the span has been copied, so the caller may reuse it.
 * Calls are serialized internally. finish() joins the stream and requires the independently
 * computed CPU and GPU checksums of every record to agree and the destinations to be disjoint.
 * No host-store HIP registration, second record arena, repacking or codec conversion.
 *
 * Invalid geometry, a repeated ordinal or an unfinished upload throws std::invalid_argument or
 * std::logic_error; API failures and checksum mismatches throw HipError. The destination and the
 * stream must outlive the uploader; its destructor joins every queued transfer, so staging
 * cannot be freed while referenced, including on unwinds.
 */
class ExpertHelperUploader {
public:
    ExpertHelperUploader(HipBuffer& destination, const HipStream& stream, std::size_t records);
    ~ExpertHelperUploader();
    ExpertHelperUploader(const ExpertHelperUploader&)            = delete;
    ExpertHelperUploader& operator=(const ExpertHelperUploader&) = delete;

    void add(std::size_t ordinal, std::span<const std::byte> source,
             std::size_t destination_offset);

    // Device bytes an uploader of `records` records allocates: one U64 checksum per record. Its
    // staging is pinned host memory and takes no device memory.
    [[nodiscard]] static constexpr std::size_t device_bytes(std::size_t records) noexcept {
        return records * sizeof(std::uint64_t);
    }

    // Joins the stream and verifies every record; after all `records` were added.
    [[nodiscard]] ExpertHelperUploadStats finish();

private:
    struct Placement {
        std::size_t offset = 0, bytes = 0;
        bool added = false;
    };

    HipBuffer& destination_;
    const HipStream& stream_;
    std::mutex mutex_;
    std::array<HipPinnedBuffer, 2> staging_;
    std::array<HipEvent, 2> events_;
    HipBuffer device_checksums_;
    HipPinnedBuffer checksums_;
    std::vector<std::uint64_t> expected_;
    std::vector<Placement> placements_;
    std::size_t added_ = 0;
    std::chrono::steady_clock::time_point started_;
};
} // namespace ninfer::targets::qwen3_8_flash_next
