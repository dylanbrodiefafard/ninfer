#pragma once

#include "core/hip_device.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <vector>

namespace ninfer::runtime::expert_offload {
struct ExpertUploadPart {
    std::size_t offset = 0, bytes = 0;
};

// Verifies that the received parts cover exactly the stocked bytes, in any upload order.
// Throws std::invalid_argument for a gap, overlap or out-of-prefix part.
void verify_stocked_upload(std::span<const ExpertUploadPart> parts, std::size_t stocked_bytes);

struct ExpertHelperUploadStats {
    std::size_t bytes = 0, parts = 0;
    // Wall time from the uploader's construction to the end of finish(): the whole record pass
    // the caller ran in between (reading, other destinations and waiting included), not the
    // transfer time of these parts alone.
    double elapsed_seconds = 0;
};

/**
 * Streams the parts of exact immutable expert records (whole records, or the separately stored
 * planes of one) into one helper bank, in any order and from any thread, by DMA straight from the
 * caller's host bytes. `destination` is the packed, stocked prefix of the device allocation;
 * any reserved tail is outside the span and is neither written nor checksummed.
 *
 * `source` is the host region every record handed to add() lies in (the loader's read slots). The
 * caller registers it with HIP (HipHostRegistration) before constructing the uploader and keeps
 * the registration, and the region, until the uploader is destroyed; several uploaders may share
 * one registration.
 * The uploader expects `parts` parts. add() takes part number `ordinal` < parts, its exact
 * nonempty span (a multiple of 8 bytes) inside `source`, and its destination offset (a multiple of
 * 8) in the bank, which the caller derives from the bank layout; each ordinal arrives exactly
 * once. It computes the part's CPU checksum on the calling thread, then queues the H2D copy from
 * the span and a GPU per-part U64 checksum on the stream. The span stays borrowed until a fence
 * recorded after the add() has completed: fence(key) records event `key` (< fences) after every
 * copy queued so far, and wait_fence(key) blocks until those copies have finished. finish() joins
 * the stream and requires the independently computed CPU and GPU checksums of every record to agree
 * and the parts to cover the entire prefix exactly once. No staging copy, host-store registration,
 * repacking or codec
 * conversion.
 *
 * Invalid geometry, a source outside the region, a repeated ordinal or an unfinished upload throw
 * std::invalid_argument or std::logic_error; API failures and checksum mismatches throw HipError.
 * A failed add() poisons the uploader: every later add() and finish() throws. settle() poisons it
 * and waits until the stream reads no source byte, for a caller that must release a borrowed span
 * on a failure path. The destination and the stream must outlive the uploader. Its destructor
 * joins every queued transfer, so the caller may end the registration and free the source once
 * it returns, including on unwinds; a failed synchronization there or in settle() terminates,
 * since the borrowed memory could otherwise be freed under the DMA.
 */
class ExpertHelperUploader {
public:
    ExpertHelperUploader(std::span<std::byte> destination, const HipStream& stream,
                         std::size_t parts, std::span<std::byte> source, std::size_t fences);
    ~ExpertHelperUploader();
    ExpertHelperUploader(const ExpertHelperUploader&)            = delete;
    ExpertHelperUploader& operator=(const ExpertHelperUploader&) = delete;

    // Returns the CPU checksum (expert_record_checksum) of `source`.
    std::uint64_t add(std::size_t ordinal, std::span<const std::byte> source,
                      std::size_t destination_offset);
    void fence(std::size_t key);
    void wait_fence(std::size_t key) const;
    void settle() noexcept;

    // Device bytes an uploader of `parts` parts allocates: one U64 checksum per part.
    [[nodiscard]] static constexpr std::size_t device_bytes(std::size_t parts) noexcept {
        return parts * sizeof(std::uint64_t);
    }

    // Joins the stream and verifies every part; after all `parts` were added. The statistics
    // count bytes and parts.
    [[nodiscard]] ExpertHelperUploadStats finish();

    // The CPU checksum of every part by ordinal; verified once finish() has returned.
    [[nodiscard]] std::span<const std::uint64_t> checksums() const noexcept { return expected_; }

private:
    std::span<std::byte> destination_;
    const HipStream& stream_;
    std::span<std::byte> source_;
    std::vector<HipEvent> fences_;
    mutable std::mutex mutex_;
    HipBuffer device_checksums_;
    HipPinnedBuffer checksums_;
    std::vector<std::uint64_t> expected_;
    std::vector<ExpertUploadPart> placements_;
    std::size_t added_ = 0;
    bool poisoned_     = false;
    std::chrono::steady_clock::time_point started_;
};
} // namespace ninfer::runtime::expert_offload
