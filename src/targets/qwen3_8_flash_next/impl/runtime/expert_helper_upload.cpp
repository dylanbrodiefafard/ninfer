#include "runtime/expert_helper_upload.h"

#include "core/expert_mailbox.h"
#include "runtime/expert_helper_placement.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <numeric>
#include <stdexcept>
#include <string>

namespace ninfer::targets::qwen3_8_flash_next {
ExpertHelperUploader::ExpertHelperUploader(HipBuffer& destination, const HipStream& stream,
                                           std::size_t records)
    : destination_(destination), stream_(stream),
      staging_{HipPinnedBuffer(kHelperUploadStagingBytes),
               HipPinnedBuffer(kHelperUploadStagingBytes)},
      device_checksums_(records * sizeof(std::uint64_t)),
      checksums_(records * sizeof(std::uint64_t)), expected_(records), placements_(records),
      started_(std::chrono::steady_clock::now()) {}

ExpertHelperUploader::~ExpertHelperUploader() {
    // A failed synchronization is not permission to free a still-referenced staging buffer.
    try {
        stream_.synchronize();
    } catch (...) { std::terminate(); }
}

void ExpertHelperUploader::add(std::size_t ordinal, std::span<const std::byte> source,
                               std::size_t destination_offset) {
    const auto bytes = source.size();
    if ((bytes != static_cast<std::size_t>(ops::kMoeF3RecordBytes) &&
         bytes != static_cast<std::size_t>(ops::kMoeNvfp4RecordBytes)) ||
        destination_offset % 256 != 0 || destination_offset > destination_.size() ||
        bytes > destination_.size() - destination_offset || ordinal >= placements_.size()) {
        throw std::invalid_argument("expert helper upload: record geometry/range/ordinal");
    }
    const std::lock_guard lock(mutex_);
    Placement& placement = placements_[ordinal];
    if (placement.added) { throw std::invalid_argument("expert helper upload: repeated record"); }
    const std::size_t lane = added_ % 2;
    // The lane's previous copy must have left the staging buffer.
    if (added_ >= 2) { events_[lane].synchronize(); }
    std::memcpy(staging_[lane].data(), source.data(), bytes);
    expected_[ordinal] = expert_record_checksum(source);
    auto* destination  = static_cast<std::byte*>(destination_.data()) + destination_offset;
    hip_copy_to_device(destination, staging_[lane].data(), bytes, stream_);
    events_[lane].record(stream_);
    expert_mailbox_hip_checksum(destination, bytes,
                                static_cast<std::uint64_t*>(device_checksums_.data()) + ordinal,
                                stream_);
    placement = {destination_offset, bytes, true};
    ++added_;
}

ExpertHelperUploadStats ExpertHelperUploader::finish() {
    const std::lock_guard lock(mutex_);
    if (added_ != placements_.size()) {
        throw std::logic_error("expert helper upload finished with " + std::to_string(added_) +
                               " of " + std::to_string(placements_.size()) + " records");
    }
    std::vector<std::size_t> order(placements_.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::ranges::sort(order, [&](std::size_t a, std::size_t b) {
        return placements_[a].offset < placements_[b].offset;
    });
    ExpertHelperUploadStats stats;
    std::size_t end = 0;
    for (const std::size_t ordinal : order) {
        const Placement& placement = placements_[ordinal];
        if (placement.offset < end) {
            throw std::invalid_argument("expert helper upload: overlapping destinations");
        }
        end = placement.offset + placement.bytes;
        stats.bytes += placement.bytes;
    }
    stats.records = placements_.size();
    if (!placements_.empty()) {
        hip_copy_to_host(checksums_.data(), device_checksums_.data(),
                         placements_.size() * sizeof(std::uint64_t), stream_);
    }
    stream_.synchronize();
    const auto* actual = static_cast<const std::uint64_t*>(checksums_.data());
    for (std::size_t i = 0; i < placements_.size(); ++i) {
        if (actual[i] != expected_[i]) {
            throw HipError("expert helper upload checksum mismatch at record " + std::to_string(i));
        }
    }
    stats.elapsed_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count();
    return stats;
}
} // namespace ninfer::targets::qwen3_8_flash_next
