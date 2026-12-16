#include "runtime/expert_offload/expert_helper_upload.h"

#include "core/expert_mailbox.h"
#include "runtime/expert_offload/expert_helper_placement.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <numeric>
#include <stdexcept>
#include <string>

namespace ninfer::runtime::expert_offload {
void verify_stocked_upload(std::span<const ExpertUploadPart> parts, std::size_t stocked_bytes) {
    std::vector<std::size_t> order(parts.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::ranges::sort(
        order, [&](std::size_t a, std::size_t b) { return parts[a].offset < parts[b].offset; });
    std::size_t end = 0;
    for (const std::size_t ordinal : order) {
        const auto& part = parts[ordinal];
        if (part.offset != end || part.bytes == 0 || part.bytes > stocked_bytes - end) {
            throw std::invalid_argument("expert helper upload: gap, overlap or out-of-prefix part");
        }
        end += part.bytes;
    }
    if (end != stocked_bytes) {
        throw std::invalid_argument("expert helper upload does not cover its stocked prefix");
    }
}

ExpertHelperUploader::ExpertHelperUploader(std::span<std::byte> destination,
                                           const HipStream& stream, std::size_t parts,
                                           std::span<std::byte> source, std::size_t fences)
    : destination_(destination), stream_(stream), source_(source), fences_(fences),
      device_checksums_(device_bytes(parts)), checksums_(parts * sizeof(std::uint64_t)),
      expected_(parts), placements_(parts), started_(std::chrono::steady_clock::now()) {}

ExpertHelperUploader::~ExpertHelperUploader() {
    // A failed synchronization is not permission to release a source the DMA still reads.
    try {
        stream_.synchronize();
    } catch (...) { std::terminate(); }
}

std::uint64_t ExpertHelperUploader::add(std::size_t ordinal, std::span<const std::byte> source,
                                        std::size_t destination_offset) {
    const auto bytes = source.size();
    const auto first = reinterpret_cast<std::uintptr_t>(source_.data());
    const auto begin = reinterpret_cast<std::uintptr_t>(source.data());
    if (bytes == 0 || bytes % 8 != 0 || destination_offset % 8 != 0 ||
        destination_offset > destination_.size() ||
        bytes > destination_.size() - destination_offset || ordinal >= placements_.size() ||
        begin < first || begin - first > source_.size() ||
        bytes > source_.size() - (begin - first)) {
        throw std::invalid_argument("expert helper upload: part geometry/range/ordinal/source");
    }
    // The CPU checksum covers the caller's bytes before the transfer, so a corrupted transfer is
    // caught; it is the dominant host cost of a part and needs no shared state.
    const std::uint64_t checksum = expert_record_checksum(source);
    const std::lock_guard lock(mutex_);
    if (poisoned_) { throw HipError("expert helper upload: an earlier record failed"); }
    auto& placement = placements_[ordinal];
    if (placement.bytes != 0) {
        throw std::invalid_argument("expert helper upload: repeated part");
    }
    try {
        expected_[ordinal] = checksum;
        auto* destination  = destination_.data() + destination_offset;
        hip_copy_to_device(destination, source.data(), bytes, stream_);
        expert_mailbox_hip_checksum(destination, bytes,
                                    static_cast<std::uint64_t*>(device_checksums_.data()) + ordinal,
                                    stream_);
    } catch (...) {
        poisoned_ = true;
        throw;
    }
    placement = {destination_offset, bytes};
    ++added_;
    return checksum;
}

void ExpertHelperUploader::fence(std::size_t key) {
    const std::lock_guard lock(mutex_);
    try {
        fences_.at(key).record(stream_);
    } catch (...) {
        poisoned_ = true;
        throw;
    }
}

void ExpertHelperUploader::wait_fence(std::size_t key) const { fences_.at(key).synchronize(); }

void ExpertHelperUploader::settle() noexcept {
    const std::lock_guard lock(mutex_);
    poisoned_ = true;
    try {
        stream_.synchronize();
    } catch (...) { std::terminate(); }
}

ExpertHelperUploadStats ExpertHelperUploader::finish() {
    const std::lock_guard lock(mutex_);
    if (poisoned_) { throw HipError("expert helper upload: an earlier record failed"); }
    if (added_ != placements_.size()) {
        throw std::logic_error("expert helper upload finished with " + std::to_string(added_) +
                               " of " + std::to_string(placements_.size()) + " parts");
    }
    verify_stocked_upload(placements_, destination_.size());
    ExpertHelperUploadStats stats{.bytes = destination_.size(), .parts = placements_.size()};
    if (!placements_.empty()) {
        hip_copy_to_host(checksums_.data(), device_checksums_.data(),
                         placements_.size() * sizeof(std::uint64_t), stream_);
    }
    stream_.synchronize();
    const auto* actual = static_cast<const std::uint64_t*>(checksums_.data());
    for (std::size_t i = 0; i < placements_.size(); ++i) {
        if (actual[i] != expected_[i]) {
            throw HipError("expert helper upload checksum mismatch at part " + std::to_string(i));
        }
    }
    stats.elapsed_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count();
    return stats;
}
} // namespace ninfer::runtime::expert_offload
