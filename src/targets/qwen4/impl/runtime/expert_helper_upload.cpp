#include "targets/qwen4/impl/runtime/expert_helper_upload.h"

#include "core/expert_mailbox.h"
#include "core/expert_record_checksum.h"
#include "ninfer/ops/moe_expert_record.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <numeric>
#include <stdexcept>
#include <string>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {
ExpertHelperUploader::ExpertHelperUploader(HipBuffer& destination, const HipStream& stream,
                                           std::size_t records, std::span<std::byte> source,
                                           std::size_t fences)
    : destination_(destination), stream_(stream), source_(source),
      registration_(source.data(), source.size()), fences_(fences),
      device_checksums_(device_bytes(records)), checksums_(records * sizeof(std::uint64_t)),
      expected_(records), placements_(records), started_(std::chrono::steady_clock::now()) {}

ExpertHelperUploader::~ExpertHelperUploader() {
    // A failed synchronization is not permission to unregister a source the DMA still reads.
    try {
        stream_.synchronize();
    } catch (...) { std::terminate(); }
}

std::uint64_t ExpertHelperUploader::add(std::size_t ordinal, std::span<const std::byte> source,
                                        std::size_t destination_offset) {
    const auto bytes = source.size();
    const auto first = reinterpret_cast<std::uintptr_t>(source_.data());
    const auto begin = reinterpret_cast<std::uintptr_t>(source.data());
    if ((bytes !=
             static_cast<std::size_t>(ops::moe_expert_record_bytes(ops::MoeExpertCodec::F3G32)) &&
         bytes != static_cast<std::size_t>(
                      ops::moe_expert_record_bytes(ops::MoeExpertCodec::Nvfp4G16))) ||
        destination_offset % 256 != 0 || destination_offset > destination_.size() ||
        bytes > destination_.size() - destination_offset || ordinal >= placements_.size() ||
        begin < first || begin - first > source_.size() ||
        bytes > source_.size() - (begin - first)) {
        throw std::invalid_argument("expert helper upload: record geometry/range/ordinal/source");
    }
    // The CPU checksum covers the caller's bytes before the transfer, so a corrupted transfer is
    // caught; it is the dominant host cost of a record and needs no shared state.
    const std::uint64_t checksum = expert_record_checksum(source);
    const std::lock_guard lock(mutex_);
    if (poisoned_) { throw HipError("expert helper upload: an earlier record failed"); }
    Placement& placement = placements_[ordinal];
    if (placement.added) { throw std::invalid_argument("expert helper upload: repeated record"); }
    try {
        expected_[ordinal] = checksum;
        auto* destination  = static_cast<std::byte*>(destination_.data()) + destination_offset;
        hip_copy_to_device(destination, source.data(), bytes, stream_);
        expert_mailbox_hip_checksum(destination, bytes,
                                    static_cast<std::uint64_t*>(device_checksums_.data()) + ordinal,
                                    stream_);
    } catch (...) {
        poisoned_ = true;
        throw;
    }
    placement = {destination_offset, bytes, true};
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
} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
