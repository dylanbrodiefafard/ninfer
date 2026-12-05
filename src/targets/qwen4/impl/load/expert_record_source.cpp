#include "targets/qwen4/impl/load/expert_record_source.h"

#include <atomic>
#include <algorithm>
#include <string>
#include <utility>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {
namespace {

constexpr std::size_t tag_of(ops::MoeExpertCodec codec) { return static_cast<std::size_t>(codec); }

std::size_t record_bytes(std::size_t tag) {
    return static_cast<std::size_t>(expert_record_bytes(static_cast<ops::MoeExpertCodec>(tag)));
}

} // namespace

ExpertRecordSource::ExpertRecordSource(std::filesystem::path artifact,
                                       std::vector<ops::MoeExpertCodec> codecs,
                                       artifact::FileRange nvfp4_records,
                                       artifact::FileRange f3_records)
    : artifact_(std::move(artifact)), codecs_(std::move(codecs)),
      ranges_{nvfp4_records, f3_records} {
    for (const ops::MoeExpertCodec codec : codecs_) { ++codec_counts_.at(tag_of(codec)); }
}

void ExpertRecordSource::stream(const Sink& sink, const artifact::LoadProgress* progress) const {
    artifact::PinnedReadBuffers staging;
    stream(sink, progress, staging.slots());
}

void ExpertRecordSource::stream(const Sink& sink, const artifact::LoadProgress* progress,
                                artifact::Reader::StreamSlots slots) const {
    // A record tensor holds the experts of its codec in layer-major order, so a chunk of whole
    // records starting at record r of its tensor maps onto entries r, r + 1, ... of that codec's
    // slice of the codec map.
    std::array<std::vector<std::int32_t>, ops::kMoeCacheCodecTags> experts;
    std::uint64_t total = 0;
    for (std::size_t index = 0; index < codecs_.size(); ++index) {
        experts.at(tag_of(codecs_[index])).push_back(static_cast<std::int32_t>(index));
    }
    // One stream range per nonempty record tensor, in file order; tags[k] is range k's codec.
    std::vector<artifact::StreamRange> ranges;
    std::vector<std::size_t> tags;
    for (std::size_t tag = 0; tag < experts.size(); ++tag) {
        if (experts[tag].size() * record_bytes(tag) != ranges_[tag].bytes) {
            throw artifact::ArtifactError("routed-expert record count differs from the codec map");
        }
        total += ranges_[tag].bytes;
        if (ranges_[tag].bytes != 0) { tags.push_back(tag); }
    }
    std::ranges::sort(
        tags, [&](std::size_t a, std::size_t b) { return ranges_[a].offset < ranges_[b].offset; });
    ranges.reserve(tags.size());
    for (const std::size_t tag : tags) {
        ranges.push_back({.range = ranges_[tag], .unit_bytes = record_bytes(tag)});
    }

    const artifact::Reader reader(artifact_);
    std::atomic<std::uint64_t> delivered{0};
    const auto consume = [&](artifact::StreamChunk chunk,
                             std::size_t slot) -> artifact::Reader::Completion {
        const std::size_t tag              = tags.at(chunk.range);
        const std::size_t bytes_per_record = record_bytes(tag);
        const auto first                   = static_cast<std::size_t>(
            (chunk.payload.absolute_offset - ranges_[tag].offset) / bytes_per_record);
        const std::span<const std::byte> data = chunk.payload.data;
        std::vector<ExpertRecordView> records;
        records.reserve(data.size() / bytes_per_record);
        for (std::size_t j = 0; j * bytes_per_record < data.size(); ++j) {
            records.push_back(
                {experts[tag].at(first + j), data.subspan(j * bytes_per_record, bytes_per_record)});
        }
        artifact::Reader::Completion completion = sink(records, slot);
        delivered.fetch_add(data.size(), std::memory_order_relaxed);
        return completion;
    };
    const auto heartbeat = [&] {
        progress->callback("experts", delivered.load(std::memory_order_relaxed), total);
    };
    if (progress != nullptr && progress->callback) {
        progress->callback("experts", 0, total);
        static_cast<void>(reader.stream(ranges, slots, consume, heartbeat));
    } else {
        static_cast<void>(reader.stream(ranges, slots, consume));
    }
}

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
