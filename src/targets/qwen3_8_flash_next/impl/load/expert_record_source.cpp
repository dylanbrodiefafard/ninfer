#include "load/expert_record_source.h"

#include <atomic>
#include <future>
#include <memory>
#include <string>
#include <utility>

namespace ninfer::targets::qwen3_8_flash_next {
namespace {

constexpr std::size_t tag_of(ops::MoeExpertCodec codec) { return static_cast<std::size_t>(codec); }

std::size_t record_bytes(std::size_t tag) {
    return static_cast<std::size_t>(
        ops::moe_expert_record_bytes(static_cast<ops::MoeExpertCodec>(tag)));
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
    stream(sink, progress, staging.views());
}

void ExpertRecordSource::stream(const Sink& sink, const artifact::LoadProgress* progress,
                                const artifact::Reader::StreamBuffers& buffers) const {
    // A record tensor holds the experts of its codec in layer-major order, so each streamed chunk
    // of whole records maps onto consecutive entries of that codec's slice of the codec map.
    std::array<std::vector<std::int32_t>, ops::kMoeCacheCodecTags> experts;
    std::uint64_t total = 0;
    for (std::size_t index = 0; index < codecs_.size(); ++index) {
        experts.at(tag_of(codecs_[index])).push_back(static_cast<std::int32_t>(index));
    }
    for (std::size_t tag = 0; tag < experts.size(); ++tag) {
        if (experts[tag].size() * record_bytes(tag) != ranges_[tag].bytes) {
            throw artifact::ArtifactError("routed-expert record count differs from the codec map");
        }
        total += ranges_[tag].bytes;
    }

    const artifact::Reader reader(artifact_);
    const bool report = progress != nullptr && progress->callback;
    std::atomic<std::uint64_t> delivered{0};
    for (std::size_t tag = 0; tag < experts.size(); ++tag) {
        if (ranges_[tag].bytes == 0) { continue; }
        const std::size_t bytes_per_record = record_bytes(tag);
        const auto consume                 = [&](artifact::PayloadSpan chunk,
                                                 std::size_t) -> artifact::Reader::Completion {
            const auto first = static_cast<std::size_t>(
                (chunk.absolute_offset - ranges_[tag].offset) / bytes_per_record);
            auto work = std::async(std::launch::async, [&, chunk, first] {
                std::vector<ExpertRecordView> records;
                records.reserve(chunk.data.size() / bytes_per_record);
                for (std::size_t j = 0; j * bytes_per_record < chunk.data.size(); ++j) {
                    records.push_back({experts[tag].at(first + j),
                                       chunk.data.subspan(j * bytes_per_record, bytes_per_record)});
                }
                sink(records);
                delivered.fetch_add(chunk.data.size(), std::memory_order_relaxed);
            });
            if (report) {
                progress->callback("experts", delivered.load(std::memory_order_relaxed), total);
            }
            return [work = std::make_shared<std::future<void>>(std::move(work))] { work->get(); };
        };
        static_cast<void>(reader.stream(ranges_[tag], buffers, consume, bytes_per_record));
    }
    if (report) { progress->callback("experts", delivered.load(std::memory_order_relaxed), total); }
}

} // namespace ninfer::targets::qwen3_8_flash_next
