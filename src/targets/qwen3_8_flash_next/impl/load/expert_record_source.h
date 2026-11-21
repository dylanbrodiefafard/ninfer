#pragma once

// The routed-expert records of a qwen3.8-flash-next artifact, read once at startup and delivered
// to whichever destination the Program's placement gives each record
// (docs/maintainer/qwen3.8-flash-next-expert-helper.md, "Streaming load").

#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "ninfer/ops/moe_expert_cache.h"
#include "ninfer/ops/moe_expert_record.h"
#include "ninfer/ops/moe_experts.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <vector>

namespace ninfer::targets::qwen3_8_flash_next {

// One record of the artifact: its layer-major index (layer * 512 + expert) and exact bytes.
struct ExpertRecordView {
    std::int32_t index = 0;
    std::span<const std::byte> bytes;
};

/**
 * Where the artifact keeps its routed-expert records, and the one pass that reads them.
 *
 * The object holds the codec map (layer-major [layers * 512]) and the two record tensors' file
 * ranges, not the records: a record is read from the file when stream() runs, so the caller can
 * choose each record's destination from the finished placement and no host copy of a record that
 * lives elsewhere ever exists. It stores the artifact path and opens its own artifact::Reader
 * for stream(), so it outlives the Reader that built it; the artifact must stay unchanged.
 */
class ExpertRecordSource {
public:
    // One chunk of records: whole records of one codec, ascending by index, valid only during
    // the call.
    using Sink = std::function<void(std::span<const ExpertRecordView>)>;

    // codecs holds layers * 512 entries; the tensors' record counts must equal the codec counts
    // and their ranges lie inside the artifact (checked by stream()).
    ExpertRecordSource(std::filesystem::path artifact, std::vector<ops::MoeExpertCodec> codecs,
                       artifact::FileRange nvfp4_records, artifact::FileRange f3_records);

    [[nodiscard]] std::span<const ops::MoeExpertCodec> codecs() const noexcept { return codecs_; }

    [[nodiscard]] std::int32_t layers() const noexcept {
        return static_cast<std::int32_t>(codecs_.size() / ops::kMoeExperts);
    }

    // Records of each codec, indexed by ops::MoeExpertCodec.
    [[nodiscard]] std::array<std::int32_t, ops::kMoeCacheCodecTags> codec_counts() const noexcept {
        return codec_counts_;
    }

    /**
     * Reads every record once, sequentially with direct I/O through the four caller-owned
     * buffers (Reader::StreamBuffers: 4096-aligned, equal size, at least one record plus 4096
     * bytes), and passes each chunk to sink on a worker thread while the next chunk is read.
     * Chunks may run concurrently with each other, so the sink must be safe to call
     * concurrently; each call must finish every access to the chunk's bytes before it returns,
     * also when it throws, because the buffer is refilled afterwards. A sink exception ends the
     * pass and propagates after the running chunks finish. Chunks arrive in file order within a
     * codec; the NVFP4 tensor precedes the F3 tensor.
     *
     * A non-null progress callback receives phase "experts" with the record bytes delivered so
     * far and the total, from the calling thread. Throws artifact::ArtifactError when a tensor's
     * size differs from its codec count or the file cannot be read.
     */
    void stream(const Sink& sink, const artifact::LoadProgress* progress,
                const artifact::Reader::StreamBuffers& buffers) const;

    // stream() through the production bounce buffers: four pinned 64 MiB buffers.
    void stream(const Sink& sink, const artifact::LoadProgress* progress) const;

private:
    std::filesystem::path artifact_;
    std::vector<ops::MoeExpertCodec> codecs_;
    std::array<std::int32_t, ops::kMoeCacheCodecTags> codec_counts_{};
    std::array<artifact::FileRange, ops::kMoeCacheCodecTags> ranges_{};
};

} // namespace ninfer::targets::qwen3_8_flash_next
