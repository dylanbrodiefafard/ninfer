#pragma once

// The routed-expert records of a Qwen4-family artifact (qwen3.8-flash-next, qwen4-35b-a3b), read
// once at startup and delivered to whichever destination the Program's placement gives each record
// (docs/maintainer/qwen3.8-flash-next-expert-helper.md, "Streaming load").

#include "targets/qwen4/impl/config.h"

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

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

// One record of the artifact: its layer-major index (layer * kMoeExperts + expert) and exact
// bytes.
struct ExpertRecordView {
    std::int32_t index = 0;
    std::span<const std::byte> bytes;
};

/**
 * Where the artifact keeps its routed-expert records, and the one pass that reads them.
 *
 * The object holds the codec map (layer-major [layers * kMoeExperts]) and the two record
 * tensors' file ranges (an empty range for a codec the artifact does not store), not the records:
 * a record is read from the file when stream() runs, so the caller can choose each record's
 * destination from the finished placement and no host copy of a record that lives elsewhere ever
 * exists. It stores the artifact path and opens its own artifact::Reader
 * for stream(), so it outlives the Reader that built it; the artifact must stay unchanged.
 */
class ExpertRecordSource {
public:
    // One chunk of records, whole records of one codec in ascending index order, and the read slot
    // that holds their bytes. The bytes stay valid until the returned completion has run (an
    // empty completion: until the call returns).
    using Sink =
        std::function<artifact::Reader::Completion(std::span<const ExpertRecordView>, std::size_t)>;

    // codecs holds layers * kMoeExperts entries; the tensors' record counts must equal the codec
    // counts and their ranges lie inside the artifact (checked by stream()).
    ExpertRecordSource(std::filesystem::path artifact, std::vector<ops::MoeExpertCodec> codecs,
                       artifact::FileRange nvfp4_records, artifact::FileRange f3_records);

    [[nodiscard]] std::span<const ops::MoeExpertCodec> codecs() const noexcept { return codecs_; }

    [[nodiscard]] std::int32_t layers() const noexcept {
        return static_cast<std::int32_t>(codecs_.size() / kMoeExperts);
    }

    // Records of each codec, indexed by ops::MoeExpertCodec.
    [[nodiscard]] std::array<std::int32_t, ops::kMoeCacheCodecTags> codec_counts() const noexcept {
        return codec_counts_;
    }

    /**
     * Reads every record once with the parallel direct reader (artifact::Reader::stream) through
     * the caller-owned slots (at least one record plus 4096 bytes each) and passes each chunk to
     * sink on the reader worker that read it. Chunks arrive in no particular order and run
     * concurrently, so the sink must be safe to call concurrently. A sink keeps borrowing the
     * slot until its returned completion has run; a throwing sink must first settle every access
     * to the chunk's bytes itself. A sink exception ends the pass and propagates after every
     * running chunk has settled.
     *
     * A non-null progress callback receives phase "experts" with the record bytes delivered so
     * far and the total, from the calling thread. Throws artifact::ArtifactError when a tensor's
     * size differs from its codec count or the file cannot be read.
     */
    void stream(const Sink& sink, const artifact::LoadProgress* progress,
                artifact::Reader::StreamSlots slots) const;

    // stream() through the production slots (artifact::PinnedReadBuffers).
    void stream(const Sink& sink, const artifact::LoadProgress* progress) const;

private:
    std::filesystem::path artifact_;
    std::vector<ops::MoeExpertCodec> codecs_;
    std::array<std::int32_t, ops::kMoeCacheCodecTags> codec_counts_{};
    std::array<artifact::FileRange, ops::kMoeCacheCodecTags> ranges_{};
};

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
