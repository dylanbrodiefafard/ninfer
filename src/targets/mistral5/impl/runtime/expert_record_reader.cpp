#include "targets/mistral5/impl/runtime/expert_record_reader.h"

#include "core/arena.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <vector>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

void read_expert_records(artifact::Reader& reader, const artifact::FileRange& file,
                         std::size_t record_bytes, std::span<const std::int64_t> records,
                         std::span<std::byte* const> destinations) {
    std::vector<artifact::StreamRange> ranges;
    ranges.reserve(records.size());
    for (const std::int64_t record : records) {
        ranges.push_back(artifact::StreamRange{
            .range =
                artifact::FileRange{.offset = file.offset +
                                              static_cast<std::uint64_t>(record) * record_bytes,
                                    .bytes  = record_bytes},
            .unit_bytes = record_bytes});
    }
    PinnedHostBuffer slot_storage(artifact::Reader::stream_slot_bytes *
                                      artifact::Reader::stream_slot_count,
                                  artifact::Reader::direct_io_alignment);
    std::vector<std::span<std::byte>> slots;
    slots.reserve(artifact::Reader::stream_slot_count);
    auto* const base = static_cast<std::byte*>(slot_storage.data());
    for (std::size_t i = 0; i < artifact::Reader::stream_slot_count; ++i) {
        slots.emplace_back(base + i * artifact::Reader::stream_slot_bytes,
                           artifact::Reader::stream_slot_bytes);
    }
    // A chunk holds whole records and each range is one record, so a chunk is one record. Each
    // worker copies on its own per-thread default stream (cudaMemcpyDefault: the destination is
    // device or pinned host memory) and waits for the copy before its slot is read again.
    const auto consume = [&](artifact::StreamChunk chunk, std::size_t) {
        CUDA_CHECK(cudaMemcpyAsync(destinations[chunk.range], chunk.payload.data.data(),
                                   chunk.payload.data.size(), cudaMemcpyDefault,
                                   cudaStreamPerThread));
        return artifact::Reader::Completion{
            [] { CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread)); }};
    };
    static_cast<void>(reader.stream(ranges, slots, consume));
}

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
