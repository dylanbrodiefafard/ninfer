#include "targets/mistral5/impl/runtime/expert_residency.h"

#include "core/device.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {
namespace {

constexpr std::int32_t kMoeBlocks    = Geometry::moe_blocks;
constexpr std::int64_t kTotalRecords = std::int64_t{kMoeBlocks} * ExpertResidency::kExperts;

static_assert(ExpertResidency::kRecordBytes % 256 == 0,
              "moe_experts reads records at 256-byte aligned addresses");

} // namespace

ExpertResidency::ExpertResidency(const ExpertRecordFile& file, std::int32_t static_slots)
    : reader_(file.path), records_(file.range), static_slots_(static_slots),
      static_address_(static_cast<std::size_t>(kMoeBlocks)),
      stream_slots_(artifact::Reader::stream_slot_bytes * artifact::Reader::stream_slot_count,
                    artifact::Reader::direct_io_alignment),
      table_staging_(sizeof(std::uint64_t) * kExperts) {
    if (static_slots < 0 || static_slots > kTotalRecords) {
        throw std::invalid_argument("expert residency: static slots " +
                                    std::to_string(static_slots) + " outside [0, " +
                                    std::to_string(kTotalRecords) + "]");
    }
    if (records_.bytes != static_cast<std::uint64_t>(kTotalRecords) * kRecordBytes) {
        throw std::invalid_argument("expert residency: the record range holds " +
                                    std::to_string(records_.bytes) + " bytes, not " +
                                    std::to_string(kTotalRecords) + " records");
    }
    // The least-covered block keeps floor(static / blocks) static experts.
    pool_slots_   = kExperts - static_slots / kMoeBlocks;
    pool_records_ = DeviceBuffer(static_cast<std::size_t>(pool_slots_) * kRecordBytes);
    table_        = DeviceBuffer(sizeof(std::uint64_t) * kExperts);
    for (auto& block : static_address_) { block.fill(0); }
    if (static_slots == 0) { return; }

    static_records_  = DeviceBuffer(static_cast<std::size_t>(static_slots) * kRecordBytes);
    auto* const base = static_cast<std::byte*>(static_records_.p);
    std::vector<RecordRun> runs;
    runs.reserve(static_cast<std::size_t>(static_slots));
    for (std::int32_t slot = 0; slot < static_slots; ++slot) {
        const std::int32_t block  = slot % kMoeBlocks;
        const std::int32_t expert = slot / kMoeBlocks;
        std::byte* const address  = base + static_cast<std::size_t>(slot) * kRecordBytes;
        static_address_.at(static_cast<std::size_t>(block)).at(static_cast<std::size_t>(expert)) =
            reinterpret_cast<std::uintptr_t>(address);
        runs.push_back(RecordRun{
            .first = std::int64_t{block} * kExperts + expert, .count = 1, .destination = address});
    }
    read_runs(runs);
    stats_ = ExpertReadStats{};
}

void ExpertResidency::read_runs(std::span<const RecordRun> runs) {
    std::vector<artifact::StreamRange> ranges;
    ranges.reserve(runs.size());
    for (const RecordRun& run : runs) {
        ranges.push_back(artifact::StreamRange{
            .range =
                artifact::FileRange{.offset = records_.offset +
                                              static_cast<std::uint64_t>(run.first) * kRecordBytes,
                                    .bytes  = static_cast<std::uint64_t>(run.count) * kRecordBytes},
            .unit_bytes = kRecordBytes});
    }
    std::vector<std::span<std::byte>> slots;
    slots.reserve(artifact::Reader::stream_slot_count);
    auto* const slot_base = static_cast<std::byte*>(stream_slots_.data());
    for (std::size_t i = 0; i < artifact::Reader::stream_slot_count; ++i) {
        slots.emplace_back(slot_base + i * artifact::Reader::stream_slot_bytes,
                           artifact::Reader::stream_slot_bytes);
    }
    // Each worker copies its chunk on its own per-thread default stream and waits for that copy
    // before the slot is read again, so no copy depends on another worker's.
    const auto consume = [&](artifact::StreamChunk chunk, std::size_t) {
        const artifact::StreamRange& range = ranges.at(chunk.range);
        const std::uint64_t within         = chunk.payload.absolute_offset - range.range.offset;
        std::byte* const destination       = runs[chunk.range].destination + within;
        CUDA_CHECK(cudaMemcpyAsync(destination, chunk.payload.data.data(),
                                   chunk.payload.data.size(), cudaMemcpyHostToDevice,
                                   cudaStreamPerThread));
        return artifact::Reader::Completion{
            [] { CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread)); }};
    };
    const auto started = std::chrono::steady_clock::now();
    static_cast<void>(reader_.stream(ranges, slots, consume));
    stats_.seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    for (const RecordRun& run : runs) {
        stats_.records += static_cast<std::uint64_t>(run.count);
        stats_.bytes += static_cast<std::uint64_t>(run.count) * kRecordBytes;
    }
}

Tensor ExpertResidency::prepare(std::int32_t moe_block, std::span<const std::int32_t> expert_ids,
                                cudaStream_t stream) {
    if (moe_block < 0 || moe_block >= kMoeBlocks) {
        throw std::invalid_argument("expert residency: MoE block " + std::to_string(moe_block) +
                                    " outside [0, " + std::to_string(kMoeBlocks) + ")");
    }
    std::array<bool, kExperts> routed{};
    for (const std::int32_t id : expert_ids) {
        if (id < 0 || id >= kExperts) {
            throw std::invalid_argument("expert residency: expert id " + std::to_string(id) +
                                        " outside [0, " + std::to_string(kExperts) + ")");
        }
        routed.at(static_cast<std::size_t>(id)) = true;
    }
    const auto& statics = static_address_.at(static_cast<std::size_t>(moe_block));
    auto* const table   = static_cast<std::uint64_t*>(table_staging_.data());
    auto* const pool    = static_cast<std::byte*>(pool_records_.p);
    // Missed experts take pool slots in ascending id, so a run of consecutive ids is one file
    // range copied to consecutive slots.
    std::vector<RecordRun> runs;
    std::int32_t next_slot = 0;
    for (std::int32_t expert = 0; expert < kExperts; ++expert) {
        const auto e = static_cast<std::size_t>(expert);
        if (!routed.at(e)) {
            table[e] = 0;
        } else if (statics.at(e) != 0) {
            table[e] = statics.at(e);
        } else {
            std::byte* const address  = pool + static_cast<std::size_t>(next_slot) * kRecordBytes;
            table[e]                  = reinterpret_cast<std::uintptr_t>(address);
            const std::int64_t record = std::int64_t{moe_block} * kExperts + expert;
            if (!runs.empty() && runs.back().first + runs.back().count == record) {
                ++runs.back().count;
            } else {
                runs.push_back(RecordRun{.first = record, .count = 1, .destination = address});
            }
            ++next_slot;
        }
    }
    // A block holds at least static_slots / blocks static experts, so its misses fit the pool.
    if (next_slot > pool_slots_) {
        throw std::logic_error("expert residency: " + std::to_string(next_slot) +
                               " misses exceed the pool of " + std::to_string(pool_slots_));
    }
    if (!runs.empty()) { read_runs(runs); }
    CUDA_CHECK(cudaMemcpyAsync(table_.p, table, sizeof(std::uint64_t) * kExperts,
                               cudaMemcpyHostToDevice, stream));
    return Tensor(table_.p, DType::I64, {kExperts});
}

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
