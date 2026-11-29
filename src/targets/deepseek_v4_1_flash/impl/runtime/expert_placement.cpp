#include "targets/deepseek_v4_1_flash/impl/runtime/expert_placement.h"

#include "artifact/materializer.h"
#include "artifact/reader.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>

namespace ninfer::targets::deepseek_v4_1_flash {
namespace {

constexpr std::size_t kRecords = static_cast<std::size_t>(kLayers) * kExperts;

std::uint64_t record_bytes(std::int32_t layer) {
    return static_cast<std::uint64_t>(ops::iq_expert_record_bytes(expert_codecs(layer)));
}

} // namespace

ExpertPlacementPlan plan_expert_placement(std::span<const std::uint64_t> counts,
                                          std::uint64_t device_budget_bytes) {
    if (counts.size() != kRecords) {
        throw std::invalid_argument("expert placement: counts must be [40 * 192]");
    }
    std::vector<std::size_t> order(kRecords);
    std::iota(order.begin(), order.end(), std::size_t{0});
    // count_a / bytes_a > count_b / bytes_b, compared exactly as count_a * bytes_b against
    // count_b * bytes_a in 128 bits (counts below 2^64, record bytes below 2^24).
    std::ranges::stable_sort(order, [&](std::size_t a, std::size_t b) {
        const auto la = static_cast<std::int32_t>(a / kExperts);
        const auto lb = static_cast<std::int32_t>(b / kExperts);
        return static_cast<unsigned __int128>(counts[a]) * record_bytes(lb) >
               static_cast<unsigned __int128>(counts[b]) * record_bytes(la);
    });
    ExpertPlacementPlan plan;
    plan.device.assign(kRecords, false);
    for (const std::size_t record : order) {
        const auto layer          = static_cast<std::int32_t>(record / kExperts);
        const std::uint64_t bytes = record_bytes(layer);
        if (plan.device_bytes + bytes <= device_budget_bytes) {
            plan.device[record] = true;
            plan.device_bytes += bytes;
            ++plan.device_records.at(static_cast<std::size_t>(layer));
        } else {
            plan.host_bytes += bytes;
        }
    }
    return plan;
}

ExpertPlacement::ExpertPlacement(const ExpertRecordFiles& files, const ExpertPlacementPlan& plan,
                                 DeviceContext& device)
    : plan_(plan) {
    if (plan_.device.size() != kRecords) {
        throw std::invalid_argument("expert placement: the plan must cover [40 * 192] records");
    }
    if (plan_.device_bytes != 0) {
        device_records_ = DeviceBuffer(static_cast<std::size_t>(plan_.device_bytes));
    }
    if (plan_.host_bytes != 0) {
        host_records_ = std::make_unique<PinnedHostBuffer>(
            static_cast<std::size_t>(plan_.host_bytes), ops::kIqRecordAlignment);
    }
    // Records pack in layer-major order on each side; every record size is a multiple of the
    // record alignment, so every record address stays aligned.
    std::vector<std::byte*> address(kRecords);
    std::uint64_t device_offset = 0;
    std::uint64_t host_offset   = 0;
    for (std::size_t record = 0; record < kRecords; ++record) {
        const std::uint64_t bytes = record_bytes(static_cast<std::int32_t>(record / kExperts));
        static_assert(ops::kIqRecordAlignment == 256);
        if (bytes % ops::kIqRecordAlignment != 0) {
            throw std::logic_error("expert placement: record size breaks the record alignment");
        }
        if (plan_.device[record]) {
            address[record] = static_cast<std::byte*>(device_records_.p) + device_offset;
            device_offset += bytes;
        } else {
            address[record] = static_cast<std::byte*>(host_records_->data()) + host_offset;
            host_offset += bytes;
        }
    }
    if (device_offset != plan_.device_bytes || host_offset != plan_.host_bytes) {
        throw std::invalid_argument("expert placement: plan byte totals differ from its records");
    }

    // One stream range per record tensor (gate|up and down of each layer), in plane units; plane
    // j of a tensor is expert j's gate|up or down plane.
    std::vector<artifact::StreamRange> ranges;
    ranges.reserve(2 * kLayers);
    for (const ExpertLayerFiles& layer : files.layers) {
        ranges.push_back({layer.gate_up, static_cast<std::size_t>(
                                             ops::iq_gate_up_plane_bytes(layer.codecs.gate_up))});
        ranges.push_back(
            {layer.down, static_cast<std::size_t>(ops::iq_down_plane_bytes(layer.codecs.down))});
    }
    const artifact::Reader reader(files.artifact);
    artifact::PinnedReadBuffers staging;
    cudaStream_t stream = device.load_stream;
    const auto consume  = [&](artifact::StreamChunk chunk,
                              std::size_t slot) -> artifact::Reader::Completion {
        const auto layer                = static_cast<std::int32_t>(chunk.range / 2);
        const bool down                 = chunk.range % 2 == 1;
        const ExpertLayerFiles& file    = files.layers.at(static_cast<std::size_t>(layer));
        const artifact::FileRange range = down ? file.down : file.gate_up;
        const std::size_t plane_bytes   = ranges.at(chunk.range).unit_bytes;
        const std::size_t down_offset =
            static_cast<std::size_t>(ops::iq_gate_up_plane_bytes(file.codecs.gate_up));
        const std::span<const std::byte> data = chunk.payload.data;
        const auto first =
            static_cast<std::size_t>((chunk.payload.absolute_offset - range.offset) / plane_bytes);
        bool copied_to_device = false;
        try {
            for (std::size_t j = 0; j * plane_bytes < data.size(); ++j) {
                const std::size_t record = static_cast<std::size_t>(layer) * kExperts + first + j;
                std::byte* destination   = address.at(record) + (down ? down_offset : 0);
                const std::byte* source  = data.data() + j * plane_bytes;
                if (plan_.device[record]) {
                    CUDA_CHECK(cudaMemcpyAsync(destination, source, plane_bytes,
                                               cudaMemcpyHostToDevice, stream));
                    copied_to_device = true;
                } else {
                    std::memcpy(destination, source, plane_bytes);
                }
            }
        } catch (...) {
            // The copies already enqueued from this slot must finish before the slot is reused;
            // the original failure is the one reported.
            static_cast<void>(cudaStreamSynchronize(stream));
            throw;
        }
        return copied_to_device ? staging.release_after_copies(slot, stream)
                                : artifact::Reader::Completion{};
    };
    static_cast<void>(reader.stream(ranges, staging.slots(), consume));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<std::int64_t> words(kRecords);
    for (std::size_t record = 0; record < kRecords; ++record) {
        words[record] =
            static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(address[record]));
    }
    addresses_ = DeviceBuffer(kRecords * sizeof(std::int64_t));
    addresses_.copy_from_host(words.data(), kRecords * sizeof(std::int64_t));
    for (std::int32_t layer = 0; layer < kLayers; ++layer) {
        tables_.at(static_cast<std::size_t>(layer)) = ops::IqExpertTable{
            .records = Tensor(static_cast<std::int64_t*>(addresses_.p) +
                                  static_cast<std::ptrdiff_t>(layer) * kExperts,
                              DType::I64, {kExperts}),
            .codecs  = expert_codecs(layer),
        };
    }
}

} // namespace ninfer::targets::deepseek_v4_1_flash
