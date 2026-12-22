#include "resident_records.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/hip_device.h"
#include "ninfer/ops/iq_clamped_experts.h"
#include "ninfer/ops/iq_expert_record.h"
#include "runtime/expert_offload/expert_helper.h"
#include "runtime/expert_offload/expert_helper_device.h"
#include "runtime/expert_offload/expert_helper_set.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::parity {
namespace {

namespace ds = targets::deepseek_v4_1_flash;
namespace eo = runtime::expert_offload;

constexpr std::size_t kSides = 1 + kMaxExpertHelpers;
constexpr std::array kSideNames{"5090", "hot R9700", "cold R9700"};
static_assert(kSideNames.size() == kSides);

template <class T>
std::vector<T> cuda_values(const Tensor& tensor, std::size_t count) {
    std::vector<T> host(count);
    CUDA_CHECK(cudaMemcpy(host.data(), tensor.data, count * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
}

// The tag of a homogeneous schedule's pair. A layer without records on a card keeps its default
// pair, whose codecs may have no slot; it gets 0, which is no record's tag.
std::int32_t pair_tag(ops::IqExpertCodecPair pair, const ops::IqCodecSlots& slots) {
    const bool known =
        slots.find(pair.gate_up) < ops::kIqPackCodecs && slots.find(pair.down) < ops::kIqPackCodecs;
    return known ? ops::iq_expert_codec_tag(pair, slots) : 0;
}

// The codec tag of each row's record as the 5090's schedule of this layer decodes it: per row in a
// mixed layer; otherwise one pair, with whole MXFP4 records in the rows of the native mask.
std::vector<std::int32_t> primary_tags(const ops::IqExpertTable& table, std::size_t width,
                                       const ops::IqCodecSlots& slots) {
    if (table.row_codecs.data != nullptr) {
        return cuda_values<std::int32_t>(table.row_codecs, width);
    }
    std::vector<std::int32_t> tags(width, pair_tag(table.codecs, slots));
    if (table.native.data != nullptr) {
        constexpr ops::IqExpertCodecPair kNative{ops::IqExpertCodec::Mxfp4,
                                                 ops::IqExpertCodec::Mxfp4};
        const auto mask = cuda_values<std::uint32_t>(table.native, ops::kIqExpertMaskWords);
        for (std::size_t row = 0; row < width; ++row) {
            if (((mask.at(row / 32) >> (row % 32)) & 1U) != 0) {
                tags[row] = ops::iq_expert_codec_tag(kNative, slots);
            }
        }
    }
    return tags;
}

std::vector<std::int32_t> helper_tags(const eo::IqHelperBank::Schedule& schedule, std::size_t width,
                                      const HipStream& stream) {
    std::vector<std::int32_t> tags(width, pair_tag(schedule.codecs, schedule.slots));
    if (schedule.row_codecs != nullptr) {
        hip_copy_to_host(tags.data(), schedule.row_codecs, width * sizeof(tags[0]), stream);
        stream.synchronize();
    }
    return tags;
}

} // namespace

std::array<ResidentRecordCounts, 3> check_resident_records(ds::Program& program,
                                                           const artifact::Reader& reader,
                                                           const ds::ExpertRecordFiles& files) {
    const auto* helpers = program.expert_helpers();
    if (helpers == nullptr) { throw std::invalid_argument("resident records need a helper pair"); }
    const std::array banks{&helpers->hot(), &helpers->helper(eo::ExpertHelperRole::Cold)};
    const auto& plan = program.experts().plan();
    constexpr std::array kOwners{ds::ExpertTier::Device, ds::ExpertTier::Helper,
                                 ds::ExpertTier::ColdHelper};
    const auto slots    = files.codec_slots();
    std::size_t largest = 0;
    for (std::size_t layer = 0; layer < files.active.size(); ++layer) {
        for (const auto& file : files.layer_records(layer)) {
            largest =
                std::max(largest, static_cast<std::size_t>(file.gate_up.bytes + file.down.bytes));
        }
    }
    const PinnedHostBuffer from_primary(largest);
    std::vector<std::byte> expected(largest);
    std::array<ResidentRecordCounts, kSides> checked{};

    banks[0]->bind_device();
    const HipPinnedBuffer from_hot(largest);
    const HipStream hot_stream;
    banks[1]->bind_device();
    const HipPinnedBuffer from_cold(largest);
    const HipStream cold_stream;
    const std::array<void*, kSides> output{from_primary.data(), from_hot.data(), from_cold.data()};
    const std::array streams{&hot_stream, &cold_stream};

    for (std::size_t layer = 0; layer < files.active.size(); ++layer) {
        const auto records = files.layer_records(layer);
        const auto& active = files.active[layer];
        const auto first   = static_cast<std::size_t>(active.active_offset);
        const auto& table  = program.experts().table(static_cast<std::int32_t>(layer));
        const auto address = cuda_values<std::uint64_t>(table.records, records.size());

        struct Tags {
            std::vector<std::int32_t> decode, prefill;
        };

        std::array<Tags, kSides> tags;
        tags[0].decode = primary_tags(table, records.size(), slots);
        for (std::size_t bank = 0; bank < banks.size(); ++bank) {
            banks[bank]->bind_device();
            const auto& view = banks[bank]->iq_decode_bank(static_cast<std::uint32_t>(layer));
            if (static_cast<std::size_t>(view.width) != records.size()) {
                throw std::runtime_error("resident records: wrong helper layer width");
            }
            tags[bank + 1] = {helper_tags(view.decode, records.size(), *streams[bank]),
                              helper_tags(view.prefill, records.size(), *streams[bank])};
        }
        for (std::size_t row = 0; row < records.size(); ++row) {
            const auto& file = records[row];
            const auto gate  = static_cast<std::size_t>(file.gate_up.bytes);
            const auto bytes = gate + static_cast<std::size_t>(file.down.bytes);
            const auto tag   = ops::iq_expert_codec_tag(file.codecs, slots);
            const auto want  = std::span(expected).first(bytes);
            static_cast<void>(reader.read_bytes(file.gate_up.offset, want.first(gate)));
            static_cast<void>(reader.read_bytes(file.down.offset, want.subspan(gate)));
            const auto fail = [&](std::size_t side, const char* what) {
                throw std::runtime_error("resident record on the " + std::string(kSideNames[side]) +
                                         ", layer " + std::to_string(layer) + " source " +
                                         std::to_string(active.records[row].source_id) + ": " +
                                         what);
            };
            const auto owner = plan.tiers.at(first + row);
            if ((address[row] != 0) != (owner == kOwners[0])) {
                fail(0, "the address table disagrees with the placement");
            }
            for (std::size_t side = 0; side < kSides; ++side) {
                const bool durable = owner == kOwners[side];
                const bool mirror  = side != 0 && !plan.mirrors[side - 1].empty() &&
                                     plan.mirrors[side - 1].at(first + row);
                if (!durable && !mirror) { continue; }
                const std::span resident(static_cast<std::byte*>(output[side]), bytes);
                if (side == 0) {
                    // NOLINTNEXTLINE(performance-no-int-to-ptr): the table holds device addresses.
                    CUDA_CHECK(cudaMemcpy(resident.data(), reinterpret_cast<void*>(address[row]),
                                          bytes, cudaMemcpyDeviceToHost));
                } else {
                    banks[side - 1]->read_iq_record(first + row, resident);
                }
                if (!std::ranges::equal(resident, want)) { fail(side, "wrong bytes"); }
                if (tags[side].decode.at(row) != tag) { fail(side, "wrong codec tag"); }
                // Prefill reads durable records only, and the 5090 uses one table for both.
                if (side != 0 && durable && tags[side].prefill.at(row) != tag) {
                    fail(side, "wrong prefill codec tag");
                }
                ++checked[side].records;
                checked[side].bytes += bytes;
            }
        }
    }
    return checked;
}

} // namespace ninfer::parity
