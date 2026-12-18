#include "stocked_copy_replay.h"

#include "ninfer/ops/iq_clamped_experts_helper.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

namespace ninfer::parity {

struct StockedCopyReplay::Row {
    alignas(16) std::array<std::int8_t, ops::kIqExpertHidden> codes;
    alignas(16) std::array<float, ops::kIqActivationGroups> scales;
    std::array<std::int32_t, ops::kIqExpertRoutesPerToken> ids;
    std::array<float, ops::kIqExpertRoutesPerToken> weights;
    std::array<std::uint64_t, ops::kIqExpertsPerLayer> table;
    std::int32_t count = 1;
};

StockedCopyReplay::StockedCopyReplay(std::string_view pci, std::size_t record_bytes)
    : device_(pci), host_(ops::kIqExpertRoutesPerToken * record_bytes),
      records_(ops::kIqExpertRoutesPerToken * record_bytes), input_(sizeof(Row)),
      output_(ops::kIqExpertHidden * sizeof(ExpertDecodeResult)),
      workspace_(std::make_unique<ops::IqClampedExpertsHelperWorkspace>(1)) {}

StockedCopyReplay::~StockedCopyReplay() = default;

bool StockedCopyReplay::matches(const artifact::Reader& reader, ops::IqExpertCodecPair codecs,
                                artifact::FileRange gate_up, artifact::FileRange down,
                                const runtime::expert_offload::JoinedA8Packet& packet,
                                std::size_t row) {
    device_.bind();
    constexpr std::size_t kRoutes = ops::kIqExpertRoutesPerToken;
    constexpr std::size_t kHidden = ops::kIqExpertHidden;
    constexpr std::size_t kGroups = ops::kIqActivationGroups;
    const auto gate_up_bytes =
        static_cast<std::size_t>(gate_up.bytes / ops::kIqCoreExpertsPerLayer);
    const auto down_bytes = static_cast<std::size_t>(down.bytes / ops::kIqCoreExpertsPerLayer);
    const auto bytes      = gate_up_bytes + down_bytes;
    const auto ids        = packet.ids.subspan(row * kRoutes, kRoutes);
    auto* const source    = static_cast<std::byte*>(host_.data());
    auto* const dest      = static_cast<std::byte*>(records_.data());
    Row operands{};
    std::ranges::copy(ids, operands.ids.begin());
    std::ranges::copy(packet.weights.subspan(row * kRoutes, kRoutes), operands.weights.begin());
    std::ranges::copy(packet.codes.subspan(row * kHidden, kHidden), operands.codes.begin());
    std::ranges::copy(packet.scales.subspan(row * kGroups, kGroups), operands.scales.begin());
    std::size_t loaded = 0;
    for (const auto id : ids) {
        if (id == -1) { continue; }
        const auto expert = static_cast<std::size_t>(id);
        if (operands.table[expert] != 0) { continue; }
        const auto record = std::span(source + loaded, bytes);
        static_cast<void>(reader.read_bytes(gate_up.offset + expert * gate_up_bytes,
                                            record.first(gate_up_bytes)));
        static_cast<void>(
            reader.read_bytes(down.offset + expert * down_bytes, record.subspan(gate_up_bytes)));
        operands.table[expert] = reinterpret_cast<std::uintptr_t>(dest + loaded);
        loaded += bytes;
    }
    const auto* const input = static_cast<const std::byte*>(input_.data());
    auto* const output      = static_cast<ExpertDecodeResult*>(output_.data());
    std::array<ExpertDecodeResult, kHidden> partial;
    try {
        hip_copy_to_device(dest, source, loaded, stream_);
        hip_copy_to_device(input_.data(), &operands, sizeof(Row), stream_);
        ops::iq_clamped_experts_helper(
            {.tokens     = reinterpret_cast<const std::int32_t*>(input + offsetof(Row, count)),
             .max_tokens = 1,
             .x          = {reinterpret_cast<const std::int8_t*>(input + offsetof(Row, codes)),
                            reinterpret_cast<const float*>(input + offsetof(Row, scales))},
             .routes     = {reinterpret_cast<const std::int32_t*>(input + offsetof(Row, ids)),
                            reinterpret_cast<const float*>(input + offsetof(Row, weights))},
             .bank = {reinterpret_cast<const std::uint64_t*>(input + offsetof(Row, table)), codecs},
             .y    = output},
            *workspace_, static_cast<hipStream_t>(stream_.get()));
        hip_copy_to_host(partial.data(), output, sizeof(partial), stream_);
    } catch (...) {
        stream_.synchronize();
        throw;
    }
    stream_.synchronize();
    return std::ranges::equal(partial, packet.partial.subspan(row * kHidden, kHidden));
}

} // namespace ninfer::parity
