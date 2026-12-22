#include "stocked_copy_replay.h"

#include "ninfer/ops/iq_clamped_experts_helper.h"
#include "runtime/expert_offload/expert_helper_device.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

namespace ninfer::parity {
namespace {

constexpr std::size_t kRoutes   = ops::kIqExpertRoutesPerToken;
constexpr std::size_t kHidden   = ops::kIqExpertHidden;
constexpr std::size_t kGroups   = ops::kIqActivationGroups;
constexpr auto kLargestIqRecord = static_cast<std::size_t>(
    ops::iq_expert_record_bytes({ops::IqExpertCodec::Iq2Xs, ops::IqExpertCodec::Iq2Xs}));

} // namespace

StockedCopyReplay::StockedCopyReplay(const runtime::expert_offload::ExpertHelper& helper,
                                     std::int32_t capacity, std::size_t records,
                                     ops::IqExpertSchedule schedule)
    : helper_(helper), capacity_(capacity), read_(records), resident_([&] {
          helper.bind_device();
          return kLargestIqRecord;
      }()),
      expected_(kLargestIqRecord), count_(sizeof(std::int32_t)),
      codes_(static_cast<std::size_t>(capacity) * kHidden),
      scales_(static_cast<std::size_t>(capacity) * kGroups * sizeof(float)),
      ids_(static_cast<std::size_t>(capacity) * kRoutes * sizeof(std::int32_t)),
      weights_(static_cast<std::size_t>(capacity) * kRoutes * sizeof(float)),
      output_(static_cast<std::size_t>(capacity) * kHidden * sizeof(ExpertDecodeResult)),
      workspace_(std::make_unique<ops::IqClampedExpertsHelperWorkspace>(capacity, schedule)) {}

StockedCopyReplay::~StockedCopyReplay() = default;

bool StockedCopyReplay::audit(
    const artifact::Reader& reader, std::uint32_t layer, std::size_t active_offset,
    std::span<const targets::deepseek_v4_1_flash::ExpertRecordFile> records,
    const runtime::expert_offload::JoinedA8Packet& packet) {
    helper_.bind_device();
    const auto& bank = helper_.iq_decode_bank(layer);
    const auto rows  = packet.ids.size() / kRoutes;
    if (packet.extent > static_cast<std::uint32_t>(capacity_) || rows == 0 ||
        rows > packet.extent || records.size() != static_cast<std::size_t>(bank.width)) {
        throw std::logic_error("invalid stocked-copy packet geometry");
    }
    bool mixed_rows = false;
    std::optional<std::int32_t> pair;
    for (const auto id : packet.ids) {
        if (id == ops::kIqHelperInactiveExpert) { continue; }
        if (id < 0 || id >= bank.width) {
            throw std::logic_error("invalid stocked-copy expert ID");
        }
        const auto row     = static_cast<std::size_t>(id);
        const auto& record = records[row];
        const auto tag     = ops::iq_expert_codec_tag(record.codecs);
        mixed_rows |= pair && *pair != tag;
        pair             = tag;
        const auto index = active_offset + row;
        if (read_.at(index)) { continue; }
        const auto gate = static_cast<std::size_t>(record.gate_up.bytes);
        const auto down = static_cast<std::size_t>(record.down.bytes);
        if (gate + down > expected_.size()) { throw std::logic_error("non-IQ helper record"); }
        const auto expected = std::span(expected_).first(gate + down);
        static_cast<void>(reader.read_bytes(record.gate_up.offset, expected.first(gate)));
        static_cast<void>(reader.read_bytes(record.down.offset, expected.subspan(gate)));
        const std::span resident(static_cast<std::byte*>(resident_.data()), expected.size());
        helper_.read_iq_record(index, resident);
        if (!std::ranges::equal(resident, expected)) {
            throw std::runtime_error("stocked-copy payload mismatch at active row " +
                                     std::to_string(index));
        }
        read_[index] = true;
    }
    const auto count = static_cast<std::int32_t>(rows);
    std::vector<ExpertDecodeResult> replayed(packet.partial.size());
    try {
        hip_copy_to_device(count_.data(), &count, sizeof(count), stream_);
        hip_copy_to_device(codes_.data(), packet.codes.data(), packet.codes.size_bytes(), stream_);
        hip_copy_to_device(scales_.data(), packet.scales.data(), packet.scales.size_bytes(),
                           stream_);
        hip_copy_to_device(ids_.data(), packet.ids.data(), packet.ids.size_bytes(), stream_);
        hip_copy_to_device(weights_.data(), packet.weights.data(), packet.weights.size_bytes(),
                           stream_);
        const auto& schedule = bank.decode;
        ops::iq_clamped_experts_helper({.tokens = static_cast<const std::int32_t*>(count_.data()),
                                        .max_tokens = static_cast<std::int32_t>(packet.extent),
                                        .x      = {static_cast<const std::int8_t*>(codes_.data()),
                                                   static_cast<const float*>(scales_.data())},
                                        .routes = {static_cast<const std::int32_t*>(ids_.data()),
                                                   static_cast<const float*>(weights_.data())},
                                        .bank   = {.records          = bank.records,
                                                   .codecs           = schedule.codecs,
                                                   .width            = bank.width,
                                                   .row_codecs       = schedule.row_codecs,
                                                   .gate_up_eligible = schedule.gate_up,
                                                   .down_eligible    = schedule.down},
                                        .y      = static_cast<ExpertDecodeResult*>(output_.data())},
                                       *workspace_, static_cast<hipStream_t>(stream_.get()));
        hip_copy_to_host(replayed.data(), output_.data(), packet.partial.size_bytes(), stream_);
    } catch (...) {
        stream_.synchronize();
        throw;
    }
    stream_.synchronize();
    if (!std::ranges::equal(replayed, packet.partial)) {
        throw std::runtime_error("stocked-copy BF16 packet mismatch at layer " +
                                 std::to_string(layer));
    }
    return mixed_rows && bank.decode.row_codecs != nullptr;
}

} // namespace ninfer::parity
