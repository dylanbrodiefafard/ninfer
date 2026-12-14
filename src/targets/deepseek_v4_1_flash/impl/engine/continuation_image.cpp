#include "targets/deepseek_v4_1_flash/impl/engine/continuation_image.h"

#include "runtime/kv_tiers/kv_disk_format.h"

#include <array>
#include <cstring>
#include <stdexcept>

namespace ninfer::targets::deepseek_v4_1_flash {
namespace {

// "DSCI": a DeepSeek continuation image.
constexpr std::uint32_t kMagic             = 0x49435344U;
constexpr std::size_t kHistoryCapacity     = static_cast<std::size_t>(kEngramMaxNgram - 1);
constexpr std::size_t kGrid                = runtime::speculation::kPLessCalibrationGrid;
constexpr std::size_t kMagicOffset         = 0;
constexpr std::size_t kVersionOffset       = 4;
constexpr std::size_t kPositionOffset      = 8;
constexpr std::size_t kHistoryLengthOffset = 16;
constexpr std::size_t kHistoryOffset       = 20;
constexpr std::size_t kTemperatureOffset = kHistoryOffset + kHistoryCapacity * sizeof(std::int32_t);
// The doubles start 8-byte aligned.
constexpr std::size_t kSumsOffset   = (kTemperatureOffset + sizeof(float) + 7) / 8 * 8;
constexpr std::size_t kCountsOffset = kSumsOffset + kGrid * sizeof(double);
static_assert(kCountsOffset + kGrid * sizeof(std::uint64_t) <= kContinuationHeaderBytes);
// The header stores every member of the calibration (the float padded to the doubles' alignment);
// a new member needs a new layout version.
static_assert(sizeof(runtime::speculation::PLessRequestCalibration) ==
              alignof(double) + kGrid * (sizeof(double) + sizeof(std::uint64_t)));

template <class T>
void put(std::span<std::byte> out, std::size_t offset, const T& value) {
    std::memcpy(out.data() + offset, &value, sizeof(T));
}

template <class T>
[[nodiscard]] T get(std::span<const std::byte> in, std::size_t offset) {
    T value{};
    std::memcpy(&value, in.data() + offset, sizeof(T));
    return value;
}

} // namespace

std::size_t continuation_image_bytes(const Program& program) noexcept {
    return kContinuationHeaderBytes + program.lane_image_bytes();
}

void save_continuation_image(const Program& program, Lane lane, SlotImage image,
                             const runtime::speculation::PLessRequestCalibration& calibration,
                             std::span<std::byte> out, cudaStream_t stream) {
    if (out.size() != continuation_image_bytes(program)) {
        throw std::invalid_argument("DeepSeek continuation image has the wrong size");
    }
    const Program::ImageControl control =
        program.save_lane_image(lane, image, out.data() + kContinuationHeaderBytes, stream);
    std::memset(out.data(), 0, kContinuationHeaderBytes);
    put(out, kMagicOffset, kMagic);
    put(out, kVersionOffset, kContinuationLayoutVersion);
    put(out, kPositionOffset, control.position);
    put(out, kHistoryLengthOffset, static_cast<std::uint32_t>(control.history.size()));
    for (std::size_t i = 0; i < control.history.size(); ++i) {
        put(out, kHistoryOffset + i * sizeof(std::int32_t), control.history[i]);
    }
    put(out, kTemperatureOffset, calibration.draft_temperature);
    for (std::size_t g = 0; g < kGrid; ++g) {
        put(out, kSumsOffset + g * sizeof(double), calibration.sums[g]);
        put(out, kCountsOffset + g * sizeof(std::uint64_t), calibration.counts[g]);
    }
}

runtime::speculation::PLessRequestCalibration
load_continuation_image(Program& program, Lane lane, std::span<const std::byte> in,
                        std::int64_t expected_position) {
    if (in.size() != continuation_image_bytes(program) ||
        get<std::uint32_t>(in, kMagicOffset) != kMagic ||
        get<std::uint32_t>(in, kVersionOffset) != kContinuationLayoutVersion) {
        throw std::invalid_argument("DeepSeek continuation image has another layout");
    }
    const auto history = get<std::uint32_t>(in, kHistoryLengthOffset);
    if (history > kHistoryCapacity) {
        throw std::invalid_argument("DeepSeek continuation image history is too long");
    }
    Program::ImageControl control;
    control.position = get<std::int64_t>(in, kPositionOffset);
    if (control.position != expected_position) {
        throw std::invalid_argument("DeepSeek continuation image is at another position");
    }
    control.history.resize(history);
    for (std::size_t i = 0; i < history; ++i) {
        control.history[i] = get<std::int32_t>(in, kHistoryOffset + i * sizeof(std::int32_t));
    }
    runtime::speculation::PLessRequestCalibration calibration;
    calibration.draft_temperature = get<float>(in, kTemperatureOffset);
    for (std::size_t g = 0; g < kGrid; ++g) {
        calibration.sums[g]   = get<double>(in, kSumsOffset + g * sizeof(double));
        calibration.counts[g] = get<std::uint64_t>(in, kCountsOffset + g * sizeof(std::uint64_t));
    }
    program.load_lane_image(lane, in.data() + kContinuationHeaderBytes, control);
    return calibration;
}

std::vector<std::uint8_t> continuation_state_descriptor(const Program& program) {
    return runtime::kv_tiers::TargetStateDescriptor{}
        .str("deepseek-v4.1-flash continuation")
        .u32(kContinuationLayoutVersion)
        .u64(program.lane_image_bytes())
        .u8(program.dspark() ? 1 : 0)
        // Replay truncates decoder context; its held state is not a full-forward prefix.
        .u8(static_cast<std::uint8_t>(program.options().prefill_mode))
        .u32(static_cast<std::uint32_t>(kGrid))
        .str(program.engram_identity())
        .take();
}

} // namespace ninfer::targets::deepseek_v4_1_flash
