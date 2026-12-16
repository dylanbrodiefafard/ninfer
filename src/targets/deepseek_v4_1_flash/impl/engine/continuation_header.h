#pragma once

#include "targets/deepseek_v4_1_flash/impl/config.h"
#include "targets/deepseek_v4_1_flash/impl/engram/hash.h"

#include "runtime/generation/adaptive_draft.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash {

inline constexpr std::uint32_t kContinuationLayoutVersion = 2;
inline constexpr std::size_t kContinuationHeaderBytes     = 256;

struct ContinuationHeader {
    std::int64_t position;
    std::vector<std::int32_t> history;
    runtime::AdaptiveDraftState draft;
};

namespace continuation_layout {
// Host-byte-order DSCI header. A zero-padded fixed offset keeps the device image aligned.
inline constexpr std::uint32_t kMagic         = 0x49435344U;
inline constexpr std::size_t kHistoryCapacity = kEngramMaxNgram - 1;
inline constexpr std::size_t kHistory         = 20;
inline constexpr std::size_t kLaw             = kHistory + kHistoryCapacity * sizeof(std::int32_t);
inline constexpr std::size_t kFailures        = kLaw + sizeof(std::uint32_t);
inline constexpr std::size_t kExposure        = kFailures + kDsparkBlock * sizeof(float);
static_assert(kExposure + kDsparkBlock * sizeof(float) <= kContinuationHeaderBytes);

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
} // namespace continuation_layout

// Only content evidence can survive a turn boundary. The draft-temperature calibration and
// picker round counters do not. Checkpoint and system images pass an empty draft state.
inline void encode_continuation_header(std::span<std::byte, kContinuationHeaderBytes> out,
                                       std::int64_t position, std::span<const std::int32_t> history,
                                       const runtime::AdaptiveDraftState& draft) {
    using namespace continuation_layout;
    if (history.size() > kHistoryCapacity) {
        throw std::invalid_argument("DeepSeek continuation image history is too long");
    }
    std::ranges::fill(out, std::byte{0});
    put(out, 0, kMagic);
    put(out, 4, kContinuationLayoutVersion);
    put(out, 8, position);
    put(out, 16, static_cast<std::uint32_t>(history.size()));
    for (std::size_t i = 0; i < history.size(); ++i) {
        put(out, kHistory + i * sizeof(std::int32_t), history[i]);
    }
    put(out, kLaw, static_cast<std::uint32_t>(draft.law));
    for (std::size_t hop = 0; hop < kDsparkBlock; ++hop) {
        const auto offset = hop * sizeof(float);
        put(out, kFailures + offset, draft.hazard_failures[hop]);
        put(out, kExposure + offset, draft.hazard_exposure[hop]);
    }
}

// Throws std::invalid_argument for an incompatible or invalid header. The Program validates
// the history against its position and the lane's reservation before installing the image.
[[nodiscard]] inline ContinuationHeader
decode_continuation_header(std::span<const std::byte, kContinuationHeaderBytes> in,
                           std::int64_t expected_position) {
    using namespace continuation_layout;
    if (get<std::uint32_t>(in, 0) != kMagic ||
        get<std::uint32_t>(in, 4) != kContinuationLayoutVersion) {
        throw std::invalid_argument("DeepSeek continuation image has another layout");
    }
    const auto position = get<std::int64_t>(in, 8);
    if (position != expected_position) {
        throw std::invalid_argument("DeepSeek continuation image is at another position");
    }
    const auto count = get<std::uint32_t>(in, 16);
    const auto law   = get<std::uint32_t>(in, kLaw);
    if (count > kHistoryCapacity || law >= runtime::kAdaptiveDraftLaws) {
        throw std::invalid_argument("DeepSeek continuation image has invalid history or draft law");
    }
    ContinuationHeader header{.position = position,
                              .history  = std::vector<std::int32_t>(count),
                              .draft    = {.law = static_cast<runtime::AdaptiveDraftLaw>(law)}};
    for (std::size_t i = 0; i < header.history.size(); ++i) {
        header.history[i] = get<std::int32_t>(in, kHistory + i * sizeof(std::int32_t));
    }
    for (std::size_t hop = 0; hop < kDsparkBlock; ++hop) {
        const auto offset   = hop * sizeof(float);
        const auto failures = get<float>(in, kFailures + offset);
        const auto exposure = get<float>(in, kExposure + offset);
        if (!std::isfinite(exposure) || !(failures >= 0.0F && failures <= exposure)) {
            throw std::invalid_argument("DeepSeek continuation image has invalid draft evidence");
        }
        header.draft.hazard_failures[hop] = failures;
        header.draft.hazard_exposure[hop] = exposure;
    }
    return header;
}

} // namespace ninfer::targets::deepseek_v4_1_flash
