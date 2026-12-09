#pragma once

#include "targets/qwen4/impl/config.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS::dflash_metadata {

// The continuation ends in this host-encoded block. Its final word identifies the schema
// (including the units of hazard exposure); the same tag keys DFlash SSD snapshots.
inline constexpr std::size_t kBytes         = 256;
inline constexpr std::size_t kVersionOffset = kBytes - sizeof(std::uint32_t);
inline constexpr std::uint32_t kVersion     = 0x51440002U;

inline void write_version(std::byte* footer) {
    std::memcpy(footer + kVersionOffset, &kVersion, sizeof(kVersion));
}

inline void require_version(const std::byte* footer) {
    std::uint32_t version = 0;
    std::memcpy(&version, footer + kVersionOffset, sizeof(version));
    if (version != kVersion) {
        throw std::invalid_argument(
            "qwen4 continuation has an incompatible DFlash metadata version");
    }
}

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS::dflash_metadata
