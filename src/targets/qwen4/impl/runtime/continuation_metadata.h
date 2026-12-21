#pragma once

#include "targets/qwen4/impl/config.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS::dflash_metadata {

// The continuation ends in this host-encoded block. Its final word identifies the schema; the
// same tag keys DFlash SSD snapshots. A resident-expert leaf carries the adaptive chain
// controller's per-hop acceptance counts (512 bytes, 0x51440004); the helper leaf carries the
// online picker's hazard sums in their units (256 bytes, 0x51440003).
#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
inline constexpr std::size_t kBytes     = 512;
inline constexpr std::uint32_t kVersion = 0x51440004U;
#else
inline constexpr std::size_t kBytes     = 256;
inline constexpr std::uint32_t kVersion = 0x51440003U;
#endif
inline constexpr std::size_t kVersionOffset = kBytes - sizeof(std::uint32_t);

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
