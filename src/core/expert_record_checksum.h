#pragma once

// The host side of expert_mailbox_hip_checksum (core/expert_mailbox.h): a helper's bank is checked
// against the bytes the host read.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>

namespace ninfer {

// Position-sensitive modular U64 checksum of a nonempty span of whole U64 words, equal to the HIP
// kernel's; std::invalid_argument otherwise. The span needs no alignment.
[[nodiscard]] inline std::uint64_t expert_record_checksum(std::span<const std::byte> bytes) {
    if (bytes.empty() || bytes.size() % 8 != 0) {
        throw std::invalid_argument("record checksum needs a nonempty U64 span");
    }
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < bytes.size() / 8; ++i) {
        std::uint64_t value = 0;
        std::memcpy(&value, bytes.data() + i * 8, 8);
        value ^= static_cast<std::uint64_t>(i);
        value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
        value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
        sum += value ^ (value >> 31);
    }
    return sum;
}

} // namespace ninfer
