#pragma once

#include <cstdint>
#include <string_view>

namespace ninfer::artifact {
class Reader;
}

namespace ninfer::targets::deepseek_v4_1_flash {

// Both checkpoints use the same execution identity, but differ in text encoding and weights.
enum class Checkpoint : std::uint8_t { V1017, V1214 };

// Identifies a supported release by the exact, unquantized output norm inherited from its
// checkpoint. Reads only that tensor; throws ArtifactError for unrecognized provenance.
[[nodiscard]] Checkpoint artifact_checkpoint(const artifact::Reader& reader);
[[nodiscard]] std::string_view checkpoint_name(Checkpoint checkpoint) noexcept;
[[nodiscard]] std::string_view engram_source_sha256(Checkpoint checkpoint) noexcept;

} // namespace ninfer::targets::deepseek_v4_1_flash
