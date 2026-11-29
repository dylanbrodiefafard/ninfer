#pragma once

#include "ninfer/types.h"

#include <filesystem>
#include <span>
#include <string>

namespace ninfer::product {

enum class SpeculativeSelection { ArtifactDefault, Explicit };

// Resolves CLI/server defaults from the immutable artifact directory without reading weights
// or allocating device memory. Also validates the optional helpers and their role rule against
// artifact identity and build capability. Explicit speculation passes through unchanged.
// Reader/validation errors propagate.
[[nodiscard]] SpeculativeOptions
resolve_speculative_startup(const std::filesystem::path& artifact_path,
                            SpeculativeSelection selection, const SpeculativeOptions& requested,
                            std::span<const std::string> expert_helper_pcis = {},
                            ExpertHelperRoles expert_helper_roles = ExpertHelperRoles::Auto);

} // namespace ninfer::product
