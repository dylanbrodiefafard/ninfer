#pragma once

#include "ninfer/types.h"

#include <filesystem>
#include <optional>
#include <span>
#include <string>

namespace ninfer::product {

enum class SpeculativeSelection { ArtifactDefault, Explicit };

// Resolves CLI/server defaults from the immutable artifact directory without reading weights
// or allocating device memory. Also validates the optional helpers against artifact identity and
// build capability and, with two, resolves their roles from sysfs
// (targets::validate_expert_helper_option). Explicit speculation passes through unchanged.
// Reader/validation errors propagate.
[[nodiscard]] SpeculativeOptions
resolve_speculative_startup(const std::filesystem::path& artifact_path,
                            SpeculativeSelection selection, const SpeculativeOptions& requested,
                            std::span<const std::string> expert_helper_pcis      = {},
                            std::optional<ExpertHelperRoles> expert_helper_roles = std::nullopt);

} // namespace ninfer::product
