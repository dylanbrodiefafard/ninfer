#pragma once

#include "ninfer/types.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace ninfer::product {

// Whether a startup option keeps its artifact-dependent default or the caller named it.
enum class StartupSelection : std::uint8_t { ArtifactDefault, Explicit };

// Resolves CLI/server defaults from the immutable artifact directory without reading weights
// or allocating device memory. Also validates the optional helper against artifact identity and
// build capability. Explicit speculation passes through unchanged. Reader/validation errors
// propagate.
[[nodiscard]] SpeculativeOptions
resolve_speculative_startup(const std::filesystem::path& artifact_path, StartupSelection selection,
                            const SpeculativeOptions& requested,
                            const std::optional<std::string>& expert_helper_pci = std::nullopt);

// Resolves the CLI/server KV format default from the artifact identity without reading weights:
// fp8 for mistral5-nano, whose attention state has no other format, nvfp4 otherwise. An explicit
// format passes through unchanged for the target to accept or reject. Reader errors propagate.
[[nodiscard]] KvCacheStorage resolve_kv_cache_startup(const std::filesystem::path& artifact_path,
                                                      StartupSelection selection,
                                                      KvCacheStorage requested);

} // namespace ninfer::product
