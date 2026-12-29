#pragma once

#include "ninfer/types.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>

namespace ninfer::product {

// Whether a startup option keeps its artifact-dependent default or the caller named it.
enum class StartupSelection : std::uint8_t { ArtifactDefault, Explicit };

// Resolves CLI/server defaults from the immutable artifact directory without reading weights
// or allocating device memory. Also validates the requested helpers against artifact identity and
// build capability. Explicit speculation passes through unchanged. Reader/validation errors
// propagate.
[[nodiscard]] SpeculativeOptions
resolve_speculative_startup(const std::filesystem::path& artifact_path, StartupSelection selection,
                            const SpeculativeOptions& requested,
                            std::span<const std::string> expert_helper_pci = {});

// Resolves the CLI/server KV format default from the artifact identity without reading weights:
// fp8 for mistral5-nano, whose attention state has no other format, nvfp4 otherwise. An explicit
// format passes through unchanged for the target to accept or reject. Reader errors propagate.
[[nodiscard]] KvCacheStorage resolve_kv_cache_startup(const std::filesystem::path& artifact_path,
                                                      StartupSelection selection,
                                                      KvCacheStorage requested);

// Resolves the CLI/server --prefill-chunk default from the artifact identity without reading
// weights: targets::kMistral5NanoPrefillChunk for mistral5-nano, 4096 otherwise. An explicit
// value passes through unchanged. Reader errors propagate.
[[nodiscard]] std::uint32_t
resolve_prefill_chunk_startup(const std::filesystem::path& artifact_path,
                              StartupSelection selection, std::uint32_t requested);

// Resolves the server's --kv-idle-log default from the artifact identity without reading weights:
// for mistral5-nano a file beside the request log that is named after it, so that two servers do
// not share one ("requests.jsonl": "requests.kv-idle.jsonl"), when the server writes a request log;
// otherwise none. An explicit choice, empty for `off`, passes through. Reader errors propagate.
[[nodiscard]] std::filesystem::path
resolve_kv_idle_log_startup(const std::filesystem::path& artifact_path,
                            const std::optional<std::filesystem::path>& requested,
                            const std::filesystem::path& request_log);

} // namespace ninfer::product
