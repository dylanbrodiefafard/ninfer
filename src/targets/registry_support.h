#pragma once

// Construction helpers shared by the target registry (registry.cpp) and the leaf registry entries
// that compile with their own family runtime (for example
// qwen3_8_flash_next/impl/registry_entry.cpp).

#include "artifact/materializer.h"
#include "ninfer/types.h"

#include <cstddef>

namespace ninfer::targets {

// The artifact materializer's progress sink for the Engine's load progress.
[[nodiscard]] artifact::LoadProgress artifact_progress(const LoadProgress& progress);

// Free device memory now (cudaMemGetInfo); throws on a CUDA error.
[[nodiscard]] std::size_t current_free_device_bytes();

} // namespace ninfer::targets
