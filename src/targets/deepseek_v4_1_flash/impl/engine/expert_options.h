#pragma once

#include <ninfer/types.h>

#include "runtime/expert_offload/expert_movement_policy.h"

namespace ninfer::targets::deepseek_v4_1_flash {

// Applies the Engine's adaptive tuning overrides to this identity's defaults. Throws
// std::invalid_argument with the model identity if a parameter is outside its policy range.
[[nodiscard]] runtime::expert_offload::ExpertMovementParams
resolve_expert_movement(const ExpertResidencyOptions& residency);

} // namespace ninfer::targets::deepseek_v4_1_flash
