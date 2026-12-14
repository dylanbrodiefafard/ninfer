#pragma once

#include <cstdint>

namespace ninfer::ops {

// A route slot with no expert assignment. Only Ops that document inactive slots accept it.
inline constexpr std::int32_t kInactiveExpertRoute = -1;

} // namespace ninfer::ops
