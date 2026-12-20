#pragma once

#include "ninfer/types.h"

namespace ninfer::runtime {

// Resolves one request at the Engine boundary. Omitted model-owned fields use the registered
// preset, the temperature its p_less_temperature under p-less. An omitted seed remains
// deterministic.
[[nodiscard]] ResolvedSamplingParameters resolve_sampling(const ModelSamplingDefaults& defaults,
                                                          SamplingMode mode,
                                                          const SamplingOverrides& overrides);

} // namespace ninfer::runtime
