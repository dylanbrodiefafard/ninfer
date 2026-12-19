#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Launcher of the validated clamped_relu2 Op over `words` 16-byte words (8 BF16 values each).
void clamped_relu2_launch(std::uint16_t* x, std::int64_t words, cudaStream_t stream);

} // namespace ninfer::ops::detail
