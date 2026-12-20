#pragma once

// The A8 route of the registered MXFP8 Linear problems: per-32 MXFP8 activation quantization into
// caller workspace, then the block-scaled GEMM (mxfp8_a8_mma.cuh).

#include "core/arena.h"
#include "core/layout.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops::detail {

// The narrowest T that takes the A8 route under LinearPolicy::AllowA8; narrower T, and every T of
// a problem whose N is not a multiple of the A8 tile's 128 rows, keeps A16. On the RTX 5090 (cold
// L2) A8 is at least as fast as A16 on every A8 problem from here: the dense down projection
// [3072,12288], whose 24 row tiles underfill the GPU, breaks even at T=192 (160 us each), while
// the GDP q|k|v [16896,3072] already takes 45 us against 143 us at T=128. Decode and verification
// widths (at most 48 columns) stay far below it.
inline constexpr std::int32_t kMxfp8A8MinTokens = 192;

// E4M3 activation codes [T][K] and their UE8M0 group scales [T][K/32], both row-major.
struct Mxfp8A8Workspace {
    std::uint8_t* codes  = nullptr;
    std::uint8_t* scales = nullptr;
};

template <class Arena>
Mxfp8A8Workspace allocate_mxfp8_a8_workspace(Arena& arena, std::int32_t tokens,
                                             std::int32_t input_rows) {
    if (tokens <= 0 || input_rows <= 0 || (input_rows % 128) != 0) {
        throw std::invalid_argument("mxfp8 A8 workspace: invalid T or K");
    }
    const auto count = static_cast<std::size_t>(tokens);
    const auto k     = static_cast<std::size_t>(input_rows);
    if (count > std::numeric_limits<std::size_t>::max() / k) {
        throw std::overflow_error("mxfp8 A8 workspace size overflow");
    }
    const DeviceSpan codes  = arena.alloc_bytes(count * k, 256);
    const DeviceSpan scales = arena.alloc_bytes(count * (k / 32), 256);
    return {static_cast<std::uint8_t*>(codes.data), static_cast<std::uint8_t*>(scales.data)};
}

inline std::size_t mxfp8_a8_workspace_capacity_bytes(std::int32_t tokens, std::int32_t input_rows) {
    WorkspaceLayoutBuilder layout;
    (void)allocate_mxfp8_a8_workspace(layout, tokens, input_rows);
    return layout.peak_bytes(1);
}

// Whether the registered MXFP8 problem [output_rows, input_rows] has an A8 route.
[[nodiscard]] bool mxfp8_a8_problem(std::int32_t output_rows, std::int32_t input_rows) noexcept;

// Quantizes x [K,T] into workspace and runs the A8 GEMM into out [N,T]. Requires an A8 problem
// (mxfp8_a8_problem), T >= 1 and workspace from allocate_mxfp8_a8_workspace at T and K; throws
// std::invalid_argument otherwise.
void launch_mxfp8_a8_linear(const Tensor& x, const Weight& weight, Tensor& out,
                            Mxfp8A8Workspace workspace, cudaStream_t stream);

} // namespace ninfer::ops::detail
