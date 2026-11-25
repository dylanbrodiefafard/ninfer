// Implements: include/ninfer/ops/argmax.h
// Match: validated contiguous BF16 logits and I32 output.
// Algorithm assumptions: one tile uses a direct reduction; larger domains use
// sentinel-initialized atomic winners across row tiles, vectorized when every column
// start is 16-byte aligned.
#include "ops/launcher/argmax.h"

#include "ops/common/math.h"
#include "ops/common/token_slices.h"
#include "ops/kernel/argmax.cuh"
#include "core/device.h" // CUDA_CHECK

#include <algorithm>
#include <climits>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {

// CTAs one vector-route launch aims for across all its columns: about one wave of 256-thread
// CTAs on the RTX 5090 (170 SMs, six resident per SM at full occupancy). Fewer columns get more,
// narrower tiles (down to one quantum) so small batches still spread over the device; more
// columns get wider tiles, which bounds both the CTA count and each column's atomic contenders.
constexpr std::int64_t kVectorTargetCtas = 1024;

// The vector kernel indexes rows in 32 bits and steps a thread's row by one quantum past its
// last vector, so valid_rows leaves one quantum of I32 headroom.
[[nodiscard]] bool vector_route(const Tensor& logits, std::int32_t valid_rows) {
    return logits.ne[0] % kArgmaxVectorRows == 0 &&
           reinterpret_cast<std::uintptr_t>(logits.data) % 16 == 0 &&
           valid_rows <= INT32_MAX - kArgmaxVectorTileQuantum;
}

// Rows per CTA tile: a multiple of the vector quantum, sized from the total column count.
[[nodiscard]] std::int32_t vector_tile_rows(std::int32_t valid_rows, std::int32_t t_count) {
    const std::int64_t quanta = div_up(static_cast<std::int64_t>(valid_rows),
                                       static_cast<std::int64_t>(kArgmaxVectorTileQuantum));
    const std::int64_t tiles  = std::clamp<std::int64_t>(
        div_up(kVectorTargetCtas, static_cast<std::int64_t>(t_count)), 1, quanta);
    return static_cast<std::int32_t>(div_up(quanta, tiles) * kArgmaxVectorTileQuantum);
}

void argmax_atomic_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows,
                          const SamplingConfig* configs, std::int32_t columns_per_config,
                          cudaStream_t stream) {
    const std::int32_t physical_rows = logits.ne[0];
    const std::int32_t t_count       = logits.ne[1];
    const bool vector                = vector_route(logits, valid_rows);
    const std::int32_t tile_rows =
        vector ? vector_tile_rows(valid_rows, t_count) : static_cast<std::int32_t>(kArgmaxBlock);
    const auto tiles = static_cast<unsigned int>(div_up(valid_rows, tile_rows));
    for_each_token_slice(t_count, 1, [&](int token_offset, int token_count) {
        const Tensor logits_slice = logits.slice(1, token_offset, token_count);
        Tensor out_slice          = out.slice(0, token_offset, token_count);
        CUDA_CHECK(cudaMemsetAsync(out_slice.data, 0xff,
                                   static_cast<std::size_t>(token_count) * sizeof(std::int32_t),
                                   stream));
        const dim3 grid(tiles, static_cast<unsigned int>(token_count));
        const auto* data = static_cast<const __nv_bfloat16*>(logits_slice.data);
        auto* winners    = static_cast<std::int32_t*>(out_slice.data);
        if (vector) {
            argmax_vector_atomic_kernel<<<grid, kArgmaxVectorBlock, 0, stream>>>(
                data, winners, valid_rows, physical_rows, tile_rows, configs, columns_per_config,
                token_offset);
        } else {
            argmax_tiled_atomic_kernel<<<grid, kArgmaxBlock, 0, stream>>>(
                data, winners, valid_rows, physical_rows, configs, columns_per_config,
                token_offset);
        }
        CUDA_CHECK(cudaGetLastError());
    });
}

} // namespace

void argmax_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows,
                   const SamplingConfig* configs, std::int32_t columns_per_config,
                   cudaStream_t stream) {
    const std::int32_t physical_rows = logits.ne[0];
    const std::int32_t t_count       = logits.ne[1];
    if (t_count == 0) { return; }

    if (valid_rows <= kArgmaxBlock) {
        argmax_kernel<<<static_cast<unsigned int>(t_count), kArgmaxBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits.data), static_cast<std::int32_t*>(out.data),
            valid_rows, physical_rows, configs, columns_per_config);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    argmax_atomic_launch(logits, out, valid_rows, configs, columns_per_config, stream);
}

void argmax_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows,
                   cudaStream_t stream) {
    argmax_launch(logits, out, valid_rows, nullptr, 1, stream);
}

} // namespace ninfer::ops::detail
