// Implements: include/ninfer/ops/mxfp8_encode.h
// One CTA encodes one row; warp w takes the 32-column groups w, w + kWarps, ..., one lane per
// column. The groups are independent, so there is no shared memory.
#include "ninfer/ops/mxfp8_encode.h"

#include "core/arena.h"
#include "core/device.h" // CUDA_CHECK
#include "ops/common/ue8m0.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kGroup      = 32;
constexpr int kWarps      = 8;
constexpr int kRowQuantum = 256;
// The range that the MXFP8 routes take (ninfer/ops/linear.h).
constexpr int kScaleMin = 10;
constexpr int kScaleMax = 246;
static_assert(kGroup == kWarpSize);

// `invalid` counts the groups with a value that is not finite or a scale byte out of range.
__global__ void mxfp8_encode_kernel(const __nv_bfloat16* weight, std::uint8_t* codes,
                                    std::uint8_t* scales, std::int32_t columns,
                                    std::uint32_t* invalid) {
    const std::int64_t row = blockIdx.x;
    const int lane         = static_cast<int>(threadIdx.x % kWarpSize);
    for (int group = static_cast<int>(threadIdx.x / kWarpSize); group < columns / kGroup;
         group += kWarps) {
        const std::int64_t at = row * columns + group * kGroup + lane;
        const float value     = __bfloat162float(weight[at]);
        const bool finite     = __all_sync(kFullWarpMask, isfinite(value)) != 0;
        float amax            = fabsf(value);
#pragma unroll
        for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
            amax = fmaxf(amax, __shfl_xor_sync(kFullWarpMask, amax, offset));
        }
        const int exponent = finite ? detail::ue8m0_group_exponent(amax) : 0;
        const int scale    = exponent + detail::kUe8m0Bias;
        codes[at] = __nv_cvt_float_to_fp8(ldexpf(value, -exponent), __NV_SATFINITE, __NV_E4M3);
        if (lane == 0) {
            scales[row * (columns / kGroup) + group] = static_cast<std::uint8_t>(scale);
            if (!finite || scale < kScaleMin || scale > kScaleMax) { atomicAdd(invalid, 1U); }
        }
    }
}

void require(bool condition, const char* what) {
    if (!condition) { throw std::invalid_argument(std::string("mxfp8_encode: ") + what); }
}

} // namespace

std::size_t mxfp8_encoded_bytes(std::int32_t rows, std::int32_t columns) {
    require(rows > 0 && columns > 0 && columns % kRowQuantum == 0,
            "the matrix needs a positive multiple of 256 columns");
    const auto codes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(columns);
    return codes + codes / kGroup;
}

Weight mxfp8_encode(const Tensor& weight, DeviceSpan storage, cudaStream_t stream) {
    require(weight.dtype == DType::BF16 && weight.data != nullptr && weight.ne[2] == 1 &&
                weight.ne[3] == 1 && weight.is_contiguous(),
            "the weight must be a contiguous BF16 matrix");
    const std::int32_t columns = weight.ne[0];
    const std::int32_t rows    = weight.ne[1];
    const std::size_t bytes    = mxfp8_encoded_bytes(rows, columns);
    const auto source          = reinterpret_cast<std::uintptr_t>(weight.data);
    const auto target          = reinterpret_cast<std::uintptr_t>(storage.data);
    require(storage.data != nullptr && storage.bytes >= bytes && target % 256 == 0,
            "the storage is too small or not aligned");
    require(source + weight.bytes() <= target || target + bytes <= source,
            "the storage overlaps the weight");

    auto* const codes  = static_cast<std::uint8_t*>(storage.data);
    auto* const scales = codes + static_cast<std::size_t>(rows) * static_cast<std::size_t>(columns);
    DeviceBuffer invalid(sizeof(std::uint32_t));
    invalid.fill(0);
    mxfp8_encode_kernel<<<static_cast<unsigned>(rows), kWarps * kWarpSize, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(weight.data), codes, scales, columns,
        static_cast<std::uint32_t*>(invalid.p));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::uint32_t groups = 0;
    invalid.copy_to_host(&groups, sizeof(groups));
    if (groups != 0) {
        throw std::invalid_argument("mxfp8_encode: " + std::to_string(groups) +
                                    " groups hold a value or need a scale outside the format");
    }

    const std::int32_t row_groups = columns / kGroup;
    Weight out{};
    out.payload         = codes;
    out.payload_bytes   = bytes;
    out.qtype           = QType::FP8_E4M3FN_G32_UE8M0;
    out.layout          = QuantLayout::RowGroupScale;
    out.group_size      = kGroup;
    out.qdata           = codes;
    out.scales          = scales;
    out.n               = rows;
    out.k               = columns;
    out.group           = kGroup;
    out.scale_dtype     = DType::U8;
    out.ndim            = 2;
    out.shape[0]        = rows;
    out.shape[1]        = columns;
    out.padded_shape[0] = rows;
    out.padded_shape[1] = columns;
    out.scale_ne[0]     = row_groups;
    out.scale_ne[1]     = rows;
    out.scale_nb[0]     = 1;
    out.scale_nb[1]     = row_groups;
    out.scale_nb[2]     = static_cast<std::int64_t>(rows) * row_groups;
    out.scale_nb[3]     = out.scale_nb[2];
    return out;
}

} // namespace ninfer::ops
