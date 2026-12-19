#pragma once

#include "ops/common/math.h"
#include "ops/common/memory.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops {

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float softplus(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

// Mistral 5's clamped squared ReLU, max(0, 16 tanh(x / 16))^2 (range [0, 256)); x / 16 is exact.
__device__ __forceinline__ float clamped_relu2(float x) {
    const float clamped = fmaxf(0.0f, 16.0f * tanhf(x * 0.0625f));
    return clamped * clamped;
}

__device__ __forceinline__ float exp2_approx(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ std::uint32_t pack_bf16x2(float lo, float hi) {
    std::uint32_t out;
    const std::uint32_t lo_bits = __float_as_uint(lo);
    const std::uint32_t hi_bits = __float_as_uint(hi);
    asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(out) : "r"(hi_bits), "r"(lo_bits));
    return out;
}

// Sign-extends the low byte of `bits` as a two's-complement int8 weight code.
__device__ __forceinline__ int int8_code_value(unsigned bits) {
    // NOLINTNEXTLINE(bugprone-signed-char-misuse): int8 weight codes are signed by definition.
    return static_cast<std::int8_t>(bits & 0xffu);
}

__device__ __forceinline__ float2 bf16x2_to_float2(const __nv_bfloat162& value) {
    return __bfloat1622float2(value);
}

__device__ __forceinline__ float2 bf16x2_bits_to_float2(std::uint32_t bits) {
    return bf16x2_to_float2(load_vec<__nv_bfloat162>(&bits));
}

__device__ __forceinline__ __half2 half2_from_bits(std::uint32_t bits) {
    return load_vec<__half2>(&bits);
}

} // namespace ninfer::ops
