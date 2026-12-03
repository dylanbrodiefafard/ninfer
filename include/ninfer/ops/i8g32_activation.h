#pragma once

// ninfer::ops - int8-per-32 activation: the A8 codec value passed from an activation producer to
// the integer-code projections (GGML_Q5_K and W8G32_F16S `linear`, `grouped_linear`).

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {

/**
 * Codec, for each column t and each group g of 32 consecutive rows of a represented activation
 * v[K,T] (K a multiple of 32), with every v finite:
 *
 *   amax[g,t]     = max_{k in g} |v[k,t]|
 *   scale[g,t]    = FP32(amax[g,t] / 127)                               (IEEE division, RN)
 *   codes[k,t]    = clamp(rint(FP32(v[k,t] / scale[g,t])), -127, 127)   (RN division, ties to
 *                   even; 0 when scale[g,t] == 0)
 *   scaled_sum[g,t] = FP32(scale[g,t] * sum_{k in g} codes[k,t])        (the sum is exact)
 *
 * The represented value of row k is codes[k,t] * scale[g,t]. `scaled_sum` is redundant with the
 * codes and scales; it carries the per-group activation sum that an affine weight codec's min term
 * needs. Every quantity is an exact function of the FP32 values of v, so a producer that fuses the
 * quantizer into its epilogue (`ops/common/i8g32_quantize.cuh`) and `i8g32_quantize` produce
 * identical bytes for the same v.
 *
 * Storage is group-major so that one 32-row group of consecutive columns is contiguous (the
 * consumers read eight columns of one group per MMA operand). `codes` is I8 [32, T, K/32]: element
 * (i, t, g) is code[32 g + i, t], with unit stride over i, 32-byte stride over t and a group stride
 * nb[2] >= 32 T. `group_params` is FP32 [2, T, K/32]: element (0, t, g) is scale[g,t] and (1, t, g)
 * is scaled_sum[g,t], with 8-byte stride over t and group stride nb[2] >= 8 T. Both group strides
 * describe the same column capacity (codes nb[2] / 32 == group_params nb[2] / 8), so a column
 * slice of an activation is again an activation.
 * A producer may also store an exact representation that is not the codec of its value (the
 * Engram rows, engram_activation in ninfer/ops/engram.h): every code in [-127, 127] and
 * scaled_sum = FP32(scale * sum of the group's codes); consumers read codes times scale either way.
 * The value does not own storage.
 */
struct I8G32Activation {
    Tensor codes;
    Tensor group_params;
};

// Allows a decode projection to read its weight planes before the activation producer
// completes. ImmutableWeights requires all weight bytes to be ready independently of the
// immediately preceding kernel and to remain immutable through stream/graph completion.
enum class I8G32WeightPrologue : std::uint8_t { Ordered, ImmutableWeights };

namespace detail {

inline constexpr std::int32_t kI8G32GroupRows = 32;
// The consumers copy codes in 16-byte and group parameters in 8-byte units; 256-byte alignment
// lets a producer write into any arena slot.
inline constexpr std::size_t kI8G32ActivationAlignment = 256;

} // namespace detail

/**
 * Allocates an [input_rows, tokens] activation from `allocator` (a WorkspaceArena or its
 * WorkspaceLayoutBuilder simulation). input_rows must be a positive multiple of 32 and tokens
 * positive; violations throw std::invalid_argument.
 */
template <class Allocator>
[[nodiscard]] I8G32Activation
allocate_i8g32_activation(Allocator& allocator, std::int32_t input_rows, std::int32_t tokens) {
    if (input_rows <= 0 || (input_rows % detail::kI8G32GroupRows) != 0 || tokens <= 0) {
        throw std::invalid_argument("I8G32 activation: invalid [K,T]");
    }
    const std::int32_t groups = input_rows / detail::kI8G32GroupRows;
    return {
        allocator.alloc(DType::I8, {detail::kI8G32GroupRows, tokens, groups},
                        detail::kI8G32ActivationAlignment),
        allocator.alloc(DType::FP32, {2, tokens, groups}, detail::kI8G32ActivationAlignment),
    };
}

/**
 * The columns [first, first + count) of an activation, sharing its storage and group strides.
 */
[[nodiscard]] inline I8G32Activation i8g32_activation_columns(const I8G32Activation& activation,
                                                              std::int32_t first,
                                                              std::int32_t count) {
    return {activation.codes.slice(1, first, count),
            activation.group_params.slice(1, first, count)};
}

/**
 * Quantizes a represented BF16 or FP32 activation `x` [K,T] into `out` with the codec above.
 *
 * `x` is contiguous, non-null, 16-byte-aligned BF16 or FP32 [K,T] with K a positive multiple of 32
 * and T positive; `out` is an activation of K rows and T columns as described above (codes
 * 32-byte and group parameters 8-byte aligned), not overlapping `x`; its two tensors do not
 * overlap. Every value of `x` must be finite. The oracle is the exact codec evaluated on the FP32
 * values of `x`; every output byte compares exactly. Invalid tensors throw std::invalid_argument;
 * there is no workspace and no persistent state. Execution is enqueued on `stream`.
 */
void i8g32_quantize(const Tensor& x, I8G32Activation& out, cudaStream_t stream);

} // namespace ninfer::ops
