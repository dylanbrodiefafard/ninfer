#pragma once

#include "ninfer/ops/linear.h"
#include "ops/quantized_weight.h"

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer::test::linear {

// The activation-compute path a run checks. A16, A8 and A4 compare against the canonical FP64
// oracle over the BF16 activation with the path's criterion. Mxfp8A8Codec is supplementary codec
// attribution for the MXFP8 A8 route: its oracle first applies the exact per-32 MXFP8 activation
// codec (power-of-two scale 2^ceil(log2(amax / 448)), E4M3 round to nearest even) and the output
// must then meet the A16 criterion. The A8 paths draw activations whose 32-column groups carry
// unrelated power-of-two magnitudes, so a scale applied to the wrong group or token is visible.
enum class ActivationCompute : std::uint8_t {
    A16,
    A8,
    Mxfp8A8Codec,
    A4,
};

enum class CallForm : std::uint8_t {
    Policy,
    A16Convenience,
};

enum class Comparison : std::uint8_t {
    Full,
    Sampled,
};

struct Invocation {
    std::int32_t t;
    CallForm call_form       = CallForm::Policy;
    ops::LinearPolicy policy = ops::LinearPolicy::A16Only;
    bool graph_replay        = false;
};

struct ShapeCase {
    std::int32_t n;
    std::int32_t k;
    std::uint32_t seed;
    Comparison comparison;
    bool verify_input_preservation;
    std::span<const Invocation> invocations;
};

using WeightGenerator = quantized_weight::PackedWeight (*)(std::int32_t, std::int32_t,
                                                           std::uint32_t);

quantized_weight::PackedWeight make_q4g64_f16s_weight(std::int32_t n, std::int32_t k,
                                                      std::uint32_t seed);
quantized_weight::PackedWeight make_q5g64_f16s_weight(std::int32_t n, std::int32_t k,
                                                      std::uint32_t seed);
quantized_weight::PackedWeight make_q6g64_f16s_weight(std::int32_t n, std::int32_t k,
                                                      std::uint32_t seed);
quantized_weight::PackedWeight make_w8g32_f16s_weight(std::int32_t n, std::int32_t k,
                                                      std::uint32_t seed);
quantized_weight::PackedWeight make_nvfp4_weight(std::int32_t n, std::int32_t k,
                                                 std::uint32_t seed);
// An NVFP4 weight without an activation divisor (input_scale_divisor 0), as an A16-only artifact
// stores it.
quantized_weight::PackedWeight make_nvfp4_a16_weight(std::int32_t n, std::int32_t k,
                                                     std::uint32_t seed);
quantized_weight::PackedWeight make_fp8_weight(std::int32_t n, std::int32_t k, std::uint32_t seed);
quantized_weight::PackedWeight make_mxfp8_weight(std::int32_t n, std::int32_t k,
                                                 std::uint32_t seed);

void cpu_linear_gemm_fp64(const float* weight, const float* activation, double* output,
                          std::int32_t n, std::int32_t k, std::int32_t t);

bool cuda_available();

int run_shape(std::string_view label, ActivationCompute activation_compute,
              WeightGenerator generator, const ShapeCase& shape);

int run_packed_column0_matches_decode(std::string_view label, WeightGenerator generator,
                                      std::int32_t n, std::int32_t k, std::uint32_t seed,
                                      ops::LinearPolicy packed_policy,
                                      std::span<const std::int32_t> packed_widths);

int run_packed_sequences_matches_panels(std::string_view label, WeightGenerator generator,
                                        std::int32_t n, std::int32_t k, std::uint32_t seed,
                                        std::int32_t sequence_width,
                                        std::span<const std::int32_t> batch_sizes,
                                        ops::LinearPolicy policy = ops::LinearPolicy::A16Only,
                                        bool verify_convenience  = true);

// The A16 convenience `linear_packed_sequences` equals one `linear` launch at T = width * batch
// bit for bit (the contract of an aggregated route); the launch itself is checked against the
// FP64 oracle by `run_shape`.
int run_packed_sequences_matches_single_launch(std::string_view label, WeightGenerator generator,
                                               std::int32_t n, std::int32_t k, std::uint32_t seed,
                                               std::int32_t sequence_width,
                                               std::span<const std::int32_t> batch_sizes);

} // namespace ninfer::test::linear
