#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Device planes of a validated MqaFp8Cache (ninfer/ops/mqa_attention.h).
struct MqaFp8Planes {
    std::uint8_t* k_codes;
    std::uint8_t* v_codes;
    std::uint8_t* k_scales;
    std::uint8_t* v_scales;
};

void mqa_fp8_kv_append_launch(const std::uint16_t* kv, MqaFp8Planes cache,
                              std::int32_t first_position, std::int32_t tokens,
                              cudaStream_t stream);
// CTAs the position split aims for: with fewer query tokens, each token's causal prefix is split
// into up to this many / T spans of whole 32-position tiles (two waves on the RTX 5090's 170 SMs).
inline constexpr std::int32_t kMqaAttentionSplitCtas = 340;
// FP32 words of one (token, split, head) partial: maximum, sum and 256 accumulators.
inline constexpr std::int32_t kMqaPartialWords = 2 + 256;

struct MqaAttentionSplit {
    int splits;
    int span_tiles;
};

// The position split of a call: S splits of span_tiles tiles each; S = 1 needs no partials.
[[nodiscard]] MqaAttentionSplit mqa_fp8_attention_split(std::int32_t first_position,
                                                        std::int32_t tokens);

// `partials` holds T * S * 16 * kMqaPartialWords FP32 words when S > 1, and may be null otherwise.
void mqa_fp8_attention_launch(const std::uint16_t* q, MqaFp8Planes cache,
                              std::int32_t first_position, std::uint16_t* out, std::int32_t tokens,
                              float* partials, cudaStream_t stream);

} // namespace ninfer::ops::detail
