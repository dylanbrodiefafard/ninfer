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
void mqa_fp8_attention_launch(const std::uint16_t* q, MqaFp8Planes cache,
                              std::int32_t first_position, std::uint16_t* out, std::int32_t tokens,
                              cudaStream_t stream);

} // namespace ninfer::ops::detail
