#pragma once

// Scalar arithmetic of the gfx1201 MXFP4G32 clamped-ReLU² expert routes (Mistral 5 Nano,
// ninfer/ops/moe_helper_experts.h), written once for the HIP kernels and the CPU test that checks
// it over every code and every legal scale byte (tests/ops/test_moe_mxfp4_decode.cpp). It names no
// HIP type: a host compiler builds it as ordinary C++.

#include <cstddef>
#include <cstdint>

#if defined(__HIP__)
#    define NINFER_MXFP4_HD __attribute__((host)) __attribute__((device)) __forceinline__
#else
#    define NINFER_MXFP4_HD inline
#endif

namespace ninfer::ops::detail {

// Scale bytes a record may hold ("MXFP4G32 chunk" in ninfer/ops/moe_experts.h): with them every
// code times its scale is zero or a normal BF16 value.
inline constexpr std::uint32_t kMxfp4MinScale = 2;
inline constexpr std::uint32_t kMxfp4MaxScale = 252;

// The FP32 bits of 2^(s - 127) for a UE8M0 scale byte s in [1, 254]: s is the FP32 exponent field.
[[nodiscard]] NINFER_MXFP4_HD constexpr std::uint32_t ue8m0_bits(std::uint32_t scale) {
    return scale << 23;
}

// The FP32 bits of E2M1 magnitude `code` in [0, 8): 0, 0.5, 1, 1.5, 2, 3, 4, 6.
[[nodiscard]] NINFER_MXFP4_HD constexpr std::uint32_t e2m1_magnitude_bits(std::uint32_t code) {
    // Codes 2..7 are normal, (1 + m / 2) 2^(e - 1) with e = code / 2 and m = code % 2; 1 is 0.5.
    return code == 0   ? 0U
           : code == 1 ? 126U << 23
                       : ((126U + (code >> 1)) << 23) | ((code & 1U) << 22);
}

// The BF16 bits of E2M1 magnitude `code` times 2^(s - 127), exact for a legal scale byte: the
// exponents add, and the sum stays in the normal range.
[[nodiscard]] NINFER_MXFP4_HD constexpr std::uint32_t scaled_e2m1_bf16(std::uint32_t code,
                                                                       std::uint32_t scale) {
    const std::uint32_t magnitude = e2m1_magnitude_bits(code);
    return magnitude == 0 ? 0U : ((magnitude >> 16) + (scale << 7)) - (127U << 7);
}

// Offsets in an MXFP4G32 chunk of record lane L in [0, 32), which owns local rows L / 4 + 8 k
// (k < 4) at K offsets 32 (L % 4) .. +31: four scale bytes, byte k for row k, and per run j < 4
// (K offsets 8 j .. +7 of the lane's 32) four code words, word k for row k.
[[nodiscard]] NINFER_MXFP4_HD constexpr std::uint32_t mxfp4_scales_offset(std::uint32_t lane) {
    return 4 * lane;
}

[[nodiscard]] NINFER_MXFP4_HD constexpr std::uint32_t mxfp4_words_offset(std::uint32_t lane,
                                                                         std::uint32_t run) {
    return 128 + 16 * (32 * run + lane);
}

// v_perm_b32: byte i of the result is the byte of {high:low} that byte i of `select` names, for
// selectors 0..7, the only ones used here ("V_PERM_B32", RDNA4 ISA, section 16.12).
[[nodiscard]] NINFER_MXFP4_HD std::uint32_t byte_permute(std::uint32_t high, std::uint32_t low,
                                                         std::uint32_t select) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(high, low, select);
#else
    const std::uint64_t bytes = (static_cast<std::uint64_t>(high) << 32) | low;
    std::uint32_t result      = 0;
    for (std::uint32_t i = 0; i < 4; ++i) {
        const std::uint32_t source = (select >> (8 * i)) & 7U;
        result |= static_cast<std::uint32_t>((bytes >> (8 * source)) & 0xFFU) << (8 * i);
    }
    return result;
#endif
}

// The eight E2M1 magnitudes times one block scale, as BF16 byte planes: byte v of {low[1]:low[0]}
// and of {high[1]:high[0]} are the low and high byte of entry v.
struct alignas(16) ScaledE2m1Table {
    std::uint32_t low[2];
    std::uint32_t high[2];
};

[[nodiscard]] NINFER_MXFP4_HD constexpr ScaledE2m1Table scaled_e2m1_table(std::uint32_t scale) {
    ScaledE2m1Table table{};
    for (std::uint32_t v = 0; v < 8; ++v) {
        const std::uint32_t bits = scaled_e2m1_bf16(v, scale);
        table.low[v / 4] |= (bits & 0xFFU) << (8 * (v % 4));
        table.high[v / 4] |= ((bits >> 8) & 0xFFU) << (8 * (v % 4));
    }
    return table;
}

// One run's eight codes (K offset n of the run in nibble n of `word`, its bit 3 the sign) through
// `table` to four BF16 pairs in pair order: K offsets (0,2), (4,6), (1,3), (5,7), the lower offset
// in the low half. The low bytes of all even or all odd offsets come from one permute, and pairing
// neighbours would need a further source; the activations take the same order instead.
NINFER_MXFP4_HD void decode_mxfp4_run(std::uint32_t word, const ScaledE2m1Table& table,
                                      std::uint32_t* pairs) {
    const std::uint32_t even = word & 0x07070707U;
    const std::uint32_t odd  = (word >> 4) & 0x07070707U;
    const std::uint32_t el   = byte_permute(table.low[1], table.low[0], even);
    const std::uint32_t ol   = byte_permute(table.low[1], table.low[0], odd);
    // A table entry's sign bit is clear, so OR sets the code's sign.
    const std::uint32_t eh =
        byte_permute(table.high[1], table.high[0], even) | ((word << 4) & 0x80808080U);
    const std::uint32_t oh = byte_permute(table.high[1], table.high[0], odd) | (word & 0x80808080U);
    pairs[0]               = byte_permute(eh, el, 0x05010400U);
    pairs[1]               = byte_permute(eh, el, 0x07030602U);
    pairs[2]               = byte_permute(oh, ol, 0x05010400U);
    pairs[3]               = byte_permute(oh, ol, 0x07030602U);
}

// act(h) = max(0, 16 tanh(h / 16))^2 in FP32, given `exp2` and `reciprocal` of FP32 with a relative
// error of about one ulp (v_exp_f32 and v_rcp_f32 on gfx12). With z = h / 16:
//   h >= 1  tanh z = (E - 1) / (E + 1), E = 2^(2 z log2 e). E - 1 is at least 0.13, so exp2's error
//           grows at most ninefold. The exponent is capped at 64, where tanh is 1 in FP32 and
//           E + 1 is still finite.
//   h < 1   tanh z = z (1 - z^2 / 3), whose first omitted term is 2 z^4 / 15 <= 2.1e-6 relative.
// The relative error of the square stays below 6e-6, far below the BF16 rounding (2^-8) that
// follows in every route. A negative, zero or NaN h gives +0.
template <class Exp2, class Reciprocal>
[[nodiscard]] NINFER_MXFP4_HD float clamped_relu2(float h, const Exp2& exp2,
                                                  const Reciprocal& reciprocal) {
    constexpr float kExponent = 0.18033688F; // 2 log2(e) / 16
    const float scaled        = h * kExponent;
    const float e             = exp2(scaled < 64.0F ? scaled : 64.0F);
    const float z             = h * 0.0625F;
    const float small         = z * (1.0F - z * z * (1.0F / 3.0F));
    const float tanh_z        = h < 1.0F ? small : (e - 1.0F) * reciprocal(e + 1.0F);
    const float clamped       = 16.0F * tanh_z;
    return h > 0.0F ? clamped * clamped : 0.0F;
}

} // namespace ninfer::ops::detail
