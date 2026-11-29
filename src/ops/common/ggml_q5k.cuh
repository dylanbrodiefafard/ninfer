#pragma once

// ninfer::ops::detail - the GGML_Q5_K weight codec on the device.
//
// A super-block covers 256 consecutive K of one row in 176 bytes:
//   [0, 2)     d, FP16            [2, 4)    dmin, FP16
//   [4, 16)    twelve bytes packing eight 6-bit scales sc_j and eight 6-bit mins m_j
//   [16, 48)   qh: bit j of byte l is the high bit of weight l of sub-block j
//   [48, 176)  qs: byte 32 c + l holds the low nibble of weight l of sub-block 2 c (bits 0..3)
//              and of sub-block 2 c + 1 (bits 4..7)
// Sub-block j (32 K) of a super-block has code q_l = low nibble | (high bit << 4) in [0, 31] and
// value (d sc_j) q_l - (dmin m_j); d sc_j and dmin m_j are each exact in FP32 (an FP16 times a
// 6-bit integer). The normative weight is the FP32 rounding of that difference.

#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {

inline constexpr int kGgmlQ5kSuperK     = 256;
inline constexpr int kGgmlQ5kBlockBytes = 176;
inline constexpr int kGgmlQ5kQhOffset   = 16;
inline constexpr int kGgmlQ5kQsOffset   = 48;

// sc_j and m_j of sub-block j (ggml get_scale_min_k4); byte(i) returns packed scale byte i.
template <class Byte>
__device__ __forceinline__ void ggml_q5k_scale_min(const Byte& byte, int j, std::uint32_t& sc,
                                                   std::uint32_t& m) {
    if (j < 4) {
        sc = byte(j) & 63U;
        m  = byte(j + 4) & 63U;
    } else {
        sc = (byte(j + 4) & 0xFU) | ((byte(j - 4) >> 6) << 4);
        m  = (byte(j + 4) >> 4) | ((byte(j) >> 6) << 4);
    }
}

__device__ __forceinline__ float ggml_q5k_half(std::uint32_t bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits & 0xFFFFU)));
}

// One lane's share of one row's super-block for the m16n8k32 s8 MMA: lane t (= lane % 4) of a
// quad owns weights 8 t .. 8 t + 7 of every sub-block, so it holds the 16-byte head, qh bytes
// 8 t .. 8 t + 7 and qs bytes 32 c + 8 t .. 32 c + 8 t + 7 of each 64-weight chunk c.
struct GgmlQ5kLane {
    uint4 head;
    uint2 qh;
    uint2 qs[4];

    // Codes q in [0, 31] of weights 8 t .. 8 t + 7 of sub-block j, one per byte: w[0] holds
    // weights 0..3 and w[1] weights 4..7.
    __device__ __forceinline__ void decode(int j, std::uint32_t (&w)[2]) const {
        const uint2 low = qs[j >> 1];
        const int shift = 4 * (j & 1);
        w[0]            = ((low.x >> shift) & 0x0F0F0F0FU) | (((qh.x >> j) & 0x01010101U) << 4);
        w[1]            = ((low.y >> shift) & 0x0F0F0F0FU) | (((qh.y >> j) & 0x01010101U) << 4);
    }

    // d sc_j and dmin m_j of sub-block j.
    __device__ __forceinline__ void scales(int j, float& dsc, float& dm) const {
        const std::uint32_t words[3] = {head.y, head.z, head.w};
        const auto byte  = [&](int i) { return (words[i >> 2] >> (8 * (i & 3))) & 0xFFU; };
        std::uint32_t sc = 0;
        std::uint32_t m  = 0;
        ggml_q5k_scale_min(byte, j, sc, m);
        dsc = ggml_q5k_half(head.x) * static_cast<float>(sc);
        dm  = ggml_q5k_half(head.x >> 16) * static_cast<float>(m);
    }
};

} // namespace ninfer::ops::detail
