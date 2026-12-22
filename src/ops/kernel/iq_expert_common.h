#pragma once

// Primitives of the DeepSeek-V4.1-Flash IQ expert record (ninfer/ops/iq_expert_record.h) shared by
// the RTX 5090 and R9700 expert kernels: the chunk stream offsets of each codec, the exact scale
// and sign decode, and the A8 epilogue math (clamped SwiGLU and the int8-per-32 quantizer). Every
// function compiles for the host, CUDA and HIP.

#include "ninfer/ops/iq_expert_record.h"

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#    include <hip/hip_runtime.h>
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#    define NINFER_IQ_HD __host__ __device__ __forceinline__
#else
#    define NINFER_IQ_HD inline
#endif

namespace ninfer::ops::iq {

inline constexpr int kSubK          = 32; // weights per sub-block, also the A8 activation group
inline constexpr float kSwigluLimit = 10.0F;

// Chunk stream offsets (bytes) of each codec, as ninfer/ops/iq_expert_record.h lays them out.
struct Iq2XxsChunk {
    static constexpr int kBytes      = 1056;
    static constexpr int kSignOffset = 512;
    static constexpr int kDOffset    = 1024;
};

struct Iq2XsChunk {
    static constexpr int kBytes          = 1184;
    static constexpr int kCodeHighOffset = 512;
    static constexpr int kScaleOffset    = 1024;
    static constexpr int kDOffset        = 1152;
};

struct Iq1MChunk {
    static constexpr int kBytes       = 896;
    static constexpr int kQhOffset    = 512;
    static constexpr int kScaleOffset = 768;
    static constexpr int kDOffset     = 864;
};

struct Mxfp4Chunk {
    static constexpr int kBytes       = 2176;
    static constexpr int kScaleOffset = 2048;
};

// MXB3_BOOK64: three code streams of 512 bytes, then the descriptors and the base words. The weight
// codes are the int8 book entries, the level of a sub-block is 8 >> offset and the row factor
// mxb3_row_scale(base), so that entry * level * row factor is the exact weight.
struct Mxb3Chunk {
    static constexpr int kBytes            = 1680;
    static constexpr int kCodeStreamBytes  = 512;
    static constexpr int kDescriptorOffset = 1536;
    static constexpr int kBaseOffset       = 1664;
};

// VQ4B6_BOOK32: two code streams, then the descriptors and the base bytes. A code selects four int8
// entries of the sub-block's book in the table that ends the plane; the level of a sub-block is 5 +
// gain and the row factor vq4_row_scale(base), so that entry * level * row factor is the exact
// weight.
struct Vq4b6Chunk {
    static constexpr int kBytes            = 912;
    static constexpr int kCodeHighOffset   = 512;
    static constexpr int kDescriptorOffset = 768;
    static constexpr int kBaseOffset       = 896;
};

// VQ4B7_BOOK16: a row's sixteen 7-bit codes are one 112-bit stream, stored as three words and a
// halfword; then the descriptors and the base bytes. Levels and row factors as for
// VQ4B6_BOOK32.
struct Vq4b7Chunk {
    static constexpr int kBytes            = 1040;
    static constexpr int kCodeHighOffset   = 512;
    static constexpr int kCodeTailOffset   = 768;
    static constexpr int kDescriptorOffset = 896;
    static constexpr int kBaseOffset       = 1024;
};

static_assert(Mxb3Chunk::kBytes == kIqTileRows * 105);
static_assert(Mxfp4Chunk::kBytes == iq_expert_chunk_bytes(IqExpertCodec::Mxfp4));
static_assert(Iq2XxsChunk::kBytes == iq_expert_chunk_bytes(IqExpertCodec::Iq2Xxs));
static_assert(Iq2XsChunk::kBytes == iq_expert_chunk_bytes(IqExpertCodec::Iq2Xs));
static_assert(Iq1MChunk::kBytes == iq_expert_chunk_bytes(IqExpertCodec::Iq1M));

// The codec index of projection `projection` (0 gate|up, 1 down) in an iq_expert_codec_tag.
NINFER_IQ_HD int tag_codec(std::int32_t tag, int projection) {
    return (tag >> (8 * projection)) & 0xff;
}

// Gate|up plane bytes of the first `Codecs` codecs, the down plane's offset in a record. Device
// code indexes a local constexpr copy.
template <std::size_t Codecs>
struct GateUpPlanes {
    int bytes[Codecs];
};

template <std::size_t Codecs>
inline constexpr auto kGateUpPlanes = [] {
    GateUpPlanes<Codecs> planes{};
    for (std::size_t c = 0; c < Codecs; ++c) {
        planes.bytes[c] = static_cast<int>(iq_gate_up_plane_bytes(static_cast<IqExpertCodec>(c)));
    }
    return planes;
}();

// One count per codec in 64-bit words of six, so that a prefix scan per word sums every codec's
// jobs. The caller's total job count stays below 2^kBits, so no field carries into the next.
template <std::size_t Codecs>
struct PackedCodecCounts {
    using Word                    = unsigned long long;
    static constexpr int kBits    = 10;
    static constexpr int kPerWord = 64 / kBits;
    static constexpr int kWords   = (static_cast<int>(Codecs) + kPerWord - 1) / kPerWord;

    // Word `word` of the counts that hold `count` for `codec` and zero for the others.
    static NINFER_IQ_HD Word field(int count, int codec, int word) {
        if (codec / kPerWord != word) { return 0; }
        return static_cast<Word>(count) << (kBits * (codec % kPerWord));
    }

    static NINFER_IQ_HD int count(const Word (&packed)[kWords], int codec) {
        return static_cast<int>((packed[codec / kPerWord] >> (kBits * (codec % kPerWord))) &
                                ((Word{1} << kBits) - 1));
    }

    // The counts of every earlier codec.
    static NINFER_IQ_HD int before(const Word (&packed)[kWords], int codec) {
        int sum = 0;
        for (int c = 0; c < codec; ++c) { sum += count(packed, c); }
        return sum;
    }
};

NINFER_IQ_HD int popcount32(std::uint32_t v) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __popc(v);
#else
    return __builtin_popcount(v);
#endif
}

// Exact IEEE binary16 -> binary32 of the low 16 bits of `h` (one conversion instruction on the
// devices; subnormals are exact since the builds do not flush them).
NINFER_IQ_HD float half_to_float(std::uint32_t h) {
#if defined(__CUDA_ARCH__)
    float value;
    // NOLINTNEXTLINE(portability-no-assembler): cvt.f32.f16 is exact for every binary16 value
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(static_cast<unsigned short>(h)));
    return value;
#elif defined(__HIP_DEVICE_COMPILE__)
    return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<std::uint16_t>(h)));
#else
    const std::uint32_t sign     = (h & 0x8000U) << 16;
    const std::uint32_t exponent = (h >> 10) & 0x1FU;
    const std::uint32_t mantissa = h & 0x3FFU;
    if (exponent == 0) {
        // Zero or subnormal: mantissa * 2^-24, exact in FP32.
        const float magnitude = static_cast<float>(mantissa) * 5.9604644775390625e-8F;
        return sign != 0 ? -magnitude : magnitude;
    }
    const std::uint32_t bits = exponent == 31
                                   ? (sign | 0x7F800000U | (mantissa << 13))
                                   : (sign | ((exponent + 112U) << 23) | (mantissa << 13));
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
#endif
}

// The GGUF ksigns_iq2xs entry of a 7-bit sign index: bit 7 makes the number of negative signs of
// the eight-weight group even.
NINFER_IQ_HD std::uint32_t ksign_byte(std::uint32_t s7) {
    return s7 | ((static_cast<std::uint32_t>(popcount32(s7)) & 1U) << 7);
}

// 2^(base - 134) of an admitted MXB3_BOOK64 base word in [8, 252]: a normal FP32 value.
NINFER_IQ_HD float mxb3_row_scale(std::uint32_t base) {
    const std::uint32_t bits = (base - 7U) << 23;
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#elif defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(float, bits);
#else
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
#endif
}

/** 2^(floor(base / 8) - 32) (1 + (base mod 8) / 8): bits (base + 760) << 20, always normal. */
NINFER_IQ_HD float vq4_row_scale(std::uint32_t base) {
    const std::uint32_t bits = (base + 760U) << 20;
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#elif defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(float, bits);
#else
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
#endif
}

// 0xFF in byte j of the result where bit j (j = 0..3) of `bits` is set, else 0x00.
NINFER_IQ_HD std::uint32_t sign_mask4(std::uint32_t bits) {
    // Byte j keeps bit j alone (0 or 2^j <= 8); adding 0x7F sets the byte's MSB iff the bit was
    // set, without a carry into the next byte.
    const std::uint32_t msb = (((bits & 0xFU) * 0x01010101U) & 0x08040201U) + 0x7F7F7F7FU;
    const std::uint32_t top = msb & 0x80808080U;
    return top | (top - (top >> 7)); // 0x80 -> 0xFF per byte; no byte borrows
}

// Bytes of `magnitudes` (each < 128) negated where `mask` bytes are 0xFF: ~v + 1 = -v per byte,
// and ~v + 1 <= 0xFF for v >= 1, so no carry crosses a byte.
NINFER_IQ_HD std::uint32_t apply_signs(std::uint32_t magnitudes, std::uint32_t mask) {
    return (magnitudes ^ mask) + (mask & 0x01010101U);
}

// A 3-bit field at bit `p` (p <= 93) of the 96-bit little-endian value {w[0], w[1], w[2]}.
NINFER_IQ_HD std::uint32_t bits3(const std::uint32_t (&w)[3], int p) {
    const int i     = p >> 5;
    const int shift = p & 31;
    std::uint32_t v = w[i] >> shift;
    if (shift > 29) { v |= w[i + 1] << (32 - shift); }
    return v & 7U;
}

NINFER_IQ_HD float silu(float z) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return z / (1.0F + expf(-z));
#else
    return z / (1.0F + std::exp(-z));
#endif
}

// h = SiLU(min(g, 10)) * clamp(u, -10, 10).
NINFER_IQ_HD float clamped_swiglu(float gate, float up) {
    const float g = gate < kSwigluLimit ? gate : kSwigluLimit;
    const float u = up < -kSwigluLimit ? -kSwigluLimit : (up > kSwigluLimit ? kSwigluLimit : up);
    return silu(g) * u;
}

// The A8 quantizer of one 32-value group with absolute maximum `amax`: scale = amax / 127 and
// code = rint(v / scale) (round to nearest even, |code| <= 127). A zero group has scale 0 and
// codes 0.
NINFER_IQ_HD float a8_scale(float amax) { return amax / 127.0F; }

NINFER_IQ_HD int a8_code(float v, float scale) {
    if (scale == 0.0F) { return 0; }
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const float q = rintf(v / scale);
#else
    const float q = std::nearbyint(v / scale);
#endif
    return static_cast<int>(q < -127.0F ? -127.0F : (q > 127.0F ? 127.0F : q));
}

} // namespace ninfer::ops::iq
