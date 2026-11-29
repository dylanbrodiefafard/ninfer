#pragma once

// Routed-expert record geometry and contribution storage profile shared by the CUDA and HIP sides:
// pure host constants with no device-runtime dependency. The byte layout itself is specified once,
// in "Routed-expert record" of ninfer/ops/moe_experts.h; these are the constants that layout names.

#include <cstdint>

namespace ninfer::ops {

// Qwen3.8-Flash-Next expert geometry: hidden width H and intermediate width I.
inline constexpr std::int32_t kMoeHidden       = 2560;
inline constexpr std::int32_t kMoeIntermediate = 640;

/** Storage codec of a routed-expert record; bit 0 of the record's expert-table entry. */
enum class MoeExpertCodec : std::uint8_t {
    Nvfp4G16 = 0,
    F3G32    = 1,
};

// A record is a sequence of fixed-size chunk records, each covering 32 matrix rows and 128
// consecutive K.
inline constexpr std::int64_t kMoeGateUpChunks    = 800; // 40 row tiles x 20 K chunks
inline constexpr std::int64_t kMoeDownChunks      = 400; // 80 row tiles x 5 K chunks
inline constexpr std::int64_t kMoeF3ChunkBytes    = 1664;
inline constexpr std::int64_t kMoeNvfp4ChunkBytes = 2304;
inline constexpr std::int64_t kMoeRecordAlignment = 256;
inline constexpr std::int64_t kMoeF3RecordBytes =
    (kMoeGateUpChunks + kMoeDownChunks) * kMoeF3ChunkBytes;
inline constexpr std::int64_t kMoeNvfp4RecordBytes =
    (kMoeGateUpChunks + kMoeDownChunks) * kMoeNvfp4ChunkBytes;
static_assert(kMoeF3RecordBytes == 1996800 && kMoeNvfp4RecordBytes == 2764800);

[[nodiscard]] constexpr std::int64_t moe_expert_chunk_bytes(MoeExpertCodec codec) {
    return codec == MoeExpertCodec::F3G32 ? kMoeF3ChunkBytes : kMoeNvfp4ChunkBytes;
}

[[nodiscard]] constexpr std::int64_t moe_expert_record_bytes(MoeExpertCodec codec) {
    return codec == MoeExpertCodec::F3G32 ? kMoeF3RecordBytes : kMoeNvfp4RecordBytes;
}

/**
 * Per-route contribution storage: one implementation profile of every routed-expert Op on both
 * cards (moe_experts and moe_experts_local_partial on the RTX 5090, moe_helper_experts on the
 * R9700), not a semantic boundary. Each route's contribution w_j E_{e_j}(x_t) (on the 5090 also the
 * shared expert's) is computed in FP32. A call of at most kMoeFp32ContributionMaxTokens tokens
 * (decode rounds and verification rounds of up to 48 columns, the helper's persistent route)
 * keeps it in FP32. A wider call (a verification round of 49 to 96 columns or a prefill sub-chunk)
 * stores it rounded once to BF16 (round to nearest even; relative error at most 2^-8, about 1.5e-3
 * relative RMS per contribution). Either way a
 * token's contributions are summed in FP32 in slot order, so a token's output depends only on its
 * own inputs. The Ops' FP64-oracle criteria cover both storages unchanged.
 */
inline constexpr std::int32_t kMoeFp32ContributionMaxTokens = 48;

// Whether a routed-expert call over `tokens` tokens stores BF16 per-route contributions.
[[nodiscard]] constexpr bool moe_bf16_contributions(std::int32_t tokens) {
    return tokens > kMoeFp32ContributionMaxTokens;
}

} // namespace ninfer::ops
