#pragma once

// Registered FP8_E4M3FN_G32_UE8M0 (MXFP8) Linear problems and their A16 schedules.

#include "ops/linear/fp8/fp8_config.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {

// Mistral 5 Nano (hidden 3072) projections. The GDP and sparse-attention input parents are plain
// Linear problems whose outputs the mixers read in place: q|k|v [16896] feeds the convolution,
// z|a|b [1632] the gating and output norm, and k|v [512] the KV append (the indexer query has the
// same shape). The 805-million-element vocabulary head stays below 2^31 elements.
using Mxfp8LatentDownGeometry = Fp8Geometry<768, 3072>;    // routed_expert_down_proj
using Mxfp8LatentUpGeometry   = Fp8Geometry<3072, 768>;    // routed_expert_up_proj
using Mxfp8SharedUpGeometry   = Fp8Geometry<4096, 3072>;   // shared-expert w1
using Mxfp8SharedDownGeometry = Fp8Geometry<3072, 4096>;   // shared-expert w2, attention wo
using Mxfp8DenseUpGeometry    = Fp8Geometry<12288, 3072>;  // dense FFN w1
using Mxfp8DenseDownGeometry  = Fp8Geometry<3072, 12288>;  // dense FFN w2
using Mxfp8GdpOutGeometry     = Fp8Geometry<3072, 1536>;   // GDP wo
using Mxfp8MtpProjectGeometry = Fp8Geometry<3072, 6144>;   // mtp_linear
using Mxfp8GdpQkvGeometry     = Fp8Geometry<16896, 3072>;  // GDP wq|wk|wv
using Mxfp8GdpGateGeometry    = Fp8Geometry<1632, 3072>;   // GDP wo_gate|w_decay|w_beta
using Mxfp8KeyValueGeometry   = Fp8Geometry<512, 3072>;    // attention wk|wv, indexer wq_b
using Mxfp8VocabularyGeometry = Fp8Geometry<262144, 3072>; // output head

enum class Mxfp8Problem : std::uint8_t {
    LatentDown,
    LatentUp,
    SharedUp,
    SharedDown,
    DenseUp,
    DenseDown,
    GdpOut,
    MtpProject,
    GdpQkv,
    GdpGate,
    KeyValue,
    Vocabulary,
};

template <class Geometry>
[[nodiscard]] constexpr bool is_mxfp8_geometry(std::int32_t output_rows, std::int32_t input_rows) {
    return output_rows == Geometry::kOutputRows && input_rows == Geometry::kInputRows;
}

[[nodiscard]] inline constexpr bool is_mxfp8_linear_problem(std::int32_t output_rows,
                                                            std::int32_t input_rows) {
    return is_mxfp8_geometry<Mxfp8LatentDownGeometry>(output_rows, input_rows) ||
           is_mxfp8_geometry<Mxfp8LatentUpGeometry>(output_rows, input_rows) ||
           is_mxfp8_geometry<Mxfp8SharedUpGeometry>(output_rows, input_rows) ||
           is_mxfp8_geometry<Mxfp8SharedDownGeometry>(output_rows, input_rows) ||
           is_mxfp8_geometry<Mxfp8DenseUpGeometry>(output_rows, input_rows) ||
           is_mxfp8_geometry<Mxfp8DenseDownGeometry>(output_rows, input_rows) ||
           is_mxfp8_geometry<Mxfp8GdpOutGeometry>(output_rows, input_rows) ||
           is_mxfp8_geometry<Mxfp8MtpProjectGeometry>(output_rows, input_rows) ||
           is_mxfp8_geometry<Mxfp8GdpQkvGeometry>(output_rows, input_rows) ||
           is_mxfp8_geometry<Mxfp8GdpGateGeometry>(output_rows, input_rows) ||
           is_mxfp8_geometry<Mxfp8KeyValueGeometry>(output_rows, input_rows) ||
           is_mxfp8_geometry<Mxfp8VocabularyGeometry>(output_rows, input_rows);
}

[[nodiscard]] inline Mxfp8Problem resolve_mxfp8_problem(std::int32_t output_rows,
                                                        std::int32_t input_rows) {
    if (is_mxfp8_geometry<Mxfp8LatentDownGeometry>(output_rows, input_rows)) {
        return Mxfp8Problem::LatentDown;
    }
    if (is_mxfp8_geometry<Mxfp8LatentUpGeometry>(output_rows, input_rows)) {
        return Mxfp8Problem::LatentUp;
    }
    if (is_mxfp8_geometry<Mxfp8SharedUpGeometry>(output_rows, input_rows)) {
        return Mxfp8Problem::SharedUp;
    }
    if (is_mxfp8_geometry<Mxfp8SharedDownGeometry>(output_rows, input_rows)) {
        return Mxfp8Problem::SharedDown;
    }
    if (is_mxfp8_geometry<Mxfp8DenseUpGeometry>(output_rows, input_rows)) {
        return Mxfp8Problem::DenseUp;
    }
    if (is_mxfp8_geometry<Mxfp8DenseDownGeometry>(output_rows, input_rows)) {
        return Mxfp8Problem::DenseDown;
    }
    if (is_mxfp8_geometry<Mxfp8GdpOutGeometry>(output_rows, input_rows)) {
        return Mxfp8Problem::GdpOut;
    }
    if (is_mxfp8_geometry<Mxfp8MtpProjectGeometry>(output_rows, input_rows)) {
        return Mxfp8Problem::MtpProject;
    }
    if (is_mxfp8_geometry<Mxfp8GdpQkvGeometry>(output_rows, input_rows)) {
        return Mxfp8Problem::GdpQkv;
    }
    if (is_mxfp8_geometry<Mxfp8GdpGateGeometry>(output_rows, input_rows)) {
        return Mxfp8Problem::GdpGate;
    }
    if (is_mxfp8_geometry<Mxfp8KeyValueGeometry>(output_rows, input_rows)) {
        return Mxfp8Problem::KeyValue;
    }
    if (is_mxfp8_geometry<Mxfp8VocabularyGeometry>(output_rows, input_rows)) {
        return Mxfp8Problem::Vocabulary;
    }
    throw std::invalid_argument("unsupported MXFP8 problem");
}

// Widest T of the small-T MMA tile; wider T runs consecutive tiles through
// kMxfp8SlicedSmallMaxTokens, then the A16 GEMM.
inline constexpr std::int32_t kMxfp8SmallMmaMaxTokens    = 48;
inline constexpr std::int32_t kMxfp8SlicedSmallMaxTokens = 2 * kMxfp8SmallMmaMaxTokens;
inline constexpr std::int32_t kMxfp8NarrowGemmMaxTokens  = 384;

// Small-T MMA tiers of the vocabulary heads (fp8_config.h), with the widest K-warp count whose
// group divides K: sixteen warps (1024 columns) for K a multiple of 1024, eight (512) for
// K=1536, four (256) for K=768. The tiers are the vocabulary heads' measured ones; the Nano
// problems take them without their own measurement.
template <class Geometry, int TileTokens>
struct Mxfp8A16SmallTMmaSchedule {
    static constexpr int kWidestKWarps = (Geometry::kInputRows % (16 * 64)) == 0  ? 16
                                         : (Geometry::kInputRows % (8 * 64)) == 0 ? 8
                                                                                  : 4;
    static constexpr int kTierKWarps   = TileTokens <= 8 ? 16 : (TileTokens <= 24 ? 8 : 4);
    static constexpr int kKWarps       = kTierKWarps < kWidestKWarps ? kTierKWarps : kWidestKWarps;
    using Type = Fp8A16SmallTMmaSchedule<kKWarps, TileTokens, kKWarps == 16 ? 1 : 2>;
    static_assert((Geometry::kInputRows % Type::kGroupK) == 0);
};

} // namespace ninfer::ops::detail
