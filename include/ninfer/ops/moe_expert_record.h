#pragma once

// Routed-expert geometry, record constants and contribution storage profile shared by the CUDA and
// HIP sides: pure host constants with no device-runtime dependency. The byte layout itself is
// specified once, in "Routed-expert record" of ninfer/ops/moe_experts.h; these are the constants
// that layout names.

#include <cstdint>

namespace ninfer::ops {

/** Storage codec of a routed-expert record; bit 0 of the record's expert-table entry. */
enum class MoeExpertCodec : std::uint8_t {
    Nvfp4G16 = 0,
    F3G32    = 1,
};

// A record is a sequence of fixed-size chunk records, each covering 32 matrix rows and 128
// consecutive K; a chunk's byte size depends only on its codec.
inline constexpr std::int64_t kMoeChunkRows       = 32;
inline constexpr std::int64_t kMoeChunkK          = 128;
inline constexpr std::int64_t kMoeF3ChunkBytes    = 1664;
inline constexpr std::int64_t kMoeNvfp4ChunkBytes = 2304;
inline constexpr std::int64_t kMoeRecordAlignment = 256;

[[nodiscard]] constexpr std::int64_t moe_expert_chunk_bytes(MoeExpertCodec codec) {
    return codec == MoeExpertCodec::F3G32 ? kMoeF3ChunkBytes : kMoeNvfp4ChunkBytes;
}

/** Storage format of a geometry's shared expert. */
enum class MoeSharedCodec : std::uint8_t {
    // One NVFP4G16 record in the routed record layout (Flash-Next).
    Nvfp4Record = 0,
    // Three FP8_E4M3FN_ROW_BF16S RowScale weights, gate [I,H], up [I,H] and down [H,I]: row-major
    // E4M3FN codes and one BF16 multiplier per row (Qwen4).
    Fp8RowScale = 1,
};

/**
 * Routed-expert geometry of one registered target: the MoE layer shape every MoE Op (moe_route,
 * moe_experts and the expert-cache Ops) is instantiated for at compile time. Each Op selects its
 * instantiation from the validated operand shapes and rejects any other shape.
 *
 *   experts       routed experts per layer E (a multiple of 32)
 *   top_k         routed experts per token k (moe_route's selection, at most 32)
 *   hidden        hidden width H (a multiple of 128)
 *   intermediate  expert intermediate width I, routed and shared alike (a multiple of 128)
 *   control_rows  rows of the packed control projection moe_route reads: the E router rows, the
 *                 shared-expert gate row E, and zero rows padding the matrix to a 32-row multiple
 *   f3_records    whether routed records may use MoeExpertCodec::F3G32; without it every routed
 *                 record is NVFP4G16 and the F3 decode paths are not instantiated
 *   shared_codec  the shared expert's storage format (MoeSharedCodec)
 *
 * A record ("Routed-expert record" in ninfer/ops/moe_experts.h) holds the gate|up plane of
 * 2I/32 row tiles x H/128 K chunks and the down plane of H/32 row tiles x I/128 K chunks.
 */
struct MoeGeometry {
    std::int32_t experts;
    std::int32_t top_k;
    std::int32_t hidden;
    std::int32_t intermediate;
    std::int32_t control_rows;
    bool f3_records;
    MoeSharedCodec shared_codec;

    [[nodiscard]] constexpr std::int32_t shared_gate_row() const { return experts; }

    [[nodiscard]] constexpr std::int64_t gate_up_tiles() const {
        return 2 * std::int64_t{intermediate} / kMoeChunkRows;
    }

    [[nodiscard]] constexpr std::int64_t gate_up_k_chunks() const { return hidden / kMoeChunkK; }

    [[nodiscard]] constexpr std::int64_t down_tiles() const { return hidden / kMoeChunkRows; }

    [[nodiscard]] constexpr std::int64_t down_k_chunks() const { return intermediate / kMoeChunkK; }

    [[nodiscard]] constexpr std::int64_t gate_up_chunks() const {
        return gate_up_tiles() * gate_up_k_chunks();
    }

    [[nodiscard]] constexpr std::int64_t down_chunks() const {
        return down_tiles() * down_k_chunks();
    }

    [[nodiscard]] constexpr std::int64_t record_bytes(MoeExpertCodec codec) const {
        return (gate_up_chunks() + down_chunks()) * moe_expert_chunk_bytes(codec);
    }

    [[nodiscard]] constexpr bool operator==(const MoeGeometry&) const = default;
};

// Whether g satisfies MoeGeometry's divisibility and range requirements.
[[nodiscard]] constexpr bool moe_geometry_valid(const MoeGeometry& g) {
    return g.experts > 0 && g.experts % 32 == 0 && g.top_k >= 1 && g.top_k <= 32 &&
           g.top_k <= g.experts && g.hidden > 0 && g.hidden % kMoeChunkK == 0 &&
           g.intermediate > 0 && g.intermediate % kMoeChunkK == 0 && g.control_rows > g.experts &&
           g.control_rows % 32 == 0;
}

// The two registered geometries. Qwen3.8-Flash-Next: 512 experts, ten per token, H 2560, I 640,
// F3G32 and NVFP4G16 records (1,996,800 and 2,764,800 bytes), an NVFP4G16 shared record.
// Qwen4-35B-A3B: 256 experts, eight per token, H 2048, I 512, NVFP4G16 records only (1,769,472
// bytes), an FP8 row-scaled shared expert.
inline constexpr MoeGeometry kFlashNextMoe{
    512, 10, 2560, 640, 544, true, MoeSharedCodec::Nvfp4Record};
inline constexpr MoeGeometry kQwen4Moe{256, 8, 2048, 512, 288, false, MoeSharedCodec::Fp8RowScale};
static_assert(moe_geometry_valid(kFlashNextMoe) && moe_geometry_valid(kQwen4Moe));
static_assert(kFlashNextMoe.record_bytes(MoeExpertCodec::F3G32) == 1996800 &&
              kFlashNextMoe.record_bytes(MoeExpertCodec::Nvfp4G16) == 2764800);
static_assert(kQwen4Moe.record_bytes(MoeExpertCodec::Nvfp4G16) == 1769472);

// The Flash-Next geometry as flat constants, the spelling of the R9700 expert helper (HIP), which
// is Flash-Next only. The Qwen4-family runtime takes its leaf's geometry instead.
inline constexpr std::int32_t kMoeHidden        = kFlashNextMoe.hidden;
inline constexpr std::int32_t kMoeIntermediate  = kFlashNextMoe.intermediate;
inline constexpr std::int64_t kMoeGateUpChunks  = kFlashNextMoe.gate_up_chunks(); // 40 x 20
inline constexpr std::int64_t kMoeDownChunks    = kFlashNextMoe.down_chunks();    // 80 x 5
inline constexpr std::int64_t kMoeF3RecordBytes = kFlashNextMoe.record_bytes(MoeExpertCodec::F3G32);
inline constexpr std::int64_t kMoeNvfp4RecordBytes =
    kFlashNextMoe.record_bytes(MoeExpertCodec::Nvfp4G16);

// Flash-Next record bytes of a codec.
[[nodiscard]] constexpr std::int64_t moe_expert_record_bytes(MoeExpertCodec codec) {
    return kFlashNextMoe.record_bytes(codec);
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
