#pragma once

// Routed-expert geometry, record constants and contribution storage profile shared by the CUDA and
// HIP sides: pure host constants with no device-runtime dependency. The byte layout itself is
// specified once, in "Routed-expert record" of ninfer/ops/moe_experts.h; these are the constants
// that layout names.

#include <cstdint>

namespace ninfer::ops {

/**
 * Storage codec of a routed-expert record. At a geometry whose records mix codecs
 * (MoeRecordCodecs::Nvfp4G16OrF3G32) bit 0 of the record's expert-table entry is its codec
 * (0 Nvfp4G16, 1 F3G32); at every other geometry bit 0 is clear and the geometry fixes the codec.
 */
enum class MoeExpertCodec : std::uint8_t {
    Nvfp4G16 = 0,
    F3G32    = 1,
    Mxfp4G32 = 2,
};

// A record is a sequence of fixed-size chunk records, each covering 32 matrix rows and 128
// consecutive K; a chunk's byte size depends only on its codec.
inline constexpr std::int64_t kMoeChunkRows       = 32;
inline constexpr std::int64_t kMoeChunkK          = 128;
inline constexpr std::int64_t kMoeF3ChunkBytes    = 1664;
inline constexpr std::int64_t kMoeNvfp4ChunkBytes = 2304;
inline constexpr std::int64_t kMoeMxfp4ChunkBytes = 2176;
// Rows that one group of code words of an MXFP4G32 down plane covers.
inline constexpr std::int64_t kMoeColumnGroupRows = 128;
inline constexpr std::int64_t kMoeRecordAlignment = 256;

[[nodiscard]] constexpr std::int64_t moe_expert_chunk_bytes(MoeExpertCodec codec) {
    switch (codec) {
    case MoeExpertCodec::F3G32:
        return kMoeF3ChunkBytes;
    case MoeExpertCodec::Mxfp4G32:
        return kMoeMxfp4ChunkBytes;
    case MoeExpertCodec::Nvfp4G16:
        break;
    }
    return kMoeNvfp4ChunkBytes;
}

/** The routed-record codecs of a geometry. */
enum class MoeRecordCodecs : std::uint8_t {
    Nvfp4G16,        // every record NVFP4G16 (Qwen4)
    Nvfp4G16OrF3G32, // each record NVFP4G16 or F3G32 by its table entry's bit 0 (Flash-Next)
    Mxfp4G32,        // every record MXFP4G32 (Mistral 5 Nano)
};

/**
 * The expert function of a geometry, E(x) for one routed or shared expert:
 *
 *   SwiGlu        E(x) = D (SiLU(G x) * U x)      SiLU(z) = z / (1 + exp(-z)), * elementwise
 *   ClampedRelu2  E(x) = D act(U x)               act(h) = max(0, 16 tanh(h / 16))^2, elementwise
 *
 * A ClampedRelu2 expert has no gate matrix G.
 */
enum class MoeExpertActivation : std::uint8_t { SwiGlu, ClampedRelu2 };

/** Storage format of a geometry's shared expert. */
enum class MoeSharedCodec : std::uint8_t {
    // One NVFP4G16 record in the routed record layout (Flash-Next).
    Nvfp4Record = 0,
    // Three FP8_E4M3FN_ROW_BF16S RowScale weights, gate [I,H], up [I,H] and down [H,I]: row-major
    // E4M3FN codes and one BF16 multiplier per row (Qwen4).
    Fp8RowScale = 1,
    // No shared expert in the MoE Ops (Mistral 5 Nano, whose shared expert reads the full-width
    // residual and runs as MXFP8 Linear projections outside them).
    None = 2,
};

// The rule moe_route applies to a geometry's router logits ("Op: moe_route" in
// ninfer/ops/moe_route.h).
enum class MoeRoutingRule : std::uint8_t {
    // Softmax over the E logits; the k most probable, renormalized to sum 1 (Flash-Next, Qwen4).
    Softmax = 0,
    // Sigmoid scores; the k of largest score plus a per-expert load-balancing bias, their unbiased
    // scores renormalized and multiplied by routed_scale (Mistral 5 Nano).
    BiasedSigmoid = 1,
};

/**
 * Routed-expert geometry of one registered target: the MoE layer shape every MoE Op (moe_route,
 * moe_experts and the expert-cache Ops) is instantiated for at compile time. Each Op selects its
 * instantiation from the validated operand shapes and rejects any other shape.
 *
 *   experts        routed experts per layer E (a multiple of 32)
 *   top_k          routed experts per token k (moe_route's selection, at most 32)
 *   hidden         expert input and output width H (a multiple of 128)
 *   intermediate   expert intermediate width I, routed and shared alike (a multiple of 128)
 *   control_rows   rows of the packed control projection moe_route reads: the E router rows,
 *                  with a shared expert its gate row E, and zero rows padding the matrix to a
 *                  32-row multiple
 *   routing        moe_route's rule (MoeRoutingRule)
 *   routed_scale   the BiasedSigmoid rule's weight multiplier; 1 under Softmax
 *   record_codecs  the routed records' codecs (MoeRecordCodecs); the decode paths of other codecs
 *                  are not instantiated
 *   activation     the expert function (MoeExpertActivation)
 *   shared_codec   the shared expert's storage format, or None (MoeSharedCodec)
 *
 * A record ("Routed-expert record" in ninfer/ops/moe_experts.h) holds the gate|up plane of
 * gate_up_tiles() row tiles (2I/32 with a gate matrix, I/32 without) x H/128 K chunks and the down
 * plane of H/32 row tiles x I/128 K chunks.
 */
struct MoeGeometry {
    std::int32_t experts;
    std::int32_t top_k;
    std::int32_t hidden;
    std::int32_t intermediate;
    std::int32_t control_rows;
    MoeRecordCodecs record_codecs;
    MoeExpertActivation activation;
    MoeSharedCodec shared_codec;
    MoeRoutingRule routing;
    float routed_scale;

    [[nodiscard]] constexpr bool f3_records() const {
        return record_codecs == MoeRecordCodecs::Nvfp4G16OrF3G32;
    }

    // The codec of a record whose expert-table entry has bit 0 clear: every record's codec except
    // the F3G32 records of a mixed geometry.
    [[nodiscard]] constexpr MoeExpertCodec base_codec() const {
        return record_codecs == MoeRecordCodecs::Mxfp4G32 ? MoeExpertCodec::Mxfp4G32
                                                          : MoeExpertCodec::Nvfp4G16;
    }

    [[nodiscard]] constexpr bool gated() const { return activation == MoeExpertActivation::SwiGlu; }

    [[nodiscard]] constexpr bool has_shared_expert() const {
        return shared_codec != MoeSharedCodec::None;
    }

    [[nodiscard]] constexpr std::int32_t shared_gate_row() const { return experts; }

    [[nodiscard]] constexpr std::int64_t gate_up_tiles() const {
        return (gated() ? 2 : 1) * std::int64_t{intermediate} / kMoeChunkRows;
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
           g.intermediate > 0 && g.intermediate % kMoeChunkK == 0 &&
           g.control_rows >= g.experts + (g.has_shared_expert() ? 1 : 0) &&
           g.control_rows % 32 == 0 &&
           (g.routing == MoeRoutingRule::Softmax ? g.routed_scale == 1.0F : g.routed_scale > 0.0F);
}

// The three registered geometries. Qwen3.8-Flash-Next: 512 experts, ten per token, H 2560, I 640,
// F3G32 and NVFP4G16 SwiGLU records (1,996,800 and 2,764,800 bytes), an NVFP4G16 shared record,
// softmax routing. Qwen4-35B-A3B: 256 experts, eight per token, H 2048, I 512, NVFP4G16 SwiGLU
// records only (1,769,472 bytes), an FP8 row-scaled shared expert, softmax routing. Mistral 5
// Nano: 512 experts, ten per token over the 768-wide latent (H 768, I 4096), MXFP4G32
// clamped-ReLU² records (3,342,336 bytes, the checkpoint's bytes rearranged), no shared expert;
// its 512 control rows are the router's (logits of the 3072-wide residual), routed by biased
// sigmoid with routed_scale 3.16.
inline constexpr MoeGeometry kFlashNextMoe{512,
                                           10,
                                           2560,
                                           640,
                                           544,
                                           MoeRecordCodecs::Nvfp4G16OrF3G32,
                                           MoeExpertActivation::SwiGlu,
                                           MoeSharedCodec::Nvfp4Record,
                                           MoeRoutingRule::Softmax,
                                           1.0F};
inline constexpr MoeGeometry kQwen4Moe{256,
                                       8,
                                       2048,
                                       512,
                                       288,
                                       MoeRecordCodecs::Nvfp4G16,
                                       MoeExpertActivation::SwiGlu,
                                       MoeSharedCodec::Fp8RowScale,
                                       MoeRoutingRule::Softmax,
                                       1.0F};
inline constexpr MoeGeometry kNanoMoe{512,
                                      10,
                                      768,
                                      4096,
                                      512,
                                      MoeRecordCodecs::Mxfp4G32,
                                      MoeExpertActivation::ClampedRelu2,
                                      MoeSharedCodec::None,
                                      MoeRoutingRule::BiasedSigmoid,
                                      3.16F};
static_assert(moe_geometry_valid(kFlashNextMoe) && moe_geometry_valid(kQwen4Moe) &&
              moe_geometry_valid(kNanoMoe));
static_assert(kFlashNextMoe.record_bytes(MoeExpertCodec::F3G32) == 1996800 &&
              kFlashNextMoe.record_bytes(MoeExpertCodec::Nvfp4G16) == 2764800);
static_assert(kQwen4Moe.record_bytes(MoeExpertCodec::Nvfp4G16) == 1769472);
static_assert(kNanoMoe.record_bytes(MoeExpertCodec::Mxfp4G32) == 3342336);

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
