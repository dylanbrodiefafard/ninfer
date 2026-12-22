#pragma once

// Fixed DeepSeek-V4.1-Flash text-model geometry and layer roles
// (docs/maintainer/deepseek-v4.1-flash-artifact.md Section 2; the converter requires the GGUF to
// carry exactly these values). The Op headers own the geometry their contracts fix; this header
// names the model-level composition and re-states nothing an Op already declares.

#include "ninfer/ops/dspark_draft_sample.h"
#include "ninfer/ops/engram.h"
#include "ninfer/ops/iq_clamped_experts.h"
#include "ninfer/ops/iq_expert_record.h"
#include "ninfer/ops/mhc.h"
#include "ninfer/ops/sparse_mqa.h"
#include "ninfer/types.h"

#include <array>
#include <cstdint>
#include <string_view>

namespace ninfer::targets::deepseek_v4_1_flash {

// The registered checkpoint identity (the artifact's model and weights ids).
inline constexpr std::string_view kModelId   = "deepseek-v4.1-flash";
inline constexpr std::string_view kWeightsId = "gsq-rco-coder";

inline constexpr std::int32_t kHidden = ops::kMhcWidth;
inline constexpr std::int32_t kLayers = 40;
inline constexpr std::int32_t kVocab  = 129280;

inline constexpr float kRmsEpsilon = 1.0e-20F;

// Attention: 64 query heads of 512 over one shared KV head; q_lora 1280; the output projection is
// 8 groups of rank 1024 over 8 x 4096 attention values.
inline constexpr std::int32_t kQueryRank = 1280;
inline constexpr std::int32_t kQueryDim  = ops::kSparseMqaHeads * ops::kSparseMqaHeadDim; // 32768
inline constexpr std::int32_t kKvDim     = ops::kSparseMqaHeadDim;                        // 512
inline constexpr std::int32_t kOutputGroups  = 8;
inline constexpr std::int32_t kOutputRank    = 1024;
inline constexpr std::int32_t kOutputLatent  = kOutputGroups * kOutputRank; // 8192
inline constexpr std::int32_t kIndexDim      = 128;
inline constexpr std::int32_t kIndexQueryDim = ops::kIndexHeads * kIndexDim; // 4096

// Experts: 192 routed experts of intermediate 2304 (6 per token, weights scaled by 1.5) and one
// shared expert of the same width.
inline constexpr std::int32_t kExperts      = ops::kIqCoreExpertsPerLayer;
inline constexpr std::int32_t kRoutes       = ops::kIqExpertRoutesPerToken;
inline constexpr std::int32_t kIntermediate = ops::kIqExpertIntermediate;
inline constexpr float kRouteScale          = 1.5F;
// Magnitude limit of a helper's partial, 2^30 as BF16 bits (ops::PartialCheck). Each clamped SwiGLU
// value is at most 100, so with a layer's route weights summing to kRouteScale a partial is at most
// kRouteScale * 100 * kIntermediate = 345,600 times the largest down-projection weight: only a
// weight above 3,100 could reach the limit. A flipped top exponent bit of a value in [2^-97, 1)
// exceeds it.
inline constexpr std::uint16_t kPartialMagnitudeLimit = (127 + 30) << 7;

// Engram: injected before the mixer read of layers 1 and 14; projection [25600, 6144] (four
// per-copy keys and one value of 5120).
inline constexpr std::array<std::int32_t, 2> kEngramLayerIds{1, 14};
inline constexpr std::int32_t kEngramOutputs = (ops::kMhcCopies + 1) * kHidden;
// Bytes of one column's 24 rows of one Engram layer.
inline constexpr std::int32_t kEngramColumnBytes = ops::kEngramRowsPerColumn * ops::kEngramRowBytes;

// Compression ratio of each layer's attention: 0 (window only) for layers 0 and 1, 2 for 2..19,
// 1 for 20..39.
[[nodiscard]] constexpr std::int32_t compress_ratio(std::int32_t layer) {
    return layer < 2 ? 0 : (layer < 20 ? 2 : 1);
}

// Layers that compute and publish compressed KV and index keys, and the index layers, which select
// rows of the latest source; layer 20 also selects the candidate pool that layers 24..36 rank in.
inline constexpr std::array<std::int32_t, 4> kKvSourceLayers{2, 8, 14, 20};
inline constexpr std::array<std::int32_t, 8> kIndexLayers{2, 8, 14, 20, 24, 28, 32, 36};
inline constexpr std::int32_t kCandidateLayer = 20;
inline constexpr std::int32_t kKvSources      = static_cast<std::int32_t>(kKvSourceLayers.size());
// The ratio-2 sources keep a pending half-group per lane.
inline constexpr std::int32_t kPendingSources = 3;

// Index into kKvSourceLayers of the source a compressed layer reads (the latest source at or
// before it); -1 for the window-only layers.
[[nodiscard]] constexpr std::int32_t kv_source_index(std::int32_t layer) {
    std::int32_t index = -1;
    for (std::int32_t s = 0; s < kKvSources; ++s) {
        if (kKvSourceLayers[static_cast<std::size_t>(s)] <= layer && compress_ratio(layer) != 0) {
            index = s;
        }
    }
    return index;
}

[[nodiscard]] constexpr bool is_kv_source(std::int32_t layer) {
    for (const std::int32_t l : kKvSourceLayers) {
        if (l == layer) { return true; }
    }
    return false;
}

[[nodiscard]] constexpr bool is_index_layer(std::int32_t layer) {
    for (const std::int32_t l : kIndexLayers) {
        if (l == layer) { return true; }
    }
    return false;
}

// Index into kEngramLayerIds, or -1.
[[nodiscard]] constexpr std::int32_t engram_index(std::int32_t layer) {
    for (std::int32_t e = 0; e < static_cast<std::int32_t>(kEngramLayerIds.size()); ++e) {
        if (kEngramLayerIds[static_cast<std::size_t>(e)] == layer) { return e; }
    }
    return -1;
}

[[nodiscard]] constexpr ops::TailRope tail_rope(std::int32_t layer) {
    return compress_ratio(layer) == 0 ? ops::TailRope::Theta10000
                                      : ops::TailRope::Theta160000Yarn16;
}

[[nodiscard]] constexpr ops::IndexSelectMode index_mode(std::int32_t layer) {
    if (layer == kCandidateLayer) { return ops::IndexSelectMode::FullWithPool; }
    return layer > kCandidateLayer ? ops::IndexSelectMode::PoolMasked : ops::IndexSelectMode::Full;
}

// Causal encoder-decoder split ([TR] Section 2.2): layers 0..19 are the encoder and layers 20..39
// the decoder, whose global KV (layer 20's compressed rows and index keys, which layers 21..39
// reuse) is projected from layer 20's attention input: the residual entering layer 20 read with
// layer 19's FFN pre mix, both encoder outputs. Decoder bounded replay
// ([TR] Section 3.2.2) runs the decoder only over the last kReplayTokens prompt positions (one
// sliding window), their windows truncated at the first of them.
inline constexpr std::int32_t kDecoderFirstLayer = 20;
inline constexpr std::int32_t kReplayTokens      = ops::kSparseMqaWindow;
// The decoder's only KV source is layer 20 (ratio 1, no pending half-group) and both Engram
// layers lie in the encoder, so a decoder pass carries no compressor or Engram state.
static_assert(kDecoderFirstLayer == kCandidateLayer &&
              kKvSourceLayers[kPendingSources] == kDecoderFirstLayer &&
              compress_ratio(kDecoderFirstLayer) == 1 &&
              kEngramLayerIds.back() < kDecoderFirstLayer);

// Compressed rows of one 64-position page for a source of `ratio`.
[[nodiscard]] constexpr std::int32_t compressed_rows_per_page(std::int32_t ratio) {
    return ops::kCompressedPageTokens / ratio;
}

static_assert(kv_source_index(1) == -1 && kv_source_index(2) == 0 && kv_source_index(19) == 2 &&
              kv_source_index(20) == 3 && kv_source_index(39) == 3);
static_assert(compress_ratio(kKvSourceLayers[kPendingSources]) == 1 &&
              compress_ratio(kKvSourceLayers[kPendingSources - 1]) == 2);
static_assert(ops::kEngramInput == 6144 && kEngramOutputs == 25600);

// The routed-expert codec pair (gate|up, down) of every layer, as the GGUF quantized them
// (docs/maintainer/deepseek-v4.1-flash-artifact.md Section 6); the binder requires exactly these.
[[nodiscard]] constexpr ops::IqExpertCodecPair expert_codecs(std::int32_t layer) {
    using C = ops::IqExpertCodec;
    switch (layer) {
    case 7:
    case 8:
        return {C::Iq1M, C::Iq2Xxs};
    case 11:
    case 12:
    case 15:
    case 24:
    case 29:
    case 31:
    case 32:
    case 36:
    case 37:
        return {C::Iq2Xxs, C::Iq1M};
    case 10:
    case 18:
    case 22:
    case 25:
    case 28:
        return {C::Iq2Xxs, C::Iq2Xxs};
    case 17:
    case 19:
    case 27:
    case 34:
    case 35:
        return {C::Iq2Xs, C::Iq1M};
    case 23:
    case 26:
    case 33:
        return {C::Iq2Xxs, C::Iq2Xs};
    case 38:
        return {C::Iq2Xs, C::Iq2Xxs};
    case 39:
        return {C::Iq2Xs, C::Iq2Xs};
    default:
        return {C::Iq1M, C::Iq1M};
    }
}

// The DSpark drafter companion (docs/maintainer/deepseek-v4.1-flash-artifact.md Section 10;
// plans/deepseek-v4.1-flash.md Section 3): three V4.1 blocks over a five-column draft block, fed
// by the mean of the four residual copies entering target layers 37, 38 and 39 (the features,
// FP32 [3 x 5120] per position), each block attending over its own 128-row ring of projected
// features. The drafter's routed experts are the 64 kept of 128 per stage, top 3.
inline constexpr std::int32_t kDsparkStages       = 3;
inline constexpr std::int32_t kDsparkFirstFeature = 37;
inline constexpr std::int32_t kDsparkFeatureWidth = kDsparkStages * kHidden; // 15360
inline constexpr std::int32_t kDsparkExperts      = ops::kDsparkExpertsPerStage;
inline constexpr std::int32_t kDsparkRoutes       = ops::kDsparkExpertRoutesPerToken;
inline constexpr std::int32_t kDsparkBlock        = ops::kDsparkBlock;
inline constexpr std::int32_t kDsparkNoiseToken   = 128799;
static_assert(kDsparkFirstFeature + kDsparkStages == kLayers);

// The model's context (YaRN factor 16 over 65,536 positions); the state Ops admit positions
// below 2^24.
inline constexpr std::int32_t kMaxContext    = 1'048'576;
inline constexpr std::int32_t kMaxLanes      = 16;
inline constexpr std::int32_t kMaxKvCapacity = 3'000'000;
static_assert(kMaxKvCapacity % ops::kCompressedPageTokens == 0);
inline constexpr std::int32_t kMaxKvPages = kMaxKvCapacity / ops::kCompressedPageTokens;

[[nodiscard]] constexpr std::uint64_t pages_for(std::uint64_t tokens) noexcept {
    return tokens / ops::kCompressedPageTokens + (tokens % ops::kCompressedPageTokens != 0);
}

// Auto funds a complete context on each lane; partial last pages cannot be shared between lanes.
[[nodiscard]] constexpr std::uint64_t kv_capacity_pages(const EngineOptions& options) noexcept {
    return options.kv_capacity.mode == KvCapacityMode::Automatic
               ? options.max_concurrency * pages_for(options.max_context)
               : pages_for(options.kv_capacity.explicit_tokens);
}

// The prefill sub-chunk bound: the widest forward the workspace and the expert Op admit.
inline constexpr std::int32_t kMaxForwardTokens = ops::kIqExpertsMaxTokens;

// The largest and default prompt tokens of one prefill step, between which the Engine may run other
// lanes' decode rounds. A smaller step must be a multiple of the prefill chunk.
inline constexpr std::int32_t kMaxPrefillStep = 16384;

[[nodiscard]] constexpr bool valid_prefill_step(std::uint32_t step, std::uint32_t chunk) noexcept {
    constexpr auto kMax = static_cast<std::uint32_t>(kMaxPrefillStep);
    return step == kMax || (step != 0 && step < kMax && chunk != 0 && step % chunk == 0);
}

} // namespace ninfer::targets::deepseek_v4_1_flash
