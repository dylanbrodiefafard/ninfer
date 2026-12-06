#pragma once

// Qwen4-family text-model composition over the leaf's Geometry (leaf.h): the constants every
// family runtime file names, derived from the Op geometries the leaf selects and from its
// model-level values. The family facts shared by every leaf (layer pattern, head widths, the PLE
// layer, the drafter's depth and chain bound) are stated here once.

#include "targets/qwen4/impl/leaf.h"

#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/hyper_connection.h"
#include "ninfer/ops/moe_expert_record.h"
#include "ninfer/ops/ple.h"
#include "ninfer/ops/qsa.h"
#include "ninfer/ops/swa.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

// The Op geometries of this leaf.
inline constexpr ops::HyperConnectionGeometry kHyperConnection = Geometry::hyper_connection;
inline constexpr ops::MoeGeometry kMoe                         = Geometry::moe;
inline constexpr ops::PleGeometry kPle                         = Geometry::ple;
inline constexpr ops::QsaGeometry kQsa                         = Geometry::qsa;
inline constexpr ops::GdnInputGeometry kGdnInput               = Geometry::gdn_input;
inline constexpr ops::SwaGeometry kDflashSwa                   = Geometry::dflash_attention;

inline constexpr std::int32_t kHidden = kHyperConnection.hidden;
inline constexpr std::int32_t kLayers = Geometry::layers;
// Concurrent requests (lanes) one Program serves at most: the batched GDN, PLE and QSA Ops'
// row limit.
inline constexpr std::int32_t kMaxLanes = 12;
// Rows of the untied embedding and vocabulary head.
inline constexpr std::int32_t kVocabRows = Geometry::vocab_rows;
// Token ids the tokenizer defines, [0, kTokenDomain): sampling, greedy selection and log
// probabilities range over these rows only; head rows [kTokenDomain, kVocabRows) are padding.
inline constexpr std::int32_t kTokenDomain = Geometry::token_domain;
// U32 words of a token-eligibility bitset over the token domain (bit v of word v / 32).
inline constexpr std::int32_t kAllowedTokenWords = (kTokenDomain + 31) / 32;
inline constexpr float kRmsEpsilon               = 1.0e-6F;

// Every fourth layer (3, 7, 11, ...) is a QSA attention layer; the others are Gated DeltaNet.
inline constexpr std::int32_t kAttentionInterval = 4;
inline constexpr std::int32_t kQsaLayers         = kLayers / kAttentionInterval;
inline constexpr std::int32_t kGdnLayers         = kLayers - kQsaLayers;
static_assert(kLayers % kAttentionInterval == 0);

[[nodiscard]] constexpr bool is_qsa_layer(std::int32_t layer) {
    return layer % kAttentionInterval == kAttentionInterval - 1;
}

// Index of a QSA layer among the QSA layers.
[[nodiscard]] constexpr std::int32_t qsa_index(std::int32_t layer) {
    return layer / kAttentionInterval;
}

// Index of a GDN layer among the GDN layers: the layer minus the QSA layers before it.
[[nodiscard]] constexpr std::int32_t gdn_index(std::int32_t layer) {
    return layer - (layer + 1) / kAttentionInterval;
}

static_assert(gdn_index(4) == 3 && gdn_index(kLayers - 2) == kGdnLayers - 1 &&
              qsa_index(kLayers - 1) == kQsaLayers - 1);

// The PLE (n-gram) injection runs on the residual before layer 1's mixer read.
inline constexpr std::int32_t kPleLayer = 1;

// Gated DeltaNet: 16 query/key heads and the leaf's value heads, all of width 128 (value head h
// reads q/k head h / (value heads / 16)), a width-4 causal convolution over q|k|v, and a sigmoid
// output gate. The input projection's row ranges (kGdnInput) fix the head counts.
inline constexpr std::int32_t kGdnHeadDim        = 128;
inline constexpr std::int32_t kGdnKeyHeads       = kGdnInput.key_rows / kGdnHeadDim;
inline constexpr std::int32_t kGdnValueHeads     = kGdnInput.value_rows / kGdnHeadDim;
inline constexpr std::int32_t kGdnKeyDim         = kGdnKeyHeads * kGdnHeadDim;
inline constexpr std::int32_t kGdnValueDim       = kGdnValueHeads * kGdnHeadDim;
inline constexpr std::int32_t kGdnConvChannels   = 2 * kGdnKeyDim + kGdnValueDim;
inline constexpr std::int32_t kGdnProjectionRows = kGdnConvChannels + kGdnValueDim;
inline constexpr std::int32_t kGdnConvKernel     = 4;
inline constexpr std::int32_t kGdnConvState      = kGdnConvKernel - 1;
// Rows of the packed a|b gate projection consumed by gdn_gating_packed.
inline constexpr std::int32_t kGdnGateRows = 2 * kGdnValueHeads;
static_assert(kGdnInput.input_rows == kHidden && kGdnInput.query_rows == kGdnKeyDim &&
              kGdnInput.z_rows == kGdnValueDim && kGdnInput.channels() == kGdnConvChannels &&
              kGdnInput.parent_rows() == kGdnProjectionRows && kGdnValueHeads % kGdnKeyHeads == 0);

// QSA core attention: the leaf's query heads and 2 KV heads of width 256; the leading 64
// features are rotated by text MRoPE (equal positions on all three axes) at the leaf's theta.
inline constexpr std::int32_t kQsaQueryDim       = kQsa.query_heads * ops::kQsaHeadDim;
inline constexpr std::int32_t kQsaKvDim          = ops::kQsaKvHeads * ops::kQsaHeadDim;
inline constexpr std::int32_t kQsaProjectionRows = 2 * kQsaQueryDim + 2 * kQsaKvDim;
inline constexpr std::int32_t kQsaIndexQueryDim  = ops::kQsaIndexQueryHeads * ops::kQsaIndexHeadDim;
inline constexpr std::int32_t kRotaryDim         = 64;
inline constexpr std::int32_t kMropeAxes         = 3;
inline constexpr float kRopeTheta                = Geometry::rope_theta;

// Mixer output projection [hidden, value dim] shared by the GDN and QSA layers.
inline constexpr std::int32_t kMixerOutputColumns = kGdnValueDim;
static_assert(kMixerOutputColumns == kQsaQueryDim);

// PLE projections of the decoded n-gram embedding: key [4 * hidden, hidden] and value
// [hidden, hidden].
inline constexpr std::int32_t kPleKeyRows   = kPle.channels();
inline constexpr std::int32_t kPleValueRows = kPle.hidden;

// Routed experts: the leaf's expert count, routes per token and control rows (moe_route), and
// the U32 words of a per-layer expert bitset.
inline constexpr std::int32_t kMoeExperts         = kMoe.experts;
inline constexpr std::int32_t kMoeTopK            = kMoe.top_k;
inline constexpr std::int32_t kMoeControlRows     = kMoe.control_rows;
inline constexpr std::int32_t kMoeExpertMaskWords = kMoeExperts / 32;

// Bytes of one routed-expert record of a codec at this leaf's geometry.
[[nodiscard]] constexpr std::int64_t expert_record_bytes(ops::MoeExpertCodec codec) {
    return kMoe.record_bytes(codec);
}

#ifdef NINFER_QWEN4_RESIDENT_EXPERTS
// The resident placement's prior (leaf.h): a lookup count per record, layer-major, by which a host
// tail takes the coldest records first.
inline constexpr std::span<const std::uint32_t> kExpertPlacementPrior =
    Geometry::expert_placement_prior;
static_assert(kExpertPlacementPrior.size() == std::size_t{kLayers} * kMoeExperts,
              "a resident placement ranks every record");
#endif

// The helper's mailbox layout, bank tables and HIP kernels are fixed to the Flash-Next geometry;
// only a leaf with that geometry may enable the expert-helper trait.
static_assert(!NINFER_QWEN4_LEAF_EXPERT_HELPER || (kMoe == ops::kFlashNextMoe && kLayers == 48),
              "the gfx1201 expert helper serves the Qwen3.8-Flash-Next geometry only");

static_assert(kPle.hidden == kHidden && kMoe.hidden == kHidden && kPle.embedding() == kHidden &&
              kPle.streams == ops::kHyperConnectionStreams);

// Native DFlash2 drafts K in [0, kDflashMaxK] tokens per round, verified as one chain of K + 1
// columns; the drafter's block of eight bounds K at seven. kDflashWidth is the widest chain and
// the fixed pending-feature width of every lane's continuation; a Program's configured draft
// ceiling may capture narrower chains only.
inline constexpr std::int32_t kDflashLayers   = 5;
inline constexpr std::int32_t kDflashFeatures = kDflashLayers * kHidden;
inline constexpr std::int32_t kDflashWindow   = 2048;
inline constexpr std::int32_t kDflashMaxK     = 7;
inline constexpr std::int32_t kDflashWidth    = kDflashMaxK + 1;
inline constexpr std::array<std::int32_t, kDflashLayers> kDflashFeatureLayers =
    Geometry::dflash_feature_layers;
// The activation each feature slot holds for its layer (dflash_feature_tap.h).
inline constexpr DflashFeatureTap kDflashFeatureTap = Geometry::dflash_feature_tap;
static_assert(
    kDflashFeatureTap != DflashFeatureTap::NextMixerRead ||
        [] {
            for (const std::int32_t layer : kDflashFeatureLayers) {
                if (layer + 1 >= kLayers) { return false; }
            }
            return true;
        }(),
    "a NextMixerRead feature layer needs a following target layer");
// Drafter attention heads of width 128 (kDflashSwa), MLP width, RoPE theta and mask token.
inline constexpr std::int32_t kDflashHeadDim      = 128;
inline constexpr std::int32_t kDflashQueryDim     = kDflashSwa.query_heads * kDflashHeadDim;
inline constexpr std::int32_t kDflashKvDim        = kDflashSwa.kv_heads * kDflashHeadDim;
inline constexpr std::int32_t kDflashIntermediate = Geometry::dflash_intermediate;
inline constexpr float kDflashRopeTheta           = Geometry::dflash_rope_theta;
inline constexpr std::int32_t kDflashMaskToken    = Geometry::dflash_mask_token;
enum class DflashExecution : std::uint8_t { Disabled, Enabled };

static_assert(ops::swa_window_registered(kDflashSwa, kDflashWindow));

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
