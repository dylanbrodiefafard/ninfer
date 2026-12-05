#pragma once

// Typed, non-owning views of every Qwen4-family weight the forward pass reads, at the leaf's
// geometry (config.h). The leaf's LoadedModel (NINFER_QWEN4_LEAF_MODEL) owns the storage and binds
// each tensor's numeric format; a ModelView is valid while it lives. Matrix shapes below are
// [rows, columns] (Tensor ne {columns, rows}) unless stated otherwise; H is kHidden, Hv the GDN
// value heads, Hq the QSA query heads.

#include "targets/qwen4/impl/config.h"

#include "core/tensor.h"
#include "ninfer/ops/hyper_connection.h"
#include "ninfer/ops/moe_experts.h"
#include "ninfer/ops/ple.h"

#include <array>
#include <optional>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

// One Gated DeltaNet mixer.
struct GdnLayerWeights {
    // FP8 row-scaled q|k|v|z input projection [kGdnProjectionRows,H], stored rows
    // [2048,2048,128 Hv,128 Hv] (gdn_input_proj at kGdnInput).
    Weight query_key_value_z;
    // Depthwise causal convolution over q|k|v: BF16 Tensor ne {kGdnConvChannels,4} (tap-major,
    // channel fastest), as causal_conv1d_silu_split reads it.
    Tensor convolution;
    // Packed a|b gate projection BF16 [2 Hv,H]: rows [0,Hv) a, rows [Hv,2 Hv) b (bf16_projection).
    Tensor gate_projection;
    // FP32 [Hv] decay parameters of gdn_gating_packed.
    Tensor a_log;
    Tensor dt_bias;
    // Plain (not zero-centered) BF16 [128] gamma of the gated output RMSNorm.
    Tensor norm;
    // FP8 row-scaled output projection [H,kMixerOutputColumns].
    Weight output;
};

// One QSA mixer.
struct QsaLayerWeights {
    // Query/key/output-gate/value projection [kQsaProjectionRows,H] (A16 only: no input divisor),
    // stored rows [256 Hq,512,256 Hq,512] with the checkpoint's per-head q|gate rows
    // de-interleaved (attn_input_proj; the leaf binds its format).
    Weight query_key_gate_value;
    // Zero-centered BF16 [256] RMSNorm weights of the core query and key heads.
    Tensor query_norm;
    Tensor key_norm;
    // Indexer query [512,H] and key [128,H] projections, BF16.
    Tensor index_query;
    Tensor index_key;
    // Zero-centered BF16 [128] indexer norms (qsa_index_select).
    Tensor index_query_norm;
    Tensor index_key_norm;
    // FP8 row-scaled output projection [H,kMixerOutputColumns].
    Weight output;
};

// The parts every layer has: two hyper-connections around the mixer and the MoE block, the packed
// MoE control projection, and the layer's experts.
struct LayerWeights {
    ops::HyperConnectionWeights mixer_connection;
    ops::HyperConnectionWeights moe_connection;
    // BF16 [kMoeControlRows,H]: kMoeExperts router rows, the shared-expert gate row, zero padding
    // (moe_route).
    Tensor moe_control;
    // Everything moe_experts reads except expert_table, which is left empty here: the expert
    // cache's table column of the layer (ExpertResidency) is the routed records' address table.
    ops::MoeExpertBank experts;
};

// The n-gram embedding projections and injection of layer kPleLayer.
struct PleModelWeights {
    // BF16 key [kPleKeyRows,H] and value [H,H] projections of the decoded n-gram embedding.
    Tensor key_projection;
    Tensor value_projection;
    ops::PleWeights inject;
};

// The five-layer DFlash2 drafter shares only the target's embedding and head. Its attention
// heads, MLP width and feature layers are the leaf's (config.h).
struct DflashConvWeights {
    Tensor base_kernel;       // BF16 [H,2,2], hidden fastest.
    Weight kernel_projection; // NVFP4 [H/4,H].
};

struct DflashLayerWeights {
    Tensor input_norm;
    // [kDflashQueryDim + 2 kDflashKvDim,H], rows q | k | v.
    Weight query_key_value;
    Tensor query_norm;
    Tensor key_norm;
    Weight attention_output;
    DflashConvWeights attention_conv;
    Tensor post_attention_norm;
    Weight gate_up; // [2 kDflashIntermediate,H], gate then up.
    Weight down;
    DflashConvWeights mlp_conv;
};

struct DflashWeights {
    Weight feature_projection; // [H,kDflashFeatures], means after kDflashFeatureLayers.
    Tensor context_norm;
    std::array<DflashLayerWeights, kDflashLayers> layers;
    Tensor final_norm;
    Weight hidden_projection;    // [256,H].
    Tensor predecessor_codebook; // BF16 [256,kVocabRows], rank fastest.
    Tensor successor_codebook;
};

struct ModelView {
    // BF16 token embedding in device-mapped host memory and the FP8 row-scaled vocabulary head,
    // each [kVocabRows,H].
    Weight embedding;
    Weight head;
    std::array<LayerWeights, kLayers> layers;
    std::array<GdnLayerWeights, kGdnLayers> gdn;
    std::array<QsaLayerWeights, kQsaLayers> qsa;
    PleModelWeights ple;
    // The model's final read-only hyper-connection read (write.data is null); there is no final
    // norm.
    ops::HyperConnectionWeights final_connection;
    std::optional<DflashWeights> dflash;
};

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
