#pragma once

// Typed, non-owning views of every Mistral 5 weight the forward pass reads, at the leaf's geometry
// (impl/leaf.h). The leaf's LoadedModel (NINFER_MISTRAL5_LEAF_MODEL) owns the storage and binds
// each tensor's numeric format; a ModelView is valid while it lives. Matrix shapes below are
// [rows, columns] (Tensor ne {columns, rows}); H is Geometry::hidden. Every MXFP8 matrix is an
// FP8_E4M3FN_G32_UE8M0 RowGroupScale Weight read by the MXFP8 Linear; the norms are BF16 and the
// wide-residual logits FP32 [3].

#include "targets/mistral5/impl/leaf.h"

#include "artifact/reader.h"
#include "core/tensor.h"

#include <array>
#include <cstdint>
#include <filesystem>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

// One wide-residual read: sigmoid stream gates and the RMSNorm weight (wide_residual_read).
struct WideReadWeights {
    Tensor logits;
    Tensor norm;
};

// One wide-residual write: write and retention logits (wide_residual_write).
struct WideWriteWeights {
    Tensor write_logits;
    Tensor retention_logits;
};

// One GDP mixer.
struct GdpWeights {
    // MXFP8 q|k|v [Geometry::gdp_conv_channels,H] and z|a|b [ops::kGdpControlProjectionRows,H].
    Weight query_key_value;
    Weight gate_decay_beta;
    // Depthwise causal convolution over q|k|v: BF16 Tensor ne {gdp_conv_channels,4} (tap-major,
    // channel fastest), as causal_conv1d_silu_split reads it.
    Tensor convolution;
    // FP32 [24] decay parameters (gdp_gating) and the BF16 [1536] output norm (gdp_gated_norm).
    Tensor a_log;
    Tensor dt_bias;
    Tensor output_norm;
    // MXFP8 [H,1536].
    Weight output;
};

// The DSA lightning indexer of one attention block.
struct IndexerWeights {
    Tensor query_norm;      // BF16 [H] LayerNorm weight
    Tensor query_norm_bias; // BF16 [H]
    Weight query;           // MXFP8 [indexer_query_rows,H]
    Tensor key_weights;     // BF16 [indexer_key_rows,H]: key rows, then the head-weight rows
    Tensor key_norm;        // BF16 [indexer_key_dim] LayerNorm weight
    Tensor key_norm_bias;   // BF16 [indexer_key_dim]
};

// One sparse-MQA mixer.
struct AttentionWeights {
    Weight query;     // MXFP8 [attention_query_rows,H]
    Weight key_value; // MXFP8 [attention_kv_rows,H]: key rows, then value rows
    Weight output;    // MXFP8 [H,attention_query_rows]
    IndexerWeights indexer;
};

// A dense FFN or the MoE shared expert: clamped ReLU^2 between two MXFP8 projections.
struct ReluFfnWeights {
    Weight up;   // [I,H]
    Weight down; // [H,I]
};

// One MoE FFN. The routed experts live in the residency; this holds the dense parts.
struct MoeWeights {
    // The trunk's shortcut read of the block-start streams; null in the MTP head, which has no
    // wide residual and normalizes its shortcut with MtpWeights::shortcut_norm.
    WideReadWeights shortcut_read;
    Tensor router;      // BF16 [E,H] (bf16_projection, FP32 logits)
    Tensor router_bias; // FP32 [E]
    Weight latent_down; // MXFP8 [moe.hidden,H]
    Tensor latent_norm; // BF16 [moe.hidden]
    Weight latent_up;   // MXFP8 [H,moe.hidden]
    ReluFfnWeights shared;
    // FP32 [E,3] (Tensor ne {3,E}) of 1.0: the routed records carry their whole scale.
    Tensor matrix_scales;
};

// One block. Exactly one of gdp and attention is populated (Geometry::is_attention), and the FFN
// members match Geometry::ffn: dense for Dense, moe for Moe, neither (nor ffn_read/ffn_write)
// for None. Unpopulated members hold null data.
struct BlockWeights {
    WideReadWeights mixer_read;
    WideWriteWeights mixer_write;
    GdpWeights gdp;
    AttentionWeights attention;
    WideReadWeights ffn_read;
    WideWriteWeights ffn_write;
    ReluFfnWeights dense;
    MoeWeights moe;
};

// The MTP drafter head (spec Section 6): one layer applied step after step. Its input projection
// reads [norm_e(embedding) ; norm_h(hidden)] (MXFP8 [H,2H]); its attention is a sparse-MQA mixer
// with its own indexer over its own DSA state; its MoE routes from shortcut_norm(x0), the
// pre-attention residual, and its routed records are those of Geometry::mtp_routed_layer. It
// shares the trunk's embedding and output head.
struct MtpWeights {
    Tensor embedding_norm; // BF16 [H]
    Tensor hidden_norm;    // BF16 [H]
    Weight projection;     // MXFP8 [H,2H]
    Tensor attention_norm; // BF16 [H]
    AttentionWeights attention;
    Tensor ffn_norm;      // BF16 [H]
    Tensor shortcut_norm; // BF16 [H]
    MoeWeights moe;       // shortcut_read null
    Tensor output_norm;   // BF16 [H]
    // NVFP4 [vocab_rows,H]: a copy of the output head that only the greedy draft steps read; the
    // verification logits come from `head` or its MXFP8 copy (Forward::round_logits).
    Weight draft_head;
};

// Where the routed-expert records live in the artifact file: Geometry::routed_layers x E records
// of Geometry::moe's base-codec record_bytes bytes each, layer-major, the record of (routed layer
// m, expert e) at offset (m E + e) record_bytes of `range`. The range starts 4096-aligned, and
// every record is a whole number of 4096-byte blocks, so each record can be read with O_DIRECT on
// its own.
struct ExpertRecordFile {
    std::filesystem::path path;
    artifact::FileRange range;
};

// Whether a load copies the BF16 output head to device memory or leaves it in the artifact file,
// for a Program that computes every logit with an MXFP8 copy (OutputHead::Mxfp8).
enum class OutputHeadPlacement : std::uint8_t { Device, File };

// Where the output head lives in the artifact file: BF16 [vocab_rows,H], row-major, the bytes of
// ModelView::head.
struct OutputHeadFile {
    std::filesystem::path path;
    artifact::FileRange range;
};

struct ModelView {
    // BF16 [vocab_rows,H] in device-mapped pinned host memory (ops::embedding reads it there).
    Weight embedding;
    std::array<BlockWeights, Geometry::blocks> blocks;
    WideReadWeights final_read;
    // BF16 [vocab_rows,H] in device memory (bf16_projection, FP32 logits); null after a load with
    // OutputHeadPlacement::File.
    Tensor head;
    MtpWeights mtp;
};

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
