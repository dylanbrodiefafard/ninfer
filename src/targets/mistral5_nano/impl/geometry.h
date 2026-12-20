#pragma once

// Mistral 5 Nano geometry: the compile-time values with which this leaf instantiates the Mistral 5
// family runtime (src/targets/mistral5/impl/leaf.h). The Op headers own the shapes their contracts
// register; this header selects the Nano values and states the model-level ones from the
// checkpoint's params.json (plans/mistral5-nano.md, Section 1; artifact doc, Section 2).

#include "targets/mistral5_nano/impl/expert_placement_prior.h"

#include "ninfer/ops/gdp_control.h"
#include "ninfer/ops/moe_expert_record.h"
#include "ninfer/ops/dsa.h"
#include "ninfer/ops/wide_residual.h"

#include <array>
#include <cstdint>
#include <span>

namespace ninfer::targets::mistral5_nano {

// What a block runs after its mixer.
enum class FfnKind : std::uint8_t {
    None,
    Dense,
    Moe,
};

struct Geometry {
    static constexpr ops::MoeGeometry moe = ops::kNanoMoe;

    static constexpr std::int32_t blocks = 40;
    static constexpr std::int32_t hidden = ops::kWideResidualHidden;
    // Rows of the untied embedding and vocabulary head; every row is a tokenizer id.
    static constexpr std::int32_t vocab_rows = 262144;

    // Blocks whose mixer is sparse MQA; every other block's mixer is GDP.
    static constexpr std::array<std::int32_t, 8> attention_blocks{3, 7, 12, 17, 22, 27, 32, 36};
    // Blocks with a dense FFN; blocks without one (dense or MoE) are listed separately and every
    // other block is MoE.
    static constexpr std::array<std::int32_t, 4> dense_blocks{0, 1, 38, 39};
    static constexpr std::array<std::int32_t, 8> no_ffn_blocks{2, 6, 11, 16, 21, 26, 31, 35};

    // GDP input projection rows: q (24 heads x 128) | k (3 x 24 x 128) | v (3 x 24 x 64), the
    // channels of the causal convolution.
    static constexpr std::int32_t gdp_query_rows = 3072;
    static constexpr std::int32_t gdp_key_rows   = 9216;
    static constexpr std::int32_t gdp_value_rows = 4608;
    static constexpr std::int32_t gdp_conv_channels =
        gdp_query_rows + gdp_key_rows + gdp_value_rows;
    static constexpr std::int32_t gdp_conv_kernel = 4;
    static constexpr std::int32_t gdp_output_rows =
        ops::kGdpControlHeads * ops::kGdpControlValueDim;

    // Attention: 16 query heads of 256, one K|V head (key rows 0..255, value rows 256..511).
    static constexpr std::int32_t attention_query_rows = ops::kDsaQueryHeads * ops::kDsaHeadDim;
    static constexpr std::int32_t attention_kv_rows    = 2 * ops::kDsaHeadDim;
    // The DSA indexer: 4 heads of 128 queries, one 128-wide key, 4 head weights (key_weights rows
    // 128..131).
    static constexpr std::int32_t indexer_query_rows = ops::kDsaIndexHeads * ops::kDsaIndexHeadDim;
    static constexpr std::int32_t indexer_key_dim    = ops::kDsaIndexHeadDim;
    static constexpr std::int32_t indexer_key_rows   = indexer_key_dim + ops::kDsaIndexHeads;
    // The positions each query attends: all of a prefix of at most this many, else the indexer's
    // top scores.
    static constexpr std::int32_t index_topk = ops::kDsaTopK;

    static constexpr std::int32_t dense_intermediate  = 12288;
    static constexpr std::int32_t shared_intermediate = 4096;
    // RMSNorm epsilon of every norm outside the Ops that fix their own.
    static constexpr float norm_eps = 1.0e-5F;

    static constexpr bool is_attention(std::int32_t block) noexcept {
        for (const std::int32_t b : attention_blocks) {
            if (b == block) { return true; }
        }
        return false;
    }

    static constexpr FfnKind ffn(std::int32_t block) noexcept {
        for (const std::int32_t b : dense_blocks) {
            if (b == block) { return FfnKind::Dense; }
        }
        for (const std::int32_t b : no_ffn_blocks) {
            if (b == block) { return FfnKind::None; }
        }
        return FfnKind::Moe;
    }

    static constexpr std::int32_t moe_blocks =
        blocks - static_cast<std::int32_t>(dense_blocks.size() + no_ffn_blocks.size());
    static constexpr std::int32_t gdp_blocks =
        blocks - static_cast<std::int32_t>(attention_blocks.size());
    // MoE layers with routed records: the trunk's MoE blocks, then the MTP head's MoE layer, whose
    // records follow theirs in the bank (artifact doc, Section 6).
    static constexpr std::int32_t routed_layers    = moe_blocks + 1;
    static constexpr std::int32_t mtp_routed_layer = moe_blocks;
    // Draft tokens the MTP head proposes per round at most: its trained depth (params.json
    // mtp.depth), applied as one shared layer step after step.
    static constexpr std::int32_t mtp_depth = 3;

    // Decode lookup counts per trunk record, layer-major [moe_blocks, experts]: the ranking of the
    // routed-expert residency's startup placement, hottest first.
    static constexpr std::span<const std::uint32_t> expert_placement_prior{kExpertRouteCounts};
};

static_assert(Geometry::moe_blocks == 28 && Geometry::gdp_blocks == 32);
static_assert(Geometry::gdp_output_rows == ops::kGdpControlGateRows);
static_assert(Geometry::moe.experts == 512 && Geometry::moe.top_k == 10);
static_assert(Geometry::expert_placement_prior.size() ==
              std::size_t{Geometry::moe_blocks} * Geometry::moe.experts);

} // namespace ninfer::targets::mistral5_nano
