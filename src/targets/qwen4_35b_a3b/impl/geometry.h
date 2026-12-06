#pragma once

// Qwen4-35B-A3B geometry: the compile-time values with which this leaf instantiates the Qwen4
// family runtime (src/targets/qwen4/impl/leaf.h). The Op headers own the geometry their contracts
// register; this header selects the Qwen4 values and states the model-level ones from the
// checkpoint's config.json (plans/qwen4-35b-a3b.md, Section 2).

#include "targets/qwen4/impl/dflash_feature_tap.h"
#include "targets/qwen4_35b_a3b/impl/expert_placement_prior.h"

#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/hyper_connection.h"
#include "ninfer/ops/moe_expert_record.h"
#include "ninfer/ops/ple.h"
#include "ninfer/ops/qsa.h"
#include "ninfer/ops/swa.h"

#include <array>
#include <cstdint>
#include <span>

// The leaf's expert traits. The 10,240 NVFP4 records (16.88 GiB) fit beside the 600K-token NVFP4
// KV pool at C1-C8 (plans/qwen4-35b-a3b.md, Section 6), so they are resident in fixed VRAM slots,
// with the coldest remainder by Geometry::expert_placement_prior read from host memory only when
// the measured budget cannot hold them all; there is no gfx1201 helper, mirror, F3 flex refill or
// residency exchange.
#define NINFER_QWEN4_LEAF_EXPERT_HELPER    0
#define NINFER_QWEN4_LEAF_RESIDENT_EXPERTS 1

namespace ninfer::targets::qwen4_35b_a3b {

struct Geometry {
    static constexpr ops::HyperConnectionGeometry hyper_connection = ops::kQwen4HyperConnection;
    static constexpr ops::MoeGeometry moe                          = ops::kQwen4Moe;
    static constexpr ops::PleGeometry ple                          = ops::kQwen4Ple;
    static constexpr ops::QsaGeometry qsa                          = ops::kQwen4Qsa;
    static constexpr ops::GdnInputGeometry gdn_input               = ops::kQwen4GdnInput;

    static constexpr std::int32_t layers = 40;
    // Rows of the untied embedding and vocabulary head; token ids [0, token_domain) are the
    // tokenizer's, the remaining head rows are padding. The tokenizer is the Qwen3.8 one, whose
    // first padding id is also the drafter's mask token; the shared Qwen3.6 frontend built from the
    // artifact's tokenizer rejects any other domain (impl/package.cpp).
    static constexpr std::int32_t vocab_rows   = 248320;
    static constexpr std::int32_t token_domain = 248077;
    // The n-gram table's start-of-history token: the checkpoint's bos/eos id.
    static constexpr std::int32_t ngram_eos_token = 248044;
    // Text MRoPE theta of the QSA core heads.
    static constexpr float rope_theta = 1.0e7F;

    // The five-layer causal DFlash2 drafter: sliding-window attention of 16 query and 2 KV heads,
    // intermediate width 6144, RoPE theta 1e7, and the target layers that feed it. Each feature
    // is the mixer read of the layer after a listed one: a paired engine A/B against the stream
    // mean raised greedy K7 acceptance length from 3.36 to 4.39 on chat prompts.
    static constexpr ops::SwaGeometry dflash_attention = ops::kQwen4DflashSwa;
    static constexpr std::int32_t dflash_intermediate  = 6144;
    static constexpr float dflash_rope_theta           = 1.0e7F;
    static constexpr std::array<std::int32_t, 5> dflash_feature_layers{19, 23, 27, 31, 35};
    static constexpr DflashFeatureTap dflash_feature_tap = DflashFeatureTap::NextMixerRead;
    // The drafter's mask token, which fills the unknown columns of a draft block.
    static constexpr std::int32_t dflash_mask_token = 248077;

    // Decode lookup counts per routed record, layer-major: the resident placement's ranking of the
    // records a host tail takes, coldest first.
    static constexpr std::span<const std::uint32_t> expert_placement_prior{kExpertRouteCounts};
};

} // namespace ninfer::targets::qwen4_35b_a3b
