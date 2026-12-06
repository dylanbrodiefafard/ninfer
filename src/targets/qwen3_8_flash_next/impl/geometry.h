#pragma once

// Qwen3.8-Flash-Next geometry: the compile-time values with which this leaf instantiates the
// Qwen4 family runtime (src/targets/qwen4/impl/leaf.h). The Op headers own the geometry their
// contracts register; this header selects the Flash-Next values and states the model-level ones
// (docs/maintainer/qwen3.8-flash-next-plan.md, "Verified model facts").

#include "targets/qwen4/impl/dflash_feature_tap.h"

#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/hyper_connection.h"
#include "ninfer/ops/moe_expert_record.h"
#include "ninfer/ops/ple.h"
#include "ninfer/ops/qsa.h"
#include "ninfer/ops/swa.h"

#include <array>
#include <cstdint>

// The leaf's expert traits. The routed records (50.3 GB) exceed the RTX 5090, so a VRAM slot cache
// admits them from pinned host memory on demand, and Flash-Next may place experts on an optional
// gfx1201 helper (impl/runtime/expert_helper.h in the family), with its mirrors, F3 flex refill
// and residency exchange.
#define NINFER_QWEN4_LEAF_EXPERT_HELPER    1
#define NINFER_QWEN4_LEAF_RESIDENT_EXPERTS 0

namespace ninfer::targets::qwen3_8_flash_next {

struct Geometry {
    static constexpr ops::HyperConnectionGeometry hyper_connection = ops::kFlashNextHyperConnection;
    static constexpr ops::MoeGeometry moe                          = ops::kFlashNextMoe;
    static constexpr ops::PleGeometry ple                          = ops::kFlashNextPle;
    static constexpr ops::QsaGeometry qsa                          = ops::kFlashNextQsa;
    static constexpr ops::GdnInputGeometry gdn_input               = ops::kFlashNextGdnInput;

    static constexpr std::int32_t layers = 48;
    // Rows of the untied embedding and vocabulary head; token ids [0, token_domain) are the
    // tokenizer's, the remaining head rows are padding.
    static constexpr std::int32_t vocab_rows   = 248320;
    static constexpr std::int32_t token_domain = 248077;
    // The n-gram table's start-of-history token (two missing predecessors read as this id).
    static constexpr std::int32_t ngram_eos_token = 248044;
    // Text MRoPE theta of the QSA core heads.
    static constexpr float rope_theta = 1.0e7F;

    // The five-layer DFlash2 drafter: symmetric block attention of 32 query and 8 KV heads,
    // intermediate width 7680, RoPE theta 1e4, and the target layers whose stream means feed it.
    static constexpr ops::SwaGeometry dflash_attention = ops::kQwen38DflashSwa;
    static constexpr std::int32_t dflash_intermediate  = 7680;
    static constexpr float dflash_rope_theta           = 1.0e4F;
    static constexpr std::array<std::int32_t, 5> dflash_feature_layers{5, 15, 25, 35, 45};
    static constexpr DflashFeatureTap dflash_feature_tap = DflashFeatureTap::StreamMean;
    // The drafter's mask token, which fills the unknown columns of a draft block.
    static constexpr std::int32_t dflash_mask_token = 248077;
};

} // namespace ninfer::targets::qwen3_8_flash_next
