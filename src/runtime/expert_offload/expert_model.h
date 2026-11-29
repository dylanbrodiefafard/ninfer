#pragma once

// What the expert-offload runtime reads from a target's loaded model: every routed record's codec,
// each layer's record metadata the helper's experts Op needs beside the record bytes, and the
// compiled routing counts that set the initial placement and seed adaptive residency. The target
// builds this view from its LoadedModel; the offload runtime never names a target type.

#include "ninfer/ops/moe_expert_record.h"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::runtime::expert_offload {

// One expert layer's record metadata (the ops::moe_helper_experts bank contract).
struct ExpertLayerRecords {
    // Device F32 [512, 3]: each record's gate, up and down matrix scales, on the primary.
    const float* matrix_scales = nullptr;
    // The layer's F3 codebook words.
    std::array<std::uint32_t, 3> f3_books{};
};

// A view of the target's routed experts. codecs and placement_counts are layer-major
// [layers * 512] and borrowed from the target, which keeps them alive for every call that takes
// this view; layers owns one entry per expert layer.
struct ExpertOffloadModel {
    std::span<const ops::MoeExpertCodec> codecs;
    std::vector<ExpertLayerRecords> layers;
    std::span<const std::uint64_t> placement_counts;
};

} // namespace ninfer::runtime::expert_offload
