#pragma once

#include <algorithm>

// What the expert-offload runtime reads from a target's loaded model: the routed records of one of
// the expert families a helper can serve, with every layer's metadata the family's helper Op needs
// beside the record bytes, and the compiled routing counts that set the initial placement (and,
// for the MoE family, seed adaptive residency). The target builds this view from its LoadedModel;
// the offload runtime never names a target type. The family fixes the helper Op, the record
// layout and the mailbox geometry; there is one alternative per family, not a plugin interface.

#include "core/expert_mailbox_protocol.h"
#include "ninfer/ops/iq_expert_record.h"
#include "ninfer/ops/moe_expert_record.h"
#include "ninfer/ops/moe_route.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <variant>
#include <vector>

namespace ninfer::runtime::expert_offload {

// Layers and records per layer of the MoE record family (Qwen3.8-Flash-Next).
inline constexpr std::int32_t kMoeOffloadLayers  = 48;
inline constexpr std::int32_t kMoeOffloadExperts = 512;

// One MoE expert layer's record metadata (the ops::moe_helper_experts bank contract).
struct ExpertLayerRecords {
    // Device F32 [512, 3]: each record's gate, up and down matrix scales, on the primary.
    const float* matrix_scales = nullptr;
    // The layer's F3 codebook words.
    std::array<std::uint32_t, 3> f3_books{};
};

// The MoE record family, served by ops::moe_helper_experts: 48 layers of 512 records, each an
// NVFP4 or F3 record of its own codec. codecs is layer-major [48 * 512] and borrowed from the
// target; layers owns one entry per layer.
struct MoeExpertRecords {
    std::span<const ops::MoeExpertCodec> codecs;
    std::vector<ExpertLayerRecords> layers;
};

// The IQ record family (DeepSeek-V4.1-Flash), served by ops::iq_clamped_experts_helper.
// Legacy IQ layers are homogeneous. Marked decomp supplies an active-row pair table, including
// primary-only native rows that are never members of a helper bank.
// A record is uploaded as two parts, its gate|up plane and its down plane, which the artifact
// stores in separate tensors.
struct IqExpertRecords {
    std::vector<ops::IqExpertCodecPair> layers;
    std::vector<std::size_t> ends; // Exclusive active-record prefixes; empty for uniform core.
    std::vector<ops::IqExpertCodecPair> row_pairs; // Mixed only, flattened in router order.

    [[nodiscard]] ops::IqExpertCodecPair pair_for(std::size_t record) const {
        return row_pairs.empty() ? layers.at(layer_of(record)) : row_pairs.at(record);
    }

    [[nodiscard]] ops::IqCodecSlots codec_slots() const { return ops::iq_codec_slots(row_pairs); }

    [[nodiscard]] std::size_t begin(std::size_t layer) const noexcept {
        return ends.empty() ? layer * ops::kIqCoreExpertsPerLayer
               : layer == 0 ? 0
                            : ends[layer - 1];
    }

    [[nodiscard]] std::size_t width(std::size_t layer) const noexcept {
        return begin(layer + 1) - begin(layer);
    }

    [[nodiscard]] std::size_t layer_of(std::size_t record) const noexcept {
        return ends.empty() ? record / ops::kIqCoreExpertsPerLayer
                            : static_cast<std::size_t>(std::ranges::upper_bound(ends, record) -
                                                       ends.begin());
    }
};

// A view of the target's routed experts. placement_counts is layer-major in active-record order,
// borrowed from the target, which keeps it alive for every call that takes this view.
struct ExpertOffloadModel {
    std::variant<MoeExpertRecords, IqExpertRecords> records;
    std::span<const std::uint64_t> placement_counts;
};

[[nodiscard]] inline bool moe_family(const ExpertOffloadModel& model) noexcept {
    return std::holds_alternative<MoeExpertRecords>(model.records);
}

// The MoE family's records; std::logic_error for another family (the MoE-only parts of the
// runtime: residency, mirrors, side tables and the Flash-Next placement planner).
[[nodiscard]] inline const MoeExpertRecords& moe_records(const ExpertOffloadModel& model) {
    if (const auto* records = std::get_if<MoeExpertRecords>(&model.records)) { return *records; }
    throw std::logic_error("expert offload: this part of the runtime serves the MoE family only");
}

[[nodiscard]] inline std::int32_t expert_layers(const ExpertOffloadModel& model) noexcept {
    const auto* iq = std::get_if<IqExpertRecords>(&model.records);
    return iq == nullptr ? kMoeOffloadLayers : static_cast<std::int32_t>(iq->layers.size());
}

[[nodiscard]] inline std::int32_t experts_per_layer(const ExpertOffloadModel& model) noexcept {
    return moe_family(model) ? kMoeOffloadExperts : ops::kIqExpertsPerLayer;
}

[[nodiscard]] inline std::size_t expert_record_count(const ExpertOffloadModel& model) noexcept {
    if (const auto* iq = std::get_if<IqExpertRecords>(&model.records)) {
        return iq->begin(iq->layers.size());
    }
    return static_cast<std::size_t>(kMoeOffloadLayers) * kMoeOffloadExperts;
}

// Bytes of the record with layer-major index `index` (< expert_record_count).
[[nodiscard]] inline std::size_t expert_record_bytes(const ExpertOffloadModel& model,
                                                     std::size_t index) {
    if (const auto* moe = std::get_if<MoeExpertRecords>(&model.records)) {
        return static_cast<std::size_t>(ops::moe_expert_record_bytes(moe->codecs[index]));
    }
    const auto& iq = std::get<IqExpertRecords>(model.records);
    return static_cast<std::size_t>(ops::iq_expert_record_bytes(iq.pair_for(index)));
}

// The byte offsets of a record's upload parts: the whole record (MoE), or the gate|up plane at 0
// and the down plane after it (IQ). Part p spans [offsets[p], offsets[p + 1]), so offsets[parts]
// is the record's bytes.
struct ExpertRecordParts {
    std::size_t parts = 1;
    std::array<std::size_t, 3> offsets{};
};

[[nodiscard]] inline ExpertRecordParts expert_record_parts(const ExpertOffloadModel& model,
                                                           std::size_t index) {
    if (moe_family(model)) {
        return {.parts = 1, .offsets = {0, expert_record_bytes(model, index)}};
    }
    const auto& iq   = std::get<IqExpertRecords>(model.records);
    const auto pair  = iq.pair_for(index);
    const auto first = static_cast<std::size_t>(ops::iq_gate_up_plane_bytes(pair.gate_up));
    return {.parts   = 2,
            .offsets = {0, first,
                        first + static_cast<std::size_t>(ops::iq_down_plane_bytes(pair.down))}};
}

// The mailbox geometry of the model's family. MoE: 48 layers, BF16 [2560] activations, ten routes,
// BF16 [2560] partials, and prefill as BF16 rows or E4M3 codes [2560] with one FP32 row scale.
// IQ: the model's layers, int8 codes [5120] with 160 FP32 group scales per column (5,760 bytes),
// six routes, BF16 [5120] partials (10,240 bytes), and prefill in the same A8 form only.
[[nodiscard]] inline ExpertMailboxGeometry
expert_mailbox_geometry(const ExpertOffloadModel& model) {
    if (moe_family(model)) {
        return {.layers       = static_cast<std::uint32_t>(kMoeOffloadLayers),
                .routes       = static_cast<std::uint32_t>(ops::kMoeTopK),
                .scale_bytes  = 0,
                .result_bytes = static_cast<std::uint32_t>(ops::kMoeHidden * 2),
                .prefill_a8   = {.activation_bytes = static_cast<std::uint32_t>(ops::kMoeHidden),
                                 .scale_bytes      = 4},
                .prefill_a16  = true};
    }
    constexpr auto kScaleBytes =
        static_cast<std::uint32_t>(ops::kIqExpertHidden / 32 * sizeof(float));
    return {.layers       = static_cast<std::uint32_t>(expert_layers(model)),
            .routes       = static_cast<std::uint32_t>(ops::kIqExpertRoutesPerToken),
            .scale_bytes  = kScaleBytes,
            .result_bytes = static_cast<std::uint32_t>(ops::kIqExpertHidden * 2),
            .prefill_a8   = {.activation_bytes = static_cast<std::uint32_t>(ops::kIqExpertHidden),
                             .scale_bytes      = kScaleBytes},
            .prefill_a16  = false};
}

} // namespace ninfer::runtime::expert_offload
