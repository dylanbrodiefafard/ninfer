#include "targets/deepseek_v4_1_flash/impl/load/model.h"

#include "targets/deepseek_v4_1_flash/impl/runtime/expert_route_counts_1214_full.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/expert_route_prior.h"

#include "targets/deepseek_v4_1_flash/impl/config.h"

#include "artifact/binder.h"
#include "artifact/typed_binding.h"

#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash {

using artifact::NumericFormat;
using artifact::ObjectHandle;

namespace {

constexpr std::string_view kVocabulary   = "frontend/bpe_vocabulary.json";
constexpr std::string_view kTokenMap     = "text/engram/token_map";
constexpr std::string_view kMultipliers  = "text/engram/hash_multipliers";
constexpr std::string_view kHeadSizes    = "text/engram/head_sizes";
constexpr std::string_view kHeadOffsets  = "text/engram/head_offsets";
constexpr std::string_view kKeptExperts  = "text/routed_experts/kept_experts";
constexpr std::int32_t kMhcRows          = ops::kMhcMixes;
constexpr std::int32_t kMhcColumns       = ops::kMhcCopies * kHidden;
constexpr std::int32_t kGroupedRows      = kOutputGroups * kOutputRank;
constexpr std::int32_t kOutputLatentCols = kQueryDim / kOutputGroups; // 4096

std::uint64_t u64(std::int32_t value) { return static_cast<std::uint64_t>(value); }

NumericFormat iq_format(ops::IqExpertCodec codec) {
    switch (codec) {
    case ops::IqExpertCodec::Iq1M:
        return NumericFormat::GGML_IQ1_M;
    case ops::IqExpertCodec::Iq2Xxs:
        return NumericFormat::GGML_IQ2_XXS;
    case ops::IqExpertCodec::Iq2Xs:
        return NumericFormat::GGML_IQ2_XS;
    case ops::IqExpertCodec::Mxfp4:
        return NumericFormat::MXFP4_E2M1;
    case ops::IqExpertCodec::Mxb3:
        return NumericFormat::MXB3_BOOK64;
    case ops::IqExpertCodec::Vq4b6:
        return NumericFormat::VQ4B6_BOOK32;
    case ops::IqExpertCodec::Vq4b7:
        return NumericFormat::VQ4B7_BOOK16;
    }
    throw std::logic_error("unhandled IQ expert codec");
}

// A dense object and the internal shape or matrix geometry it materializes as.
struct TensorPlan {
    ObjectHandle object;
    NumericFormat format = NumericFormat::FP32;
    std::array<std::int32_t, 2> internal{1, 1}; // Tensor ne {fastest, slowest}
};

struct WeightPlan {
    ObjectHandle object;
    NumericFormat format = NumericFormat::GGML_Q5_K;
    std::int32_t rows    = 0;
    std::int32_t columns = 0;
};

// A device vector [n] or row-major matrix [rows, columns] (internal ne {columns, rows}).
TensorPlan bind_vector(artifact::Binder& binder, const std::string& name, NumericFormat format,
                       std::int32_t n) {
    return {artifact::bind_device_tensor(binder, name, format, {u64(n)}), format, {n, 1}};
}

TensorPlan bind_rows(artifact::Binder& binder, const std::string& name, NumericFormat format,
                     std::int32_t rows, std::int32_t columns) {
    return {artifact::bind_device_tensor(binder, name, format, {u64(rows), u64(columns)}),
            format,
            {columns, rows}};
}

WeightPlan bind_weight(artifact::Binder& binder, const std::string& name, NumericFormat format,
                       std::int32_t rows, std::int32_t columns) {
    return {artifact::bind_device_tensor(binder, name, format, {u64(rows), u64(columns)}), format,
            rows, columns};
}

Tensor tensor_of(const artifact::MaterializedArtifact& d, const TensorPlan& plan) {
    if (plan.internal[1] == 1) {
        return artifact::materialized_tensor(d, plan.object, plan.format, {plan.internal[0]});
    }
    return artifact::materialized_tensor(d, plan.object, plan.format,
                                         {plan.internal[0], plan.internal[1]});
}

Weight weight_of(const artifact::MaterializedArtifact& d, const WeightPlan& plan) {
    return artifact::materialized_weight(d, plan.object, plan.format, plan.rows, plan.columns);
}

std::uint32_t read_u32_le(std::span<const std::byte> bytes, std::size_t offset) {
    std::uint32_t value = 0;
    std::memcpy(&value, bytes.data() + offset, sizeof(value));
    return value;
}

// An int64 tensor stored as I32 [..., 2] little-endian (low, high) word pairs, read in order.
std::vector<std::int64_t> read_i64_pairs(std::span<const std::byte> bytes) {
    std::vector<std::int64_t> out(bytes.size() / 8);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const std::uint64_t low  = read_u32_le(bytes, 8 * i);
        const std::uint64_t high = read_u32_le(bytes, 8 * i + 4);
        out[i]                   = static_cast<std::int64_t>(low | (high << 32U));
    }
    return out;
}

struct MhcPlan {
    TensorPlan fn;
    TensorPlan scale;
    TensorPlan base;
};

MhcPlan bind_mhc(artifact::Binder& binder, const std::string& prefix) {
    return {
        bind_rows(binder, prefix + "/fn", NumericFormat::FP32, kMhcRows, kMhcColumns),
        bind_vector(binder, prefix + "/scale", NumericFormat::FP32, 3),
        bind_vector(binder, prefix + "/base", NumericFormat::FP32, kMhcRows),
    };
}

MhcWeights mhc_of(const artifact::MaterializedArtifact& d, const MhcPlan& plan) {
    return {tensor_of(d, plan.fn), tensor_of(d, plan.scale), tensor_of(d, plan.base)};
}

struct LayerPlan {
    TensorPlan attention_norm;
    MhcPlan hc_attention;
    MhcPlan hc_ffn;
    WeightPlan q_a;
    TensorPlan q_a_norm;
    WeightPlan q_b;
    WeightPlan kv;
    TensorPlan kv_norm;
    TensorPlan sinks;
    TensorPlan compressor_kv;
    TensorPlan compressor_gate;
    TensorPlan compressor_norm;
    TensorPlan index_key;
    TensorPlan index_key_norm;
    TensorPlan index_query_b;
    TensorPlan index_head_weights;
    WeightPlan output_a;
    WeightPlan output_b;
    WeightPlan engram_kv;
    TensorPlan engram_gate;
    TensorPlan ffn_norm;
    TensorPlan router_gate;
    TensorPlan router_bias;
    WeightPlan shared_gate;
    WeightPlan shared_up;
    WeightPlan shared_down;
};

ExpertLayerFiles bind_expert_planes(artifact::Binder& binder, const std::string& prefix,
                                    ops::IqExpertCodecPair codecs, std::int32_t count) {
    const auto plane = [&](std::string_view part, ops::IqExpertCodec codec, std::int32_t rows,
                           std::int32_t columns, std::int64_t plane_bytes) {
        const auto handle = artifact::bind_tensor(
            binder, prefix + std::string(part), iq_format(codec),
            {u64(count), u64(rows), u64(columns)}, artifact::TensorPlacement::ValidateOnly);
        const auto payload = binder.payload(handle);
        if (payload.data.size() != static_cast<std::size_t>(plane_bytes) * count) {
            throw artifact::ArtifactError(prefix + "plane bytes differ from the codec");
        }
        return artifact::FileRange{payload.absolute_offset, payload.data.size()};
    };
    return {
        plane("gate_up", codecs.gate_up, 2 * kIntermediate, kHidden,
              ops::iq_gate_up_plane_bytes(codecs.gate_up)),
        plane("down", codecs.down, kHidden, kIntermediate, ops::iq_down_plane_bytes(codecs.down)),
        codecs};
}

std::vector<ExpertRecordFile> bind_codec_buckets(artifact::Binder& binder,
                                                 const std::string& extra_prefix,
                                                 const LayerExperts& active,
                                                 const ExpertLayerFiles& core,
                                                 DecompInventory inventory) {
    const bool shared = inventory == DecompInventory::SharedCore;
    std::vector<ExpertRecordFile> selected(active.records.size());
    std::array<bool, kCheckpointExperts> covered{};
    for (const auto pair : kDecompCodecPairs) {
        const auto prefix = extra_prefix + "codec/" + codec_pair_name(pair) + "/";
        const auto name   = prefix + "source_ids";
        if (!binder.contains(name)) { continue; }
        const auto* tensor = std::get_if<artifact::TensorDescriptor>(binder.find(name));
        if (tensor == nullptr || tensor->shape.size() != 1 || tensor->shape.front() == 0 ||
            tensor->shape.front() > active.records.size()) {
            throw artifact::ArtifactError(name + ": invalid codec bucket extent");
        }
        const auto count  = tensor->shape.front();
        const auto handle = artifact::bind_tensor(binder, name, NumericFormat::I32, {count},
                                                  artifact::TensorPlacement::ValidateOnly);
        const auto ids    = binder.payload(handle).data;
        const auto planes =
            bind_expert_planes(binder, prefix, pair, static_cast<std::int32_t>(count));
        auto next = active.records.begin();
        for (std::size_t j = 0; j < count; ++j) {
            const auto id = read_u32_le(ids, sizeof(std::int32_t) * j);
            if (id >= covered.size() || covered.at(id)) {
                throw artifact::ArtifactError(name + ": invalid or duplicate codec bucket ID");
            }
            next = std::ranges::find(std::ranges::subrange(next, active.records.end()),
                                     static_cast<std::int32_t>(id), &ExpertReference::source_id);
            if (next == active.records.end() ||
                (shared && next->physical_slot < kExperts && core.codecs == pair)) {
                throw artifact::ArtifactError(name + ": inactive, unordered or inherited ID");
            }
            covered.at(id)                = true;
            selected.at(next->router_row) = planes.record(j);
            ++next;
        }
    }
    for (const auto& ref : active.records) {
        if (covered.at(ref.source_id)) { continue; }
        if (!shared || ref.physical_slot >= kExperts) {
            throw artifact::ArtifactError(extra_prefix + ": record has no codec bucket");
        }
        selected.at(ref.router_row) = core.record(ref.physical_slot);
    }
    return selected;
}

TensorPlan bind_router_tensor(artifact::Binder& binder, const std::string& name, NumericFormat fmt,
                              std::int32_t width, std::int32_t columns, bool selected) {
    const auto layout = artifact::StorageLayout::ContiguousLeV1;
    const std::array shape{u64(width), u64(columns)};
    const auto handle =
        binder.require_tensor(name, fmt, layout, std::span{shape}.first(columns == 1 ? 1 : 2));
    if (selected) {
        binder.materialize_on_device(handle);
    } else {
        binder.validate_only(handle);
    }
    return {handle, fmt, columns == 1 ? std::array{width, 1} : std::array{columns, width}};
}

// `core_ids` are the source IDs of the core router's rows, in order.
void check_profile_router(std::span<const std::byte> core,
                          std::span<const std::int32_t, kExperts> core_ids,
                          std::span<const std::byte> code, const LayerExperts& active,
                          std::size_t row_bytes) {
    for (const auto& ref : active.records) {
        const auto at = std::ranges::find(core_ids, ref.source_id);
        if (at == core_ids.end()) { continue; }
        const auto slot = static_cast<std::size_t>(at - core_ids.begin());
        if (!std::ranges::equal(core.subspan(slot * row_bytes, row_bytes),
                                code.subspan(ref.router_row * row_bytes, row_bytes))) {
            throw artifact::ArtifactError(
                "DeepSeek 1214 expert inventory: altered cal1 router row");
        }
    }
    if (!std::ranges::all_of(code.subspan(active.records.size() * row_bytes),
                             [](std::byte word) { return word == std::byte{0}; })) {
        throw artifact::ArtifactError(
            "DeepSeek 1214 expert inventory: nonzero profile router padding");
    }
}

// Section 6, in the artifact's object order.
LayerPlan
bind_layer(artifact::Binder& binder, std::int32_t layer, ExpertLayerFiles& experts,
           const std::array<std::optional<LayerExperts>, kExpandedExpertProfiles.size()>& profiles,
           std::span<const std::int32_t, kExperts> core_ids, std::string_view selected,
           DecompInventory inventory) {
    const std::string p          = "text/layers/" + std::to_string(layer) + "/";
    constexpr NumericFormat F32  = NumericFormat::FP32;
    constexpr NumericFormat BF16 = NumericFormat::BF16;
    constexpr NumericFormat Q5K  = NumericFormat::GGML_Q5_K;
    constexpr NumericFormat W8   = NumericFormat::W8G32_F16S;
    LayerPlan l{};
    l.attention_norm = bind_vector(binder, p + "attention_norm", F32, kHidden);
    l.hc_attention   = bind_mhc(binder, p + "hc_attention");
    l.hc_ffn         = bind_mhc(binder, p + "hc_ffn");
    l.q_a            = bind_weight(binder, p + "attention/q_a", W8, kQueryRank, kHidden);
    l.q_a_norm       = bind_vector(binder, p + "attention/q_a_norm", F32, kQueryRank);
    l.q_b            = bind_weight(binder, p + "attention/q_b", Q5K, kQueryDim, kQueryRank);
    l.kv             = bind_weight(binder, p + "attention/kv", W8, kKvDim, kHidden);
    l.kv_norm        = bind_vector(binder, p + "attention/kv_norm", F32, kKvDim);
    l.sinks          = bind_vector(binder, p + "attention/sinks", F32, ops::kSparseMqaHeads);
    if (is_kv_source(layer)) {
        l.compressor_kv = bind_rows(binder, p + "compressor/kv", BF16, kKvDim, kHidden);
        if (compress_ratio(layer) == 2) {
            l.compressor_gate = bind_rows(binder, p + "compressor/gate", BF16, kKvDim, kHidden);
        }
        l.compressor_norm = bind_vector(binder, p + "compressor/norm", F32, kKvDim);
        l.index_key       = bind_rows(binder, p + "indexer/key", BF16, kIndexDim, kKvDim);
        l.index_key_norm  = bind_vector(binder, p + "indexer/key_norm", F32, kIndexDim);
    }
    if (is_index_layer(layer)) {
        l.index_query_b =
            bind_rows(binder, p + "indexer/query_b", BF16, kIndexQueryDim, kQueryRank);
        l.index_head_weights =
            bind_rows(binder, p + "indexer/head_weights", BF16, ops::kIndexHeads, kHidden);
    }
    l.output_a = WeightPlan{artifact::bind_device_tensor(
                                binder, p + "attention/output_a", Q5K,
                                {u64(kOutputGroups), u64(kOutputRank), u64(kOutputLatentCols)}),
                            Q5K, kGroupedRows, kOutputLatentCols};
    l.output_b = bind_weight(binder, p + "attention/output_b", Q5K, kHidden, kOutputLatent);
    if (engram_index(layer) >= 0) {
        l.engram_kv = bind_weight(binder, p + "engram/kv", Q5K, kEngramOutputs, ops::kEngramInput);
        l.engram_gate = bind_rows(binder, p + "engram/gate", F32, ops::kMhcCopies, kHidden);
    }
    l.ffn_norm          = bind_vector(binder, p + "ffn_norm", F32, kHidden);
    const bool use_core = selected == "native" || selected == "cal1";
    const auto core_gate =
        bind_router_tensor(binder, p + "router/gate", BF16, kExperts, kHidden, use_core);
    const auto core_bias =
        bind_router_tensor(binder, p + "router/bias", F32, kExperts, 1, use_core);
    l.router_gate = core_gate;
    l.router_bias = core_bias;
    for (std::size_t i = 0; i < profiles.size(); ++i) {
        const auto& binding = profiles[i];
        if (!binding) { continue; }
        const auto& active     = *binding;
        const auto name        = kExpandedExpertProfiles[i].name;
        const bool materialize = selected == name;
        const auto prefix      = p + "router/" + std::string(name) + "/";
        const auto gate = bind_router_tensor(binder, prefix + "gate", BF16, active.router_stride,
                                             kHidden, materialize);
        const auto bias =
            bind_router_tensor(binder, prefix + "bias", F32, active.router_stride, 1, materialize);
        check_profile_router(binder.payload(core_gate.object).data, core_ids,
                             binder.payload(gate.object).data, active, 2 * kHidden);
        check_profile_router(binder.payload(core_bias.object).data, core_ids,
                             binder.payload(bias.object).data, active, 4);
        if (materialize) {
            l.router_gate = gate;
            l.router_bias = bias;
        }
    }
    l.shared_gate = bind_weight(binder, p + "shared_expert/gate", Q5K, kIntermediate, kHidden);
    l.shared_up   = bind_weight(binder, p + "shared_expert/up", Q5K, kIntermediate, kHidden);
    l.shared_down = bind_weight(binder, p + "shared_expert/down", Q5K, kHidden, kIntermediate);

    if (inventory == DecompInventory::SharedCore) {
        experts = bind_expert_planes(binder, p + "routed_experts/", expert_codecs(layer), kExperts);
    }
    return l;
}

struct DsparkStagePlan {
    TensorPlan attention_norm;
    MhcPlan hc_attention;
    MhcPlan hc_ffn;
    WeightPlan q_a;
    TensorPlan q_a_norm;
    WeightPlan q_b;
    WeightPlan kv;
    TensorPlan kv_norm;
    TensorPlan sinks;
    WeightPlan output_a;
    WeightPlan output_b;
    TensorPlan ffn_norm;
    TensorPlan router_gate;
    TensorPlan router_bias;
    WeightPlan shared_gate;
    WeightPlan shared_up;
    WeightPlan shared_down;
};

struct DsparkPlan {
    WeightPlan main_proj;
    TensorPlan main_norm;
    std::array<DsparkStagePlan, kDsparkStages> stages;
    TensorPlan norm;
    TensorPlan markov_embed;
    TensorPlan markov_head;
    TensorPlan confidence;
};

// Section 10, in the artifact's object order; the routed records stay in the file.
DsparkPlan bind_dspark(artifact::Binder& binder,
                       std::array<ExpertLayerFiles, kDsparkStages>& experts) {
    constexpr NumericFormat F32  = NumericFormat::FP32;
    constexpr NumericFormat BF16 = NumericFormat::BF16;
    constexpr NumericFormat W8   = NumericFormat::W8G32_F16S;
    DsparkPlan d{};
    d.main_proj = bind_weight(binder, "dspark/main_proj", W8, kHidden, kDsparkFeatureWidth);
    d.main_norm = bind_vector(binder, "dspark/main_norm", F32, kHidden);
    for (std::int32_t stage = 0; stage < kDsparkStages; ++stage) {
        const std::string p = "dspark/stages/" + std::to_string(stage) + "/";
        DsparkStagePlan& s  = d.stages.at(static_cast<std::size_t>(stage));
        s.attention_norm    = bind_vector(binder, p + "attention_norm", F32, kHidden);
        s.hc_attention      = bind_mhc(binder, p + "hc_attention");
        s.hc_ffn            = bind_mhc(binder, p + "hc_ffn");
        s.q_a               = bind_weight(binder, p + "attention/q_a", W8, kQueryRank, kHidden);
        s.q_a_norm          = bind_vector(binder, p + "attention/q_a_norm", F32, kQueryRank);
        s.q_b               = bind_weight(binder, p + "attention/q_b", W8, kQueryDim, kQueryRank);
        s.kv                = bind_weight(binder, p + "attention/kv", W8, kKvDim, kHidden);
        s.kv_norm           = bind_vector(binder, p + "attention/kv_norm", F32, kKvDim);
        s.sinks             = bind_vector(binder, p + "attention/sinks", F32, ops::kSparseMqaHeads);
        s.output_a =
            bind_weight(binder, p + "attention/output_a", W8, kGroupedRows, kOutputLatentCols);
        s.output_b    = bind_weight(binder, p + "attention/output_b", W8, kHidden, kOutputLatent);
        s.ffn_norm    = bind_vector(binder, p + "ffn_norm", F32, kHidden);
        s.router_gate = bind_rows(binder, p + "router/gate", BF16, kDsparkExperts, kHidden);
        s.router_bias = bind_vector(binder, p + "router/bias", F32, kDsparkExperts);
        s.shared_gate = bind_weight(binder, p + "shared_expert/gate", W8, kIntermediate, kHidden);
        s.shared_up   = bind_weight(binder, p + "shared_expert/up", W8, kIntermediate, kHidden);
        s.shared_down = bind_weight(binder, p + "shared_expert/down", W8, kHidden, kIntermediate);
        constexpr ops::IqExpertCodecPair codecs{ops::IqExpertCodec::Mxfp4,
                                                ops::IqExpertCodec::Mxfp4};
        const ObjectHandle gate_up =
            artifact::bind_tensor(binder, p + "routed_experts/gate_up", NumericFormat::MXFP4_E2M1,
                                  {u64(kDsparkExperts), u64(2 * kIntermediate), u64(kHidden)},
                                  artifact::TensorPlacement::ValidateOnly);
        const ObjectHandle down =
            artifact::bind_tensor(binder, p + "routed_experts/down", NumericFormat::MXFP4_E2M1,
                                  {u64(kDsparkExperts), u64(kHidden), u64(kIntermediate)},
                                  artifact::TensorPlacement::ValidateOnly);
        // Provenance only: the checkpoint id of each local expert.
        static_cast<void>(artifact::bind_tensor(binder, p + "routed_experts/kept_experts",
                                                NumericFormat::I32, {u64(kDsparkExperts)},
                                                artifact::TensorPlacement::ValidateOnly));
        const auto range = [&](ObjectHandle handle, std::int64_t plane_bytes) {
            const artifact::PayloadSpan payload = binder.payload(handle);
            if (payload.data.size() != static_cast<std::size_t>(plane_bytes) * kDsparkExperts) {
                throw artifact::ArtifactError(p + "routed_experts: plane bytes differ from MXFP4");
            }
            return artifact::FileRange{payload.absolute_offset, payload.data.size()};
        };
        experts.at(static_cast<std::size_t>(stage)) = ExpertLayerFiles{
            .gate_up = range(gate_up, ops::iq_gate_up_plane_bytes(codecs.gate_up)),
            .down    = range(down, ops::iq_down_plane_bytes(codecs.down)),
            .codecs  = codecs,
        };
    }
    d.norm         = bind_vector(binder, "dspark/norm", F32, kHidden);
    d.markov_embed = bind_rows(binder, "dspark/markov_embed", BF16, kVocab, ops::kDsparkMarkovRank);
    d.markov_head  = bind_rows(binder, "dspark/markov_head", BF16, kVocab, ops::kDsparkMarkovRank);
    d.confidence   = bind_vector(binder, "dspark/confidence", F32, ops::kDsparkConfidenceWidth);
    return d;
}

} // namespace

struct BoundModel {
    std::span<const std::byte> expert_keep;
    artifact::MaterializationPlan plan;
    ObjectHandle vocabulary;
    WeightPlan embedding;
    TensorPlan output_norm;
    WeightPlan head;
    std::array<LayerPlan, kLayers> layers;
    std::vector<std::int32_t> token_map;
    std::array<std::array<std::int64_t, kEngramMaxNgram>, kEngramLayers> multipliers{};
    EngramHash::Table head_sizes{};
    EngramHash::Table head_offsets{};
    ExpertRecordFiles experts;
    std::optional<DsparkPlan> dspark;
};

namespace {

// Applies --expert-primary-pins (bind_expert_inventory) to the bound decomp inventory.
void apply_primary_pins(ExpertRecordFiles& experts, std::string_view pins) {
    const bool automatic = pins.empty() || pins == "auto";
    if (experts.profile != "decomp") {
        if (automatic) { return; }
        throw std::invalid_argument("--expert-primary-pins requires the decomp expert profile");
    }
    const bool marked = experts.mixed_layers.has_value();
    static_cast<void>(experts.codec_slots()); // refuses a pack with too many codecs
    if (automatic && !marked) { return; }
    if (!marked) {
        std::array<std::vector<ExpertRecordFile>, kLayers> typed;
        for (std::size_t layer = 0; layer < typed.size(); ++layer) {
            typed[layer] = experts.layer_records(layer);
        }
        experts.mixed_layers = std::move(typed);
    }
    if (pins == "none") { return; }
    const auto& last = experts.active.back();
    experts.primary_pins.assign(static_cast<std::size_t>(last.active_offset) + last.records.size(),
                                false);
    const auto slot_of = [&](std::size_t layer, const ExpertReference& ref) {
        return static_cast<std::size_t>(experts.active[layer].active_offset) +
               static_cast<std::size_t>(ref.router_row);
    };
    if (automatic) {
        for (std::size_t layer = 0; layer < experts.active.size(); ++layer) {
            for (const auto& ref : experts.active[layer].records) {
                const auto pair = experts.mixed_layers->at(layer).at(ref.router_row).codecs;
                experts.primary_pins.at(slot_of(layer, ref)) =
                    !ops::iq_codec_traits(pair.gate_up).helper_default ||
                    !ops::iq_codec_traits(pair.down).helper_default;
            }
        }
        return;
    }
    const std::string path(pins);
    std::ifstream file(path);
    if (!file) { throw std::invalid_argument("--expert-primary-pins: cannot read " + path); }
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty() || line.front() == '#') { continue; }
        std::size_t layer = 0;
        int source        = 0;
        const char* end   = line.data() + line.size();
        const auto first  = std::from_chars(line.data(), end, layer);
        const bool split  = first.ec == std::errc{} && first.ptr != end && *first.ptr == ':';
        const auto second = split ? std::from_chars(first.ptr + 1, end, source) : first;
        if (!split || second.ec != std::errc{} || second.ptr != end ||
            layer >= experts.active.size()) {
            throw std::invalid_argument("--expert-primary-pins: expected layer:source, got " +
                                        line);
        }
        const auto& records = experts.active[layer].records;
        const auto ref      = std::ranges::find(records, source, &ExpertReference::source_id);
        if (ref == records.end()) {
            throw std::invalid_argument("--expert-primary-pins: inactive record " + line);
        }
        experts.primary_pins.at(slot_of(layer, *ref)) = true;
    }
    if (file.bad()) {
        throw std::invalid_argument("--expert-primary-pins: failed reading " + path);
    }
}

BoundModel bind_model(const artifact::Reader& reader, std::string_view expert_profile,
                      std::string_view expert_primary_pins) {
    const artifact::ArtifactIdentity& identity = reader.identity();
    if (identity.model_id != kModelId || identity.weights_id != kWeightsId) {
        throw artifact::ArtifactError("artifact is " + identity.model_id + "/" +
                                      identity.weights_id + ", not " + std::string(kModelId) + "/" +
                                      std::string(kWeightsId));
    }
    artifact::Binder binder(reader);
    BoundModel bound;
    bound.vocabulary                          = artifact::bind_raw_resource(binder, kVocabulary);
    constexpr std::string_view embedding_name = "text/token_embedding";
    const auto* embedding = std::get_if<artifact::TensorDescriptor>(binder.find(embedding_name));
    if (embedding == nullptr || (embedding->format != NumericFormat::BF16 &&
                                 embedding->format != NumericFormat::GGML_Q5_K)) {
        throw artifact::ArtifactError("text/token_embedding: expected BF16 or GGML_Q5_K tensor");
    }
    bound.embedding   = WeightPlan{artifact::bind_tensor(binder, embedding_name, embedding->format,
                                                         {u64(kVocab), u64(kHidden)},
                                                         artifact::TensorPlacement::MappedHost),
                                   embedding->format, kVocab, kHidden};
    bound.output_norm = bind_vector(binder, "text/output_norm", NumericFormat::FP32, kHidden);
    bound.head        = bind_weight(binder, "text/head", NumericFormat::GGML_Q5_K, kVocab, kHidden);

    // Host-read constants (Section 5); EngramHash validates their bounds.
    const auto host_tensor = [&](std::string_view name,
                                 std::initializer_list<std::uint64_t> shape) {
        const ObjectHandle handle = artifact::bind_tensor(binder, name, NumericFormat::I32, shape,
                                                          artifact::TensorPlacement::ValidateOnly);
        return binder.payload(handle).data;
    };
    const std::span<const std::byte> token_map = host_tensor(kTokenMap, {u64(kVocab)});
    bound.token_map.resize(static_cast<std::size_t>(kVocab));
    std::memcpy(bound.token_map.data(), token_map.data(), token_map.size());
    const std::vector<std::int64_t> multipliers =
        read_i64_pairs(host_tensor(kMultipliers, {u64(kEngramLayers), u64(kEngramMaxNgram), 2}));
    const std::vector<std::int64_t> sizes =
        read_i64_pairs(host_tensor(kHeadSizes, {u64(kEngramLayers), u64(kEngramColumns), 2}));
    const std::vector<std::int64_t> offsets =
        read_i64_pairs(host_tensor(kHeadOffsets, {u64(kEngramLayers), u64(kEngramColumns), 2}));
    for (std::size_t e = 0; e < kEngramLayers; ++e) {
        for (std::size_t n = 0; n < kEngramMaxNgram; ++n) {
            bound.multipliers.at(e).at(n) = multipliers.at(e * kEngramMaxNgram + n);
        }
        for (std::size_t c = 0; c < kEngramColumns; ++c) {
            bound.head_sizes.at(e).at(c)   = sizes.at(e * kEngramColumns + c);
            bound.head_offsets.at(e).at(c) = offsets.at(e * kEngramColumns + c);
        }
    }
    bound.expert_keep = host_tensor(kKeptExperts, {u64(kLayers), u64(kExperts)});

    auto& experts    = bound.experts;
    experts.artifact = reader.path();
    std::array<bool, kExpandedExpertProfiles.size()> present{};
    std::string_view default_profile = "native";
    for (std::size_t i = 0; i < present.size(); ++i) {
        const auto name = kExpandedExpertProfiles[i].name;
        present[i]      = binder.contains("text/layers/0/router/" + std::string(name) + "/rows");
        if (present[i]) {
            if (default_profile == "native") { default_profile = "cal1"; }
            if (name == "code") { default_profile = name; }
            if (expert_profile == name) { experts.profile = name; }
        }
    }
    const bool decomp_present = binder.contains("text/layers/0/router/decomp/rows");
    const bool marked_decomp  = binder.contains(kDecompCodecInventoryVersion);
    auto inventory            = DecompInventory::SharedCore;
    if (marked_decomp) {
        inventory = static_cast<DecompInventory>(
            read_u32_le(host_tensor(kDecompCodecInventoryVersion, {1}), 0));
        if (!decomp_present ||
            (inventory != DecompInventory::SharedCore && inventory != DecompInventory::Separate)) {
            throw artifact::ArtifactError("Invalid DeepSeek decomp codec inventory marker");
        }
    }
    if (inventory == DecompInventory::Separate) {
        if (present[0] || (!expert_profile.empty() && expert_profile != "decomp")) {
            throw artifact::ArtifactError(
                "A separate DeepSeek decomp inventory holds and serves only the decomp profile");
        }
        experts.profile = "decomp";
    } else if (expert_profile.empty()) {
        experts.profile = default_profile;
    } else if (expert_profile == "cal1" && default_profile != "native") {
        experts.profile = "cal1";
    } else if (!experts.expanded()) {
        throw artifact::ArtifactError("DeepSeek expert profile is not present in the artifact");
    }
    if (experts.profiled() &&
        (artifact_checkpoint(reader) != Checkpoint::V1214 ||
         !std::ranges::equal(bound.expert_keep, std::as_bytes(std::span{kExpertKeep1214})))) {
        throw artifact::ArtifactError(
            "DeepSeek expert profiles require 1214 with canonical cal1 core IDs");
    }
    if (decomp_present) {
        const auto minimum = read_i64_pairs(host_tensor(kDecompMirrorFloor, {2})).front();
        if (minimum < 0) { throw artifact::ArtifactError("Negative decomp Hot mirror floor"); }
        if (experts.profile == "decomp") {
            experts.hot_mirror_min_bytes = static_cast<std::uint64_t>(minimum);
        }
    }
    if (marked_decomp && experts.profile == "decomp") { experts.mixed_layers.emplace(); }
    std::int32_t offset           = 0;
    std::size_t code_extra_offset = 0;
    for (std::int32_t layer = 0; layer < kLayers; ++layer) {
        const auto index = static_cast<std::size_t>(layer);
        std::array<std::int32_t, kExperts> core{};
        std::memcpy(core.data(), bound.expert_keep.data() + index * sizeof(core), sizeof(core));
        auto& active = experts.active[index];
        std::array<std::optional<LayerExperts>, kExpandedExpertProfiles.size()> profiles;
        std::optional<std::size_t> selected;
        std::optional<std::size_t> pending_mixed;
        const auto prefix = "text/layers/" + std::to_string(layer) + "/";
        for (std::size_t i = 0; i < profiles.size(); ++i) {
            if (!present[i]) { continue; }
            const auto& profile    = kExpandedExpertProfiles[i];
            const auto rows_name   = prefix + "router/" + std::string(profile.name) + "/rows";
            const auto* descriptor = binder.find(rows_name);
            const auto* tensor     = descriptor == nullptr
                                         ? nullptr
                                         : std::get_if<artifact::TensorDescriptor>(descriptor);
            const bool separate =
                profile.name == "decomp" && inventory == DecompInventory::Separate;
            const auto min_width = separate ? ops::kIqMinExpertsPerLayer : kExperts;
            if (tensor == nullptr || tensor->shape.size() != 2 ||
                tensor->shape[0] < u64(min_width) || tensor->shape[0] > u64(profile.max_width)) {
                throw artifact::ArtifactError(rows_name + ": missing or invalid profile width");
            }
            const auto width = static_cast<std::int32_t>(tensor->shape[0]);
            const auto rows  = host_tensor(rows_name, {u64(width), 3});
            std::vector<std::int32_t> refs(3 * static_cast<std::size_t>(width));
            std::memcpy(refs.data(), rows.data(), rows.size());
            if (separate) {
                pending_mixed = i;
                profiles[i]   = bind_separate_layer(refs, offset);
                selected      = i;
                continue;
            }
            const auto count = width - kExperts;
            std::vector<std::int32_t> extra(count);
            const auto extra_prefix = prefix + std::string(profile.extra_path);
            if (count != 0) {
                const auto ids = host_tensor(extra_prefix + "source_ids", {u64(count)});
                std::memcpy(extra.data(), ids.data(), ids.size());
            }
            if (profile.name == "code") {
                if (width != kCodeWidths[index] ||
                    !std::ranges::equal(
                        extra, std::span{kCodeExtraIds}.subspan(code_extra_offset, count))) {
                    throw artifact::ArtifactError(
                        "DeepSeek expert profile: unexpected v4 code extra IDs");
                }
                code_extra_offset += static_cast<std::size_t>(count);
            }
            auto bound_profile = bind_profile_layer(core, extra, refs, width, offset);
            if (marked_decomp && profile.name == "decomp") {
                pending_mixed = i;
                profiles[i]   = std::move(bound_profile);
                if (experts.profile == profile.name) { selected = i; }
                continue;
            }
            auto iq_extras           = count;
            const auto native_prefix = extra_prefix + "native/";
            if (profile.name == "decomp" && binder.contains(native_prefix + "source_ids")) {
                const auto* native = std::get_if<artifact::TensorDescriptor>(
                    binder.find(native_prefix + "source_ids"));
                if (native == nullptr || native->shape.size() != 1 || native->shape[0] == 0 ||
                    native->shape[0] > u64(width)) {
                    throw artifact::ArtifactError("invalid source MXFP4 overlay width");
                }
                const auto data = host_tensor(native_prefix + "source_ids", {native->shape[0]});
                std::vector<std::int32_t> ids(native->shape[0]);
                std::memcpy(ids.data(), data.data(), data.size());
                auto& records = bound_profile.records;
                auto next     = records.begin();
                for (std::size_t j = 0; j < ids.size(); ++j) {
                    next = std::ranges::find(std::ranges::subrange(next, records.end()), ids[j],
                                             &ExpertReference::source_id);
                    if (next == records.end()) {
                        throw artifact::ArtifactError(
                            "invalid or unsorted source MXFP4 overlay ID");
                    }
                    next->native_slot = static_cast<std::int32_t>(j);
                    iq_extras -= static_cast<std::int32_t>(next->physical_slot >= kExperts);
                    ++next;
                }
                const auto planes = bind_expert_planes(
                    binder, native_prefix, {ops::IqExpertCodec::Mxfp4, ops::IqExpertCodec::Mxfp4},
                    static_cast<std::int32_t>(ids.size()));
                if (experts.profile == profile.name) { experts.native_layers[index] = planes; }
            }
            if (iq_extras != 0) {
                const auto planes =
                    bind_expert_planes(binder, extra_prefix, expert_codecs(layer), iq_extras);
                if (experts.profile == profile.name) { experts.extra_layers[index] = planes; }
            }
            profiles[i] = std::move(bound_profile);
            if (experts.profile == profile.name) { selected = i; }
        }
        bound.layers[index] = bind_layer(binder, layer, experts.layers[index], profiles, core,
                                         experts.profile, inventory);
        if (pending_mixed) {
            auto records = bind_codec_buckets(
                binder, prefix + std::string(kExpandedExpertProfiles[*pending_mixed].extra_path),
                profiles[*pending_mixed].value(), experts.layers[index], inventory);
            if (experts.mixed_layers) { experts.mixed_layers->at(index) = std::move(records); }
        }
        if (selected) {
            active = std::move(profiles[*selected]).value();
        } else {
            active.active_offset = offset;
            active.records.reserve(kExperts);
            for (std::int32_t row = 0; row < kExperts; ++row) {
                active.records.push_back({core[row], row, row});
            }
        }
        offset += static_cast<std::int32_t>(active.records.size());
    }
    if (binder.contains("dspark/main_proj")) {
        bound.experts.dspark.emplace();
        bound.dspark = bind_dspark(binder, *bound.experts.dspark);
    }
    bound.plan = binder.finish();
    apply_primary_pins(bound.experts, expert_primary_pins);
    return bound;
}

} // namespace

ExpertRecordFile ExpertLayerFiles::record(std::size_t slot) const {
    const auto range = [slot](artifact::FileRange planes, std::int64_t plane_bytes) {
        const auto bytes = static_cast<std::uint64_t>(plane_bytes);
        if (bytes == 0 || slot >= planes.bytes / bytes) {
            throw std::out_of_range("DeepSeek expert tensor slot exceeds bound plane count");
        }
        return artifact::FileRange{planes.offset + slot * bytes, bytes};
    };
    return {range(gate_up, ops::iq_gate_up_plane_bytes(codecs.gate_up)),
            range(down, ops::iq_down_plane_bytes(codecs.down)), codecs};
}

std::vector<ExpertRecordFile> ExpertRecordFiles::layer_records(std::size_t layer) const {
    if (mixed_layers) { return mixed_layers->at(layer); }
    const auto& refs = active.at(layer).records;
    std::vector<ExpertRecordFile> records;
    records.reserve(refs.size());
    std::size_t iq_extra = 0;
    for (const auto& ref : refs) {
        if (ref.native_slot >= 0) {
            records.push_back(native_layers.at(layer).record(ref.native_slot));
        } else if (ref.physical_slot < kExperts) {
            records.push_back(layers.at(layer).record(ref.physical_slot));
        } else {
            records.push_back(extra_layers.at(layer).record(iq_extra++));
        }
    }
    return records;
}

LoadedModel::LoadedModel(const artifact::Reader& reader, DeviceContext& device,
                         artifact::LoadProgress* progress, std::string_view expert_profile,
                         std::string_view expert_primary_pins,
                         std::string_view expert_placement_counts)
    : LoadedModel(reader, device, progress, bind_model(reader, expert_profile, expert_primary_pins),
                  expert_placement_counts) {}

std::string LoadedModel::continuation_content_identity(const artifact::Reader& reader,
                                                       bool dspark) const {
    if (!experts_.profiled()) { return reader.all_tensors_content_identity(); }
    std::array<std::string, kExpandedExpertProfiles.size()> router_paths;
    for (std::size_t i = 0; i < router_paths.size(); ++i) {
        router_paths[i] = "/router/" + std::string(kExpandedExpertProfiles[i].name) + "/";
    }
    std::vector<artifact::TensorContentSelection> selected;
    selected.reserve(reader.objects().size());
    for (const auto& object : reader.objects()) {
        const auto* tensor = std::get_if<artifact::TensorDescriptor>(&object);
        if (tensor == nullptr) { continue; }
        const std::string_view name = tensor->name;
        const bool core_router = name.starts_with("text/layers/") &&
                                 (name.ends_with("/router/gate") || name.ends_with("/router/bias"));
        if (name == kDecompMirrorFloor ||
            (name == kDecompCodecInventoryVersion && !experts_.mixed_layers) ||
            (core_router && experts_.expanded()) || (!dspark && name.starts_with("dspark/"))) {
            continue;
        }
        bool active = true;
        for (std::size_t i = 0; i < router_paths.size(); ++i) {
            const auto& profile = kExpandedExpertProfiles[i];
            if (name.find(router_paths[i]) != std::string_view::npos ||
                name.find(profile.extra_path) != std::string_view::npos) {
                active = experts_.profile == profile.name;
                break;
            }
        }
        if (active) { selected.push_back({name, std::nullopt}); }
    }
    return reader.tensor_content_identity(selected);
}

namespace {

[[noreturn]] void reject_counts(const std::string& what) {
    throw std::invalid_argument("--expert-placement-counts: " + what);
}

std::string sha256_hex(std::string_view content) {
    std::array<unsigned char, 32> digest{};
    unsigned bytes = 0;
    if (EVP_Digest(content.data(), content.size(), digest.data(), &bytes, EVP_sha256(), nullptr) !=
            1 ||
        bytes != digest.size()) {
        throw std::runtime_error("cannot compute the SHA-256 of the placement counts");
    }
    constexpr std::string_view hex = "0123456789abcdef";
    std::string text;
    for (const auto value : digest) {
        text += hex[value >> 4U];
        text += hex[value & 15U];
    }
    return text;
}

} // namespace

std::vector<std::uint64_t> read_placement_counts(const ExpertRecordFiles& experts,
                                                 std::string_view pinned_file) {
    const std::size_t colon = pinned_file.find(':');
    if (colon != 64 || colon + 1 == pinned_file.size()) { reject_counts("expected SHA256:FILE"); }
    const std::string name(pinned_file.substr(colon + 1));
    std::ifstream file(name, std::ios::binary);
    if (!file) { reject_counts("cannot read " + name); }
    const std::string content{std::istreambuf_iterator<char>(file), {}};
    if (sha256_hex(content) != pinned_file.substr(0, colon)) {
        reject_counts(name + " does not have the given SHA-256");
    }

    constexpr std::size_t source_width = kCheckpointExperts;
    // The slot of each active expert, by layer and source ID.
    std::vector<std::optional<std::size_t>> slots(experts.active.size() * source_width);
    std::size_t records = 0;
    for (std::size_t layer = 0; layer < experts.active.size(); ++layer) {
        for (const auto& record : experts.active[layer].records) {
            slots.at(layer * source_width + static_cast<std::size_t>(record.source_id)) = records++;
        }
    }
    std::vector<std::optional<std::uint64_t>> given(records);
    std::istringstream lines(content);
    std::string line;
    while (std::getline(lines, line)) {
        if (line.empty() || line.front() == '#') { continue; }
        std::size_t layer   = 0;
        std::size_t source  = 0;
        std::uint64_t count = 0;
        const char* end     = line.data() + line.size();
        // Each number must be followed by `separator`, or by the end of the line after the last.
        const auto number = [end](const char* at, char separator, auto& value) -> const char* {
            if (at == nullptr) { return nullptr; }
            const auto [next, error] = std::from_chars(at, end, value);
            if (error != std::errc{}) { return nullptr; }
            if (separator == '\0') { return next == end ? next : nullptr; }
            return next != end && *next == separator ? next + 1 : nullptr;
        };
        const char* at = number(line.data(), ':', layer);
        at             = number(at, ' ', source);
        at             = number(at, '\0', count);
        if (at == nullptr) { reject_counts("expected layer:source count, got " + line); }
        const bool inside = layer < experts.active.size() && source < source_width;
        const auto record = inside ? slots[layer * source_width + source] : std::nullopt;
        if (!record) { reject_counts("the pack has no expert for " + line); }
        auto& slot = given[*record];
        if (slot) { reject_counts("a second count: " + line); }
        slot = count;
    }
    const auto missing = std::ranges::count(given, false, &std::optional<std::uint64_t>::has_value);
    if (missing != 0) {
        reject_counts("no count for " + std::to_string(missing) + " of the pack's experts");
    }
    std::vector<std::uint64_t> counts(records);
    std::ranges::transform(given, counts.begin(), [](const auto& count) { return count.value(); });
    return counts;
}

namespace {

std::vector<std::uint64_t> selected_route_prior(Checkpoint checkpoint, const BoundModel& bound,
                                                std::string_view pinned_counts) {
    if (!pinned_counts.empty()) {
        if (bound.experts.profile != "decomp") {
            throw std::invalid_argument(
                "--expert-placement-counts requires the decomp expert profile");
        }
        return read_placement_counts(bound.experts, pinned_counts);
    }
    if (bound.experts.profile != "decomp") {
        const auto counts =
            expert_route_prior(checkpoint, bound.expert_keep, bound.experts.profile);
        return {counts.begin(), counts.end()};
    }
    constexpr std::size_t source_width = kCheckpointExperts;
    std::vector<std::uint64_t> counts;
    const auto& active = bound.experts.active;
    counts.reserve(static_cast<std::size_t>(active.back().active_offset) +
                   active.back().records.size());
    for (std::size_t layer = 0; layer < active.size(); ++layer) {
        for (const auto& record : active[layer].records) {
            counts.push_back(kFullRouteCounts1214[layer * source_width +
                                                  static_cast<std::size_t>(record.source_id)]);
        }
    }
    return counts;
}

} // namespace

ExpertInventory bind_expert_inventory(const artifact::Reader& reader, std::string_view profile,
                                      std::string_view primary_pins,
                                      std::string_view placement_counts) {
    auto bound  = bind_model(reader, profile, primary_pins);
    auto counts = selected_route_prior(artifact_checkpoint(reader), bound, placement_counts);
    return {.files = std::move(bound.experts), .counts = std::move(counts)};
}

LoadedModel::LoadedModel(const artifact::Reader& reader, DeviceContext& device,
                         artifact::LoadProgress* progress, BoundModel bound,
                         std::string_view expert_placement_counts)
    : checkpoint_(artifact_checkpoint(reader)),
      expert_counts_(selected_route_prior(checkpoint_, bound, expert_placement_counts)),
      dense_(artifact::materialize(reader, bound.plan, device, progress)),
      engram_hash_(std::move(bound.token_map), bound.multipliers, bound.head_sizes,
                   bound.head_offsets),
      experts_(std::move(bound.experts)) {
    const std::array<artifact::TensorContentSelection, 4> binding{{
        {kMultipliers, std::nullopt},
        {kHeadOffsets, std::nullopt},
        {kHeadSizes, std::nullopt},
        {kTokenMap, std::nullopt},
    }};
    // The first 64 characters are the counts' SHA-256.
    const std::string counts_id(expert_placement_counts.empty()
                                    ? std::string_view("compiled")
                                    : expert_placement_counts.substr(0, 64));
    std::fprintf(stderr, "deepseek expert placement counts=%s\n", counts_id.c_str());
    engram_binding_                         = reader.tensor_content_identity(binding);
    const std::vector<std::byte> vocabulary = dense_.take_resource_bytes(bound.vocabulary);
    vocabulary_.assign(reinterpret_cast<const char*>(vocabulary.data()), vocabulary.size());

    const artifact::MaterializedArtifact& d = dense_;
    view_.embedding                         = weight_of(d, bound.embedding);
    view_.output_norm                       = tensor_of(d, bound.output_norm);
    view_.head                              = weight_of(d, bound.head);
    for (std::size_t i = 0; i < view_.layers.size(); ++i) {
        const LayerPlan& l = bound.layers.at(i);
        const auto layer   = static_cast<std::int32_t>(i);
        LayerWeights& w    = view_.layers.at(i);
        w.attention_norm   = tensor_of(d, l.attention_norm);
        w.hc_attention     = mhc_of(d, l.hc_attention);
        w.hc_ffn           = mhc_of(d, l.hc_ffn);
        w.q_a              = weight_of(d, l.q_a);
        w.q_a_norm         = tensor_of(d, l.q_a_norm);
        w.q_b              = weight_of(d, l.q_b);
        w.kv               = weight_of(d, l.kv);
        w.kv_norm          = tensor_of(d, l.kv_norm);
        w.sinks            = tensor_of(d, l.sinks);
        if (is_kv_source(layer)) {
            w.compressor = CompressorWeights{
                .kv   = tensor_of(d, l.compressor_kv),
                .gate = compress_ratio(layer) == 2 ? tensor_of(d, l.compressor_gate) : Tensor(),
                .norm = tensor_of(d, l.compressor_norm),
                .index_key      = tensor_of(d, l.index_key),
                .index_key_norm = tensor_of(d, l.index_key_norm),
            };
        }
        if (is_index_layer(layer)) {
            w.indexer =
                IndexerWeights{tensor_of(d, l.index_query_b), tensor_of(d, l.index_head_weights)};
        }
        w.output_a = weight_of(d, l.output_a);
        w.output_b = weight_of(d, l.output_b);
        if (engram_index(layer) >= 0) {
            w.engram = EngramWeights{weight_of(d, l.engram_kv), tensor_of(d, l.engram_gate)};
        }
        w.ffn_norm      = tensor_of(d, l.ffn_norm);
        w.router_gate   = tensor_of(d, l.router_gate);
        w.router_bias   = tensor_of(d, l.router_bias);
        w.shared_gate   = weight_of(d, l.shared_gate);
        w.shared_up     = weight_of(d, l.shared_up);
        w.shared_down   = weight_of(d, l.shared_down);
        w.expert_codecs = expert_codecs(layer);
    }
    if (bound.dspark) {
        const DsparkPlan& p = *bound.dspark;
        DsparkWeights& w    = view_.dspark.emplace();
        w.main_proj         = weight_of(d, p.main_proj);
        w.main_norm         = tensor_of(d, p.main_norm);
        for (std::size_t i = 0; i < w.stages.size(); ++i) {
            const DsparkStagePlan& sp = p.stages.at(i);
            DsparkStageWeights& s     = w.stages.at(i);
            s.attention_norm          = tensor_of(d, sp.attention_norm);
            s.hc_attention            = mhc_of(d, sp.hc_attention);
            s.hc_ffn                  = mhc_of(d, sp.hc_ffn);
            s.q_a                     = weight_of(d, sp.q_a);
            s.q_a_norm                = tensor_of(d, sp.q_a_norm);
            s.q_b                     = weight_of(d, sp.q_b);
            s.kv                      = weight_of(d, sp.kv);
            s.kv_norm                 = tensor_of(d, sp.kv_norm);
            s.sinks                   = tensor_of(d, sp.sinks);
            s.output_a                = weight_of(d, sp.output_a);
            s.output_b                = weight_of(d, sp.output_b);
            s.ffn_norm                = tensor_of(d, sp.ffn_norm);
            s.router_gate             = tensor_of(d, sp.router_gate);
            s.router_bias             = tensor_of(d, sp.router_bias);
            s.shared_gate             = weight_of(d, sp.shared_gate);
            s.shared_up               = weight_of(d, sp.shared_up);
            s.shared_down             = weight_of(d, sp.shared_down);
        }
        w.norm         = tensor_of(d, p.norm);
        w.markov_embed = tensor_of(d, p.markov_embed);
        w.markov_head  = tensor_of(d, p.markov_head);
        w.confidence   = tensor_of(d, p.confidence);
    }
}

} // namespace ninfer::targets::deepseek_v4_1_flash
