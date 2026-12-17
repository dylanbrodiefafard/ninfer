#include "targets/deepseek_v4_1_flash/impl/load/model.h"

#include "targets/deepseek_v4_1_flash/impl/runtime/expert_route_prior.h"

#include "targets/deepseek_v4_1_flash/impl/config.h"

#include "artifact/binder.h"
#include "artifact/typed_binding.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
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

// Section 6, in the artifact's object order.
LayerPlan bind_layer(artifact::Binder& binder, std::int32_t layer, ExpertLayerFiles& experts) {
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
    l.ffn_norm    = bind_vector(binder, p + "ffn_norm", F32, kHidden);
    l.router_gate = bind_rows(binder, p + "router/gate", BF16, kExperts, kHidden);
    l.router_bias = bind_vector(binder, p + "router/bias", F32, kExperts);
    l.shared_gate = bind_weight(binder, p + "shared_expert/gate", Q5K, kIntermediate, kHidden);
    l.shared_up   = bind_weight(binder, p + "shared_expert/up", Q5K, kIntermediate, kHidden);
    l.shared_down = bind_weight(binder, p + "shared_expert/down", Q5K, kHidden, kIntermediate);

    // The routed records stay in the file; the Program reads them into their placement.
    const ops::IqExpertCodecPair codecs = expert_codecs(layer);
    const ObjectHandle gate_up =
        artifact::bind_tensor(binder, p + "routed_experts/gate_up", iq_format(codecs.gate_up),
                              {u64(kExperts), u64(2 * kIntermediate), u64(kHidden)},
                              artifact::TensorPlacement::ValidateOnly);
    const ObjectHandle down = artifact::bind_tensor(
        binder, p + "routed_experts/down", iq_format(codecs.down),
        {u64(kExperts), u64(kHidden), u64(kIntermediate)}, artifact::TensorPlacement::ValidateOnly);
    const auto range = [&](ObjectHandle handle, std::int64_t plane_bytes) {
        const artifact::PayloadSpan payload = binder.payload(handle);
        if (payload.data.size() != static_cast<std::size_t>(plane_bytes) * kExperts) {
            throw artifact::ArtifactError(p + "routed_experts: plane bytes differ from the codec");
        }
        return artifact::FileRange{payload.absolute_offset, payload.data.size()};
    };
    experts = ExpertLayerFiles{
        .gate_up = range(gate_up, ops::iq_gate_up_plane_bytes(codecs.gate_up)),
        .down    = range(down, ops::iq_down_plane_bytes(codecs.down)),
        .codecs  = codecs,
    };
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

BoundModel bind_model(const artifact::Reader& reader) {
    const artifact::ArtifactIdentity& identity = reader.identity();
    if (identity.model_id != kModelId || identity.weights_id != kWeightsId) {
        throw artifact::ArtifactError("artifact is " + identity.model_id + "/" +
                                      identity.weights_id + ", not " + std::string(kModelId) + "/" +
                                      std::string(kWeightsId));
    }
    artifact::Binder binder(reader);
    BoundModel bound;
    bound.vocabulary = artifact::bind_raw_resource(binder, kVocabulary);
    bound.embedding  = WeightPlan{
        artifact::bind_tensor(binder, "text/token_embedding", NumericFormat::GGML_Q5_K,
                              {u64(kVocab), u64(kHidden)}, artifact::TensorPlacement::MappedHost),
        NumericFormat::GGML_Q5_K, kVocab, kHidden};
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

    bound.experts.artifact = reader.path();
    for (std::int32_t layer = 0; layer < kLayers; ++layer) {
        bound.layers.at(static_cast<std::size_t>(layer)) =
            bind_layer(binder, layer, bound.experts.layers.at(static_cast<std::size_t>(layer)));
    }
    if (binder.contains("dspark/main_proj")) {
        bound.experts.dspark.emplace();
        bound.dspark = bind_dspark(binder, *bound.experts.dspark);
    }
    bound.plan = binder.finish();
    return bound;
}

} // namespace

LoadedModel::LoadedModel(const artifact::Reader& reader, DeviceContext& device,
                         artifact::LoadProgress* progress)
    : LoadedModel(reader, device, progress, bind_model(reader)) {}

LoadedModel::LoadedModel(const artifact::Reader& reader, DeviceContext& device,
                         artifact::LoadProgress* progress, BoundModel bound)
    : checkpoint_(artifact_checkpoint(reader)),
      expert_counts_(expert_route_prior(checkpoint_, bound.expert_keep)),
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
