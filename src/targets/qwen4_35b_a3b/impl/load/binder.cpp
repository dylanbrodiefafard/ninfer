#include "targets/qwen4_35b_a3b/impl/load/binder.h"

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "artifact/typed_binding.h"
#include "core/device.h"
#include "core/startup_phase.h"

#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::targets::qwen4_35b_a3b {
namespace {

using artifact::NumericFormat;
using artifact::ObjectHandle;

constexpr std::array<std::string_view, 6> kFrontendResources = {
    "frontend/tokenizer.json",           "frontend/tokenizer_config.json",
    "frontend/chat_template.jinja",      "frontend/generation_config.json",
    "frontend/preprocessor_config.json", "frontend/video_preprocessor_config.json",
};

constexpr std::string_view kRecords        = "text/routed_experts/records";
constexpr std::string_view kMatrixScales   = "text/routed_experts/matrix_scales";
constexpr std::int32_t kExpertMatrices     = 3; // gate, up, down
constexpr std::int32_t kRoutedExpertsTotal = kLayers * kMoeExperts;
constexpr std::string_view kModelId        = "qwen4-35b-a3b";
// The one storage contract; it fixes every object's format (artifact doc, Section 3.1).
constexpr std::string_view kWeightsId = "nvfp4-fp8";

constexpr NumericFormat kFp8 = NumericFormat::FP8_E4M3FN_ROW_BF16S;

static_assert(!kMoe.f3_records && kMoe.shared_codec == ops::MoeSharedCodec::Fp8RowScale,
              "qwen4-35b-a3b stores NVFP4G16 routed records and an FP8 row-scaled shared expert");

std::uint64_t u64(std::int32_t value) { return static_cast<std::uint64_t>(value); }

std::uint32_t read_u32_le(std::span<const std::byte> bytes, std::size_t offset,
                          std::string_view label) {
    if (offset > bytes.size() || bytes.size() - offset < sizeof(std::uint32_t)) {
        throw artifact::ArtifactError(std::string(label) + ": word is outside the payload");
    }
    std::uint32_t value = 0;
    for (std::size_t i = 0; i < sizeof(std::uint32_t); ++i) {
        value |= std::to_integer<std::uint32_t>(bytes[offset + i]) << (8U * i);
    }
    return value;
}

// One FP8 row-scaled projection, an NVFP4 drafter projection or the BF16 embedding.
struct MatrixPlan {
    ObjectHandle object;
    NumericFormat format       = NumericFormat::BF16;
    std::int32_t rows          = 0;
    std::int32_t columns       = 0;
    float weight_scale_divisor = 0.0F; // NVFP4 only: the stored positive weight divisor.
};

// An FP8 row-scaled projection resident on the device.
MatrixPlan bind_fp8(artifact::Binder& binder, const std::string& name, std::int32_t rows,
                    std::int32_t columns) {
    return MatrixPlan{
        .object  = artifact::bind_device_tensor(binder, name, kFp8, {u64(rows), u64(columns)}),
        .format  = kFp8,
        .rows    = rows,
        .columns = columns};
}

// An NVFP4 projection of the DFlash2 companion, resident on the device, with its stored weight
// divisor read and checked at bind time.
MatrixPlan bind_nvfp4(artifact::Binder& binder, const std::string& name, std::int32_t rows,
                      std::int32_t columns) {
    MatrixPlan plan{.object  = artifact::bind_device_tensor(binder, name, NumericFormat::NVFP4,
                                                            {u64(rows), u64(columns)}),
                    .format  = NumericFormat::NVFP4,
                    .rows    = rows,
                    .columns = columns};
    const std::array<std::uint64_t, 2> shape = {u64(rows), u64(columns)};
    const artifact::BlockScaleGeometry geometry =
        artifact::block_scale_geometry(NumericFormat::NVFP4, shape);
    plan.weight_scale_divisor = std::bit_cast<float>(
        read_u32_le(binder.payload(plan.object).data, geometry.weight_divisor_offset, name));
    if (!std::isfinite(plan.weight_scale_divisor) || plan.weight_scale_divisor <= 0.0F) {
        throw artifact::ArtifactError(name + ": weight divisor must be finite and positive");
    }
    return plan;
}

Weight materialize_matrix(const artifact::MaterializedArtifact& materialized,
                          const MatrixPlan& plan) {
    if (plan.format != NumericFormat::NVFP4) {
        return artifact::materialized_weight(materialized, plan.object, plan.format, plan.rows,
                                             plan.columns);
    }
    const std::array<std::uint64_t, 2> shape = {u64(plan.rows), u64(plan.columns)};
    const artifact::BlockScaleGeometry geometry =
        artifact::block_scale_geometry(NumericFormat::NVFP4, shape);
    const auto* bytes = static_cast<const std::byte*>(materialized.device_data(plan.object));
    Weight out{};
    out.payload              = bytes;
    out.payload_bytes        = geometry.encoded_bytes;
    out.qtype                = QType::NVFP4;
    out.group_size           = 16;
    out.ndim                 = 2;
    out.qdata                = bytes;
    out.scales               = bytes + geometry.scale_plane_offset;
    out.n                    = plan.rows;
    out.k                    = plan.columns;
    out.group                = 16;
    out.layout               = QuantLayout::BlockScaleK16M128x4;
    out.scale_dtype          = DType::FP8_E4M3FN;
    out.shape[0]             = plan.rows;
    out.shape[1]             = plan.columns;
    out.padded_shape[0]      = plan.rows;
    out.padded_shape[1]      = plan.columns;
    out.weight_scale_divisor = plan.weight_scale_divisor;
    // The artifact stores no activation divisor: the drafter's projections run A16 routes only,
    // which never quantize the activation.
    out.input_scale_divisor = 0.0F;
    return out;
}

struct BlobPlan {
    ObjectHandle object;
    std::array<std::int32_t, 2> shape{1, 1}; // internal ne {fastest, slowest}
    NumericFormat format = NumericFormat::BF16;
};

// A contiguous BF16/FP32 tensor bound to the device. `shape` lists the artifact's rows-first
// dimensions (at most two); the internal Tensor reverses them.
BlobPlan bind_blob(artifact::Binder& binder, const std::string& name, NumericFormat format,
                   std::initializer_list<std::int32_t> shape) {
    BlobPlan plan{.format = format};
    if (shape.size() == 1) {
        plan.object = artifact::bind_device_tensor(binder, name, format, {u64(*shape.begin())});
        plan.shape  = {*shape.begin(), 1};
    } else if (shape.size() == 2) {
        const std::int32_t rows    = *shape.begin();
        const std::int32_t columns = *(shape.begin() + 1);
        plan.object = artifact::bind_device_tensor(binder, name, format, {u64(rows), u64(columns)});
        plan.shape  = {columns, rows};
    } else {
        throw std::logic_error("bind_blob: rank must be one or two");
    }
    return plan;
}

Tensor materialize_blob(const artifact::MaterializedArtifact& materialized, const BlobPlan& plan) {
    if (plan.shape[1] == 1) {
        return artifact::materialized_tensor(materialized, plan.object, plan.format,
                                             {plan.shape[0]});
    }
    return artifact::materialized_tensor(materialized, plan.object, plan.format,
                                         {plan.shape[0], plan.shape[1]});
}

struct HyperConnectionPlan {
    BlobPlan norm;
    MatrixPlan down;
    MatrixPlan up;
    BlobPlan write;
    bool has_write = false;
};

// A decoder block's read carries a write (block-inject) projection; the model's final read has
// none.
enum class HyperConnectionKind : std::uint8_t {
    BlockRead,
    FinalRead,
};

HyperConnectionPlan bind_hyper_connection(artifact::Binder& binder, const std::string& prefix,
                                          HyperConnectionKind kind) {
    const bool has_write = kind == HyperConnectionKind::BlockRead;
    HyperConnectionPlan plan{
        .norm = bind_blob(binder, prefix + "/norm", NumericFormat::BF16, {kHyperConnection.flat()}),
        .down = bind_fp8(binder, prefix + "/down", kHyperConnection.rank, kHyperConnection.flat()),
        .up   = bind_fp8(binder, prefix + "/up", kHyperConnection.flat(), kHyperConnection.rank),
        .write     = {},
        .has_write = has_write,
    };
    if (has_write) {
        plan.write = bind_blob(binder, prefix + "/write", NumericFormat::BF16,
                               {ops::kHyperConnectionStreams, kHyperConnection.flat()});
    }
    return plan;
}

ops::HyperConnectionWeights
materialize_hyper_connection(const artifact::MaterializedArtifact& materialized,
                             const HyperConnectionPlan& plan) {
    ops::HyperConnectionWeights out{
        .norm  = materialize_blob(materialized, plan.norm),
        .down  = materialize_matrix(materialized, plan.down),
        .up    = materialize_matrix(materialized, plan.up),
        .write = Tensor(),
    };
    if (plan.has_write) { out.write = materialize_blob(materialized, plan.write); }
    return out;
}

struct GdnPlan {
    MatrixPlan query_key_value_z;
    BlobPlan convolution;
    BlobPlan gate_projection;
    BlobPlan a_log;
    BlobPlan dt_bias;
    BlobPlan norm;
    MatrixPlan output;
};

struct QsaPlan {
    MatrixPlan query_key_gate_value;
    BlobPlan query_norm;
    BlobPlan key_norm;
    BlobPlan index_query;
    BlobPlan index_key;
    BlobPlan index_query_norm;
    BlobPlan index_key_norm;
    MatrixPlan output;
};

struct LayerPlan {
    HyperConnectionPlan mixer_connection;
    HyperConnectionPlan moe_connection;
    BlobPlan moe_control;
    MatrixPlan shared_gate;
    MatrixPlan shared_up;
    MatrixPlan shared_down;
};

struct PlePlan {
    BlobPlan key_projection;
    BlobPlan value_projection;
    BlobPlan key_norm;
    BlobPlan query_norm;
    BlobPlan conv_norm;
    BlobPlan convolution;
};

// The optional DFlash2 companion (artifact doc, Section 11).
struct DflashLayerPlan {
    BlobPlan input_norm;
    MatrixPlan query_key_value;
    BlobPlan query_norm;
    BlobPlan key_norm;
    MatrixPlan attention_output;
    ObjectHandle attention_kernel;
    MatrixPlan attention_kernel_projection;
    BlobPlan post_attention_norm;
    MatrixPlan gate_up;
    MatrixPlan down;
    ObjectHandle mlp_kernel;
    MatrixPlan mlp_kernel_projection;
};

struct DflashPlan {
    MatrixPlan feature_projection;
    BlobPlan context_norm;
    std::array<DflashLayerPlan, kDflashLayers> layers;
    BlobPlan final_norm;
    MatrixPlan hidden_projection;
    ObjectHandle predecessor_codebook;
    ObjectHandle successor_codebook;
};

struct ModelPlan {
    MatrixPlan embedding;
    MatrixPlan head;
    std::array<LayerPlan, kLayers> layers;
    std::array<GdnPlan, kGdnLayers> gdn;
    std::array<QsaPlan, kQsaLayers> qsa;
    PlePlan ple;
    HyperConnectionPlan final_connection;
    BlobPlan matrix_scales;
    // Retained raw bytes of kFrontendResources, in that order.
    std::array<ObjectHandle, kFrontendResources.size()> frontend{};
    // Host-read hash constants, validated during binding.
    NgramHashConstants ngram;
    ObjectHandle records;
    std::optional<DflashPlan> dflash;
};

// I32 [n,2] (low word, high word) little-endian words of a host-read int64 [n] tensor.
template <std::size_t N>
std::array<std::int64_t, N> read_i64_words(artifact::Binder& binder, std::string_view name) {
    const ObjectHandle handle = artifact::bind_tensor(binder, name, NumericFormat::I32, {N, 2},
                                                      artifact::TensorPlacement::ValidateOnly);
    const std::span<const std::byte> bytes = binder.payload(handle).data;
    std::array<std::int64_t, N> out{};
    for (std::size_t i = 0; i < N; ++i) {
        const std::uint64_t low  = read_u32_le(bytes, 8 * i, name);
        const std::uint64_t high = read_u32_le(bytes, 8 * i + 4, name);
        out.at(i)                = static_cast<std::int64_t>(low | (high << 32U));
    }
    return out;
}

NgramHashConstants bind_ngram_constants(artifact::Binder& binder, const std::string& prefix) {
    NgramHashConstants constants;
    const std::array<std::int64_t, 3> multipliers =
        read_i64_words<3>(binder, prefix + "/ngram_hash_multipliers");
    for (std::size_t i = 0; i < multipliers.size(); ++i) {
        constants.multipliers.at(i) = static_cast<std::uint64_t>(multipliers.at(i));
    }
    constants.head_offsets = read_i64_words<kNgramHeads>(binder, prefix + "/ngram_head_offsets");
    constants.head_sizes   = read_i64_words<kNgramHeads>(binder, prefix + "/ngram_head_sizes");
    for (const std::int64_t size : constants.head_sizes) {
        if (size <= 0) {
            throw artifact::ArtifactError(prefix + ": n-gram head size must be positive");
        }
    }
    return constants;
}

void bind_routed_experts(artifact::Binder& binder, ModelPlan& plan) {
    const ObjectHandle scales = binder.require_tensor(
        kMatrixScales, NumericFormat::FP32, artifact::StorageLayout::ContiguousLeV1,
        std::array<std::uint64_t, 3>{u64(kLayers), u64(kMoeExperts), u64(kExpertMatrices)});
    // Gate and up of a record share one study multiplier (artifact doc, Section 6); a differing
    // pair means the table is not the contract's.
    const std::span<const std::byte> words = binder.payload(scales).data;
    for (std::int32_t expert = 0; expert < kRoutedExpertsTotal; ++expert) {
        const auto base = static_cast<std::size_t>(expert) * kExpertMatrices * sizeof(float);
        if (read_u32_le(words, base, kMatrixScales) !=
            read_u32_le(words, base + sizeof(float), kMatrixScales)) {
            throw artifact::ArtifactError(std::string(kMatrixScales) + ": expert " +
                                          std::to_string(expert) +
                                          " has different gate and up multipliers");
        }
    }
    binder.materialize_on_device(scales);
    plan.matrix_scales = BlobPlan{.object = scales,
                                  .shape  = {kExpertMatrices * kMoeExperts, kLayers},
                                  .format = NumericFormat::FP32};

    // Records are streamed from the file to their placement's destinations (ExpertRecordSource),
    // not materialized.
    plan.records = binder.require_tensor(
        kRecords, NumericFormat::E2M1G16_E4M3FN, artifact::StorageLayout::MoeExpertTilesV1,
        std::array<std::uint64_t, 3>{u64(kRoutedExpertsTotal), u64(kHidden),
                                     u64(kMoe.intermediate)});
    binder.validate_only(plan.records);
}

// The BF16 token embedding stays in device-mapped pinned host memory: each token reads one 4 KiB
// row over PCIe, so the table costs no VRAM.
MatrixPlan bind_embedding(artifact::Binder& binder) {
    return MatrixPlan{.object = artifact::bind_tensor(
                          binder, "text/token_embedding", NumericFormat::BF16,
                          {u64(kVocabRows), u64(kHidden)}, artifact::TensorPlacement::MappedHost),
                      .format  = NumericFormat::BF16,
                      .rows    = kVocabRows,
                      .columns = kHidden};
}

PlePlan bind_ple(artifact::Binder& binder, const std::string& ple) {
    return PlePlan{
        .key_projection =
            bind_blob(binder, ple + "/key_projection", NumericFormat::BF16, {kPleKeyRows, kHidden}),
        .value_projection = bind_blob(binder, ple + "/value_projection", NumericFormat::BF16,
                                      {kPleValueRows, kHidden}),
        .key_norm = bind_blob(binder, ple + "/key_norm", NumericFormat::BF16, {kPle.channels()}),
        .query_norm =
            bind_blob(binder, ple + "/query_norm", NumericFormat::BF16, {kPle.channels()}),
        .conv_norm = bind_blob(binder, ple + "/conv_norm", NumericFormat::BF16, {kPle.channels()}),
        // Artifact [8192,4], taps fastest: Tensor ne {4,8192} as ple_inject reads it.
        .convolution = bind_blob(binder, ple + "/convolution", NumericFormat::BF16,
                                 {kPle.channels(), kPle.conv_width}),
    };
}

QsaPlan bind_qsa(artifact::Binder& binder, const std::string& a) {
    return QsaPlan{
        // FP8 parent [query, key, gate, value], A16 only like every FP8 row-scaled weight.
        .query_key_gate_value =
            bind_fp8(binder, a + "/query_key_gate_value", kQsaProjectionRows, kHidden),
        .query_norm = bind_blob(binder, a + "/query_norm", NumericFormat::BF16, {ops::kQsaHeadDim}),
        .key_norm   = bind_blob(binder, a + "/key_norm", NumericFormat::BF16, {ops::kQsaHeadDim}),
        .index_query      = bind_blob(binder, a + "/index_query", NumericFormat::BF16,
                                      {kQsaIndexQueryDim, kHidden}),
        .index_key        = bind_blob(binder, a + "/index_key", NumericFormat::BF16,
                                      {ops::kQsaIndexHeadDim, kHidden}),
        .index_query_norm = bind_blob(binder, a + "/index_query_norm", NumericFormat::BF16,
                                      {ops::kQsaIndexHeadDim}),
        .index_key_norm =
            bind_blob(binder, a + "/index_key_norm", NumericFormat::BF16, {ops::kQsaIndexHeadDim}),
        .output = bind_fp8(binder, a + "/output", kHidden, kMixerOutputColumns),
    };
}

GdnPlan bind_gdn(artifact::Binder& binder, const std::string& g) {
    return GdnPlan{
        .query_key_value_z =
            bind_fp8(binder, g + "/query_key_value_z", kGdnProjectionRows, kHidden),
        // Artifact [4,8192], tap-major: Tensor ne {8192,4} as causal_conv1d reads it.
        .convolution = bind_blob(binder, g + "/convolution", NumericFormat::BF16,
                                 {kGdnConvKernel, kGdnConvChannels}),
        .gate_projection =
            bind_blob(binder, g + "/a_b_projection", NumericFormat::BF16, {kGdnGateRows, kHidden}),
        .a_log   = bind_blob(binder, g + "/a_log", NumericFormat::FP32, {kGdnValueHeads}),
        .dt_bias = bind_blob(binder, g + "/dt_bias", NumericFormat::FP32, {kGdnValueHeads}),
        .norm    = bind_blob(binder, g + "/norm", NumericFormat::BF16, {kGdnHeadDim}),
        .output  = bind_fp8(binder, g + "/output", kHidden, kMixerOutputColumns),
    };
}

// The grouped dynamic convolution's kernel projection: two taps by two phases per group of 16
// channels.
constexpr std::int32_t kDflashKernelRows = kHidden / 16 * 4;
// Selector rank of the candidate selector's projection and codebooks.
constexpr std::int32_t kDflashSelectorRank = 256;

DflashPlan bind_dflash(artifact::Binder& binder) {
    constexpr auto bf16 = NumericFormat::BF16;
    DflashPlan plan;
    plan.feature_projection =
        bind_nvfp4(binder, "dflash/feature_projection", kHidden, kDflashFeatures);
    plan.context_norm = bind_blob(binder, "dflash/context_norm", bf16, {kHidden});
    for (std::size_t layer = 0; layer < plan.layers.size(); ++layer) {
        const auto prefix      = "dflash/layers/" + std::to_string(layer) + "/";
        auto& target           = plan.layers.at(layer);
        target.input_norm      = bind_blob(binder, prefix + "input_norm", bf16, {kHidden});
        target.query_key_value = bind_nvfp4(binder, prefix + "attention/query_key_value",
                                            kDflashQueryDim + 2 * kDflashKvDim, kHidden);
        target.query_norm =
            bind_blob(binder, prefix + "attention/query_norm", bf16, {kDflashHeadDim});
        target.key_norm = bind_blob(binder, prefix + "attention/key_norm", bf16, {kDflashHeadDim});
        target.attention_output =
            bind_nvfp4(binder, prefix + "attention/output", kHidden, kDflashQueryDim);
        target.attention_kernel = artifact::bind_device_tensor(
            binder, prefix + "attention_conv/base_kernel", bf16, {u64(kHidden), 2, 2});
        target.attention_kernel_projection = bind_nvfp4(
            binder, prefix + "attention_conv/kernel_projection", kDflashKernelRows, kHidden);
        target.post_attention_norm =
            bind_blob(binder, prefix + "post_attention_norm", bf16, {kHidden});
        target.gate_up =
            bind_nvfp4(binder, prefix + "mlp/gate_up", 2 * kDflashIntermediate, kHidden);
        target.down       = bind_nvfp4(binder, prefix + "mlp/down", kHidden, kDflashIntermediate);
        target.mlp_kernel = artifact::bind_device_tensor(binder, prefix + "mlp_conv/base_kernel",
                                                         bf16, {u64(kHidden), 2, 2});
        target.mlp_kernel_projection =
            bind_nvfp4(binder, prefix + "mlp_conv/kernel_projection", kDflashKernelRows, kHidden);
    }
    plan.final_norm = bind_blob(binder, "dflash/final_norm", bf16, {kHidden});
    plan.hidden_projection =
        bind_nvfp4(binder, "dflash/selector/hidden_projection", kDflashSelectorRank, kHidden);
    plan.predecessor_codebook =
        artifact::bind_device_tensor(binder, "dflash/selector/predecessor_codebook", bf16,
                                     {u64(kDflashSelectorRank), u64(kVocabRows)});
    plan.successor_codebook =
        artifact::bind_device_tensor(binder, "dflash/selector/successor_codebook", bf16,
                                     {u64(kDflashSelectorRank), u64(kVocabRows)});
    return plan;
}

// Convolution kernels and codebooks keep their checkpoint bytes (artifact doc, Section 11): the
// kernel binds as Tensor ne {H,2,2} with hidden fastest and a codebook as ne {256,vocab} with rank
// fastest, not through the rows-first reversal.
DflashWeights materialize_dflash(const artifact::MaterializedArtifact& backing,
                                 const DflashPlan& plan) {
    DflashWeights weights;
    weights.feature_projection = materialize_matrix(backing, plan.feature_projection);
    weights.context_norm       = materialize_blob(backing, plan.context_norm);
    for (std::size_t layer = 0; layer < plan.layers.size(); ++layer) {
        const auto& source      = plan.layers.at(layer);
        auto& target            = weights.layers.at(layer);
        target.input_norm       = materialize_blob(backing, source.input_norm);
        target.query_key_value  = materialize_matrix(backing, source.query_key_value);
        target.query_norm       = materialize_blob(backing, source.query_norm);
        target.key_norm         = materialize_blob(backing, source.key_norm);
        target.attention_output = materialize_matrix(backing, source.attention_output);
        target.attention_conv   = {artifact::materialized_tensor(backing, source.attention_kernel,
                                                                 NumericFormat::BF16,
                                                                 {kHidden, 2, 2}),
                                   materialize_matrix(backing, source.attention_kernel_projection)};
        target.post_attention_norm = materialize_blob(backing, source.post_attention_norm);
        target.gate_up             = materialize_matrix(backing, source.gate_up);
        target.down                = materialize_matrix(backing, source.down);
        target.mlp_conv = {artifact::materialized_tensor(backing, source.mlp_kernel,
                                                         NumericFormat::BF16, {kHidden, 2, 2}),
                           materialize_matrix(backing, source.mlp_kernel_projection)};
    }
    weights.final_norm           = materialize_blob(backing, plan.final_norm);
    weights.hidden_projection    = materialize_matrix(backing, plan.hidden_projection);
    weights.predecessor_codebook = artifact::materialized_tensor(
        backing, plan.predecessor_codebook, NumericFormat::BF16, {kDflashSelectorRank, kVocabRows});
    weights.successor_codebook = artifact::materialized_tensor(
        backing, plan.successor_codebook, NumericFormat::BF16, {kDflashSelectorRank, kVocabRows});
    return weights;
}

ModelPlan bind_model(artifact::Binder& binder) {
    ModelPlan plan;
    // The frontend resources are retained on the host for the shared Qwen3.6 frontend.
    for (std::size_t i = 0; i < kFrontendResources.size(); ++i) {
        plan.frontend.at(i) = artifact::bind_raw_resource(binder, kFrontendResources.at(i));
    }
    plan.embedding = bind_embedding(binder);
    for (std::int32_t layer = 0; layer < kLayers; ++layer) {
        const std::string prefix = "text/layers/" + std::to_string(layer);
        LayerPlan& layer_plan    = plan.layers.at(static_cast<std::size_t>(layer));
        if (layer == kPleLayer) {
            plan.ple   = bind_ple(binder, prefix + "/ple");
            plan.ngram = bind_ngram_constants(binder, prefix + "/ple");
        }
        layer_plan.mixer_connection = bind_hyper_connection(
            binder, prefix + "/mixer_hyper_connection", HyperConnectionKind::BlockRead);
        if (is_qsa_layer(layer)) {
            plan.qsa.at(static_cast<std::size_t>(qsa_index(layer))) =
                bind_qsa(binder, prefix + "/attention");
        } else {
            plan.gdn.at(static_cast<std::size_t>(gdn_index(layer))) =
                bind_gdn(binder, prefix + "/gdn");
        }
        layer_plan.moe_connection = bind_hyper_connection(binder, prefix + "/moe_hyper_connection",
                                                          HyperConnectionKind::BlockRead);
        const std::string moe     = prefix + "/moe";
        layer_plan.moe_control =
            bind_blob(binder, moe + "/control", NumericFormat::BF16, {kMoeControlRows, kHidden});
        // The shared expert: three FP8 row-scaled matrices, gate and up [I,H], down [H,I].
        layer_plan.shared_gate = bind_fp8(binder, moe + "/shared_gate", kMoe.intermediate, kHidden);
        layer_plan.shared_up   = bind_fp8(binder, moe + "/shared_up", kMoe.intermediate, kHidden);
        layer_plan.shared_down = bind_fp8(binder, moe + "/shared_down", kHidden, kMoe.intermediate);
    }
    plan.final_connection = bind_hyper_connection(binder, "text/final_hyper_connection",
                                                  HyperConnectionKind::FinalRead);
    plan.head             = bind_fp8(binder, "text/output_head", kVocabRows, kHidden);
    bind_routed_experts(binder, plan);
    // The companion is all or nothing: its first object selects it, and Binder::finish() rejects
    // any companion object left unbound.
    if (binder.contains("dflash/feature_projection")) { plan.dflash = bind_dflash(binder); }
    return plan;
}

} // namespace

const ExpertHostStore&
LoadedModel::full_expert_store(const artifact::LoadProgress* progress) const {
    std::call_once(full_store_once_, [&] {
        auto store = std::make_unique<ExpertHostStore>(experts_->codecs(), kExpertHostChunkBytes);
        std::atomic<std::size_t> written{0};
        experts_->stream(
            [&](std::span<const ExpertRecordView> chunk, std::size_t) {
                // Host copies finish before the call returns, so the slot is free at once.
                for (const ExpertRecordView& record : chunk) {
                    store->write_record(record.index / kMoeExperts, record.index % kMoeExperts,
                                        record.bytes);
                }
                written.fetch_add(chunk.size(), std::memory_order_relaxed);
                return artifact::Reader::Completion{};
            },
            progress);
        if (written.load() != experts_->codecs().size()) {
            throw artifact::ArtifactError(
                "the routed-record pass wrote " + std::to_string(written.load()) + " of " +
                std::to_string(experts_->codecs().size()) + " records into the host store");
        }
        full_store_ = std::move(store);
    });
    return *full_store_;
}

void LoadedModel::finish_dense_load() const {
    if (dense_.streaming_pending()) {
        timed_startup_phase("dense-weights-wait", [&] { dense_.finish_streaming(); });
    }
}

LoadedModel::LoadedModel(const artifact::Reader& reader, DeviceContext& device,
                         artifact::LoadProgress* progress, DenseLoad load) {
    const artifact::ArtifactIdentity& identity = reader.identity();
    if (identity.model_id != kModelId || identity.weights_id != kWeightsId) {
        throw artifact::ArtifactError("artifact is " + identity.model_id + "/" +
                                      identity.weights_id + ", not " + std::string(kModelId) + "/" +
                                      std::string(kWeightsId));
    }
    artifact::Binder binder(reader);
    const ModelPlan plan = bind_model(binder);
    ngram_               = plan.ngram;
    dense_ = load == DenseLoad::Overlapped
                 ? artifact::start_materialization(reader, binder.finish(), device, progress)
                 : artifact::materialize(reader, binder.finish(), device, progress);
    const auto take_resource = [&](std::size_t index) {
        const std::vector<std::byte> bytes = dense_.take_resource_bytes(plan.frontend.at(index));
        return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    // kFrontendResources order.
    frontend_ = qwen3_6::FrontendResources{
        .tokenizer_json                 = take_resource(0),
        .tokenizer_config_json          = take_resource(1),
        .chat_template_jinja            = take_resource(2),
        .generation_config_json         = take_resource(3),
        .preprocessor_config_json       = take_resource(4),
        .video_preprocessor_config_json = take_resource(5),
    };

    const artifact::PayloadSpan records = binder.payload(plan.records);
    experts_                            = std::make_unique<ExpertRecordSource>(
        reader.path(),
        std::vector<ops::MoeExpertCodec>(static_cast<std::size_t>(kRoutedExpertsTotal),
                                         ops::MoeExpertCodec::Nvfp4G16),
        artifact::FileRange{records.absolute_offset, records.data.size()}, artifact::FileRange{});

    constexpr std::array<float, kExpertMatrices> kUnitScales{1.0F, 1.0F, 1.0F};
    shared_matrix_scales_ = DeviceBuffer(sizeof(kUnitScales));
    shared_matrix_scales_.copy_from_host(kUnitScales.data(), sizeof(kUnitScales));
    const Tensor shared_matrix_scales(shared_matrix_scales_.p, DType::FP32, {kExpertMatrices});

    const auto& d   = dense_;
    view_.embedding = materialize_matrix(d, plan.embedding);
    view_.head      = materialize_matrix(d, plan.head);
    if (plan.dflash) { view_.dflash = materialize_dflash(d, *plan.dflash); }
    view_.ple = PleModelWeights{
        .key_projection   = materialize_blob(d, plan.ple.key_projection),
        .value_projection = materialize_blob(d, plan.ple.value_projection),
        .inject =
            ops::PleWeights{
                .norm_key   = materialize_blob(d, plan.ple.key_norm),
                .norm_query = materialize_blob(d, plan.ple.query_norm),
                .norm_conv  = materialize_blob(d, plan.ple.conv_norm),
                .conv       = materialize_blob(d, plan.ple.convolution),
            },
    };
    view_.final_connection     = materialize_hyper_connection(d, plan.final_connection);
    const Tensor matrix_scales = materialize_blob(d, plan.matrix_scales);
    for (std::size_t i = 0; i < view_.gdn.size(); ++i) {
        const GdnPlan& g = plan.gdn.at(i);
        view_.gdn.at(i)  = GdnLayerWeights{
            .query_key_value_z = materialize_matrix(d, g.query_key_value_z),
            .convolution       = materialize_blob(d, g.convolution),
            .gate_projection   = materialize_blob(d, g.gate_projection),
            .a_log             = materialize_blob(d, g.a_log),
            .dt_bias           = materialize_blob(d, g.dt_bias),
            .norm              = materialize_blob(d, g.norm),
            .output            = materialize_matrix(d, g.output),
        };
    }
    for (std::size_t i = 0; i < view_.qsa.size(); ++i) {
        const QsaPlan& q = plan.qsa.at(i);
        view_.qsa.at(i)  = QsaLayerWeights{
            .query_key_gate_value = materialize_matrix(d, q.query_key_gate_value),
            .query_norm           = materialize_blob(d, q.query_norm),
            .key_norm             = materialize_blob(d, q.key_norm),
            .index_query          = materialize_blob(d, q.index_query),
            .index_key            = materialize_blob(d, q.index_key),
            .index_query_norm     = materialize_blob(d, q.index_query_norm),
            .index_key_norm       = materialize_blob(d, q.index_key_norm),
            .output               = materialize_matrix(d, q.output),
        };
    }
    // A layer's [256,3] multipliers start 3,072 bytes after the previous layer's.
    constexpr std::size_t kScaleLayerBytes = sizeof(float) * kExpertMatrices * kMoeExperts;
    for (std::size_t layer = 0; layer < view_.layers.size(); ++layer) {
        const LayerPlan& l     = plan.layers.at(layer);
        view_.layers.at(layer) = LayerWeights{
            .mixer_connection = materialize_hyper_connection(d, l.mixer_connection),
            .moe_connection   = materialize_hyper_connection(d, l.moe_connection),
            .moe_control      = materialize_blob(d, l.moe_control),
            .experts =
                ops::MoeExpertBank{
                    // The expert-cache table column is the residency's (runtime/forward.cpp).
                    .expert_table         = Tensor(),
                    .matrix_scales        = Tensor(static_cast<std::byte*>(matrix_scales.data) +
                                                       layer * kScaleLayerBytes,
                                                   DType::FP32, {kExpertMatrices, kMoeExperts}),
                    .f3_books             = {},
                    .shared_record        = Tensor(),
                    .shared_gate          = materialize_matrix(d, l.shared_gate),
                    .shared_up            = materialize_matrix(d, l.shared_up),
                    .shared_down          = materialize_matrix(d, l.shared_down),
                    .shared_matrix_scales = shared_matrix_scales,
                },
        };
    }
}

} // namespace ninfer::targets::qwen4_35b_a3b
