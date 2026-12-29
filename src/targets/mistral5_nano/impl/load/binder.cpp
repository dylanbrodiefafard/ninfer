#include "targets/mistral5_nano/impl/load/binder.h"

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "artifact/typed_binding.h"
#include "core/device.h"
#include "ninfer/ops/gdp_control.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::targets::mistral5_nano {
namespace {

using artifact::NumericFormat;
using artifact::ObjectHandle;

constexpr std::string_view kRecords    = "text/routed_experts/records";
constexpr std::string_view kOutputHead = "text/output_head";
constexpr NumericFormat kMxfp8         = NumericFormat::FP8_E4M3FN_G32_UE8M0;
constexpr std::int32_t kH              = Geometry::hidden;
constexpr std::int32_t kExpertMatrices = 3; // gate (unread at Nano), up, down

std::uint64_t u64(std::int32_t value) { return static_cast<std::uint64_t>(value); }

// Binds every object by name while recording, for each, how to materialize it into its ModelView
// member once the dense load has run. The members are fields of the LoadedModel, so their
// addresses are stable across the two phases.
class Bindings {
public:
    explicit Bindings(artifact::Binder& binder) : binder_(binder) {}

    // An MXFP8 matrix [rows,columns].
    void matrix(const std::string& name, std::int32_t rows, std::int32_t columns, Weight& out) {
        const ObjectHandle handle =
            artifact::bind_device_tensor(binder_, name, kMxfp8, {u64(rows), u64(columns)});
        pending_.emplace_back([handle, rows, columns, &out](const auto& dense) {
            out = artifact::materialized_weight(dense, handle, kMxfp8, rows, columns);
        });
    }

    // An NVFP4 matrix [rows,columns] read only through A16 routes, so it carries no activation
    // divisor.
    void nvfp4_matrix(const std::string& name, std::int32_t rows, std::int32_t columns,
                      Weight& out) {
        const ObjectHandle handle = artifact::bind_device_tensor(
            binder_, name, NumericFormat::NVFP4, {u64(rows), u64(columns)});
        const float divisor = artifact::nvfp4_weight_divisor(binder_, handle, rows, columns, name);
        pending_.emplace_back([handle, rows, columns, divisor, &out](const auto& dense) {
            out = artifact::materialized_nvfp4_weight(dense, handle, rows, columns, divisor, 0.0F);
        });
    }

    // A rank-one BF16 or FP32 tensor.
    void vector(const std::string& name, NumericFormat format, std::int32_t elements, Tensor& out) {
        const ObjectHandle handle =
            artifact::bind_device_tensor(binder_, name, format, {u64(elements)});
        pending_.emplace_back([handle, format, elements, &out](const auto& dense) {
            out = artifact::materialized_tensor(dense, handle, format, {elements});
        });
    }

    // A rank-two BF16 tensor [rows,columns] (Tensor ne {columns,rows}).
    void bf16_matrix(const std::string& name, std::int32_t rows, std::int32_t columns,
                     Tensor& out) {
        const ObjectHandle handle = artifact::bind_device_tensor(binder_, name, NumericFormat::BF16,
                                                                 {u64(rows), u64(columns)});
        pending_.emplace_back([handle, rows, columns, &out](const auto& dense) {
            out =
                artifact::materialized_tensor(dense, handle, NumericFormat::BF16, {columns, rows});
        });
    }

    void embedding(Weight& out) {
        const ObjectHandle handle = artifact::bind_tensor(
            binder_, "text/token_embedding", NumericFormat::BF16,
            {u64(Geometry::vocab_rows), u64(kH)}, artifact::TensorPlacement::MappedHost);
        pending_.emplace_back([handle, &out](const auto& dense) {
            out = artifact::materialized_weight(dense, handle, NumericFormat::BF16,
                                                Geometry::vocab_rows, kH);
        });
    }

    void wide_read(const std::string& prefix, WideReadWeights& out) {
        vector(prefix + "/logits", NumericFormat::FP32, ops::kWideResidualStreams, out.logits);
        vector(prefix + "/norm", NumericFormat::BF16, kH, out.norm);
    }

    void wide_write(const std::string& prefix, WideWriteWeights& out) {
        vector(prefix + "/write_logits", NumericFormat::FP32, ops::kWideResidualStreams,
               out.write_logits);
        vector(prefix + "/retention_logits", NumericFormat::FP32, ops::kWideResidualStreams,
               out.retention_logits);
    }

    void materialize(const artifact::MaterializedArtifact& dense) const {
        for (const auto& assign : pending_) { assign(dense); }
    }

private:
    artifact::Binder& binder_;
    std::vector<std::function<void(const artifact::MaterializedArtifact&)>> pending_;
};

void bind_gdp(Bindings& b, const std::string& p, GdpWeights& w) {
    b.matrix(p + "/query_key_value", Geometry::gdp_conv_channels, kH, w.query_key_value);
    b.matrix(p + "/gate_decay_beta", ops::kGdpControlProjectionRows, kH, w.gate_decay_beta);
    // Artifact [4,16896], tap-major: Tensor ne {16896,4} as causal_conv1d_silu reads it.
    b.bf16_matrix(p + "/convolution", Geometry::gdp_conv_kernel, Geometry::gdp_conv_channels,
                  w.convolution);
    b.vector(p + "/a_log", NumericFormat::FP32, ops::kGdpControlHeads, w.a_log);
    b.vector(p + "/dt_bias", NumericFormat::FP32, ops::kGdpControlHeads, w.dt_bias);
    b.vector(p + "/output_norm", NumericFormat::BF16, Geometry::gdp_output_rows, w.output_norm);
    b.matrix(p + "/output", kH, Geometry::gdp_output_rows, w.output);
}

// The attention and indexer objects under `block`/attention and `block`/indexer (a trunk block, or
// the MTP head).
void bind_attention(Bindings& b, const std::string& block, AttentionWeights& w) {
    const std::string a = block + "/attention";
    b.matrix(a + "/query", Geometry::attention_query_rows, kH, w.query);
    b.matrix(a + "/key_value", Geometry::attention_kv_rows, kH, w.key_value);
    b.matrix(a + "/output", kH, Geometry::attention_query_rows, w.output);
    const std::string i = block + "/indexer";
    IndexerWeights& x   = w.indexer;
    b.vector(i + "/query_norm", NumericFormat::BF16, kH, x.query_norm);
    b.vector(i + "/query_norm_bias", NumericFormat::BF16, kH, x.query_norm_bias);
    b.matrix(i + "/query", Geometry::indexer_query_rows, kH, x.query);
    b.bf16_matrix(i + "/key_weights", Geometry::indexer_key_rows, kH, x.key_weights);
    b.vector(i + "/key_norm", NumericFormat::BF16, Geometry::indexer_key_dim, x.key_norm);
    b.vector(i + "/key_norm_bias", NumericFormat::BF16, Geometry::indexer_key_dim, x.key_norm_bias);
}

// The dense parts of an MoE FFN under `p` beside its shortcut read (a trunk block, or the MTP
// head).
void bind_moe(Bindings& b, const std::string& p, MoeWeights& w) {
    constexpr ops::MoeGeometry kMoe = Geometry::moe;
    b.bf16_matrix(p + "/router", kMoe.experts, kH, w.router);
    b.vector(p + "/router_bias", NumericFormat::FP32, kMoe.experts, w.router_bias);
    b.matrix(p + "/latent_down", kMoe.hidden, kH, w.latent_down);
    b.vector(p + "/latent_norm", NumericFormat::BF16, kMoe.hidden, w.latent_norm);
    b.matrix(p + "/latent_up", kH, kMoe.hidden, w.latent_up);
    b.matrix(p + "/shared_up", Geometry::shared_intermediate, kH, w.shared.up);
    b.matrix(p + "/shared_down", kH, Geometry::shared_intermediate, w.shared.down);
}

} // namespace

LoadedModel::LoadedModel(const artifact::Reader& reader, DeviceContext& device,
                         artifact::LoadProgress* progress, OutputHeadPlacement output_head) {
    const artifact::ArtifactIdentity& identity = reader.identity();
    if (identity.model_id != kModelId || identity.weights_id != kWeightsId) {
        throw artifact::ArtifactError("artifact is " + identity.model_id + "/" +
                                      identity.weights_id + ", not " + std::string(kModelId) + "/" +
                                      std::string(kWeightsId));
    }
    artifact::Binder binder(reader);
    Bindings bindings(binder);
    const qwen3_6::MistralFrontendResourcePlan frontend =
        qwen3_6::bind_mistral_frontend_resources(binder);
    bindings.embedding(view_.embedding);
    for (std::int32_t block = 0; block < Geometry::blocks; ++block) {
        const std::string prefix = "text/blocks/" + std::to_string(block);
        BlockWeights& w          = view_.blocks.at(static_cast<std::size_t>(block));
        bindings.wide_read(prefix + "/mixer_read", w.mixer_read);
        bindings.wide_write(prefix + "/mixer_write", w.mixer_write);
        if (Geometry::is_attention(block)) {
            bind_attention(bindings, prefix, w.attention);
        } else {
            bind_gdp(bindings, prefix + "/gdp", w.gdp);
        }
        const FfnKind ffn = Geometry::ffn(block);
        if (ffn == FfnKind::None) { continue; }
        bindings.wide_read(prefix + "/ffn_read", w.ffn_read);
        bindings.wide_write(prefix + "/ffn_write", w.ffn_write);
        if (ffn == FfnKind::Dense) {
            bindings.matrix(prefix + "/ffn/up", Geometry::dense_intermediate, kH, w.dense.up);
            bindings.matrix(prefix + "/ffn/down", kH, Geometry::dense_intermediate, w.dense.down);
        } else {
            bindings.wide_read(prefix + "/moe/shortcut_read", w.moe.shortcut_read);
            bind_moe(bindings, prefix + "/moe", w.moe);
        }
    }
    bindings.wide_read("text/final_read", view_.final_read);
    const ObjectHandle head = artifact::bind_tensor(
        binder, kOutputHead, NumericFormat::BF16, {u64(Geometry::vocab_rows), u64(kH)},
        output_head == OutputHeadPlacement::Device ? artifact::TensorPlacement::Device
                                                   : artifact::TensorPlacement::ValidateOnly);
    const artifact::PayloadSpan head_payload = binder.payload(head);
    head_file_                               = OutputHeadFile{
        .path  = reader.path(),
        .range = artifact::FileRange{head_payload.absolute_offset, head_payload.data.size()},
    };
    MtpWeights& mtp = view_.mtp;
    bindings.vector("mtp/input/embedding_norm", NumericFormat::BF16, kH, mtp.embedding_norm);
    bindings.vector("mtp/input/hidden_norm", NumericFormat::BF16, kH, mtp.hidden_norm);
    bindings.matrix("mtp/input/projection", kH, 2 * kH, mtp.projection);
    bindings.vector("mtp/attention_norm", NumericFormat::BF16, kH, mtp.attention_norm);
    bind_attention(bindings, "mtp", mtp.attention);
    bindings.vector("mtp/ffn_norm", NumericFormat::BF16, kH, mtp.ffn_norm);
    bindings.vector("mtp/moe/shortcut_norm", NumericFormat::BF16, kH, mtp.shortcut_norm);
    bind_moe(bindings, "mtp/moe", mtp.moe);
    bindings.vector("mtp/output_norm", NumericFormat::BF16, kH, mtp.output_norm);
    bindings.nvfp4_matrix("mtp/draft_head", Geometry::vocab_rows, kH, mtp.draft_head);

    // Records are read from the file into their residency slots, not materialized.
    constexpr ops::MoeGeometry kMoe = Geometry::moe;
    const ObjectHandle records      = binder.require_tensor(
        kRecords, NumericFormat::E2M1G32_UE8M0, artifact::StorageLayout::MoeExpertTilesUngatedV1,
        std::array<std::uint64_t, 3>{u64(Geometry::routed_layers * kMoe.experts), u64(kMoe.hidden),
                                     u64(kMoe.intermediate)});
    binder.validate_only(records);
    const artifact::PayloadSpan payload = binder.payload(records);
    if (payload.absolute_offset % artifact::Reader::direct_io_alignment != 0) {
        throw artifact::ArtifactError(std::string(kRecords) + " starts at file offset " +
                                      std::to_string(payload.absolute_offset) +
                                      ", not on a direct-I/O block boundary");
    }
    static_assert(kMoe.record_bytes(ops::MoeExpertCodec::Mxfp4G32) %
                      artifact::Reader::direct_io_alignment ==
                  0);
    records_ = ExpertRecordFile{
        .path  = reader.path(),
        .range = artifact::FileRange{payload.absolute_offset, payload.data.size()},
    };

    dense_    = artifact::materialize(reader, binder.finish(), device, progress);
    frontend_ = qwen3_6::take_mistral_frontend_resources(dense_, frontend);
    bindings.materialize(dense_);
    if (output_head == OutputHeadPlacement::Device) {
        view_.head = artifact::materialized_tensor(dense_, head, NumericFormat::BF16,
                                                   {kH, Geometry::vocab_rows});
    }

    const std::vector<float> unit_scales(static_cast<std::size_t>(kExpertMatrices) * kMoe.experts,
                                         1.0F);
    matrix_scales_ = DeviceBuffer(unit_scales.size() * sizeof(float));
    matrix_scales_.copy_from_host(unit_scales.data(), unit_scales.size() * sizeof(float));
    const Tensor matrix_scales(matrix_scales_.p, DType::FP32, {kExpertMatrices, kMoe.experts});
    for (std::int32_t block = 0; block < Geometry::blocks; ++block) {
        if (Geometry::ffn(block) == FfnKind::Moe) {
            view_.blocks.at(static_cast<std::size_t>(block)).moe.matrix_scales = matrix_scales;
        }
    }
    view_.mtp.moe.matrix_scales = matrix_scales;
}

} // namespace ninfer::targets::mistral5_nano
