// Qwen4-35B-A3B binder on the real artifact (docs/maintainer/qwen4-35b-a3b-artifact.md, Section
// 10): binds NINFER_QWEN4_35B_A3B_WEIGHTS with a LoadedModel and checks every view the family
// runtime reads (format, shape and a device or mapped address), the routed-record source (10,240
// NVFP4G16 records), the matrix multipliers read back from the device (finite, positive, gate equal
// to up), the shared expert's unit multipliers, the n-gram hash constants, the frontend built from
// the artifact's tokenizer (the registered 248077-token domain), and the rejection of another
// identity when NINFER_QWEN3_8_FLASH_NEXT_WEIGHTS names one. Exit 77 when the artifact is unset.

#include "artifact/reader.h"
#include "core/device.h"
#include "targets/qwen4_35b_a3b/impl/load/binder.h"
#include <ninfer/targets/qwen3_6/frontend.h>

#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace q4 = ninfer::targets::qwen4_35b_a3b;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++failures;
    }
}

void check_tensor(const ninfer::Tensor& tensor, ninfer::DType dtype,
                  std::initializer_list<std::int32_t> ne, const std::string& what) {
    bool ok       = tensor.data != nullptr && tensor.dtype == dtype;
    std::size_t i = 0;
    for (const std::int32_t extent : ne) { ok = ok && tensor.ne[i++] == extent; }
    for (; i < 4; ++i) { ok = ok && tensor.ne[i] == 1; }
    check(ok, what);
}

void check_fp8(const ninfer::Weight& weight, std::int32_t rows, std::int32_t columns,
               const std::string& what) {
    check(weight.payload != nullptr && weight.qtype == ninfer::QType::FP8_E4M3FN_ROW_BF16S &&
              weight.n == rows && weight.k == columns,
          what + " is FP8 [" + std::to_string(rows) + "," + std::to_string(columns) + "]");
}

void check_connection(const ninfer::ops::HyperConnectionWeights& c, bool has_write,
                      const std::string& what) {
    constexpr auto kConnection = q4::kHyperConnection;
    check_tensor(c.norm, ninfer::DType::BF16, {kConnection.flat()}, what + "/norm");
    check_fp8(c.down, kConnection.rank, kConnection.flat(), what + "/down");
    check_fp8(c.up, kConnection.flat(), kConnection.rank, what + "/up");
    if (has_write) {
        check_tensor(c.write, ninfer::DType::BF16,
                     {kConnection.flat(), ninfer::ops::kHyperConnectionStreams}, what + "/write");
    } else {
        check(c.write.data == nullptr, what + " has no write");
    }
}

template <class T>
std::vector<T> to_host(const void* device, std::size_t count) {
    std::vector<T> host(count);
    if (cudaMemcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) {
        throw std::runtime_error("cudaMemcpy failed");
    }
    return host;
}

void check_model(const q4::LoadedModel& model) {
    const q4::ModelView& v = model.view();
    check(v.embedding.payload != nullptr && v.embedding.n == q4::kVocabRows &&
              v.embedding.k == q4::kHidden,
          "embedding is [248320,2048]");
    check_fp8(v.head, q4::kVocabRows, q4::kHidden, "head");
    check_connection(v.final_connection, false, "final_hyper_connection");
    check(!v.dflash.has_value(), "the base artifact has no drafter");
    check_tensor(v.ple.key_projection, ninfer::DType::BF16, {q4::kHidden, q4::kPleKeyRows},
                 "ple/key_projection");
    check_tensor(v.ple.value_projection, ninfer::DType::BF16, {q4::kHidden, q4::kHidden},
                 "ple/value_projection");
    check_tensor(v.ple.inject.conv, ninfer::DType::BF16, {q4::kPle.conv_width, q4::kPle.channels()},
                 "ple/convolution");
    for (std::size_t i = 0; i < v.gdn.size(); ++i) {
        const std::string p          = "gdn " + std::to_string(i);
        const q4::GdnLayerWeights& g = v.gdn.at(i);
        check_fp8(g.query_key_value_z, q4::kGdnProjectionRows, q4::kHidden, p + " input");
        check_tensor(g.convolution, ninfer::DType::BF16, {q4::kGdnConvChannels, 4}, p + " conv");
        check_tensor(g.gate_projection, ninfer::DType::BF16, {q4::kHidden, q4::kGdnGateRows},
                     p + " a|b");
        check_tensor(g.a_log, ninfer::DType::FP32, {q4::kGdnValueHeads}, p + " a_log");
        check_tensor(g.dt_bias, ninfer::DType::FP32, {q4::kGdnValueHeads}, p + " dt_bias");
        check_tensor(g.norm, ninfer::DType::BF16, {q4::kGdnHeadDim}, p + " norm");
        check_fp8(g.output, q4::kHidden, q4::kMixerOutputColumns, p + " output");
    }
    for (std::size_t i = 0; i < v.qsa.size(); ++i) {
        const std::string p          = "qsa " + std::to_string(i);
        const q4::QsaLayerWeights& q = v.qsa.at(i);
        check_fp8(q.query_key_gate_value, q4::kQsaProjectionRows, q4::kHidden, p + " input");
        check_tensor(q.index_query, ninfer::DType::BF16, {q4::kHidden, q4::kQsaIndexQueryDim},
                     p + " index_query");
        check_tensor(q.index_key, ninfer::DType::BF16, {q4::kHidden, 128}, p + " index_key");
        check_fp8(q.output, q4::kHidden, q4::kMixerOutputColumns, p + " output");
    }
    const std::vector<float> unit =
        to_host<float>(v.layers.front().experts.shared_matrix_scales.data, 3);
    check(unit == std::vector<float>{1.0F, 1.0F, 1.0F}, "shared_matrix_scales are [1,1,1]");
    for (std::size_t layer = 0; layer < v.layers.size(); ++layer) {
        const std::string p       = "layer " + std::to_string(layer);
        const q4::LayerWeights& l = v.layers.at(layer);
        check_connection(l.mixer_connection, true, p + " mixer");
        check_connection(l.moe_connection, true, p + " moe");
        check_tensor(l.moe_control, ninfer::DType::BF16, {q4::kHidden, q4::kMoeControlRows},
                     p + " control");
        const ninfer::ops::MoeExpertBank& e = l.experts;
        check(e.shared_record.data == nullptr && e.expert_table.data == nullptr,
              p + " has no shared record and no expert table");
        check_fp8(e.shared_gate, q4::kMoe.intermediate, q4::kHidden, p + " shared_gate");
        check_fp8(e.shared_up, q4::kMoe.intermediate, q4::kHidden, p + " shared_up");
        check_fp8(e.shared_down, q4::kHidden, q4::kMoe.intermediate, p + " shared_down");
        check(e.shared_matrix_scales.data == v.layers.front().experts.shared_matrix_scales.data,
              p + " shares the unit multipliers");
        check_tensor(e.matrix_scales, ninfer::DType::FP32, {3, q4::kMoeExperts}, p + " scales");
        const std::vector<float> scales =
            to_host<float>(e.matrix_scales.data, 3 * static_cast<std::size_t>(q4::kMoeExperts));
        bool scales_ok = true;
        for (std::size_t expert = 0; expert < static_cast<std::size_t>(q4::kMoeExperts); ++expert) {
            const float gate = scales[3 * expert];
            const float down = scales[3 * expert + 2];
            scales_ok = scales_ok && std::isfinite(gate) && gate > 0.0F && std::isfinite(down) &&
                        down > 0.0F && scales[3 * expert + 1] == gate;
        }
        check(scales_ok, p + " multipliers are finite, positive, gate equal to up");
    }

    const q4::ExpertRecordSource& records = model.expert_records();
    bool all_nvfp4 =
        records.codecs().size() == static_cast<std::size_t>(q4::kLayers) * q4::kMoeExperts;
    for (const ninfer::ops::MoeExpertCodec codec : records.codecs()) {
        all_nvfp4 = all_nvfp4 && codec == ninfer::ops::MoeExpertCodec::Nvfp4G16;
    }
    check(all_nvfp4 && records.layers() == q4::kLayers, "10,240 NVFP4G16 routed records");

    const q4::NgramHashConstants& ngram = model.ngram_constants();
    bool contiguous                     = ngram.head_offsets.front() == 0;
    for (std::size_t head = 1; head < ngram.head_offsets.size(); ++head) {
        contiguous = contiguous && ngram.head_offsets.at(head) == ngram.head_offsets.at(head - 1) +
                                                                      ngram.head_sizes.at(head - 1);
    }
    // The heads end at row 160,003,086; the table's last 498 rows pad the checkpoint's row count
    // to a multiple of 512 and no hash addresses them (artifact contract, Section 9).
    const std::int64_t rows = ngram.head_offsets.back() + ngram.head_sizes.back();
    check(contiguous && rows == 160003086, "n-gram heads are contiguous rows [0, 160,003,086)");

    // The shared frontend, as the package builds it, rejects any tokenizer whose token domain is
    // not 248077.
    const ninfer::targets::qwen3_6::Frontend frontend =
        ninfer::targets::qwen3_6::make_frontend(model.frontend_resources(), false);
    static_cast<void>(frontend);
}

} // namespace

int main() {
    const char* weights = std::getenv("NINFER_QWEN4_35B_A3B_WEIGHTS");
    if (weights == nullptr || *weights == '\0') {
        std::cout << "skip: set NINFER_QWEN4_35B_A3B_WEIGHTS\n";
        return 77;
    }
    try {
        ninfer::DeviceContext device(0);
        {
            const ninfer::artifact::Reader reader(weights);
            const q4::LoadedModel model(reader, device);
            check_model(model);
        }
        if (const char* other = std::getenv("NINFER_QWEN3_8_FLASH_NEXT_WEIGHTS");
            other != nullptr && *other != '\0') {
            const ninfer::artifact::Reader reader(other);
            bool rejected = false;
            try {
                const q4::LoadedModel model(reader, device);
            } catch (const ninfer::artifact::ArtifactError&) { rejected = true; }
            check(rejected, "another identity is rejected");
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << "\n";
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "qwen4-35b-a3b binder: pass\n";
    return 0;
}
