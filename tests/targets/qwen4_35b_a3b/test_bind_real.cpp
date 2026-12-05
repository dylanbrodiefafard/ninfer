// Qwen4-35B-A3B binder on the real artifact (docs/maintainer/qwen4-35b-a3b-artifact.md, Section
// 10): binds NINFER_QWEN4_35B_A3B_WEIGHTS with a LoadedModel and checks every view the family
// runtime reads (format, shape and a device or mapped address), the routed-record source (10,240
// NVFP4G16 records), the matrix multipliers read back from the device (finite, positive, gate equal
// to up), the shared expert's unit multipliers, the n-gram hash constants, the artifact
// tokenizer's token domain (the registered 248077), the DFlash2 companion's views when the
// artifact carries one (Section 11: NVFP4 matrices with positive weight divisors, BF16 norms,
// kernels and codebooks), and the rejection of another identity when
// NINFER_QWEN3_8_FLASH_NEXT_WEIGHTS names one. With NINFER_QWEN4_35B_A3B_NGRAM_TABLE it also opens
// the real n-gram table with the leaf's reader, requires its header constants to equal the
// artifact's, and checks gathered records against the file bytes at the contract's address
// (page 1 + r / 31, byte (r % 31) * 130). Exit 77 when the artifact is unset.

#include "artifact/reader.h"
#include "core/device.h"
#include "targets/qwen4_35b_a3b/impl/load/binder.h"
#include "targets/qwen3_6/impl/frontend/tokenizer.h"
#include "targets/qwen4/impl/ngram_table.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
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

void check_nvfp4(const ninfer::Weight& weight, std::int32_t rows, std::int32_t columns,
                 const std::string& what) {
    check(weight.payload != nullptr && weight.qtype == ninfer::QType::NVFP4 && weight.n == rows &&
              weight.k == columns && std::isfinite(weight.weight_scale_divisor) &&
              weight.weight_scale_divisor > 0.0F,
          what + " is NVFP4 [" + std::to_string(rows) + "," + std::to_string(columns) + "]");
}

// The companion of artifact Section 11 at the leaf's drafter geometry.
void check_dflash(const q4::DflashWeights& d) {
    constexpr std::int32_t h = q4::kHidden;
    check_nvfp4(d.feature_projection, h, q4::kDflashFeatures, "dflash/feature_projection");
    check_tensor(d.context_norm, ninfer::DType::BF16, {h}, "dflash/context_norm");
    for (std::size_t layer = 0; layer < d.layers.size(); ++layer) {
        const std::string p             = "dflash layer " + std::to_string(layer);
        const q4::DflashLayerWeights& l = d.layers.at(layer);
        check_tensor(l.input_norm, ninfer::DType::BF16, {h}, p + " input_norm");
        check_nvfp4(l.query_key_value, q4::kDflashQueryDim + 2 * q4::kDflashKvDim, h, p + " qkv");
        check_tensor(l.query_norm, ninfer::DType::BF16, {q4::kDflashHeadDim}, p + " query_norm");
        check_tensor(l.key_norm, ninfer::DType::BF16, {q4::kDflashHeadDim}, p + " key_norm");
        check_nvfp4(l.attention_output, h, q4::kDflashQueryDim, p + " attention output");
        check_tensor(l.attention_conv.base_kernel, ninfer::DType::BF16, {h, 2, 2},
                     p + " attention kernel");
        check_nvfp4(l.attention_conv.kernel_projection, h / 4, h, p + " attention projection");
        check_tensor(l.post_attention_norm, ninfer::DType::BF16, {h}, p + " post norm");
        check_nvfp4(l.gate_up, 2 * q4::kDflashIntermediate, h, p + " gate_up");
        check_nvfp4(l.down, h, q4::kDflashIntermediate, p + " down");
        check_tensor(l.mlp_conv.base_kernel, ninfer::DType::BF16, {h, 2, 2}, p + " mlp kernel");
        check_nvfp4(l.mlp_conv.kernel_projection, h / 4, h, p + " mlp projection");
    }
    check_tensor(d.final_norm, ninfer::DType::BF16, {h}, "dflash/final_norm");
    check_nvfp4(d.hidden_projection, 256, h, "dflash/selector/hidden_projection");
    check_tensor(d.predecessor_codebook, ninfer::DType::BF16, {256, q4::kVocabRows},
                 "dflash/selector/predecessor_codebook");
    check_tensor(d.successor_codebook, ninfer::DType::BF16, {256, q4::kVocabRows},
                 "dflash/selector/successor_codebook");
}

template <class T>
std::vector<T> to_host(const void* device, std::size_t count) {
    std::vector<T> host(count);
    if (cudaMemcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) {
        throw std::runtime_error("cudaMemcpy failed");
    }
    return host;
}

void check_model(const q4::LoadedModel& model, bool companion) {
    const q4::ModelView& v = model.view();
    check(v.embedding.payload != nullptr && v.embedding.n == q4::kVocabRows &&
              v.embedding.k == q4::kHidden,
          "embedding is [248320,2048]");
    check_fp8(v.head, q4::kVocabRows, q4::kHidden, "head");
    check_connection(v.final_connection, false, "final_hyper_connection");
    check(v.dflash.has_value() == companion, "the drafter view follows the companion's presence");
    if (v.dflash) { check_dflash(*v.dflash); }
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

    // The shared Qwen3.6 frontend requires this domain of the artifact's tokenizer. (The Engine's
    // frontend also needs a registered chat template; the Qwen4 template arrives with S9.)
    const auto& resources = model.frontend_resources();
    const ninfer::targets::qwen3_6::frontend_internal::Tokenizer tokenizer(
        {.tokenizer_json         = resources.tokenizer_json,
         .tokenizer_config_json  = resources.tokenizer_config_json,
         .generation_config_json = resources.generation_config_json});
    check(tokenizer.has_exact_token_domain(static_cast<std::size_t>(q4::Geometry::token_domain)),
          "the artifact tokenizer's token domain is 248077");
}

// The leaf's n-gram reader on the real table: its header constants equal the artifact's, and a
// lane-batched gather returns, for every row it addresses, the record stored at the contract's
// address in the file.
void check_ngram_table(const q4::LoadedModel& model, const char* path) {
    q4::NgramTable table({.path = path, .cache_rows = 4096, .io_threads = 4});
    const q4::NgramHashConstants& stored = table.constants();
    const q4::NgramHashConstants& bound  = model.ngram_constants();
    check(stored.multipliers == bound.multipliers && stored.head_offsets == bound.head_offsets &&
              stored.head_sizes == bound.head_sizes,
          "the n-gram table's hash constants equal the artifact's");
    check(table.rows() == 160003584, "the n-gram table holds 160,003,584 rows");
    // A prose-like sequence, an EOS reset, and the domain's extreme ids.
    const std::vector<std::int32_t> tokens{785, 3974, 13, 248044, 0, 1, 248076, 220, 220, 248046};
    std::vector<std::uint8_t> out(tokens.size() * q4::kNgramTokenBytes);
    q4::NgramHistory history;
    table.gather(tokens, history, out, ninfer::RowReplay::Immediate);
    std::FILE* file = std::fopen(path, "rb");
    if (file == nullptr) { throw std::runtime_error("cannot open the n-gram table"); }
    q4::NgramHistory replay;
    bool same = true;
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        const auto rows = q4::ngram_row_ids(tokens[t], replay, stored);
        for (std::size_t head = 0; head < rows.size(); ++head) {
            const std::int64_t row    = rows[head];
            const std::int64_t offset = 4096 * (1 + row / 31) + (row % 31) * 130;
            std::array<std::uint8_t, 130> record{};
            same = same && ::fseeko(file, offset, SEEK_SET) == 0 &&
                   std::fread(record.data(), 1, record.size(), file) == record.size() &&
                   std::equal(record.begin(), record.end(),
                              out.begin() + static_cast<std::ptrdiff_t>((t * rows.size() + head) *
                                                                        record.size()));
        }
    }
    std::fclose(file);
    check(same, "gathered n-gram records equal the file bytes at their contract address");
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
            check_model(model, reader.find("dflash/feature_projection") != nullptr);
            if (const char* table = std::getenv("NINFER_QWEN4_35B_A3B_NGRAM_TABLE");
                table != nullptr && *table != '\0') {
                check_ngram_table(model, table);
            }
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
