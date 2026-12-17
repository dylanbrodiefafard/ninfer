// Teacher-forced DSpark feature capture against the pinned 1214 llama.cpp build.
// Input files in the working directory are ordinal little-endian u32 token arrays.
// Each gets one row-major BF16 output [tokens, 3, 5120], in layer order 37..39.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "llama.h"

namespace {
constexpr int kDim     = 5120;
constexpr int kLayers  = 3;
constexpr int kBatch   = 512;
constexpr int kContext = 12288;

// Capture at the same represented BF16 boundary as the M0.1 dump.
uint16_t bf16(float value) {
    if (!std::isfinite(value)) { throw std::runtime_error("nonfinite feature"); }
    const auto bits = std::bit_cast<uint32_t>(value);
    return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

void capture(llama_context* ctx, int seq, int vocab) {
    const auto stem = std::to_string(seq);
    std::ifstream in(stem + ".u32", std::ios::binary | std::ios::ate);
    const auto bytes = in.tellg();
    if (bytes <= 0 || bytes % 4 != 0 || bytes / 4 > kContext) {
        throw std::runtime_error("invalid token extent");
    }
    const auto n = static_cast<int>(bytes / 4);
    std::vector<llama_token> ids(n);
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(ids.data()), bytes) ||
        std::any_of(ids.begin(), ids.end(),
                    [vocab](llama_token id) { return id < 0 || id >= vocab; })) {
        throw std::runtime_error("invalid token input");
    }
    std::ofstream out(stem + ".bf16", std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    llama_memory_clear(llama_get_memory(ctx), true);
    const std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx), llama_batch_ext_free);
    if (!batch) { throw std::runtime_error("batch allocation failed"); }
    std::vector<uint16_t> rows(static_cast<size_t>(kBatch) * kLayers * kDim);
    for (int lo = 0; lo < n; lo += kBatch) {
        const int size = std::min(kBatch, n - lo);
        llama_batch_ext_clear(batch.get());
        for (int row = 0; row < size; ++row) {
            const llama_pos pos = lo + row;
            const auto slot     = llama_batch_ext_add_token(batch.get(), 0, ids[pos]);
            if (slot < 0 || !llama_batch_ext_set_pos(batch.get(), slot, &pos) ||
                !llama_batch_ext_set_output_logits(batch.get(), slot, true)) {
                throw std::runtime_error("invalid teacher batch");
            }
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            throw std::runtime_error("teacher decode failed");
        }
        for (int layer = 0; layer < kLayers; ++layer) {
            const float* features = llama_get_embeddings_layer_inp(ctx, 37 + layer);
            if (features == nullptr) { throw std::runtime_error("missing DSpark features"); }
            for (int row = 0; row < size; ++row) {
                const auto offset = (static_cast<size_t>(row) * kLayers + layer) * kDim;
                std::transform(features + row * kDim, features + (row + 1) * kDim,
                               rows.begin() + offset, bf16);
            }
        }
        out.write(reinterpret_cast<const char*>(rows.data()),
                  static_cast<std::streamsize>(size) * kLayers * kDim * sizeof(uint16_t));
    }
    out.close();
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 4) {
        throw std::runtime_error("expected sequence count, cal1 GGUF, and Engram GGUF");
    }
    const int seqs = std::stoi(argv[1]);
    if (seqs < 1 || seqs > 32) { throw std::runtime_error("invalid sequence count"); }
    ggml_backend_load_all();
    llama_backend_init();
    const auto cuda = ggml_backend_dev_by_name("CUDA0");
    if (cuda == nullptr) { throw std::runtime_error("CUDA0 is not available"); }
    ggml_backend_dev_t devices[] = {cuda, nullptr};
    const auto cpu               = ggml_backend_cpu_buffer_type();
    // Keep about 28 of 40 routed layers off device; the mapped Engram table stays on the host.
    const llama_model_tensor_buft_override overrides[] = {
        {R"(^blk\.([0-9]|1[0-9]|2[0-7])\.ffn_(up|down|gate|gate_up)_(ch)?exps)", cpu},
        {R"(^per_layer_token_embd\.weight$)", cpu},
        {nullptr, nullptr},
    };
    auto model_params                  = llama_model_default_params();
    model_params.devices               = devices;
    model_params.n_gpu_layers          = 99;
    model_params.tensor_buft_overrides = overrides;
    const char* files[]                = {argv[2], argv[3]};
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_splits(files, 2, model_params), llama_model_free);
    if (!model || llama_model_n_embd(model.get()) != kDim) {
        throw std::runtime_error("unexpected target model");
    }
    auto params      = llama_context_default_params();
    params.n_ctx     = kContext;
    params.n_batch   = kBatch;
    params.n_ubatch  = kBatch;
    params.n_threads = params.n_threads_batch = 16;
    const std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), params), llama_free);
    if (!ctx) { throw std::runtime_error("context initialization failed"); }
    for (int layer = 37; layer <= 39; ++layer) {
        llama_set_embeddings_layer_inp(ctx.get(), layer, true);
    }
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    for (int seq = 0; seq < seqs; ++seq) { capture(ctx.get(), seq, vocab); }
    return EXIT_SUCCESS;
} catch (const std::exception& error) {

    std::cerr << "capture_features: " << error.what() << '\n';
    return EXIT_FAILURE;
}
