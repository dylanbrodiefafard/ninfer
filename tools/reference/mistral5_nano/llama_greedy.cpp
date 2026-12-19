// Greedy continuation of a token prompt with llama.cpp, the input of acceptance.py.
//
// Usage: llama_greedy MODEL.gguf PROMPT.i32 MAX_NEW OUT.i32
//
// PROMPT.i32 holds the prompt's token IDs as native int32 (encoded by mistral_common, so no
// llama.cpp tokenizer is involved). The tool decodes the prompt, then appends the argmax token one
// position at a time until MAX_NEW tokens or EOS, and writes prompt and continuation to OUT.i32.
// Routed experts stay in host memory, every other tensor is offloaded to the GPU. Built against
// libllama, outside the NInfer build; see README.md.

#include "ggml-backend.h"
#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr llama_token kEosToken   = 2; // `</s>` in Tekken v15
constexpr uint32_t kContextTokens = 4096;
constexpr uint32_t kBatchTokens   = 512;
constexpr int32_t kThreads        = 16;

struct ModelDeleter {
    void operator()(llama_model* model) const { llama_model_free(model); }
};

struct ContextDeleter {
    void operator()(llama_context* context) const { llama_free(context); }
};

[[nodiscard]] bool read_tokens(const char* path, std::vector<llama_token>& tokens) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) { return false; }
    const std::streamoff bytes = stream.tellg();
    if (bytes <= 0 || bytes % static_cast<std::streamoff>(sizeof(llama_token)) != 0) {
        return false;
    }
    tokens.resize(static_cast<size_t>(bytes) / sizeof(llama_token));
    stream.seekg(0);
    return static_cast<bool>(
        stream.read(reinterpret_cast<char*>(tokens.data()), static_cast<std::streamsize>(bytes)));
}

// Decodes `count` tokens at the context's next positions. llama_decode and llama_batch_get_one are
// deprecated at the pinned llama.cpp in favour of llama_process with llama_batch_ext, whose header
// still marks logits retrieval for that path as unimplemented, so the tool keeps the helper.
[[nodiscard]] bool decode(llama_context* context, llama_token* tokens, int32_t count) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    return llama_decode(context, llama_batch_get_one(tokens, count)) == 0;
#pragma GCC diagnostic pop
}

[[nodiscard]] llama_token argmax(const float* logits, int32_t vocab) {
    llama_token best = 0;
    for (llama_token id = 1; id < vocab; ++id) {
        if (logits[id] > logits[best]) { best = id; }
    }
    return best;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s MODEL.gguf PROMPT.i32 MAX_NEW OUT.i32\n", argv[0]);
        return 2;
    }
    std::vector<llama_token> tokens;
    if (!read_tokens(argv[2], tokens)) {
        std::fprintf(stderr, "cannot read a non-empty int32 token file from %s\n", argv[2]);
        return 1;
    }
    char* end          = nullptr;
    const long max_new = std::strtol(argv[3], &end, 10);
    if (*end != '\0' || max_new <= 0 ||
        tokens.size() + static_cast<size_t>(max_new) > kContextTokens) {
        std::fprintf(stderr, "MAX_NEW must be positive and fit a %u-token context\n",
                     kContextTokens);
        return 1;
    }

    llama_backend_init();
    llama_model_params model_params                              = llama_model_default_params();
    model_params.n_gpu_layers                                    = 999;
    static const llama_model_tensor_buft_override kHostExperts[] = {
        {"ffn_(up|down)_exps", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    model_params.tensor_buft_overrides = kHostExperts;
    const std::unique_ptr<llama_model, ModelDeleter> model(
        llama_model_load_from_file(argv[1], model_params));
    if (!model) {
        std::fprintf(stderr, "cannot load %s\n", argv[1]);
        return 1;
    }
    llama_context_params context_params = llama_context_default_params();
    context_params.n_ctx                = kContextTokens;
    context_params.n_batch = context_params.n_ubatch = kBatchTokens;
    context_params.n_threads = context_params.n_threads_batch = kThreads;
    const std::unique_ptr<llama_context, ContextDeleter> context(
        llama_init_from_model(model.get(), context_params));
    if (!context) {
        std::fprintf(stderr, "cannot create a context\n");
        return 1;
    }
    const int32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

    // The prompt fits one decode call: llama_decode splits it into n_ubatch micro-batches.
    if (!decode(context.get(), tokens.data(), static_cast<int32_t>(tokens.size()))) {
        std::fprintf(stderr, "prompt decode failed\n");
        return 1;
    }
    for (long step = 0; step < max_new; ++step) {
        tokens.push_back(argmax(llama_get_logits_ith(context.get(), -1), vocab));
        if (tokens.back() == kEosToken) { break; }
        if (!decode(context.get(), &tokens.back(), 1)) {
            std::fprintf(stderr, "decode failed at step %ld\n", step);
            return 1;
        }
    }

    std::ofstream out(argv[4], std::ios::binary);
    out.write(reinterpret_cast<const char*>(tokens.data()),
              static_cast<std::streamsize>(tokens.size() * sizeof(llama_token)));
    if (!out) {
        std::fprintf(stderr, "cannot write %s\n", argv[4]);
        return 1;
    }
    std::printf("%zu tokens\n", tokens.size());
    return 0;
}
