#include <ninfer/targets/qwen4_35b_a3b/package.h>

#include "ninfer/ops/moe_experts.h"
#include "ninfer/ops/qsa.h"
#include "targets/qwen4/impl/runtime/forward.h"
#include "targets/qwen4/impl/runtime/program.h"
#include "targets/qwen4_35b_a3b/impl/load/binder.h"
#include "targets/startup_options.h"

#include "artifact/materializer.h"
#include "artifact/reader.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::qwen4_35b_a3b {
namespace {

// The leaf's sampling and token-domain bounds are the shared Qwen3.6 frontend's: it builds the
// frontend from the artifact's tokenizer and rejects any other domain.
static_assert(Geometry::token_domain == static_cast<std::int32_t>(qwen3_6::kTokenDomain));

// Qwen3.8-27B's measured p-less temperature (docs/maintainer/ladder-benchmark.md); this model
// has no ladder measurement of its own.
constexpr float kPLessTemperature = 1.5F;

// The checkpoint's published presets (README: Thinking temperature 1.0, top-p 0.95, top-k 20;
// non-thinking temperature 0.7, top-p 0.80, top-k 20, presence penalty 1.5).
constexpr ModelSamplingDefaults kQwen4Defaults{
    .thinking     = {.p_less_temperature = kPLessTemperature,
                     .temperature        = 1.0F,
                     .top_k              = 20,
                     .top_p              = 0.95F,
                     .min_p              = 0.0F,
                     .presence_penalty   = 0.0F,
                     .frequency_penalty  = 0.0F},
    .non_thinking = {.p_less_temperature = kPLessTemperature,
                     .temperature        = 0.7F,
                     .top_k              = 20,
                     .top_p              = 0.80F,
                     .min_p              = 0.0F,
                     .presence_penalty   = 1.5F,
                     .frequency_penalty  = 0.0F},
};

void reject(bool unsupported, const char* what) {
    if (unsupported) {
        throw std::invalid_argument(std::string("qwen4-35b-a3b does not support ") + what);
    }
}

} // namespace

ModelSamplingDefaults Package::sampling_defaults(std::string_view model) {
    if (model == model_id) { return kQwen4Defaults; }
    throw std::runtime_error("model '" + std::string(model) +
                             "' has no sampling defaults in target package '" +
                             std::string(target_key) + "'");
}

void Package::validate_options(const EngineOptions& options) {
    // Every routed record lives in a fixed VRAM slot; there is no gfx1201 helper placement.
    validate_expert_helper_option(options.expert_helper_pci, model_id);
    validate_expert_ram_capacity_option(options.expert_ram_capacity_bytes, model_id);
    validate_speculative_options(options.speculative);
    (void)resolve_kv_idle_timeout(options.kv_idle_timeout, options.kv_ram_capacity_bytes, model_id);
    (void)resolve_kv_idle_headroom(options.kv_idle_headroom, options.kv_idle_timeout,
                                   options.kv_ram_capacity_bytes, model_id);
    if (options.kv_ram_system_prompts != 0 && options.kv_ram_capacity_bytes == 0) {
        throw std::invalid_argument("--kv-ram-system-prompts requires --kv-ram-capacity");
    }
    if (options.kv_disk_capacity_bytes != 0 &&
        (options.kv_ram_capacity_bytes == 0 || options.kv_disk_location.empty())) {
        throw std::invalid_argument("the disk KV tier requires RAM capacity and a disk location");
    }
    if (options.kv_disk_capacity_bytes == 0 && !options.kv_disk_location.empty()) {
        throw std::invalid_argument("a disk KV location requires disk capacity");
    }
    reject(!options.context_checkpoint_marks.empty(),
           "context checkpoints (--context-checkpoints)");
    reject(options.enable_vision, "Vision (--vision)");
    reject(options.kv_cache == KvCacheStorage::Int8Group64, "INT8 KV (--kv-dtype int8)");
    reject(options.kv_cache == KvCacheStorage::Fp8, "FP8 KV (--kv-dtype fp8)");
    reject(options.sage_attn || options.keep_frac < 1.0F || options.xattn_tau < 1.0F,
           "sparse or Sage attention (--sage, --keep-frac, --xattn-tau)");
    reject(!options.use_cuda_graph, "eager decode (--no-cuda-graph)");
    if (options.ngram_table_path.empty()) {
        throw std::invalid_argument("qwen4-35b-a3b requires --ngram-table");
    }
    // The prefill chunk is also this target's super-chunk, its prefill and interruption unit
    // (resident experts stream no windows to amortize); one Forward call takes at most
    // ops::kMoeMaxTokens tokens.
    constexpr auto kMaxChunk = static_cast<std::uint32_t>(ops::kMoeMaxTokens);
    if (options.prefill_chunk == 0 || options.prefill_chunk > kMaxChunk) {
        throw std::invalid_argument("qwen4-35b-a3b --prefill-chunk must be in [1, " +
                                    std::to_string(kMaxChunk) + "]");
    }
    if (options.max_context > static_cast<std::uint32_t>(kQsa.native_capacity)) {
        throw std::invalid_argument("qwen4-35b-a3b max_context must be at most " +
                                    std::to_string(kQsa.native_capacity));
    }
}

std::unique_ptr<LoadedModel> Package::start_load(const artifact::Reader& reader,
                                                 DeviceContext& device,
                                                 artifact::LoadProgress* progress) {
    return std::make_unique<LoadedModel>(reader, device, progress,
                                         LoadedModel::DenseLoad::Overlapped);
}

Package::Frontend Package::make_frontend(const LoadedModel& model) {
    return qwen3_6::make_frontend(model.frontend_resources(), false);
}

std::unique_ptr<Package::Program> Package::create_program(const LoadedModel& model,
                                                          const EngineOptions& options,
                                                          DeviceContext& device,
                                                          std::future<Program::HostArenas> arenas) {
    return std::make_unique<Program>(model, options, device, std::move(arenas));
}

} // namespace ninfer::targets::qwen4_35b_a3b
