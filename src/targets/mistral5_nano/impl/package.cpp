#include <ninfer/targets/mistral5_nano/package.h>

#include "ninfer/ops/dsa.h"
#include "targets/mistral5/impl/config.h"
#include "targets/mistral5/impl/runtime/forward.h"
#include "targets/mistral5/impl/runtime/program.h"
#include "targets/mistral5_nano/impl/load/binder.h"
#include "targets/startup_options.h"

#include "artifact/reader.h"

#include <ninfer/targets/qwen3_6/frontend_resources.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::mistral5_nano {
namespace {

// The checkpoint's published sampling (README, "Recommended sampling"), and the p-less temperature
// of the ladder campaign (docs/maintainer/ladder-benchmark.md, "Mistral 5 Nano"): every arm from
// greedy decoding to 2.0 was on the plateau, with accuracy falling as temperature rises, and 1.0 is
// the warmest arm within one point of the best. Reasoning cannot be disabled, so the non-thinking
// preset is the same.
constexpr SamplingPreset kNanoPreset{.p_less_temperature = 1.0F,
                                     .temperature        = 1.0F,
                                     .top_k              = 0,
                                     .top_p              = 1.0F,
                                     .min_p              = 0.005F,
                                     .presence_penalty   = 0.0F,
                                     .frequency_penalty  = 0.0F};
constexpr ModelSamplingDefaults kNanoDefaults{.thinking = kNanoPreset, .non_thinking = kNanoPreset};

static_assert(kMistral5NanoDraftCeiling == kMaxDrafts,
              "the startup default drafts the MTP head's full depth");
static_assert(kMistral5NanoPrefillChunk == static_cast<std::uint32_t>(Forward::kMaxChunkTokens),
              "the startup default prefills the widest chunk");

void reject(bool unsupported, const char* what) {
    if (unsupported) {
        throw std::invalid_argument(std::string("mistral5-nano does not support ") + what);
    }
}

} // namespace

ModelSamplingDefaults Package::sampling_defaults(std::string_view model) {
    if (model == model_id) { return kNanoDefaults; }
    throw std::runtime_error("model '" + std::string(model) +
                             "' has no sampling defaults in target package '" +
                             std::string(target_key) + "'");
}

void Package::validate_options(const EngineOptions& options) {
    if (options.max_concurrency == 0 ||
        options.max_concurrency > static_cast<std::uint32_t>(kMaxLanes)) {
        throw std::invalid_argument("mistral5-nano --max-concurrency must be in [1, " +
                                    std::to_string(kMaxLanes) + "]");
    }
    // The MTP head is the only drafter: --spec mtp with at most kMaxDrafts drafts (0 selects
    // kMaxDrafts), fixed or adaptive.
    const SpeculativeOptions& speculative = options.speculative;
    reject(speculative.backend == SpeculativeBackend::DFlash, "DFlash (--spec dflash)");
    reject(speculative.proposal_head != ProposalHead::Full ||
               speculative.dflash_verify_width != 0 ||
               speculative.dflash_p_less_draft_temperature.has_value(),
           "DFlash options (--lm-head-draft, --dflash-*)");
    reject(speculative.backend == SpeculativeBackend::None &&
               (speculative.draft_tokens != 0 || speculative.adaptive_draft),
           "--draft-tokens or --adaptive-draft without --spec mtp");
    if (speculative.draft_tokens > static_cast<std::uint32_t>(kMaxDrafts)) {
        throw std::invalid_argument("mistral5-nano --draft-tokens must be in [0, " +
                                    std::to_string(kMaxDrafts) + "]");
    }
    // The qualification width is in [0, ceiling], the ceiling kMaxDrafts when draft_tokens is 0.
    const std::uint32_t ceiling = speculative.draft_tokens == 0
                                      ? static_cast<std::uint32_t>(kMaxDrafts)
                                      : speculative.draft_tokens;
    if (speculative.forced_draft_tokens &&
        (speculative.backend != SpeculativeBackend::Mtp || !speculative.adaptive_draft ||
         *speculative.forced_draft_tokens > ceiling)) {
        throw std::invalid_argument("mistral5-nano --qualify-draft-tokens requires --spec mtp "
                                    "--adaptive-draft and K in [0, ceiling]");
    }
    // A qualification width runs in every round, so it must fit one with every request active.
    // Fixed and adaptive drafting instead lower the count of a round with too many rows.
    if (const std::int32_t most =
            round_draft_limit(static_cast<std::int32_t>(options.max_concurrency));
        speculative.forced_draft_tokens &&
        *speculative.forced_draft_tokens > static_cast<std::uint32_t>(most)) {
        throw std::invalid_argument("mistral5-nano --qualify-draft-tokens is at most " +
                                    std::to_string(most) + " at --max-concurrency " +
                                    std::to_string(options.max_concurrency) + ": a round holds " +
                                    std::to_string(kMaxRoundColumns) + " packed columns");
    }
    reject(speculative.backend != SpeculativeBackend::Mtp && !options.speculation_log_path.empty(),
           "--speculation-log without --spec mtp");
    reject(!options.context_checkpoint_marks.empty(),
           "context checkpoints (--context-checkpoints)");
    reject(options.enable_vision, "Vision (--vision)");
    reject(options.kv_cache != KvCacheStorage::Fp8,
           "--kv-dtype other than fp8: its DSA attention state is FP8");
    reject(options.sage_attn || options.keep_frac < 1.0F || options.xattn_tau < 1.0F,
           "sparse or Sage attention (--sage, --keep-frac, --xattn-tau)");
    // One prefill step is one Forward call.
    constexpr auto kMaxChunk = static_cast<std::uint32_t>(Forward::kMaxChunkTokens);
    if (options.prefill_chunk == 0 || options.prefill_chunk > kMaxChunk) {
        throw std::invalid_argument("mistral5-nano --prefill-chunk must be in [1, " +
                                    std::to_string(kMaxChunk) + "]");
    }
    if (options.max_context > static_cast<std::uint32_t>(ops::kDsaMaximumCapacity)) {
        throw std::invalid_argument("mistral5-nano max_context must be at most " +
                                    std::to_string(ops::kDsaMaximumCapacity));
    }
}

std::unique_ptr<LoadedModel> Package::start_load(const artifact::Reader& reader,
                                                 const EngineOptions& options,
                                                 DeviceContext& device,
                                                 artifact::LoadProgress* progress) {
    return std::make_unique<LoadedModel>(reader, device, progress,
                                         options.output_head == OutputHead::Mxfp8
                                             ? OutputHeadPlacement::File
                                             : OutputHeadPlacement::Device);
}

Package::Frontend Package::make_frontend(const LoadedModel& model) {
    Frontend frontend = qwen3_6::make_frontend(model.frontend_resources());
    if (!frontend.has_exact_token_domain(static_cast<std::size_t>(kTokenDomain))) {
        throw std::invalid_argument("tekken.json does not define exactly the " +
                                    std::to_string(kTokenDomain) +
                                    " token ids of the vocabulary head");
    }
    return frontend;
}

std::unique_ptr<Package::Program> Package::create_program(const LoadedModel& model,
                                                          const EngineOptions& options,
                                                          DeviceContext& device,
                                                          std::future<Program::HostArenas> arenas) {
    return std::make_unique<Program>(model, options, device, std::move(arenas));
}

} // namespace ninfer::targets::mistral5_nano
