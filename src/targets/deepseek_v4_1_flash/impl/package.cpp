#include <ninfer/targets/deepseek_v4_1_flash/package.h>

#include "targets/deepseek_v4_1_flash/impl/config.h"
#include "targets/deepseek_v4_1_flash/impl/engine/expert_options.h"
#include "targets/deepseek_v4_1_flash/impl/load/model.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/program.h"

#include "artifact/reader.h"
#include "targets/startup_options.h"

#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::targets::deepseek_v4_1_flash {
namespace {

// The presets of requests that opt out of p-less sampling (the product default, which runs at
// temperature 1.5 unless a request sets one): temperature 1.0 and top-p 1.0 in both modes.
constexpr ModelSamplingDefaults kDeepSeekDefaults{
    .thinking     = {.temperature       = 1.0F,
                     .top_k             = 0,
                     .top_p             = 1.0F,
                     .min_p             = 0.0F,
                     .presence_penalty  = 0.0F,
                     .frequency_penalty = 0.0F},
    .non_thinking = {.temperature       = 1.0F,
                     .top_k             = 0,
                     .top_p             = 1.0F,
                     .min_p             = 0.0F,
                     .presence_penalty  = 0.0F,
                     .frequency_penalty = 0.0F},
};

// The RAM tier's pinned arena must leave the pinned expert tail and the Engram RAM tier their
// host memory.
constexpr std::size_t kMaxKvRamCapacityBytes = std::size_t{16} << 30;

void reject(bool unsupported, const char* what) {
    if (unsupported) {
        throw std::invalid_argument(std::string("deepseek-v4.1-flash/gsq-rco-coder does not "
                                                "support ") +
                                    what);
    }
}

} // namespace

ModelSamplingDefaults Package::sampling_defaults() { return kDeepSeekDefaults; }

void Package::validate_options(const EngineOptions& options,
                               const std::filesystem::path& sysfs_root) {
    static_assert(kMaxLanes <= kMaximumConcurrency);
    if (options.max_concurrency == 0 || options.max_concurrency > kMaxLanes) {
        throw std::invalid_argument("DeepSeek --max-concurrency must be in [1," +
                                    std::to_string(kMaxLanes) + "]");
    }
    // The model defines its KV and state formats; the default nvfp4 selects nothing for it.
    reject(options.kv_cache != KvCacheStorage::Nvfp4,
           "--kv-dtype other than the default nvfp4 (the model defines its KV and state formats)");
    reject(options.enable_vision, "Vision (--vision)");
    reject(!options.context_checkpoint_marks.empty(),
           "context checkpoints (--context-checkpoints)");
    const SpeculativeOptions& spec = options.speculative;
    reject(spec.backend != SpeculativeBackend::None && spec.backend != SpeculativeBackend::DSpark,
           "a speculative backend other than DSpark (--spec dspark)");
    reject(spec.backend == SpeculativeBackend::None &&
               (spec.draft_tokens != 0 || spec.adaptive_draft),
           "--draft-tokens or --adaptive-draft without --spec dspark");
    reject(spec.proposal_head != ProposalHead::Full || spec.dflash_verify_width != 0 ||
               spec.dflash_p_less_draft_temperature.has_value(),
           "--lm-head-draft, --dflash-verify-width or --dflash-p-less-draft-temperature");
    if (spec.draft_tokens > static_cast<std::uint32_t>(kDsparkBlock)) {
        throw std::invalid_argument(
            "deepseek-v4.1-flash/gsq-rco-coder: --draft-tokens must be in [0,5] (0: 5)");
    }
    // The RAM tier is opt-in (8 GiB recommended: about 450 entries of 8K tokens, each 7 MB of
    // pages and two 5.8 MB continuation images).
    if (options.kv_ram_capacity_bytes > kMaxKvRamCapacityBytes) {
        throw std::invalid_argument(
            "deepseek-v4.1-flash/gsq-rco-coder --kv-ram-capacity must be at most 16384 MiB");
    }
    // The Engine checks that system-prompt entries (--kv-ram-system-prompts) and the SSD tier have
    // the RAM tier (validate_kv_system_prompt_options, validate_kv_disk_options).
    reject(options.kv_idle_timeout.has_value() || options.kv_idle_headroom.has_value(),
           "idle KV eviction (--kv-idle-timeout, --kv-idle-headroom)");
    reject(options.sage_attn || options.keep_frac < 1.0F || options.xattn_tau < 1.0F,
           "sparse or Sage attention (--sage, --keep-frac, --xattn-tau)");
    reject(options.qsa_select_budget.has_value(), "--qsa-select-budget");
    reject(options.expert_prefill_activation.has_value(),
           "--expert-prefill-activation (the activation profile is fixed at A8)");
    reject(options.prefill_mode == PrefillMode::DecoderReplay &&
               options.expert_helper_pcis.size() == 1,
           "--prefill-mode replay with one --expert-helper-pci (use zero or two helpers)");
    static_cast<void>(validate_expert_helper_option(
        options.expert_helper_pcis, options.expert_helper_roles, Package::model_id, sysfs_root));
    if (options.expert_flex_mirrors && (options.expert_helper_pcis.empty() ||
                                        (options.expert_residency.mode != ExpertResidency::Static &&
                                         options.expert_helper_pcis.size() != kMaxExpertHelpers))) {
        throw std::invalid_argument("deepseek-v4.1-flash/gsq-rco-coder: --expert-flex-mirrors "
                                    "needs static helpers or an adaptive pair");
    }
    if (options.expert_pair_split && (options.expert_helper_pcis.size() != kMaxExpertHelpers ||
                                      options.expert_residency.mode != ExpertResidency::Static)) {
        throw std::invalid_argument("deepseek-v4.1-flash/gsq-rco-coder: --expert-pair-split "
                                    "needs two static helpers");
    }
    if (options.expert_helper_margin_mib &&
        (options.expert_helper_pcis.size() != kMaxExpertHelpers ||
         options.expert_residency.mode != ExpertResidency::Static)) {
        throw std::invalid_argument("deepseek-v4.1-flash/gsq-rco-coder: --expert-helper-margin "
                                    "needs two static helpers");
    }
    if (options.expert_helper_margin_mib &&
        (*options.expert_helper_margin_mib < kMinExpertHelperMarginMib ||
         *options.expert_helper_margin_mib > kDefaultExpertHelperMarginMib)) {
        throw std::invalid_argument("deepseek-v4.1-flash/gsq-rco-coder: --expert-helper-margin "
                                    "is out of range");
    }
    if (!options.expert_primary_pins.empty() && options.expert_primary_pins != "auto" &&
        (options.expert_helper_pcis.size() != kMaxExpertHelpers ||
         options.expert_residency.mode != ExpertResidency::Static || options.expert_flex_mirrors)) {
        throw std::invalid_argument("deepseek-v4.1-flash/gsq-rco-coder: --expert-primary-pins "
                                    "needs two static helpers without flex mirrors");
    }
    // The DeepSeek policies do not use Flash-Next's round-wide criticality gate.
    reject(options.expert_residency.criticality_gate.has_value(), "--expert-residency-gate");
    if (options.expert_helper_pcis.size() == kMaxExpertHelpers) {
        reject(options.expert_residency.hysteresis.has_value() ||
                   options.expert_residency.gen5_starts.has_value() ||
                   options.expert_residency.x4_starts.has_value(),
               "host-tail residency tuning on a helper pair");
    }
    if (options.expert_residency.tuned() &&
        options.expert_residency.mode != ExpertResidency::Adaptive) {
        throw std::invalid_argument(
            "deepseek-v4.1-flash/gsq-rco-coder: --expert-residency-* parameters need "
            "--expert-residency adaptive");
    }
#ifndef NINFER_ENABLE_HIP_EXPERT_HELPER
    reject(options.expert_residency.mode == ExpertResidency::Adaptive,
           "--expert-residency adaptive without NINFER_ENABLE_HIP_EXPERT_HELPER=ON");
#endif
    reject(options.expert_residency.x4_starts.has_value() && options.expert_helper_pcis.empty(),
           "--expert-residency-x4-rate without --expert-helper-pci");
    static_cast<void>(resolve_expert_movement(options.expert_residency));
    reject(!options.speculation_log_path.empty() && spec.backend != SpeculativeBackend::DSpark,
           "--speculation-log without --spec dspark");
    reject(!options.use_cuda_graph, "eager decode (--no-cuda-graph)");
    if (options.ngram_table_path.empty()) {
        throw std::invalid_argument(
            "deepseek-v4.1-flash/gsq-rco-coder requires its Engram tier file (--ngram-table)");
    }
    if (options.prefill_chunk == 0 ||
        options.prefill_chunk > static_cast<std::uint32_t>(kMaxForwardTokens)) {
        throw std::invalid_argument(
            "deepseek-v4.1-flash/gsq-rco-coder --prefill-chunk must be in [1, " +
            std::to_string(kMaxForwardTokens) + "]");
    }
    if (options.prefill_step && !valid_prefill_step(*options.prefill_step, options.prefill_chunk)) {
        throw std::invalid_argument("deepseek-v4.1-flash/gsq-rco-coder --prefill-step must be " +
                                    std::to_string(kMaxPrefillStep) +
                                    " or a smaller positive multiple of --prefill-chunk");
    }
    if (options.prefill_mode == PrefillMode::DecoderReplay &&
        options.prefill_chunk < static_cast<std::uint32_t>(kReplayTokens)) {
        throw std::invalid_argument(
            "deepseek-v4.1-flash/gsq-rco-coder --prefill-mode replay needs --prefill-chunk of at "
            "least " +
            std::to_string(kReplayTokens));
    }
    if (options.max_context > static_cast<std::uint32_t>(kMaxContext)) {
        throw std::invalid_argument(
            "deepseek-v4.1-flash/gsq-rco-coder max_context must be at most " +
            std::to_string(kMaxContext));
    }
    const bool automatic = options.kv_capacity.mode == KvCapacityMode::Automatic;
    if (!automatic && options.kv_capacity.explicit_tokens < options.max_context) {
        throw std::invalid_argument("DeepSeek --kv-capacity must hold at least one max context");
    }
    if (kv_capacity_pages(options) > kMaxKvPages) {
        const std::string limit = std::to_string(kMaxKvCapacity);
        if (automatic) {
            throw std::invalid_argument("DeepSeek --kv-capacity auto exceeds " + limit +
                                        " tokens after rounding each lane's context to whole "
                                        "pages; set --kv-capacity " +
                                        limit + " or reduce concurrency or context");
        }
        throw std::invalid_argument("DeepSeek --kv-capacity must be at most " + limit + " tokens");
    }
}

std::unique_ptr<LoadedModel> Package::load(const artifact::Reader& reader, DeviceContext& device,
                                           artifact::LoadProgress* progress,
                                           std::string_view expert_profile,
                                           std::string_view expert_primary_pins,
                                           std::string_view expert_placement_counts) {
    return std::make_unique<LoadedModel>(reader, device, progress, expert_profile,
                                         expert_primary_pins, expert_placement_counts);
}

Package::Frontend Package::make_frontend(const LoadedModel& model) {
    Frontend frontend(model.bpe_vocabulary_json(), model.checkpoint());
    if (const char* force = std::getenv("NINFER_DEEPSEEK_FORCE_CONTENT_CLOSE")) {
        if (std::string_view(force) != "1") {
            throw std::invalid_argument("NINFER_DEEPSEEK_FORCE_CONTENT_CLOSE must be 1 or unset");
        }
        frontend.force_content_close();
    }
    return frontend;
}

std::unique_ptr<Package::Program> Package::create_program(const LoadedModel& model,
                                                          const EngineOptions& options,
                                                          DeviceContext& device) {
    return std::make_unique<Program>(model, options, device);
}

} // namespace ninfer::targets::deepseek_v4_1_flash
