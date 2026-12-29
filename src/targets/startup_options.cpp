#include "targets/startup_options.h"

#include "core/expert_helper_pci.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::targets {
namespace {

// The identities served by the shared paged-Program EngineProgram, which implements idle
// retention.
bool paged_program(std::string_view model_id) {
    return model_id == "qwen3.8-flash-next" || model_id == "qwen4-35b-a3b" ||
           model_id == "mistral5-nano";
}

// The identities that instantiate the Qwen4-family runtime.
bool qwen4_family(std::string_view model_id) {
    return model_id == "qwen3.8-flash-next" || model_id == "qwen4-35b-a3b";
}

} // namespace

std::uint32_t resolve_kv_idle_timeout(std::optional<std::uint32_t> requested, std::size_t ram_bytes,
                                      std::string_view model_id) {
    const bool family = paged_program(model_id);
    if (requested.value_or(0) != 0) {
        if (!family) {
            throw std::invalid_argument(
                "--kv-idle-timeout applies only to qwen3.8-flash-next, qwen4-35b-a3b and "
                "mistral5-nano, not '" +
                std::string(model_id) + "'");
        }
        if (ram_bytes == 0) {
            throw std::invalid_argument("--kv-idle-timeout requires --kv-ram-capacity");
        }
    }
    return requested.value_or(family && ram_bytes != 0 ? 30U : 0U);
}

std::int64_t resolve_kv_idle_headroom(std::optional<std::uint32_t> headroom,
                                      std::optional<std::uint32_t> timeout, std::size_t ram_bytes,
                                      std::string_view model_id, bool has_expert_helpers) {
    const bool enabled = resolve_kv_idle_timeout(timeout, ram_bytes, model_id) != 0;
    if (headroom && !paged_program(model_id)) {
        throw std::invalid_argument(
            "--kv-idle-headroom applies only to qwen3.8-flash-next, qwen4-35b-a3b and "
            "mistral5-nano, not '" +
            std::string(model_id) + "'");
    }
    if (headroom && !enabled) {
        throw std::invalid_argument("--kv-idle-headroom requires an enabled --kv-idle-timeout");
    }
    const bool measured_demand = model_id == "mistral5-nano" && has_expert_helpers;
    return headroom.value_or(measured_demand ? 0U : kDefaultKvIdleHeadroomTokens);
}

KvIdleRule resolve_kv_idle_rule(const EngineOptions& options, std::string_view model_id) {
    KvIdleRule rule;
    rule.text_seconds =
        resolve_kv_idle_timeout(options.kv_idle_timeout, options.kv_ram_capacity_bytes, model_id);
    const auto require_owner = [&](const std::optional<std::uint32_t>& value, const char* option) {
        if (!value) { return; }
        if (!paged_program(model_id)) {
            throw std::invalid_argument(std::string(option) +
                                        " applies only to qwen3.8-flash-next, qwen4-35b-a3b and "
                                        "mistral5-nano, not '" +
                                        std::string(model_id) + "'");
        }
        if (rule.text_seconds == 0) {
            throw std::invalid_argument(std::string(option) +
                                        " requires an enabled --kv-idle-timeout");
        }
    };
    require_owner(options.kv_expert_floor, "--kv-expert-floor");
    require_owner(options.kv_idle_tool_timeout, "--kv-idle-timeout-tool");
    require_owner(options.kv_idle_floor_timeout, "--kv-idle-floor-timeout");
    if (rule.text_seconds == 0) { return rule; }
    if (options.kv_idle_tool_timeout == 0U) {
        throw std::invalid_argument("--kv-idle-timeout-tool must be positive");
    }
    if (options.kv_idle_floor_timeout == 0U) {
        throw std::invalid_argument("--kv-idle-floor-timeout must be positive");
    }
    const bool helper = model_id == "mistral5-nano" && !options.expert_helper_pci.empty();
    rule.tool_seconds = options.kv_idle_tool_timeout.value_or(
        helper ? std::max(rule.text_seconds, kKvIdleToolSeconds) : rule.text_seconds);
    const std::uint32_t shorter = std::min(rule.text_seconds, rule.tool_seconds);
    rule.below_floor_seconds =
        options.kv_idle_floor_timeout.value_or(std::min(shorter, kKvIdleBelowFloorSeconds));
    if (rule.below_floor_seconds > shorter) {
        throw std::invalid_argument("--kv-idle-floor-timeout exceeds --kv-idle-timeout or "
                                    "--kv-idle-timeout-tool");
    }
    rule.floor_tokens =
        options.kv_expert_floor.value_or(helper ? kMistral5NanoExpertFloorTokens : 0U);
    return rule;
}

std::vector<std::string> resolve_expert_helper_pci(std::span<const std::string> pci) {
    if (pci.empty()) { return {}; }
    std::vector<std::string> normalized;
    for (const std::string& address : pci) { append_expert_helper_pci(normalized, address); }
#ifndef NINFER_ENABLE_HIP_EXPERT_HELPER
    throw std::invalid_argument(
        "expert helper requires a build with NINFER_ENABLE_HIP_EXPERT_HELPER=ON");
#else
    return normalized;
#endif
}

void validate_expert_helper_option(std::span<const std::string> pci, std::string_view model_id) {
    if (pci.empty()) { return; }
    if (model_id != "qwen3.8-flash-next" && model_id != "mistral5-nano") {
        throw std::invalid_argument(
            "--expert-helper-pci applies only to qwen3.8-flash-next and mistral5-nano, not '" +
            std::string(model_id) + "'");
    }
    if (model_id == "qwen3.8-flash-next" && pci.size() != 1) {
        throw std::invalid_argument("--expert-helper-pci accepts only one address for Flash-Next");
    }
    (void)resolve_expert_helper_pci(pci);
}

void validate_expert_ram_capacity_option(const std::optional<std::uint64_t>& bytes,
                                         std::string_view model_id) {
    if (bytes && model_id != "mistral5-nano") {
        throw std::invalid_argument("--expert-ram-capacity applies only to mistral5-nano, not '" +
                                    std::string(model_id) + "'");
    }
}

void validate_identity_options(const EngineOptions& options, std::string_view model_id) {
    if (options.expert_helper_dispatch &&
        (model_id != "mistral5-nano" || options.expert_helper_pci.size() != 2)) {
        throw std::invalid_argument(
            "--expert-helper-dispatch applies only to mistral5-nano with exactly two helpers");
    }
    if (options.routed_prepare) {
        if (model_id != "mistral5-nano") {
            throw std::invalid_argument("--routed-prepare applies only to mistral5-nano");
        }
        if (*options.routed_prepare == RoutedPrepare::Published &&
            options.expert_helper_pci.empty()) {
            throw std::invalid_argument("--routed-prepare published: no expert-helper backend");
        }
    }
    if (options.expert_helper_return) {
        if (model_id != "mistral5-nano" || options.expert_helper_pci.size() != 2) {
            throw std::invalid_argument(
                "--expert-helper-return applies only to mistral5-nano with exactly two helpers");
        }
        const auto width = options.expert_helper_return->concurrent_min_width;
        if (width && (*width == 0 || *width > ExpertHelperReturn::kMaxWidth)) {
            throw std::invalid_argument("--expert-helper-return requires a width from 1 to 48");
        }
    }
    validate_expert_helper_option(options.expert_helper_pci, model_id);
    validate_expert_ram_capacity_option(options.expert_ram_capacity_bytes, model_id);
    const bool counts  = !options.expert_counts_path.empty();
    const bool history = !options.expert_counts_history_path.empty();
    if ((counts || history) && (model_id != "mistral5-nano" || options.expert_helper_pci.empty())) {
        throw std::invalid_argument(
            std::string(counts ? "--expert-counts" : "--expert-counts-history") +
            " applies only to mistral5-nano with --expert-helper-pci");
    }
    if (counts && options.expert_counts_path == options.expert_counts_history_path) {
        throw std::invalid_argument("--expert-counts and --expert-counts-history need two files");
    }
    if (options.expert_mirror_any &&
        (model_id != "mistral5-nano" || options.expert_helper_pci.empty())) {
        throw std::invalid_argument(
            "--expert-mirrors any applies only to mistral5-nano with --expert-helper-pci");
    }
    if (options.output_head != OutputHead::Bf16 &&
        (model_id != "mistral5-nano" || options.speculative.backend != SpeculativeBackend::Mtp)) {
        throw std::invalid_argument(
            "--output-head mxfp8-rescore applies only to mistral5-nano with --spec mtp");
    }
    if ((options.expert_residency.mode != ExpertResidency::Static ||
         options.expert_residency.tuned()) &&
        model_id != "qwen3.8-flash-next") {
        throw std::invalid_argument("--expert-residency applies only to qwen3.8-flash-next, not '" +
                                    std::string(model_id) + "'");
    }
    if (!qwen4_family(model_id)) {
        const auto reject = [&](bool present, const char* option) {
            if (present) {
                throw std::invalid_argument(std::string(option) +
                                            " applies only to qwen3.8-flash-next and "
                                            "qwen4-35b-a3b, not '" +
                                            std::string(model_id) + "'");
            }
        };
        reject(!options.ngram_table_path.empty(), "--ngram-table");
        reject(options.ngram_ram_capacity_bytes != 0, "--ngram-ram-capacity");
        reject(options.qsa_select_budget.has_value(), "--qsa-select-budget");
        reject(options.expert_prefill_activation.has_value(), "--expert-prefill-activation");
        reject(!options.expert_route_profile_path.empty(), "--expert-route-profile");
    }
    // The numeric speculation log serves the adaptive drafters of the Qwen4 family and Mistral 5
    // Nano's MTP head. The qualification width override serves only the chain controller's
    // targets: Flash-Next's helper captures fewer widths than its ceiling at C >= 3, so a forced
    // width there could name a shape with no graph.
    const bool mtp =
        model_id == "mistral5-nano" && options.speculative.backend == SpeculativeBackend::Mtp;
    if (!qwen4_family(model_id) && !mtp && !options.speculation_log_path.empty()) {
        throw std::invalid_argument("--speculation-log applies only to qwen3.8-flash-next, "
                                    "qwen4-35b-a3b and mistral5-nano with --spec mtp, not '" +
                                    std::string(model_id) + "'");
    }
    if (options.speculative.forced_draft_tokens && model_id != "qwen4-35b-a3b" && !mtp) {
        throw std::invalid_argument("--qualify-draft-tokens applies only to qwen4-35b-a3b and "
                                    "mistral5-nano with --spec mtp, not '" +
                                    std::string(model_id) + "'");
    }
    if (options.speculative.forced_draft_tokens && !options.speculative.adaptive_draft) {
        throw std::invalid_argument("--qualify-draft-tokens requires --adaptive-draft");
    }
    if (!options.kv_idle_log_path.empty() && !paged_program(model_id)) {
        throw std::invalid_argument("--kv-idle-log applies only to qwen3.8-flash-next, "
                                    "qwen4-35b-a3b and mistral5-nano, not '" +
                                    std::string(model_id) + "'");
    }
    (void)resolve_kv_idle_rule(options, model_id);
    (void)resolve_kv_idle_headroom(options.kv_idle_headroom, options.kv_idle_timeout,
                                   options.kv_ram_capacity_bytes, model_id,
                                   !options.expert_helper_pci.empty());
}
} // namespace ninfer::targets
