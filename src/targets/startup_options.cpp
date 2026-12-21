#include "targets/startup_options.h"

#include "core/expert_helper_pci.h"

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
                                      std::string_view model_id) {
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
    return headroom.value_or(kDefaultKvIdleHeadroomTokens);
}

void validate_expert_helper_build(const std::optional<std::string>& pci) {
    if (!pci) { return; }
    static_cast<void>(normalize_helper_pci(*pci));
#ifndef NINFER_ENABLE_HIP_EXPERT_HELPER
    throw std::invalid_argument(
        "expert helper requires a build with NINFER_ENABLE_HIP_EXPERT_HELPER=ON");
#endif
}

void validate_expert_helper_option(const std::optional<std::string>& pci,
                                   std::string_view model_id) {
    if (!pci) { return; }
    if (model_id != "qwen3.8-flash-next") {
        throw std::invalid_argument(
            "--expert-helper-pci applies only to qwen3.8-flash-next, not '" +
            std::string(model_id) + "'");
    }
    validate_expert_helper_build(pci);
}

void validate_expert_ram_capacity_option(const std::optional<std::uint64_t>& bytes,
                                         std::string_view model_id) {
    if (bytes && model_id != "mistral5-nano") {
        throw std::invalid_argument("--expert-ram-capacity applies only to mistral5-nano, not '" +
                                    std::string(model_id) + "'");
    }
}

void validate_identity_options(const EngineOptions& options, std::string_view model_id) {
    validate_expert_helper_option(options.expert_helper_pci, model_id);
    validate_expert_ram_capacity_option(options.expert_ram_capacity_bytes, model_id);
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
    (void)resolve_kv_idle_headroom(options.kv_idle_headroom, options.kv_idle_timeout,
                                   options.kv_ram_capacity_bytes, model_id);
}
} // namespace ninfer::targets
