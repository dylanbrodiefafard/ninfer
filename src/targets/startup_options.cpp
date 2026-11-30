#include "targets/startup_options.h"

#include "core/expert_helper_pci.h"

namespace ninfer::targets {
std::uint32_t resolve_kv_idle_timeout(std::optional<std::uint32_t> requested, std::size_t ram_bytes,
                                      std::string_view model_id) {
    const bool flash_next = model_id == "qwen3.8-flash-next";
    if (requested.value_or(0) != 0) {
        if (!flash_next) {
            throw std::invalid_argument(
                "--kv-idle-timeout applies only to qwen3.8-flash-next, not '" +
                std::string(model_id) + "'");
        }
        if (ram_bytes == 0) {
            throw std::invalid_argument("--kv-idle-timeout requires --kv-ram-capacity");
        }
    }
    return requested.value_or(flash_next && ram_bytes != 0 ? 30U : 0U);
}

std::int64_t resolve_kv_idle_headroom(std::optional<std::uint32_t> headroom,
                                      std::optional<std::uint32_t> timeout, std::size_t ram_bytes,
                                      std::string_view model_id) {
    const bool enabled = resolve_kv_idle_timeout(timeout, ram_bytes, model_id) != 0;
    if (headroom && model_id != "qwen3.8-flash-next") {
        throw std::invalid_argument("--kv-idle-headroom applies only to qwen3.8-flash-next, not '" +
                                    std::string(model_id) + "'");
    }
    if (headroom && !enabled) {
        throw std::invalid_argument("--kv-idle-headroom requires an enabled --kv-idle-timeout");
    }
    return headroom.value_or(kDefaultKvIdleHeadroomTokens);
}

void validate_expert_helper_build(std::span<const std::string> pcis,
                                  std::optional<ExpertHelperRoles> roles) {
    if (pcis.size() > kMaxExpertHelpers) {
        throw std::invalid_argument("--expert-helper-pci is accepted at most twice");
    }
    for (std::size_t i = 0; i < pcis.size(); ++i) {
        if (normalize_helper_pci(pcis[i]) != pcis[i]) {
            throw std::invalid_argument("--expert-helper-pci " + pcis[i] + " is not normalized");
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (pcis[j] == pcis[i]) {
                throw std::invalid_argument("--expert-helper-pci " + pcis[i] + " is given twice");
            }
        }
    }
    if (roles && pcis.size() != kMaxExpertHelpers) {
        throw std::invalid_argument(
            "--expert-helper-roles needs two --expert-helper-pci addresses");
    }
    if (pcis.empty()) { return; }
#ifndef NINFER_ENABLE_HIP_EXPERT_HELPER
    throw std::invalid_argument(
        "expert helper requires a build with NINFER_ENABLE_HIP_EXPERT_HELPER=ON");
#endif
}

std::optional<ExpertHelperRoleAssignment>
validate_expert_helper_option(std::span<const std::string> pcis,
                              std::optional<ExpertHelperRoles> roles, std::string_view model_id) {
    if (pcis.empty() && !roles) { return std::nullopt; }
    if (model_id == "deepseek-v4.1-flash") {
        if (roles || pcis.size() > 1) {
            throw std::invalid_argument("deepseek-v4.1-flash takes one --expert-helper-pci "
                                        "address and no --expert-helper-roles");
        }
    } else if (model_id != "qwen3.8-flash-next") {
        throw std::invalid_argument("--expert-helper-pci and --expert-helper-roles apply only to "
                                    "qwen3.8-flash-next and deepseek-v4.1-flash, not '" +
                                    std::string(model_id) + "'");
    }
    validate_expert_helper_build(pcis, roles);
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (pcis.size() == kMaxExpertHelpers) {
        return resolve_expert_helper_roles("/sys", pcis, roles.value_or(ExpertHelperRoles::Auto));
    }
#endif
    return std::nullopt;
}
} // namespace ninfer::targets
