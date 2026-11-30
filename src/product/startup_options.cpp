#include "product/startup_options.h"

#include "artifact/reader.h"
#include "targets/startup_options.h"

namespace ninfer::product {

SpeculativeOptions
resolve_speculative_startup(const std::filesystem::path& artifact_path,
                            SpeculativeSelection selection, const SpeculativeOptions& requested,
                            std::span<const std::string> expert_helper_pcis,
                            std::optional<ExpertHelperRoles> expert_helper_roles) {
    if (selection == SpeculativeSelection::Explicit && expert_helper_pcis.empty() &&
        !expert_helper_roles) {
        return requested;
    }
    const artifact::Reader reader(artifact_path);
    static_cast<void>(targets::validate_expert_helper_option(
        expert_helper_pcis, expert_helper_roles, reader.identity().model_id));
    if (selection == SpeculativeSelection::Explicit) { return requested; }
    if (reader.identity().model_id == "deepseek-v4.1-flash" &&
        reader.find("dspark/main_proj") != nullptr) {
        SpeculativeOptions resolved;
        resolved.backend        = SpeculativeBackend::DSpark;
        resolved.draft_tokens   = targets::kDeepseekDsparkDraftCeiling;
        resolved.adaptive_draft = true;
        return resolved;
    }
    if (reader.find("dflash/feature_projection") == nullptr) { return requested; }
    if (reader.identity().model_id == "qwen3.8-flash-next" &&
        reader.identity().weights_id == "f3-fp8-nvfp4") {
        SpeculativeOptions resolved;
        resolved.backend      = SpeculativeBackend::DFlash;
        resolved.draft_tokens = expert_helper_pcis.empty() ? targets::kFlashNextPrimaryDraftCeiling
                                                           : targets::kFlashNextHelperDraftCeiling;
        resolved.adaptive_draft = true;
        return resolved;
    }
    if (reader.identity().model_id != "qwen3.8-27b" || reader.identity().weights_id != "nvfp4") {
        return requested;
    }
    SpeculativeOptions resolved;
    resolved.backend        = SpeculativeBackend::DFlash;
    resolved.draft_tokens   = 7;
    resolved.proposal_head  = ProposalHead::Optimized;
    resolved.adaptive_draft = true;
    return resolved;
}

} // namespace ninfer::product
