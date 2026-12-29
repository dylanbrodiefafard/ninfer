#include "product/startup_options.h"

#include "artifact/reader.h"
#include "targets/startup_options.h"

namespace ninfer::product {

SpeculativeOptions resolve_speculative_startup(const std::filesystem::path& artifact_path,
                                               StartupSelection selection,
                                               const SpeculativeOptions& requested,
                                               std::span<const std::string> expert_helper_pci) {
    if (selection == StartupSelection::Explicit && expert_helper_pci.empty()) { return requested; }
    const artifact::Reader reader(artifact_path);
    targets::validate_expert_helper_option(expert_helper_pci, reader.identity().model_id);
    if (selection == StartupSelection::Explicit) { return requested; }
    // Mistral 5 Nano drafts with its own MTP head, adaptive over K0-3.
    if (reader.identity().model_id == "mistral5-nano" &&
        reader.identity().weights_id == "mxfp4-mxfp8") {
        if (reader.find("mtp/input/projection") == nullptr) { return requested; }
        SpeculativeOptions resolved;
        resolved.backend        = SpeculativeBackend::Mtp;
        resolved.draft_tokens   = targets::kMistral5NanoDraftCeiling;
        resolved.adaptive_draft = true;
        return resolved;
    }
    if (reader.find("dflash/feature_projection") == nullptr) { return requested; }
    if (reader.identity().model_id == "qwen3.8-flash-next" &&
        reader.identity().weights_id == "f3-fp8-nvfp4") {
        SpeculativeOptions resolved;
        resolved.backend      = SpeculativeBackend::DFlash;
        resolved.draft_tokens = !expert_helper_pci.empty() ? targets::kFlashNextHelperDraftCeiling
                                                           : targets::kFlashNextPrimaryDraftCeiling;
        resolved.adaptive_draft = true;
        return resolved;
    }
    if (reader.identity().model_id == "qwen4-35b-a3b" &&
        reader.identity().weights_id == "nvfp4-fp8") {
        SpeculativeOptions resolved;
        resolved.backend        = SpeculativeBackend::DFlash;
        resolved.draft_tokens   = targets::kQwen4DraftCeiling;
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

KvCacheStorage resolve_kv_cache_startup(const std::filesystem::path& artifact_path,
                                        StartupSelection selection, KvCacheStorage requested) {
    if (selection == StartupSelection::Explicit) { return requested; }
    const artifact::Reader reader(artifact_path);
    return reader.identity().model_id == "mistral5-nano" ? KvCacheStorage::Fp8
                                                         : KvCacheStorage::Nvfp4;
}

std::uint32_t resolve_prefill_chunk_startup(const std::filesystem::path& artifact_path,
                                            StartupSelection selection, std::uint32_t requested) {
    if (selection == StartupSelection::Explicit) { return requested; }
    const artifact::Reader reader(artifact_path);
    return reader.identity().model_id == "mistral5-nano" ? targets::kMistral5NanoPrefillChunk
                                                         : std::uint32_t{4096};
}

std::filesystem::path
resolve_kv_idle_log_startup(const std::filesystem::path& artifact_path,
                            const std::optional<std::filesystem::path>& requested,
                            const std::filesystem::path& request_log) {
    if (requested) { return *requested; }
    if (request_log.empty()) { return {}; }
    const artifact::Reader reader(artifact_path);
    if (reader.identity().model_id != "mistral5-nano") { return {}; }
    std::filesystem::path path = request_log;
    return path.replace_extension(".kv-idle.jsonl");
}

} // namespace ninfer::product
