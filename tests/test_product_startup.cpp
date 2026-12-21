#include "artifact_fixture.h"
#include "product/speculative_options.h"
#include "product/startup_options.h"
#include "targets/startup_options.h"

#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>

int main() {
    using namespace ninfer;
    using product::StartupSelection;
    using product::resolve_speculative_startup;
    using test::artifact_fixture::Json;
    using test::artifact_fixture::write_fixture;
    try {
        using targets::resolve_kv_idle_timeout;
        if (resolve_kv_idle_timeout({}, 1024, "qwen3.8-flash-next") != 30 ||
            resolve_kv_idle_timeout({}, 0, "qwen3.8-flash-next") != 0 ||
            resolve_kv_idle_timeout({}, 1024, "qwen3.8-27b") != 0 ||
            resolve_kv_idle_timeout(0, 0, "qwen3.8-27b") != 0 ||
            resolve_kv_idle_timeout(5, 1024, "qwen3.8-flash-next") != 5) {
            throw std::runtime_error("idle timeout defaults or explicit override are incorrect");
        }
        for (const auto model : {"qwen3.8-27b", "qwen3.8-flash-next"}) {
            bool rejected = false;
            try {
                (void)resolve_kv_idle_timeout(5, 0, model);
            } catch (const std::invalid_argument& error) {
                rejected = std::string(error.what()).find("--kv-idle-timeout") != std::string::npos;
            }
            if (!rejected) {
                throw std::runtime_error("idle timeout accepted unsupported startup");
            }
        }
        bool wrong_identity = false;
        try {
            (void)resolve_kv_idle_timeout(5, 1024, "qwen3.8-27b");
        } catch (const std::invalid_argument&) { wrong_identity = true; }
        if (!wrong_identity) { throw std::runtime_error("27B accepted RAM-on idle timeout"); }

        // Each identity-owned option is admitted for its owners and rejected, by name, elsewhere.
        const auto admits = [](const EngineOptions& options, const char* model) {
            try {
                targets::validate_identity_options(options, model);
                return true;
            } catch (const std::invalid_argument&) { return false; }
        };
        EngineOptions ngram;
        ngram.ngram_table_path = "table.ngram";
        EngineOptions expert_ram;
        expert_ram.expert_ram_capacity_bytes = 1024;
        EngineOptions residency;
        residency.expert_residency.mode = ExpertResidency::Adaptive;
        if (!admits(ngram, "qwen3.8-flash-next") || !admits(ngram, "qwen4-35b-a3b") ||
            admits(ngram, "mistral5-nano") || admits(ngram, "qwen3.8-27b") ||
            !admits(expert_ram, "mistral5-nano") || admits(expert_ram, "qwen4-35b-a3b") ||
            !admits(residency, "qwen3.8-flash-next") || admits(residency, "qwen4-35b-a3b") ||
            !admits(EngineOptions{}, "qwen3.8-27b")) {
            throw std::runtime_error("identity-owned options reached the wrong identities");
        }
        // Speculation logging belongs to the Qwen4 family and to Nano only while it drafts with
        // MTP. Qualification widths belong to the chain controller's targets (35B and Nano MTP),
        // not Flash-Next, and need adaptive drafting.
        EngineOptions logging;
        logging.speculation_log_path     = "spec.jsonl";
        EngineOptions nano_logging       = logging;
        nano_logging.speculative.backend = SpeculativeBackend::Mtp;
        EngineOptions forced;
        forced.speculative.adaptive_draft      = true;
        forced.speculative.forced_draft_tokens = 0;
        EngineOptions nano_forced              = forced;
        nano_forced.speculative.backend        = SpeculativeBackend::Mtp;
        EngineOptions unadaptive               = forced;
        unadaptive.speculative.adaptive_draft  = false;
        if (!admits(logging, "qwen4-35b-a3b") || !admits(logging, "qwen3.8-flash-next") ||
            admits(logging, "mistral5-nano") || !admits(nano_logging, "mistral5-nano") ||
            admits(logging, "qwen3.8-27b") || !admits(forced, "qwen4-35b-a3b") ||
            admits(forced, "qwen3.8-flash-next") || admits(forced, "mistral5-nano") ||
            !admits(nano_forced, "mistral5-nano") || admits(forced, "qwen3.8-27b") ||
            admits(unadaptive, "qwen4-35b-a3b")) {
            throw std::runtime_error("speculation logging or a forced width reached the wrong "
                                     "identities");
        }
        // A qualification width needs explicit speculation with adaptive selection: without a
        // backend (automatic startup) or without --adaptive-draft the option shape is rejected
        // before startup could drop it.
        for (const bool with_backend : {false, true}) {
            SpeculativeOptions shape;
            shape.forced_draft_tokens = 0;
            if (with_backend) { shape.backend = SpeculativeBackend::Mtp; }
            bool rejected = false;
            try {
                product::validate_speculative_cli_options(shape);
            } catch (const std::invalid_argument& error) {
                rejected =
                    std::string(error.what()).find("--qualify-draft-tokens") != std::string::npos;
            }
            if (!rejected) {
                throw std::runtime_error("a qualification width passed without explicit adaptive "
                                         "speculation");
            }
        }

        using targets::resolve_kv_idle_headroom;
        if (resolve_kv_idle_headroom({}, {}, 1024, "qwen3.8-flash-next") != 200000 ||
            resolve_kv_idle_headroom({}, {}, 0, "qwen3.8-27b") != 200000 ||
            resolve_kv_idle_headroom(0, {}, 1024, "qwen3.8-flash-next") != 0 ||
            resolve_kv_idle_headroom(5, 7, 1024, "qwen3.8-flash-next") != 5) {
            throw std::runtime_error("idle headroom default or explicit value is incorrect");
        }
        for (const auto& startup :
             {std::tuple<const char*, std::optional<std::uint32_t>, std::size_t>{
                  "qwen3.8-flash-next", std::nullopt, 0}, // RAM off: no timeout
              {"qwen3.8-flash-next", 0U, 1024},           // timeout disabled
              {"qwen3.8-27b", std::nullopt, 0}}) {
            bool rejected = false;
            try {
                (void)resolve_kv_idle_headroom(5, std::get<1>(startup), std::get<2>(startup),
                                               std::get<0>(startup));
            } catch (const std::invalid_argument& error) {
                rejected =
                    std::string(error.what()).find("--kv-idle-headroom") != std::string::npos;
            }
            if (!rejected) {
                throw std::runtime_error("idle headroom accepted unsupported startup");
            }
        }

        Json directory  = {{"identity", {{"model_id", "qwen3.8-27b"}, {"weights_id", "nvfp4"}}},
                           {"objects", Json::array({{{"name", "tokenizer"},
                                                     {"kind", "resource"},
                                                     {"encoding", "raw-bytes-v1"},
                                                     {"offset", 0},
                                                     {"bytes", 1}}})}};
        const auto base = write_fixture(directory, "startup_base");
        if (resolve_speculative_startup(base.path, StartupSelection::ArtifactDefault, {}).backend !=
            SpeculativeBackend::None) {
            throw std::runtime_error("base artifact enabled unrequested speculation");
        }
        directory["objects"].push_back({{"name", "dflash/feature_projection"},
                                        {"kind", "tensor"},
                                        {"shape", {1}},
                                        {"format", "BF16"},
                                        {"layout", "contiguous-le-v1"},
                                        {"offset", 256},
                                        {"bytes", 2}});
        const auto combined = write_fixture(directory, "startup_combined");
        const auto automatic =
            resolve_speculative_startup(combined.path, StartupSelection::ArtifactDefault, {});
        if (automatic.backend != SpeculativeBackend::DFlash || automatic.draft_tokens != 7 ||
            automatic.proposal_head != ProposalHead::Optimized || !automatic.adaptive_draft) {
            throw std::runtime_error("DFlash artifact did not select production startup defaults");
        }
        if (resolve_speculative_startup(combined.path, StartupSelection::Explicit, {}).backend !=
            SpeculativeBackend::None) {
            throw std::runtime_error("explicit none was overridden by the artifact");
        }
        SpeculativeOptions explicit_settings;
        explicit_settings.backend      = SpeculativeBackend::DFlash;
        explicit_settings.draft_tokens = 3;
        const auto explicit_dflash     = resolve_speculative_startup(
            combined.path, StartupSelection::Explicit, explicit_settings);
        if (explicit_dflash.backend != SpeculativeBackend::DFlash ||
            explicit_dflash.draft_tokens != 3 || explicit_dflash.adaptive_draft ||
            explicit_dflash.proposal_head != ProposalHead::Full) {
            throw std::runtime_error("explicit DFlash settings were overridden by the artifact");
        }
        directory["identity"] = {{"model_id", "qwen3.8-flash-next"},
                                 {"weights_id", "f3-fp8-nvfp4"}};
        const auto flash_next = write_fixture(directory, "startup_flash_next_dflash");
        const auto native =
            resolve_speculative_startup(flash_next.path, StartupSelection::ArtifactDefault, {});
        if (native.backend != SpeculativeBackend::DFlash || native.draft_tokens != 3 ||
            native.proposal_head != ProposalHead::Full || !native.adaptive_draft) {
            throw std::runtime_error("Flash-Next companion did not select adaptive K3 defaults");
        }
        if (resolve_speculative_startup(flash_next.path, StartupSelection::Explicit, {}).backend !=
            SpeculativeBackend::None) {
            throw std::runtime_error("explicit none was overridden for Flash-Next");
        }
        directory["identity"] = {{"model_id", "qwen4-35b-a3b"}, {"weights_id", "nvfp4-fp8"}};
        const auto qwen4      = write_fixture(directory, "startup_qwen4_dflash");
        const auto qwen4_default =
            resolve_speculative_startup(qwen4.path, StartupSelection::ArtifactDefault, {});
        if (qwen4_default.backend != SpeculativeBackend::DFlash ||
            qwen4_default.draft_tokens != 7 || qwen4_default.proposal_head != ProposalHead::Full ||
            !qwen4_default.adaptive_draft) {
            throw std::runtime_error("Qwen4 companion did not select adaptive K7 defaults");
        }
        directory["identity"] = {{"model_id", "qwen3.8-flash-next"},
                                 {"weights_id", "f3-fp8-nvfp4"}};
        directory["objects"].erase(1);
        const auto flash_next_base = write_fixture(directory, "startup_flash_next_base");
        if (resolve_speculative_startup(flash_next_base.path, StartupSelection::ArtifactDefault, {})
                .backend != SpeculativeBackend::None) {
            throw std::runtime_error("base Flash-Next artifact enabled speculation");
        }
        using product::resolve_kv_cache_startup;
        if (resolve_kv_cache_startup(flash_next_base.path, StartupSelection::ArtifactDefault,
                                     KvCacheStorage::Nvfp4) != KvCacheStorage::Nvfp4) {
            throw std::runtime_error("a Qwen artifact did not default to NVFP4 KV");
        }
        directory["identity"] = {{"model_id", "mistral5-nano"}, {"weights_id", "mxfp4-mxfp8"}};
        const auto nano       = write_fixture(directory, "startup_mistral5_nano");
        if (resolve_kv_cache_startup(nano.path, StartupSelection::ArtifactDefault,
                                     KvCacheStorage::Nvfp4) != KvCacheStorage::Fp8 ||
            resolve_kv_cache_startup(nano.path, StartupSelection::Explicit,
                                     KvCacheStorage::BFloat16) != KvCacheStorage::BFloat16) {
            throw std::runtime_error("mistral5-nano KV default or explicit override is incorrect");
        }
        using product::resolve_prefill_chunk_startup;
        if (resolve_prefill_chunk_startup(nano.path, StartupSelection::ArtifactDefault, 4096) !=
                16384 ||
            resolve_prefill_chunk_startup(nano.path, StartupSelection::Explicit, 4096) != 4096 ||
            resolve_prefill_chunk_startup(flash_next_base.path, StartupSelection::ArtifactDefault,
                                          4096) != 4096) {
            throw std::runtime_error(
                "the --prefill-chunk default or explicit override is incorrect");
        }
        if (resolve_kv_idle_timeout({}, 1024, "mistral5-nano") != 30) {
            throw std::runtime_error("mistral5-nano did not take the RAM-on idle timeout default");
        }
        if (resolve_speculative_startup(nano.path, StartupSelection::ArtifactDefault, {}).backend !=
            SpeculativeBackend::None) {
            throw std::runtime_error("a mistral5-nano artifact without its MTP head drafts");
        }
        directory["objects"].push_back({{"name", "mtp/input/projection"},
                                        {"kind", "tensor"},
                                        {"shape", {1}},
                                        {"format", "BF16"},
                                        {"layout", "contiguous-le-v1"},
                                        {"offset", 256},
                                        {"bytes", 2}});
        const auto nano_mtp = write_fixture(directory, "startup_mistral5_nano_mtp");
        const auto drafter =
            resolve_speculative_startup(nano_mtp.path, StartupSelection::ArtifactDefault, {});
        if (drafter.backend != SpeculativeBackend::Mtp || drafter.draft_tokens != 3 ||
            !drafter.adaptive_draft ||
            resolve_speculative_startup(nano_mtp.path, StartupSelection::Explicit, {}).backend !=
                SpeculativeBackend::None) {
            throw std::runtime_error("mistral5-nano did not default to its adaptive MTP drafter");
        }
        const std::optional<std::string> helper = "0000:13:00.0";
        for (const auto selection :
             {StartupSelection::ArtifactDefault, StartupSelection::Explicit}) {
            bool wrong_target = false;
            try {
                (void)resolve_speculative_startup(base.path, selection, {}, helper);
            } catch (const std::invalid_argument& error) {
                wrong_target =
                    std::string(error.what())
                        .find("--expert-helper-pci applies only to qwen3.8-flash-next") !=
                    std::string::npos;
            }
            if (!wrong_target) { throw std::runtime_error("27B accepted an expert helper"); }
            bool build_rejected = false;
            try {
                const auto resolved =
                    resolve_speculative_startup(flash_next.path, selection, {}, helper);
                if ((selection == StartupSelection::Explicit &&
                     resolved.backend != SpeculativeBackend::None) ||
                    (selection == StartupSelection::ArtifactDefault &&
                     (resolved.backend != SpeculativeBackend::DFlash ||
                      resolved.draft_tokens != 7 || !resolved.adaptive_draft))) {
                    // The helper's per-batch table reaches K5, so its startup ceiling does too.
                    throw std::runtime_error("helper preflight changed speculation selection");
                }
            } catch (const std::invalid_argument& error) {
                build_rejected =
                    std::string(error.what())
                        .find("requires a build with NINFER_ENABLE_HIP_EXPERT_HELPER=ON") !=
                    std::string::npos;
                if (!build_rejected) { throw; }
            }
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
            if (build_rejected) {
                throw std::runtime_error("enabled build rejected helper preflight");
            }
#else
            if (!build_rejected) {
                throw std::runtime_error("OFF build accepted an expert helper");
            }
#endif
        }
        for (const char* pci : {"", "13:00.0", "0000:13:00.8"}) {
            bool malformed = false;
            try {
                (void)resolve_speculative_startup(flash_next.path, StartupSelection::Explicit, {},
                                                  std::string(pci));
            } catch (const std::invalid_argument& error) {
                malformed =
                    std::string(error.what()).find("--expert-helper-pci") != std::string::npos;
            }
            if (!malformed) { throw std::runtime_error("helper preflight accepted malformed PCI"); }
        }
        std::cout << "ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
