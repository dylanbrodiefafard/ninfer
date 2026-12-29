#include "artifact_fixture.h"
#include "product/speculative_options.h"
#include "product/startup_options.h"
#include "targets/startup_options.h"

#include <ninfer/targets/mistral5_nano/package.h>
#include <ninfer/targets/qwen3_8_flash_next/package.h>
#include <ninfer/targets/qwen4_35b_a3b/package.h>

#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>

namespace {

// The package serves `most` concurrent requests and names --max-concurrency when it rejects none
// or one more.
template <class Package>
void check_concurrency_limit(ninfer::EngineOptions options, std::uint32_t most) {
    for (const std::uint32_t lanes : {1U, most}) {
        options.max_concurrency = lanes;
        Package::validate_options(options);
    }
    for (const std::uint32_t lanes : {0U, most + 1U}) {
        options.max_concurrency = lanes;
        bool rejected           = false;
        try {
            Package::validate_options(options);
        } catch (const std::invalid_argument& error) {
            rejected =
                std::string_view(error.what()).find("--max-concurrency") != std::string_view::npos;
        }
        if (!rejected) {
            throw std::runtime_error(std::string(Package::model_id) + " accepted " +
                                     std::to_string(lanes) + " lanes");
        }
    }
}

void check_concurrency_limits() {
    using namespace ninfer::targets;
    ninfer::EngineOptions qwen;
    qwen.ngram_table_path = "table.ngram";
    check_concurrency_limit<qwen3_8_flash_next::Package>(qwen, 12);
    check_concurrency_limit<qwen4_35b_a3b::Package>(qwen, 12);
    ninfer::EngineOptions nano;
    nano.kv_cache = ninfer::KvCacheStorage::Fp8;
    check_concurrency_limit<mistral5_nano::Package>(nano, 24);

    // A round holds 48 packed columns. Fixed and adaptive drafting of three tokens start at any
    // concurrency; a qualification width only where every request fits one round.
    nano.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
    nano.speculative.draft_tokens = 3;
    check_concurrency_limit<mistral5_nano::Package>(nano, 24);
    nano.speculative.adaptive_draft = true;
    check_concurrency_limit<mistral5_nano::Package>(nano, 24);
    nano.speculative.forced_draft_tokens = 1;
    check_concurrency_limit<mistral5_nano::Package>(nano, 24);
    nano.speculative.forced_draft_tokens = 2;
    check_concurrency_limit<mistral5_nano::Package>(nano, 16);
    nano.speculative.forced_draft_tokens = 3;
    check_concurrency_limit<mistral5_nano::Package>(nano, 12);
}

} // namespace

int main() {
    using namespace ninfer;
    using product::StartupSelection;
    using product::resolve_speculative_startup;
    using test::artifact_fixture::Json;
    using test::artifact_fixture::write_fixture;
    try {
        check_concurrency_limits();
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

        // The idle times and the expert floor: defaults per identity, defaults that follow an
        // explicit neighbour, and contradictions named by their option.
        {
            EngineOptions options;
            options.kv_ram_capacity_bytes = 1024;
            const auto rule               = [&](const char* model) {
                const auto r = targets::resolve_kv_idle_rule(options, model);
                return std::tuple(r.text_seconds, r.tool_seconds, r.below_floor_seconds,
                                  r.floor_tokens);
            };
            const auto refuses = [&](const char* model, const std::string& option) {
                try {
                    (void)rule(model);
                } catch (const std::invalid_argument& error) {
                    return std::string(error.what()).find(option) != std::string::npos;
                }
                return false;
            };
            if (rule("mistral5-nano") != std::tuple(30U, 30U, 15U, std::int64_t{0}) ||
                rule("qwen3.8-flash-next") != std::tuple(30U, 30U, 15U, std::int64_t{0}) ||
                rule("qwen3.8-27b") != std::tuple(0U, 0U, 0U, std::int64_t{0})) {
                throw std::runtime_error("idle times without a helper changed");
            }
            options.expert_helper_pci = {"abcd:ef:1f.7"};
            if (rule("mistral5-nano") != std::tuple(30U, 60U, 15U, std::int64_t{522240}) ||
                rule("qwen3.8-flash-next") != std::tuple(30U, 30U, 15U, std::int64_t{0})) {
                throw std::runtime_error("idle times with a helper are wrong");
            }
            options.kv_idle_timeout = 10;
            if (rule("mistral5-nano") != std::tuple(10U, 60U, 10U, std::int64_t{522240})) {
                throw std::runtime_error("the time below the floor did not follow a shorter one");
            }
            options.kv_idle_timeout = 90;
            if (rule("mistral5-nano") != std::tuple(90U, 90U, 15U, std::int64_t{522240})) {
                throw std::runtime_error("the time after a tool call fell below the text time");
            }
            options.kv_idle_timeout       = 20;
            options.kv_idle_floor_timeout = 25;
            if (!refuses("mistral5-nano", "--kv-idle-floor-timeout")) {
                throw std::runtime_error("a longer time below the floor was accepted");
            }
            options.kv_idle_floor_timeout = 0;
            if (!refuses("mistral5-nano", "--kv-idle-floor-timeout")) {
                throw std::runtime_error("a zero time below the floor was accepted");
            }
            options.kv_idle_floor_timeout.reset();
            options.kv_expert_floor = 0;
            if (rule("mistral5-nano") != std::tuple(20U, 60U, 15U, std::int64_t{0}) ||
                !refuses("qwen3.8-27b", "--kv-idle-timeout")) {
                throw std::runtime_error("an explicit floor of zero was not honored");
            }
            options.kv_idle_timeout = 0;
            if (!refuses("mistral5-nano", "--kv-expert-floor")) {
                throw std::runtime_error("a floor without idle expiry was accepted");
            }
            options.kv_idle_timeout.reset();
            options.kv_ram_capacity_bytes = 0;
            if (!refuses("mistral5-nano", "--kv-expert-floor") ||
                !refuses("qwen3.8-27b", "--kv-expert-floor")) {
                throw std::runtime_error("a floor without a RAM tier was accepted");
            }
        }

        // Each identity-owned option is admitted for its owners and rejected, by name, elsewhere.
        const auto admits = [](const EngineOptions& options, const char* model) {
            try {
                targets::validate_identity_options(options, model);
                return true;
            } catch (const std::invalid_argument&) { return false; }
        };
        for (const auto mode : {ExpertHelperDispatch::Serial, ExpertHelperDispatch::Paired}) {
            EngineOptions dispatch;
            dispatch.expert_helper_dispatch = mode;
            const auto rejects_dispatch     = [&](const char* model) {
                try {
                    targets::validate_identity_options(dispatch, model);
                } catch (const std::invalid_argument& error) {
                    return std::string_view(error.what()).find("--expert-helper-dispatch") !=
                           std::string_view::npos;
                }
                return false;
            };
            if (!rejects_dispatch("mistral5-nano") || !rejects_dispatch("qwen3.8-27b")) {
                throw std::runtime_error("explicit dispatch was accepted without helpers");
            }
            dispatch.expert_helper_pci = {"abcd:ef:1f.7"};
            if (!rejects_dispatch("mistral5-nano") || !rejects_dispatch("qwen3.8-flash-next")) {
                throw std::runtime_error("explicit dispatch was accepted with one helper");
            }
            dispatch.expert_helper_pci.push_back("abcd:ef:1e.7");
            if (!rejects_dispatch("qwen4-35b-a3b")) {
                throw std::runtime_error("explicit dispatch was accepted on a non-Nano identity");
            }
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
            if (!admits(dispatch, "mistral5-nano")) {
                throw std::runtime_error("explicit dispatch was rejected with two Nano helpers");
            }
#endif
        }
        for (const auto mode : {"serial", "concurrent:17"}) {
            EngineOptions returns;
            returns.expert_helper_return = parse_expert_helper_return(mode);
            const auto rejects_return    = [&](const char* model) {
                try {
                    targets::validate_identity_options(returns, model);
                } catch (const std::invalid_argument& error) {
                    return std::string_view(error.what()).find("--expert-helper-return") !=
                           std::string_view::npos;
                }
                return false;
            };
            if (!rejects_return("mistral5-nano")) {
                throw std::runtime_error("explicit helper return was accepted without helpers");
            }
            returns.expert_helper_pci = {"abcd:ef:1f.7"};
            if (!rejects_return("mistral5-nano") || !rejects_return("qwen3.8-flash-next")) {
                throw std::runtime_error("explicit helper return was accepted with one helper");
            }
            returns.expert_helper_pci.push_back("abcd:ef:1e.7");
            if (!rejects_return("qwen4-35b-a3b")) {
                throw std::runtime_error("explicit helper return was accepted outside Nano");
            }
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
            if (!admits(returns, "mistral5-nano")) {
                throw std::runtime_error(
                    "explicit helper return was rejected with two Nano helpers");
            }
#endif
            returns.expert_helper_return = ExpertHelperReturn{49};
            if (!rejects_return("mistral5-nano")) {
                throw std::runtime_error("invalid EngineOptions helper return width was accepted");
            }
        }
        EngineOptions prepare;
        prepare.routed_prepare = RoutedPrepare::Host;
        if (!admits(prepare, "mistral5-nano") || admits(prepare, "qwen3.8-27b")) {
            throw std::runtime_error("explicit host preparation is Nano-only");
        }
        prepare.routed_prepare = RoutedPrepare::Published;
        if (admits(prepare, "mistral5-nano")) {
            throw std::runtime_error("published preparation was accepted without a helper");
        }
        prepare.expert_helper_pci = {"abcd:ef:1f.7"};
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
        if (!admits(prepare, "mistral5-nano") || admits(prepare, "qwen3.8-flash-next")) {
            throw std::runtime_error("only Nano can check published preparation after placement");
        }
#endif
        EngineOptions ngram;
        ngram.ngram_table_path = "table.ngram";
        EngineOptions expert_ram;
        expert_ram.expert_ram_capacity_bytes = 1024;
        // The helper option itself is admitted only by a HIP-enabled build.
        EngineOptions counts;
        counts.expert_counts_path = "experts.counts";
        if (admits(counts, "mistral5-nano") || admits(counts, "qwen3.8-flash-next")) {
            throw std::runtime_error("expert counts were accepted without a Nano helper");
        }
        EngineOptions mirrors;
        mirrors.expert_mirror_any = true;
        if (admits(mirrors, "mistral5-nano") || admits(mirrors, "qwen3.8-flash-next")) {
            throw std::runtime_error("mirrors of any expert were accepted without a Nano helper");
        }
        EngineOptions rescored;
        rescored.output_head = OutputHead::Mxfp8Rescore;
        if (admits(rescored, "mistral5-nano")) {
            throw std::runtime_error("the MXFP8 output head was accepted without a drafter");
        }
        rescored.speculative.backend = SpeculativeBackend::Mtp;
        if (!admits(rescored, "mistral5-nano") || admits(rescored, "qwen3.8-flash-next")) {
            throw std::runtime_error("the MXFP8 output head is not Nano's own option");
        }
        EngineOptions history;
        history.expert_counts_history_path = "experts.jsonl";
        if (admits(history, "mistral5-nano")) {
            throw std::runtime_error("an expert counts history was accepted without a Nano helper");
        }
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
            resolve_kv_idle_headroom({}, {}, 1024, "mistral5-nano") != 200000 ||
            resolve_kv_idle_headroom({}, {}, 1024, "mistral5-nano", true) != 0 ||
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
        const std::array<std::string, 1> helper{"abcd:ef:1f.7"};
        for (const auto selection :
             {StartupSelection::ArtifactDefault, StartupSelection::Explicit}) {
            bool wrong_target = false;
            try {
                (void)resolve_speculative_startup(base.path, selection, {}, helper);
            } catch (const std::invalid_argument& error) {
                wrong_target =
                    std::string(error.what())
                        .find("--expert-helper-pci applies only to qwen3.8-flash-next and "
                              "mistral5-nano") != std::string::npos;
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
                                                  std::array{std::string(pci)});
            } catch (const std::invalid_argument& error) {
                malformed =
                    std::string(error.what()).find("--expert-helper-pci") != std::string::npos;
            }
            if (!malformed) { throw std::runtime_error("helper preflight accepted malformed PCI"); }
        }
        const auto reject_helpers = [](const auto& artifact, std::span<const std::string> addresses,
                                       std::string_view diagnostic) {
            try {
                (void)resolve_speculative_startup(artifact, StartupSelection::Explicit, {},
                                                  addresses);
            } catch (const std::invalid_argument& error) {
                if (std::string_view(error.what()).find(diagnostic) != std::string_view::npos) {
                    return;
                }
                throw;
            }
            throw std::runtime_error("helper preflight accepted an invalid helper list");
        };
        const std::array<std::string, 2> two{"abcd:ef:1f.7", "abcd:ef:1e.7"};
        const std::array<std::string, 2> duplicate{"abcd:ef:1f.7", "ABCD:EF:1F.7"};
        const std::array<std::string, 3> three{two[0], two[1], "abcd:ef:1d.7"};
        reject_helpers(flash_next.path, two, "only one address");
        reject_helpers(nano.path, duplicate, "repeats address");
        reject_helpers(nano.path, three, "at most two");
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
        (void)resolve_speculative_startup(nano.path, StartupSelection::Explicit, {}, two);
#else
        reject_helpers(nano.path, two, "requires a build with NINFER_ENABLE_HIP_EXPERT_HELPER=ON");
#endif
        std::cout << "ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
