#include "artifact_fixture.h"
#include "ninfer/engine.h"
#include "product/startup_options.h"
#include "targets/deepseek_v4_1_flash/impl/config.h"
#include "targets/startup_options.h"

#include <ninfer/targets/deepseek_v4_1_flash/package.h>
#include <ninfer/targets/qwen3_8_flash_next/package.h>

#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace {

void check_deepseek_capacity() {
    using namespace ninfer;
    using targets::deepseek_v4_1_flash::kv_capacity_pages;
    using DeepSeek     = targets::deepseek_v4_1_flash::Package;
    const auto rejects = [](const EngineOptions& options, std::string_view reason) {
        try {
            DeepSeek::validate_options(options);
        } catch (const std::invalid_argument& error) {
            if (std::string_view(error.what()).find(reason) != std::string_view::npos) { return; }
            throw;
        }
        throw std::runtime_error("DeepSeek accepted options beyond " + std::string(reason));
    };

    EngineOptions options;
    options.ngram_table_path         = "engram.ninfer";
    options.max_concurrency          = 3;
    options.max_context              = 1000000;
    options.kv_capacity              = KvCapacityPolicy::automatic();
    options.speculative.backend      = SpeculativeBackend::DSpark;
    options.speculative.draft_tokens = 5;
    DeepSeek::validate_options(options); // Three 15,625-page contexts exactly fill the pool.
    if (kv_capacity_pages(options) != 46875) {
        throw std::runtime_error("DeepSeek auto did not reach the 3M ceiling");
    }
    ++options.max_context;
    rejects(options, "--kv-capacity auto");

    options.max_concurrency = 16;
    options.max_context     = 187455;
    DeepSeek::validate_options(options);
    if (kv_capacity_pages(options) != 46864) {
        throw std::runtime_error("DeepSeek auto did not fund a partial last page per lane");
    }
    ++options.max_context;
    DeepSeek::validate_options(options);
    ++options.max_context;
    // A single extra token per lane needs 16 more pages, but only 11 remain.
    rejects(options, "--kv-capacity auto");
    options.max_context = 187500;
    rejects(options, "--kv-capacity auto");
    options.max_context = 1048576;
    options.kv_capacity = KvCapacityPolicy::explicit_capacity(3000000);
    DeepSeek::validate_options(options);
    options.kv_capacity = KvCapacityPolicy::explicit_capacity(3000001);
    rejects(options, "--kv-capacity must be at most");
    options.max_concurrency = 17;
    rejects(options, "--max-concurrency");

    // The RAM tier is opt-in up to 16 GiB with system-prompt entries; idle eviction stays off.
    options.max_concurrency       = 4;
    options.kv_capacity           = KvCapacityPolicy::explicit_capacity(3000000);
    options.kv_ram_capacity_bytes = std::size_t{16} << 30;
    DeepSeek::validate_options(options);
    ++options.kv_ram_capacity_bytes;
    rejects(options, "--kv-ram-capacity must be at most");
    options.kv_ram_capacity_bytes = std::size_t{8} << 30;
    options.kv_ram_system_prompts = 16;
    DeepSeek::validate_options(options);
    options.kv_idle_timeout = 30;
    rejects(options, "--kv-idle-timeout");
    options.kv_idle_timeout.reset();

    // The default nvfp4 KV format selects nothing; another format is rejected.
    options.kv_cache = KvCacheStorage::BFloat16;
    rejects(options, "--kv-dtype");
    options.kv_cache = KvCacheStorage::Nvfp4;

    // A prefill step is a multiple of the chunk, at most the default 16384.
    for (const std::uint32_t step : {4096U, 12288U, 16384U}) {
        options.prefill_step = step;
        DeepSeek::validate_options(options);
    }
    for (const std::uint32_t step : {0U, 2048U, 6144U, 20480U}) {
        options.prefill_step = step;
        rejects(options, "--prefill-step must be");
    }
    // The default also serves a chunk that does not divide it.
    options.prefill_step  = 16384;
    options.prefill_chunk = 3072;
    DeepSeek::validate_options(options);
    options.prefill_chunk = 4096;
    options.prefill_step.reset();

    // Bounded replay accepts host retention and either no helper or the ordered pair.
    options.prefill_mode  = PrefillMode::DecoderReplay;
    options.prefill_chunk = 127;
    rejects(options, "--prefill-mode replay needs --prefill-chunk");
    options.prefill_chunk = 128;
    DeepSeek::validate_options(options);
    options.expert_pair_split = ExpertPairSplit::LayerBalanced;
    rejects(options, "--expert-pair-split needs two static helpers");
    options.expert_pair_split.reset();
    options.expert_helper_margin_mib = 128;
    rejects(options, "--expert-helper-margin needs two static helpers");
    options.expert_helper_margin_mib.reset();
    options.expert_primary_pins = "none";
    rejects(options, "--expert-primary-pins needs two static helpers");
    options.expert_primary_pins = "auto";
    DeepSeek::validate_options(options);
    options.expert_primary_pins.clear();
    options.expert_helper_pcis = {"0000:13:00.0"};
    rejects(options, "--prefill-mode replay with one --expert-helper-pci");
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    options.prefill_mode = PrefillMode::Full;
    DeepSeek::validate_options(options); // Pair admission uses the synthetic sysfs role fixture.
#else
    options.expert_helper_pcis.emplace_back("0000:16:00.0");
    rejects(options, "requires a build with NINFER_ENABLE_HIP_EXPERT_HELPER=ON");
#endif
    options.expert_helper_pcis.clear();
    options.prefill_mode.reset();

    // Telemetry: the speculation log needs DSpark, the route profile does not.
    options.speculation_log_path      = "speculation.jsonl";
    options.expert_route_profile_path = "routes.json";
    DeepSeek::validate_options(options);
    options.speculative = {};
    rejects(options, "--speculation-log without --spec dspark");
}

void check_flash_next_concurrency() {
    using FlashNext = ninfer::targets::qwen3_8_flash_next::Package;
    ninfer::EngineOptions options;
    options.ngram_table_path = "ngram.bin";
    options.max_concurrency  = 12;
    FlashNext::validate_options(options);
    ++options.max_concurrency;
    try {
        FlashNext::validate_options(options);
    } catch (const std::invalid_argument& error) {
        if (std::string_view(error.what()).find("max_concurrency") != std::string_view::npos) {
            return;
        }
        throw;
    }
    throw std::runtime_error("Flash-Next accepted a thirteenth lane");
}

} // namespace

int main() {
    using namespace ninfer;
    using product::SpeculativeSelection;
    using product::resolve_speculative_startup;
    using test::artifact_fixture::Json;
    using test::artifact_fixture::write_fixture;
    try {
        check_deepseek_capacity();
        check_flash_next_concurrency();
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
        if (resolve_speculative_startup(base.path, SpeculativeSelection::ArtifactDefault, {})
                .backend != SpeculativeBackend::None) {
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
            resolve_speculative_startup(combined.path, SpeculativeSelection::ArtifactDefault, {});
        if (automatic.backend != SpeculativeBackend::DFlash || automatic.draft_tokens != 7 ||
            automatic.proposal_head != ProposalHead::Optimized || !automatic.adaptive_draft) {
            throw std::runtime_error("DFlash artifact did not select production startup defaults");
        }
        if (resolve_speculative_startup(combined.path, SpeculativeSelection::Explicit, {})
                .backend != SpeculativeBackend::None) {
            throw std::runtime_error("explicit none was overridden by the artifact");
        }
        SpeculativeOptions explicit_settings;
        explicit_settings.backend      = SpeculativeBackend::DFlash;
        explicit_settings.draft_tokens = 3;
        const auto explicit_dflash     = resolve_speculative_startup(
            combined.path, SpeculativeSelection::Explicit, explicit_settings);
        if (explicit_dflash.backend != SpeculativeBackend::DFlash ||
            explicit_dflash.draft_tokens != 3 || explicit_dflash.adaptive_draft ||
            explicit_dflash.proposal_head != ProposalHead::Full) {
            throw std::runtime_error("explicit DFlash settings were overridden by the artifact");
        }
        directory["identity"] = {{"model_id", "qwen3.8-flash-next"},
                                 {"weights_id", "f3-fp8-nvfp4"}};
        const auto flash_next = write_fixture(directory, "startup_flash_next_dflash");
        const auto native =
            resolve_speculative_startup(flash_next.path, SpeculativeSelection::ArtifactDefault, {});
        if (native.backend != SpeculativeBackend::DFlash || native.draft_tokens != 3 ||
            native.proposal_head != ProposalHead::Full || !native.adaptive_draft) {
            throw std::runtime_error("Flash-Next companion did not select adaptive K3 defaults");
        }
        if (resolve_speculative_startup(flash_next.path, SpeculativeSelection::Explicit, {})
                .backend != SpeculativeBackend::None) {
            throw std::runtime_error("explicit none was overridden for Flash-Next");
        }
        directory["objects"].erase(1);
        const auto flash_next_base = write_fixture(directory, "startup_flash_next_base");
        if (resolve_speculative_startup(flash_next_base.path, SpeculativeSelection::ArtifactDefault,
                                        {})
                .backend != SpeculativeBackend::None) {
            throw std::runtime_error("base Flash-Next artifact enabled speculation");
        }
        const std::vector<std::string> helper{"0000:13:00.0"};
        for (const auto selection :
             {SpeculativeSelection::ArtifactDefault, SpeculativeSelection::Explicit}) {
            bool wrong_target = false;
            try {
                (void)resolve_speculative_startup(base.path, selection, {}, helper);
            } catch (const std::invalid_argument& error) {
                wrong_target =
                    std::string(error.what())
                        .find("--expert-helper-roles apply only to qwen3.8-flash-next and") !=
                    std::string::npos;
            }
            if (!wrong_target) { throw std::runtime_error("27B accepted an expert helper"); }
            bool build_rejected = false;
            try {
                const auto resolved =
                    resolve_speculative_startup(flash_next.path, selection, {}, helper);
                if ((selection == SpeculativeSelection::Explicit &&
                     resolved.backend != SpeculativeBackend::None) ||
                    (selection == SpeculativeSelection::ArtifactDefault &&
                     (resolved.backend != SpeculativeBackend::DFlash ||
                      resolved.draft_tokens != 5 || !resolved.adaptive_draft))) {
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
                (void)resolve_speculative_startup(flash_next.path, SpeculativeSelection::Explicit,
                                                  {}, std::vector<std::string>{pci});
            } catch (const std::invalid_argument& error) {
                malformed =
                    std::string(error.what()).find("--expert-helper-pci") != std::string::npos;
            }
            if (!malformed) { throw std::runtime_error("helper preflight accepted malformed PCI"); }
        }
        // Two normalized, distinct addresses reach host topology validation in a HIP build.
        // Use absent addresses so this preflight neither requires nor inspects a real card.
        directory["identity"] = {{"model_id", "deepseek-v4.1-flash"},
                                 {"weights_id", "gsq-rco-coder"}};
        const auto deepseek   = write_fixture(directory, "startup_deepseek_base");
        const std::vector<std::string> absent_helpers{"fffe:ff:1f.7", "fffe:ff:1f.6"};
        const auto expect_pair_refusal = [](auto start) {
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
            const std::string_view expected = "fffe:ff:1f.7";
#else
            const std::string_view expected =
                "requires a build with NINFER_ENABLE_HIP_EXPERT_HELPER=ON";
#endif
            try {
                start();
            } catch (const std::exception& error) {
                if (std::string_view(error.what()).find(expected) != std::string_view::npos) {
                    return;
                }
                throw;
            }
            throw std::runtime_error("two-helper preflight admitted absent PCI addresses");
        };
        for (const auto* path : {&flash_next.path, &deepseek.path}) {
            expect_pair_refusal([&] {
                (void)resolve_speculative_startup(*path, SpeculativeSelection::Explicit, {},
                                                  absent_helpers);
            });
        }
        // Direct Engine clients must reach the same DeepSeek refusal before DeviceContext or
        // target binding, even without CLI/server preflight.
        expect_pair_refusal([&] {
            EngineOptions options;
            options.artifact_path      = deepseek.path;
            options.expert_helper_pcis = absent_helpers;
            const Engine engine(std::move(options));
        });
        // A duplicate, a third address, an unnormalized one, and a role rule, `auto` included,
        // with fewer than two helpers never pass.
        using Roles = std::optional<ninfer::ExpertHelperRoles>;
        for (const auto& [pcis, roles] :
             {std::pair{std::vector<std::string>{"0000:13:00.0", "0000:13:00.0"}, Roles{}},
              std::pair{std::vector<std::string>{"0000:13:00.0", "0000:2c:00.0", "0000:2d:00.0"},
                        Roles{}},
              std::pair{std::vector<std::string>{"0000:2C:00.0"}, Roles{}},
              std::pair{std::vector<std::string>{"0000:13:00.0"},
                        Roles{ninfer::ExpertHelperRoles::Ordered}},
              std::pair{std::vector<std::string>{"0000:13:00.0"},
                        Roles{ninfer::ExpertHelperRoles::Auto}},
              std::pair{std::vector<std::string>{}, Roles{ninfer::ExpertHelperRoles::Ordered}},
              std::pair{std::vector<std::string>{}, Roles{ninfer::ExpertHelperRoles::Auto}}}) {
            bool rejected = false;
            try {
                (void)resolve_speculative_startup(flash_next.path, SpeculativeSelection::Explicit,
                                                  {}, pcis, roles);
            } catch (const std::invalid_argument& error) {
                rejected = std::string(error.what()).find("--expert-helper-") != std::string::npos;
            }
            if (!rejected) {
                throw std::runtime_error("helper preflight accepted an invalid list");
            }
        }
        std::cout << "ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
