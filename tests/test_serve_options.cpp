#include "serve/serve_options.h"
#include "serve/translate.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninfer::serve;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

ServeOptions parse(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    return parse_serve_options(static_cast<int>(argv.size()), argv.data());
}

ninfer::RequestOptions test_request_options(const GenerationRequest& request,
                                            const ServeOptions& server) {
    return to_request_options(request, server, resolve_request_semantics(request, server, {}));
}

} // namespace

int main() {
    int failures = 0;
    failures += check(!parse({"ninfer-serve", "model.ninfer"}).routed_prepare,
                      "server treated omitted routed preparation as explicit");
    failures += check(
        parse({"ninfer-serve", "model.ninfer", "--routed-prepare", "published"}).routed_prepare ==
            ninfer::RoutedPrepare::Published,
        "server lost explicit published preparation");
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--routed-prepare", "auto"});
        failures += check(false, "server accepted an invalid routed preparation");
    } catch (const std::invalid_argument&) {
        // Qualification selects an explicit arm or leaves the option unset.
    }
    failures += check(!parse({"ninfer-serve", "model.ninfer"}).expert_helper_return,
                      "server treated omitted helper return as explicit");
    const auto return_mode = [](const char* value) {
        return parse({"ninfer-serve", "model.ninfer", "--expert-helper-return", value})
            .expert_helper_return;
    };
    const auto serial     = return_mode("serial");
    const auto concurrent = return_mode("concurrent");
    const auto wide       = return_mode("concurrent:48");
    const auto all        = return_mode("concurrent:1");
    failures += check(serial && !serial->concurrent_at(48) && concurrent &&
                          !concurrent->concurrent_at(32) && concurrent->concurrent_at(33) && wide &&
                          !wide->concurrent_at(47) && wide->concurrent_at(48) && all &&
                          all->concurrent_at(1),
                      "server selected the wrong helper return cutover");
    for (const auto* invalid : {"auto", "serial:32", "concurrent:", "concurrent:0", "concurrent:49",
                                "concurrent:-1", "concurrent:2x"}) {
        bool rejected = false;
        try {
            static_cast<void>(return_mode(invalid));
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "server accepted an invalid helper return option");
    }
    failures += check(!parse({"ninfer-serve", "model.ninfer"}).expert_helper_dispatch,
                      "server treated omitted helper dispatch as explicit");
    for (const auto& [text, mode] : {std::pair{"serial", ninfer::ExpertHelperDispatch::Serial},
                                     std::pair{"paired", ninfer::ExpertHelperDispatch::Paired}}) {
        failures += check(parse({"ninfer-serve", "model.ninfer", "--expert-helper-dispatch", text})
                                  .expert_helper_dispatch == mode,
                          "server lost an explicit helper dispatch");
    }
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--expert-helper-dispatch", "auto"});
        failures += check(false, "server accepted an invalid helper dispatch");
    } catch (const std::invalid_argument&) {
        // The mode is closed at startup.
    }
    failures += check(parse({"ninfer-serve", "model.ninfer", "--speculation-log", "spec.jsonl"})
                              .speculation_log_path == "spec.jsonl",
                      "server lost the speculation log path");
    for (const auto& tail : {std::vector<std::string>{}, std::vector<std::string>{""}}) {
        bool rejected = false;
        try {
            std::vector<std::string> args{"ninfer-serve", "model.ninfer", "--speculation-log"};
            args.insert(args.end(), tail.begin(), tail.end());
            (void)parse(std::move(args));
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "server accepted an empty or missing speculation log path");
    }
    failures += check(parse({"ninfer-serve", "model.ninfer"}).expert_helper_pci.empty(),
                      "server enabled an expert helper by default");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--expert-helper-pci", "ABCD:EF:1F.7",
                             "--expert-helper-pci", "abcd:ef:1e.7"})
                              .expert_helper_pci ==
                          std::vector<std::string>{"abcd:ef:1f.7", "abcd:ef:1e.7"},
                      "server did not normalize the complete helper PCI address");
    for (const char* pci : {"", "13:00.0", "0000:13:20.0", "0000:13:00.8", "0000:gg:00.0",
                            "0000:13:00.00", " 0000:13:00.0", "0000:13:00.0x"}) {
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--expert-helper-pci", pci});
        } catch (const std::invalid_argument& error) {
            rejected = std::string(error.what()).find("--expert-helper-pci") != std::string::npos;
        }
        failures += check(rejected, "server accepted a malformed or empty helper PCI address");
    }
    for (const char* last : {"ABCD:EF:1F.7", "abcd:ef:1d.7"}) {
        bool rejected = false;
        try {
            if (std::string_view(last) == "ABCD:EF:1F.7") {
                (void)parse({"ninfer-serve", "model.ninfer", "--expert-helper-pci", "abcd:ef:1f.7",
                             "--expert-helper-pci", last});
            } else {
                (void)parse({"ninfer-serve", "model.ninfer", "--expert-helper-pci", "abcd:ef:1f.7",
                             "--expert-helper-pci", "abcd:ef:1e.7", "--expert-helper-pci", last});
            }
        } catch (const std::invalid_argument& error) {
            rejected = std::string_view(error.what()).find("--expert-helper-pci") !=
                       std::string_view::npos;
        }
        failures += check(rejected, "invalid repeated helper option is rejected");
    }
    bool missing_helper = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--expert-helper-pci"});
    } catch (const std::invalid_argument&) { missing_helper = true; }
    failures += check(missing_helper, "server accepted a missing helper PCI value");
    failures +=
        check(!ServeOptions{}.default_thinking_token_budget &&
                  !parse({"ninfer-serve", "model.ninfer"}).default_thinking_token_budget &&
                  !parse({"ninfer-serve", "model.ninfer", "--default-thinking-token-budget", "off"})
                       .default_thinking_token_budget,
              "server default reasoning budget must remain unlimited");
    for (const auto& [wire, expected] : std::array<std::pair<const char*, std::uint32_t>, 3>{
             {{"1", 1}, {"16384", 16384}, {"4294967295", 4294967295U}}}) {
        failures +=
            check(parse({"ninfer-serve", "model.ninfer", "--default-thinking-token-budget", wire})
                          .default_thinking_token_budget == expected,
                  "server default reasoning cap did not preserve uint32 value");
    }
    for (const char* wire : {"0", "-1", "1.5", "4294967296", "18446744073709551616", "on"}) {
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--default-thinking-token-budget", wire});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "server accepted invalid default reasoning budget");
    }
    failures += check(!parse({"ninfer-serve", "model.ninfer"}).thinking_off_budget &&
                          parse({"ninfer-serve", "model.ninfer", "--thinking-off-budget", "1024"})
                                  .thinking_off_budget == 1024,
                      "--thinking-off-budget is not an opt-in reasoning cap");
    for (const char* wire : {"0", "-1", "4294967296", "off"}) {
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--thinking-off-budget", wire});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "server accepted an invalid --thinking-off-budget");
    }
    failures += check(!parse({"ninfer-serve", "model.ninfer"}).default_json_schema_strict &&
                          parse({"ninfer-serve", "model.ninfer", "--default-json-schema-strict"})
                              .default_json_schema_strict,
                      "--default-json-schema-strict is not opt-in");
    const auto mtp =
        parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "3"});
    failures += check(mtp.speculative.backend == ninfer::SpeculativeBackend::Mtp &&
                          mtp.speculative.draft_tokens == 3,
                      "server lost --spec mtp");


    failures += check(!parse({"ninfer-serve", "model.ninfer"}).kv_idle_timeout,
                      "idle timeout default must be target-resolved");
    for (const char* seconds : {"0", "15"}) {
        failures += check(
            parse({"ninfer-serve", "model.ninfer", "--kv-idle-timeout", seconds}).kv_idle_timeout ==
                static_cast<std::uint32_t>(std::stoul(seconds)),
            "server lost idle timeout seconds");
    }
    bool negative_idle_timeout = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--kv-idle-timeout", "-1"});
    } catch (const std::invalid_argument&) { negative_idle_timeout = true; }
    failures += check(negative_idle_timeout, "server accepted negative idle timeout");

    failures += check(!parse({"ninfer-serve", "model.ninfer"}).kv_idle_headroom,
                      "idle headroom default must be target-resolved");
    for (const char* tokens : {"0", "123456"}) {
        failures +=
            check(parse({"ninfer-serve", "model.ninfer", "--kv-idle-headroom", tokens})
                          .kv_idle_headroom == static_cast<std::uint32_t>(std::stoul(tokens)),
                  "server lost idle headroom tokens");
    }
    bool negative_idle_headroom = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--kv-idle-headroom", "-1"});
    } catch (const std::invalid_argument&) { negative_idle_headroom = true; }
    failures += check(negative_idle_headroom, "server accepted negative idle headroom");

    const auto idle_rule = parse({"ninfer-serve", "model.ninfer", "--kv-expert-floor", "0",
                                  "--kv-idle-floor-timeout", "12", "--kv-idle-timeout-tool", "45"});
    failures += check(idle_rule.kv_expert_floor == 0U && idle_rule.kv_idle_floor_timeout == 12U &&
                          idle_rule.kv_idle_tool_timeout == 45U,
                      "the expert floor or its idle times were lost");

    const auto system_cache = parse({"ninfer-serve", "model.ninfer", "--kv-ram-capacity", "1024",
                                     "--kv-ram-system-prompts", "3"});
    failures += check(system_cache.kv_ram_system_prompts == 3 &&
                          system_cache.kv_ram_capacity_bytes == 1024ULL * 1024ULL * 1024ULL,
                      "system prompt count did not use the RAM byte budget");
    const auto system_off = parse({"ninfer-serve", "model.ninfer", "--kv-ram-system-prompts", "0"});
    failures += check(system_off.kv_ram_system_prompts == 0, "zero did not disable system caching");
    for (const char* count : {"1", "-1", "4294967296"}) {
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--kv-ram-system-prompts", count});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "system prompt limit accepted missing RAM or invalid count");
    }

    const ServeOptions defaults = parse({"ninfer-serve", "model.ninfer"});
    failures += check(defaults.pending_timeout_ms == 300000 &&
                          ninfer::EngineOptions{}.pending_timeout_ms == 300000,
                      "server and Engine admission timeouts must default to five minutes");
    failures += check(defaults.prefill_chunk == 4096, "serving prefill chunk default is not 4096");
    failures += check(defaults.mixed_forward == 4096 && defaults.mixed_forward_rounds == 12 &&
                          defaults.mixed_forward_min_tokens == 4096,
                      "serving mixed prefill defaults mismatch");
    failures += check(defaults.prefill_overlap && defaults.prefill_overlap_sms == 0,
                      "prefill overlap is not on without an SM limit by default");
    const auto overlap = [](const char* value) {
        return parse({"ninfer-serve", "model.ninfer", "--prefill-overlap", value});
    };
    failures +=
        check(!overlap("off").prefill_overlap && overlap("on").prefill_overlap &&
                  overlap("136").prefill_overlap && overlap("136").prefill_overlap_sms == 136,
              "--prefill-overlap does not accept off, on or a number of SMs");
    failures += check(defaults.prefill_helper_yields &&
                          !parse({"ninfer-serve", "model.ninfer", "--prefill-helper-yield", "off"})
                               .prefill_helper_yields,
                      "--prefill-helper-yield is not on by default or off does not turn it off");
    failures +=
        check(!defaults.prefill_overlap_min_tokens &&
                  parse({"ninfer-serve", "model.ninfer", "--prefill-overlap-min-tokens", "256"})
                          .prefill_overlap_min_tokens == 256U,
              "--prefill-overlap-min-tokens is set by default or not taken");
    bool no_sms_rejected = false;
    try {
        (void)overlap("0");
    } catch (const std::invalid_argument&) { no_sms_rejected = true; }
    failures += check(no_sms_rejected, "--prefill-overlap accepted a limit of no SMs");
    const ServeOptions decode_priority =
        parse({"ninfer-serve", "model.ninfer", "--prefill-chunk", "2048", "--mixed-forward", "1024",
               "--mixed-forward-rounds", "2", "--mixed-forward-min-tokens", "0"});
    failures +=
        check(decode_priority.mixed_forward == 1024 && decode_priority.mixed_forward_rounds == 2 &&
                  decode_priority.mixed_forward_min_tokens == 0,
              "mixed prefill ratio overrides mismatch");
    const ServeOptions prefill_first =
        parse({"ninfer-serve", "model.ninfer", "--prefill-chunk", "128", "--mixed-forward", "0"});
    failures += check(prefill_first.mixed_forward == 0, "prefill-first override mismatch");
    bool oversized_mixed_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--prefill-chunk", "2048"});
    } catch (const std::invalid_argument&) { oversized_mixed_rejected = true; }
    failures += check(oversized_mixed_rejected, "mixed width exceeding prefill chunk was accepted");
    failures += check(defaults.allow_prefix_reuse, "prefix reuse is not enabled by default");
    failures +=
        check(!defaults.preserve_thinking, "thinking history is unexpectedly preserved by default");
    failures += check(defaults.system_prepend.empty(), "system prepend is not empty by default");
    failures += check(!defaults.enable_vision, "Vision is not disabled by default");
    failures += check(defaults.request_log_jsonl.empty(),
                      "request JSONL logging is not disabled by default");
    failures += check(defaults.log_stats_interval_ms == 5000,
                      "periodic throughput interval default mismatch");
    failures += check(defaults.kv_capacity.mode == ninfer::KvCapacityMode::Automatic &&
                          defaults.kv_capacity.automatic_headroom_bytes ==
                              ninfer::kDefaultKvCapacityHeadroomBytes,
                      "default KV capacity is not automatic");
    failures += check(defaults.speculative.backend == ninfer::SpeculativeBackend::None,
                      "artifact-default speculation was resolved before artifact inspection");
    failures += check(defaults.response_store_max_records == kDefaultResponseStoreRecords &&
                          defaults.response_store_max_bytes == kDefaultResponseStoreBytes,
                      "Responses store defaults mismatch");
    failures += check(!defaults.model_id_override.has_value(),
                      "model id override is unexpectedly configured by default");
    failures += check(
        !defaults.sampling_overrides.temperature && !defaults.sampling_overrides.top_p &&
            !defaults.sampling_overrides.top_k && !defaults.sampling_overrides.presence_penalty &&
            !defaults.sampling_overrides.frequency_penalty && defaults.sampling_overrides.p_less,
        "server did not enable p-less by default");
    failures += check(resolve_public_model_id(defaults, "artifact-model") == "artifact-model",
                      "artifact model id was not selected by default");

    const ServeOptions model_alias =
        parse({"ninfer-serve", "model.ninfer", "--model-id", "deployment-alias"});
    failures +=
        check(model_alias.model_id_override == "deployment-alias" &&
                  resolve_public_model_id(model_alias, "artifact-model") == "deployment-alias",
              "explicit model id did not override the artifact identity");

    bool empty_model_id_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--model-id", ""});
    } catch (const std::invalid_argument&) { empty_model_id_rejected = true; }
    failures += check(empty_model_id_rejected, "empty --model-id was accepted");

    const ServeOptions dflash = parse({"ninfer-serve", "model.ninfer", "--spec", "dflash",
                                       "--draft-tokens", "15", "--lm-head-draft"});
    failures += check(dflash.speculative.backend == ninfer::SpeculativeBackend::DFlash,
                      "--spec dflash did not select DFlash");
    failures += check(dflash.speculative.draft_tokens == 15,
                      "--draft-tokens did not preserve the DFlash window");
    failures += check(dflash.speculative.proposal_head == ninfer::ProposalHead::Optimized,
                      "--lm-head-draft did not select the optimized proposal head");
    failures += check(dflash.speculative.dflash_verify_width == 0,
                      "DFlash verify width default is not auto");

    const ServeOptions dflash_w6 = parse({"ninfer-serve", "model.ninfer", "--spec", "dflash",
                                          "--draft-tokens", "4", "--dflash-verify-width", "6"});
    failures += check(dflash_w6.speculative.dflash_verify_width == 6,
                      "--dflash-verify-width did not preserve the packed width");

    bool dflash_width_without_spec_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--dflash-verify-width", "6"});
    } catch (const std::invalid_argument&) { dflash_width_without_spec_rejected = true; }
    failures += check(dflash_width_without_spec_rejected,
                      "--dflash-verify-width was accepted without --spec dflash");

    const ServeOptions dflash_vision = parse(
        {"ninfer-serve", "model.ninfer", "--spec", "dflash", "--draft-tokens", "15", "--vision"});
    failures += check(dflash_vision.enable_vision &&
                          dflash_vision.speculative.backend == ninfer::SpeculativeBackend::DFlash,
                      "DFlash and Vision were not accepted together");

    bool implicit_backend_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--draft-tokens", "3"});
    } catch (const std::invalid_argument&) { implicit_backend_rejected = true; }
    failures += check(implicit_backend_rejected, "--draft-tokens selected a backend implicitly");

    const ServeOptions adaptive = parse({"ninfer-serve", "model.ninfer", "--spec", "dflash",
                                         "--draft-tokens", "5", "--adaptive-draft"});
    failures += check(adaptive.speculative.adaptive_draft,
                      "--adaptive-draft did not set SpeculativeOptions");
    bool adaptive_without_spec_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--adaptive-draft"});
    } catch (const std::invalid_argument&) { adaptive_without_spec_rejected = true; }
    failures +=
        check(adaptive_without_spec_rejected, "--adaptive-draft was accepted without --spec");

    failures += check(!parse({"ninfer-serve", "model.ninfer"})
                           .speculative.dflash_p_less_draft_temperature.has_value(),
                      "p-less draft temperature is pinned by default");
    const ServeOptions draft_temperature =
        parse({"ninfer-serve", "model.ninfer", "--spec", "dflash", "--draft-tokens", "5",
               "--dflash-p-less-draft-temperature", "0.6"});
    failures += check(draft_temperature.speculative.dflash_p_less_draft_temperature == 0.6f,
                      "--dflash-p-less-draft-temperature did not set SpeculativeOptions");
    bool negative_draft_temperature_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--dflash-p-less-draft-temperature", "-1"});
    } catch (const std::invalid_argument&) { negative_draft_temperature_rejected = true; }
    failures += check(negative_draft_temperature_rejected,
                      "a negative --dflash-p-less-draft-temperature was accepted");

    const ServeOptions configured = parse(
        {"ninfer-serve", "model.ninfer", "--no-prefix-reuse", "--vision", "--max-concurrency", "4",
         "--max-pending-requests", "12", "--pending-timeout-ms", "2500", "--max-context", "4096",
         "--kv-capacity", "8192", "--log-stats-interval-ms", "0", "--preserve-thinking"});
    failures += check(!configured.allow_prefix_reuse,
                      "--no-prefix-reuse did not disable server prefix reuse");
    failures += check(configured.context_checkpoint_marks.empty(),
                      "omitted --context-checkpoints did not leave the ladder off");
    const ServeOptions on_marks =
        parse({"ninfer-serve", "model.ninfer", "--context-checkpoints", "on"});
    failures += check(std::ranges::equal(on_marks.context_checkpoint_marks,
                                         ninfer::kStandardContextCheckpointMarks),
                      "--context-checkpoints on did not select the standard ladder");
    const ServeOptions off_marks =
        parse({"ninfer-serve", "model.ninfer", "--context-checkpoints", "off"});
    failures += check(off_marks.context_checkpoint_marks.empty(),
                      "--context-checkpoints off did not disable the ladder");
    const ServeOptions custom_marks =
        parse({"ninfer-serve", "model.ninfer", "--context-checkpoints", "8192,16384"});
    failures +=
        check(custom_marks.context_checkpoint_marks == std::vector<std::uint32_t>{8192u, 16384u},
              "--context-checkpoints custom list was not parsed");
    const ServeOptions flash_next =
        parse({"ninfer-serve", "model.ninfer", "--ngram-table", "table.bin", "--ngram-ram-capacity",
               "off", "--qsa-select-budget", "1024", "--expert-route-profile", "routes.json",
               "--expert-prefill-activation", "a8"});
    const ServeOptions resident =
        parse({"ninfer-serve", "model.ninfer", "--ngram-ram-capacity", "32768"});
    failures += check(flash_next.ngram_ram_capacity_bytes == 0 &&
                          resident.ngram_ram_capacity_bytes == (std::uint64_t{32768} << 20U),
                      "--ngram-ram-capacity off|N was not parsed");
    const ServeOptions nano = parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "fp8",
                                     "--expert-ram-capacity", "8192", "--prefill-chunk", "4096"});
    failures +=
        check(nano.kv_cache == ninfer::KvCacheStorage::Fp8 &&
                  nano.kv_cache_selection == ninfer::product::StartupSelection::Explicit &&
                  resident.kv_cache_selection == ninfer::product::StartupSelection::ArtifactDefault,
              "--kv-dtype fp8 was not parsed as an explicit selection");
    failures += check(
        nano.prefill_chunk == 4096 &&
            nano.prefill_chunk_selection == ninfer::product::StartupSelection::Explicit &&
            resident.prefill_chunk_selection == ninfer::product::StartupSelection::ArtifactDefault,
        "--prefill-chunk was not parsed as an explicit selection");
    failures += check(nano.expert_ram_capacity_bytes == (std::uint64_t{8192} << 20U) &&
                          !resident.expert_ram_capacity_bytes,
                      "--expert-ram-capacity N was not parsed");
    failures += check(resident.expert_counts_path.empty() &&
                          parse({"ninfer-serve", "model.ninfer", "--expert-counts", "e.counts"})
                                  .expert_counts_path == "e.counts",
                      "--expert-counts was not parsed");
    failures += check(
        !resident.expert_mirror_any &&
            parse({"ninfer-serve", "model.ninfer", "--expert-mirrors", "any"}).expert_mirror_any,
        "--expert-mirrors was not parsed");
    failures += check(
        resident.output_head == ninfer::OutputHead::Bf16 &&
            parse({"ninfer-serve", "model.ninfer", "--output-head", "mxfp8-rescore"}).output_head ==
                ninfer::OutputHead::Mxfp8Rescore,
        "--output-head was not parsed");
    failures +=
        check(resident.expert_counts_history_path.empty() &&
                  parse({"ninfer-serve", "model.ninfer", "--expert-counts-history", "e.jsonl"})
                          .expert_counts_history_path == "e.jsonl",
              "--expert-counts-history was not parsed");
    failures += check(flash_next.ngram_table_path == "table.bin" &&
                          flash_next.qsa_select_budget == ninfer::QsaSelectBudget::Blocks1024,
                      "--ngram-table / --qsa-select-budget were not parsed");
    const ServeOptions a16 =
        parse({"ninfer-serve", "model.ninfer", "--expert-prefill-activation", "a16"});
    failures += check(flash_next.expert_prefill_activation == ninfer::ExpertPrefillActivation::A8 &&
                          a16.expert_prefill_activation == ninfer::ExpertPrefillActivation::A16 &&
                          !configured.expert_prefill_activation.has_value(),
                      "--expert-prefill-activation parsing or unset forwarding failed");
    failures += check(
        ninfer::serve::serve_usage_text("ninfer-serve").find("activations: a8, the default") !=
            std::string::npos,
        "serve help omits the Flash-Next A8 routed-expert prefill default");
    failures += check(flash_next.expert_route_profile_path == "routes.json" &&
                          configured.expert_route_profile_path.empty(),
                      "--expert-route-profile parsing/default failed");
    bool empty_profile = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--expert-route-profile", ""});
    } catch (const std::invalid_argument&) { empty_profile = true; }
    failures += check(empty_profile, "an empty --expert-route-profile was accepted");
    bool bad_marks = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--context-checkpoints", "16384,8192"});
    } catch (const std::invalid_argument&) { bad_marks = true; }
    failures += check(bad_marks, "non-increasing context-checkpoints was accepted");
    bool zero_mark = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--context-checkpoints", "0"});
    } catch (const std::invalid_argument&) { zero_mark = true; }
    failures += check(zero_mark, "zero context-checkpoint mark was accepted");
    bool too_many = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--context-checkpoints",
                     "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17"});
    } catch (const std::invalid_argument&) { too_many = true; }
    failures += check(too_many, "17 context-checkpoint marks were accepted");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--context-checkpoints") != std::string::npos,
              "serve help omits --context-checkpoints");
    failures += check(configured.enable_vision, "--vision did not enable Vision");
    failures +=
        check(configured.preserve_thinking, "--preserve-thinking did not reach serving options");

    const ServeOptions prepended =
        parse({"ninfer-serve", "model.ninfer", "--system-prepend", "Stay terse."});
    failures += check(prepended.generation_recovery, "generation recovery must default to enabled");
    const ServeOptions no_recovery =
        parse({"ninfer-serve", "model.ninfer", "--no-generation-recovery"});
    failures += check(!no_recovery.generation_recovery,
                      "--no-generation-recovery did not disable recovery");
    failures += check(prepended.system_prepend == "Stay terse.",
                      "--system-prepend did not store the provided text");

    bool empty_prepend_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--system-prepend", ""});
    } catch (const std::invalid_argument&) { empty_prepend_rejected = true; }
    failures += check(empty_prepend_rejected, "empty --system-prepend was accepted");
    failures +=
        check(configured.max_concurrency == 4, "--max-concurrency did not reach serving options");
    bool excessive_concurrency_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--max-concurrency", "25"});
    } catch (const std::invalid_argument&) { excessive_concurrency_rejected = true; }
    failures += check(excessive_concurrency_rejected, "--max-concurrency 25 was accepted");
    for (const std::uint32_t concurrency : {6U, 8U, 9U, 12U, 16U, 24U}) {
        failures += check(parse({"ninfer-serve", "model.ninfer", "--max-concurrency",
                                 std::to_string(concurrency)})
                                  .max_concurrency == concurrency,
                          "supported --max-concurrency was rejected");
    }
    failures += check(configured.max_context == 4096 &&
                          configured.kv_capacity.mode == ninfer::KvCapacityMode::Explicit &&
                          configured.kv_capacity.explicit_tokens == 8192,
                      "context and KV capacity options were not kept distinct");
    failures += check(configured.max_pending_requests == 12,
                      "--max-pending-requests did not reach serving options");
    failures += check(configured.pending_timeout_ms == 2500,
                      "--pending-timeout-ms did not reach serving options");
    failures += check(configured.log_stats_interval_ms == 0,
                      "--log-stats-interval-ms did not disable periodic reporting");

    const ServeOptions response_store =
        parse({"ninfer-serve", "model.ninfer", "--response-store-max-records", "42",
               "--response-store-max-mib", "8"});
    failures += check(response_store.response_store_max_records == 42 &&
                          response_store.response_store_max_bytes == (8ULL << 20),
                      "Responses store limits did not reach serving options");

    const ServeOptions sampling =
        parse({"ninfer-serve", "model.ninfer", "--temperature", "0", "--top-p", "0.9", "--top-k",
               "40", "--min-p", "0.1", "--presence-penalty", "1.25", "--frequency-penalty", "-0.5",
               "--seed", "0"});
    failures += check(sampling.sampling_overrides.temperature == 0.0F &&
                          sampling.sampling_overrides.top_p == 0.9F &&
                          sampling.sampling_overrides.top_k == 40 &&
                          sampling.sampling_overrides.min_p == 0.1F &&
                          sampling.sampling_overrides.presence_penalty == 1.25F &&
                          sampling.sampling_overrides.frequency_penalty == -0.5F &&
                          sampling.sampling_overrides.seed == 0,
                      "server sampling flags did not preserve explicit values and zeros");

    const ServeOptions production = parse({"ninfer-serve", "model.ninfer", "--no-p-less-sampling"});
    failures += check(!production.sampling_overrides.p_less,
                      "--no-p-less-sampling did not reach serving options");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--no-p-less-sampling") != std::string::npos,
              "serve help omits --no-p-less-sampling");

    GenerationRequest request;
    request.max_tokens = 1;
    ninfer::PromptCapabilities prompt_capabilities;
    prompt_capabilities.enable_thinking = true;
    failures += check(test_request_options(request, defaults).execution.allow_prefix_reuse,
                      "default server policy did not reach Engine options");
    failures += check(!test_request_options(request, configured).execution.allow_prefix_reuse,
                      "disabled server policy did not reach Engine options");
    request.capture_context_checkpoint = true;
    failures += check(test_request_options(request, defaults).execution.capture_context_checkpoint,
                      "request capture_context_checkpoint did not reach Engine options");
    request.capture_context_checkpoint              = false;
    const ninfer::RequestOptions inherited_sampling = test_request_options(request, sampling);
    failures += check(inherited_sampling.execution.sampling.temperature == 0.0F &&
                          inherited_sampling.execution.sampling.top_p == 0.9F &&
                          inherited_sampling.execution.sampling.seed == 0,
                      "server sampling overrides did not reach Engine options");
    failures += check(test_request_options(request, defaults).execution.sampling.p_less,
                      "default p-less mode did not reach Engine overrides");
    failures += check(!test_request_options(request, production).execution.sampling.p_less,
                      "--no-p-less-sampling did not reach Engine overrides");
    request.sampling.temperature = 1.1;
    failures +=
        check(test_request_options(request, sampling).execution.sampling.temperature == 1.1F,
              "request sampling override did not win over the server override");
    failures +=
        check(resolve_request_semantics(request, configured, prompt_capabilities).preserve_thinking,
              "server preserve-thinking default was not resolved");
    request.preserve_thinking = false;
    failures += check(
        !resolve_request_semantics(request, configured, prompt_capabilities).preserve_thinking,
        "request preserve-thinking override did not win");

    failures +=
        check(serve_usage_text("ninfer-serve").find("--no-prefix-reuse") != std::string::npos,
              "serve help omits --no-prefix-reuse");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--preserve-thinking") != std::string::npos,
              "serve help omits --preserve-thinking");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--system-prepend") != std::string::npos,
              "serve help omits --system-prepend");
    failures += check(serve_usage_text("ninfer-serve").find("--vision") != std::string::npos,
                      "serve help omits --vision");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--log-stats-interval-ms") != std::string::npos,
              "serve help omits --log-stats-interval-ms");
    failures += check(serve_usage_text("ninfer-serve").find("--kv-capacity") != std::string::npos,
                      "serve help omits --kv-capacity");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--kv-ram-capacity") != std::string::npos,
              "serve help omits --kv-ram-capacity");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--kv-disk-capacity") != std::string::npos,
              "serve help omits --kv-disk-capacity");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--kv-disk-location") != std::string::npos,
              "serve help omits --kv-disk-location");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--kv-disk-compress") != std::string::npos,
              "serve help omits --kv-disk-compress");
    failures += check(
        serve_usage_text("ninfer-serve").find("pinned host prefix/live-state capacity in MiB") !=
            std::string::npos,
        "serve help omits KV RAM MiB wording");
    failures += check(serve_usage_text("ninfer-serve").find("--response-store-max-mib") !=
                          std::string::npos,
                      "serve help omits Responses store limits");
    failures +=
        check(serve_usage_text("ninfer-serve").find("identity.model_id") != std::string::npos,
              "serve help omits the artifact-derived model id default");

    const ServeOptions inherited =
        parse({"ninfer-serve", "model.ninfer", "--max-context", "16384"});
    failures += check(inherited.kv_capacity.mode == ninfer::KvCapacityMode::Automatic,
                      "changing --max-context disabled automatic KV sizing");

    const auto disabled = parse({"ninfer-serve", "model.ninfer", "--spec", "none"});
    failures +=
        check(disabled.speculative.backend == ninfer::SpeculativeBackend::None &&
                  disabled.speculative_selection == ninfer::product::StartupSelection::Explicit,
              "--spec none did not disable artifact-default speculation");
    const auto default_headroom =
        parse({"ninfer-serve", "model.ninfer", "--kv-capacity-headroom", "512"});
    failures +=
        check(default_headroom.kv_capacity.automatic_headroom_bytes == 512ULL * 1024ULL * 1024ULL,
              "headroom override did not apply to default automatic sizing");

    const ServeOptions automatic = parse({"ninfer-serve", "model.ninfer", "--kv-capacity", "auto"});
    failures += check(automatic.kv_capacity.mode == ninfer::KvCapacityMode::Automatic &&
                          automatic.kv_capacity.explicit_tokens == 0 &&
                          automatic.kv_capacity.automatic_headroom_bytes ==
                              ninfer::kDefaultKvCapacityHeadroomBytes,
                      "--kv-capacity auto did not select automatic sizing");
    const ServeOptions headroom = parse(
        {"ninfer-serve", "model.ninfer", "--kv-capacity-headroom", "512", "--kv-capacity", "auto"});
    failures +=
        check(headroom.kv_capacity.mode == ninfer::KvCapacityMode::Automatic &&
                  headroom.kv_capacity.automatic_headroom_bytes == 512ULL * 1024ULL * 1024ULL,
              "--kv-capacity-headroom did not set automatic headroom in MiB");
    bool headroom_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--kv-capacity-headroom", "512",
                     "--kv-capacity", "8192"});
    } catch (const std::invalid_argument&) { headroom_rejected = true; }
    failures +=
        check(headroom_rejected, "--kv-capacity-headroom with explicit capacity was accepted");

    const ServeOptions ram_off = parse({"ninfer-serve", "model.ninfer"});
    failures +=
        check(ram_off.kv_ram_capacity_bytes == 0, "omitted --kv-ram-capacity did not default off");
    const ServeOptions ram_explicit_off =
        parse({"ninfer-serve", "model.ninfer", "--kv-ram-capacity", "off"});
    failures += check(ram_explicit_off.kv_ram_capacity_bytes == 0,
                      "--kv-ram-capacity off did not disable the tier");
    const ServeOptions ram_mib = parse({"ninfer-serve", "model.ninfer", "--kv-ram-capacity", "1"});
    failures += check(ram_mib.kv_ram_capacity_bytes == 1024ULL * 1024ULL,
                      "--kv-ram-capacity 1 did not convert MiB to bytes");
    auto reject_ram = [&](const char* value, const char* message) {
        bool rejected = false;
        try {
            parse({"ninfer-serve", "model.ninfer", "--kv-ram-capacity", value});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, message);
    };
    reject_ram("0", "--kv-ram-capacity 0 was accepted");
    reject_ram("1.5", "--kv-ram-capacity float was accepted");
    reject_ram("", "--kv-ram-capacity empty was accepted");
    reject_ram("auto", "--kv-ram-capacity non-decimal was accepted");
    reject_ram("17592186044416", "--kv-ram-capacity overflow was accepted");

    const ServeOptions disk_off = parse({"ninfer-serve", "model.ninfer"});
    failures += check(disk_off.kv_disk_capacity_bytes == 0 && disk_off.kv_disk_location.empty() &&
                          disk_off.kv_disk_compress == ninfer::KvDiskCompress::Off,
                      "omitted disk flags did not default off");
    const ServeOptions disk_on =
        parse({"ninfer-serve", "model.ninfer", "--kv-ram-capacity", "1", "--kv-disk-capacity", "2",
               "--kv-disk-location", "/tmp/ninfer-kv-disk", "--kv-disk-compress", "zstd"});
    failures += check(disk_on.kv_disk_capacity_bytes == 2ULL * 1024ULL * 1024ULL &&
                          disk_on.kv_disk_location == "/tmp/ninfer-kv-disk" &&
                          disk_on.kv_disk_compress == ninfer::KvDiskCompress::Zstd,
                      "disk flags did not parse");
    auto reject_disk = [&](std::vector<std::string> args, const char* message) {
        bool rejected = false;
        try {
            parse(std::move(args));
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, message);
    };
    reject_disk({"ninfer-serve", "model.ninfer", "--kv-disk-capacity", "1"},
                "disk capacity without location was accepted");
    reject_disk({"ninfer-serve", "model.ninfer", "--kv-disk-location", "/tmp/x"},
                "disk location without capacity was accepted");
    reject_disk(
        {"ninfer-serve", "model.ninfer", "--kv-disk-capacity", "1", "--kv-disk-location", "/tmp/x"},
        "disk without RAM was accepted");
    reject_disk(
        {"ninfer-serve", "model.ninfer", "--kv-ram-capacity", "1", "--kv-disk-capacity", "0"},
        "--kv-disk-capacity 0 was accepted");
    reject_disk({"ninfer-serve", "model.ninfer", "--kv-ram-capacity", "1", "--kv-disk-capacity",
                 "1", "--kv-disk-location", "/tmp/x", "--kv-disk-compress", "lz4"},
                "unknown --kv-disk-compress was accepted");

    const ServeOptions logged = parse({"ninfer-serve", "model.ninfer", "--request-log-jsonl",
                                       "requests.jsonl", "--api-key", "do-not-log"});
    failures += check(logged.request_log_jsonl == "requests.jsonl",
                      "--request-log-jsonl did not preserve its path");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--request-log-jsonl") != std::string::npos,
              "serve help omits --request-log-jsonl");
    bool secret_present    = false;
    bool redaction_present = false;
    for (const std::string& argument : logged.startup_argv) {
        secret_present    = secret_present || argument == "do-not-log";
        redaction_present = redaction_present || argument == "<redacted>";
    }
    failures += check(!secret_present, "startup argv retained the API key");
    failures += check(redaction_present, "startup argv omitted the API-key redaction marker");

    failures += check(serve_usage_text("ninfer-serve").find("--keep-frac") != std::string::npos,
                      "serve help omits --keep-frac");
    failures += check(serve_usage_text("ninfer-serve").find("--xattn-tau") != std::string::npos,
                      "serve help omits --xattn-tau");
    {
        const ServeOptions skip =
            parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "nvfp4", "--keep-frac", "0.5"});
        failures += check(skip.keep_frac == 0.5f, "--keep-frac 0.5 did not parse");
        failures += check(skip.xattn_tau == 1.0f, "xattn_tau default is not 1.0");
    }
    {
        bool rejected = false;
        try {
            parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "nvfp4", "--sage", "--keep-frac",
                   "0.5"});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--sage --keep-frac 0.5 must be rejected");
    }
    {
        bool rejected = false;
        try {
            parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "nvfp4", "--keep-frac", "0.5",
                   "--xattn-tau", "0.9"});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--keep-frac and --xattn-tau must be mutually exclusive");
    }

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
