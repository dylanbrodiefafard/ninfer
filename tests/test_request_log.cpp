#include "serve/console_log.h"
#include "serve/openai_schema.h"
#include "serve/request_log.h"
#include "serve/translate.h"
#include "product/context_checkpoint_format.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <unistd.h>

namespace {

using namespace ninfer::serve;
using Json = nlohmann::json;

int check(bool condition, std::string_view message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

std::string_view console_client_json(std::string_view line) {
    constexpr std::string_view marker = " client=";
    constexpr std::string_view suffix = " → submitted";
    const auto begin                  = line.find(marker);
    if (begin == std::string_view::npos || !line.ends_with(suffix)) { return {}; }
    line.remove_prefix(begin + marker.size());
    line.remove_suffix(suffix.size());
    return line;
}

int check_history_reasoning_log() {
    const auto body    = nlohmann::ordered_json::parse(R"({
        "model":"m",
        "messages":[
            {"role":"user", "content":"ask"},
            {"role":"assistant", "content":"answer", "reasoning_content":"private thought one",
             "reasoning":"private alternate", "reasoning_details":[
                {"type":"reasoning.text", "text":"private gateway text"}]},
            {"role":"assistant", "content":"answer", "reasoning_details":[
                {"type":"reasoning.summary", "summary":"private summary"},
                {"type":"reasoning.encrypted", "data":"private payload"}]},
            {"role":"assistant", "content":"answer", "reasoning_content":"private thought two",
             "reasoning":"private alternate two"}
        ]
    })");
    const auto request = parse_chat_completion_request(body, RequestLimits{});
    const auto context =
        make_request_log_context(1, "chatcmpl-1", "openai", request, PreparedRequest{}, 0.0);
    const auto line = format_request_start(context, RequestClientLog{});
    return check(
        line.find(
            " history_reasoning=2/3(reasoning,reasoning_content,reasoning_details;conflicts=2) ") !=
                std::string::npos &&
            line.find("private") == std::string::npos,
        "submission log should count conflicts once per message and include ignored field names "
        "without reasoning text");
}

int check_longer_reasoning_warning() {
    using OrderedJson = nlohmann::ordered_json;
    auto body =
        OrderedJson::parse(R"({"model":"m", "messages":[{"role":"user", "content":"ask"}]})");
    const auto unaffected = parse_chat_completion_request(body, RequestLimits{});
    std::string chunk;
    for (int i = 0; i < 64; ++i) { chunk += "\xC3\xA9"; }
    const OrderedJson details = OrderedJson::array({
        {{"type", "reasoning.text"}, {"text", chunk}},
        {{"type", "reasoning.summary"}, {"summary", "private summary"}},
        {{"type", "reasoning.text"}, {"text", chunk + "private"}},
    });
    for (int i = 0; i < 9; ++i) {
        body.at("messages")
            .push_back({{"role", "assistant"},
                        {"content", "private answer"},
                        {"reasoning", "secret"},
                        {"reasoning_details", details}});
    }
    body.at("messages").at(8)["reasoning_text"] = std::string(262, 'x');
    const auto request = parse_chat_completion_request(body, RequestLimits{});
    const auto context = make_request_log_context(42, "chatcmpl-42", "openai_chat_completions",
                                                  request, PreparedRequest{}, 0.0);
    const auto line    = format_request_start(context, RequestClientLog{});
    std::ostringstream console;
    std::streambuf* original_cerr = std::cerr.rdbuf(console.rdbuf());
    log_longer_reasoning_sources(41, unaffected);
    log_longer_reasoning_sources(42, request);
    std::cerr.rdbuf(original_cerr);

    std::string expected =
        "[warning] ninfer-serve: [req 42] assistant reasoning replay: longer_loser=10";
    for (int index = 1; index <= 8; ++index) {
        expected += "; messages[" + std::to_string(index) + "] winner=reasoning(6 bytes)";
        if (index == 8) { expected += " longer=reasoning_text(262 bytes)"; }
        expected += " longer=reasoning_details(263 bytes)";
    }
    expected += '\n';
    const std::string warning = console.str();
    return check(
               line.find(
                   " history_reasoning=9/"
                   "9(reasoning,reasoning_details,reasoning_text;conflicts=9;longer_loser=10) ") !=
                   std::string::npos,
               "submission counts all qualifying sources, including those beyond the warning cap") +
           check(warning.ends_with(expected) && warning.find('\n') == warning.size() - 1,
                 "one metadata-only warning lists at most eight message indices and reports UTF-8 "
                 "byte lengths");
}

int check_client_log() {
    httplib::Request http;
    http.headers = {{"USER-agent", "agent/1\t\"\\"},
                    {"X-Title", "Four Tools"},
                    {"HTTP-Referer", "https://private-user:private-password@localhost:8123/agent"},
                    {"HTTP-Referer", "HTTPS://local-host.example:8123/private-path"
                                     "?key=private-query#private-fragment"},
                    {"HTTP-Referer", "http://[::1]/agent"},
                    {"HTTP-Referer", "http://not_a_host/agent"},
                    {"HTTP-Referer", "//private-relative/path"},
                    {"x-LiteLLM-Call-ID", "b"},
                    {"x-litellm-call-id", "a"},
                    {"X-LiteLLM-Model-Group", "local"},
                    {"Anthropic-Version", "2023-06-01"},
                    {"anthropic-beta", "client-feature"},
                    {"x-litellm-api-key", "must-not-appear"},
                    {"X-LiteLLM-Proxy-Credential", "must-not-appear"},
                    {"Anthropic-Cookie", "must-not-appear"},
                    {"Anthropic-Beta-Extra", "must-not-appear"},
                    {"Authorization", "must-not-appear"}};
    GenerationRequest request;
    const std::string first_part = "A\n\t\"\x1b\x7f\u2028" + std::string(72, 'x');
    request.messages.push_back(
        ChatTurn{.role    = ninfer::ChatRole::Developer,
                 .content = {{.text = first_part}, {.text = "éhidden tail"}}});
    for (const char* name : {"z", "l", "k", "j", "i", "h", "g", "f", "e", "d", "c", "b"}) {
        request.tools.push_back(ToolDefinition{.name = name});
    }
    request.tools.push_back(ToolDefinition{.name = std::string(60, 'a')});

    const auto client = RequestClientLog::build(http, request);
    const RequestLogContext context;
    const std::string jsonl = format_request_start_json("serve-test", 0, context, client);
    const std::string line  = format_request_start(context, client);
    const Json expected     = {
        {"headers",
         {{"user-agent", {"agent/1\t\"\\"}},
          {"x-title", {"Four Tools"}},
          {"http-referer",
           {"HTTPS://local-host.example:8123", "http://[::1]", "unparsed", "unparsed", "unparsed"}},
          {"x-litellm-call-id", {"a", "b"}},
          {"x-litellm-model-group", {"local"}},
          {"anthropic-version", {"2023-06-01"}},
          {"anthropic-beta", {"client-feature"}}}},
        {"tool_names",
         {std::string(45, 'a') + "...", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"}},
        {"system_instruction", {{"prefix", first_part + "é"}, {"hash64", "93561cf2236ecce7"}}}};
    int failures = check(Json::parse(jsonl).at("request").at("client") == expected,
                         "request start lost client headers, sorted tool names or instruction");
    const auto console_client = console_client_json(line);
    failures += check(Json::parse(console_client) == expected &&
                          jsonl.find(console_client) != std::string::npos,
                      "console client metadata does not match request_start");
    constexpr std::string_view escaped = R"(A\n\t\"\u001b\u007f\u2028)";
    failures +=
        check(line.find(escaped) != std::string::npos && jsonl.find(escaped) != std::string::npos,
              "client instruction controls were not escaped on both sinks");
    return failures;
}

int check_wire_referer_log() {
    int failures = 0;
    for (const std::string_view wire :
         {"HTTP-Referer: https://private-user%2Fprivate-password@localhost/agent",
          "HTTP-Referer: https://localhost/agent@private-path",
          "HTTP-Referer: https://localhost?account=private%40example.org"}) {
        httplib::Request http;
        // Use the same header parser as the server, including percent decoding.
        const bool parsed = httplib::detail::parse_header(
            wire.data(), wire.data() + wire.size(),
            [&http](const std::string& name, const std::string& value) {
                http.headers.emplace(name, value);
            });
        if (!parsed) { return failures + check(false, "could not parse the wire Referer fixture"); }
        const auto client  = RequestClientLog::build(http, GenerationRequest{});
        const auto headers = Json::parse(client.json()).at("headers");
        failures += check(headers.value("http-referer", Json::array()) == Json::array({"unparsed"}),
                          "Referer containing '@' was not replaced with the unparsed marker");
    }
    return failures;
}

int check_client_log_limits() {
    const RequestLogContext context;
    GenerationRequest request;
    httplib::Request http;
    const std::string prefix(255, 'a');
    http.headers.emplace("User-Agent", prefix + "éhidden tail");
    const auto per_value = RequestClientLog::build(http, request);
    const auto clipped = Json::parse(console_client_json(format_request_start(context, per_value)));
    int failures       = check(clipped.at("truncated") == true &&
                                   clipped.at("headers").at("user-agent") == Json::array({prefix}),
                               "header byte limit split UTF-8 or omitted the truncation marker");

    // Exercise escaped-byte accounting with duplicate headers and the largest instruction and
    // tool excerpts. One value fits; a second would push the entire object over 2 KiB.
    std::string astral;
    for (int i = 0; i < 80; ++i) { astral += "🌍"; }
    request.messages.push_back(
        ChatTurn{.role = ninfer::ChatRole::System, .content = {{.text = astral}}});
    for (int i = 0; i < 12; ++i) {
        request.tools.push_back(ToolDefinition{.name = std::string(48, 't') + std::to_string(i)});
    }
    http.headers.clear();
    const auto duplicate = astral.substr(0, 116);
    for (int i = 0; i < 100; ++i) { http.headers.emplace("X-Title", duplicate); }
    const auto aggregate = RequestClientLog::build(http, request);
    const auto jsonl     = format_request_start_json("serve-test", 0, context, aggregate);
    const auto line      = format_request_start(context, aggregate);
    const auto emitted   = console_client_json(line);
    const auto parsed    = Json::parse(jsonl).at("request").at("client");
    failures += check(emitted.size() <= 2048 && jsonl.find(emitted) != std::string::npos &&
                          parsed.at("truncated") == true &&
                          parsed.at("headers").at("x-title") == Json::array({duplicate}) &&
                          parsed.at("tool_names").size() == 12 &&
                          parsed.at("system_instruction").at("prefix") == astral,
                      "aggregate client JSON cap did not count escaped duplicate headers");

    http.headers.clear();
    for (int i = 0; i < 100; ++i) { http.headers.emplace("User-Agent", ""); }
    const auto entries = RequestClientLog::build(http, GenerationRequest{});
    const auto limited = Json::parse(entries.json());
    failures += check(limited.at("truncated") == true &&
                          limited.at("headers").at("user-agent").size() == 32,
                      "client log did not cap the number of short duplicate headers");
    return failures;
}

} // namespace

int main() {
    int failures = check_client_log() + check_wire_referer_log() + check_client_log_limits() +
                   check_history_reasoning_log() + check_longer_reasoning_warning();

    ninfer::RecoveryEvent recovery_event{.kind = ninfer::RecoveryEventKind::RetryTriggered,
                                         .attempt_cycle_exclusions   = 17,
                                         .exclusion_positions        = {500, 2000, 0},
                                         .cause                      = "repeated_reasoning",
                                         .attempts                   = 1,
                                         .cycle_exclusions           = 17,
                                         .discarded_tool_calls       = 0,
                                         .discarded_reasoning_tokens = 6568,
                                         .discarded_output_tokens    = 6568,
                                         .framing_repairs            = 1,
                                         .discarded_content_tokens   = 570,
                                         .generated_tokens           = 7000,
                                         .remaining_tokens           = 25000};
    failures +=
        check(format_recovery_event(103, recovery_event) ==
                  "[req 103] recovery event=retry_triggered cause=repeated_reasoning attempts=1"
                  " cycle_exclusions=17 attempt_cycle_exclusions=17 exclusion_1=500"
                  " exclusion_10=2000 exclusion_20=0 discarded_tool_calls=0"
                  " discarded_reasoning_tokens=6568"
                  " framing_repairs=1 discarded_output_tokens=6568 discarded_content_tokens=570"
                  " gen=7000 remaining=25000",
              "reasoning recovery log lost request identity or accounting");
    for (const auto& [kind, name] : std::vector<std::pair<ninfer::RecoveryEventKind, std::string>>{
             {ninfer::RecoveryEventKind::CycleExclusion, "cycle_exclusion"},
             {ninfer::RecoveryEventKind::RetryStarted, "retry_started"},
             {ninfer::RecoveryEventKind::RetryPrefillComplete, "retry_prefill_complete"},
             {ninfer::RecoveryEventKind::ReplayDiscarded, "replay_discarded"},
             {ninfer::RecoveryEventKind::ForcedToolCall, "forced_tool_call"},
             {ninfer::RecoveryEventKind::LoopCut, "loop_cut"},
             {ninfer::RecoveryEventKind::LoopKept, "loop_kept"},
             {ninfer::RecoveryEventKind::CloseHidden, "close_hidden"},
             {ninfer::RecoveryEventKind::CloseReleased, "close_released"},
             {ninfer::RecoveryEventKind::CloseDropped, "close_dropped"},
             {ninfer::RecoveryEventKind::Finished, "finished"},
             {ninfer::RecoveryEventKind::Exhausted, "exhausted"}}) {
        recovery_event.kind                 = kind;
        recovery_event.cause                = "duplicate_tool_call";
        recovery_event.discarded_tool_calls = 1;
        const auto record                   = format_recovery_event(104, recovery_event);
        failures += check(record.find("event=" + name + " cause=duplicate_tool_call") !=
                                  std::string::npos &&
                              record.find("discarded_tool_calls=1") != std::string::npos,
                          "recovery log stage or duplicate-call accounting missing");
    }

    ninfer::RecoveryEvent loop_event{.kind = ninfer::RecoveryEventKind::LoopCut};
    loop_event.cause = "reasoning_loop";
    loop_event.loop  = ninfer::ShortLoopEvidence{
        .position = 183, .period = 2, .repeated = 128, .kept_tokens = 190};
    const auto loop_json = nlohmann::json::parse(
        ninfer::serve::format_recovery_event_json("server", 1, 105, loop_event));
    failures += check(
        format_recovery_event(105, loop_event)
                .ends_with(" loop_position=183 loop_period=2 loop_repeated=128 kept=190") &&
            loop_json.at("loop") ==
                nlohmann::json{
                    {"position", 183}, {"period", 2}, {"repeated", 128}, {"kept_tokens", 190}},
        "a cut loop's position is missing from a recovery log");

    ninfer::RecoveryEvent close_event{.kind = ninfer::RecoveryEventKind::CloseDropped};
    close_event.cause        = "close_token_bound";
    close_event.hidden_close = ninfer::HiddenCloseEvidence{.position = 41, .following_tokens = 256};
    const auto close_json    = nlohmann::json::parse(
        ninfer::serve::format_recovery_event_json("server", 1, 106, close_event));
    failures += check(
        format_recovery_event(106, close_event).ends_with(" close_position=41 following=256") &&
            close_json.at("kind") == "close_dropped" &&
            close_json.at("hidden_close") ==
                nlohmann::json{{"position", 41}, {"following_tokens", 256}},
        "a hidden close's outcome is missing from a recovery log");

    bool protected_artifact_rejected = false;
    try {
        JsonlRequestLog unsafe("same-path.ninfer", "same-path.ninfer");
    } catch (const std::invalid_argument&) { protected_artifact_rejected = true; }
    failures += check(protected_artifact_rejected,
                      "request log accepted the model artifact as its output path");

    ServeOptions options;
    options.artifact_path                  = "/models/qwen3_8_27b_nvfp4.ninfer";
    options.host                           = "127.0.0.1";
    options.port                           = 8123;
    options.api_key                        = "must-not-appear";
    options.model_id_override              = "deployment-alias";
    options.request_log_jsonl              = "requests.jsonl";
    options.max_context                    = 262144;
    options.kv_capacity                    = ninfer::KvCapacityPolicy::explicit_capacity(524288);
    options.prefill_chunk                  = 1024;
    options.log_stats_interval_ms          = 2500;
    options.kv_cache                       = ninfer::KvCacheStorage::Int8Group64;
    options.speculative.backend            = ninfer::SpeculativeBackend::Mtp;
    options.speculative.draft_tokens       = 3;
    options.speculative.proposal_head      = ninfer::ProposalHead::Optimized;
    options.enable_vision                  = false;
    options.allow_prefix_reuse             = false;
    options.preserve_thinking              = true;
    options.default_thinking_token_budget  = 16384;
    options.sampling_overrides.temperature = 0.6F;
    options.startup_argv = {"ninfer-serve", options.artifact_path, "--api-key", "<redacted>"};

    const ninfer::ModelSamplingDefaults sampling_defaults{
        .thinking     = {.temperature = 1.0F, .top_k = 20, .top_p = 0.95F},
        .non_thinking = {.temperature = 0.7F, .top_k = 20, .top_p = 0.8F, .presence_penalty = 1.5F},
    };

    ninfer::LoadSummary load;
    load.target               = "qwen3_8_27b";
    load.model_id             = "qwen3.8-27b";
    load.weights_id           = "nvfp4";
    load.load_seconds         = 1.234567890123;
    load.upload_seconds       = 0.345678901234;
    load.artifact_bytes_read  = 1000;
    load.host_to_device_bytes = 900;
    load.peak_staging_bytes   = 128;
    load.tensor_count         = 42;
    load.resource_count       = 6;

    ninfer::MemorySummary memory;
    memory.max_context                       = 262144;
    memory.kv_capacity_mode                  = ninfer::KvCapacityMode::Explicit;
    memory.kv_capacity                       = 524288;
    memory.kv_capacity_page_groups           = 8192;
    memory.kv_capacity_max_page_groups       = 16384;
    memory.kv_cache                          = ninfer::KvCacheStorage::Int8Group64;
    memory.weights.capacity_bytes            = 100;
    memory.sequence.capacity_bytes           = 200;
    memory.workspace.capacity_bytes          = 300;
    memory.request_transient                 = {500, 0, 450};
    memory.minimum_runtime_reservation_bytes = 1300;
    memory.kv_capacity_increment_bytes       = 100;
    memory.runtime_reservation_bytes         = 1600;
    memory.available_after_weights_bytes     = 1700;
    memory.available_after_startup_bytes     = 180;
    memory.planned_slack_bytes               = 100;
    memory.cuda_graph_allowance_bytes        = 600;
    memory.cuda_graph_observed_bytes         = 550;
    memory.kv_payload_bytes                  = 400;

    ServerLogEnvironment environment;
    environment.device                    = 0;
    environment.gpu_name                  = "NVIDIA GeForce RTX 5090";
    environment.gpu_uuid                  = "GPU-00000000-0000-0000-0000-000000000000";
    environment.total_device_memory_bytes = 32000000000ULL;
    environment.compute_capability_major  = 12;
    environment.compute_capability_minor  = 0;
    environment.cuda_compile_version      = "13.1";
    environment.cuda_runtime_version      = "13.1";
    environment.cuda_driver_version       = "13.1";

    const Json server = Json::parse(
        format_server_start_json("serve-test", 1000, options, sampling_defaults, "deployment-alias",
                                 load, memory, environment, std::uint64_t{123456}));
    failures += check(server.at("artifact_type") == kRequestLogArtifactType,
                      "server record artifact type mismatch");
    failures += check(server.at("schema_version") == kRequestLogSchemaVersion,
                      "server record schema mismatch");
    failures += check(kRequestLogSchemaVersion == 26, "request-log schema is not version 26");
    failures += check(server.at("event") == "server_start", "server event mismatch");
    failures += check(server.at("server").at("public_model_id") == "deployment-alias",
                      "resolved public model id missing");
    failures += check(server.at("artifact").at("target") == "qwen3_8_27b", "server target missing");
    failures +=
        check(server.at("artifact").at("weights_id") == "nvfp4", "server weights id missing");
    failures += check(server.at("artifact").at("size_bytes") == 123456, "artifact size missing");
    failures += check(server.at("engine").at("max_context") == 262144, "max context missing");
    failures += check(server.at("engine").at("kv_capacity") == 524288, "KV capacity missing");
    failures += check(server.at("engine").at("kv_capacity_mode") == "explicit" &&
                          server.at("engine").at("kv_capacity_page_groups") == 8192 &&
                          server.at("engine").at("kv_capacity_max_page_groups") == 16384,
                      "KV capacity resolution metadata missing");
    failures +=
        check(server.at("engine").at("log_stats_interval_ms") == 2500, "stats interval missing");
    failures += check(server.at("server").at("request_log_jsonl") == "requests.jsonl",
                      "request log path missing");
    failures += check(server.at("engine").at("kv_cache") == "int8-group64", "KV type missing");
    failures += check(server.at("engine").at("vision") == false, "Vision state missing");
    failures += check(server.at("engine").at("speculative_backend") == "mtp",
                      "speculative backend missing");
    failures +=
        check(server.at("engine").at("proposal_head") == "optimized", "proposal head missing");
    failures +=
        check(server.at("engine").at("prefix_reuse") == false, "prefix-reuse state missing");
    failures += check(server.at("engine").at("kv_ram_capacity_bytes") == 0,
                      "KV RAM capacity missing from server_start engine object");
    failures += check(server.at("engine").at("kv_disk_capacity_bytes") == 0 &&
                          server.at("engine").at("kv_disk_used_bytes") == 0 &&
                          server.at("engine").at("kv_disk_entry_count") == 0,
                      "KV disk occupancy missing from server_start engine object");
    failures += check(server.at("engine").at("kv_ram_used_bytes") == 0 &&
                          server.at("engine").at("kv_ram_entry_count") == 0,
                      "KV RAM occupancy missing from server_start engine object");
    failures += check(server.at("memory").at("kv_ram_capacity_bytes") == 0,
                      "KV RAM capacity missing from server_start memory object");
    memory.kv_ram_capacity_bytes = 2ULL * 1024ULL * 1024ULL;
    memory.kv_ram_used_bytes     = 1024ULL * 1024ULL;
    memory.kv_ram_entry_count    = 3;
    const Json ram_server        = Json::parse(
        format_server_start_json("serve-test", 1001, options, sampling_defaults, "deployment-alias",
                                 load, memory, environment, std::uint64_t{123456}));
    failures += check(ram_server.at("engine").at("kv_ram_capacity_bytes") == 2097152 &&
                          ram_server.at("memory").at("kv_ram_used_bytes") == 1048576 &&
                          ram_server.at("memory").at("kv_ram_entry_count") == 3,
                      "enabled KV RAM occupancy missing from server_start");
    failures += check(server.at("server").at("default_preserve_thinking") == true,
                      "server preserve-thinking default missing");
    failures +=
        check(server.at("sampling_defaults").at("thinking").at("temperature") == 1.0 &&
                  server.at("sampling_defaults").at("non_thinking").at("presence_penalty") == 1.5,
              "registered mode-specific sampling defaults missing");
    failures += check(
        server.at("sampling_defaults").at("server_overrides").at("temperature").get<float>() ==
                0.6F &&
            server.at("sampling_defaults").at("server_overrides").at("top_p").is_null(),
        "server sampling overrides lost omission state");
    failures += check(server.at("environment").at("gpu_name") == "NVIDIA GeForce RTX 5090",
                      "GPU name missing");
    failures += check(server.at("memory").at("request_transient").at("capacity_bytes") == 500 &&
                          server.at("memory").at("request_transient").at("peak_used_bytes") == 450,
                      "request transient memory missing");
    failures += check(server.at("memory").at("cuda_graph_allowance_bytes") == 600,
                      "CUDA Graph allowance missing");
    failures += check(server.at("memory").at("runtime_reservation_bytes") == 1600 &&
                          server.at("memory").at("available_after_weights_bytes") == 1700 &&
                          server.at("memory").at("available_after_startup_bytes") == 180 &&
                          server.at("memory").at("kv_capacity_headroom_bytes") == 0 &&
                          server.at("memory").at("planned_slack_bytes") == 100 &&
                          server.at("memory").at("cuda_graph_observed_bytes") == 550,
                      "adaptive KV memory ledger missing");
    failures += check(server.dump().find("must-not-appear") == std::string::npos,
                      "server JSON leaked the API key");
    failures += check(server.at("argv").at(3) == "<redacted>",
                      "server argv did not retain the redaction marker");

    GenerationRequest request;
    request.model          = "qwen3.8-27b";
    request.stream         = false;
    request.max_tokens     = 4096;
    request.max_tokens_set = true;
    request.messages.resize(2);
    request.messages.front().content.push_back(ContentPart{.kind = ContentKind::Image});

    PreparedRequest prepared;
    prepared.prepare_seconds                   = 12.165;
    prepared.enable_thinking                   = false;
    prepared.preserve_thinking                 = true;
    prepared.preserve_thinking_semantic_change = true;
    prepared.sampling.temperature              = 0.6F;
    prepared.sampling.top_p                    = 0.95F;
    prepared.sampling.top_k                    = 20;
    prepared.sampling.min_p                    = 0.0F;
    prepared.sampling.presence_penalty         = 1.0F;
    prepared.sampling.frequency_penalty        = 0.0F;
    prepared.sampling.seed                     = 7632647173703958409ULL;

    request.cache_write             = false;
    const RequestLogContext context = make_request_log_context(
        7, "chatcmpl-test", "openai_chat_completions", request, prepared, 13.25);
    const RequestPreparationLogContext preparing{.id            = 7,
                                                 .protocol      = "openai_chat_completions",
                                                 .body_bytes    = 8192,
                                                 .message_count = 2,
                                                 .tool_count    = 8,
                                                 .parse_seconds = 0.03125};
    const Json preparation =
        Json::parse(format_request_prepare_json("serve-test", 1999, preparing));
    failures += check(preparation.at("event") == "request_prepare" &&
                          preparation.at("request").at("request_id") == 7 &&
                          preparation.at("request").at("body_bytes") == 8192 &&
                          preparation.at("request").at("tool_count") == 8 &&
                          preparation.at("timings_seconds").at("parse") == 0.03125 &&
                          !preparation.at("request").contains("sampling"),
                      "preparation event lost unresolved request shape or parse time");
    failures += check(
        format_request_prepare(preparing) ==
            "[req 7] openai_chat_completions preparing msgs=2 tools=8 body_bytes=8192 parse=31ms",
        "human preparation log mismatch");
    const auto no_client = RequestClientLog::build(httplib::Request{}, request);
    const Json started =
        Json::parse(format_request_start_json("serve-test", 2000, context, no_client));
    failures += check(started.at("request").at("client") == Json{{"headers", Json::object()},
                                                                 {"tool_names", Json::array()},
                                                                 {"system_instruction", nullptr}},
                      "request without client metadata did not log empty values");
    failures += check(started.at("timings_seconds").at("synchronous_prepare") == 13.25 &&
                          format_request_start(context, no_client).find("prepare_sync=13250ms") !=
                              std::string::npos,
                      "submitted request omits completed preparation duration");
    failures += check(started.at("request").at("cache_write") == false,
                      "disposable write policy missing from request log");
    failures +=
        check(started.at("request").at("request_id") == 7, "request id missing from start record");
    failures += check(started.at("request").at("requested_output_tokens") == 4096,
                      "request output budget missing");
    const ninfer::ReasoningLimitStats failed_cap{
        .budget_tokens = 4096, .used_tokens = 4096, .limit_reached = true};
    const Json capped_error =
        Json::parse(format_request_error_json("serve-test", 2000, context, "no replacement room",
                                              RequestFailure::Error, {}, &failed_cap));
    failures += check(capped_error.at("reasoning_limit").at("used_tokens") == 4096,
                      "request error log lost policy accounting");
    failures += check(server.at("server").at("default_thinking_token_budget") == 16384,
                      "startup log lost server default reasoning cap");
    GenerationRequest inherited;
    ServeOptions capped_server;
    capped_server.default_thinking_token_budget = 16384;
    const auto effective = resolve_request_semantics(inherited, capped_server, {});
    PreparedRequest capped_prepared;
    capped_prepared.enable_thinking       = effective.enable_thinking;
    capped_prepared.reasoning_effort      = ninfer::ReasoningEffort::High;
    capped_prepared.thinking_token_budget = effective.thinking_token_budget;
    const auto capped_context             = make_request_log_context(
        8, "chatcmpl-capped", "openai_chat_completions", inherited, capped_prepared, 0.0);
    const auto inherited_log =
        Json::parse(format_request_start_json("serve-test", 2000, capped_context, no_client));
    failures += check(inherited_log.at("request").at("thinking_token_budget") == 16384 &&
                          inherited_log.at("request").at("enable_thinking") == true,
                      "request log did not retain the effective inherited reasoning cap");
    failures += check(started.at("request").at("thinking_token_budget").is_null(),
                      "unlimited reasoning cap missing from resolved request diagnostics");
    failures += check(inherited_log.at("request").at("reasoning_effort") == "high" &&
                          started.at("request").at("reasoning_effort").is_null(),
                      "requested reasoning effort missing or invented");
    failures += check(started.at("request").at("enable_thinking") == false,
                      "resolved thinking mode missing");
    failures += check(started.at("request").at("preserve_thinking") == true &&
                          started.at("request").at("preserve_thinking_semantic_change") == true,
                      "resolved preserve-thinking metadata missing");
    failures += check(started.at("request").at("sampling").at("seed") == 7632647173703958409ULL,
                      "resolved seed missing");
    failures += check(started.at("request").at("sampling").at("p_less") == false,
                      "resolved p_less missing");

    ApiError preparation_error;
    preparation_error.status = 400;
    preparation_error.type   = "invalid_request_error";
    preparation_error.param  = "messages";
    preparation_error.code   = "context_length_exceeded";
    preparation_error.message =
        "prepared prompt has 270000 tokens, exceeding Engine max_context 262144";
    const RequestRejectionLogContext rejected_context =
        make_request_rejection_log_context(8, "anthropic_messages", request, preparation_error);
    const Json rejected =
        Json::parse(format_request_rejected_json("serve-test", 2500, rejected_context));
    failures += check(rejected.at("request").at("cache_write") == false,
                      "disposable write policy missing from rejection log");
    failures +=
        check(rejected.at("event") == "request_rejected" && rejected.at("phase") == "prepare",
              "preparation rejection event or phase mismatch");
    failures += check(rejected.at("request").at("request_id") == 8 &&
                          rejected.at("request").at("media_item_count") == 1 &&
                          rejected.at("request").at("message_count") == 2,
                      "preparation rejection request shape missing");
    failures += check(rejected.at("error").at("status") == 400 &&
                          rejected.at("error").at("code") == "context_length_exceeded" &&
                          rejected.at("error").at("param") == "messages",
                      "preparation rejection API error missing");
    failures +=
        check(format_request_rejected(rejected_context)
                          .find("rejected phase=prepare protocol=anthropic_messages") !=
                      std::string::npos &&
                  format_request_rejected(rejected_context).find("code=context_length_exceeded") !=
                      std::string::npos,
              "human preparation rejection log is incomplete");

    GenerationOutcome outcome;
    outcome.metrics.system_prompt_cache_hit_tokens = 101;
    outcome.prompt_tokens                          = 401;
    outcome.completion_tokens                      = 1024;
    outcome.finish_reason                          = ninfer::FinishReason::OutputLimit;
    outcome.metrics.prepare_seconds                = 0.1234567890123;
    outcome.metrics.ttft_seconds                   = 0.3580246791357;
    outcome.metrics.vision_seconds                 = 0.0;
    outcome.metrics.prefill_seconds                = 0.2345678901234;
    outcome.metrics.decode_seconds                 = 5.3456789012345;
    outcome.metrics.total_seconds                  = 5.7037035803702;
    outcome.metrics.prefix_cache_hit_tokens        = 101;
    outcome.metrics.prefix_reuse_path              = ninfer::PrefixReusePath::RestoreTurnCheckpoint;
    outcome.metrics.speculative_backend            = ninfer::SpeculativeBackend::Mtp;
    outcome.metrics.speculative_draft_window       = 3;
    outcome.metrics.speculative_rounds             = 300;
    outcome.metrics.speculative_draft_tokens       = 900;
    outcome.metrics.speculative_accepted_tokens    = 720;
    outcome.metrics.speculative_fallback_steps     = 2;
    outcome.metrics.speculative_accepted_per_position    = {290, 240, 190};
    outcome.metrics.speculative_live_draft_tokens        = 3;
    outcome.metrics.speculative_p_less_draft_temperature = 0.5F;
    outcome.metrics.speculative_rounds_per_draft         = {0, 0, 0, 300};

    const Json unmeasured =
        Json::parse(format_request_done_json("serve-test", 3000, context, outcome));
    outcome.metrics.longest_kept_prefix_tokens = 398;
    const Json done = Json::parse(format_request_done_json("serve-test", 3000, context, outcome));
    failures += check(done.at("result").at("longest_kept_prefix_tokens") == 398 &&
                          unmeasured.at("result").at("longest_kept_prefix_tokens").is_null(),
                      "longest kept prefix missing from request_done");
    failures += check(done.at("result").at("system_prompt_cache_hit_tokens") == 101 &&
                          format_request_done(context, outcome).find("system_cached=101tok") !=
                              std::string::npos,
                      "system-prefix cache token count missing from request logs");

    failures += check(done.at("request").at("response_id") == "chatcmpl-test" &&
                          done.at("result").at("finish_reason") == "output_limit" &&
                          done.at("result").at("stop_cause") == "length",
                      "request_done must join the client ID to the finish and stop cause");
    for (const auto& [kind, cause] :
         {std::pair{ninfer::StopTokenKind::Eos, "eos"},
          std::pair{ninfer::StopTokenKind::ContentClose, "content_close"},
          std::pair{ninfer::StopTokenKind::Other, "other"}}) {
        GenerationOutcome stopped;
        stopped.finish_reason   = ninfer::FinishReason::StopToken;
        stopped.stop_token_kind = kind;
        const Json record =
            Json::parse(format_request_done_json("serve-test", 3000, context, stopped));
        failures +=
            check(record.at("result").at("finish_reason") == "stop_token" &&
                      record.at("result").at("stop_cause") == cause,
                  "request_done must distinguish token stops without changing finish reason");
    }
    failures += check(done.at("result").at("prompt_tokens") == 401, "prompt tokens missing");
    failures += check(done.at("result").at("computed_prefill_tokens") == 300,
                      "computed prefill tokens missing");
    failures += check(done.at("result").at("prefix_reuse_path") == "restore_turn_checkpoint",
                      "prefix reuse path missing");
    failures += check(done.at("result").at("context_checkpoint").at("restored_tokens") == 0,
                      "turn-checkpoint reuse must not report restored_tokens");
    failures += check(done.at("result").at("context_checkpoint").at("captured_tokens") == 0,
                      "request_done captured_tokens should be 0 without a freeze");
    failures += check(done.at("result").at("reuse_source") == "none",
                      "reuse_source missing from request_done");
    failures += check(done.at("result").at("ignored_qwen_tool_call_names").empty(),
                      "request_done JSON should list no ignored names by default");
    failures += check(format_request_done(context, outcome).find("ignored_tool_calls=") ==
                          std::string::npos,
                      "done line should omit ignored_tool_calls when none were ignored");
    outcome.ignored_qwen_tool_call_names = {"fetch_url"};
    const std::string ignored_done       = format_request_done(context, outcome);
    const std::string ignored_warning    = format_ignored_qwen_tool_call_markup(context, outcome);
    const Json ignored_json =
        Json::parse(format_request_done_json("serve-test", 3001, context, outcome));
    failures += check(ignored_done.find("ignored_tool_calls=fetch_url") != std::string::npos,
                      "done line should include ignored_tool_calls=fetch_url");
    failures += check(ignored_json.at("result").at("ignored_qwen_tool_call_names") ==
                          Json::array({"fetch_url"}),
                      "request_done JSON should list ignored_qwen_tool_call_names");
    failures +=
        check(ignored_warning.find("[req 7] ignored Qwen tool-call markup") != std::string::npos &&
                  ignored_warning.find("names=fetch_url") != std::string::npos &&
                  ignored_warning.find("tools=0") != std::string::npos &&
                  ignored_warning.find("tool_choice=auto") != std::string::npos &&
                  ignored_warning.find("tool_history=no") != std::string::npos,
              "warning should include req id, names=fetch_url, and tools-off shape");

    char live_log_path[] = "/tmp/ninfer-request-log-test-XXXXXX";
    const int log_fd     = mkstemp(live_log_path);
    failures += check(log_fd >= 0, "failed to create temporary request log");
    if (log_fd >= 0) {
        close(log_fd);
        std::ostringstream captured_console;
        std::streambuf* original_cerr = std::cerr.rdbuf(captured_console.rdbuf());
        {
            JsonlRequestLog live_log(live_log_path);
            live_log.write_request_done(context, outcome);
        }
        std::cerr.rdbuf(original_cerr);

        const std::string console = captured_console.str();
        failures += check(console.find("[info] ninfer-serve: [req 7] done") != std::string::npos &&
                              console.find("ignored_tool_calls=fetch_url") != std::string::npos,
                          "live done logger should emit the ignored tool name");
        failures +=
            check(console.find("[warning] ninfer-serve: [req 7] ignored Qwen tool-call markup") !=
                          std::string::npos &&
                      console.find("names=fetch_url tools=0 tool_choice=auto tool_history=no") !=
                          std::string::npos,
                  "live done logger should emit the tools-off warning");

        std::ifstream logged(live_log_path);
        std::string record;
        std::getline(logged, record);
        const Json live_json = Json::parse(record);
        failures += check(live_json.at("event") == "request_done" &&
                              live_json.at("request").at("request_id") == 7 &&
                              live_json.at("result").at("ignored_qwen_tool_call_names") ==
                                  Json::array({"fetch_url"}),
                          "live done logger should persist ignored names in request_done JSONL");
        std::filesystem::remove(live_log_path);
    }
    outcome.ignored_qwen_tool_call_names.clear();
    outcome.metrics.prefix_reuse_source = ninfer::PrefixReuseSource::HostRam;
    const Json ram_hit =
        Json::parse(format_request_done_json("serve-test", 3002, context, outcome));
    failures += check(ram_hit.at("result").at("reuse_source") == "host_ram",
                      "host_ram reuse_source missing");
    outcome.metrics.prefix_reuse_source = ninfer::PrefixReuseSource::HostDisk;
    const Json disk_hit =
        Json::parse(format_request_done_json("serve-test", 3006, context, outcome));
    failures += check(disk_hit.at("result").at("reuse_source") == "host_disk",
                      "host_disk reuse_source missing");
    outcome.metrics.prefix_reuse_source = ninfer::PrefixReuseSource::VramResident;
    const Json vram_hit =
        Json::parse(format_request_done_json("serve-test", 3003, context, outcome));
    failures += check(vram_hit.at("result").at("reuse_source") == "vram_resident",
                      "vram_resident reuse_source missing");
    outcome.metrics.kv_ram_save_seconds       = 0.008;
    outcome.metrics.kv_ram_load_seconds       = 0.014;
    outcome.metrics.queued_seconds            = 0.2;
    outcome.metrics.copy_hold_seconds         = 0.05;
    outcome.metrics.prepare_cpu_seconds       = 0.01;
    outcome.metrics.media_wait_seconds        = 0.02;
    outcome.metrics.media_fetch_seconds       = 0.03;
    outcome.metrics.http_tail_seconds         = 0.004;
    outcome.metrics.recovery.cycle_exclusions = 4;
    outcome.metrics.prefill_phases            = {.host_engram_seconds   = 0.021,
                                                 .encoder_seconds       = 0.11,
                                                 .tail_seconds          = 0.042,
                                                 .helper_wait_seconds   = 0.013,
                                                 .helper_settle_seconds = 0.099};
    const Json ram_done =
        Json::parse(format_request_done_json("serve-test", 3004, context, outcome));
    failures += check(!ram_done.at("result").contains("kv_ram_capacity_bytes") &&
                          !ram_done.at("result").contains("kv_ram_used_bytes") &&
                          !ram_done.at("result").contains("kv_ram_captures") &&
                          ram_done.at("timings_seconds").at("kv_ram_save") == 0.008 &&
                          ram_done.at("timings_seconds").at("kv_ram_load") == 0.014 &&
                          ram_done.at("timings_seconds").at("queued") == 0.2 &&
                          ram_done.at("timings_seconds").at("copy_hold") == 0.05 &&
                          ram_done.at("timings_seconds").at("prepare_cpu") == 0.01 &&
                          ram_done.at("timings_seconds").at("media_wait") == 0.02 &&
                          ram_done.at("timings_seconds").at("media_fetch") == 0.03 &&
                          ram_done.at("timings_seconds").at("http_tail") == 0.004 &&
                          ram_done.at("recovery").at("cycle_exclusions") == 4,
                      "request_done JSON still carries process KV or dropped phase clocks");
    failures += check(ram_done.at("prefill_phases_seconds") == Json{{"host_engram", 0.021},
                                                                    {"full_forward", 0.0},
                                                                    {"encoder", 0.11},
                                                                    {"tail", 0.042},
                                                                    {"helper_wait", 0.013},
                                                                    {"helper_settle", 0.099}},
                      "replay phase attribution missing from request_done");
    outcome.metrics.kv_disk_save_seconds = 0.005;
    outcome.metrics.kv_disk_load_seconds = 0.009;
    outcome.metrics.kv_disk_h2d_seconds  = 0.012;
    const Json disk_done =
        Json::parse(format_request_done_json("serve-test", 3007, context, outcome));
    failures += check(!disk_done.at("result").contains("kv_disk_capacity_bytes") &&
                          !disk_done.at("result").contains("kv_disk_used_bytes") &&
                          disk_done.at("timings_seconds").at("kv_disk_save") == 0.005 &&
                          disk_done.at("timings_seconds").at("kv_disk_load") == 0.009 &&
                          disk_done.at("timings_seconds").at("kv_disk_h2d") == 0.012,
                      "request_done JSON omitted this request's disk copy time");
    const std::string human_done = format_request_done(context, outcome);
    failures += check(human_done.find("kv-disk=") == std::string::npos &&
                          human_done.find("kv-ram=") == std::string::npos &&
                          human_done.find("kv_ram_save=8ms") != std::string::npos &&
                          human_done.find("kv_ram_load=14ms") != std::string::npos &&
                          human_done.find("kv_disk_h2d=12ms") != std::string::npos,
                      "human request log still prints process KV occupancy");
    outcome.metrics.prefix_reuse_path = ninfer::PrefixReusePath::RestoreResponseCheckpoint;
    const Json response_restore =
        Json::parse(format_request_done_json("serve-test", 3001, context, outcome));
    failures += check(response_restore.at("result").at("prefix_reuse_path") ==
                          "restore_response_checkpoint",
                      "response checkpoint reuse path missing");
    failures +=
        check(format_request_done(context, outcome).find("reuse=restore_response_checkpoint") !=
                  std::string::npos,
              "human request log omits response checkpoint reuse path");
    outcome.metrics.prefix_reuse_path       = ninfer::PrefixReusePath::RestoreContextCheckpoint;
    outcome.metrics.prefix_cache_hit_tokens = 36864;
    outcome.metrics.restored_context_checkpoint_tokens = 36864;
    outcome.metrics.captured_context_checkpoint_tokens = 0;
    const Json context_restore =
        Json::parse(format_request_done_json("serve-test", 3005, context, outcome));
    failures +=
        check(context_restore.at("result").at("prefix_reuse_path") == "restore_context_checkpoint",
              "context checkpoint reuse path missing");
    failures +=
        check(format_request_done(context, outcome).find("reuse=restore_context_checkpoint") !=
                  std::string::npos,
              "human request log omits context checkpoint reuse path");
    failures += check(context_restore.at("result").at("prefix_cache_hit_tokens") == 36864,
                      "request_done cache tokens should stay the full reused prefix");
    failures +=
        check(context_restore.at("result").at("context_checkpoint").at("restored_tokens") == 36864,
              "request_done restored_tokens should be the restored head frontier");
    failures +=
        check(context_restore.at("result").at("context_checkpoint").at("captured_tokens") == 0,
              "request_done captured_tokens should be 0 without a freeze");
    outcome.metrics.prefix_reuse_path       = ninfer::PrefixReusePath::RestoreTurnRollback;
    outcome.metrics.prefix_cache_hit_tokens = 1000;
    outcome.metrics.restored_context_checkpoint_tokens = 1000;
    outcome.metrics.captured_context_checkpoint_tokens = 0;
    const Json rollback_restore =
        Json::parse(format_request_done_json("serve-test", 3006, context, outcome));
    failures +=
        check(rollback_restore.at("result").at("prefix_reuse_path") == "restore_turn_rollback",
              "turn-rollback reuse path missing");
    failures += check(format_request_done(context, outcome).find("reuse=restore_turn_rollback") !=
                          std::string::npos,
                      "human request log omits turn-rollback reuse path");
    outcome.metrics.prefix_reuse_path       = ninfer::PrefixReusePath::RestoreContextCheckpoint;
    outcome.metrics.prefix_cache_hit_tokens = 36864;
    outcome.metrics.restored_context_checkpoint_tokens = 36864;
    outcome.metrics.captured_context_checkpoint_tokens = 0;
    failures += check(
        context_restore.at("result").at("prefix_cache_hit_tokens").get<int>() ==
            context_restore.at("result").at("context_checkpoint").at("restored_tokens").get<int>(),
        "request_done restored_tokens is the restored head frontier");
    failures +=
        check(format_request_done(context, outcome).find("cache=36864") != std::string::npos &&
                  format_request_done(context, outcome).find("context_ckpt=restored:36864") !=
                      std::string::npos &&
                  format_request_done(context, outcome).find("captured:") == std::string::npos,
              "human request log omits restore-only restored: frontier");
    outcome.metrics.prefix_cache_hit_tokens            = 0;
    outcome.metrics.restored_context_checkpoint_tokens = 0;
    outcome.metrics.captured_context_checkpoint_tokens = 24576;
    const Json context_made =
        Json::parse(format_request_done_json("serve-test", 3006, context, outcome));
    failures +=
        check(context_made.at("result").at("context_checkpoint").at("captured_tokens") == 24576,
              "request_done omitted captured context-checkpoint tokens");
    failures += check(context_made.at("result").at("context_checkpoint").at("restored_tokens") == 0,
                      "freeze-only request_done restored_tokens should be 0");
    failures += check(format_request_done(context, outcome).find("context_ckpt=captured:24576") !=
                              std::string::npos &&
                          format_request_done(context, outcome).find("context_ckpt=restored:") ==
                              std::string::npos,
                      "human request log omits freeze-only captured:");
    outcome.metrics.prefix_cache_hit_tokens            = 36864;
    outcome.metrics.restored_context_checkpoint_tokens = 36864;
    outcome.metrics.captured_context_checkpoint_tokens = 102400;
    const Json context_both =
        Json::parse(format_request_done_json("serve-test", 3007, context, outcome));
    failures +=
        check(context_both.at("result").at("context_checkpoint").at("restored_tokens") == 36864,
              "combined request_done restored_tokens");
    failures +=
        check(context_both.at("result").at("context_checkpoint").at("captured_tokens") == 102400,
              "combined request_done captured_tokens");
    failures += check(context_both.at("result").at("prefix_cache_hit_tokens") == 36864,
                      "combined request_done cache tokens stay the full reused prefix");
    failures += check(
        format_request_done(context, outcome).find("context_ckpt=restored:36864,captured:102400") !=
            std::string::npos,
        "human request log omits combined restored/captured frontiers");
    failures += check(ninfer::product::format_context_checkpoint_frontiers(0, 0, ' ').empty(),
                      "CLI/serve frontier formatter empty when both are 0");
    failures +=
        check(ninfer::product::format_context_checkpoint_frontiers(0, 0, ' ', "none") == "none",
              "CLI frontier formatter prints none when both are 0");
    failures += check(ninfer::product::format_context_checkpoint_frontiers(36864, 0, ' ') ==
                          "restored:36864",
                      "CLI restore-only is space-separated restored:");
    failures += check(ninfer::product::format_context_checkpoint_frontiers(0, 24576, ' ') ==
                          "captured:24576",
                      "CLI freeze-only is space-separated captured:");
    failures += check(ninfer::product::format_context_checkpoint_frontiers(36864, 102400, ' ') ==
                          "restored:36864 captured:102400",
                      "CLI combined restored/captured is space-separated");
    failures += check(ninfer::product::format_context_checkpoint_frontiers(36864, 102400, ',') ==
                          "restored:36864,captured:102400",
                      "serve combined restored/captured is comma-separated");
    failures += check(done.at("timings_seconds").at("decode").get<double>() ==
                          outcome.metrics.decode_seconds,
                      "decode time lost precision");
    failures +=
        check(done.at("timings_seconds").at("ttft").get<double>() == outcome.metrics.ttft_seconds,
              "TTFT missing or lost precision");
    failures += check(done.at("speculative").at("backend") == "mtp", "speculative backend missing");
    failures +=
        check(done.at("speculative").at("draft_window") == 3, "speculative draft window missing");
    failures += check(done.at("speculative").at("fallback_steps") == 2,
                      "speculative fallback count missing");
    failures +=
        check(done.at("speculative").at("accepted_per_position") == Json::array({290, 240, 190}),
              "speculative position counts missing");
    failures += check(done.at("speculative").at("live_draft_tokens") == 3,
                      "speculative live draft tokens missing");
    failures += check(done.at("speculative").at("p_less_draft_temperature") == 0.5,
                      "speculative p-less draft temperature missing");
    failures += check(done.at("speculative").at("rounds_per_draft") == Json::array({0, 0, 0, 300}),
                      "speculative rounds_per_draft missing");

    const Json error = Json::parse(format_request_error_json(
        "serve-test", 4000, context, "generation failed", RequestFailure::Error, {}));
    failures += check(error.at("event") == "request_error", "request error event mismatch");
    failures += check(error.at("error").at("message") == "generation failed",
                      "request error message missing");
    ninfer::RecoveryEvent cycle_recovery;
    cycle_recovery.kind                     = ninfer::RecoveryEventKind::CycleExclusion;
    cycle_recovery.cause                    = "reasoning_cycle";
    cycle_recovery.cycle_exclusions         = 4;
    cycle_recovery.attempt_cycle_exclusions = 2;
    cycle_recovery.exclusion_positions      = {100, 0, 0};
    cycle_recovery.generated_tokens         = 128;
    cycle_recovery.remaining_tokens         = 8000;
    const Json recovery_line =
        Json::parse(format_recovery_event_json("serve-test", 4100, 7, cycle_recovery));
    failures += check(recovery_line.at("event") == "recovery" &&
                          recovery_line.at("request").at("id") == 7 &&
                          recovery_line.at("kind") == "cycle_exclusion" &&
                          recovery_line.at("cause") == "reasoning_cycle" &&
                          recovery_line.at("cycle_exclusions") == 4 &&
                          recovery_line.at("attempt_cycle_exclusions") == 2 &&
                          recovery_line.at("exclusion_positions") == Json::array({100, 0, 0}),
                      "recovery event JSON mismatch");

    cycle_recovery.kind            = ninfer::RecoveryEventKind::RetryStarted;
    cycle_recovery.enable_thinking = false;
    cycle_recovery.sampling        = ninfer::ResolvedSamplingParameters{.temperature       = 1.5F,
                                                                        .top_k             = 0,
                                                                        .top_p             = 1.0F,
                                                                        .min_p             = 0.0F,
                                                                        .presence_penalty  = 0.0F,
                                                                        .frequency_penalty = 0.0F,
                                                                        .seed              = 20261020,
                                                                        .p_less            = false};
    const Json retry_line =
        Json::parse(format_recovery_event_json("serve-test", 4101, 7, cycle_recovery));
    failures += check(retry_line.at("sampling") == Json{{"temperature", 1.5},
                                                        {"top_k", 0},
                                                        {"top_p", 1.0},
                                                        {"min_p", 0.0},
                                                        {"presence_penalty", 0.0},
                                                        {"frequency_penalty", 0.0},
                                                        {"seed", 20261020},
                                                        {"p_less", false}},
                      "retry sampling log loses the actual profile");
    failures += check(retry_line.at("enable_thinking") == false,
                      "retry log loses native non-thinking mode");
    failures +=
        check(format_recovery_event(7, cycle_recovery)
                      .find("p_less=0 temperature=1.5 top_k=0 top_p=1 min_p=0 presence_penalty=0 "
                            "frequency_penalty=0 seed=20261020") != std::string::npos,
              "console retry log loses the actual profile");

    ninfer::RecoveryEvent tool_rejection{.kind = ninfer::RecoveryEventKind::ToolGrammar};
    tool_rejection.tool_grammar =
        ninfer::ToolGrammarDiagnostic{.cause             = ninfer::ToolGrammarIssue::SchemaInvalid,
                                      .tool              = "check",
                                      .parameter         = "action",
                                      .detail            = "decoded string fails pattern",
                                      .byte_offset       = 133,
                                      .excerpt_offset    = 101,
                                      .excerpt           = "argument\ntext",
                                      .token_ids         = {4, 17},
                                      .token_text        = {"\\", "\n"},
                                      .source            = ninfer::ToolTokenSource::Correction,
                                      .mask_admitted     = true,
                                      .attempt           = 2,
                                      .outcome           = "retried",
                                      .retry_disposition = ninfer::ToolRetryDisposition::Replaced};
    const auto tool_json =
        Json::parse(format_recovery_event_json("serve-test", 4102, 7, tool_rejection));
    const auto console                     = format_recovery_event(7, tool_rejection);
    constexpr std::string_view tool_prefix = "[req 7] tool_grammar ";
    const auto fields =
        Json{{"cause", "schema_invalid"},   {"tool", "check"},
             {"parameter", "action"},       {"error", "decoded string fails pattern"},
             {"byte_offset", 133},          {"excerpt_offset", 101},
             {"excerpt", "argument\ntext"}, {"token_ids", {4, 17}},
             {"token_text", {"\\", "\n"}},  {"source", "dspark_correction"},
             {"mask_admitted", true},       {"attempt", 2},
             {"outcome", "retried"},        {"retry_disposition", "replaced"}};
    failures += check(console.starts_with(tool_prefix) && console.find('\n') == std::string::npos &&
                          Json::parse(console.substr(tool_prefix.size())) == fields,
                      "console tool grammar diagnostic is one bounded, structured record");
    failures +=
        check(tool_json.at("event") == "tool_grammar" && tool_json.at("request").at("id") == 7,
              "JSONL tool grammar diagnostic has its own request event");
    for (const auto& [key, value] : fields.items()) {
        failures +=
            check(tool_json.at(key) == value, "JSONL tool grammar diagnostic field: " + key);
    }

    failures +=
        check(format_request_start(context, no_client).find("thinking=off") != std::string::npos,
              "human request log omits resolved thinking mode");
    failures += check(format_request_start(context, no_client).find("preserve_thinking=on") !=
                          std::string::npos,
                      "human request log omits preserve-thinking mode");
    failures += check(format_request_done(context, outcome).find("reuse_source=vram_resident") !=
                          std::string::npos,
                      "human request log omits reuse_source");
    failures +=
        check(format_request_start(context, no_client).find("submitted") != std::string::npos,
              "human request log mislabels a submitted request");

    ThroughputReport throughput;
    throughput.interval_seconds                = 2.0;
    throughput.computed_prefill_tokens         = 100;
    throughput.committed_decode_tokens         = 40;
    throughput.decode_rounds                   = 10;
    throughput.decode_row_rounds               = 18;
    throughput.scheduler.running_requests      = 2;
    throughput.scheduler.prefilling_requests   = 1;
    throughput.scheduler.decode_ready_requests = 1;
    throughput.scheduler.waiting_requests      = 3;
    const std::string human_throughput         = format_throughput(throughput);
    failures += check(human_throughput.find("prefill=50.0tok/s") != std::string::npos &&
                          human_throughput.find("decode=20.0tok/s") != std::string::npos &&
                          human_throughput.find("avg_decode_batch=1.80") != std::string::npos &&
                          human_throughput.find("ram_captures=") == std::string::npos &&
                          human_throughput.find("kv-ram=") == std::string::npos,
                      "human throughput report mismatch");
    failures += check(format_kv_ram_size(1024ULL * 1024ULL, false) == "1 MiB" &&
                          format_kv_ram_size(1024ULL * 1024ULL, true) == "1048576 B" &&
                          format_kv_ram_size(1536ULL * 1024ULL, false) == "1.5 MiB",
                      "KV RAM human size is not MiB by default with exact bytes available");
    ninfer::MemorySummary ram_off;
    failures +=
        check(format_kv_ram_occupancy(ram_off) == "off", "disabled KV RAM occupancy is not off");
    ThroughputReport ram_throughput          = throughput;
    ram_throughput.kv_ram_capacity_bytes     = 1024ULL * 1024ULL;
    ram_throughput.kv_ram_used_bytes         = 512ULL * 1024ULL;
    ram_throughput.kv_ram_entry_count        = 2;
    ram_throughput.scheduler.kv_ram_captures = 3;
    ram_throughput.scheduler.kv_ram_restores = 1;
    ram_throughput.kv_ram_save_seconds       = 0.008;
    ram_throughput.kv_ram_load_seconds       = 0.014;
    const std::string human_ram_throughput   = format_throughput(ram_throughput);
    failures +=
        check(human_ram_throughput.find("kv-ram=0.5 MiB n=2 restores=1") != std::string::npos &&
                  human_ram_throughput.find("evicts=0 drops=0") != std::string::npos &&
                  human_ram_throughput.find("save=8ms load=14ms") != std::string::npos &&
                  human_ram_throughput.find("ram_captures=") == std::string::npos,
              "human RAM throughput occupancy mismatch");
    ram_throughput.kv_disk_capacity_bytes                  = 2ULL * 1024ULL * 1024ULL;
    ram_throughput.kv_disk_used_bytes                      = 1024ULL * 1024ULL;
    ram_throughput.kv_disk_entry_count                     = 1;
    ram_throughput.scheduler.kv_disk_restores              = 4;
    ram_throughput.kv_disk_save_seconds                    = 0.005;
    ram_throughput.kv_disk_load_seconds                    = 0.009;
    ram_throughput.kv_disk_h2d_seconds                     = 0.012;
    ram_throughput.scheduler.gpu_kv_main_capacity_pages    = 128;
    ram_throughput.scheduler.gpu_kv_main_entitled_pages    = 40;
    ram_throughput.scheduler.kv_cache_fallbacks            = 2;
    ram_throughput.scheduler.kv_disk_spill_active          = true;
    ram_throughput.scheduler.kv_disk_defrag_active         = true;
    ram_throughput.scheduler.kv_disk_storage_bytes         = 8388608;
    ram_throughput.scheduler.kv_disk_restore_active        = true;
    ram_throughput.scheduler.kv_disk_pending_jobs          = 3;
    ram_throughput.scheduler.kv_disk_spill_elapsed_seconds = 12.165;
    ram_throughput.kv_disk_save_seconds                    = 12.165;
    const std::string human_disk_throughput                = format_throughput(ram_throughput);
    failures +=
        check(human_disk_throughput.find(
                  "spill_completed=12165ms load=9ms storage=8.0MiB work=spill,defrag,restore "
                  "pending=3 spill_age=12.2s") != std::string::npos,
              "human disk log hides background work or mislabels completed spill time");
    const auto disk_json = Json::parse(format_throughput_json("serve-test", 5001, ram_throughput));
    failures += check(disk_json.at("scheduler").at("kv_disk_spill_active") == true &&
                          disk_json.at("scheduler").at("kv_disk_defrag_active") == true &&
                          disk_json.at("scheduler").at("kv_disk_storage_bytes") == 8388608 &&
                          disk_json.at("scheduler").at("kv_disk_restore_active") == true &&
                          disk_json.at("scheduler").at("kv_disk_pending_jobs") == 3 &&
                          disk_json.at("scheduler").at("kv_disk_spill_elapsed_seconds") == 12.165,
                      "throughput JSON lost active disk work");
    auto idle_disk      = ram_throughput;
    idle_disk.scheduler = {};
    failures +=
        check(format_throughput(idle_disk).find("work=idle pending=0") != std::string::npos &&
                  format_throughput(idle_disk).find("spill_age=") == std::string::npos,
              "idle disk log reports an active spill");
    failures +=
        check(human_disk_throughput.find("kv-disk=1 MiB n=1 restores=4") != std::string::npos,
              "human throughput omits KV disk occupancy");
    failures += check(human_disk_throughput.find("drops=0 spill_completed=") != std::string::npos,
                      "human throughput prints drop causes without drops");
    {
        ThroughputReport dropped                        = ram_throughput;
        dropped.scheduler.kv_disk_drops                 = 3;
        dropped.scheduler.kv_disk_drop_reasons[static_cast<std::size_t>(
            ninfer::KvDiskDropReason::SpillNoCapacity)] = 2;
        dropped.scheduler.kv_disk_drop_reasons[static_cast<std::size_t>(
            ninfer::KvDiskDropReason::ReclaimUnsaved)]  = 1;
        failures += check(format_throughput(dropped).find(
                              "drops=3 (spill_no_capacity:2,reclaim_unsaved:1) spill_completed=") !=
                              std::string::npos,
                          "human throughput omits KV disk drop causes");
        const Json dropped_json = Json::parse(format_throughput_json("serve-test", 5002, dropped));
        failures += check(dropped_json.at("scheduler").at("kv_disk_drop_reasons") ==
                              Json{{"spill_no_capacity", 2}, {"reclaim_unsaved", 1}},
                          "throughput JSON omits KV disk drop causes");
    }
    const Json ram_throughput_json =
        Json::parse(format_throughput_json("serve-test", 5001, ram_throughput));
    failures +=
        check(ram_throughput_json.at("scheduler").at("kv_ram_capacity_bytes") == 1048576 &&
                  ram_throughput_json.at("scheduler").at("kv_ram_used_bytes") == 524288 &&
                  ram_throughput_json.at("scheduler").at("kv_ram_entry_count") == 2 &&
                  ram_throughput_json.at("scheduler").at("kv_ram_captures") == 3 &&
                  ram_throughput_json.at("scheduler").at("kv_ram_restores") == 1 &&
                  ram_throughput_json.at("timings_seconds").at("kv_ram_save") == 0.008 &&
                  ram_throughput_json.at("timings_seconds").at("kv_ram_load") == 0.014 &&
                  ram_throughput_json.at("timings_seconds").at("kv_disk_h2d") == 0.012 &&
                  ram_throughput_json.at("scheduler").at("gpu_kv_main_capacity_pages") == 128 &&
                  ram_throughput_json.at("scheduler").at("gpu_kv_main_entitled_pages") == 40 &&
                  ram_throughput_json.at("scheduler").at("kv_cache_fallbacks") == 2,
              "enabled KV RAM occupancy missing from throughput JSON");
    const Json throughput_json =
        Json::parse(format_throughput_json("serve-test", 5000, throughput));
    failures += check(throughput_json.at("event") == "throughput", "throughput event mismatch");
    failures += check(throughput_json.at("tokens").at("computed_prefill") == 100 &&
                          throughput_json.at("tokens").at("committed_decode") == 40,
                      "throughput token deltas mismatch");
    failures += check(throughput_json.at("decode_batch").at("average_size") == 1.8,
                      "throughput batch average mismatch");
    failures += check(throughput_json.at("scheduler").at("kv_ram_captures") == 0 &&
                          throughput_json.at("scheduler").at("kv_ram_restores") == 0 &&
                          throughput_json.at("scheduler").at("kv_ram_evictions") == 0 &&
                          throughput_json.at("scheduler").at("kv_ram_drops") == 0 &&
                          throughput_json.at("scheduler").at("kv_ram_capacity_bytes") == 0 &&
                          throughput_json.at("scheduler").at("kv_ram_used_bytes") == 0 &&
                          throughput_json.at("scheduler").at("kv_ram_entry_count") == 0,
                      "throughput scheduler RAM counters missing");

    const std::string console_prefix =
        format_console_log_prefix(std::chrono::system_clock::time_point{}, ConsoleLogLevel::Info);
    failures += check(console_prefix.starts_with('[') &&
                          console_prefix.ends_with("] [info] ninfer-serve: "),
                      "console log prefix mismatch");

    const std::filesystem::path log_path =
        std::filesystem::temp_directory_path() /
        ("ninfer-request-log-test-" + std::to_string(static_cast<long long>(::getpid())) +
         ".jsonl");
    std::filesystem::remove(log_path);
    {
        JsonlRequestLog writer(log_path.string());
        writer.write_request_prepare(preparing);
        writer.write_request_start(context, httplib::Request{}, request);
    }
    {
        JsonlRequestLog writer(log_path.string());
        writer.write_request_rejected(rejected_context);
        writer.write_request_error(context, "\xff", RequestFailure::Error, {});
        writer.write_request_error(context, "generation failed", RequestFailure::Error, {});
    }
    std::ifstream input(log_path);
    std::string preparation_line;
    std::string first_line;
    std::string second_line;
    std::string third_line;
    std::string extra_line;
    std::getline(input, preparation_line);
    failures += check(!preparation_line.empty() &&
                          Json::parse(preparation_line).at("event") == "request_prepare",
                      "preparation event was not flushed before request start");
    std::getline(input, first_line);
    std::getline(input, second_line);
    std::getline(input, third_line);
    std::getline(input, extra_line);
    failures += check(!first_line.empty() && !second_line.empty() && !third_line.empty() &&
                          extra_line.empty(),
                      "JSONL writer did not append exactly one flushed line per event");
    if (!first_line.empty() && !second_line.empty() && !third_line.empty()) {
        failures += check(Json::parse(first_line).at("event") == "request_start",
                          "first appended event mismatch");
        failures += check(Json::parse(second_line).at("event") == "request_rejected",
                          "second appended event mismatch");
        const Json terminal = Json::parse(third_line);
        failures += check(terminal.at("event") == "request_error" &&
                              terminal.at("error").at("message") == "generation failed",
                          "a serialization failure prevented the next request error log");
    }
    input.close();
    std::filesystem::remove(log_path);

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
