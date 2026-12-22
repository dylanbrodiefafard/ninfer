#include "serve/metrics.h"

#include "runtime/engine/recovery_prefill.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <cstdlib>
#include <iostream>
#include <locale>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>

namespace {

using ninfer::serve::GenerationObservation;
using ninfer::serve::GenerationOutcome;
using ninfer::serve::GenerationResult;
using ninfer::serve::MetricsProtocol;
using ninfer::serve::ScrapeInputs;
using ninfer::serve::ServeMetrics;
using ninfer::serve::kMetricFamilies;
using ninfer::serve::kMetricFamilyCount;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

bool contains(const std::string& text, const std::string& needle) {
    return text.find(needle) != std::string::npos;
}

std::string between(const std::string& text, const std::string& start, const std::string& end) {
    const auto at = text.find(start);
    if (at == std::string::npos) { return {}; }
    const auto from = at + start.size();
    const auto stop = text.find(end, from);
    if (stop == std::string::npos) { return {}; }
    return text.substr(from, stop - from);
}

struct CommaDecimal : std::numpunct<char> {
protected:
    char do_decimal_point() const override { return ','; }

    char do_thousands_sep() const override { return '.'; }

    std::string do_grouping() const override { return "\3"; }
};

GenerationOutcome success_outcome() {
    GenerationOutcome outcome;
    outcome.prompt_tokens     = 128;
    outcome.completion_tokens = 9;
    outcome.reasoning_tokens  = 0;
    outcome.finish_reason     = ninfer::FinishReason::StopToken;
    outcome.tool_calls.resize(2);
    outcome.metrics.speculative_backend               = ninfer::SpeculativeBackend::Mtp;
    outcome.metrics.speculative_accepted_tokens       = 6;
    outcome.metrics.speculative_draft_tokens          = 12;
    outcome.metrics.speculative_rounds                = 3;
    outcome.metrics.prefix_cache_hit_tokens           = 40;
    outcome.metrics.prefix_reuse_path                 = ninfer::PrefixReusePath::AppendAtFrontier;
    outcome.metrics.prefix_reuse_source               = ninfer::PrefixReuseSource::HostRam;
    outcome.metrics.recovery.cycle_exclusions         = 4;
    outcome.metrics.recovery.framing_repairs          = 1;
    outcome.metrics.recovery.discarded_content_tokens = 570;
    outcome.metrics.queued_seconds                    = 0.2;
    outcome.metrics.copy_hold_seconds                 = 0.05;
    outcome.metrics.decode_seconds                    = 1.0;
    outcome.metrics.ttft_seconds                      = 0.3;
    outcome.metrics.total_seconds                     = 1.4;
    outcome.metrics.prefill_seconds                   = 0.1;
    return outcome;
}

} // namespace

int main() {
    int failures = 0;
    ServeMetrics metrics;
    const std::locale& classic = std::locale::classic();
    std::locale::global(std::locale(classic, new CommaDecimal));

    ninfer::LoadSummary load;
    load.target     = "qwen3.8-27b";
    load.model_id   = "id \"quoted\"\nline";
    load.weights_id = "weights";
    ninfer::serve::ServeOptions options;
    options.speculative.backend = ninfer::SpeculativeBackend::Mtp;
    metrics.attach(options, load, {}, "id \"quoted\"\nline", "13.1", "13.1");

    ScrapeInputs inputs;
    inputs.stats.kv_ram_system_prompt_limit      = 4;
    inputs.stats.kv_ram_system_prompt_entries    = 2;
    inputs.stats.kv_ram_system_prompt_used_bytes = 2048;
    inputs.stats.kv_ram_system_prompt_restores   = 7;
    inputs.stats.kv_ram_system_prompt_evictions  = 3;
    inputs.stats.kv_ram_used_bytes               = 4096;
    inputs.stats.kv_execution_window_tokens      = 8192;
    inputs.stats.kv_growth_blocked_requests      = 2;
    inputs.stats.kv_suspended_requests           = 3;
    inputs.stats.kv_window_extensions            = 17;
    inputs.stats.kv_live_suspensions             = 11;
    inputs.stats.kv_live_resumes                 = 8;

    inputs.stats.kv_disk_spill_active          = true;
    inputs.stats.kv_disk_defrag_active         = true;
    inputs.stats.kv_disk_storage_bytes         = 8388608;
    inputs.stats.kv_disk_restore_active        = true;
    inputs.stats.kv_disk_pending_jobs          = 3;
    inputs.stats.kv_disk_spill_elapsed_seconds = 12.165;
    const auto snapshot                        = metrics.snapshot(inputs);
    const std::string text                     = snapshot.prometheus_text();
    failures += check(contains(text, "ninfer_kv_execution_window_tokens 8192\n") &&
                          contains(text, "ninfer_kv_growth_blocked_requests 2\n") &&
                          contains(text, "ninfer_kv_suspended_requests 3\n") &&
                          contains(text, "ninfer_kv_window_extensions_total 17\n") &&
                          contains(text, "ninfer_kv_live_suspensions_total 11\n") &&
                          contains(text, "ninfer_kv_live_resumes_total 8\n"),
                      "Prometheus lost live execution occupancy or lifetime counters");
    failures += check(contains(text, "ninfer_kv_disk_spill_active 1\n") &&
                          contains(text, "ninfer_kv_disk_defrag_active 1\n") &&
                          contains(text, "ninfer_kv_disk_storage_bytes 8388608\n") &&
                          contains(text, "ninfer_kv_disk_restore_active 1\n") &&
                          contains(text, "ninfer_kv_disk_pending_jobs 3\n") &&
                          contains(text, "ninfer_kv_disk_spill_elapsed_seconds 12.165\n"),
                      "Prometheus snapshot lost active disk work");

    failures +=
        check(text.find("# HELP ninfer_engine_info ") != std::string::npos &&
                  text.find("# HELP ninfer_engine_info ") < text.find("# TYPE ninfer_engine_info "),
              "HELP does not precede TYPE");
    failures += check(contains(text, "le=\"+Inf\""), "histogram is missing +Inf");
    failures += check(contains(text, "le=\"0.005\""), "histogram bound is not locale-independent");
    failures += check(contains(text, "model_id=\"id \\\"quoted\\\"\\nline\""),
                      "label escaping dropped quote or newline");
    failures += check(text.find(',') == std::string::npos || contains(text, "le=\"0.005\""),
                      "locale changed a histogram bound");
    const auto sum_at = text.find("ninfer_generation_phase_seconds_sum");
    failures += check(sum_at != std::string::npos && text.find(',', sum_at) != sum_at,
                      "phase histogram sum is missing");

    failures += check(contains(text, "ninfer_kv_ram_system_prompt_limit 4\n") &&
                          contains(text, "ninfer_kv_ram_system_prompt_entries 2\n") &&
                          contains(text, "ninfer_kv_ram_system_prompt_used_bytes 2048\n") &&
                          contains(text, "ninfer_kv_ram_system_prompt_restores_total 7\n") &&
                          contains(text, "ninfer_kv_ram_system_prompt_evictions_total 3\n"),
                      "system prefix occupancy/LRU counters were lost");
    inputs.stats.kv_cache_fallbacks   = 10;
    const std::string first           = metrics.snapshot(inputs).prometheus_text();
    inputs.stats.kv_cache_fallbacks   = 20;
    inputs.stats.kv_window_extensions = 19;
    const std::string second          = metrics.snapshot(inputs).prometheus_text();
    failures += check(contains(second, "ninfer_kv_cache_fallbacks_total 20\n") &&
                          !contains(second, "ninfer_kv_cache_fallbacks_total 30"),
                      "absolute counter accumulated across scrapes");
    failures += check(contains(first, "ninfer_kv_cache_fallbacks_total 10\n"),
                      "first absolute counter scrape lost its value");
    failures += check(contains(first, "ninfer_kv_window_extensions_total 17\n") &&
                          contains(second, "ninfer_kv_window_extensions_total 19\n") &&
                          !contains(second, "ninfer_kv_window_extensions_total 36\n"),
                      "window-extension absolute counter accumulated across scrapes");

    inputs.stats.expert_helper_faults = {
        {.card = "0000:03:00.0", .nonfinite_rounds = 0, .out_of_range_rounds = 0},
        {.card                = "0000:16:00.0",
         .nonfinite_rounds    = 1,
         .out_of_range_rounds = 0,
         .damaged_records     = 2,
         .transient_reads     = 1,
         .rechecked_parts     = 17}};
    auto& engram                    = inputs.stats.engram.emplace();
    engram.resident_rows            = 20;
    engram.cached_rows              = 10;
    engram.disk_rows                = 3;
    engram.disk_read_bytes          = 8192;
    engram.disk_read_batch.bins[8]  = 1;
    engram.disk_read_batch.bins[9]  = 1;
    engram.disk_read_batch.bins[18] = 1; // over 5 s, up to 10 s
    engram.disk_read_batch.sum_ns   = 7'003'000'000;
    engram.round_gather.bins[9]     = 1;
    engram.round_gather.sum_ns      = 2'000'000;
    failures += check(!contains(text, "ninfer_engram_") &&
                          !contains(metrics.snapshot(inputs).prometheus_text(),
                                    "ninfer_expert_helper_decode_host_join_phase_seconds"),
                      "target-specific series leaked onto an unsupported execution path");
    auto& join                   = engram.round_helper_join.emplace();
    join.bins[10]                = 1;
    join.sum_ns                  = 4'000'000;
    const auto deepseek_snapshot = metrics.snapshot(inputs);
    const std::string deepseek   = deepseek_snapshot.prometheus_text();
    const auto deepseek_json     = nlohmann::json::parse(deepseek_snapshot.json());
    failures += check(deepseek_json["expert_helper_decode_host_join_phase_seconds"] ==
                          nlohmann::json{{"count", 1}, {"sum", 0.004}},
                      "helper host join phase lost its JSON summary");
    failures += check(
        contains(deepseek, "# HELP ninfer_expert_helper_decode_host_join_phase_seconds "
                           "Host wall time from DeepSeek helper-set finish entry until the "
                           "last helper join check returns, excluding later mailbox finishes and "
                           "the final device bind. Observed for decode or verification after "
                           "helper-set finish succeeds.\n"),
        "helper host join HELP lost the timer or observation boundary");
    failures += check(
        contains(deepseek, "ninfer_engram_row_lookups_total{outcome=\"ram_hot\"} 20\n") &&
            contains(deepseek, "ninfer_engram_row_lookups_total{outcome=\"row_cache\"} 10\n") &&
            contains(deepseek, "ninfer_engram_row_lookups_total{outcome=\"disk_read\"} 3\n") &&
            contains(deepseek, "ninfer_engram_disk_read_bytes_total 8192\n") &&
            contains(deepseek, "ninfer_engram_disk_read_batch_seconds_bucket{le=\"0.001\"} 1\n") &&
            contains(deepseek, "ninfer_engram_disk_read_batch_seconds_bucket{le=\"0.0025\"} 2\n") &&
            contains(deepseek, "ninfer_engram_disk_read_batch_seconds_bucket{le=\"5\"} 2\n") &&
            contains(deepseek, "ninfer_engram_disk_read_batch_seconds_bucket{le=\"10\"} 3\n") &&
            contains(deepseek, "ninfer_engram_disk_read_batch_seconds_bucket{le=\"60\"} 3\n") &&
            contains(deepseek, "ninfer_engram_disk_read_batch_seconds_bucket{le=\"+Inf\"} 3\n") &&
            contains(deepseek, "ninfer_engram_disk_read_batch_seconds_sum 7.003\n") &&
            contains(deepseek, "ninfer_engram_disk_read_batch_seconds_count 3\n") &&
            contains(deepseek, "ninfer_engram_decode_gather_seconds_count 1\n") &&
            contains(deepseek, "ninfer_expert_helper_decode_host_join_phase_seconds_sum 0.004\n"),
        "Engram counters or stall histograms lost their Prometheus format");
    failures += check(
        contains(deepseek, "ninfer_expert_helper_data_faults_total{card=\"0000:03:00.0\","
                           "kind=\"nonfinite\"} 0\n") &&
            contains(deepseek, "ninfer_expert_helper_data_faults_total{card=\"0000:16:00.0\","
                               "kind=\"nonfinite\"} 1\n") &&
            contains(deepseek, "ninfer_expert_helper_data_faults_total{card=\"0000:16:00.0\","
                               "kind=\"out_of_range\"} 0\n") &&
            contains(deepseek, "ninfer_expert_helper_data_faults_total{card=\"0000:16:00.0\","
                               "kind=\"resident_record\"} 2\n") &&
            contains(deepseek, "ninfer_expert_helper_data_faults_total{card=\"0000:16:00.0\","
                               "kind=\"transient_read\"} 1\n") &&
            contains(deepseek,
                     "ninfer_expert_helper_rechecked_parts_total{card=\"0000:16:00.0\"} 17\n"),
        "helper data faults lost their card or kind");
    inputs.stats.engram.reset();
    inputs.stats.expert_helper_faults.clear();

    std::set<std::string> rendered;
    std::string::size_type cursor = 0;
    while ((cursor = deepseek.find("# TYPE ", cursor)) != std::string::npos) {
        cursor += 7;
        const auto end = deepseek.find(' ', cursor);
        rendered.insert(deepseek.substr(cursor, end - cursor));
    }
    std::set<std::string> catalog;
    for (std::size_t i = 0; i < kMetricFamilyCount; ++i) { catalog.emplace(kMetricFamilies[i]); }
    failures += check(rendered == catalog, "rendered families do not match kMetricFamilies");

    ServeMetrics fresh_metrics;
    const std::string fresh = fresh_metrics.snapshot({}).prometheus_text();
    for (const char* phase : {"prepare_cpu", "media_wait", "media_fetch", "queue", "copy_hold",
                              "vision", "prefill", "decode", "recovery", "http_tail"}) {
        failures += check(contains(fresh, std::string("phase=\"") + phase + "\""),
                          "fresh render is missing a phase");
    }
    failures += check(contains(fresh, "path=\"append_frontier\"") &&
                          contains(fresh, "source=\"host_ram\"") &&
                          contains(fresh, "kind=\"cycle_exclusion\"") &&
                          contains(fresh, "reason=\"tool_calls\"") &&
                          contains(fresh, "code=\"invalid_api_key\"") &&
                          contains(fresh, "position=\"0\"") && contains(fresh, "position=\"14\"") &&
                          contains(fresh, "k=\"1\"}") && contains(fresh, "k=\"15\"}"),
                      "fresh render is missing a closed label");

    GenerationOutcome outcome                         = success_outcome();
    outcome.metrics.speculative_accepted_per_position = {1, 2};
    outcome.metrics.speculative_rounds_per_draft      = {0, 3};
    outcome.metrics.speculative_live_draft_tokens     = 4;
    outcome.metrics.reasoning_limit                   = {
        .budget_tokens = 4096, .used_tokens = 200, .prior_attempt_tokens = 1500};
    GenerationObservation observation;
    observation.protocol = MetricsProtocol::OpenAiChat;
    observation.result   = GenerationResult::Success;
    observation.outcome  = &outcome;
    metrics.observe_generation(observation);
    const ninfer::ReasoningLimitStats failed_cap{
        .budget_tokens = 4096, .used_tokens = 4096, .limit_reached = true};
    GenerationObservation capped_failure;
    capped_failure.protocol        = MetricsProtocol::OpenAiChat;
    capped_failure.result          = GenerationResult::Error;
    capped_failure.reasoning_limit = &failed_cap;
    metrics.observe_generation(capped_failure);
    const std::string observed = metrics.snapshot(inputs).prometheus_text();
    failures += check(contains(observed, "ninfer_reasoning_limit_tokens_total 5796\n") &&
                          contains(observed, "ninfer_reasoning_limit_reached_total 1\n"),
                      "reasoning work from discarded attempts or failed requests was not counted");
    failures += check(contains(observed, "ninfer_speculative_accepted_tokens_total 6\n"),
                      "accepted tokens were not recorded");
    failures +=
        check(contains(observed, "ninfer_prefix_cache_hit_tokens_total{source=\"host_ram\"} 40\n"),
              "prefix hit tokens were not recorded");
    failures += check(contains(observed, "ninfer_recovery_cycle_exclusions_total 4\n"),
                      "cycle exclusions were logged instead of counted");
    failures += check(contains(observed, "ninfer_generation_tool_calls_total 2\n"),
                      "tool calls were not recorded");
    failures += check(
        contains(observed, "ninfer_generation_phase_seconds_count{phase=\"queue\"} 1\n") &&
            contains(observed, "ninfer_generation_phase_seconds_count{phase=\"copy_hold\"} 1\n") &&
            contains(observed, "ninfer_generation_phase_seconds_count{phase=\"decode\"} 1\n"),
        "phase histogram did not observe queue copy_hold and decode");
    const std::string decode_le_1 = between(
        observed, "ninfer_generation_phase_seconds_bucket{le=\"0.5\",phase=\"decode\"} ", "\n");
    const std::string decode_le_2 = between(
        observed, "ninfer_generation_phase_seconds_bucket{le=\"2.5\",phase=\"decode\"} ", "\n");
    failures +=
        check(decode_le_1 == "0" && decode_le_2 == "1", "histogram buckets are not cumulative");

    for (const std::uint32_t exclusions : {1U, 2U, 4U}) {
        ninfer::RecoveryEvent event;
        event.kind             = ninfer::RecoveryEventKind::CycleExclusion;
        event.cause            = "reasoning_cycle";
        event.cycle_exclusions = exclusions;
        metrics.observe_recovery_event(event);
    }
    GenerationObservation terminal;
    terminal.result   = GenerationResult::Error;
    terminal.recovery = &outcome.metrics.recovery;
    metrics.observe_generation(terminal);
    const std::string recovery = metrics.snapshot(inputs).prometheus_text();
    failures += check(
        contains(
            recovery,
            "ninfer_recovery_events_total{cause=\"reasoning_cycle\",kind=\"cycle_exclusion\"} 3\n"),
        "cycle exclusion events were not counted once each");
    failures += check(contains(recovery, "ninfer_recovery_cycle_exclusions_total 8\n"),
                      "terminal cycle exclusions did not add the true total");

    ninfer::RecoveryEvent replay_event;
    replay_event.kind  = ninfer::RecoveryEventKind::ReplayDiscarded;
    replay_event.cause = "reasoning_replay";
    metrics.observe_recovery_event(replay_event);
    ninfer::RecoveryEvent limit_event;
    limit_event.kind  = ninfer::RecoveryEventKind::RetryTriggered;
    limit_event.cause = "reasoning_limit";
    metrics.observe_recovery_event(limit_event);
    const auto replay_metrics = metrics.snapshot(inputs);
    failures += check(
        contains(
            replay_metrics.prometheus_text(),
            "ninfer_recovery_events_total{cause=\"reasoning_limit\",kind=\"retry_triggered\"} 1\n"),
        "reasoning-limit cause lost its metric label");
    failures += check(contains(replay_metrics.prometheus_text(),
                               "ninfer_recovery_events_total{cause=\"reasoning_"
                               "replay\",kind=\"replay_discarded\"} 1\n") &&
                          contains(replay_metrics.prometheus_text(),
                                   "ninfer_recovery_framing_repairs_total 2\n") &&
                          contains(replay_metrics.prometheus_text(),
                                   "ninfer_recovery_discarded_content_tokens_total 1140\n"),
                      "replay event or terminal discard counters were lost");
    ninfer::RecoveryEvent loop_event;
    loop_event.kind  = ninfer::RecoveryEventKind::LoopCut;
    loop_event.cause = "tool_argument_loop";
    metrics.observe_recovery_event(loop_event);
    loop_event.kind = ninfer::RecoveryEventKind::LoopKept;
    metrics.observe_recovery_event(loop_event);
    const auto loops = metrics.snapshot(inputs).prometheus_text();
    failures += check(
        contains(
            loops,
            "ninfer_recovery_events_total{cause=\"tool_argument_loop\",kind=\"loop_cut\"} 1\n") &&
            contains(loops, "ninfer_recovery_events_total{cause=\"tool_argument_loop\",kind=\"loop_"
                            "kept\"} 1\n"),
        "short loop events lost their metric labels");
    for (const auto& [kind, cause, label] :
         {std::tuple{ninfer::RecoveryEventKind::CloseHidden, "content_close", "close_hidden"},
          std::tuple{ninfer::RecoveryEventKind::CloseReleased, "tool_calls", "close_released"},
          std::tuple{ninfer::RecoveryEventKind::CloseDropped, "close_token_bound", "close_dropped"},
          std::tuple{ninfer::RecoveryEventKind::CloseDropped, "invalid_tool_call",
                     "close_dropped"}}) {
        ninfer::RecoveryEvent close_event;
        close_event.kind  = kind;
        close_event.cause = cause;
        metrics.observe_recovery_event(close_event);
        failures += check(contains(metrics.snapshot(inputs).prometheus_text(),
                                   "ninfer_recovery_events_total{cause=\"" + std::string(cause) +
                                       "\",kind=\"" + label + "\"} 1\n"),
                          "a hidden close event lost its metric labels");
    }
    for (const auto detail :
         {ninfer::runtime::kRecoveryBudgetExhausted, ninfer::runtime::kRecoveryKvExhausted,
          ninfer::runtime::kRecoveryOutputSpent}) {
        ninfer::RecoveryEvent event;
        event.kind  = ninfer::RecoveryEventKind::Exhausted;
        event.cause = detail;
        metrics.observe_recovery_event(event);
    }
    const auto exhausted = metrics.snapshot(inputs).prometheus_text();
    failures += check(
        contains(exhausted,
                 "ninfer_recovery_events_total{cause=\"output_budget\",kind=\"exhausted\"} 2\n") &&
            contains(exhausted,
                     "ninfer_recovery_events_total{cause=\"kv_shortage\",kind=\"exhausted\"} 1\n"),
        "context/output and KV exhaustion must be counted separately");
    const auto cause = [](std::string_view kind, std::string_view detail) {
        return std::string(ninfer::serve::prometheus_recovery_cause(kind, detail));
    };
    // Every detail the executor publishes on an exhausted event.
    failures +=
        check(cause("exhausted", ninfer::runtime::kRecoveryRetryLimitExhausted) == "retry_budget" &&
                  cause("exhausted", ninfer::runtime::kRecoveryOutputSpent) == "output_budget" &&
                  cause("exhausted", ninfer::runtime::kRecoveryPrologueExhausted) == "prologue" &&
                  cause("exhausted", ninfer::runtime::kRecoveryLaneExhausted) == "lane_rebuild" &&
                  cause("retry_triggered", "repeated_reasoning") == "repeated_reasoning" &&
                  cause("retry_triggered", "tool_loop_nudge") == "tool_loop_nudge" &&
                  cause("retry_triggered", "tool_loop_escalation") == "tool_loop_escalation" &&
                  cause("exhausted", "repeated_content") == "repeated_content" &&
                  cause("finished", "tool_calls") == "tool_calls" &&
                  cause("exhausted", "garbage") == "other",
              "exhausted causes did not map to the closed set");

    GenerationOutcome skipped;
    skipped.prompt_tokens                   = 32;
    skipped.completion_tokens               = 1;
    skipped.metrics.decode_seconds          = 0;
    skipped.metrics.prefill_seconds         = 0;
    skipped.metrics.prefix_cache_hit_tokens = 32;
    GenerationObservation skip;
    skip.result  = GenerationResult::Success;
    skip.outcome = &skipped;
    ServeMetrics skip_metrics;
    skip_metrics.observe_generation(skip);
    const std::string skipped_text = skip_metrics.snapshot({}).prometheus_text();
    failures += check(
        contains(skipped_text, "ninfer_generation_output_tokens_per_second_count 0\n") &&
            contains(skipped_text, "ninfer_generation_inter_token_latency_seconds_count{protocol="
                                   "\"openai_chat\"} 0\n") &&
            contains(skipped_text, "ninfer_generation_phase_seconds_count{phase=\"prefill\"} 0\n"),
        "zero decode or a full prefix hit observed a sample");

    const std::string json_text = metrics.snapshot(inputs).json();
    const auto json             = nlohmann::json::parse(json_text);
    failures += check(json.at("kv_execution") == nlohmann::json{{"window_tokens", 8192},
                                                                {"growth_blocked_requests", 2},
                                                                {"suspended_requests", 3},
                                                                {"window_extensions", 19},
                                                                {"suspensions", 11},
                                                                {"resumes", 8}},
                      "JSON live execution schema drifted from the RuntimeStats snapshot");
    const auto no_windows = nlohmann::json::parse(metrics.snapshot({}).json());
    failures +=
        check(no_windows.at("kv_execution") == nlohmann::json{{"window_tokens", 0},
                                                              {"growth_blocked_requests", 0},
                                                              {"suspended_requests", 0},
                                                              {"window_extensions", 0},
                                                              {"suspensions", 0},
                                                              {"resumes", 0}},
              "RAM-off snapshot fabricated live execution activity");

    for (const char* key : {"engine", "build", "scheduler", "http", "gpu_kv", "kv_ram", "kv_disk",
                            "prefix_reuse", "speculative", "recovery", "generation", "phases",
                            "response_store", "start_time_unix_s"}) {
        failures += check(json.contains(key), "metrics json is missing a required key");
    }
    failures += check(json.at("kv_disk").at("spill_active") == true &&
                          json.at("kv_disk").at("defrag_active") == true &&
                          json.at("kv_disk").at("storage_bytes") == 8388608 &&
                          json.at("kv_disk").at("restore_active") == true &&
                          json.at("kv_disk").at("pending_jobs") == 3 &&
                          json.at("kv_disk").at("spill_elapsed_seconds") == 12.165,
                      "JSON metrics snapshot lost active disk work");
    const auto& system_prompts = json.at("kv_ram").at("system_prompts");
    failures += check(system_prompts.at("limit") == 4 && system_prompts.at("entries") == 2 &&
                          system_prompts.at("used_bytes") == 2048 &&
                          system_prompts.at("restores") == 7 && system_prompts.at("evictions") == 3,
                      "JSON metrics snapshot lost system prefix counters");
    failures += check(json.at("kv_ram").at("used_bytes") == 4096,
                      "kv_ram.used_bytes drifted from the snapshot");
    failures += check(json.at("phases").at("decode").at("count") == 1,
                      "phases.decode.count drifted from the fixture");

    const auto& accepted = json.at("speculative").at("accepted_by_position");
    const auto& by_k     = json.at("speculative").at("rounds_by_k");
    failures += check(accepted.size() == 15 && accepted.at(0) == 1 && accepted.at(1) == 2 &&
                          by_k.size() == 15 && by_k.at(0) == 3 && by_k.at(1) == 0,
                      "speculative position or k arrays drifted from the fixture");

    // Prefill throughput is thousands of tokens per second; it must land in a finite bucket.
    ServeMetrics rate_metrics;
    GenerationOutcome prefill          = success_outcome();
    prefill.metrics.prefill_tail_tok_s = 7000.0;
    GenerationObservation rate;
    rate.outcome = &prefill;
    rate_metrics.observe_generation(rate);
    const std::string rate_text = rate_metrics.snapshot({}).prometheus_text();
    failures +=
        check(contains(rate_text,
                       "ninfer_generation_prefill_tokens_per_second_bucket{le=\"6000\"} 0\n") &&
                  contains(rate_text,
                           "ninfer_generation_prefill_tokens_per_second_bucket{le=\"8000\"} 1\n"),
              "prefill tokens per second has no finite bucket at real rates");
    // A 1 s decode over the fixture's 9-token completion is 0.1-0.25 s per token.
    failures += check(contains(rate_text, "ninfer_generation_inter_token_latency_seconds_bucket{le="
                                          "\"0.1\",protocol=\"openai_chat\"} 0\n") &&
                          contains(rate_text, "ninfer_generation_inter_token_latency_seconds_"
                                              "bucket{le=\"0.25\",protocol=\"openai_chat\"} 1\n"),
                      "inter-token latency bucket drifted");

    ServeMetrics event_metrics;
    event_metrics.observe_api_error("unknown_parameter");
    event_metrics.observe_api_error("");
    event_metrics.observe_api_error("made_up_code");
    GenerationObservation media_error;
    media_error.protocol  = MetricsProtocol::AnthropicMessages;
    media_error.result    = GenerationResult::Error;
    media_error.stream    = true;
    media_error.has_media = true;
    event_metrics.observe_generation(media_error);
    event_metrics.observe_token_count(MetricsProtocol::OpenAiResponses);
    event_metrics.observe_http("/v1/responses/abc/cancel", "POST", 200, 0.02);
    event_metrics.observe_http("/v1/responses/abc/cancel", "POST", 200, 0.02);
    event_metrics.observe_http("/health", "HEAD", 200, 0.001);
    event_metrics.observe_http("/nope", "BREW", 999, 0.5);
    const std::string event_text = event_metrics.snapshot({}).prometheus_text();
    failures +=
        check(contains(event_text, "ninfer_api_errors_total{code=\"unknown_parameter\"} 1\n") &&
                  contains(event_text, "ninfer_api_errors_total{code=\"unnamed\"} 1\n") &&
                  contains(event_text, "ninfer_api_errors_total{code=\"other\"} 1\n"),
              "API error codes did not map to the closed set");
    failures += check(
        contains(event_text, "ninfer_generation_media_requests_total 1\n") &&
            contains(event_text,
                     "ninfer_generation_requests_total{protocol=\"anthropic_messages\","
                     "result=\"error\",stream=\"true\",thinking=\"false\",tools=\"false\"} 1\n"),
        "a failed media generation was not counted");
    failures +=
        check(contains(event_text,
                       "ninfer_token_count_requests_total{protocol=\"openai_responses\"} 1\n"),
              "token-count request was not counted");
    failures += check(
        contains(event_text,
                 "ninfer_http_requests_total{method=\"POST\",protocol=\"openai_responses\","
                 "route=\"/v1/responses/{id}/cancel\",status=\"200\"} 2\n") &&
            contains(event_text, "ninfer_http_requests_total{method=\"HEAD\",protocol=\"health\","
                                 "route=\"/health\",status=\"200\"} 1\n") &&
            contains(event_text, "ninfer_http_requests_total{method=\"other\",protocol=\"other\","
                                 "route=\"other\",status=\"other\"} 1\n") &&
            contains(event_text,
                     "ninfer_http_request_duration_seconds_count{protocol=\"openai_responses\","
                     "route=\"/v1/responses/{id}/cancel\"} 2\n"),
        "HTTP requests were not classified by route, method, and status");

    failures += check(ninfer::serve::metrics_protocol("openai_chat_completions") ==
                              MetricsProtocol::OpenAiChat &&
                          ninfer::serve::metrics_protocol("openai_responses") ==
                              MetricsProtocol::OpenAiResponses &&
                          ninfer::serve::metrics_protocol("anthropic_messages") ==
                              MetricsProtocol::AnthropicMessages,
                      "request-log protocols did not map");
    bool unknown_protocol_threw = false;
    try {
        (void)ninfer::serve::metrics_protocol("openai_chat");
    } catch (const std::logic_error&) { unknown_protocol_threw = true; }
    failures += check(unknown_protocol_threw, "an unknown request-log protocol was accepted");

    auto routed = ninfer::serve::classify_http_route("/v1/responses/abc/cancel");
    failures += check(std::string(routed.route) == "/v1/responses/{id}/cancel",
                      "response cancel was not classified before the id route");
    failures += check(ninfer::serve::is_unauthenticated_path("/metrics") &&
                          ninfer::serve::is_unauthenticated_path("/metrics.json") &&
                          ninfer::serve::is_unauthenticated_path("/health") &&
                          !ninfer::serve::is_unauthenticated_path("/v1/chat/completions"),
                      "metrics paths are not on the unauthenticated allowlist");

    httplib::Response prometheus_response;
    ninfer::serve::handle_metrics(snapshot, prometheus_response);
    failures += check(prometheus_response.get_header_value("Content-Type") ==
                              ninfer::serve::kPrometheusContentType &&
                          contains(prometheus_response.body, "ninfer_engine_info"),
                      "GET /metrics did not return Prometheus text");
    httplib::Response json_response;
    ninfer::serve::handle_metrics_json(snapshot, json_response);
    failures += check(nlohmann::json::parse(json_response.body).contains("engine"),
                      "GET /metrics.json did not return the snapshot");
    std::locale::global(classic);
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
