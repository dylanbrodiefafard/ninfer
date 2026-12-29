#include "serve/metrics.h"

#include "targets/qwen3_6/export/ninfer/targets/qwen3_6/generation_recovery.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <locale>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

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

bool json_routed_null(const std::string& json) {
    return nlohmann::json::parse(json).at("routed_experts").is_null();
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
    // A sparse-attention target running eagerly.
    load.cuda_graphs      = false;
    load.sparse_attention = true;
    ninfer::serve::ServeOptions options;
    options.speculative.backend = ninfer::SpeculativeBackend::Mtp;
    metrics.attach(options, load, {}, "id \"quoted\"\nline", "13.1", "13.1");

    ScrapeInputs inputs;
    inputs.prefill_chunk_tokens                  = 2048;
    inputs.stats.prefill_step_records_dropped    = 7;
    inputs.latency                               = {0.125, 0.25, 0.5};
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
    const auto engine = nlohmann::json::parse(snapshot.json()).at("engine");
    failures += check(contains(text, "ninfer_prefill_chunk_tokens 2048\n") &&
                          contains(text, "ninfer_prefill_step_records_dropped_total 7\n") &&
                          contains(text, "ninfer_decode_round_p50_seconds 0.125\n") &&
                          contains(text, "ninfer_decode_round_p99_seconds 0.25\n") &&
                          contains(text, "ninfer_committed_token_gap_p99_seconds 0.5\n") &&
                          engine.at("prefill_chunk_tokens") == 2048 &&
                          engine.at("prefill_step_records_dropped") == 7 &&
                          engine.at("decode_round_p50_seconds") == 0.125 &&
                          engine.at("decode_round_p99_seconds") == 0.25 &&
                          engine.at("committed_token_gap_p99_seconds") == 0.5,
                      "metrics lost the effective prefill chunk or latest interval latency");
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

    std::set<std::string> rendered;
    std::string::size_type cursor = 0;
    while ((cursor = text.find("# TYPE ", cursor)) != std::string::npos) {
        cursor += 7;
        const auto end = text.find(' ', cursor);
        rendered.insert(text.substr(cursor, end - cursor));
    }
    std::set<std::string> catalog;
    for (std::size_t i = 0; i < kMetricFamilyCount; ++i) { catalog.emplace(kMetricFamilies[i]); }
    failures += check(rendered == catalog, "rendered families do not match kMetricFamilies");

    // Engine facts follow the loaded target and backend, not the options it ignores.
    failures +=
        check(contains(text, "cuda_graph=\"false\"") && contains(text, "proposal_head=\"none\"") &&
                  contains(text, "ninfer_keep_frac 1\n") &&
                  contains(text, "# TYPE ninfer_dflash_verify_width gauge\n#"),
              "engine info or option gauges ignore the target and backend");
    ServeMetrics dense_metrics;
    ninfer::LoadSummary dense_load = load;
    dense_load.sparse_attention    = false;
    dense_metrics.attach(options, dense_load, {}, "dense", "13.1", "13.1");
    const auto dense_snapshot = dense_metrics.snapshot({});
    const auto dense_json     = nlohmann::json::parse(dense_snapshot.json());
    failures += check(contains(dense_snapshot.prometheus_text(),
                               "# TYPE ninfer_keep_frac gauge\n# HELP ninfer_xattn_tau ") &&
                          dense_json.at("engine").at("keep_frac").is_null() &&
                          dense_json.at("engine").at("dflash_verify_width").is_null(),
                      "a dense target published sparse-attention or DFlash options");

    // Routed-expert families carry samples only for a target with a record residency.
    failures += check(!contains(text, "ninfer_routed_expert_lookups_total{") &&
                          json_routed_null(metrics.snapshot(inputs).json()),
                      "a target without a residency published routed-expert samples");
    ScrapeInputs residency         = inputs;
    residency.stats.routed_experts = ninfer::RoutedExpertStats{
        .decode  = {.vram_hits = 900, .copy_hits = 40, .promotions = 50, .mapped_reads = 10},
        .prefill = {.vram_hits = 70, .copy_hits = 0, .promotions = 20, .mapped_reads = 9},
        .decode_evictions  = 30,
        .file_reads        = 5,
        .file_read_seconds = 0.25,
        .record_bytes      = 5767168,
        .records           = 14848,
        .vram_slots        = 4000,
        .spare_slots       = 128,
        .host_slots        = 10848,
        .copy_slots        = 816,
    };
    const auto residency_snapshot = metrics.snapshot(residency);
    const std::string experts     = residency_snapshot.prometheus_text();
    failures += check(
        contains(experts,
                 "ninfer_routed_expert_lookups_total{outcome=\"vram\",traffic=\"decode\"} 900\n") &&
            contains(experts, "ninfer_routed_expert_lookups_total{outcome=\"copy_slot\",traffic="
                              "\"decode\"} 40\n") &&
            contains(experts, "ninfer_routed_expert_lookups_total{outcome=\"promoted\",traffic="
                              "\"prefill\"} 20\n") &&
            contains(experts, "ninfer_routed_expert_lookups_total{outcome=\"mapped\",traffic="
                              "\"prefill\"} 9\n") &&
            contains(experts, "ninfer_routed_expert_decode_evictions_total 30\n") &&
            contains(experts, "ninfer_routed_expert_file_reads_total 5\n") &&
            contains(experts, "ninfer_routed_expert_file_read_seconds_total 0.25\n") &&
            contains(experts, "ninfer_routed_expert_record_bytes 5767168\n") &&
            contains(experts, "ninfer_routed_expert_records 14848\n") &&
            contains(experts, "ninfer_routed_expert_slots{tier=\"vram_spare\"} 128\n") &&
            contains(experts, "ninfer_routed_expert_slots{tier=\"copy\"} 816\n") &&
            !contains(experts, "ninfer_expert_helper_queue_evictions_total{"),
        "Prometheus lost routed-expert residency counters or slots");
    const auto experts_json = nlohmann::json::parse(residency_snapshot.json()).at("routed_experts");
    failures += check(experts_json.at("decode_lookups").at("promoted") == 50 &&
                          experts_json.at("prefill_lookups").at("vram") == 70 &&
                          experts_json.at("slots").at("host") == 10848 &&
                          experts_json.at("file_read_seconds") == 0.25 &&
                          experts_json.at("helper_queue_evictions") == nlohmann::json::array(),
                      "JSON lost routed-expert residency counters or slots");
    residency.stats.routed_experts->helper_queue_evictions = {
        ninfer::HelperQueueEvictions{.userptr = 7, .other = 3},
        ninfer::HelperQueueEvictions{.userptr = 2, .other = 11}};
    const auto helper_snapshot = metrics.snapshot(residency);
    const std::string helper   = helper_snapshot.prometheus_text();
    const auto helper_json     = nlohmann::json::parse(helper_snapshot.json())
                                     .at("routed_experts")
                                     .at("helper_queue_evictions");
    failures += check(
        contains(
            helper,
            "ninfer_expert_helper_queue_evictions_total{helper=\"0\",trigger=\"userptr\"} 7\n") &&
            contains(helper, "ninfer_expert_helper_queue_evictions_total{helper=\"1\",trigger="
                             "\"other\"} 11\n") &&
            helper_json == nlohmann::json::array({{{"helper", 0}, {"userptr", 7}, {"other", 3}},
                                                  {{"helper", 1}, {"userptr", 2}, {"other", 11}}}),
        "metrics lost the helpers' queue evictions");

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
    failures += check(contains(observed, "ninfer_reasoning_limit_tokens_total 4096\n") &&
                          contains(observed, "ninfer_reasoning_limit_reached_total 1\n"),
                      "failed request lost reasoning cap accounting");
    failures += check(contains(observed, "ninfer_speculative_accepted_tokens_total 6\n"),
                      "accepted tokens were not recorded");

    // A speculative request that ends at K0 still counts in the live-width distribution.
    ServeMetrics width_metrics;
    GenerationOutcome settled_k0 = success_outcome();
    GenerationObservation width_observation;
    width_observation.result  = GenerationResult::Success;
    width_observation.outcome = &settled_k0;
    width_metrics.observe_generation(width_observation);
    width_metrics.observe_generation(observation);
    const std::string widths = width_metrics.snapshot({}).prometheus_text();
    failures += check(contains(widths, "ninfer_speculative_live_k_bucket{le=\"0\"} 1\n") &&
                          contains(widths, "ninfer_speculative_live_k_bucket{le=\"4\"} 2\n") &&
                          contains(widths, "ninfer_speculative_live_k_count 2\n"),
                      "live draft width dropped a K0 request");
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
    ninfer::RecoveryEvent loop_event;
    loop_event.kind  = ninfer::RecoveryEventKind::LoopCut;
    loop_event.cause = "repeated_reasoning_closed";
    metrics.observe_recovery_event(loop_event);
    loop_event.kind  = ninfer::RecoveryEventKind::LoopKept;
    loop_event.cause = "tool_argument_loop";
    metrics.observe_recovery_event(loop_event);
    const auto replay_metrics = metrics.snapshot(inputs);
    failures += check(
        contains(replay_metrics.prometheus_text(),
                 "ninfer_recovery_events_total{cause=\"repeated_reasoning_closed\",kind=\"loop_"
                 "cut\"} 1\n") &&
            contains(replay_metrics.prometheus_text(),
                     "ninfer_recovery_events_total{cause=\"tool_argument_loop\",kind=\"loop_"
                     "kept\"} 1\n"),
        "loop events lost their metric labels");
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
    const auto cause = [](std::string_view kind, std::string_view detail) {
        return std::string(ninfer::serve::prometheus_recovery_cause(kind, detail));
    };
    namespace qwen = ninfer::targets::qwen3_6;
    // Every detail the executor publishes on an exhausted event.
    failures += check(
        cause("exhausted", "persistent reasoning exhausted its retry or output-token budget") ==
                "retry_budget" &&
            cause("exhausted", "no retry or output-token budget remains") == "retry_budget" &&
            cause("exhausted", qwen::kRecoveryBudgetExhausted) == "output_budget" &&
            cause("exhausted", qwen::kRecoveryPrologueExhausted) == "prologue" &&
            cause("exhausted", qwen::kRecoveryLaneExhausted) == "lane_rebuild" &&
            cause("retry_triggered", "repeated_reasoning") == "repeated_reasoning" &&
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

    httplib::Server server;
    server.Get("/metrics", [&](const httplib::Request&, httplib::Response& response) {
        ninfer::serve::handle_metrics(snapshot, response);
    });
    server.Get("/metrics.json", [&](const httplib::Request&, httplib::Response& response) {
        ninfer::serve::handle_metrics_json(snapshot, response);
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    failures += check(port > 0, "metrics test server did not bind");
    std::thread thread([&] { server.listen_after_bind(); });
    httplib::Client client("127.0.0.1", port);
    client.set_connection_timeout(std::chrono::seconds(2));
    client.set_read_timeout(std::chrono::seconds(2));
    if (const auto response = client.Get("/metrics")) {
        const auto type = response->get_header_value("Content-Type");
        failures += check(type == ninfer::serve::kPrometheusContentType &&
                              response->body.find("ninfer_engine_info") != std::string::npos,
                          "GET /metrics did not return Prometheus text");
    } else {
        failures += check(false, "GET /metrics failed");
    }
    if (const auto response = client.Get("/metrics.json")) {
        failures += check(nlohmann::json::parse(response->body).contains("engine"),
                          "GET /metrics.json did not return the snapshot");
    } else {
        failures += check(false, "GET /metrics.json failed");
    }
    server.stop();
    thread.join();
    std::locale::global(classic);
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
