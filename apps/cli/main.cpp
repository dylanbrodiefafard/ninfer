#include "options.h"
#include "product/context_checkpoint_format.h"
#include "product/load_progress/load_progress.h"
#include "product/prompt_input/prompt_input.h"
#include "product/speculative_options.h"

#include "ninfer/engine.h"
#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>

namespace {

using Clock = std::chrono::steady_clock;

std::string format_ms(double seconds) {
    std::ostringstream output;
    output << std::fixed << std::setprecision(0) << seconds * 1000.0 << "ms";
    return output.str();
}

std::string format_seconds(double seconds) {
    std::ostringstream output;
    output << std::fixed << std::setprecision(3) << seconds << " s";
    return output.str();
}

std::string format_rate(double tokens, double seconds) {
    if (tokens <= 0.0 || seconds <= 0.0) { return "n/a"; }
    std::ostringstream output;
    output << std::fixed << std::setprecision(2) << tokens / seconds << " tok/s";
    return output.str();
}

std::string format_percent(std::uint64_t numerator, std::uint64_t denominator) {
    if (denominator == 0) { return "n/a"; }
    std::ostringstream output;
    output << std::fixed << std::setprecision(2)
           << 100.0 * static_cast<double>(numerator) / static_cast<double>(denominator) << '%';
    return output.str();
}

std::string format_bytes(std::uint64_t bytes) {
    constexpr double kKiB = 1024.0;
    constexpr double kMiB = 1024.0 * kKiB;
    constexpr double kGiB = 1024.0 * kMiB;
    std::ostringstream output;
    output << std::fixed << std::setprecision(2);
    if (bytes >= static_cast<std::uint64_t>(kGiB)) {
        output << static_cast<double>(bytes) / kGiB << " GiB";
    } else if (bytes >= static_cast<std::uint64_t>(kMiB)) {
        output << static_cast<double>(bytes) / kMiB << " MiB";
    } else if (bytes >= static_cast<std::uint64_t>(kKiB)) {
        output << static_cast<double>(bytes) / kKiB << " KiB";
    } else {
        output << bytes << " B";
    }
    return output.str();
}

bool kv_ram_log_exact_bytes() {
    const char* text = std::getenv("NINFER_KV_RAM_LOG_BYTES");
    return text != nullptr && text[0] != '\0' && text[0] != '0';
}

std::string format_kv_ram_size(std::uint64_t bytes) {
    if (kv_ram_log_exact_bytes()) { return std::to_string(bytes) + " B"; }
    constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
    std::ostringstream output;
    if (bytes % kMiB == 0) {
        output << (bytes / kMiB) << " MiB";
    } else {
        output << std::fixed << std::setprecision(1)
               << static_cast<double>(bytes) / static_cast<double>(kMiB) << " MiB";
    }
    return output.str();
}

std::string format_arena_used(const ninfer::ArenaMemorySummary& arena) {
    return format_bytes(arena.used_bytes) + " / " + format_bytes(arena.capacity_bytes);
}

std::string format_arena_peak(const ninfer::ArenaMemorySummary& arena) {
    return format_bytes(arena.peak_used_bytes) + " / " + format_bytes(arena.capacity_bytes);
}

std::string format_sampling(const ninfer::ResolvedSamplingParameters& sampling) {
    if (sampling.temperature <= 0.0F) { return "greedy (temperature 0)"; }
    std::ostringstream output;
    output << std::fixed << std::setprecision(2);
    if (sampling.p_less) {
        output << "p-less temp=" << sampling.temperature << " seed=" << sampling.seed;
        return output.str();
    }
    output << "temp=" << sampling.temperature << " top_p=" << sampling.top_p
           << " top_k=" << sampling.top_k << " min_p=" << sampling.min_p
           << " presence=" << sampling.presence_penalty << " freq=" << sampling.frequency_penalty
           << " seed=" << sampling.seed;
    return output.str();
}

std::string format_finish(ninfer::FinishReason reason) {
    switch (reason) {
    case ninfer::FinishReason::None:
        return "none";
    case ninfer::FinishReason::OutputLimit:
        return "output-limit";
    case ninfer::FinishReason::ContextCapacity:
        return "context-capacity";
    case ninfer::FinishReason::StopToken:
        return "stop-token";
    case ninfer::FinishReason::StopString:
        return "stop-string";
    case ninfer::FinishReason::Cancelled:
        return "cancelled";
    }
    return "unknown";
}

std::string format_kv_cache(ninfer::KvCacheStorage storage) {
    switch (storage) {
    case ninfer::KvCacheStorage::BFloat16:
        return "bf16";
    case ninfer::KvCacheStorage::Int8Group64:
        return "int8-group64";
    case ninfer::KvCacheStorage::Nvfp4:
        return "nvfp4";
    case ninfer::KvCacheStorage::Fp8:
        return "fp8";
    }
    return "unknown";
}

std::string format_kv_capacity_mode(ninfer::KvCapacityMode mode) {
    return mode == ninfer::KvCapacityMode::Automatic ? "auto" : "explicit";
}

std::string format_prefix_reuse_path(ninfer::PrefixReusePath path) {
    switch (path) {
    case ninfer::PrefixReusePath::FullReset:
        return "full_reset";
    case ninfer::PrefixReusePath::AppendAtFrontier:
        return "append_frontier";
    case ninfer::PrefixReusePath::RestoreTurnCheckpoint:
        return "restore_turn_checkpoint";
    case ninfer::PrefixReusePath::RestoreResponseCheckpoint:
        return "restore_response_checkpoint";
    case ninfer::PrefixReusePath::RestoreContextCheckpoint:
        return "restore_context_checkpoint";
    case ninfer::PrefixReusePath::RestoreTurnRollback:
        return "restore_turn_rollback";
    }
    return "unknown";
}

std::string format_prefix_reuse_source(ninfer::PrefixReuseSource source) {
    switch (source) {
    case ninfer::PrefixReuseSource::None:
        return "none";
    case ninfer::PrefixReuseSource::VramResident:
        return "vram_resident";
    case ninfer::PrefixReuseSource::HostRam:
        return "host_ram";
    case ninfer::PrefixReuseSource::HostDisk:
        return "host_disk";
    }
    return "unknown";
}

std::string format_context_checkpoint(const ninfer::GenerationResult& result) {
    return ninfer::product::format_context_checkpoint_frontiers(
        result.restored_context_checkpoint_tokens, result.captured_context_checkpoint_tokens, ' ',
        "none");
}

void print_stage(std::string_view group, std::string_view detail, double seconds) {
    std::cerr << std::left << std::setw(12) << group << std::setw(26) << detail << std::right
              << std::setw(12) << format_seconds(seconds) << '\n';
}

void print_metric(std::string_view label, std::string_view value) {
    std::cerr << std::left << std::setw(12) << "summary" << std::setw(26) << label << value << '\n';
}

class StreamingSink final : public ninfer::OutputSink {
public:
    void publish(ninfer::OutputDelta delta) override {
        std::ostream& output =
            delta.channel == ninfer::OutputChannel::Reasoning ? std::cerr : std::cout;
        output << delta.text;
        output.flush();
        if (delta.channel == ninfer::OutputChannel::Reasoning) {
            reasoning_seen_ = reasoning_seen_ || !delta.text.empty();
            if (!delta.text.empty()) { reasoning_ends_in_newline_ = delta.text.back() == '\n'; }
        } else {
            content_seen_ = content_seen_ || !delta.text.empty();
            if (!delta.text.empty()) { content_ends_in_newline_ = delta.text.back() == '\n'; }
        }
    }

    void finish_streams() const {
        if (!content_seen_ || !content_ends_in_newline_) { std::cout << '\n'; }
        std::cout.flush();
        if (reasoning_seen_ && !reasoning_ends_in_newline_) { std::cerr << '\n'; }
    }

private:
    bool content_seen_              = false;
    bool content_ends_in_newline_   = false;
    bool reasoning_seen_            = false;
    bool reasoning_ends_in_newline_ = false;
};

void print_load_summary(const ninfer::LoadSummary& load, double wall_seconds) {
    print_stage("load", "engine construction", wall_seconds);
    print_stage("load", "artifact/materialize", load.load_seconds);
    print_stage("load", "host to device", load.upload_seconds);
    print_metric("target", load.target);
    print_metric("weights", load.weights_id);
    print_metric("artifact file read", format_bytes(load.artifact_bytes_read));
    print_metric("weight H2D", format_bytes(load.host_to_device_bytes));
    print_metric("weight pinned host", format_bytes(load.mapped_host_bytes));
    print_metric("pinned staging peak", format_bytes(load.peak_staging_bytes));
    print_metric("tensors/resources",
                 std::to_string(load.tensor_count) + " / " + std::to_string(load.resource_count));
}

void print_generation_summary(const ninfer::GenerationResult& result,
                              const ninfer::ResolvedSamplingParameters& sampling,
                              const ninfer::MemorySummary& memory,
                              const ninfer::RuntimeStats& stats) {
    print_stage("prepare", "render/preprocess", result.timings.prepare_seconds);
    print_stage("generate", "vision", result.timings.vision_seconds);
    print_stage("generate", "text prefill", result.timings.prefill_seconds);
    print_stage("generate", "decode", result.timings.decode_seconds);
    if (result.recovery.attempts != 0) {
        print_stage("recovery", "prepare", result.recovery.prepare_seconds);
        print_stage("recovery", "text prefill", result.recovery.prefill_seconds);
        print_metric("recovery attempts", std::to_string(result.recovery.attempts));
    }
    print_stage("generate", "total", result.timings.total_seconds);

    const std::size_t generated       = result.generated_token_ids.size();
    const std::size_t prefill_samples = 1 + result.recovery.prefill_samples;
    const std::size_t decoded  = generated > prefill_samples ? generated - prefill_samples : 0;
    const double model_seconds = result.timings.vision_seconds + result.timings.prefill_seconds +
                                 result.timings.decode_seconds + result.recovery.prefill_seconds;
    print_metric("sampling", format_sampling(sampling));
    print_metric("finish reason", format_finish(result.finish_reason));
    print_metric("prompt tokens", std::to_string(result.prompt.prompt_tokens));
    print_metric("reused prompt tokens", std::to_string(result.reused_prompt_tokens));
    print_metric("prefix reuse path", format_prefix_reuse_path(result.prefix_reuse_path));
    print_metric("prefix reuse source", format_prefix_reuse_source(result.prefix_reuse_source));
    print_metric("context checkpoint", format_context_checkpoint(result));
    print_metric("generated tokens", std::to_string(generated));
    print_metric("model elapsed", format_seconds(model_seconds));
    print_metric("prefill speed", format_rate(static_cast<double>(result.prompt.prompt_tokens),
                                              result.timings.prefill_seconds));
    print_metric("decode speed",
                 format_rate(static_cast<double>(decoded), result.timings.decode_seconds));
    print_metric("throughput (overall)",
                 format_rate(static_cast<double>(generated), model_seconds));

    const std::uint64_t reserved = static_cast<std::uint64_t>(memory.weights.capacity_bytes) +
                                   memory.runtime_reservation_bytes;
    print_metric("device", std::to_string(memory.device));
    print_metric("max context", std::to_string(memory.max_context));
    print_metric("KV capacity policy", format_kv_capacity_mode(memory.kv_capacity_mode));
    print_metric("KV capacity", std::to_string(memory.kv_capacity));
    print_metric("KV page groups", std::to_string(memory.kv_capacity_page_groups) + " / " +
                                       std::to_string(memory.kv_capacity_max_page_groups));
    print_metric("gpu weights used", format_arena_used(memory.weights));
    print_metric("gpu sequence used", format_arena_used(memory.sequence));
    print_metric("kv cache dtype", format_kv_cache(memory.kv_cache));
    print_metric("kv cache payload", format_bytes(memory.kv_payload_bytes));
    if (memory.expert_cache_bytes != 0 || memory.expert_cache_flex_bytes != 0) {
        print_metric("gpu expert cache", format_bytes(memory.expert_cache_bytes) + " + up to " +
                                             format_bytes(memory.expert_cache_flex_bytes) +
                                             " of idle KV pages");
    }
    if (memory.expert_resident_bytes != 0 || memory.expert_tail_bytes != 0) {
        std::string placement = format_bytes(memory.expert_resident_bytes) + " resident + " +
                                format_bytes(memory.expert_tail_bytes) + " read from host memory";
        if (memory.expert_file_bytes != 0) {
            placement += " + " + format_bytes(memory.expert_file_bytes) + " read from the artifact";
        }
        print_metric("gpu routed experts", placement);
    }
    if (memory.expert_helper) {
        const auto& helper = *memory.expert_helper;
        print_metric("helper GPU records", format_bytes(helper.record_bytes));
        print_metric("helper GPU auxiliary", format_bytes(helper.nonrecord_device_bytes));
        print_metric("helper GPU reserve", format_bytes(helper.reserve_bytes));
        print_metric("helper GPU free at start", format_bytes(helper.free_at_start_bytes));
        print_metric("helper CUDA panels",
                     format_bytes(helper.cuda_device_bytes) + " (in workspace)");
        print_metric("helper host mailbox", format_bytes(helper.mailbox_host_bytes));
    }
    print_metric("checkpoint host pinned", format_bytes(memory.checkpoint_image_host_bytes) + " (" +
                                               std::to_string(memory.checkpoint_image_pool_heads) +
                                               " pooled heads)");
    print_metric("KV RAM capacity", memory.kv_ram_capacity_bytes == 0
                                        ? "off"
                                        : format_kv_ram_size(memory.kv_ram_capacity_bytes));
    print_metric("KV RAM used", memory.kv_ram_capacity_bytes == 0
                                    ? "off"
                                    : format_kv_ram_size(memory.kv_ram_used_bytes) + " / " +
                                          std::to_string(memory.kv_ram_entry_count) + " entries");
    print_metric("KV RAM events", "captures=" + std::to_string(stats.kv_ram_captures) +
                                      " restores=" + std::to_string(stats.kv_ram_restores) +
                                      " evicts=" + std::to_string(stats.kv_ram_evictions) +
                                      " drops=" + std::to_string(stats.kv_ram_drops) +
                                      " save=" + format_ms(result.kv_ram_save_seconds) +
                                      " load=" + format_ms(result.kv_ram_load_seconds));
    print_metric("KV disk capacity", memory.kv_disk_capacity_bytes == 0
                                         ? "off"
                                         : format_kv_ram_size(memory.kv_disk_capacity_bytes));
    print_metric("KV disk used", memory.kv_disk_capacity_bytes == 0
                                     ? "off"
                                     : format_kv_ram_size(memory.kv_disk_used_bytes) + " / " +
                                           std::to_string(memory.kv_disk_entry_count) + " entries");
    print_metric("KV disk events", "captures=" + std::to_string(stats.kv_disk_captures) +
                                       " restores=" + std::to_string(stats.kv_disk_restores) +
                                       " evicts=" + std::to_string(stats.kv_disk_evictions) +
                                       " drops=" + std::to_string(stats.kv_disk_drops) +
                                       " save=" + format_ms(result.kv_disk_save_seconds) +
                                       " load=" + format_ms(result.kv_disk_load_seconds) +
                                       " h2d=" + format_ms(result.kv_disk_h2d_seconds));
    print_metric("gpu workspace peak", format_arena_peak(memory.workspace));
    print_metric("runtime reservation", format_bytes(memory.runtime_reservation_bytes));
    print_metric("free after weights", format_bytes(memory.available_after_weights_bytes));
    print_metric("free after startup", format_bytes(memory.available_after_startup_bytes));
    print_metric("KV capacity headroom", format_bytes(memory.kv_capacity_headroom_bytes));
    print_metric("planned slack", format_bytes(memory.planned_slack_bytes));
    print_metric("CUDA Graph memory", format_bytes(memory.cuda_graph_observed_bytes) + " / " +
                                          format_bytes(memory.cuda_graph_allowance_bytes));
    print_metric("planned device total", format_bytes(reserved));

    const ninfer::SpeculativeStats& speculative = result.speculative;
    if (speculative.enabled) {
        const std::string backend = ninfer::product::speculative_backend_name(speculative.backend);
        print_metric(backend + " draft window", std::to_string(speculative.draft_window));
        if (speculative.live_draft_tokens != 0) {
            print_metric(backend + " live draft tokens",
                         std::to_string(speculative.live_draft_tokens));
        }
        if (speculative.p_less_draft_temperature > 0.0F) {
            print_metric(backend + " p-less draft temperature",
                         std::to_string(speculative.p_less_draft_temperature));
        }
        print_metric(backend + " rounds", std::to_string(speculative.rounds));
        print_metric(backend + " fallback steps", std::to_string(speculative.fallback_steps));
        print_metric(backend + " drafted tokens", std::to_string(speculative.drafted_tokens));
        print_metric(backend + " accepted tokens", std::to_string(speculative.accepted_tokens));
        print_metric(backend + " acceptance rate",
                     format_percent(speculative.accepted_tokens, speculative.drafted_tokens));
        if (speculative.rounds != 0) {
            std::ostringstream length;
            length << std::fixed << std::setprecision(2)
                   << 1.0 + static_cast<double>(speculative.accepted_tokens) /
                                static_cast<double>(speculative.rounds)
                   << " tok/round";
            print_metric(backend + " acceptance length", length.str());
        }
        if (!speculative.accepted_per_position.empty()) {
            std::ostringstream positions;
            for (std::size_t i = 0; i < speculative.accepted_per_position.size(); ++i) {
                if (i != 0) { positions << ','; }
                positions << speculative.accepted_per_position[i];
            }
            print_metric(backend + " accepted by pos", positions.str());
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const ninfer::cli::Options cli = ninfer::cli::parse_options(argc, argv);
        if (cli.help_requested) {
            std::cout << ninfer::cli::usage_text(argv[0]);
            return 0;
        }

        if (cli.sampling.p_less) {
            std::cerr << ninfer::kPLessSamplingIgnoredParamsWarning << '\n';
        }

        ninfer::PromptInput input =
            cli.messages_path.empty()
                ? ninfer::product::prompt_from_text(cli.prompt, cli.enable_thinking)
                : ninfer::product::prompt_from_messages(cli.messages_path, cli.enable_thinking,
                                                        cli.enable_vision);
        input.options.reasoning_effort = cli.reasoning_effort;
        if (cli.json_object || !cli.json_schema_path.empty() || !cli.grammar_path.empty()) {
            ninfer::OutputConstraint constraint;
            if (!cli.json_schema_path.empty() || !cli.grammar_path.empty()) {
                const bool schema = !cli.json_schema_path.empty();
                const auto& path  = schema ? cli.json_schema_path : cli.grammar_path;
                std::ifstream file(path, std::ios::binary);
                if (!file) {
                    throw std::runtime_error("cannot read output constraint: " + path.string());
                }
                std::ostringstream source;
                source << file.rdbuf();
                if (file.bad() || source.bad()) {
                    throw std::runtime_error("failed reading output constraint: " + path.string());
                }
                constraint.kind   = schema ? ninfer::OutputConstraintKind::JsonSchema
                                           : ninfer::OutputConstraintKind::Grammar;
                constraint.source = std::move(source).str();
            }
            input.options.output_constraint = std::move(constraint);
        }

        ninfer::RequestOptions request;
        request.execution.sampling                   = cli.sampling;
        request.execution.requested_output_tokens    = cli.max_new;
        request.execution.capture_context_checkpoint = cli.capture_context_checkpoint;
        request.stop.token_ids                       = cli.stop_token_ids;
        request.stop.strings                         = cli.stop_strings;
        request.output.thinking_token_budget         = cli.thinking_token_budget;
        request.output.raw                           = cli.raw_output;

        std::cerr << "phase       detail                      elapsed/progress\n";
        ninfer::product::LoadProgressRenderer load_progress(
            std::cerr, ninfer::product::stderr_load_progress_options());
        ninfer::EngineOptions engine_options;
        engine_options.artifact_path            = cli.artifact_path;
        engine_options.device                   = cli.device;
        engine_options.max_context              = cli.max_context;
        engine_options.kv_capacity              = cli.kv_capacity;
        engine_options.kv_idle_timeout          = cli.kv_idle_timeout;
        engine_options.kv_idle_headroom         = cli.kv_idle_headroom;
        engine_options.kv_expert_floor          = cli.kv_expert_floor;
        engine_options.kv_idle_floor_timeout    = cli.kv_idle_floor_timeout;
        engine_options.kv_idle_tool_timeout     = cli.kv_idle_tool_timeout;
        engine_options.kv_ram_capacity_bytes    = cli.kv_ram_capacity_bytes;
        engine_options.kv_ram_system_prompts    = cli.kv_ram_system_prompts;
        engine_options.kv_disk_capacity_bytes   = cli.kv_disk_capacity_bytes;
        engine_options.kv_disk_location         = cli.kv_disk_location;
        engine_options.kv_disk_compress         = cli.kv_disk_compress;
        engine_options.context_checkpoint_marks = cli.context_checkpoint_marks;
        engine_options.prefill_chunk            = ninfer::product::resolve_prefill_chunk_startup(
            cli.artifact_path, cli.prefill_chunk_selection, cli.prefill_chunk);
        engine_options.mixed_forward = 0;
        engine_options.kv_cache      = ninfer::product::resolve_kv_cache_startup(
            cli.artifact_path, cli.kv_cache_selection, cli.kv_cache);
        engine_options.sage_attn   = cli.sage_attn;
        engine_options.keep_frac   = cli.keep_frac;
        engine_options.xattn_tau   = cli.xattn_tau;
        engine_options.speculative = ninfer::product::resolve_speculative_startup(
            cli.artifact_path, cli.speculative_selection, cli.speculative, cli.expert_helper_pci);
        engine_options.enable_vision              = cli.enable_vision;
        engine_options.use_cuda_graph             = cli.use_cuda_graph;
        engine_options.ngram_table_path           = cli.ngram_table_path;
        engine_options.ngram_ram_capacity_bytes   = cli.ngram_ram_capacity_bytes;
        engine_options.expert_ram_capacity_bytes  = cli.expert_ram_capacity_bytes;
        engine_options.expert_route_profile_path  = cli.expert_route_profile_path;
        engine_options.speculation_log_path       = cli.speculation_log_path;
        engine_options.expert_helper_pci          = cli.expert_helper_pci;
        engine_options.expert_helper_dispatch     = cli.expert_helper_dispatch;
        engine_options.expert_helper_return       = cli.expert_helper_return;
        engine_options.routed_prepare             = cli.routed_prepare;
        engine_options.expert_counts_path         = cli.expert_counts_path;
        engine_options.expert_counts_history_path = cli.expert_counts_history_path;
        engine_options.expert_mirror_any          = cli.expert_mirror_any;
        engine_options.output_head                = cli.output_head;
        engine_options.expert_residency           = cli.expert_residency;
        engine_options.qsa_select_budget          = cli.qsa_select_budget;
        engine_options.expert_prefill_activation  = cli.expert_prefill_activation;
        engine_options.load_progress              = load_progress.callback();

        const auto load_started = Clock::now();
        ninfer::Engine engine(std::move(engine_options));
        const double load_wall = std::chrono::duration<double>(Clock::now() - load_started).count();
        print_load_summary(engine.load_summary(), load_wall);
        engine.reset_memory_peaks();

        ninfer::PreparedPrompt prompt = engine.prepare(std::move(input));

        StreamingSink sink;
        ninfer::GenerationHandle generation =
            engine.submit(std::move(prompt), std::move(request), ninfer::OutputDelivery::Streaming);
        const ninfer::ResolvedSamplingParameters sampling = generation.resolved_sampling();
        const ninfer::GenerationResult result             = generation.wait(&sink);
        sink.finish_streams();
        if (!result.tool_calls.empty()) {
            auto calls = nlohmann::ordered_json::array();
            for (const auto& call : result.tool_calls) {
                calls.push_back(
                    {{"id", call.id},
                     {"type", "function"},
                     {"function", {{"name", call.name}, {"arguments", call.arguments_json}}}});
            }
            std::cout << nlohmann::ordered_json{{"tool_calls", std::move(calls)}}.dump() << '\n';
        }

        if (cli.print_token_ids) {
            std::cerr << std::left << std::setw(12) << "tokens" << std::setw(26) << "generated ids";
            for (std::size_t i = 0; i < result.generated_token_ids.size(); ++i) {
                if (i != 0) { std::cerr << ' '; }
                std::cerr << result.generated_token_ids[i];
            }
            std::cerr << '\n';
        }
        print_generation_summary(result, sampling, engine.memory_summary(), engine.runtime_stats());
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        std::cerr << ninfer::cli::usage_text(argv[0]);
        return 1;
    }
}
