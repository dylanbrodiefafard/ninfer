#include "ninfer_bench_support.h"

#include "ninfer/engine.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <atomic>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

std::string command_line(int argc, char** argv) {
    std::ostringstream out;
    for (int i = 0; i < argc; ++i) {
        if (i != 0) { out << ' '; }
        out << argv[i];
    }
    return out.str();
}

std::string cuda_version_string(int version) {
    if (version <= 0) { return {}; }
    return std::to_string(version / 1000) + "." + std::to_string((version % 1000) / 10);
}

void fill_cuda_environment(ninfer::bench::BenchEnvironment& env, int device) {
    env.device_id       = device;
    int runtime_version = 0;
    if (cudaRuntimeGetVersion(&runtime_version) == cudaSuccess) {
        env.cuda_runtime_version = cuda_version_string(runtime_version);
    }
    int driver_version = 0;
    if (cudaDriverGetVersion(&driver_version) == cudaSuccess) {
        env.cuda_driver_version = cuda_version_string(driver_version);
    }
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, device) == cudaSuccess) {
        env.gpu_name = properties.name;
    }
}

void require_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

bool has_decode_tests(const std::vector<ninfer::bench::BenchTest>& tests) {
    for (const auto& test : tests) {
        if (test.has_decode()) { return true; }
    }
    return false;
}

ninfer::RequestOptions benchmark_request(const ninfer::bench::BenchTest& test, bool prefix_reuse) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = test.requested_output_tokens();
    options.execution.allow_prefix_reuse      = prefix_reuse;
    options.execution.sampling.temperature    = 0.0F;
    options.stop.include_model_defaults       = false;
    options.output.raw                        = true;
    options.output.preserve_special_tokens    = true;
    return options;
}

ninfer::GenerationResult consume_generation(ninfer::GenerationResult generated,
                                            const ninfer::bench::BenchTest& test,
                                            std::uint32_t expected, const char* phase) {
    if (generated.generated_token_ids.size() != expected) {
        throw std::runtime_error(test.label + std::string(phase) + " generated " +
                                 std::to_string(generated.generated_token_ids.size()) +
                                 " tokens; expected " + std::to_string(expected));
    }
    if (generated.finish_reason != ninfer::FinishReason::OutputLimit) {
        throw std::runtime_error(test.label + std::string(phase) +
                                 " did not finish at the requested output limit");
    }
    return generated;
}

ninfer::bench::RepTiming fold_lane_results(const std::vector<ninfer::GenerationResult>& generated,
                                           std::uint32_t expected_per_lane) {
    ninfer::bench::RepTiming timing;
    timing.timings                 = generated.front().timings;
    timing.speculative             = generated.front().speculative;
    timing.generated_output_tokens = expected_per_lane;
    if (generated.size() == 1) { return timing; }

    timing.generated_output_tokens =
        expected_per_lane * static_cast<std::uint32_t>(generated.size());
    for (std::size_t i = 1; i < generated.size(); ++i) {
        const ninfer::GenerationResult& result = generated[i];
        timing.timings.prepare_seconds =
            std::max(timing.timings.prepare_seconds, result.timings.prepare_seconds);
        timing.timings.vision_seconds =
            std::max(timing.timings.vision_seconds, result.timings.vision_seconds);
        timing.timings.prefill_seconds =
            std::max(timing.timings.prefill_seconds, result.timings.prefill_seconds);
        timing.timings.decode_seconds =
            std::max(timing.timings.decode_seconds, result.timings.decode_seconds);
        timing.timings.total_seconds =
            std::max(timing.timings.total_seconds, result.timings.total_seconds);
        const ninfer::SpeculativeStats& in = result.speculative;
        timing.speculative.enabled         = timing.speculative.enabled || in.enabled;
        timing.speculative.draft_window =
            std::max(timing.speculative.draft_window, in.draft_window);
        timing.speculative.rounds += in.rounds;
        timing.speculative.drafted_tokens += in.drafted_tokens;
        timing.speculative.accepted_tokens += in.accepted_tokens;
        timing.speculative.fallback_steps += in.fallback_steps;
        if (timing.speculative.accepted_per_position.size() < in.accepted_per_position.size()) {
            timing.speculative.accepted_per_position.resize(in.accepted_per_position.size());
        }
        for (std::size_t j = 0; j < in.accepted_per_position.size(); ++j) {
            timing.speculative.accepted_per_position[j] += in.accepted_per_position[j];
        }
        timing.speculative.live_draft_tokens = in.live_draft_tokens;
        if (timing.speculative.rounds_per_draft.size() < in.rounds_per_draft.size()) {
            timing.speculative.rounds_per_draft.resize(in.rounds_per_draft.size());
        }
        for (std::size_t j = 0; j < in.rounds_per_draft.size(); ++j) {
            timing.speculative.rounds_per_draft[j] += in.rounds_per_draft[j];
        }
    }
    return timing;
}

ninfer::bench::RepTiming run_repetition(ninfer::Engine& engine,
                                        const ninfer::bench::BenchTest& test,
                                        const std::vector<ninfer::TokenId>& corpus,
                                        std::uint32_t concurrency) {
    const int prompt_tokens      = test.kind == ninfer::bench::TestKind::Decode
                                       ? ninfer::bench::kDecodeSeedTokens
                                       : test.n_prompt;
    const std::uint32_t expected = test.requested_output_tokens();
    const bool isolate_batched_decode =
        concurrency > 1 && test.kind == ninfer::bench::TestKind::PrefillDecode;

    if (concurrency <= 1) {
        const ninfer::RequestOptions request = benchmark_request(test, false);
        auto prompt =
            engine.prepare_tokens(ninfer::bench::prompt_slice(corpus, prompt_tokens), false);
        const auto wave_start           = std::chrono::steady_clock::now();
        ninfer::GenerationResult result = engine.generate(std::move(prompt), request);
        const auto wave_end             = std::chrono::steady_clock::now();
        std::vector<ninfer::GenerationResult> generated;
        generated.push_back(consume_generation(std::move(result), test, expected, ""));
        ninfer::bench::RepTiming timing = fold_lane_results(generated, expected);
        timing.wave_seconds = std::chrono::duration<double>(wave_end - wave_start).count();
        return timing;
    }

    if (isolate_batched_decode) {
        ninfer::RequestOptions seed            = benchmark_request(test, true);
        seed.execution.requested_output_tokens = 1;
        std::vector<std::vector<ninfer::TokenId>> histories;
        histories.reserve(concurrency);
        for (std::uint32_t lane = 0; lane < concurrency; ++lane) {
            std::vector<ninfer::TokenId> tokens =
                ninfer::bench::prompt_slice(corpus, prompt_tokens, lane);
            ninfer::GenerationResult seeded = consume_generation(
                engine.generate(engine.prepare_tokens(tokens, true), seed), test, 1, " seed");
            tokens.insert(tokens.end(), seeded.generated_token_ids.begin(),
                          seeded.generated_token_ids.end());
            histories.push_back(std::move(tokens));
        }

        const ninfer::RequestOptions decode = benchmark_request(test, true);
        std::vector<ninfer::PreparedPrompt> prompts;
        prompts.reserve(concurrency);
        for (std::uint32_t lane = 0; lane < concurrency; ++lane) {
            prompts.push_back(engine.prepare_tokens(histories[lane], true));
        }
        std::vector<ninfer::GenerationHandle> handles;
        handles.reserve(concurrency);
        const auto wave_start = std::chrono::steady_clock::now();
        for (std::uint32_t lane = 0; lane < concurrency; ++lane) {
            handles.push_back(engine.submit(std::move(prompts[lane]), decode));
        }
        std::vector<ninfer::GenerationResult> generated;
        generated.reserve(concurrency);
        auto wave_end = wave_start;
        for (std::uint32_t lane = 0; lane < concurrency; ++lane) {
            ninfer::GenerationResult result = handles[lane].wait();
            if (lane + 1 == concurrency) { wave_end = std::chrono::steady_clock::now(); }
            generated.push_back(std::move(result));
        }
        for (std::uint32_t lane = 0; lane < concurrency; ++lane) {
            ninfer::GenerationResult& result = generated[lane];
            result = consume_generation(std::move(result), test, expected, " decode");
            if (result.prefix_reuse_path == ninfer::PrefixReusePath::FullReset ||
                result.reused_prompt_tokens < static_cast<std::uint32_t>(prompt_tokens)) {
                throw std::runtime_error(
                    test.label + " concurrency-" + std::to_string(concurrency) +
                    " decode isolation missed prefix reuse on lane " + std::to_string(lane) +
                    " (path=" + std::to_string(static_cast<int>(result.prefix_reuse_path)) +
                    " reused=" + std::to_string(result.reused_prompt_tokens) +
                    " prompt=" + std::to_string(prompt_tokens) +
                    " history=" + std::to_string(histories[lane].size()) + ")");
            }
        }
        ninfer::bench::RepTiming timing = fold_lane_results(generated, expected);
        timing.timings.prefill_seconds  = 0.0;
        timing.wave_seconds = std::chrono::duration<double>(wave_end - wave_start).count();
        return timing;
    }

    const ninfer::RequestOptions request = benchmark_request(test, false);
    std::vector<ninfer::PreparedPrompt> prompts;
    prompts.reserve(concurrency);
    for (std::uint32_t lane = 0; lane < concurrency; ++lane) {
        prompts.push_back(
            engine.prepare_tokens(ninfer::bench::prompt_slice(corpus, prompt_tokens, lane), false));
    }
    std::vector<ninfer::GenerationHandle> handles;
    handles.reserve(concurrency);
    const auto wave_start = std::chrono::steady_clock::now();
    for (std::uint32_t lane = 0; lane < concurrency; ++lane) {
        handles.push_back(engine.submit(std::move(prompts[lane]), request));
    }
    std::vector<ninfer::GenerationResult> generated;
    generated.reserve(concurrency);
    auto wave_end = wave_start;
    for (auto& handle : handles) {
        ninfer::GenerationResult result = handle.wait();
        if (&handle == &handles.back()) { wave_end = std::chrono::steady_clock::now(); }
        generated.push_back(std::move(result));
    }
    for (ninfer::GenerationResult& result : generated) {
        result = consume_generation(std::move(result), test, expected, "");
    }
    ninfer::bench::RepTiming timing = fold_lane_results(generated, expected);
    timing.wave_seconds             = std::chrono::duration<double>(wave_end - wave_start).count();
    return timing;
}

void prime_decode_graph(ninfer::Engine& engine, ninfer::bench::BenchEnvironment& env,
                        const std::vector<ninfer::TokenId>& corpus) {
    if (!env.use_cuda_graph || env.decode_graph_prime_output_tokens == 0) { return; }
    const int decode_tokens = static_cast<int>(env.decode_graph_prime_output_tokens - 1);
    const ninfer::bench::BenchTest prime{ninfer::bench::TestKind::Decode, 0, decode_tokens,
                                         "decode-graph-prime"};
    (void)run_repetition(engine, prime, corpus, 1);
    if (env.concurrency > 1) { (void)run_repetition(engine, prime, corpus, env.concurrency); }
    env.decode_graph_primed = true;
}

// Context the contention mode needs: the contended prompts, and the decode lanes' prompts plus
// every token they may generate, with verify-width headroom.
std::uint32_t contention_max_context(const ninfer::bench::BenchOptions& options) {
    const auto [prompt_tokens, prompts] = options.contention.value();
    (void)prompts;
    constexpr std::uint32_t kHeadroom = 256;
    return std::max(static_cast<std::uint32_t>(prompt_tokens) + kHeadroom,
                    static_cast<std::uint32_t>(options.contention_context) +
                        ninfer::bench::kContentionDecodeTokens + kHeadroom);
}

ninfer::bench::ContentionWindow window_delta(const ninfer::RuntimeStats& begin,
                                             const ninfer::RuntimeStats& end,
                                             std::chrono::steady_clock::time_point begin_time,
                                             std::chrono::steady_clock::time_point end_time) {
    return {
        .seconds                 = std::chrono::duration<double>(end_time - begin_time).count(),
        .committed_decode_tokens = end.committed_decode_tokens - begin.committed_decode_tokens,
        .decode_rounds           = end.decode_rounds - begin.decode_rounds,
        .decode_row_rounds       = end.decode_row_rounds - begin.decode_row_rounds,
        .computed_prefill_tokens = end.computed_prefill_tokens - begin.computed_prefill_tokens,
    };
}

ninfer::bench::ContentionWindow decode_only_window(ninfer::Engine& engine) {
    const auto begin_time = std::chrono::steady_clock::now();
    const auto begin      = engine.runtime_stats();
    std::this_thread::sleep_for(
        std::chrono::duration<double>(ninfer::bench::kContentionDecodeWindowSeconds));
    const auto end = engine.runtime_stats();
    return window_delta(begin, end, begin_time, std::chrono::steady_clock::now());
}

// Background decode lanes decode while the contended prompts prefill one after another; the
// windows are RuntimeStats deltas, so they count only the Engine's own work.
ninfer::bench::ContentionResult run_contention(ninfer::Engine& engine,
                                               const ninfer::bench::BenchOptions& options,
                                               const std::vector<ninfer::TokenId>& corpus) {
    const auto [prompt_tokens, prompts] = options.contention.value();
    const std::uint32_t lanes = options.contention_lanes.value_or(options.concurrency - 1);
    constexpr std::size_t kLaneCorpusStride   = 4099;
    constexpr std::size_t kPromptCorpusOffset = 20011;
    constexpr std::size_t kPromptCorpusStride = 7919;
    // Decode-ready rounds run before the first window so the decode graphs are warm.
    constexpr std::uint64_t kSettleRounds = 16;

    ninfer::bench::ContentionResult result;
    result.prompt_tokens  = prompt_tokens;
    result.prompts        = prompts;
    result.context_tokens = options.contention_context;
    result.lanes          = lanes;

    ninfer::RequestOptions decode_request;
    decode_request.execution.requested_output_tokens = ninfer::bench::kContentionDecodeTokens;
    decode_request.execution.allow_prefix_reuse      = false;
    decode_request.execution.sampling.temperature    = 0.0F;
    decode_request.stop.include_model_defaults       = false;
    decode_request.output.raw                        = true;
    decode_request.output.preserve_special_tokens    = true;

    std::atomic<bool> stop_decode{false};
    std::vector<ninfer::GenerationHandle> handles;
    handles.reserve(lanes);
    for (std::uint32_t lane = 0; lane < lanes; ++lane) {
        handles.push_back(engine.submit(
            engine.prepare_tokens(ninfer::bench::prompt_slice(corpus, options.contention_context,
                                                              kLaneCorpusStride * lane),
                                  false),
            decode_request));
    }
    std::vector<std::optional<ninfer::GenerationResult>> decoded(lanes);
    std::vector<std::exception_ptr> decode_errors(lanes);
    // Lanes whose wait returned; any before the windows close invalidates the run.
    std::atomic<std::uint32_t> ended_lanes{0};
    std::vector<std::thread> waiters;
    waiters.reserve(lanes);
    const auto join_waiters = [&] {
        stop_decode.store(true);
        for (std::thread& waiter : waiters) { waiter.join(); }
        waiters.clear();
    };

    try {
        for (std::uint32_t lane = 0; lane < lanes; ++lane) {
            waiters.emplace_back([&, lane] {
                try {
                    decoded[lane] = handles[lane].wait(
                        nullptr, ninfer::CancellationView([&] { return stop_decode.load(); }));
                } catch (...) { decode_errors[lane] = std::current_exception(); }
                ended_lanes.fetch_add(1);
            });
        }
        std::optional<std::uint64_t> ready_rounds;
        for (;;) {
            if (ended_lanes.load() != 0) {
                throw std::runtime_error("a contention decode lane ended before the windows");
            }
            const ninfer::RuntimeStats stats = engine.runtime_stats();
            if (stats.decode_ready_requests == lanes && stats.prefilling_requests == 0 &&
                stats.waiting_requests == 0) {
                if (!ready_rounds) { ready_rounds = stats.decode_rounds; }
                if (stats.decode_rounds >= *ready_rounds + kSettleRounds) { break; }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }

        result.decode_only_before = decode_only_window(engine);

        const ninfer::RequestOptions prefill_request = benchmark_request(
            {ninfer::bench::TestKind::Prefill, prompt_tokens, 0, "contention"}, false);
        if (options.profile_measured) {
            require_cuda(cudaProfilerStart(), "contention cudaProfilerStart");
        }
        const auto contention_begin_time = std::chrono::steady_clock::now();
        const auto contention_begin      = engine.runtime_stats();
        for (int prompt = 0; prompt < prompts; ++prompt) {
            ninfer::PreparedPrompt prepared = engine.prepare_tokens(
                ninfer::bench::prompt_slice(
                    corpus, prompt_tokens,
                    kPromptCorpusOffset + kPromptCorpusStride * static_cast<std::size_t>(prompt)),
                false);
            const auto submitted = std::chrono::steady_clock::now();
            ninfer::GenerationResult generated =
                engine.submit(std::move(prepared), prefill_request).wait();
            if (generated.generated_token_ids.size() != 1) {
                throw std::runtime_error("contended prompt did not generate one token");
            }
            result.ttft_seconds.push_back(
                std::chrono::duration<double>(std::chrono::steady_clock::now() - submitted)
                    .count());
        }
        result.contention = window_delta(contention_begin, engine.runtime_stats(),
                                         contention_begin_time, std::chrono::steady_clock::now());

        if (options.profile_measured) {
            require_cuda(cudaProfilerStop(), "contention cudaProfilerStop");
        }
        result.decode_only_after = decode_only_window(engine);
        if (ended_lanes.load() != 0 || engine.runtime_stats().decode_ready_requests != lanes) {
            throw std::runtime_error(
                "a contention decode lane finished inside the measured windows");
        }
    } catch (...) {
        join_waiters();
        throw;
    }
    join_waiters();
    for (std::uint32_t lane = 0; lane < lanes; ++lane) {
        if (decode_errors[lane]) { std::rethrow_exception(decode_errors[lane]); }
    }
    return result;
}

void write_output(const ninfer::bench::BenchOptions& options, const std::string& text) {
    if (options.output_file.empty()) {
        std::cout << text;
        return;
    }
    const std::filesystem::path path(options.output_file);
    if (!path.parent_path().empty()) { std::filesystem::create_directories(path.parent_path()); }
    std::ofstream output(path);
    if (!output) { throw std::runtime_error("failed to open output file: " + options.output_file); }
    output << text;
    std::cout << "wrote " << options.output_file << '\n';
}

} // namespace

int main(int argc, char** argv) {
    ninfer::bench::BenchOptions options;
    try {
        options = ninfer::bench::parse_args(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "ninfer_bench: " << error.what() << '\n';
        return 2;
    }
    if (options.help_requested) {
        std::cout << ninfer::bench::usage_text(argc > 0 ? argv[0] : "ninfer_bench");
        return 0;
    }

    try {
        const std::vector<ninfer::TokenId> corpus =
            ninfer::bench::load_corpus_ids(options.corpus_path);
        const std::vector<ninfer::bench::BenchTest> tests =
            options.contention ? std::vector<ninfer::bench::BenchTest>{}
                               : ninfer::bench::expand_tests(options);
        if (options.profile_measured && !options.contention &&
            (tests.size() != 1 || options.repetitions != 1)) {
            throw std::invalid_argument(
                "--profile-measured requires --contention or exactly one benchmark test and -r 1");
        }
        ninfer::bench::validate_prompt_lengths(tests, corpus.size());
        const ninfer::SpeculativeOptions spec_options{options.spec_backend, options.draft_tokens,
                                                      options.proposal_head,
                                                      options.dflash_verify_width};
        const std::uint32_t max_context =
            options.contention
                ? options.max_context.value_or(contention_max_context(options))
                : ninfer::bench::resolve_max_context(tests, options.max_context, spec_options,
                                                     options.use_cuda_graph);

        ninfer::EngineOptions engine_options;
        engine_options.artifact_path   = options.artifact_path;
        engine_options.device          = options.device;
        engine_options.max_context     = max_context;
        engine_options.max_concurrency = options.concurrency;
        engine_options.kv_capacity     = ninfer::KvCapacityPolicy::explicit_capacity(
            ninfer::bench::concurrent_kv_capacity_tokens(max_context, options.concurrency));
        engine_options.prefill_chunk            = options.prefill_chunk;
        engine_options.mixed_forward            = options.mixed_forward;
        engine_options.mixed_forward_rounds     = options.mixed_forward_rounds;
        engine_options.mixed_forward_min_tokens = options.mixed_forward_min_tokens;
        engine_options.kv_cache                 = options.kv_cache;
        engine_options.sage_attn                = options.sage_attn;
        engine_options.keep_frac                = options.keep_frac;
        engine_options.xattn_tau                = options.xattn_tau;
        engine_options.speculative.backend =
            options.draft_tokens == 0 ? ninfer::SpeculativeBackend::None : options.spec_backend;
        engine_options.speculative.draft_tokens        = options.draft_tokens;
        engine_options.speculative.proposal_head       = options.proposal_head;
        engine_options.speculative.dflash_verify_width = options.dflash_verify_width;
        engine_options.speculative.adaptive_draft      = options.adaptive_draft;
        engine_options.use_cuda_graph                  = options.use_cuda_graph;
        engine_options.ngram_table_path                = options.ngram_table_path;
        engine_options.qsa_select_budget               = options.qsa_select_budget;
        engine_options.expert_prefill_activation       = options.expert_prefill_activation;

        ninfer::bench::BenchEnvironment env;
        env.artifact_path            = options.artifact_path;
        env.artifact_file_size_bytes = ninfer::bench::file_size_or_zero(options.artifact_path);
        env.max_context              = max_context;
        env.prefill_chunk            = options.prefill_chunk;
        env.mixed_forward            = options.mixed_forward;
        env.mixed_forward_rounds     = options.mixed_forward_rounds;
        env.mixed_forward_min_tokens = options.mixed_forward_min_tokens;
        env.kv_cache                 = options.kv_cache;
        env.sage_attn                = options.sage_attn;
        env.keep_frac                = options.keep_frac;
        env.xattn_tau                = options.xattn_tau;
        env.concurrency              = options.concurrency;
        env.speculative_backend =
            options.draft_tokens == 0 ? ninfer::SpeculativeBackend::None : options.spec_backend;
        env.draft_tokens        = options.draft_tokens;
        env.dflash_verify_width = options.dflash_verify_width;
        env.adaptive_draft      = options.adaptive_draft;
        env.proposal_head       = options.proposal_head;
        env.use_cuda_graph      = options.use_cuda_graph;
        env.repetitions         = options.repetitions;
        env.warmup              = options.warmup;
        env.corpus_path         = options.corpus_path;
        env.corpus_tokens       = corpus.size();
        if (options.use_cuda_graph && has_decode_tests(tests)) {
            env.decode_graph_prime_output_tokens =
                ninfer::bench::decode_graph_prime_output_tokens(spec_options);
        }

        std::cerr << "[ninfer_bench] loading " << options.artifact_path
                  << " (max_context=" << max_context << ", concurrency=" << options.concurrency
                  << ", kv_cache=" << ninfer::bench::kv_cache_name(options.kv_cache)
                  << (options.sage_attn ? ", sage_attn=1)\n" : ")\n");
        ninfer::Engine engine(std::move(engine_options));
        fill_cuda_environment(env, options.device);
        env.load   = engine.load_summary();
        env.memory = engine.memory_summary();

        if (options.contention) {
            const ninfer::bench::ContentionResult contention =
                run_contention(engine, options, corpus);
            write_output(options,
                         options.output == ninfer::bench::OutputFormat::Json
                             ? ninfer::bench::format_contention_json(
                                   env, command_line(argc, argv), contention,
                                   options.contention_baseline_prefill_tok_s)
                             : ninfer::bench::format_contention_table(
                                   env, contention, options.contention_baseline_prefill_tok_s));
            return 0;
        }

        prime_decode_graph(engine, env, corpus);

        std::vector<ninfer::bench::TestResult> results;
        results.reserve(tests.size());
        for (std::size_t i = 0; i < tests.size(); ++i) {
            const auto& test = tests[i];
            std::cerr << "[ninfer_bench] test " << (i + 1) << '/' << tests.size() << ' '
                      << test.label << ": warmup=" << options.warmup
                      << " reps=" << options.repetitions << '\n';

            ninfer::bench::TestResult result;
            result.test        = test;
            result.concurrency = options.concurrency;
            engine.reset_memory_peaks();
            for (int warmup = 0; warmup < options.warmup; ++warmup) {
                (void)run_repetition(engine, test, corpus, options.concurrency);
            }
            result.reps.reserve(static_cast<std::size_t>(options.repetitions));
            if (options.profile_measured) {
                require_cuda(cudaDeviceSynchronize(), "profile pre-boundary synchronize");
                require_cuda(cudaProfilerStart(), "cudaProfilerStart");
            }
            for (int repetition = 0; repetition < options.repetitions; ++repetition) {
                result.reps.push_back(run_repetition(engine, test, corpus, options.concurrency));
            }
            if (options.profile_measured) {
                require_cuda(cudaDeviceSynchronize(), "profile post-boundary synchronize");
                require_cuda(cudaProfilerStop(), "cudaProfilerStop");
            }
            const ninfer::MemorySummary memory    = engine.memory_summary();
            result.workspace_peak_bytes           = memory.workspace_logical_peak_bytes;
            result.workspace_allocator_peak_bytes = memory.workspace.peak_used_bytes;
            results.push_back(std::move(result));
        }

        std::string report;
        switch (options.output) {
        case ninfer::bench::OutputFormat::Table:
            report = ninfer::bench::format_table(env, results);
            break;
        case ninfer::bench::OutputFormat::Json:
            report = ninfer::bench::format_json(env, command_line(argc, argv), results);
            break;
        case ninfer::bench::OutputFormat::Csv:
            report = ninfer::bench::format_csv(env, results);
            break;
        }
        write_output(options, report);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ninfer_bench: " << error.what() << '\n';
        return 1;
    }
}
