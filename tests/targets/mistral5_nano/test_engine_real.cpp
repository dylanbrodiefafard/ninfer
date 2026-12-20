// mistral5-nano through the public Engine and its paged-Program EngineProgram on the real artifact
// (NINFER_MISTRAL5_NANO_WEIGHTS; exits 77 without it). One mode per run:
//   --engine      concurrent requests, solo repeatability, prefill interruption and cancellation;
//   --retained    exact-prefix reuse, output-tail reuse, disposable forks, cancellation frontiers,
//                 interleaved retained turns and page-pressure eviction;
//   --ram-tiers   rollback frontiers, suffix decode, disposable preservation and system-prompt
//                 anchors restored from the RAM tier;
//   --disk-tiers  the same restored from the SSD tier;
//   --live-tiers  live RAM suspension of a sampled request resumed on another lane;
//   --masked-mtp  capped greedy generation with K0, fixed K1 and fixed K3;
//   --tool-calls  a greedy tool call with K0 and fixed K3, then the answer to its result.
// A second argument, --mtp, runs the mode with the MTP drafter (adaptive K0-3, the CLI default;
// the engine and live-tier modes draft a fixed K3, since they compare seeded sampled runs).
// Each Engine places about 23 GiB of routed experts in VRAM and pins kExpertRamBytes of host
// memory; the rest is read from the artifact.

#include "ninfer/engine.h"

#include "artifact/reader.h"
#include "core/device.h"
#include "targets/mistral5_nano/impl/load/binder.h"
#include "targets/startup_options.h"
#include <ninfer/targets/mistral5_nano/package.h>
#include <ninfer/targets/qwen3_6/prepared_prompt.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace nano = ninfer::targets::mistral5_nano;

using Tokens = std::vector<ninfer::TokenId>;
using Clock  = std::chrono::steady_clock;

constexpr std::uint64_t kExpertRamBytes = std::uint64_t{8} << 30;

// Whether the run's Engines draft with the MTP head (the --mtp argument).
bool g_mtp = false;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

void require_equal(const Tokens& actual, const Tokens& expected, const std::string& label) {
    if (actual == expected) { return; }
    const auto mismatch =
        std::mismatch(actual.begin(), actual.end(), expected.begin(), expected.end());
    throw std::runtime_error(label + ": " + std::to_string(actual.size()) + " tokens against " +
                             std::to_string(expected.size()) + ", first difference at " +
                             std::to_string(mismatch.first - actual.begin()));
}

// Deterministic ordinary (non-special) Tekken ids; the content only needs to differ between
// prompts.
Tokens prompt_tokens(std::uint32_t count, std::uint32_t seed) {
    Tokens tokens(count);
    std::uint32_t state = seed;
    for (auto& token : tokens) {
        state = state * 1664525U + 1013904223U;
        token = static_cast<ninfer::TokenId>(1000U + (state >> 8) % 60000U);
    }
    return tokens;
}

ninfer::EngineOptions engine_options(const std::filesystem::path& artifact, std::uint32_t lanes,
                                     std::uint32_t context, std::uint32_t kv_tokens) {
    ninfer::EngineOptions options;
    options.artifact_path             = artifact;
    options.kv_cache                  = ninfer::KvCacheStorage::Fp8;
    options.expert_ram_capacity_bytes = kExpertRamBytes;
    options.max_concurrency           = lanes;
    options.max_context               = context;
    options.kv_capacity               = ninfer::KvCapacityPolicy::explicit_capacity(kv_tokens);
    if (g_mtp) {
        options.speculative.backend = ninfer::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens =
            static_cast<std::uint32_t>(ninfer::targets::kMistral5NanoDraftCeiling);
        options.speculative.adaptive_draft = true;
    }
    return options;
}

ninfer::RequestOptions greedy(std::uint32_t outputs) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = false;
    options.stop.include_model_defaults       = false;
    return options;
}

ninfer::RequestOptions reuse_options(std::uint32_t outputs, bool cache_write = true) {
    auto options                         = greedy(outputs);
    options.execution.allow_prefix_reuse = true;
    options.execution.cache_write        = cache_write;
    return options;
}

ninfer::GenerationResult run(ninfer::Engine& engine, const Tokens& prompt, std::uint32_t outputs) {
    return engine.generate(engine.prepare_tokens(prompt, false), greedy(outputs));
}

ninfer::GenerationResult reusable(ninfer::Engine& engine, const Tokens& prompt,
                                  std::uint32_t outputs = 1, bool cache_write = true) {
    return engine.generate(engine.prepare_tokens(prompt, true),
                           reuse_options(outputs, cache_write));
}

// --engine ----------------------------------------------------------------------------------

void engine_suite(const std::filesystem::path& artifact) {
    // A sampled round's tokens depend on its draft count and the adaptive picker's Engine-wide
    // evidence differs between the seeded runs, so the drafter drafts a fixed count.
    auto options                       = engine_options(artifact, 4, 16384, 4 * 16384);
    options.speculative.adaptive_draft = false;
    ninfer::Engine engine(options);

    // Concurrent requests share compact decode batches; each matches its own solo rerun only to
    // the batched-decode tolerance, so the check is completion and exact solo repeatability.
    std::vector<Tokens> prompts;
    std::vector<ninfer::GenerationHandle> handles;
    for (std::uint32_t i = 0; i < 4; ++i) {
        prompts.push_back(prompt_tokens(300 + 97 * i, 20 + i));
        handles.push_back(engine.submit(engine.prepare_tokens(prompts.back(), false), greedy(24)));
    }
    for (auto& handle : handles) {
        const auto result = handle.wait();
        require(result.finish_reason == ninfer::FinishReason::OutputLimit &&
                    result.generated_token_ids.size() == 24,
                "a concurrent request did not complete its output");
    }
    const auto solo = run(engine, prompts.front(), 24);
    require_equal(run(engine, prompts.front(), 24).generated_token_ids, solo.generated_token_ids,
                  "solo greedy rerun");

    // A seeded sampled request is reproducible.
    auto sampled                           = greedy(24);
    sampled.execution.sampling.temperature = 1.0F;
    sampled.execution.sampling.min_p       = 0.005F;
    sampled.execution.sampling.seed        = 11;
    const auto first  = engine.generate(engine.prepare_tokens(prompts[1], false), sampled);
    const auto second = engine.generate(engine.prepare_tokens(prompts[1], false), sampled);
    require_equal(second.generated_token_ids, first.generated_token_ids, "seeded sampled rerun");

    // A short request interrupts a long prefill at a completed chunk boundary on a spare lane.
    const Tokens long_prompt  = prompt_tokens(14000, 31);
    const Tokens short_prompt = prompt_tokens(64, 32);
    const auto short_solo     = run(engine, short_prompt, 8);
    auto long_handle          = engine.submit(engine.prepare_tokens(long_prompt, false), greedy(4));
    const auto computed       = engine.runtime_stats().computed_prefill_tokens;
    while (engine.runtime_stats().computed_prefill_tokens == computed) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const auto interrupting = run(engine, short_prompt, 8);
    const auto long_result  = long_handle.wait();
    require(long_result.finish_reason == ninfer::FinishReason::OutputLimit,
            "the interrupted long prefill did not finish");
    require(interrupting.timings.first_token_seconds < long_result.timings.first_token_seconds,
            "the short request waited for the whole long prefill");
    require(interrupting.generated_token_ids.size() == short_solo.generated_token_ids.size(),
            "the interrupting request lost output");

    // Cancellation during decode returns the committed tokens.
    const auto decoded = engine.runtime_stats().committed_decode_tokens;
    const ninfer::CancellationView cancel(
        [&] { return engine.runtime_stats().committed_decode_tokens >= decoded + 4; });
    const auto cancelled =
        engine.generate(engine.prepare_tokens(prompts[2], false), greedy(256), nullptr, cancel);
    require(cancelled.finish_reason == ninfer::FinishReason::Cancelled &&
                !cancelled.generated_token_ids.empty() &&
                cancelled.generated_token_ids.size() < 256,
            "decode cancellation failed");

    // A chat prompt through the Mistral v15 frontend: reasoning then content, ended by </s>.
    ninfer::PromptInput chat;
    chat.options.reasoning_effort = ninfer::ReasoningEffort::Low;
    chat.messages.push_back(ninfer::ChatMessage{
        .role  = ninfer::ChatRole::User,
        .parts = {ninfer::MessagePart{.text = "What is 2 + 3? Reply with the number only."}}});
    ninfer::RequestOptions chat_options;
    chat_options.execution.requested_output_tokens = 512;
    chat_options.execution.sampling.temperature    = 0.0F;
    const auto answer = engine.generate(engine.prepare(chat), chat_options);
    require(answer.finish_reason == ninfer::FinishReason::StopToken && !answer.reasoning.empty() &&
                answer.content.find('5') != std::string::npos,
            "the chat answer is not reasoning followed by 5: '" + answer.content + "'");
    std::cout << "Engine: C=4 completion, solo and seeded repeatability, prefill interruption, "
                 "decode cancellation and chat pass; answer '"
              << answer.content << "'\n";
}

// --retained --------------------------------------------------------------------------------

void retained_suite(const std::filesystem::path& artifact) {
    constexpr std::uint32_t kPool = 16384;
    ninfer::Engine engine(engine_options(artifact, 4, kPool, kPool));
    std::size_t cold_token_mismatches = 0;
    for (const std::uint32_t split : {63U, 64U, 65U, 4097U}) {
        const Tokens whole = prompt_tokens(split + 71U, split);
        const Tokens prefix(whole.begin(), whole.begin() + split);
        const auto cold = run(engine, whole, 1);
        (void)reusable(engine, prefix);
        const auto before = engine.runtime_stats().computed_prefill_tokens;
        const auto reused = reusable(engine, whole);
        require(reused.reused_prompt_tokens == split, "wrong retained prefix length");
        require(reused.prefix_reuse_source == ninfer::PrefixReuseSource::VramResident,
                "retained prefix reported the wrong source");
        require(engine.runtime_stats().computed_prefill_tokens - before == 71,
                "reuse computed more than its suffix");
        if (reused.generated_token_ids != cold.generated_token_ids) { ++cold_token_mismatches; }
        const auto exact = reusable(engine, whole);
        require(exact.reused_prompt_tokens == whole.size(),
                "exact hit did not reuse the whole prompt");
        require_equal(exact.generated_token_ids, reused.generated_token_ids, "exact hit");
    }
    const Tokens original = prompt_tokens(512, 888);
    const auto first      = reusable(engine, original, 8);
    Tokens turn           = original;
    turn.insert(turn.end(), first.generated_token_ids.begin(), first.generated_token_ids.end());
    require(reusable(engine, turn).reused_prompt_tokens == original.size() + 7,
            "output-tail reuse must exclude the sampled but unappended final token");

    // A disposable continuation forks to independent allocations and preserves its source.
    const Tokens source = prompt_tokens(1024, 901);
    (void)reusable(engine, source);
    Tokens branch     = source;
    const auto suffix = prompt_tokens(65, 902);
    branch.insert(branch.end(), suffix.begin(), suffix.end());
    const auto fork = reusable(engine, branch, 4, false);
    require(fork.reused_prompt_tokens == source.size(), "disposable request failed to fork");
    require(reusable(engine, source).reused_prompt_tokens == source.size(),
            "disposable request consumed its source");

    // Decode cancellation retains its exact committed frontier.
    const Tokens decode_prefix = prompt_tokens(512, 992);
    const auto decoded         = engine.runtime_stats().committed_decode_tokens;
    const ninfer::CancellationView decode_cancel(
        [&] { return engine.runtime_stats().committed_decode_tokens >= decoded + 8; });
    const auto decode_cancelled = engine.generate(engine.prepare_tokens(decode_prefix, true),
                                                  reuse_options(64), nullptr, decode_cancel);
    require(decode_cancelled.finish_reason == ninfer::FinishReason::Cancelled &&
                !decode_cancelled.generated_token_ids.empty(),
            "retained decode cancellation failed");
    Tokens continuation = decode_prefix;
    continuation.insert(continuation.end(), decode_cancelled.generated_token_ids.begin(),
                        decode_cancelled.generated_token_ids.end());
    const auto resumed = reusable(engine, continuation);
    require(resumed.reused_prompt_tokens >= continuation.size() - 1 &&
                resumed.reused_prompt_tokens <= continuation.size(),
            "decode cancellation did not retain its exact committed frontier");

    // Suffix prefill cancellation rolls back to the occupied prefix.
    const Tokens cancel_prefix = prompt_tokens(512, 903);
    (void)reusable(engine, cancel_prefix);
    Tokens cancelled_prompt = cancel_prefix;
    const auto long_suffix  = prompt_tokens(12000, 904);
    cancelled_prompt.insert(cancelled_prompt.end(), long_suffix.begin(), long_suffix.end());
    const auto computed = engine.runtime_stats().computed_prefill_tokens;
    const ninfer::CancellationView cancel(
        [&] { return engine.runtime_stats().computed_prefill_tokens > computed; });
    const auto cancelled = engine.generate(engine.prepare_tokens(cancelled_prompt, true),
                                           reuse_options(4), nullptr, cancel);
    require(cancelled.finish_reason == ninfer::FinishReason::Cancelled &&
                cancelled.generated_token_ids.empty(),
            "suffix prefill cancellation failed");
    require(reusable(engine, cancel_prefix).reused_prompt_tokens == cancel_prefix.size(),
            "cancelled suffix prefill lost its exact occupy frontier");

    // Interleaved turns retain four continuations and join one compact decode batch, after a
    // disposable request that needs almost the whole pool has reclaimed every idle lane.
    (void)reusable(engine, prompt_tokens(kPool - 1000, 11999), 1, false);
    std::vector<Tokens> agents;
    for (std::uint32_t i = 0; i < 4; ++i) {
        agents.push_back(prompt_tokens(1024 + i * 64, 10000 + i));
        (void)reusable(engine, agents.back());
    }
    std::vector<ninfer::GenerationHandle> handles;
    for (auto& agent : agents) {
        agent.push_back(7200);
        handles.push_back(engine.submit(engine.prepare_tokens(agent, true), reuse_options(8)));
    }
    for (std::size_t i = 0; i < handles.size(); ++i) {
        require(handles[i].wait().reused_prompt_tokens == agents[i].size() - 1,
                "an interleaved turn lost its retained lane");
    }

    // Page pressure reclaims idle retention, never active state; the evicted prefix is cold.
    (void)reusable(engine, prompt_tokens(kPool - 1000, 12000));
    const auto after_pressure = reusable(engine, agents.front());
    require(after_pressure.reused_prompt_tokens == 0,
            "page pressure did not evict the oldest idle prefix");
    std::cout << "retained Engine: exact hits, output tail, fork, cancellation frontiers, C=4 and "
                 "page pressure pass; cold top-1 mismatches="
              << cold_token_mismatches << '\n';
}

// --ram-tiers / --disk-tiers ----------------------------------------------------------------

void tier_suite(const std::filesystem::path& artifact, bool disk) {
    const auto directory =
        std::filesystem::temp_directory_path() /
        ("ninfer-nano-tier-" + std::to_string(Clock::now().time_since_epoch().count()));
    if (disk) {
        require(std::filesystem::create_directory(directory), "cannot create disk test directory");
    }
    try {
        auto options                  = engine_options(artifact, 1, 4096, 4096);
        options.kv_ram_capacity_bytes = std::size_t{512} << 20;
        options.kv_ram_system_prompts = 2;
        if (disk) {
            options.kv_disk_capacity_bytes = std::size_t{2048} << 20;
            options.kv_disk_location       = directory;
            options.kv_disk_compress       = ninfer::KvDiskCompress::Zstd;
        }
        ninfer::Engine engine(options);
        // The startup report reads the tier capacities from the memory summary.
        const ninfer::MemorySummary memory = engine.memory_summary();
        require(memory.kv_ram_capacity_bytes == options.kv_ram_capacity_bytes &&
                    memory.kv_disk_capacity_bytes == options.kv_disk_capacity_bytes,
                "the memory summary does not report the KV tier capacities");
        const Tokens prefix = prompt_tokens(512, 1701);
        Tokens extended     = prefix;
        const auto suffix   = prompt_tokens(65, 1702);
        extended.insert(extended.end(), suffix.begin(), suffix.end());
        const auto first  = reusable(engine, prefix);
        const auto direct = reusable(engine, extended, 8);
        require(direct.reused_prompt_tokens == prefix.size(),
                "tier reference did not use the direct retained prefix");
        (void)reusable(engine, prompt_tokens(600, 1800));
        if (disk) {
            // Let the rollback image's idle spill commit before adding eviction candidates: RAM
            // reclaim prefers ready durable entries, so evicting a filler does not prove that
            // the source left RAM.
            const auto deadline = Clock::now() + std::chrono::seconds(30);
            auto stats          = engine.runtime_stats();
            while (stats.kv_disk_captures == 0 && Clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                stats = engine.runtime_stats();
            }
            require(stats.kv_ram_captures == 1 && stats.kv_disk_captures == 1 &&
                        stats.kv_disk_entry_count == 1,
                    "rollback frontier did not become the sole durable SSD entry");
            // A Nano continuation is small, so filling the 512 MiB tier takes many fillers.
            for (std::uint32_t i = 1; i < 128 && stats.kv_ram_evictions == 0; ++i) {
                (void)reusable(engine, prompt_tokens(600, 1800 + i));
                stats = engine.runtime_stats();
            }
            require(stats.kv_ram_evictions > 0, "fillers did not force RAM reclaim");
        }
        const auto restored = reusable(engine, prefix);
        const auto expected_source =
            disk ? ninfer::PrefixReuseSource::HostDisk : ninfer::PrefixReuseSource::HostRam;
        require(restored.prefix_reuse_source == expected_source &&
                    restored.reused_prompt_tokens == prefix.size(),
                "rollback frontier was not restored from the expected tier");
        require_equal(restored.generated_token_ids, first.generated_token_ids,
                      "host-restored exact-prefix logits");
        require_equal(reusable(engine, extended, 8).generated_token_ids, direct.generated_token_ids,
                      "host-restored suffix and decode");
        // One lane forces a disposable turn to secure the original in RAM before releasing its
        // GPU state; its branch neither consumes nor persists that source.
        require(reusable(engine, prefix, 1, false).reused_prompt_tokens == prefix.size(),
                "RAM-backed disposable fork missed its source");
        const auto source_again = reusable(engine, prefix);
        require(source_again.reused_prompt_tokens == prefix.size(),
                "disposable host restore consumed its source");
        require_equal(source_again.generated_token_ids, first.generated_token_ids,
                      "disposable source preservation");

        // The system prompt's frontier, after [/SYSTEM_PROMPT], is anchored in RAM.
        ninfer::PromptInput chat;
        chat.messages = {
            ninfer::ChatMessage{
                .role  = ninfer::ChatRole::System,
                .parts = {ninfer::MessagePart{.text = "Answer briefly using plain text."}}},
            ninfer::ChatMessage{.role  = ninfer::ChatRole::User,
                                .parts = {ninfer::MessagePart{.text = "Name two prime numbers."}}}};
        auto prepared  = engine.prepare(chat);
        const auto ids = prepared.token_ids();
        std::string rendered;
        std::vector<std::size_t> byte_offsets;
        for (const auto token : ids) {
            rendered += engine.token_bytes(token);
            byte_offsets.push_back(rendered.size());
        }
        const auto close = rendered.find("[/SYSTEM_PROMPT]");
        require(close != std::string::npos, "the system prompt did not render");
        const auto found = std::find(byte_offsets.begin(), byte_offsets.end(),
                                     close + std::string_view("[/SYSTEM_PROMPT]").size());
        require(found != byte_offsets.end(), "system frontier is not an exact token boundary");
        const auto system_frontier = static_cast<std::uint32_t>(found - byte_offsets.begin() + 1);
        const Tokens system_tokens(ids.begin(), ids.begin() + system_frontier);
        const auto system_cold = run(engine, system_tokens, 1);
        (void)engine.generate(std::move(prepared), reuse_options(1));
        (void)reusable(engine, prompt_tokens(600, 1900));
        const auto system_restored = reusable(engine, system_tokens);
        require(system_restored.reused_prompt_tokens == system_frontier &&
                    system_restored.prefix_reuse_source == ninfer::PrefixReuseSource::HostRam,
                "exact system frontier did not restore from its RAM anchor");
        require_equal(system_restored.generated_token_ids, system_cold.generated_token_ids,
                      "system-prefix tail logits");
        const auto stats = engine.runtime_stats();
        std::cout << (disk ? "SSD" : "RAM")
                  << " Engine: rollback, exact hit, suffix/decode, disposable preservation and "
                     "system anchor pass; captures="
                  << stats.kv_ram_captures << " RAM restores=" << stats.kv_ram_restores
                  << " SSD captures=" << stats.kv_disk_captures << '\n';
    } catch (...) {
        if (disk) { std::filesystem::remove_all(directory); }
        throw;
    }
    if (disk) { std::filesystem::remove_all(directory); }
}

// --live-tiers ------------------------------------------------------------------------------

// A sampled request suspended to RAM after 8 of 16 tokens (at the first round boundary past them,
// with the drafter) and resumed on another lane produces the same 16 tokens as an uninterrupted
// run with the same windows. The drafter drafts a fixed count, since the adaptive picker's
// Engine-wide evidence differs between the runs and the tokens a sampled round draws depend on
// its draft count.
void live_tier_suite(const std::filesystem::path& artifact) {
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(artifact);
    const nano::LoadedModel model(reader, device);
    const auto frontend                = nano::Package::make_frontend(model);
    auto options                       = engine_options(artifact, 2, 1024, 2048);
    options.kv_ram_capacity_bytes      = std::size_t{1024} << 20;
    options.speculative.adaptive_draft = false;
    nano::EngineProgram program(model, options, device,
                                nano::EngineProgram::start_host_arenas(options, device));
    constexpr std::uint64_t owner = 71;
    const auto execute            = [&](bool suspend, bool relocate) {
        ninfer::runtime::ResolvedExecutionOptions execution;
        execution.requested_output_tokens    = 16;
        execution.reservation_window_tokens  = 4;
        execution.allow_prefix_reuse         = true;
        execution.sampling.temperature       = 0.8F;
        execution.sampling.top_k             = 20;
        execution.sampling.presence_penalty  = 0.4F;
        execution.sampling.frequency_penalty = 0.2F;
        execution.sampling.seed              = 73;
        auto prompt                          = frontend.prepare_tokens(prompt_tokens(65, 73), true);
        const auto base                      = program.plan_request_base(prompt, execution);
        require(base.summary().window_output_tokens == 4, "RAM-on initial window is not bounded");
        auto plan  = program.plan_request_for_lane(0, prompt, base);
        auto first = program.start_prefill_lane(0, std::move(prompt), std::move(plan), {},
                                                ninfer::runtime::PrefillPace::Exclusive);
        require(first.complete, "live tier fixture unexpectedly needs another prefill step");
        Tokens result{first.round.tokens.front()};
        program.resolve_prefill_lane(0, false);
        std::uint32_t lane = 0;
        bool grown         = false;
        bool suspended     = false;
        auto produced      = static_cast<std::uint32_t>(result.size());
        while (produced < 16) {
            if (!grown && produced >= 4) {
                require(program.grant_window(lane, program.plan_window(lane, 12)),
                        "window growth failed");
                grown = true;
            }
            if (!suspended && produced >= 8 && !suspend) {
                require(program.grant_window(lane, program.plan_window(lane, 16)),
                        "matched live window growth failed");
                suspended = true;
            }
            if (!suspended && produced >= 8 && suspend) {
                suspended         = true;
                const auto window = program.plan_window(lane, 16);
                require(program.reserve_suspension_credit(owner, window.suspension_bytes),
                        "live RAM credit failed");
                require(program.start_suspend(lane, owner), "live RAM capture failed");
                while (!program.suspension_ready(owner)) { std::this_thread::yield(); }
                program.finish_suspend(lane, owner);
                if (relocate) {
                    require(program.reserve_suspension_credit(owner + 1, std::size_t{1} << 20),
                            "cannot place a neighboring credit for the relocation case");
                }
                require(program.reserve_suspension_credit(owner, window.suspension_bytes +
                                                                     (std::size_t{1} << 20)),
                        "parked credit growth failed");
                // Another request occupies lane 0 so the resume must land elsewhere.
                auto noise           = frontend.prepare_tokens(prompt_tokens(8, 777), false);
                auto noise_execution = execution;
                noise_execution.allow_prefix_reuse = false;
                const auto noise_base = program.plan_request_base(noise, noise_execution);
                auto noise_plan       = program.plan_request_for_lane(0, noise, noise_base);
                (void)program.start_prefill_lane(0, std::move(noise), std::move(noise_plan), {},
                                                 ninfer::runtime::PrefillPace::Exclusive);
                program.resolve_prefill_lane(0, false);
                lane = 1;
                require(program.start_resume(lane, owner, program.plan_suspended_window(owner, 16)),
                        "live RAM restore failed");
                while (!program.resume_ready(owner)) { std::this_thread::yield(); }
                program.finish_resume(lane, owner);
                program.abort_lane(0);
            }
            const std::array<std::uint32_t, 1> lanes{lane};
            const std::array<ninfer::runtime::RoundBudget, 1> budget{{{16U - produced}}};
            const auto round = program.decode_batch(lanes, budget);
            const auto count = static_cast<std::uint32_t>(round.row_counts.front());
            result.insert(result.end(), round.tokens.begin(), round.tokens.begin() + count);
            produced += count;
            const std::array<std::uint32_t, 1> accepted{count};
            const std::array<std::uint8_t, 1> terminal{static_cast<std::uint8_t>(produced == 16)};
            const std::array<std::uint8_t, 1> flags{0};
            program.resolve_pending_batch(lanes, accepted, terminal, flags);
        }
        program.abort_lane(lane);
        if (suspend) { program.release_suspension_credit(owner); }
        if (relocate) { program.release_suspension_credit(owner + 1); }
        return result;
    };
    const auto uninterrupted = execute(false, false);
    require_equal(execute(true, false), uninterrupted,
                  "cross-lane live RAM resume after in-place credit growth");
    require_equal(execute(true, true), uninterrupted,
                  "cross-lane live RAM resume after relocated credit growth");
    std::cout << "live RAM: 4 -> 12 -> 16 output windows; cross-lane resume preserves all 16 "
                 "sampled tokens with penalties\n";
}

void masked_mtp_suite(const std::filesystem::path& artifact) {
    constexpr std::uint32_t cap = 16;
    ninfer::PromptInput prompt;
    prompt.messages.push_back({
        .role  = ninfer::ChatRole::User,
        .parts = {{.text = "Explain why binary search works and give a worked example."}},
    });
    prompt.options.reasoning_effort      = ninfer::ReasoningEffort::High;
    auto request                         = greedy(256);
    request.stop.include_model_defaults  = true;
    request.output.thinking_token_budget = cap;

    Tokens baseline;
    for (const std::uint32_t k : {0U, 1U, 3U}) {
        auto options = engine_options(artifact, 1, 4096, 4096);
        options.expert_ram_capacity_bytes.reset();
        if (k != 0) {
            options.speculative.backend        = ninfer::SpeculativeBackend::Mtp;
            options.speculative.draft_tokens   = k;
            options.speculative.adaptive_draft = false;
        }
        ninfer::Engine engine(options);
        const auto result = engine.generate(engine.prepare(prompt), request);
        require(result.reasoning_limit.used_tokens == cap &&
                    result.reasoning_limit.forced_closes == 1 && !result.content.empty() &&
                    result.generated_token_ids.size() > cap + 2 &&
                    result.generated_token_ids.front() == 34 &&
                    result.generated_token_ids[cap + 1] == 35,
                "masked MTP must close exactly at the reasoning cap and answer");
        if (k == 0) {
            baseline = result.generated_token_ids;
        } else {
            require_equal(result.generated_token_ids, baseline, "capped greedy MTP");
            require(result.speculative.drafted_tokens > 0 && result.speculative.accepted_tokens > 0,
                    "capped greedy MTP must draft and accept tokens");
        }
        std::cout << "K" << k << ": " << result.generated_token_ids.size() << " generated, "
                  << result.speculative.drafted_tokens << " drafted, "
                  << result.speculative.accepted_tokens << " accepted, "
                  << result.timings.decode_seconds << " s decode\n";
    }
}

void tool_call_suite(const std::filesystem::path& artifact) {
    ninfer::PromptInput prompt;
    prompt.messages.push_back({
        .role  = ninfer::ChatRole::User,
        .parts = {{.text = "What is the weather in Paris right now? Use the weather tool."}},
    });
    prompt.options.reasoning_effort = ninfer::ReasoningEffort::Low;
    prompt.options.tool_jsons       = {
        R"({"type":"function","function":{"name":"get_weather","description":"Current weather for a city","strict":true,"parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}})",
        R"({"type":"function","function":{"name":"get_time","description":"Current time in a time zone","parameters":{"type":"object","properties":{"zone":{"type":"string"}}}}})",
    };
    auto request                        = greedy(512);
    request.stop.include_model_defaults = true;

    // A request the model answers in text under auto, for the forced choices.
    ninfer::PromptInput chat = prompt;
    chat.messages            = {{.role  = ninfer::ChatRole::User,
                                 .parts = {{.text = "Reply with the single word: hello."}}}};
    const ninfer::ToolChoice required{.kind          = ninfer::ToolChoiceKind::Required,
                                      .function_name = {}};
    const ninfer::ToolChoice named{.kind          = ninfer::ToolChoiceKind::Named,
                                   .function_name = "get_time"};
    std::array<Tokens, 3> forced_baselines;

    Tokens baseline;
    ninfer::ToolCall call;
    for (const std::uint32_t k : {0U, 3U}) {
        auto options = engine_options(artifact, 1, 4096, 4096);
        options.expert_ram_capacity_bytes.reset();
        if (k != 0) {
            options.speculative.backend        = ninfer::SpeculativeBackend::Mtp;
            options.speculative.draft_tokens   = k;
            options.speculative.adaptive_draft = false;
        }
        ninfer::Engine engine(options);
        const auto result = engine.generate(engine.prepare(prompt), request);
        require(
            result.finish_reason == ninfer::FinishReason::StopToken &&
                result.tool_calls.size() == 1 && result.tool_calls[0].name == "get_weather" &&
                nlohmann::json::parse(result.tool_calls[0].arguments_json).at("city").is_string(),
            "the model must call get_weather with a city and stop");
        if (k == 0) {
            baseline = result.generated_token_ids;
            call     = result.tool_calls[0];

            // The call and its result in history: the next turn answers in text.
            ninfer::PromptInput follow_up = prompt;
            call.id                       = "call0";
            follow_up.messages.push_back({.role              = ninfer::ChatRole::Assistant,
                                          .reasoning_content = result.reasoning,
                                          .tool_calls        = {call}});
            follow_up.messages.push_back({.role         = ninfer::ChatRole::Tool,
                                          .parts        = {{.text = R"({"celsius": 18})"}},
                                          .tool_call_id = "call0"});
            const auto answer = engine.generate(engine.prepare(follow_up), request);
            require(answer.finish_reason == ninfer::FinishReason::StopToken &&
                        answer.tool_calls.empty() && answer.content.find("18") != std::string::npos,
                    "the answer to a tool result must use it in text");
            std::cout << "call " << call.name << call.arguments_json
                      << "; answer: " << answer.content << '\n';
        } else {
            require_equal(result.generated_token_ids, baseline, "greedy tool call with MTP");
            require(result.speculative.drafted_tokens > 0 && result.speculative.accepted_tokens > 0,
                    "a greedy tool call with MTP must draft and accept tokens");
        }
        std::cout << "K" << k << ": " << result.generated_token_ids.size() << " generated, "
                  << result.speculative.drafted_tokens << " drafted, "
                  << result.speculative.accepted_tokens << " accepted\n";

        // Forced choices turn the text answer into calls, also through drafted rounds and a
        // reasoning close forced by a one-token budget.
        if (k == 0) {
            const auto text = engine.generate(engine.prepare(chat), request);
            require(text.finish_reason == ninfer::FinishReason::StopToken &&
                        text.tool_calls.empty() && !text.content.empty(),
                    "the model must answer the forced-choice probe in text under auto");
            std::cout << "auto: " << text.content << '\n';
        }
        std::size_t index = 0;
        for (const auto& [choice, budget] :
             {std::pair{required, std::uint32_t{0}}, std::pair{named, std::uint32_t{0}},
              std::pair{required, std::uint32_t{1}}}) {
            ninfer::PromptInput forced_prompt = chat;
            forced_prompt.options.tool_choice = choice;
            auto forced_request               = request;
            if (budget != 0) { forced_request.output.thinking_token_budget = budget; }
            const auto forced = engine.generate(engine.prepare(forced_prompt), forced_request);
            require(forced.finish_reason == ninfer::FinishReason::StopToken &&
                        !forced.tool_calls.empty() &&
                        std::ranges::all_of(forced.tool_calls,
                                            [&](const ninfer::ToolCall& made) {
                                                return choice.kind !=
                                                           ninfer::ToolChoiceKind::Named ||
                                                       made.name == choice.function_name;
                                            }),
                    "a forced tool choice must end in calls to an admitted tool");
            if (k == 0) {
                forced_baselines.at(index) = forced.generated_token_ids;
                std::cout << "forced " << index << ": " << forced.tool_calls.size() << " call(s), "
                          << forced.tool_calls[0].name << forced.tool_calls[0].arguments_json
                          << ", reasoning closes forced " << forced.reasoning_limit.forced_closes
                          << '\n';
            } else {
                require_equal(forced.generated_token_ids, forced_baselines.at(index),
                              "greedy forced tool call with MTP");
            }
            ++index;
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    const char* weights = std::getenv("NINFER_MISTRAL5_NANO_WEIGHTS");
    if (weights == nullptr || *weights == '\0') {
        std::cout << "SKIP: NINFER_MISTRAL5_NANO_WEIGHTS is unset\n";
        return 77;
    }
    if (argc < 2 || argc > 3 || (argc == 3 && std::string_view(argv[2]) != "--mtp")) {
        std::cerr << "usage: " << argv[0]
                  << " --engine|--retained|--ram-tiers|--disk-tiers|--live-tiers|--masked-mtp|"
                     "--tool-calls [--mtp]\n";
        return 2;
    }
    g_mtp = argc == 3;
    const std::filesystem::path artifact(weights);
    const std::string_view mode(argv[1]);
    try {
        if (mode == "--engine") {
            engine_suite(artifact);
        } else if (mode == "--retained") {
            retained_suite(artifact);
        } else if (mode == "--ram-tiers" || mode == "--disk-tiers") {
            tier_suite(artifact, mode == "--disk-tiers");
        } else if (mode == "--live-tiers") {
            live_tier_suite(artifact);
        } else if (mode == "--masked-mtp" && !g_mtp) {
            masked_mtp_suite(artifact);
        } else if (mode == "--tool-calls" && !g_mtp) {
            tool_call_suite(artifact);
        } else {
            std::cerr << "unknown mode " << mode << '\n';
            return 2;
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << mode << (g_mtp ? " --mtp" : "") << ": " << error.what() << '\n';
        return 1;
    }
    return 0;
}
