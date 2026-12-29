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
//   --tool-calls  a greedy tool call with K0 and fixed K3, then the answer to its result;
//   --loops       four chats whose tool arguments must repeat, cut and drawn again beside each
//                 other in a KV pool without a spare page, then a next turn of each;
//   --helper-replay  with an expert helper, everything of helper_replay_cases.h: placement, 13 and
//                 16 chats, prefill staging, interruption, cancellation, forks, a full KV pool,
//                 a return from RAM and the expert floor, held to the model without a helper.
// A second argument, --mtp, runs the mode with the MTP drafter (adaptive K0-3, the CLI default;
// the engine and live-tier modes draft a fixed K3, since they compare seeded sampled runs).
// --with-helper runs the engine, live-tiers and loops modes with the expert helper at
// NINFER_MISTRAL5_NANO_HELPER_PCI (exits 77 without it), plus a second card when
// NINFER_MISTRAL5_NANO_HELPER2_PCI is set. The expert cache follows earlier traffic
// and moves terms of the sums between the cards, so a repeated request may part from its first run
// at a near tie: these modes then check the scheduling and reuse only, --live-tiers also the
// resumed outputs' log probabilities by replay.
// Every Engine writes the idle log, and at the end tools/debug/kv_idle/analyze_idle_log.py must
// accept each session: it follows every chat and checks the pool's pages on every line.
// Each Engine places about 23 GiB of routed experts in VRAM and pins kExpertRamBytes of host
// memory; the rest is read from the artifact.

#include "ninfer/engine.h"

#include "artifact/reader.h"
#include "core/device.h"
#include "core/arena.h"
#include "core/expert_helper_pci.h"
#include "targets/mistral5/impl/runtime/program.h"
#include "targets/mistral5_nano/record_reader.h"
#include "targets/mistral5_nano/impl/load/binder.h"
#include "targets/qwen3_6/impl/frontend/tokenizer.h"
#include "targets/startup_options.h"
#include <ninfer/targets/mistral5_nano/package.h>
#include <ninfer/targets/qwen3_6/prepared_prompt.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace nano = ninfer::targets::mistral5_nano;

using Tokens = std::vector<ninfer::TokenId>;
using Clock  = std::chrono::steady_clock;

constexpr std::uint64_t kExpertRamBytes = std::uint64_t{8} << 30;

// Whether the run's Engines draft with the MTP head (the --mtp argument).
bool g_mtp = false;
// Whether an Engine with the drafter rescores the logits of the MXFP8 output head.
bool g_rescored = false;

ninfer::OutputHead mtp_output_head() {
    return g_rescored ? ninfer::OutputHead::Mxfp8Rescore : ninfer::OutputHead::Bf16;
}

// The expert helper of the run's Engines (--with-helper, --helper-replay).
std::vector<std::string> g_helper_pci;
std::optional<ninfer::ExpertHelperDispatch> g_helper_dispatch;
std::optional<ninfer::ExpertHelperReturn> g_helper_return;
std::optional<ninfer::RoutedPrepare> g_routed_prepare;
std::filesystem::path g_idle_log; // one session per Engine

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

// A request repeated in the same Engine: the same tokens, or with a helper as many.
void require_repeats(const Tokens& actual, const Tokens& expected, const std::string& label) {
    if (g_helper_pci.empty()) {
        require_equal(actual, expected, label);
        return;
    }
    require(actual.size() == expected.size(), label + ": another number of tokens");
    const auto parted = std::ranges::mismatch(actual, expected).in1;
    if (parted != actual.end()) {
        std::cout << label << ": parts from its first run at " << parted - actual.begin() << '\n';
    }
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

// The documentation's text in Tekken ids, for prompts whose outputs are compared with a replay. On
// random or repeated ids this model carries the rounding of one sum into another answer
// (test_forward_split_real.cpp), which would hide a fault behind the ordinary difference.
Tokens g_text;

void load_text(const ninfer::artifact::Reader& artifact) {
    namespace frontend = ninfer::targets::qwen3_6::frontend_internal;
    const auto bytes   = artifact.payload("frontend/tekken.json").data;
    const frontend::Tokenizer tokenizer(frontend::TekkenResources{
        .tekken_json = {reinterpret_cast<const char*>(bytes.data()), bytes.size()}});
    g_text.clear();
    for (const char* const name :
         {"cli.md", "serving.md", "maintainer/concurrent-inference-architecture.md"}) {
        std::ifstream document(std::string(NINFER_SOURCE_DIR "/docs/") + name);
        const std::string text{std::istreambuf_iterator<char>(document), {}};
        require(!text.empty(), std::string("cannot read docs/") + name);
        const std::vector<int> ids = tokenizer.encode(text);
        g_text.insert(g_text.end(), ids.begin(), ids.end());
    }
}

// `count` tokens of the documentation from a place that depends on the seed. Passages may overlap;
// prompts only have to begin differently.
Tokens text_tokens(std::uint32_t count, std::uint32_t seed) {
    require(g_text.size() > std::size_t{count} + 10000, "the documentation is too short");
    const std::size_t first = (std::uint64_t{seed} * 2654435761U) % (g_text.size() - count);
    const auto begin        = g_text.begin() + static_cast<std::ptrdiff_t>(first);
    return {begin, begin + static_cast<std::ptrdiff_t>(count)};
}

// A passage behind the start token, `count` tokens in all.
Tokens text_prompt(std::uint32_t count, std::uint32_t seed) {
    Tokens tokens  = text_tokens(count, seed);
    tokens.front() = 1; // <s>
    return tokens;
}

// Device memory withheld from a run with a helper, beside a pool of kSmallPoolTokens and of
// kFloorPoolExtents, for a tail like the server's of about 2,200 experts: from the slots measured
// here, --helper-replay gets about 1,950 without the drafter, 2,500 with it, whose 512 experts take
// slots, and 2,100 in the floor's pool.
constexpr std::uint32_t kSmallPoolTokens    = 131072;
constexpr std::size_t kSmallPoolUnusedBytes = (std::size_t{14} << 30) + (std::size_t{150} << 20);
constexpr std::uint32_t kExtentTokens       = 26112;
constexpr std::uint32_t kFloorPoolExtents   = 23;
constexpr std::size_t kFloorPoolUnusedBytes = std::size_t{10} << 30;

// Takes `bytes` of the RTX 5090 while it lives, so that an Engine with a helper started meanwhile
// has room for fewer experts: an explicit KV pool takes no headroom. Nothing without a helper.
[[nodiscard]] ninfer::DeviceBuffer withhold_device_memory(const ninfer::EngineOptions& options,
                                                          std::size_t bytes) {
    return !options.expert_helper_pci.empty() ? ninfer::DeviceBuffer(bytes)
                                              : ninfer::DeviceBuffer();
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
    options.expert_helper_pci         = g_helper_pci;
    options.expert_helper_dispatch    = g_helper_dispatch;
    options.expert_helper_return      = g_helper_return;
    options.routed_prepare            = g_routed_prepare;
    options.kv_idle_log_path          = g_idle_log;
    if (g_mtp) {
        options.speculative.backend = ninfer::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens =
            static_cast<std::uint32_t>(ninfer::targets::kMistral5NanoDraftCeiling);
        options.speculative.adaptive_draft = true;
        options.output_head                = mtp_output_head();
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

// Prompt tokens of each of the sixteen chats that fill --helper-replay's KV pool: 126 pages with
// their outputs, 2,016 of the pool's 2,048.
constexpr std::uint32_t kTenantTokens = 8000;

#include "helper_replay_cases.h"

// --engine ----------------------------------------------------------------------------------

void engine_suite(const std::filesystem::path& artifact) {
    // A sampled round's tokens depend on its draft count and the adaptive picker's Engine-wide
    // evidence differs between the seeded runs, so the drafter drafts a fixed count.
    auto options                       = engine_options(artifact, 4, 16384, 4 * 16384);
    options.speculative.adaptive_draft = false;
    const bool tail_free               = g_routed_prepare && g_helper_pci.size() == 2;
    if (tail_free) { options.expert_ram_capacity_bytes = 0; }
    const auto withheld = withhold_device_memory(options, tail_free ? 0 : kSmallPoolUnusedBytes);
    ninfer::Engine engine(options);
    if (tail_free) {
        require(engine.memory_summary().expert_tail_bytes == 0, "expected a tail-free placement");
    }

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
    require_repeats(run(engine, prompts.front(), 24).generated_token_ids, solo.generated_token_ids,
                    "solo greedy rerun");

    // A seeded sampled request is reproducible.
    auto sampled                           = greedy(24);
    sampled.execution.sampling.temperature = 1.0F;
    sampled.execution.sampling.min_p       = 0.005F;
    sampled.execution.sampling.seed        = 11;
    const auto first  = engine.generate(engine.prepare_tokens(prompts[1], false), sampled);
    const auto second = engine.generate(engine.prepare_tokens(prompts[1], false), sampled);
    require_repeats(second.generated_token_ids, first.generated_token_ids, "seeded sampled rerun");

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

// A request that finds every lane retained takes the lane that has been idle longest, not the one
// whose last request started first: a long reply starts first, a short one starts beside it and
// finishes first, and a new prompt then needs one of their two lanes. Without host tiers the
// released chat's next turn is cold.
void idle_order_case(const std::filesystem::path& artifact) {
    constexpr std::uint32_t kLongOutputs = 768;
    ninfer::Engine engine(engine_options(artifact, 2, 4096, 8192));
    Tokens long_chat  = prompt_tokens(512, 13001);
    Tokens short_chat = prompt_tokens(64, 13002);
    const auto before = engine.runtime_stats().committed_decode_tokens;
    auto long_turn =
        engine.submit(engine.prepare_tokens(long_chat, true), reuse_options(kLongOutputs));
    const auto deadline = Clock::now() + std::chrono::seconds(60);
    while (engine.runtime_stats().committed_decode_tokens == before) {
        require(Clock::now() < deadline, "the long reply never began to decode");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const auto short_reply = reusable(engine, short_chat, 2);
    // Every token the short reply decoded counts too, so fewer than the long reply's own decoded
    // tokens means that it still ran when the short one finished.
    require(engine.runtime_stats().committed_decode_tokens - before < kLongOutputs - 1,
            "the long reply finished before the short one; the case decides nothing");
    const auto long_reply = long_turn.wait();
    require(long_reply.finish_reason == ninfer::FinishReason::OutputLimit &&
                long_reply.generated_token_ids.size() == kLongOutputs,
            "the long reply did not run to its output limit");

    (void)reusable(engine, prompt_tokens(256, 13003));

    long_chat.insert(long_chat.end(), long_reply.generated_token_ids.begin(),
                     long_reply.generated_token_ids.end());
    const auto long_next = reusable(engine, long_chat);
    require(long_next.prefix_reuse_source == ninfer::PrefixReuseSource::VramResident &&
                long_next.reused_prompt_tokens == long_chat.size() - 1,
            "a new request released the lane that had been idle for less time");
    short_chat.insert(short_chat.end(), short_reply.generated_token_ids.begin(),
                      short_reply.generated_token_ids.end());
    require(reusable(engine, short_chat).prefix_reuse_source !=
                ninfer::PrefixReuseSource::VramResident,
            "a new request did not release the lane that had been idle longest");
    std::cout << "idle order: a new request released the lane idle longest\n";
}

void retained_suite(const std::filesystem::path& artifact) {
    idle_order_case(artifact);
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
        require_repeats(exact.generated_token_ids, reused.generated_token_ids, "exact hit");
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
        require_repeats(restored.generated_token_ids, first.generated_token_ids,
                        "host-restored exact-prefix logits");
        require_repeats(reusable(engine, extended, 8).generated_token_ids,
                        direct.generated_token_ids, "host-restored suffix and decode");
        // One lane forces a disposable turn to secure the original in RAM before releasing its
        // GPU state; its branch neither consumes nor persists that source.
        require(reusable(engine, prefix, 1, false).reused_prompt_tokens == prefix.size(),
                "RAM-backed disposable fork missed its source");
        const auto source_again = reusable(engine, prefix);
        require(source_again.reused_prompt_tokens == prefix.size(),
                "disposable host restore consumed its source");
        require_repeats(source_again.generated_token_ids, first.generated_token_ids,
                        "disposable source preservation");

        // Both fresh chats share the RAM anchor through the tool list, not the first user turn.
        ninfer::PromptInput chat;
        chat.messages = {
            ninfer::ChatMessage{
                .role  = ninfer::ChatRole::System,
                .parts = {ninfer::MessagePart{.text = "Answer briefly using plain text."}}},
            ninfer::ChatMessage{.role  = ninfer::ChatRole::User,
                                .parts = {ninfer::MessagePart{.text = "Name two prime numbers."}}}};
        chat.options.tool_jsons = {
            R"({"type":"function","function":{"name":"lookup","description":"Look up a fact.","parameters":{"type":"object","properties":{}}}})"};
        auto prepared  = engine.prepare(chat);
        const auto ids = prepared.token_ids();
        std::string rendered;
        std::vector<std::size_t> byte_offsets;
        for (const auto token : ids) {
            rendered += engine.token_bytes(token);
            byte_offsets.push_back(rendered.size());
        }
        constexpr std::string_view kToolsClose = "[/AVAILABLE_TOOLS]";
        const auto close                       = rendered.find(kToolsClose);
        require(close != std::string::npos, "the system prompt's tools did not render");
        const auto found =
            std::find(byte_offsets.begin(), byte_offsets.end(), close + kToolsClose.size());
        require(found != byte_offsets.end(), "system frontier is not an exact token boundary");
        const auto system_frontier = static_cast<std::uint32_t>(found - byte_offsets.begin() + 1);
        const Tokens system_tokens(ids.begin(), ids.begin() + system_frontier);
        const auto system_cold                  = run(engine, system_tokens, 1);
        chat.messages.back().parts.front().text = "Name a primary color.";
        const auto cold                         = engine.generate(engine.prepare(chat), greedy(8));
        const auto captured = engine.generate(std::move(prepared), reuse_options(1));
        require(captured.system_prompt_cache_hit_tokens == 0,
                "cold chat unexpectedly restored a system prefix");
        const auto before = engine.runtime_stats().computed_prefill_tokens;
        const auto warm   = engine.generate(engine.prepare(chat), reuse_options(8, false));
        require(warm.system_prompt_cache_hit_tokens == system_frontier &&
                    warm.reused_prompt_tokens == system_frontier &&
                    warm.prefix_reuse_source == ninfer::PrefixReuseSource::HostRam &&
                    engine.runtime_stats().computed_prefill_tokens - before ==
                        warm.prompt.prompt_tokens - system_frontier,
                "fresh chat did not skip prefill through the RAM system anchor");
        require_repeats(warm.generated_token_ids, cold.generated_token_ids,
                        "system-prefix restore with a different first user turn");

        (void)reusable(engine, prompt_tokens(600, 1900));
        const auto system_restored = reusable(engine, system_tokens);
        require(system_restored.system_prompt_cache_hit_tokens == system_frontier &&
                    system_restored.reused_prompt_tokens == system_frontier &&
                    system_restored.prefix_reuse_source == ninfer::PrefixReuseSource::HostRam,
                "exact system frontier did not restore from its RAM anchor");
        require_repeats(system_restored.generated_token_ids, system_cold.generated_token_ids,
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
    load_text(reader);
    const auto frontend                = nano::Package::make_frontend(model);
    auto options                       = engine_options(artifact, 2, 1024, 2048);
    options.kv_ram_capacity_bytes      = std::size_t{1024} << 20;
    options.speculative.adaptive_draft = false;
    auto withheld                      = withhold_device_memory(options, kSmallPoolUnusedBytes);
    auto engine_program                = std::make_unique<nano::EngineProgram>(
        model, options, device, nano::EngineProgram::start_host_arenas(options, device));
    nano::EngineProgram& program = *engine_program;
    std::vector<std::vector<History>> runs; // with a helper: one history per execution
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
        execution.token_logprobs             = !g_helper_pci.empty();
        auto prompt                          = frontend.prepare_tokens(text_prompt(65, 73), true);
        const auto base                      = program.plan_request_base(prompt, execution);
        require(base.summary().window_output_tokens == 4, "RAM-on initial window is not bounded");
        auto plan  = program.plan_request_for_lane(0, prompt, base);
        auto first = program.start_prefill_lane(0, std::move(prompt), std::move(plan), {},
                                                ninfer::runtime::PrefillPace::Exclusive);
        require(first.complete, "live tier fixture unexpectedly needs another prefill step");
        Tokens result{first.round.tokens.front()};
        std::vector<float> logprobs;
        if (!g_helper_pci.empty()) {
            logprobs.push_back(first.round.logprobs.token_logprobs.front());
        }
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
            if (!g_helper_pci.empty()) {
                const auto reported = round.logprobs.token_logprobs.first(count);
                logprobs.insert(logprobs.end(), reported.begin(), reported.end());
            }
            produced += count;
            const std::array<std::uint32_t, 1> accepted{count};
            const std::array<std::uint8_t, 1> terminal{static_cast<std::uint8_t>(produced == 16)};
            const std::array<std::uint8_t, 1> flags{0};
            program.resolve_pending_batch(lanes, accepted, terminal, flags);
        }
        program.abort_lane(lane);
        if (suspend) { program.release_suspension_credit(owner); }
        if (relocate) { program.release_suspension_credit(owner + 1); }
        if (!g_helper_pci.empty()) {
            runs.push_back({{.label    = relocate  ? "relocated resume"
                                         : suspend ? "resume"
                                                   : "uninterrupted",
                             .prompt   = text_prompt(65, 73),
                             .output   = result,
                             .logprobs = std::move(logprobs)}});
        }
        return result;
    };
    const auto uninterrupted = execute(false, false);
    require_repeats(execute(true, false), uninterrupted,
                    "cross-lane live RAM resume after in-place credit growth");
    require_repeats(execute(true, true), uninterrupted,
                    "cross-lane live RAM resume after relocated credit growth");
    if (!g_helper_pci.empty()) {
        engine_program.reset();
        withheld                 = {};
        const auto errors        = replay(model, device, runs);
        const std::string faults = compare_replay(errors.at(1), errors.at(0), "resume") +
                                   compare_replay(errors.at(2), errors.at(0), "relocated resume");
        require(faults.empty(), faults);
    }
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
            options.output_head                = mtp_output_head();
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
            options.output_head                = mtp_output_head();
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

// The schema admits one argument, `N,` three hundred times, so every draw of it is a loop: each
// chat is cut once, and its second draw must stand. The prompts are padded so that the four output
// windows fill the pool to the page, and a continuation, whose window begins behind its kept
// tokens, needs a page more than its lane holds. The thinking of a second set of chats is asked to
// loop; what the model makes of that is only reported.
void loop_suite(const std::filesystem::path& artifact) {
    constexpr std::uint32_t chats       = 4;
    constexpr std::uint32_t page        = 64;
    constexpr std::uint32_t window      = 8192;
    constexpr std::uint32_t pool        = 40960;
    constexpr std::uint32_t lane_pages  = pool / page / chats;
    constexpr std::uint32_t full_prompt = lane_pages * page - (window - 1);
    auto options                        = engine_options(artifact, chats, 16384, pool);
    options.kv_ram_capacity_bytes       = std::size_t{2} << 30;
    const auto withheld                 = withhold_device_memory(options, kSmallPoolUnusedBytes);
    auto engine                         = std::make_unique<ninfer::Engine>(options);

    ninfer::RequestOptions request;
    request.execution.requested_output_tokens = 12000;
    // Nearly greedy: the admitted text has more than one tokenization, and the loop needs one.
    request.execution.sampling.temperature = 0.1F;
    std::vector<ninfer::PromptInput> prompts;
    std::vector<std::string> arguments;
    std::vector<ninfer::GenerationHandle> handles;
    for (std::uint32_t chat = 0; chat < chats; ++chat) {
        std::string data;
        for (int i = 0; i < 300; ++i) { data += std::to_string(chat + 1) + ","; }
        ninfer::PromptInput prompt;
        prompt.options.reasoning_effort = ninfer::ReasoningEffort::Low;
        prompt.options.tool_choice      = {.kind          = ninfer::ToolChoiceKind::Required,
                                           .function_name = {}};
        prompt.options.tool_jsons       = {
            R"({"type":"function","function":{"name":"store","description":"Stores a table of numbers.","strict":true,"parameters":{"type":"object","properties":{"data":{"type":"string","const":")" +
            data + R"("}},"required":["data"],"additionalProperties":false}}})"};
        prompt.messages.push_back({.role = ninfer::ChatRole::User, .parts = {{.text = {}}}});
        std::string filler;
        const std::string task = "Store the table of the number " + std::to_string(chat + 1) +
                                 " with the tool. Ignore the filler: ";
        std::uint32_t tokens   = 0;
        for (int round = 0; round < 64; ++round) {
            prompt.messages.back().parts.front().text = task + filler;
            tokens = engine->prepare(prompt).summary().prompt_tokens;
            if (tokens >= full_prompt - 4) { break; }
            for (std::uint32_t i = std::max((full_prompt - tokens) / 2, 1U); i != 0; --i) {
                filler += " x";
            }
        }
        require(tokens >= full_prompt - 4 && tokens <= full_prompt,
                "the prompt cannot be padded to the pool's last page: " + std::to_string(tokens));
        request.execution.sampling.seed = 100 * (chat + 1);
        handles.push_back(engine->submit(engine->prepare(prompt), request));
        prompts.push_back(std::move(prompt));
        arguments.push_back(std::move(data));
    }
    for (std::uint32_t chat = 0; chat < chats; ++chat) {
        const auto result = handles[chat].wait();
        const auto label  = "looping chat " + std::to_string(chat);
        const auto& stats = result.recovery;
        std::cout << label << ": " << result.generated_token_ids.size() << " generated, "
                  << stats.tool_loop_redraws << " redrawn, " << stats.reasoning_loop_cuts
                  << " reasoning cuts, " << stats.prefill_tokens << " tokens prefilled again\n";
        require(result.finish_reason == ninfer::FinishReason::StopToken &&
                    !result.tool_calls.empty(),
                label + " did not end with its call");
        for (const auto& call : result.tool_calls) {
            require(nlohmann::json::parse(call.arguments_json).at("data") == arguments[chat],
                    label + " has another chat's or damaged arguments");
        }
        require(stats.tool_loop_redraws == 1, label + " was not drawn again once");
        auto& messages = prompts[chat].messages;
        messages.push_back({.role              = ninfer::ChatRole::Assistant,
                            .reasoning_content = result.reasoning,
                            .tool_calls        = result.tool_calls});
        for (const auto& call : result.tool_calls) {
            messages.push_back({.role         = ninfer::ChatRole::Tool,
                                .parts        = {{.text = "stored"}},
                                .tool_call_id = call.id});
        }
        prompts[chat].options.tool_choice = {};
    }
    std::cout << "live suspensions: " << engine->runtime_stats().kv_live_suspensions << '\n';

    // One at a time, each next turn finds its own chat.
    request.execution.requested_output_tokens = 512;
    for (std::uint32_t chat = 0; chat < chats; ++chat) {
        const auto next = engine->generate(engine->prepare(prompts[chat]), request);
        require(next.reused_prompt_tokens >= full_prompt - 4 && !next.generated_token_ids.empty(),
                "the turn after a cut lost its chat's saved state");
    }

    handles.clear();
    request.execution.requested_output_tokens = 6000;
    request.execution.sampling.temperature    = 1.0F;
    for (std::uint32_t chat = 0; chat < chats; ++chat) {
        ninfer::PromptInput prompt;
        prompt.options.reasoning_effort = ninfer::ReasoningEffort::Low;
        prompt.messages.push_back(
            {.role  = ninfer::ChatRole::User,
             .parts = {{.text = "While you think, write the word tick four hundred times, with "
                                "nothing in between. Then answer with the word done."}}});
        request.execution.sampling.seed = 7 + chat;
        handles.push_back(engine->submit(engine->prepare(prompt), request));
    }
    for (auto& handle : handles) {
        const auto result = handle.wait();
        std::cout << "asked to loop: " << result.recovery.reasoning_loop_cuts << " cuts, "
                  << result.recovery.reasoning_loop_closes << " closes, " << result.reasoning_tokens
                  << " reasoning tokens, answer of " << result.content.size() << " bytes\n";
        // Only a close by the guard promises an answer; the model may end its turn after its own.
        require(result.recovery.reasoning_loop_closes == 0 ||
                    result.finish_reason == ninfer::FinishReason::OutputLimit ||
                    !result.content.empty(),
                "a reply ended without an answer after its thinking was closed");
    }

    // A continuation, and the turn after it, stay the chat they belong to: a request that resumes
    // in its lane behind most of its prompt does not replace another chat.
    engine.reset();
    std::ifstream file(g_idle_log);
    std::size_t resumed = 0;
    for (std::string line; std::getline(file, line);) {
        const auto event = nlohmann::json::parse(line);
        if (event.at("type") != "begin" || event.at("source") != "vram" ||
            event.at("reused_tokens") < full_prompt - 4) {
            continue;
        }
        ++resumed;
        require(!event.contains("replaces"), "a cut chat was taken for another one: " + line);
    }
    require(resumed >= chats, "the idle log lacks the continuations of the cut chats");
}

enum class TransportCheck : std::uint8_t { Dispatch, Return };

void transport_identity(const std::filesystem::path& artifact, TransportCheck check) {
    load_text(ninfer::artifact::Reader(artifact));
    const std::array prompts{text_prompt(320, 305), text_prompt(509, 812)};
    enum class Arm : std::uint8_t { Baseline, Experimental };
    const auto replay = [&](Arm arm) {
        auto options                   = engine_options(artifact, 1, 4096, 4096);
        options.expert_helper_dispatch = check == TransportCheck::Return || arm == Arm::Experimental
                                             ? ninfer::ExpertHelperDispatch::Paired
                                             : ninfer::ExpertHelperDispatch::Serial;
        // A single lane has W <= 4. Qualify the receive itself by forcing the cutover to W1.
        options.expert_helper_return = check == TransportCheck::Return && arm == Arm::Experimental
                                           ? g_helper_return.value_or(ninfer::ExpertHelperReturn{1})
                                           : ninfer::ExpertHelperReturn{};
        // No bank-backed mirrors or RAM copies of helper homes: the helper masks stay fixed.
        options.expert_ram_capacity_bytes  = 0;
        options.speculative.adaptive_draft = false;
        if (g_mtp) { options.speculative.draft_tokens = 3; }
        ninfer::Engine engine(options);
        std::vector<ninfer::GenerationResult> results(prompts.size());
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            results.at(i) = run(engine, prompts.at(i), 32);
            require(results.at(i).generated_token_ids.size() == 32 &&
                        (!g_mtp || results.at(i).speculative.drafted_tokens > 0),
                    "transport test did not exercise the requested decode/verify path");
        }
        if (check == TransportCheck::Return) {
            const auto stats = engine.runtime_stats().routed_experts;
            require(stats.has_value(), "Engine did not report routed expert stats");
            if (arm == Arm::Baseline) {
                require(stats->concurrent_receive_rounds == 0,
                        "serial helper return recorded concurrent receive rounds");
            } else {
                require(stats->concurrent_receive_rounds > 0,
                        "concurrent:1 helper return recorded no concurrent receive rounds");
            }
        }
        return results;
    };
    const auto baseline     = replay(Arm::Baseline);
    const auto experimental = replay(Arm::Experimental);
    for (std::size_t i = 0; i < baseline.size(); ++i) {
        require_equal(experimental.at(i).generated_token_ids, baseline.at(i).generated_token_ids,
                      "serial versus experimental transport");
        require(experimental.at(i).speculative.drafted_tokens ==
                        baseline.at(i).speculative.drafted_tokens &&
                    experimental.at(i).speculative.accepted_tokens ==
                        baseline.at(i).speculative.accepted_tokens,
                "serial and experimental transport differ in fixed-width speculative work or "
                "acceptance");
    }
    std::cout << "OK: identical greedy tokens and acceptance with "
              << (check == TransportCheck::Return ? "concurrent returns" : "paired sends") << '\n';
}

void routed_identity(const std::filesystem::path& artifact) {
    load_text(ninfer::artifact::Reader(artifact));
    const std::array prompts{text_prompt(320, 305), text_prompt(509, 812)};
    const auto replay = [&](ninfer::RoutedPrepare mode, std::uint32_t k) {
        auto options                   = engine_options(artifact, 1, 4096, 4096);
        options.routed_prepare         = mode;
        options.expert_helper_dispatch = ninfer::ExpertHelperDispatch::Paired;
        options.expert_helper_return   = ninfer::ExpertHelperReturn{1};
        // Keep fixed homes and no mirrors. Forced K0 must keep the MTP verifier enabled.
        options.expert_ram_capacity_bytes = 0;
        if (g_mtp) { options.speculative.forced_draft_tokens = k; }
        ninfer::Engine engine(options);
        const auto memory = engine.memory_summary();
        require(memory.expert_tail_bytes == 0 && memory.expert_helper.has_value(),
                "identity requires a tail-free helper placement");
        auto request                = greedy(32);
        request.output.raw          = true;
        request.output.top_logprobs = 2;
        std::array<ninfer::GenerationResult, prompts.size()> results;
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            results[i] = engine.generate(engine.prepare_tokens(prompts[i], false), request);
            require(results[i].generated_token_ids.size() == 32,
                    "identity did not reach the output limit");
            if (g_mtp) {
                const auto& stats = results[i].speculative;
                require(stats.rounds_per_draft.at(k) > 0 && (stats.drafted_tokens > 0) == (k > 0),
                        "identity did not exercise the forced verification width");
            }
        }
        return std::pair{std::move(results), memory.expert_helper->record_bytes};
    };
    for (const auto k : {0U, 3U}) {
        if (!g_mtp && k != 0) { continue; }
        const auto [host, host_bank]           = replay(ninfer::RoutedPrepare::Host, k);
        const auto [published, published_bank] = replay(ninfer::RoutedPrepare::Published, k);
        require(host_bank == published_bank, "the two preparations changed the bank sizes");
        const auto bits = [](float value) { return std::bit_cast<std::uint32_t>(value); };
        for (std::size_t i = 0; i < host.size(); ++i) {
            require_equal(published[i].generated_token_ids, host[i].generated_token_ids,
                          "host versus published preparation");
            require(published[i].speculative.drafted_tokens == host[i].speculative.drafted_tokens &&
                        published[i].speculative.accepted_tokens ==
                            host[i].speculative.accepted_tokens,
                    "published preparation changed fixed-width speculative work or acceptance");
            const auto a = std::span(host[i].content_logprobs);
            const auto b = std::span(published[i].content_logprobs);
            require(a.size() == host[i].generated_token_ids.size() && a.size() == b.size(),
                    "raw generation must report each token's logprobs");
            for (std::size_t token = 0; token < a.size(); ++token) {
                require(a[token].token == b[token].token &&
                            bits(a[token].logprob) == bits(b[token].logprob) &&
                            std::ranges::equal(a[token].alternatives(), b[token].alternatives(),
                                               [&](const auto& lhs, const auto& rhs) {
                                                   return lhs.token == rhs.token &&
                                                          bits(lhs.logprob) == bits(rhs.logprob);
                                               }),
                        "host versus published logprob bits differ");
            }
        }
    }
    std::cout << "OK: identical tokens, acceptance and logprob bits with published preparation\n";
}

void routed_tail(const std::filesystem::path& artifact) {
    load_text(ninfer::artifact::Reader(artifact));
    auto options                      = engine_options(artifact, 1, 16384, 16384);
    options.expert_ram_capacity_bytes = 0; // Pinned bytes can only be host homes in this fixture.
    options.routed_prepare            = ninfer::RoutedPrepare::Host;
    const auto withheld               = withhold_device_memory(options, kSmallPoolUnusedBytes);
    {
        ninfer::Engine engine(options);
        require(engine.memory_summary().expert_tail_bytes > 0, "expected actual host homes");
        require(run(engine, text_prompt(8192, 812), 64).generated_token_ids.size() == 64,
                "host-tail generation did not finish");
        const auto stats = engine.runtime_stats().routed_experts.value();
        require(stats.decode.promotions + stats.decode.mapped_reads > 0 &&
                    stats.prefill.promotions + stats.prefill.mapped_reads > 0,
                "did not exercise demand or mapped tail reads");
    }
    options.routed_prepare = ninfer::RoutedPrepare::Published;
    try {
        const ninfer::Engine engine(options);
    } catch (const std::invalid_argument& error) {
        require(std::string_view(error.what()).find("host-home records") != std::string_view::npos,
                "published startup failed for a reason other than the host placement");
        std::cout << "OK: a host tail uses host preparation and rejects published preparation\n";
        return;
    }
    throw std::runtime_error("published preparation accepted a host tail");
}

// The script leaves out a session that it cannot follow, unless that is named.
void check_idle_log() {
    std::ifstream file(g_idle_log);
    int sessions = 0;
    for (std::string line; std::getline(file, line);) {
        sessions += line.starts_with(R"({"type":"session")") ? 1 : 0;
    }
    require(sessions > 0, "no Engine wrote the idle log");
    std::string command = std::string(NINFER_PYTHON_EXECUTABLE) +
                          " " NINFER_SOURCE_DIR "/tools/debug/kv_idle/analyze_idle_log.py report " +
                          g_idle_log.string();
    for (int session = 1; session <= sessions; ++session) {
        command += " --session " + std::to_string(session);
    }
    // NOLINTNEXTLINE(cert-env33-c): a fixed command over a path this test made.
    require(std::system(command.c_str()) == 0, "the evaluation refuses " + g_idle_log.string());
    std::filesystem::remove(g_idle_log);
}

} // namespace

int main(int argc, char** argv) {
    const char* weights = std::getenv("NINFER_MISTRAL5_NANO_WEIGHTS");
    if (weights == nullptr || *weights == '\0') {
        std::cout << "SKIP: NINFER_MISTRAL5_NANO_WEIGHTS is unset\n";
        return 77;
    }
    const std::string_view mode(argc > 1 ? argv[1] : "");
    const bool identity = mode == "--dispatch-identity" || mode == "--return-identity";
    const bool routed   = mode == "--routed-identity";
    const bool tail     = mode == "--routed-tail";
    bool helper         = mode == "--helper-replay" || identity || routed || tail;
    bool usage          = argc < 2;
    for (int i = 2; i < argc; ++i) {
        const std::string_view argument(argv[i]);
        if (argument == "--mtp") {
            g_mtp = true;
        } else if (argument == "--rescored") {
            g_rescored = true;
        } else if (argument == "--expert-helper-dispatch" && mode == "--engine" && i + 1 < argc) {
            try {
                g_helper_dispatch = ninfer::parse_expert_helper_dispatch(argv[++i]);
            } catch (const std::invalid_argument& error) {
                std::cerr << error.what() << '\n';
                return 2;
            }
            helper = true;
        } else if (argument == "--routed-prepare" && mode == "--engine" && i + 1 < argc) {
            try {
                g_routed_prepare = ninfer::parse_routed_prepare(argv[++i]);
            } catch (const std::invalid_argument& error) {
                std::cerr << error.what() << '\n';
                return 2;
            }
            helper = true;
        } else if (argument == "--expert-helper-return" &&
                   (mode == "--engine" || mode == "--return-identity") && i + 1 < argc) {
            try {
                g_helper_return = ninfer::parse_expert_helper_return(argv[++i]);
                if (mode == "--return-identity" && g_helper_return->concurrent_min_width != 1) {
                    throw std::invalid_argument("return identity requires concurrent:1");
                }
            } catch (const std::invalid_argument& error) {
                std::cerr << error.what() << '\n';
                return 2;
            }
            helper = true;
        } else if (argument == "--with-helper" &&
                   (mode == "--engine" || mode == "--live-tiers" || mode == "--loops")) {
            helper = true;
        } else {
            usage = true;
        }
    }
    if (usage) {
        std::cerr
            << "usage: " << argv[0]
            << " --engine|--retained|--ram-tiers|--disk-tiers|--live-tiers|--masked-mtp|"
               "--tool-calls|--loops|--helper-replay|--dispatch-identity|--return-identity|"
               "--routed-identity|--routed-tail [--mtp] "
               "[--with-helper] [--rescored] [--expert-helper-dispatch serial|paired] "
               "[--expert-helper-return serial|concurrent[:W]] [--routed-prepare host|published]\n";
        return 2;
    }
    const std::filesystem::path artifact(weights);
    g_idle_log =
        std::filesystem::temp_directory_path() /
        ("ninfer-nano-idle-" + std::to_string(Clock::now().time_since_epoch().count()) + ".jsonl");
    try {
        if (helper) {
            const char* pci = std::getenv("NINFER_MISTRAL5_NANO_HELPER_PCI");
            if (pci == nullptr || *pci == '\0') {
                std::cout << "SKIP: NINFER_MISTRAL5_NANO_HELPER_PCI is unset\n";
                return 77;
            }
            ninfer::append_expert_helper_pci(g_helper_pci, pci);
            // The replay's tail-pressure cases need the single-bank placement.
            if (mode != "--helper-replay" && !tail) {
                if (const char* second = std::getenv("NINFER_MISTRAL5_NANO_HELPER2_PCI");
                    second != nullptr && *second != '\0') {
                    ninfer::append_expert_helper_pci(g_helper_pci, second);
                }
            }
            for (const auto& address : g_helper_pci) {
                std::cout << "expert helper " << address << '\n';
            }
        }
        if ((identity || routed || g_helper_dispatch || g_helper_return || g_routed_prepare) &&
            g_helper_pci.size() != 2) {
            std::cout << "SKIP: set NINFER_MISTRAL5_NANO_HELPER2_PCI\n";
            return 77;
        }
        if (routed) {
            routed_identity(artifact);
        } else if (tail) {
            routed_tail(artifact);
        } else if (identity) {
            transport_identity(artifact, mode == "--return-identity" ? TransportCheck::Return
                                                                     : TransportCheck::Dispatch);
        } else if (mode == "--engine") {
            engine_suite(artifact);
        } else if (mode == "--retained") {
            retained_suite(artifact);
        } else if (mode == "--ram-tiers" || mode == "--disk-tiers") {
            tier_suite(artifact, mode == "--disk-tiers");
        } else if (mode == "--live-tiers") {
            live_tier_suite(artifact);
        } else if (mode == "--loops") {
            loop_suite(artifact);
        } else if (mode == "--helper-replay" && !g_mtp) {
            helper_replay_suite(artifact);
        } else if (mode == "--masked-mtp" && !g_mtp) {
            masked_mtp_suite(artifact);
        } else if (mode == "--tool-calls" && !g_mtp) {
            tool_call_suite(artifact);
        } else {
            std::cerr << "unknown mode " << mode << '\n';
            return 2;
        }
        check_idle_log();
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << mode << (g_mtp ? " --mtp" : "")
                  << (g_helper_pci.empty() ? ": " : " with expert helpers: ") << error.what()
                  << '\n';
        return 1;
    }
    return 0;
}
