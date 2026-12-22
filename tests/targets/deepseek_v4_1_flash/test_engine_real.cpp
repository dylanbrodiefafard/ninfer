// Engine integration of deepseek-v4.1-flash/gsq-rco-coder on the real artifact and Engram tier
// file (by default the RTX 5090 alone; the routed experts the device cannot hold stay in about 41
// GB of pinned host memory). One Engine of four lanes runs:
//
//   - concurrency: four greedy requests in one decode batch against their solo runs (the first
//     token, from the same prefill route, is exact; batched decode is a different route, so the
//     rest is reported, not required equal), and the batch must share decode rounds;
//   - capacity waits: requests whose reservations exceed the pool wait and then reproduce their
//     solo tokens exactly;
//   - cancellation in decode and in prefill, after which a request reproduces its solo run;
//   - chat: a thinking chat prompt publishes reasoning, and a reasoning-token budget forces the
//     close after exactly that many reasoning tokens;
//   - score: teacher-forced NLL over a prompt;
//   - retention: a turn extending a retained lane's frontier reuses it; one that resumes at a
//     prefill sub-chunk boundary equals the cold request of the whole prompt bitwise; a
//     disposable turn (cache_write: false) forks the lane and equals the turn that then consumes
//     the unchanged source bitwise; a request cancelled between decode rounds stays reusable at
//     its published frontier, and a request without prefix reuse reuses nothing;
//   - turn checkpoint: after a reply long enough to wrap the sliding-window rings, a regenerated
//     prompt and a prompt that diverges at the old prompt's last position resume at the
//     checkpoint and equal their cold requests bitwise (the checkpoint sits at a sub-chunk
//     boundary), consumed and forked;
//   - constrained output: one decode batch of a JSON-schema request with thinking and a
//     reasoning budget, the same schema without thinking, a DSML tool call and a plain request,
//     sampled with p-less at temperature 1.5: every constrained output is valid.
//
// A second Engine runs adaptive DSpark (the artifact must carry its dspark/ companion): a greedy
// and a p-less request each draft, accept and publish whole speculative rounds; the concurrency,
// cancellation, retention and constrained-output cases repeat with DSpark rounds (constrained rows
// verify under per-column masks).
//
// With --kv-tiers it runs the host KV tier cases instead, on Engines of two lanes whose pool holds
// one context (so a long request evicts every retained lane) and with the RAM tier on (chunked
// execution stays off, as it always is for this target):
//
//   - RAM frontier: a retained 4,096-token turn evicted to RAM and restored for a turn that
//     extends it equals the cold request of the whole prompt bitwise;
//   - RAM turn checkpoint: after a 300-token reply, the retained lane evicted to RAM and restored
//     at its checkpoint for the regenerated prompt equals the cold prompt bitwise;
//   - cancellation after an eviction: a request cancelled once its admission has stored a retained
//     lane in RAM (its own restore may still be in flight), while another request decodes, ends
//     cancelled; the other request reaches its limit, the stored lane is restored for its
//     continuation and a later request reproduces its reference;
//   - SSD: a second Engine over the first one's disk directory (written at its shutdown) restores
//     a frontier and a turn checkpoint from disk, each equal to its cold request bitwise;
//   - a DSpark Engine repeats both RAM cases, and continues a p-less multi-token reply once as a
//     disposable fork of the retained lane and once from RAM after the lane's eviction: both
//     publish the same tokens with the same per-position acceptance, so the image carried the rings
//     and the p-less calibration.
//
//   - system-prompt entries (--kv-ram-system-prompts 2): a chat that opens with a long system
//     turn and tools stores its system prefix; another conversation of that system turn restores
//     it without consuming it (a system cache hit of the prefix length) and equals its cold run
//     bitwise, since every prompt of a system prefix splits its prefill there; a third distinct
//     system turn past the limit evicts the least recently restored entry.
//
// Every tier Engine reports no execution window: chunked execution stays off with RAM on.
//
// With --prefill it runs the prefill-boundary cases instead:
//
//   - prefill interruption: on an Engine of two lanes with shared prefill pacing, a 600-token
//     request submitted once a 100,000-token prefill has completed its first super-chunk runs on
//     the spare lane between two of its steps and finishes before that prefill does; both equal
//     their solo runs bitwise, and the short request's time to first token is reported;
//   - cancelled-prefill revert: on one-lane Engines (one plain, one with adaptive DSpark), a
//     request that continues a retained lane at its frontier, or at its turn checkpoint, and is
//     cancelled after its first super-chunk returns the lane to that state; the next continuation
//     reuses it there. The plain Engine's continuation equals the reference bitwise.
//
// With --dspark-logprobs it checks log probabilities under DSpark: a plain Engine's greedy run
// with five alternatives per token is the reference. Two cold requests on an adaptive DSpark
// Engine draft and accept with and without logprobs; with stable placement their tokens and
// acceptance match. Each record names the greedy token, and while DSpark and plain decode share
// a context their records match within the route tolerance. A logprob request batched with a
// plain one leaves both speculating.
//
// With --telemetry DIR an adaptive DSpark Engine writes DIR/speculation.jsonl and route profile
// snapshots beside DIR/routes.json while it serves a solo and a three-request batch; once it is
// destroyed, the log's sessions, rounds, batch timings and request records and the newest
// snapshot's identity, shape and counts are checked. The files stay in DIR for the analyzer and
// route_counts.py.
//
// The disk directory is created under TMPDIR (the disk tier tests run on the NVMe project pool).
//
// With --prefill-mode replay, the Engines run decoder bounded-replay prefill (with DSpark unless
// NINFER_DEEPSEEK_V4_1_FLASH_REPLAY_DSPARK=0):
//
//   - one Engine of four lanes: the DSpark, concurrency, cancellation (a two-step prompt cancelled
//     mid-replay), chat, score and constrained-output cases; a prompt whose last super-chunk would
//     hold fewer than 128 tokens, which must complete and reproduce its tokens; the turn-checkpoint
//     and retention cases, whose continuations equal their cold requests bitwise (an append of at
//     least 128 tokens replays its own tail, which reads no older decoder state; a one-token
//     regeneration at the checkpoint reads exactly the tail's decoder rows);
//   - the cancelled-prefill revert on a one-lane Engine: a continuation cancelled mid-replay
//     returns the lane to its frontier or turn checkpoint, and the next continuation reuses it
//     there. The adaptive case checks the exact first-hop evidence entering each continuation:
//     quarter-weight at the frontier, including after cancellation, and none at a checkpoint;
//   - the system-prompt entries with the RAM tier: the prefix completes its own replay at the
//     system-prefix frontier, so a restored entry continues exactly as its cold conversation.
//
// Skips (77) without NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS and NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM.
// With NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI (a HIP-enabled build), every Engine splits its routed
// experts with that R9700 expert helper. NINFER_DEEPSEEK_V4_1_FLASH_ADAPTIVE=1 enables
// movement with a short half-life. With both enabled, earlier traffic can change the GPU that
// runs an expert, so repeat runs check lifecycle and output limits rather than identical tokens.
// Adding NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI runs the ordered pair on a qualification build.
// NINFER_DEEPSEEK_V4_1_FLASH_PAIR_SPLIT=layer-balanced (or ranked) sets the pair's record split,
// and NINFER_DEEPSEEK_V4_1_FLASH_PRIMARY_PINS=auto|none the decomp records that stay on the 5090.
// NINFER_DEEPSEEK_V4_1_FLASH_PLACEMENT_COUNTS is a value of --expert-placement-counts.
// NINFER_DEEPSEEK_V4_1_FLASH_HELPER_MARGIN sets the pair's --expert-helper-margin in MiB.

#include "ninfer/engine.h"
#include "targets/deepseek_v4_1_flash/impl/load/expert_inventory.h"

#include "artifact/reader.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <initializer_list>
#include <iostream>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <unistd.h>

namespace {

using Tokens = std::vector<ninfer::TokenId>;

constexpr std::uint32_t kLanes        = 4;
constexpr std::uint32_t kContext      = 20480;
constexpr std::uint32_t kShortPrompt  = 600;
constexpr std::uint32_t kShortOutputs = 32;
constexpr std::uint32_t kLongPrompt   = 18000; // two prefill steps
// The Engine's prefill step (super-chunk), and the suffix of a cancelled prefill: past two steps,
// so the step during which the cancellation lands does not complete the prompt.
constexpr std::uint32_t kPrefillStep     = 16384;
constexpr std::uint32_t kCancelSuffix    = 2 * kPrefillStep + 300;
constexpr std::uint32_t kCancelContext   = 36864;
constexpr std::uint32_t kWaitPrompt      = 12000;
constexpr std::uint32_t kWaitOutputs     = 16;
constexpr std::uint32_t kReasoningBudget = 8;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

// Consume the handle concurrently so a terminal request error is visible even when the
// Engine's aggregate progress counter never reaches the threshold.
std::future<ninfer::GenerationResult> wait_for_progress(ninfer::GenerationHandle handle,
                                                        const auto& reached,
                                                        std::chrono::seconds timeout,
                                                        std::string_view label) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    std::stop_source cancel;
    auto result = std::async(
        std::launch::async, [request = std::move(handle), stop = cancel.get_token()]() mutable {
            return request.wait(nullptr,
                                ninfer::CancellationView([stop] { return stop.stop_requested(); }));
        });
    for (;;) {
        const auto poll =
            std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(5));
        if (result.wait_until(poll) == std::future_status::ready) {
            (void)result.get(); // Preserve the actual exception on early failure.
            throw std::runtime_error(std::string(label) +
                                     ": request ended before the progress check");
        }
        if (reached()) { return result; }
        if (std::chrono::steady_clock::now() >= deadline) {
            std::cerr << label << ": progress timeout after " << timeout.count() << " seconds\n";
            cancel.request_stop();
            // A wedged worker cannot acknowledge cancellation; don't block in future or Engine
            // destruction after reporting the timeout in this standalone test process.
            if (result.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
                std::quick_exit(EXIT_FAILURE);
            }
            (void)result.get();
            throw std::runtime_error(std::string(label) + ": progress timeout");
        }
    }
}

// Deterministic in-vocabulary tokens after BOS; the content only needs to differ between prompts.
Tokens prompt_tokens(std::uint32_t count, std::uint32_t seed) {
    Tokens tokens(count);
    std::uint32_t state = seed;
    tokens[0]           = 0;
    for (std::size_t i = 1; i < tokens.size(); ++i) {
        state     = state * 1664525U + 1013904223U;
        tokens[i] = static_cast<ninfer::TokenId>(1000U + (state >> 8) % 100000U);
    }
    return tokens;
}

// `count` deterministic in-vocabulary tokens that continue a prompt (no BOS).
Tokens suffix_tokens(std::uint32_t count, std::uint32_t seed) {
    Tokens tokens = prompt_tokens(count + 1, seed);
    tokens.erase(tokens.begin());
    return tokens;
}

Tokens concat(std::initializer_list<const Tokens*> parts) {
    Tokens out;
    for (const Tokens* part : parts) { out.insert(out.end(), part->begin(), part->end()); }
    return out;
}

ninfer::RequestOptions greedy(std::uint32_t outputs) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.sampling.p_less         = false;
    options.stop.include_model_defaults       = false;
    return options;
}

// Greedy without prefix reuse: the concurrency, capacity and cancellation cases compare cold
// prefills, which a resumed retained lane or turn checkpoint would replace.
ninfer::RequestOptions cold_greedy(std::uint32_t outputs) {
    ninfer::RequestOptions options       = greedy(outputs);
    options.execution.allow_prefix_reuse = false;
    return options;
}

ninfer::EngineOptions engine_options(const char* artifact, const char* engram,
                                     std::uint32_t kv_tokens,
                                     ninfer::PrefillMode mode = ninfer::PrefillMode::Full) {
    ninfer::EngineOptions options;
    options.artifact_path          = artifact;
    options.ngram_table_path       = engram;
    options.max_concurrency        = kLanes;
    options.max_context            = kContext;
    options.kv_capacity            = ninfer::KvCapacityPolicy::explicit_capacity(kv_tokens);
    options.mixed_forward          = 0;
    options.prefill_mode           = mode;
    options.measure_prefill_phases = mode == ninfer::PrefillMode::DecoderReplay;
    if (const char* pci = std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI");
        pci != nullptr && *pci != '\0') {
        options.expert_helper_pcis = {pci};
    }
    if (const char* pci = std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI");
        pci != nullptr && *pci != '\0') {
        require(!options.expert_helper_pcis.empty(), "the cold helper needs a hot helper address");
        options.expert_helper_pcis.emplace_back(pci);
        options.expert_helper_roles = ninfer::ExpertHelperRoles::Ordered;
    }
    if (const char* split = std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_PAIR_SPLIT");
        split != nullptr && *split != '\0') {
        options.expert_pair_split = ninfer::parse_expert_pair_split_flag(split);
    }
    if (const char* pins = std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_PRIMARY_PINS");
        pins != nullptr && *pins != '\0') {
        options.expert_primary_pins = pins;
    }
    if (const char* counts = std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_PLACEMENT_COUNTS");
        counts != nullptr && *counts != '\0') {
        options.expert_placement_counts = counts;
    }
    if (const char* margin = std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_HELPER_MARGIN");
        margin != nullptr && *margin != '\0') {
        options.expert_helper_margin_mib = ninfer::parse_expert_helper_margin_flag(margin);
    }
    if (const char* adaptive = std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_ADAPTIVE");
        adaptive != nullptr && std::string_view(adaptive) == "1") {
        options.expert_residency.mode              = ninfer::ExpertResidency::Adaptive;
        options.expert_residency.half_life_lookups = 65536;
    }
    return options;
}

bool stable_arithmetic(const ninfer::EngineOptions& options) {
    return options.expert_helper_pcis.empty() ||
           options.expert_residency.mode == ninfer::ExpertResidency::Static;
}

void require_replay_execution(const ninfer::GenerationResult& result,
                              const ninfer::EngineOptions& options);

Tokens generate(ninfer::Engine& engine, const Tokens& prompt, std::uint32_t outputs,
                const std::string& label) {
    const ninfer::GenerationResult result =
        engine.generate(engine.prepare_tokens(prompt, false), cold_greedy(outputs));
    require(result.finish_reason == ninfer::FinishReason::OutputLimit &&
                result.generated_token_ids.size() == outputs,
            label + ": output limit");
    return result.generated_token_ids;
}

void require_equal(const Tokens& actual, const Tokens& expected, const std::string& label) {
    if (actual == expected) { return; }
    const auto parted = std::ranges::mismatch(actual, expected).in1;
    throw std::runtime_error(label + ": tokens differ from the solo run at " +
                             std::to_string(parted - actual.begin()));
}

void concurrency(ninfer::Engine& engine, bool same_placement) {
    std::vector<Tokens> prompts;
    std::vector<Tokens> solo;
    for (std::uint32_t i = 0; i < kLanes; ++i) {
        prompts.push_back(prompt_tokens(kShortPrompt + 17 * i, 100 + i));
        solo.push_back(generate(engine, prompts.back(), kShortOutputs, "solo request"));
    }
    const ninfer::RuntimeStats before = engine.runtime_stats();
    std::vector<ninfer::GenerationHandle> handles;
    handles.reserve(prompts.size());
    for (const Tokens& prompt : prompts) {
        handles.push_back(
            engine.submit(engine.prepare_tokens(prompt, false), cold_greedy(kShortOutputs)));
    }
    for (std::size_t row = 0; row < handles.size(); ++row) {
        const ninfer::GenerationResult result = handles[row].wait();
        const std::string label               = "C=4 request " + std::to_string(row);
        require(result.generated_token_ids.size() == kShortOutputs, label + ": output limit");
        require(!same_placement || result.generated_token_ids.front() == solo[row].front(),
                label + ": first token differs from its solo run");
        const auto parted = std::ranges::mismatch(result.generated_token_ids, solo[row]).in1;
        // Model stops are disabled, so a stream may pass EOS and continue.
        constexpr ninfer::TokenId kEos = 1;
        const auto eos                 = std::ranges::find(result.generated_token_ids, kEos);
        std::cout << label << ": "
                  << (parted == result.generated_token_ids.end()
                          ? std::string("equal to its solo run")
                          : "parts from its solo run at " +
                                std::to_string(parted - result.generated_token_ids.begin()))
                  << (eos == result.generated_token_ids.end()
                          ? std::string()
                          : ", EOS at " + std::to_string(eos - result.generated_token_ids.begin()))
                  << '\n';
    }
    const ninfer::RuntimeStats after = engine.runtime_stats();
    require(after.decode_row_rounds - before.decode_row_rounds >
                after.decode_rounds - before.decode_rounds,
            "concurrent requests never shared a decode round");
}

void capacity_waits(const char* artifact, const char* engram) {
    // One reservation of kWaitPrompt + kWaitOutputs - 1 positions fits the pool at a time.
    const ninfer::EngineOptions options = engine_options(artifact, engram, kContext);
    ninfer::Engine engine(options);
    std::vector<Tokens> prompts;
    std::vector<Tokens> solo;
    for (std::uint32_t i = 0; i < 3; ++i) {
        prompts.push_back(prompt_tokens(kWaitPrompt, 200 + i));
        solo.push_back(generate(engine, prompts.back(), kWaitOutputs, "solo capacity request"));
    }
    std::vector<ninfer::GenerationHandle> handles;
    handles.reserve(prompts.size());
    for (const Tokens& prompt : prompts) {
        handles.push_back(
            engine.submit(engine.prepare_tokens(prompt, false), cold_greedy(kWaitOutputs)));
    }
    std::uint32_t waited = 0;
    for (std::uint32_t i = 0; i < 3; ++i) {
        const ninfer::GenerationResult result = handles[i].wait();
        require(result.finish_reason == ninfer::FinishReason::OutputLimit &&
                    result.generated_token_ids.size() == kWaitOutputs,
                "capacity-waiting request did not reach its output limit");
        if (stable_arithmetic(options)) {
            require_equal(result.generated_token_ids, solo[i],
                          "capacity-waiting request " + std::to_string(i));
        }
        waited += result.timings.queued_seconds > 0.5 ? 1U : 0U;
    }
    require(waited >= 2, "requests beyond the KV capacity did not wait for admission");
    std::cout << "capacity waits: " << waited << " requests waited"
              << (stable_arithmetic(options) ? ", tokens equal to solo" : "") << '\n';
}

void cancellation(ninfer::Engine& engine, bool same_placement) {
    const Tokens reference_prompt = prompt_tokens(kShortPrompt, 400);
    const Tokens reference        = generate(engine, reference_prompt, kShortOutputs, "reference");

    const std::uint64_t decoded = engine.runtime_stats().committed_decode_tokens;
    const ninfer::CancellationView decode_cancel(
        [&] { return engine.runtime_stats().committed_decode_tokens >= decoded + 8; });
    const ninfer::GenerationResult cancelled_decode =
        engine.generate(engine.prepare_tokens(prompt_tokens(kShortPrompt, 401), false),
                        greedy(1000), nullptr, decode_cancel);
    require(cancelled_decode.finish_reason == ninfer::FinishReason::Cancelled &&
                cancelled_decode.generated_token_ids.size() < 1000,
            "decode cancellation did not stop the request");

    const std::uint64_t prefilled = engine.runtime_stats().computed_prefill_tokens;
    const ninfer::CancellationView prefill_cancel(
        [&] { return engine.runtime_stats().computed_prefill_tokens > prefilled; });
    const ninfer::GenerationResult cancelled_prefill =
        engine.generate(engine.prepare_tokens(prompt_tokens(kLongPrompt, 402), false), greedy(16),
                        nullptr, prefill_cancel);
    require(cancelled_prefill.finish_reason == ninfer::FinishReason::Cancelled &&
                cancelled_prefill.generated_token_ids.empty(),
            "prefill cancellation produced output");

    const Tokens replay = generate(engine, reference_prompt, kShortOutputs, "after cancellations");
    if (same_placement) { require_equal(replay, reference, "request after cancellations"); }
    const ninfer::RuntimeStats stats = engine.runtime_stats();
    require(stats.running_requests == 0 && stats.waiting_requests == 0,
            "cancelled requests still hold lanes");
    std::cout << "cancellation: decode after " << cancelled_decode.generated_token_ids.size()
              << (same_placement ? " tokens; later request equal to its reference\n"
                                 : " tokens; later request reached its output limit\n");
}

ninfer::GenerationResult run(ninfer::Engine& engine, const Tokens& prompt,
                             ninfer::RequestOptions options, const std::string& label) {
    const std::uint32_t outputs = options.execution.requested_output_tokens;
    ninfer::GenerationResult result =
        engine.generate(engine.prepare_tokens(prompt, false), std::move(options));
    require(result.finish_reason == ninfer::FinishReason::OutputLimit &&
                result.generated_token_ids.size() == outputs,
            label + ": output limit");
    return result;
}

void require_reused(const ninfer::GenerationResult& result, std::size_t tokens,
                    const std::string& label) {
    require(result.prefix_reuse_source == ninfer::PrefixReuseSource::VramResident &&
                result.reused_prompt_tokens == tokens,
            label + ": reused " + std::to_string(result.reused_prompt_tokens) + " tokens, not " +
                std::to_string(tokens) + " from the retained lane");
}

void retention(ninfer::Engine& engine, bool same_placement) {
    // A frontier at a sub-chunk boundary: the reused turn appends the suffix as the second
    // prefill sub-chunk, exactly as the cold request of the whole prompt does.
    constexpr std::uint32_t kAligned         = 4096;
    const Tokens head                        = prompt_tokens(kAligned, 600);
    const Tokens tail                        = suffix_tokens(700, 601);
    const Tokens whole                       = concat({&head, &tail});
    const ninfer::RequestOptions cold        = cold_greedy(kShortOutputs);
    const ninfer::GenerationResult reference = run(engine, whole, cold, "cold whole prompt");
    require(reference.reused_prompt_tokens == 0, "a request without prefix reuse reused a lane");
    (void)run(engine, head, greedy(1), "aligned first turn");
    const ninfer::GenerationResult resumed = run(engine, whole, greedy(kShortOutputs), "resumed");
    require_reused(resumed, kAligned, "aligned continuation");
    if (same_placement) {
        require_equal(resumed.generated_token_ids, reference.generated_token_ids,
                      "continuation at a sub-chunk boundary");
    }

    // An agent turn: the next prompt holds the previous output and a tool result.
    const Tokens first = prompt_tokens(kShortPrompt, 610);
    const Tokens output =
        run(engine, first, greedy(kShortOutputs), "agent turn 1").generated_token_ids;
    const Tokens result                   = suffix_tokens(300, 611);
    const Tokens second                   = concat({&first, &output, &result});
    const std::size_t frontier            = first.size() + output.size() - 1;
    ninfer::RequestOptions disposable     = greedy(kShortOutputs);
    disposable.execution.cache_write      = false;
    const ninfer::GenerationResult forked = run(engine, second, disposable, "disposable turn");
    require_reused(forked, frontier, "disposable fork");
    // The fork's lane holds every token of `second` but keeps no turn checkpoint (a disposable
    // turn suppresses future-reuse captures), so turn 2 consumes the source at its frontier.
    const ninfer::GenerationResult consumed = run(engine, second, greedy(kShortOutputs), "turn 2");
    require_reused(consumed, frontier, "consumed source after its fork");
    if (same_placement) {
        require_equal(forked.generated_token_ids, consumed.generated_token_ids,
                      "fork against its unchanged source");
    }
    const Tokens third_result = suffix_tokens(200, 612);
    const Tokens third        = concat({&second, &consumed.generated_token_ids, &third_result});
    require_reused(run(engine, third, greedy(8), "agent turn 3"),
                   second.size() + consumed.generated_token_ids.size() - 1, "agent turn 3");

    // A request cancelled between decode rounds is retained at its published frontier.
    const Tokens cancel_prompt  = prompt_tokens(kShortPrompt, 620);
    const std::uint64_t decoded = engine.runtime_stats().committed_decode_tokens;
    const ninfer::CancellationView cancel(
        [&] { return engine.runtime_stats().committed_decode_tokens >= decoded + 8; });
    const ninfer::GenerationResult cancelled =
        engine.generate(engine.prepare_tokens(cancel_prompt, false), greedy(1000), nullptr, cancel);
    require(cancelled.finish_reason == ninfer::FinishReason::Cancelled &&
                !cancelled.generated_token_ids.empty(),
            "retention: decode cancellation did not stop after output");
    const Tokens resume_tail = suffix_tokens(50, 621);
    const Tokens resume = concat({&cancel_prompt, &cancelled.generated_token_ids, &resume_tail});
    // A cancellation between rounds leaves the last published token unappended; one observed
    // when its round resolves leaves it appended.
    const ninfer::GenerationResult after = run(engine, resume, greedy(8), "after cancellation");
    const std::size_t published = cancel_prompt.size() + cancelled.generated_token_ids.size();
    require_reused(after, after.reused_prompt_tokens == published ? published : published - 1,
                   "continuation of a cancelled request");
    std::cout << "retention: aligned continuation, fork and cancelled frontier reused"
              << (same_placement ? "; continuation and fork equal to their references\n" : "\n");
}

void turn_checkpoint(ninfer::Engine& engine, bool same_placement) {
    // A token prompt's turn frontier is its last position, so this one lies at a sub-chunk
    // boundary; the cold request splits its prefill there too, so both run the same forwards. The
    // regenerated reply reserves less than the retained frontier, and other lanes are idle:
    // admission must still prefer the checkpoint.
    constexpr std::uint32_t kBoundary = 4096;
    const Tokens prompt               = prompt_tokens(kBoundary + 1, 700);
    const Tokens shared(prompt.begin(), prompt.begin() + kBoundary);
    // Two prompts that diverge at P - 1: one forked, one consumed. The disposable fork takes no
    // checkpoint of its own, so the consumed turn resumes the source's.
    const Tokens fork_tail            = suffix_tokens(300, 701);
    const Tokens consume_tail         = suffix_tokens(300, 702);
    const Tokens fork_prompt          = concat({&shared, &fork_tail});
    const Tokens consume_prompt       = concat({&shared, &consume_tail});
    const ninfer::RequestOptions cold = cold_greedy(kShortOutputs);
    const Tokens regenerate_reference =
        run(engine, prompt, cold, "cold prompt").generated_token_ids;
    const Tokens fork_reference =
        run(engine, fork_prompt, cold, "cold forked prompt").generated_token_ids;
    const Tokens consume_reference =
        run(engine, consume_prompt, cold, "cold consumed prompt").generated_token_ids;

    // 300 output tokens overwrite more than the 256-slot rings' window of the prompt end.
    (void)run(engine, prompt, greedy(300), "long first reply");
    const auto require_checkpoint = [](const ninfer::GenerationResult& result,
                                       const std::string& label) {
        require(result.prefix_reuse_source == ninfer::PrefixReuseSource::VramResident &&
                    result.prefix_reuse_path == ninfer::PrefixReusePath::RestoreTurnCheckpoint &&
                    result.reused_prompt_tokens == kBoundary,
                label + ": did not resume at the turn checkpoint (reused " +
                    std::to_string(result.reused_prompt_tokens) + ")");
    };
    const ninfer::GenerationResult regenerated =
        run(engine, prompt, greedy(kShortOutputs), "regenerated reply");
    require_checkpoint(regenerated, "regenerated reply");
    ninfer::RequestOptions disposable     = greedy(kShortOutputs);
    disposable.execution.cache_write      = false;
    const ninfer::GenerationResult forked = run(engine, fork_prompt, disposable, "diverged fork");
    require_checkpoint(forked, "diverged fork");
    const ninfer::GenerationResult consumed =
        run(engine, consume_prompt, greedy(kShortOutputs), "diverged turn");
    require_checkpoint(consumed, "diverged turn");
    if (same_placement) {
        require_equal(regenerated.generated_token_ids, regenerate_reference,
                      "regenerated reply against the cold prompt");
    } else {
        const auto parted =
            std::ranges::mismatch(regenerated.generated_token_ids, regenerate_reference).in1;
        std::cout << "turn checkpoint: regenerated reply "
                  << (parted == regenerated.generated_token_ids.end()
                          ? std::string("equal to the cold prompt")
                          : "parts from the cold prompt at " +
                                std::to_string(parted - regenerated.generated_token_ids.begin()))
                  << '\n';
    }
    if (same_placement) {
        require_equal(forked.generated_token_ids, fork_reference,
                      "diverged fork against the cold prompt");
        require_equal(consumed.generated_token_ids, consume_reference,
                      "diverged turn against the cold prompt");
    }
    std::cout << "turn checkpoint: regenerated, forked and consumed at position " << kBoundary
              << (same_placement ? "; equal to the cold requests\n" : "\n");
}

// Runs with prefill steps of `step` tokens; returns the long prompt's solo reply.
Tokens prefill_interruption(const char* artifact, const char* engram, ninfer::PrefillMode mode,
                            std::uint32_t step) {
    constexpr std::uint32_t kOwnerPrompt  = 100000;
    constexpr std::uint32_t kOwnerOutputs = 16;
    constexpr std::uint32_t kInterContext = 102400;
    ninfer::EngineOptions options = engine_options(artifact, engram, 2 * kInterContext, mode);
    options.max_concurrency       = 2;
    options.max_context           = kInterContext;
    // Shared pacing: decode rounds and short prefills run between the owner's super-chunks.
    options.mixed_forward = ninfer::EngineOptions{}.mixed_forward;
    options.prefill_step  = step;
    ninfer::Engine engine(options);
    const bool same_placement = stable_arithmetic(options);

    const Tokens owner_prompt = prompt_tokens(kOwnerPrompt, 900);
    const Tokens short_prompt = prompt_tokens(kShortPrompt, 901);
    const ninfer::GenerationResult owner_solo =
        run(engine, owner_prompt, cold_greedy(kOwnerOutputs), "solo 100,000-token request");
    require_replay_execution(owner_solo, options);
    const ninfer::GenerationResult short_solo =
        run(engine, short_prompt, cold_greedy(kShortOutputs), "solo short request");

    const std::uint64_t base = engine.runtime_stats().computed_prefill_tokens;
    auto owner               = wait_for_progress(
        engine.submit(engine.prepare_tokens(owner_prompt, false), cold_greedy(kOwnerOutputs)),
        [&] { return engine.runtime_stats().computed_prefill_tokens >= base + step; },
        std::chrono::seconds(90), "interrupted owner: first prefill step");
    const ninfer::GenerationResult interrupting =
        run(engine, short_prompt, cold_greedy(kShortOutputs), "interrupting request");
    const std::uint64_t computed         = engine.runtime_stats().computed_prefill_tokens - base;
    const ninfer::GenerationResult owned = owner.get();
    require(owned.finish_reason == ninfer::FinishReason::OutputLimit &&
                owned.generated_token_ids.size() == kOwnerOutputs,
            "interrupted owner: output limit");
    require(computed < kOwnerPrompt + kShortPrompt,
            "the short request did not finish before the long prefill completed");
    if (same_placement) {
        require_equal(owned.generated_token_ids, owner_solo.generated_token_ids,
                      "interrupted owner against its solo run");
        require_equal(interrupting.generated_token_ids, short_solo.generated_token_ids,
                      "interrupting request against its solo run");
    }
    std::cout << "prefill interruption, steps of " << step << ": short request finished after "
              << computed << " prefill tokens; its time to first token "
              << interrupting.timings.first_token_seconds << " s (solo "
              << short_solo.timings.first_token_seconds << " s); owner first token "
              << owned.timings.first_token_seconds << " s (solo "
              << owner_solo.timings.first_token_seconds << " s)"
              << (same_placement ? "; both equal to their solo runs\n" : "\n");
    return owner_solo.generated_token_ids;
}

// Submits `prompt` and cancels it once its first prefill step has run; the step continues a
// retained lane, so the cancelled request publishes nothing and the lane must return to the state
// that step resumed. Engine::generate polls the cancellation view every 10 ms while the worker
// starts the next step at once, so the cancellation usually lands during the second step and takes
// effect at its boundary: the suffix after `reused` must outlast two steps, or that boundary
// completes the prompt.
void cancel_after_first_step(ninfer::Engine& engine, const Tokens& prompt, std::size_t reused,
                             const std::string& label) {
    if (prompt.size() - reused <= std::size_t{2} * kPrefillStep) {
        throw std::logic_error(label + ": the cancelled suffix does not outlast two prefill steps");
    }
    const std::uint64_t prefilled = engine.runtime_stats().computed_prefill_tokens;
    const ninfer::CancellationView cancel(
        [&] { return engine.runtime_stats().computed_prefill_tokens > prefilled; });
    const ninfer::GenerationResult cancelled =
        engine.generate(engine.prepare_tokens(prompt, false), greedy(16), nullptr, cancel);
    const std::uint64_t computed = engine.runtime_stats().computed_prefill_tokens - prefilled;
    require(cancelled.finish_reason == ninfer::FinishReason::Cancelled &&
                cancelled.generated_token_ids.empty() && computed < prompt.size() - reused,
            label + ": the prefill was not cancelled before its prompt completed");
}

// The CPU executor fixture holds the completing step deterministically. Here use a real second
// step long enough for the caller's cancellation poll, and insist it actually completed.
void cancel_completing_step(ninfer::Engine& engine, const Tokens& prompt, std::size_t reused) {
    using Clock         = std::chrono::steady_clock;
    const auto previous = engine.runtime_stats().computed_prefill_tokens;
    std::optional<Clock::time_point> first_boundary;
    const ninfer::CancellationView cancel([&] {
        if (engine.runtime_stats().computed_prefill_tokens == previous) { return false; }
        if (!first_boundary) { first_boundary = Clock::now(); }
        return Clock::now() - *first_boundary >= std::chrono::milliseconds(50);
    });
    const auto result =
        engine.generate(engine.prepare_tokens(prompt, false), greedy(16), nullptr, cancel);
    require(result.finish_reason == ninfer::FinishReason::Cancelled &&
                result.generated_token_ids.empty() &&
                engine.runtime_stats().computed_prefill_tokens - previous == prompt.size() - reused,
            "did not cancel a completed prefill step before resolving its sample");
}

void exercise_cancel_revert(const ninfer::EngineOptions& options) {
    ninfer::Engine engine(options);
    const bool adaptive       = options.speculative.adaptive_draft;
    const bool compare_tokens = !adaptive && stable_arithmetic(options);
    const std::string engine_label =
        std::string(options.prefill_mode == ninfer::PrefillMode::DecoderReplay ? "replay " : "") +
        (adaptive ? "DSpark revert" : "revert");
    const auto seed_outputs = adaptive ? 96U : kShortOutputs;

    // Frontier: the reference continuation runs from the first turn's retained state; the first
    // turn then runs again (cold: the lane holds the reference turn) to rebuild that same state,
    // which the cancelled request continues.
    const Tokens head = prompt_tokens(kShortPrompt, 800);
    const Tokens reply =
        run(engine, head, greedy(seed_outputs), engine_label + " first turn").generated_token_ids;
    const std::size_t frontier = head.size() + reply.size() - 1;
    const Tokens next_tail     = suffix_tokens(300, 801);
    const Tokens next          = concat({&head, &reply, &next_tail});
    const ninfer::GenerationResult reference =
        run(engine, next, greedy(kShortOutputs), engine_label + " reference continuation");
    require_reused(reference, frontier, engine_label + " reference continuation");
    const ninfer::GenerationResult rebuilt =
        run(engine, head, greedy(seed_outputs), engine_label + " rebuilt first turn");
    require(rebuilt.reused_prompt_tokens == 0,
            engine_label + ": the first turn did not rerun cold");
    const Tokens& rebuilt_reply = rebuilt.generated_token_ids;
    if (compare_tokens) {
        require_equal(rebuilt_reply, reply, engine_label + " rebuilt first turn");
    }
    const Tokens long_tail = suffix_tokens(kCancelSuffix, 802);
    cancel_after_first_step(engine, concat({&head, &rebuilt_reply, &long_tail}), frontier,
                            engine_label + " frontier");
    const ninfer::GenerationResult resumed =
        run(engine, concat({&head, &rebuilt_reply, &next_tail}), greedy(kShortOutputs),
            engine_label + " continuation after revert");
    require_reused(resumed, frontier, engine_label + " continuation after the cancelled prefill");
    require(reference.prefix_reuse_path == ninfer::PrefixReusePath::AppendAtFrontier &&
                resumed.prefix_reuse_path == ninfer::PrefixReusePath::AppendAtFrontier,
            engine_label + ": a continuation did not append at its exact frontier");
    if (compare_tokens) {
        require_equal(resumed.generated_token_ids, reference.generated_token_ids,
                      engine_label + " continuation after the cancelled prefill");
    }

    // Turn checkpoint: a 300-token reply wraps the rings past the prompt end; the regenerated
    // prompt resumes at the checkpoint, and so does a diverged prompt that is cancelled. The lane
    // returns to the checkpoint, from which the regenerated prompt resumes again.
    constexpr std::uint32_t kShared = 1000;
    const Tokens prompt             = prompt_tokens(kShared + 1, 810);
    const Tokens shared(prompt.begin(), prompt.begin() + kShared);
    (void)run(engine, prompt, greedy(300), engine_label + " long reply");
    const ninfer::GenerationResult regenerated =
        run(engine, prompt, greedy(kShortOutputs), engine_label + " regenerated reply");
    require(regenerated.prefix_reuse_path == ninfer::PrefixReusePath::RestoreTurnCheckpoint,
            engine_label + ": the regenerated reply did not resume at the turn checkpoint");
    require_reused(regenerated, kShared, engine_label + " regenerated reply");
    const Tokens diverged_tail = suffix_tokens(kCancelSuffix, 811);
    cancel_after_first_step(engine, concat({&shared, &diverged_tail}), kShared,
                            engine_label + " turn checkpoint");
    const ninfer::GenerationResult again =
        run(engine, prompt, greedy(kShortOutputs), engine_label + " regenerated after revert");
    require_reused(again, kShared, engine_label + " regenerated after the cancelled prefill");
    if (compare_tokens) {
        require_equal(again.generated_token_ids, regenerated.generated_token_ids,
                      engine_label + " regenerated after the cancelled prefill");
    }
    const Tokens final_tail = suffix_tokens(kPrefillStep + 4096, 812);
    cancel_completing_step(engine, concat({&shared, &final_tail}), kShared);
    const auto after_final =
        run(engine, prompt, greedy(kShortOutputs), engine_label + " after final cancellation");
    require_reused(after_final, kShared, engine_label + " final-step rewind");
    if (compare_tokens) {
        require_equal(after_final.generated_token_ids, regenerated.generated_token_ids,
                      engine_label + " final-step rewind");
    }
    std::cout << engine_label << ": cancelled prefills returned the lane to its frontier ("
              << frontier << ") and turn checkpoint (" << kShared << ")"
              << (compare_tokens ? "; continuations equal to their references\n" : "\n");
}

void chat(ninfer::Engine& engine) {
    ninfer::PromptInput input;
    input.messages.push_back(ninfer::ChatMessage{
        .role  = ninfer::ChatRole::User,
        .parts = {ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text,
                                      .text = "Write a C function that returns the larger of two "
                                              "ints."}}});
    input.options.enable_thinking = true;
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = 256;
    options.output.thinking_token_budget      = kReasoningBudget;
    const ninfer::GenerationResult result =
        engine.generate(engine.prepare(input), std::move(options));
    require(!result.reasoning.empty(), "the thinking chat published no reasoning");
    require(result.reasoning_limit.forced_closes == 1 &&
                result.reasoning_limit.used_tokens == kReasoningBudget,
            "the reasoning budget did not force the close after " +
                std::to_string(kReasoningBudget) + " tokens (used " +
                std::to_string(result.reasoning_limit.used_tokens) + ")");
    std::cout << "chat: " << result.generated_token_ids.size() << " tokens, reasoning '"
              << result.reasoning << "', content '" << result.content.substr(0, 200) << "'\n";
}

void score(ninfer::Engine& engine) {
    ninfer::ScoreOptions options;
    options.skip_tokens = 0;
    const ninfer::ScoreResult result =
        engine.score(engine.prepare_tokens(prompt_tokens(300, 500), false), options);
    require(result.tokens_scored == 299 && std::isfinite(result.mean_nll),
            "score did not report every position");
    std::cout << "score: mean NLL " << result.mean_nll << " over " << result.tokens_scored
              << " tokens\n";
}

// UTF-8 scalar count of valid UTF-8 text.
std::size_t scalars(const std::string& text) {
    return static_cast<std::size_t>(std::count_if(text.begin(), text.end(), [](char c) {
        return (static_cast<unsigned char>(c) & 0xC0U) != 0x80U;
    }));
}

ninfer::PromptInput user(std::string text, bool thinking) {
    ninfer::PromptInput input;
    input.messages.push_back(
        ninfer::ChatMessage{.role  = ninfer::ChatRole::User,
                            .parts = {ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text,
                                                          .text = std::move(text)}}});
    input.options.enable_thinking = thinking;
    return input;
}

// A chat client that cancels a reply and drops it: the next prompt holds the same messages and one
// more. It resumes at the end of the last message, as does the same prompt sent again.
void dropped_reply(ninfer::Engine& engine, bool same_placement) {
    std::string text;
    for (int line = 0; line < 150; ++line) {
        text += "Step " + std::to_string(line) + " of the build log is fine.\n";
    }
    const ninfer::PromptInput asked = user(text + "Which step failed?", true);
    ninfer::PromptInput followed    = asked;
    // At least one decoder window long, so that a bounded replay runs as in the cold prompt.
    std::string follow_up;
    for (int line = 0; line < 30; ++line) {
        follow_up += "Look at step " + std::to_string(line) + " again. ";
    }
    followed.messages.push_back(user(follow_up, true).messages.front());
    const auto prompt_size = engine.prepare(asked).summary().prompt_tokens;
    const Tokens reference =
        engine.generate(engine.prepare(followed), cold_greedy(kShortOutputs)).generated_token_ids;

    const std::uint64_t decoded = engine.runtime_stats().committed_decode_tokens;
    const ninfer::CancellationView cancel(
        [&] { return engine.runtime_stats().committed_decode_tokens >= decoded + 8; });
    const ninfer::GenerationResult cancelled =
        engine.generate(engine.prepare(asked), greedy(1000), nullptr, cancel);
    require(cancelled.finish_reason == ninfer::FinishReason::Cancelled,
            "dropped reply: the request was not cancelled");
    const auto require_resumed = [&](const ninfer::GenerationResult& result,
                                     const std::string& label) {
        // The header's two tokens and the question mark are prefilled again.
        require(result.prefix_reuse_path == ninfer::PrefixReusePath::RestoreTurnCheckpoint &&
                    result.reused_prompt_tokens == prompt_size - 3,
                label + ": reused " + std::to_string(result.reused_prompt_tokens) + " of the " +
                    std::to_string(prompt_size) + " tokens before the dropped reply");
    };
    ninfer::RequestOptions disposable = greedy(kShortOutputs);
    disposable.execution.cache_write  = false;
    const auto forked = engine.generate(engine.prepare(followed), std::move(disposable));
    require_resumed(forked, "dropped reply, disposable");
    const auto again = engine.generate(engine.prepare(asked), greedy(kShortOutputs));
    require_resumed(again, "dropped reply, same prompt again");
    const auto next = engine.generate(engine.prepare(followed), greedy(kShortOutputs));
    require_resumed(next, "dropped reply, next message");
    if (same_placement) {
        require_equal(next.generated_token_ids, forked.generated_token_ids,
                      "dropped reply, next message against its disposable fork");
    }
    // An edit of the last message resumes no kept chat, but the shared part is reported.
    ninfer::PromptInput edited = asked;
    edited.messages            = user(text + "Which step passed?", true).messages;
    const auto changed         = engine.generate(engine.prepare(edited), greedy(kShortOutputs));
    require(changed.longest_kept_prefix_tokens &&
                *changed.longest_kept_prefix_tokens + 10 > prompt_size &&
                *changed.longest_kept_prefix_tokens < prompt_size - 2 &&
                changed.reused_prompt_tokens < *changed.longest_kept_prefix_tokens,
            "edited message: the shared part of the kept chat was not reported");
    // The checkpoint lies inside a sub-chunk of the cold prompt, whose other shapes may round
    // differently.
    const auto parted = std::ranges::mismatch(next.generated_token_ids, reference).in1;
    std::cout << "dropped reply: the next message resumed at " << prompt_size - 3 << " of "
              << prompt_size << "; its reply "
              << (parted == next.generated_token_ids.end()
                      ? std::string("equals the cold prompt's")
                      : "parts from the cold prompt's at " +
                            std::to_string(parted - next.generated_token_ids.begin()))
              << '\n';
}

ninfer::RequestOptions p_less(std::uint32_t outputs, std::uint64_t seed) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.sampling.temperature    = 1.5F;
    options.execution.sampling.p_less         = true;
    options.execution.sampling.seed           = seed;
    return options;
}

// The news-app shape: bounded strings at 120 and 500 scalars, a nullable string of at least 30.
constexpr const char* kStorySchema =
    R"({"type":"object","properties":{"headline":{"type":"string","minLength":1,"maxLength":120},"summary":{"type":"string","minLength":1,"maxLength":500},"angle":{"type":["string","null"],"minLength":30},"kind":{"enum":["news_report","opinion_labeled","other"]}},"required":["headline","summary","angle","kind"],"additionalProperties":false})";

void require_story(const ninfer::GenerationResult& result, const std::string& label) {
    require(result.finish_reason == ninfer::FinishReason::StopToken,
            label + ": the document did not complete");
    const auto story     = nlohmann::json::parse(result.content);
    const auto& headline = story.at("headline").get_ref<const std::string&>();
    const auto& summary  = story.at("summary").get_ref<const std::string&>();
    require(
        story.size() == 4 && !headline.empty() && scalars(headline) <= 120 && !summary.empty() &&
            scalars(summary) <= 500 &&
            (story.at("angle").is_null() || scalars(story.at("angle").get<std::string>()) >= 30) &&
            story.at("kind").is_string(),
        label + ": the document violates its schema: " + result.content);
}

void constrained(ninfer::Engine& engine) {
    const std::string task =
        "Write a short news story about a city opening a new public library. Reply in JSON.";
    ninfer::PromptInput thinking = user(task, true);
    thinking.options.output_constraint =
        ninfer::OutputConstraint{ninfer::OutputConstraintKind::JsonSchema, kStorySchema};
    ninfer::RequestOptions budgeted       = p_less(1024, 11);
    budgeted.output.thinking_token_budget = 48;
    ninfer::PromptInput direct            = user(task, false);
    direct.options.output_constraint =
        ninfer::OutputConstraint{ninfer::OutputConstraintKind::JsonSchema, kStorySchema};
    ninfer::PromptInput tool =
        user("Do not answer in prose. Call inspect_file now with action 'read' and "
             "details {\"path\":\"src/main.cpp\",\"lines\":40} to show me the first 40 lines.",
             false);
    tool.options.tool_jsons = {
        R"({"type":"function","function":{"name":"inspect_file","description":"Read a text file. Set action to read and put the path and line count in details.","parameters":{"type":"object","properties":{"action":{"type":"string","minLength":1},"details":{"type":"object","properties":{"path":{"const":"src/main.cpp"},"lines":{"const":40}},"required":["path","lines"],"additionalProperties":false}},"required":["action","details"],"additionalProperties":false}}})"};
    std::vector<ninfer::GenerationHandle> handles;
    handles.push_back(engine.submit(engine.prepare(thinking), std::move(budgeted)));
    handles.push_back(engine.submit(engine.prepare(direct), p_less(1024, 12)));
    handles.push_back(engine.submit(engine.prepare(tool), p_less(512, 13)));
    handles.push_back(
        engine.submit(engine.prepare(user("Name three prime numbers.", false)), p_less(64, 14)));
    const ninfer::GenerationResult story_thinking = handles[0].wait();
    require(story_thinking.reasoning_limit.used_tokens <= 48,
            "the constrained thinking request crossed its reasoning budget");
    require_story(story_thinking, "thinking JSON");
    require_story(handles[1].wait(), "direct JSON");
    const ninfer::GenerationResult call = handles[2].wait();
    require(!call.tool_calls.empty() && call.content.find("｜DSML｜") == std::string::npos,
            "the tool request must publish a parsed call, not DSML markup (" +
                std::to_string(call.tool_calls.size()) +
                " parsed calls; content: " + call.content.substr(0, 600) + ")");
    for (const ninfer::ToolCall& made : call.tool_calls) {
        const auto arguments = nlohmann::json::parse(made.arguments_json);
        require(made.name == "inspect_file" && arguments.at("action") == "read" &&
                    arguments.at("details") ==
                        nlohmann::json{{"path", "src/main.cpp"}, {"lines", 40}},
                "the tool call lost the nonempty action or nested JSON argument: " +
                    made.arguments_json);
    }
    require(call.finish_reason == ninfer::FinishReason::StopToken,
            "the tool request did not end its turn");
    const auto peer = handles[3].wait();
    require(peer.finish_reason == ninfer::FinishReason::StopToken && !peer.content.empty(),
            "the unconstrained peer did not complete");
    std::cout << "constrained: thinking JSON " << story_thinking.content
              << "\nconstrained: " << call.tool_calls.size() << " tool call(s)"
              << (call.tool_calls.empty() ? "" : ": " + call.tool_calls[0].arguments_json) << '\n';
}

// DSpark rounds draft and accept, and the request statistics account for every output token.
void dspark(ninfer::Engine& engine) {
    const Tokens prompt = prompt_tokens(kShortPrompt, 900);
    for (const bool sampled : {false, true}) {
        ninfer::RequestOptions options      = sampled ? p_less(96, 21) : greedy(96);
        options.stop.include_model_defaults = false;
        const ninfer::GenerationResult result =
            engine.generate(engine.prepare_tokens(prompt, false), std::move(options));
        const ninfer::SpeculativeStats& spec = result.speculative;
        const std::string label              = sampled ? "DSpark p-less" : "DSpark greedy";
        require(result.generated_token_ids.size() == 96, label + ": output limit");
        require(spec.enabled && spec.backend == ninfer::SpeculativeBackend::DSpark &&
                    spec.rounds > 0 && spec.drafted_tokens > 0,
                label + ": no speculative round ran");
        // Without stops every round publishes in full: its accepted drafts and one more token.
        // The first output token comes from prefill.
        require(spec.accepted_tokens + spec.rounds + spec.fallback_steps == 95,
                label + ": round statistics do not account for the output");
        std::cout << label << ": " << spec.rounds << " rounds, " << spec.accepted_tokens << " of "
                  << spec.drafted_tokens << " drafts accepted, " << spec.fallback_steps
                  << " plain rounds\n";
    }
}

// Greedy raw output with five ranked alternatives, so every published token carries its record.
ninfer::RequestOptions observed(std::uint32_t outputs) {
    ninfer::RequestOptions options = greedy(outputs);
    options.output.raw             = true;
    options.output.top_logprobs    = 5;
    return options;
}

// Every published token's record of a greedy request: aligned with the tokens, a finite log
// probability of at most zero, five alternatives in descending order and, since greedy publishes
// each distribution's argmax (lowest id on ties, as the ranking), the token itself first with its
// own log probability.
void require_greedy_records(const ninfer::GenerationResult& result, const std::string& label) {
    require(result.content_logprobs.size() == result.generated_token_ids.size(),
            label + ": a published token has no logprob record");
    for (std::size_t i = 0; i < result.content_logprobs.size(); ++i) {
        const ninfer::TokenLogprob& record = result.content_logprobs[i];
        const auto top                     = record.alternatives();
        require(record.token == result.generated_token_ids[i] && std::isfinite(record.logprob) &&
                    record.logprob <= 0.0F && top.size() == 5 && top[0].token == record.token &&
                    top[0].logprob == record.logprob &&
                    std::is_sorted(
                        top.begin(), top.end(),
                        [](const ninfer::TokenAlternative& a, const ninfer::TokenAlternative& b) {
                            return a.logprob > b.logprob;
                        }),
                label + ": record " + std::to_string(i) + " is not the greedy token's");
    }
}

// Log probabilities under DSpark against `reference`, a plain Engine's observed(kLogprobOutputs)
// run of the same prompt. The two Engines never share an expert placement (DSpark's workspace and
// verify width change the device budget and the helper's reserve), so where the random prompt
// leaves a near tie their tokens may part even at the first, prefill-sampled one; later tokens
// also see the verify route's arithmetic, which differs from decode's. Every record up to and
// including the first parted token has the same context in both runs, so its token must be among
// the reference's five alternatives within the route floor; a record from the wrong verify column
// or row would miss by nats. The mean bound needs a sample: a single compared record is the
// parted near tie itself, which only the per-record bound covers.
constexpr std::uint32_t kLogprobOutputs = 96;

Tokens logprob_prompt() { return prompt_tokens(kShortPrompt, 950); }

void dspark_logprobs(ninfer::Engine& engine, const ninfer::GenerationResult& reference,
                     bool same_placement) {
    // With reuse, the second run would prefill only the last prompt token from the first run's
    // turn checkpoint. Keep both the prefill route and output mode fixed to isolate reporting.
    const Tokens prompt                      = logprob_prompt();
    ninfer::RequestOptions with_scores       = observed(kLogprobOutputs);
    with_scores.execution.allow_prefix_reuse = false;
    ninfer::RequestOptions without_scores    = with_scores;
    without_scores.output.top_logprobs.reset();
    const ninfer::GenerationResult plain =
        run(engine, prompt, std::move(without_scores), "DSpark without logprobs");
    const ninfer::GenerationResult reported =
        run(engine, prompt, std::move(with_scores), "DSpark logprobs");
    for (const ninfer::GenerationResult* result : {&plain, &reported}) {
        require(result->reused_prompt_tokens == 0, "a DSpark logprob run reused a prefix");
        require(result->speculative.rounds > 0 && result->speculative.drafted_tokens > 0 &&
                    result->speculative.accepted_tokens > 0,
                "a DSpark request did not draft and accept");
    }
    require(plain.content_logprobs.empty(), "DSpark without logprobs reported scores");
    if (same_placement) {
        require_equal(reported.generated_token_ids, plain.generated_token_ids,
                      "DSpark with logprobs against without");
        require(reported.speculative.accepted_per_position ==
                    plain.speculative.accepted_per_position,
                "logprobs changed DSpark acceptance");
    }
    require_greedy_records(reported, "DSpark logprobs");
    const auto agree = static_cast<std::size_t>(
        std::ranges::mismatch(reported.generated_token_ids, reference.generated_token_ids).in1 -
        reported.generated_token_ids.begin());
    const std::size_t compared = std::min(agree + 1, reported.content_logprobs.size());
    double total               = 0.0;
    double worst               = 0.0;
    for (std::size_t i = 0; i < compared; ++i) {
        const ninfer::TokenLogprob& record = reported.content_logprobs[i];
        const auto alternatives            = reference.content_logprobs[i].alternatives();
        const auto match =
            std::ranges::find(alternatives, record.token, &ninfer::TokenAlternative::token);
        require(match != alternatives.end(),
                "DSpark token " + std::to_string(i) + " is not among plain decode's alternatives");
        const double difference =
            std::abs(static_cast<double>(record.logprob) - static_cast<double>(match->logprob));
        total += difference;
        worst = std::max(worst, difference);
    }
    const double mean                 = total / static_cast<double>(compared);
    constexpr std::size_t kMeanSample = 8;
    require(worst <= 0.5 && (compared < kMeanSample || mean <= 0.05),
            "DSpark logprobs differ from plain decode's: mean " + std::to_string(mean) + ", max " +
                std::to_string(worst) + " over " + std::to_string(compared) + " records");
    std::cout << "DSpark logprobs: " << reported.speculative.rounds << " rounds, "
              << reported.speculative.accepted_tokens << " accepted drafts; against plain decode "
              << agree << " equal tokens, " << compared << " records compared, mean |dlogprob| "
              << mean << ", max " << worst << '\n';

    // A logprob request no longer turns speculation off for its batch.
    ninfer::GenerationHandle with =
        engine.submit(engine.prepare_tokens(prompt_tokens(kShortPrompt, 951), false), observed(64));
    ninfer::GenerationHandle without =
        engine.submit(engine.prepare_tokens(prompt_tokens(kShortPrompt, 952), false), greedy(64));
    const ninfer::GenerationResult batched_with    = with.wait();
    const ninfer::GenerationResult batched_without = without.wait();
    require(batched_with.speculative.drafted_tokens > 0 &&
                batched_without.speculative.drafted_tokens > 0,
            "a logprob request turned DSpark off for its batch");
    require_greedy_records(batched_with, "batched DSpark logprobs");
    std::cout << "DSpark logprobs: a batched logprob request and a plain one both drafted\n";
}

// The host KV tier Engines: two lanes over a pool of one context, the RAM tier and, with a
// directory, the SSD tier.
ninfer::EngineOptions tier_options(const char* artifact, const char* engram,
                                   const std::filesystem::path& disk,
                                   ninfer::PrefillMode mode = ninfer::PrefillMode::Full) {
    ninfer::EngineOptions options = engine_options(artifact, engram, kContext, mode);
    options.max_concurrency       = 2;
    options.kv_ram_capacity_bytes = std::size_t{2} << 30;
    if (!disk.empty()) {
        options.kv_disk_capacity_bytes = std::size_t{4} << 30;
        options.kv_disk_location       = disk;
    }
    return options;
}

void require_host_reuse(const ninfer::GenerationResult& result, ninfer::PrefixReuseSource source,
                        ninfer::PrefixReusePath path, std::size_t tokens,
                        const std::string& label) {
    require(result.prefix_reuse_source == source && result.prefix_reuse_path == path &&
                result.reused_prompt_tokens == tokens,
            label + ": reused " + std::to_string(result.reused_prompt_tokens) + " tokens from " +
                std::to_string(static_cast<int>(result.prefix_reuse_source)) + " through " +
                std::to_string(static_cast<int>(result.prefix_reuse_path)) + ", not " +
                std::to_string(tokens) + " from the host tier");
}

// A turn and the prompts that resume it from a host tier at a sub-chunk boundary (4,096), so the
// resumed prefill splits exactly as the cold request's: `whole` extends the frontier of `head`
// (a one-token reply), and `checkpoint_prompt` (4,097 tokens) regenerates at its checkpoint
// after a reply long enough to wrap the rings.
struct TierPrompts {
    static constexpr std::uint32_t kBoundary = 4096;

    explicit TierPrompts(std::uint32_t seed)
        : head(prompt_tokens(kBoundary, seed)), tail(suffix_tokens(700, seed + 1)),
          whole(concat({&head, &tail})), checkpoint_prompt(prompt_tokens(kBoundary + 1, seed + 2)) {
    }

    Tokens head;
    Tokens tail;
    Tokens whole;
    Tokens checkpoint_prompt;
};

// A retained request that reserves the whole pool (a one-context prompt with one output token,
// which appends nothing): its admission evicts every retained lane, however short. Admission
// releases only as many retained lanes as it needs, disposable ones first, so a shorter request
// can leave a small ordinary lane resident in VRAM.
void evict_all(ninfer::Engine& engine, std::uint32_t seed) {
    const std::uint64_t captures = engine.runtime_stats().kv_ram_captures;
    (void)run(engine, prompt_tokens(kContext, seed), greedy(1), "evicting request");
    require(engine.runtime_stats().kv_ram_captures > captures,
            "the evicting request stored no retained lane in RAM");
}

void ram_tier(ninfer::Engine& engine, const TierPrompts& prompts, const Tokens& whole_reference,
              const Tokens& checkpoint_reference, bool same_placement, std::uint32_t seed) {
    (void)run(engine, prompts.head, greedy(1), "RAM frontier turn");
    evict_all(engine, seed);
    const ninfer::GenerationResult resumed =
        run(engine, prompts.whole, greedy(kShortOutputs), "RAM frontier restore");
    require_host_reuse(resumed, ninfer::PrefixReuseSource::HostRam,
                       ninfer::PrefixReusePath::AppendAtFrontier, TierPrompts::kBoundary,
                       "RAM frontier restore");
    if (same_placement) {
        require_equal(resumed.generated_token_ids, whole_reference,
                      "RAM frontier restore against the cold whole prompt");
    }
    if (checkpoint_reference.empty()) { return; }
    (void)run(engine, prompts.checkpoint_prompt, greedy(300), "RAM checkpoint turn");
    evict_all(engine, seed + 1);
    const ninfer::GenerationResult regenerated =
        run(engine, prompts.checkpoint_prompt, greedy(kShortOutputs), "RAM checkpoint restore");
    require_host_reuse(regenerated, ninfer::PrefixReuseSource::HostRam,
                       ninfer::PrefixReusePath::RestoreTurnCheckpoint, TierPrompts::kBoundary,
                       "RAM checkpoint restore");
    if (same_placement) {
        require_equal(regenerated.generated_token_ids, checkpoint_reference,
                      "RAM checkpoint restore against the cold prompt");
    }
}

// The engine's published stats once no request is running or waiting.
ninfer::RuntimeStats settled_stats(ninfer::Engine& engine) {
    for (int i = 0; i < 1000; ++i) {
        const ninfer::RuntimeStats stats = engine.runtime_stats();
        if (stats.running_requests == 0 && stats.waiting_requests == 0) { return stats; }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    throw std::runtime_error("requests still hold lanes after their results");
}

// Exercise same-law hazard carry from both a retained fork and a RAM image. The online timing
// fit can choose different arms on the two requests, so a sampled trajectory is not an oracle.
void dspark_adaptive_reuse(ninfer::Engine& engine) {
    const Tokens first                = prompt_tokens(2000, 1050);
    ninfer::RequestOptions reply      = p_less(64, 51);
    reply.stop.include_model_defaults = false;
    ninfer::RequestOptions next       = p_less(kShortOutputs, 52);
    next.stop.include_model_defaults  = false;
    const Tokens output    = run(engine, first, reply, "DSpark p-less turn").generated_token_ids;
    const Tokens tail      = suffix_tokens(200, 1051);
    const Tokens continued = concat({&first, &output, &tail});
    const std::size_t frontier              = first.size() + output.size() - 1;
    ninfer::RequestOptions forked           = next;
    forked.execution.cache_write            = false;
    const ninfer::GenerationResult resident = run(engine, continued, forked, "DSpark VRAM turn 2");
    require_reused(resident, frontier, "DSpark VRAM turn 2");
    evict_all(engine, 1060);
    const ninfer::GenerationResult restored = run(engine, continued, next, "DSpark RAM turn 2");
    require_host_reuse(restored, ninfer::PrefixReuseSource::HostRam,
                       ninfer::PrefixReusePath::AppendAtFrontier, frontier, "DSpark RAM turn 2");
    for (const auto* result : {&resident, &restored}) {
        const auto& spec = result->speculative;
        require(result->generated_token_ids.size() == kShortOutputs && spec.enabled &&
                    spec.accepted_tokens + spec.rounds + spec.fallback_steps == kShortOutputs - 1,
                "adaptive DSpark continuation did not settle its output budget");
    }
}

void cancelled_eviction(ninfer::Engine& engine, const TierPrompts& prompts,
                        const Tokens& whole_reference, bool same_placement) {
    (void)run(engine, prompts.head, greedy(1), "stored turn");
    const Tokens victim = prompt_tokens(kLongPrompt, 1100);
    (void)run(engine, victim, greedy(1), "retained victim");
    // A decoding request keeps the next admission's copies off the critical path, so its
    // cancellation can land while its stores and restore are still in flight.
    const std::uint64_t decoded = engine.runtime_stats().committed_decode_tokens;
    auto decoder                = wait_for_progress(
        engine.submit(engine.prepare_tokens(prompt_tokens(kShortPrompt, 1101), false),
                      cold_greedy(200)),
        [&] { return engine.runtime_stats().committed_decode_tokens >= decoded + 2; },
        std::chrono::seconds(30), "cancelled eviction: first two decode tokens");
    const std::uint64_t captures = engine.runtime_stats().kv_ram_captures;
    const ninfer::CancellationView stored(
        [&] { return engine.runtime_stats().kv_ram_captures > captures; });
    const ninfer::GenerationResult cancelled =
        engine.generate(engine.prepare_tokens(prompts.whole, false), greedy(1000), nullptr, stored);
    require(cancelled.finish_reason == ninfer::FinishReason::Cancelled,
            "the request cancelled during its eviction was not cancelled");
    const ninfer::GenerationResult decoding = decoder.get();
    require(decoding.finish_reason == ninfer::FinishReason::OutputLimit &&
                decoding.generated_token_ids.size() == 200,
            "the request decoding beside a cancelled eviction did not reach its limit");
    const Tokens victim_tail = suffix_tokens(64, 1102);
    const Tokens continued   = concat({&victim, &victim_tail});
    require_host_reuse(run(engine, continued, greedy(8), "evicted victim's continuation"),
                       ninfer::PrefixReuseSource::HostRam,
                       ninfer::PrefixReusePath::AppendAtFrontier, victim.size(),
                       "evicted victim's continuation");
    const Tokens replay =
        run(engine, prompts.whole, cold_greedy(kShortOutputs), "after the cancelled eviction")
            .generated_token_ids;
    if (same_placement) {
        require_equal(replay, whole_reference, "request after the cancelled eviction");
    }
    static_cast<void>(settled_stats(engine));
}

// A chat of a long system turn with tools, then `task` as the user turn (thinking off).
ninfer::PromptInput agent_chat(std::uint32_t system_seed, const std::string& task) {
    std::string system = "You are a coding agent working in a large C++ repository.\n";
    for (std::uint32_t rule = 0; rule < 260; ++rule) {
        system += "Rule " + std::to_string(system_seed * 1000 + rule) +
                  ": keep every change reviewed, tested and documented before it lands.\n";
    }
    ninfer::PromptInput input;
    input.messages = {
        ninfer::ChatMessage{.role  = ninfer::ChatRole::System,
                            .parts = {ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text,
                                                          .text = std::move(system)}}},
        ninfer::ChatMessage{
            .role  = ninfer::ChatRole::User,
            .parts = {ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = task}}}};
    input.options.enable_thinking = false;
    input.options.tool_jsons      = {
        R"({"type":"function","function":{"name":"read_file","description":"Read a text file.","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}})"};
    return input;
}

ninfer::GenerationResult chat_turn(ninfer::Engine& engine, const ninfer::PromptInput& input,
                                   ninfer::RequestOptions options, const std::string& label) {
    const std::uint32_t outputs     = options.execution.requested_output_tokens;
    ninfer::GenerationResult result = engine.generate(engine.prepare(input), std::move(options));
    require(result.finish_reason == ninfer::FinishReason::OutputLimit &&
                result.generated_token_ids.size() == outputs,
            label + ": output limit");
    return result;
}

// System-prompt entries on a tier Engine with --kv-ram-system-prompts 2. The system turn is
// about 5,000 tokens; every prefill step ends at the system prefix, so the cold conversation and
// the restored one run the same steps after it.
void system_prompts(ninfer::Engine& engine, bool same_placement) {
    const ninfer::PromptInput first   = agent_chat(1, "List the build targets.");
    const ninfer::PromptInput second  = agent_chat(1, "Explain why the unit tests fail.");
    const ninfer::PromptInput third   = agent_chat(1, "Summarize the README.");
    ninfer::RequestOptions cold       = greedy(kShortOutputs);
    cold.execution.allow_prefix_reuse = false;
    // A request without prefix reuse splits at the system prefix but stores nothing.
    const Tokens second_cold =
        chat_turn(engine, second, cold, "cold system-prompt turn").generated_token_ids;
    require(engine.runtime_stats().kv_ram_system_prompt_entries == 0,
            "a request without prefix reuse stored its system prefix");
    const ninfer::GenerationResult stored =
        chat_turn(engine, first, greedy(kShortOutputs), "system prefix capture");
    require(stored.reused_prompt_tokens == 0 && stored.system_prompt_cache_hit_tokens == 0 &&
                engine.runtime_stats().kv_ram_system_prompt_entries == 1,
            "the first conversation did not store its system prefix");
    // Neither the retained first conversation's frontier nor its turn checkpoint is a prefix of
    // the second, so only the system entry matches.
    const ninfer::GenerationResult hit =
        chat_turn(engine, second, greedy(kShortOutputs), "system prefix restore");
    require(hit.prefix_reuse_source == ninfer::PrefixReuseSource::HostRam &&
                hit.prefix_reuse_path == ninfer::PrefixReusePath::AppendAtFrontier &&
                hit.reused_prompt_tokens > 2000 &&
                hit.system_prompt_cache_hit_tokens == hit.reused_prompt_tokens,
            "the second conversation reused " + std::to_string(hit.reused_prompt_tokens) +
                " tokens (system hit " + std::to_string(hit.system_prompt_cache_hit_tokens) +
                "), not the system prefix");
    if (same_placement) {
        require_equal(hit.generated_token_ids, second_cold,
                      "system prefix restore against the cold conversation");
    }
    const ninfer::GenerationResult again =
        chat_turn(engine, third, greedy(kShortOutputs), "second system prefix restore");
    require(again.system_prompt_cache_hit_tokens == hit.system_prompt_cache_hit_tokens,
            "a restore consumed the system-prompt entry");
    // A conversation whose prompt passes one super-chunk (16,384 tokens) after a cold start at
    // 0: its cold prefill steps after the system prefix must be the restored request's.
    std::string long_task = "Review these steps in order.\n";
    ninfer::PromptInput long_chat;
    std::size_t long_tokens = 0;
    for (std::uint32_t step = 0; long_tokens <= 17000; ++step) {
        for (std::uint32_t line = 0; line < 100; ++line) {
            long_task += "Step " + std::to_string(step * 100 + line) +
                         ": inspect the module and report what it does.\n";
        }
        long_chat   = agent_chat(1, long_task);
        long_tokens = engine.prepare(long_chat).token_ids().size();
    }
    require(long_tokens + kShortOutputs < kContext, "the long conversation exceeds the context");
    const Tokens long_cold =
        chat_turn(engine, long_chat, cold, "cold long conversation").generated_token_ids;
    const ninfer::GenerationResult long_hit =
        chat_turn(engine, long_chat, greedy(kShortOutputs), "long conversation restore");
    require(long_hit.system_prompt_cache_hit_tokens == hit.system_prompt_cache_hit_tokens,
            "the long conversation did not restore the system prefix");
    if (same_placement) {
        require_equal(long_hit.generated_token_ids, long_cold,
                      "long system prefix restore against its cold conversation");
    }
    (void)chat_turn(engine, agent_chat(2, "List the build targets."), greedy(1),
                    "second system turn");
    (void)chat_turn(engine, agent_chat(3, "List the build targets."), greedy(1),
                    "third system turn");
    const ninfer::RuntimeStats stats = settled_stats(engine);
    require(stats.kv_ram_system_prompt_entries == 2 && stats.kv_ram_system_prompt_restores >= 2 &&
                stats.kv_ram_system_prompt_evictions >= 1,
            "the system-prompt limit did not hold two entries and evict the least recent");
    std::cout << "system prompts: a " << hit.system_prompt_cache_hit_tokens
              << "-token prefix restored three times, once under a " << long_tokens
              << "-token prompt" << (same_placement ? ", equal to the cold conversation" : "")
              << "; the limit evicted the least recent entry\n";
}

// Removes the test's disk directory however the test ends.
struct TemporaryDirectory {
    explicit TemporaryDirectory(std::filesystem::path where) : path(std::move(where)) {
        std::filesystem::create_directories(path);
    }

    TemporaryDirectory(const TemporaryDirectory&)            = delete;
    TemporaryDirectory& operator=(const TemporaryDirectory&) = delete;

    ~TemporaryDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }

    std::filesystem::path path;
};

void require_replay_execution(const ninfer::GenerationResult& result,
                              const ninfer::EngineOptions& options) {
    if (options.prefill_mode != ninfer::PrefillMode::DecoderReplay) { return; }
    const auto& phases = result.timings.prefill_phases;
    require(phases.encoder_seconds > 0 && phases.tail_seconds > 0,
            "expected a completed decoder replay");
    if (options.expert_helper_pcis.size() == 2) {
        require(phases.helper_wait_seconds > 0, "expected a replay with helper DMA tickets");
    }
}

void replay_tiers(const char* artifact, const char* engram) {
    constexpr auto mode = ninfer::PrefillMode::DecoderReplay;
    const TemporaryDirectory directory(std::filesystem::temp_directory_path() /
                                       ("deepseek-replay-tiers-" + std::to_string(::getpid())));
    auto options                     = tier_options(artifact, engram, directory.path, mode);
    options.speculative.backend      = ninfer::SpeculativeBackend::DSpark;
    options.speculative.draft_tokens = 3;
    options.kv_ram_system_prompts    = 2;
    require(stable_arithmetic(options), "replay tier comparisons need static ownership");
    const TierPrompts ram(1090), disk(1100);
    auto fork                  = greedy(kShortOutputs);
    fork.execution.cache_write = false;
    const auto same = [&](const ninfer::GenerationResult& a, const ninfer::GenerationResult& b,
                          const std::string& label) {
        require_equal(a.generated_token_ids, b.generated_token_ids, label);
        require(a.speculative.drafted_tokens > 0 && b.speculative.drafted_tokens > 0 &&
                    a.speculative.accepted_per_position == b.speculative.accepted_per_position,
                label + ": DSpark continuation differs or did not draft");
    };
    ninfer::GenerationResult disk_frontier, disk_checkpoint;
    {
        ninfer::Engine engine(options);
        require_replay_execution(run(engine, ram.head, greedy(1), "replay RAM base"), options);
        const auto reference = run(engine, ram.whole, fork, "replay VRAM fork");
        require_host_reuse(reference, ninfer::PrefixReuseSource::VramResident,
                           ninfer::PrefixReusePath::AppendAtFrontier, TierPrompts::kBoundary,
                           "replay VRAM fork");
        evict_all(engine, 1095);
        const auto from_ram = run(engine, ram.whole, greedy(kShortOutputs), "replay RAM restore");
        require_host_reuse(from_ram, ninfer::PrefixReuseSource::HostRam,
                           ninfer::PrefixReusePath::AppendAtFrontier, TierPrompts::kBoundary,
                           "replay RAM restore (the disposable branch must not have persisted)");
        same(reference, from_ram, "replay RAM versus the same VRAM frontier");
        (void)run(engine, ram.checkpoint_prompt, greedy(300), "replay RAM checkpoint seed");
        const auto checkpoint = run(engine, ram.checkpoint_prompt, fork, "replay VRAM checkpoint");
        require_host_reuse(checkpoint, ninfer::PrefixReuseSource::VramResident,
                           ninfer::PrefixReusePath::RestoreTurnCheckpoint, TierPrompts::kBoundary,
                           "replay VRAM checkpoint");
        evict_all(engine, 1096);
        const auto rewind =
            run(engine, ram.checkpoint_prompt, greedy(kShortOutputs), "replay RAM rewind");
        require_host_reuse(rewind, ninfer::PrefixReuseSource::HostRam,
                           ninfer::PrefixReusePath::RestoreTurnCheckpoint, TierPrompts::kBoundary,
                           "replay RAM rewind");
        same(checkpoint, rewind, "replay RAM versus the same VRAM checkpoint");
        system_prompts(engine, true);
        // Keep the sources cache-writable; their disposable branches never enter RAM or SSD.
        (void)run(engine, disk.head, greedy(1), "replay SSD frontier seed");
        disk_frontier = run(engine, disk.whole, fork, "replay SSD frontier reference");
        (void)run(engine, disk.checkpoint_prompt, greedy(300), "replay SSD checkpoint seed");
        disk_checkpoint =
            run(engine, disk.checkpoint_prompt, fork, "replay SSD checkpoint reference");
        require_host_reuse(disk_frontier, ninfer::PrefixReuseSource::VramResident,
                           ninfer::PrefixReusePath::AppendAtFrontier, TierPrompts::kBoundary,
                           "replay SSD frontier reference");
        require_host_reuse(disk_checkpoint, ninfer::PrefixReuseSource::VramResident,
                           ninfer::PrefixReusePath::RestoreTurnCheckpoint, TierPrompts::kBoundary,
                           "replay SSD checkpoint reference");
    }
    {
        ninfer::Engine engine(options);
        const auto frontier = run(engine, disk.whole, greedy(kShortOutputs), "replay SSD frontier");
        const auto checkpoint =
            run(engine, disk.checkpoint_prompt, greedy(kShortOutputs), "replay SSD checkpoint");
        require_host_reuse(frontier, ninfer::PrefixReuseSource::HostDisk,
                           ninfer::PrefixReusePath::AppendAtFrontier, TierPrompts::kBoundary,
                           "replay SSD frontier");
        require_host_reuse(checkpoint, ninfer::PrefixReuseSource::HostDisk,
                           ninfer::PrefixReusePath::RestoreTurnCheckpoint, TierPrompts::kBoundary,
                           "replay SSD checkpoint");
        same(disk_frontier, frontier, "replay SSD versus the same VRAM frontier");
        same(disk_checkpoint, checkpoint, "replay SSD versus the same VRAM checkpoint");
    }
    // The prefill mode is part of the SSD tier's target-state fingerprint, so a full-prefill Engine
    // refuses to open the replay directory instead of reusing any entry in it.
    options.prefill_mode = ninfer::PrefillMode::Full;
    bool rejected        = false;
    try {
        const ninfer::Engine full(options);
    } catch (const std::runtime_error& error) {
        rejected =
            std::string_view(error.what()).find("KV disk fingerprint mismatch: target_state") !=
            std::string_view::npos;
        if (!rejected) { throw; }
    }
    require(rejected, "full prefill opened a replay SSD directory");
}

void require_no_windows(ninfer::Engine& engine) {
    require(engine.runtime_stats().kv_execution_window_tokens == 0,
            "a DeepSeek Engine with the RAM tier reports execution windows");
}

void kv_tiers(const char* artifact, const char* engram) {
    const TemporaryDirectory directory(std::filesystem::temp_directory_path() /
                                       ("deepseek-kv-tiers-" + std::to_string(::getpid())));
    const std::filesystem::path& disk = directory.path;
    const TierPrompts ram_prompts(1000);
    const TierPrompts disk_prompts(1010);
    Tokens ram_whole, ram_checkpoint, disk_whole, disk_checkpoint;
    bool same_placement = false;
    {
        const ninfer::EngineOptions options = tier_options(artifact, engram, disk);
        same_placement                      = stable_arithmetic(options);
        ninfer::Engine engine(options);
        require_no_windows(engine);
        const ninfer::RequestOptions cold = cold_greedy(kShortOutputs);
        ram_whole      = run(engine, ram_prompts.whole, cold, "cold whole").generated_token_ids;
        ram_checkpoint = run(engine, ram_prompts.checkpoint_prompt, cold, "cold checkpoint prompt")
                             .generated_token_ids;
        disk_whole = run(engine, disk_prompts.whole, cold, "cold disk whole").generated_token_ids;
        disk_checkpoint =
            run(engine, disk_prompts.checkpoint_prompt, cold, "cold disk checkpoint prompt")
                .generated_token_ids;
        ram_tier(engine, ram_prompts, ram_whole, ram_checkpoint, same_placement, 1020);
        std::cout << "RAM tier: frontier and turn checkpoint restored"
                  << (same_placement ? ", equal to the cold requests\n" : "\n");
        cancelled_eviction(engine, ram_prompts, ram_whole, same_placement);
        std::cout << "RAM tier: cancellation after an eviction\n";
        // Retained at shutdown, which stores both lanes and writes every RAM entry to disk.
        (void)run(engine, disk_prompts.checkpoint_prompt, greedy(300), "SSD checkpoint turn");
        (void)run(engine, disk_prompts.head, greedy(1), "SSD frontier turn");
    }
    {
        ninfer::Engine engine(tier_options(artifact, engram, disk));
        const ninfer::GenerationResult resumed =
            run(engine, disk_prompts.whole, greedy(kShortOutputs), "SSD frontier restore");
        require_host_reuse(resumed, ninfer::PrefixReuseSource::HostDisk,
                           ninfer::PrefixReusePath::AppendAtFrontier, TierPrompts::kBoundary,
                           "SSD frontier restore");
        const ninfer::GenerationResult regenerated =
            run(engine, disk_prompts.checkpoint_prompt, greedy(kShortOutputs),
                "SSD checkpoint restore");
        require_host_reuse(regenerated, ninfer::PrefixReuseSource::HostDisk,
                           ninfer::PrefixReusePath::RestoreTurnCheckpoint, TierPrompts::kBoundary,
                           "SSD checkpoint restore");
        if (same_placement) {
            require_equal(resumed.generated_token_ids, disk_whole,
                          "SSD frontier restore against the cold whole prompt");
            require_equal(regenerated.generated_token_ids, disk_checkpoint,
                          "SSD checkpoint restore against the cold prompt");
        }
        std::cout << "SSD tier: frontier and turn checkpoint restored"
                  << (same_placement ? ", equal to the cold requests\n" : "\n");
    }
    {
        ninfer::EngineOptions options      = tier_options(artifact, engram, {});
        options.speculative.backend        = ninfer::SpeculativeBackend::DSpark;
        options.speculative.draft_tokens   = 5;
        options.speculative.adaptive_draft = true;
        ninfer::Engine engine(options);
        require_no_windows(engine);
        const TierPrompts prompts(1030);
        const ninfer::RequestOptions cold = cold_greedy(kShortOutputs);
        const Tokens whole =
            run(engine, prompts.whole, cold, "DSpark cold whole").generated_token_ids;
        const Tokens checkpoint =
            run(engine, prompts.checkpoint_prompt, cold, "DSpark cold checkpoint prompt")
                .generated_token_ids;
        ram_tier(engine, prompts, whole, checkpoint, false, 1040);
        dspark_adaptive_reuse(engine);
        std::cout << "Adaptive DSpark RAM tier: frontier, turn checkpoint and p-less "
                     "continuation restored\n";
    }
    {
        ninfer::EngineOptions options = tier_options(artifact, engram, {});
        options.kv_ram_system_prompts = 2;
        ninfer::Engine engine(options);
        system_prompts(engine, stable_arithmetic(options));
    }
}

using ProfileSnapshot = nlohmann::json;

ProfileSnapshot profile_snapshot(const std::filesystem::path& stem, std::string_view profile) {
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(stem.parent_path())) {
        if (!entry.is_directory() ||
            !entry.path().filename().string().starts_with(stem.filename().string() + ".")) {
            continue;
        }
        for (const auto& file : std::filesystem::directory_iterator(entry.path())) {
            if (file.path().extension() == ".json") { files.push_back(file.path()); }
        }
    }
    require(files.size() >= 2, "missing startup and final profile route snapshots");
    std::ranges::sort(files);
    std::ifstream first(files.front()), last(files.back());
    const auto startup = ProfileSnapshot::parse(first);
    const auto final   = ProfileSnapshot::parse(last);
    require(startup.at("rounds") == 0 && final.at("rounds").get<std::uint64_t>() > 0 &&
                final.at("checkpoint") == "1214" && final.at("expert_profile") == profile &&
                startup.at("source_ids") == final.at("source_ids") &&
                startup.at("static_placement_digest") == final.at("static_placement_digest"),
            "wrong route snapshot identity or no decode/verify rounds");
    const auto& counts = final.at("decode_lookups");
    const auto& ids    = final.at("source_ids");
    namespace ds       = ninfer::targets::deepseek_v4_1_flash;
    require(counts.size() == ds::kLayers && ids.size() == counts.size(), "wrong route layers");
    std::uint64_t total = 0;
    for (std::size_t layer = 0; layer < counts.size(); ++layer) {
        const auto width = ids[layer].size();
        require(
            counts[layer].size() == width && width >= ninfer::ops::kIqMinExpertsPerLayer &&
                width <= ds::kWideRouterStride && (profile != "cal1" || width == ds::kExperts) &&
                (profile != "code" || width == static_cast<std::size_t>(ds::kCodeWidths[layer])),
            "route snapshot includes padding or drops live experts");
        for (const auto& count : counts[layer]) { total += count.get<std::uint64_t>(); }
    }
    require(total > 0 && final.at("codecs").at("iq").at("decode_lookups") == total &&
                final.at("miss_bytes") == 0,
            "wrong route snapshot lookup totals or unexpected tail");
    return final;
}

void compare_profile_transition(const ninfer::GenerationResult& resident,
                                const ninfer::GenerationResult& disk, const std::string& label) {
    require_equal(disk.generated_token_ids, resident.generated_token_ids, label);
    require(resident.speculative.drafted_tokens > 0 &&
                disk.speculative.drafted_tokens == resident.speculative.drafted_tokens &&
                disk.speculative.accepted_per_position ==
                    resident.speculative.accepted_per_position,
            label + ": DSpark continuation differs or did not draft");
    require_greedy_records(resident, label);
    require_greedy_records(disk, label);
    for (std::size_t i = 0; i < resident.content_logprobs.size(); ++i) {
        const auto a = resident.content_logprobs[i].alternatives();
        const auto b = disk.content_logprobs[i].alternatives();
        for (std::size_t j = 0; j < a.size(); ++j) {
            require(a[j].token == b[j].token && std::abs(a[j].logprob - b[j].logprob) <= 1e-5F,
                    label + ": resumed predictive distribution differs");
        }
    }
}

enum class ForeignNamespaces { All, Cal1 };

void expert_profile_tiers(const char* artifact, const char* engram, ninfer::PrefillMode mode,
                          ForeignNamespaces foreign) {
    const TemporaryDirectory directory(std::filesystem::temp_directory_path() /
                                       ("deepseek-expert-profiles-" + std::to_string(::getpid())));
    namespace ds = ninfer::targets::deepseek_v4_1_flash;
    std::vector<std::pair<std::string, TierPrompts>> profiles;
    std::vector<Tokens> decomp_ids;
    bool separate = false; // A separate inventory has only the decomp profile.
    {
        const ninfer::artifact::Reader reader(artifact);
        separate = reader.find("text/layers/0/routed_experts/gate_up") == nullptr;
        if (!separate) { profiles.emplace_back("cal1", TierPrompts(1100)); }
        if (foreign == ForeignNamespaces::All &&
            reader.find("text/layers/0/router/code/rows") != nullptr) {
            profiles.emplace_back("code", TierPrompts(1110));
        }
        if (reader.find("text/layers/0/router/decomp/rows") != nullptr) {
            profiles.emplace_back("decomp", TierPrompts(1120));
            for (int layer = 0; layer < ds::kLayers; ++layer) {
                const auto name = "text/layers/" + std::to_string(layer) + "/router/decomp/rows";
                const auto rows = reader.payload(name).data;
                constexpr auto row_bytes = 3 * sizeof(std::int32_t);
                require(rows.size() % row_bytes == 0 &&
                            rows.size() <= ds::kWideRouterStride * row_bytes,
                        "invalid decomp row directory");
                auto& ids = decomp_ids.emplace_back(rows.size() / row_bytes);
                for (std::size_t row = 0; row < ids.size(); ++row) {
                    std::memcpy(&ids[row], rows.data() + row * row_bytes, sizeof(ids[row]));
                }
            }
        }
    }
    require(profiles.size() > (separate ? 0U : 1U), "expert profile test needs a 1214 superset");
    auto options = tier_options(artifact, engram, directory.path, mode);
    require(options.expert_helper_pcis.size() == 2 && stable_arithmetic(options),
            "expert profile test requires a static ordered pair");
    // Live VRAM can change after the first Engine loads kernels. Pin all three planner inputs
    // so owner and mirror selection cannot change the BF16 partials being compared on restart.
    // A lowered helper margin adds its difference from the default to both helper budgets.
    const auto margin_mib =
        options.expert_helper_margin_mib.value_or(ninfer::kDefaultExpertHelperMarginMib);
    const std::uint64_t helper_bytes =
        32'600'000'000 + (std::uint64_t{ninfer::kDefaultExpertHelperMarginMib - margin_mib} << 20);
    options.deepseek_expert_pair_budget = ninfer::DeepSeekExpertPairBudget{
        .primary_bytes = 17'700'000'000, .hot_bytes = helper_bytes, .cold_bytes = helper_bytes};
    options.kv_capacity              = ninfer::KvCapacityPolicy::explicit_capacity(2'970'048);
    options.speculative.backend      = ninfer::SpeculativeBackend::DSpark;
    options.speculative.draft_tokens = 3;
    auto fork                        = observed(kShortOutputs);
    fork.execution.cache_write       = false;
    constexpr std::array paths{ninfer::PrefixReusePath::AppendAtFrontier,
                               ninfer::PrefixReusePath::RestoreTurnCheckpoint};
    ProfileSnapshot cal1_ids;
    for (const auto& [profile, prompts] : profiles) {
        const std::array inputs{&prompts.whole, &prompts.checkpoint_prompt};
        options.expert_profile            = profile;
        options.expert_route_profile_path = directory.path / (profile + "-seed");
        std::array<ninfer::GenerationResult, paths.size()> expected, restored;
        {
            ninfer::Engine engine(options);
            for (const auto& [previous, prior] : profiles) {
                if (profile == previous) { break; }
                // These exact prompts were already proven readable in the earlier namespace.
                for (const auto* input : {&prior.whole, &prior.checkpoint_prompt}) {
                    const auto cold = run(engine, *input, fork, "cross-profile SSD rejection");
                    require(cold.reused_prompt_tokens == 0, "cross-profile SSD state was reused");
                }
                std::cout << "SSD namespace rejection: active=" << profile
                          << " foreign=" << previous << " frontier=pass checkpoint=pass\n";
            }
            (void)run(engine, prompts.head, greedy(1), "SSD frontier seed");
            expected[0] = run(engine, *inputs[0], fork, "resident frontier reference");
            (void)run(engine, prompts.checkpoint_prompt, greedy(300), "SSD checkpoint seed");
            expected[1] = run(engine, *inputs[1], fork, "resident checkpoint reference");
            for (std::size_t i = 0; i < paths.size(); ++i) {
                require_host_reuse(expected[i], ninfer::PrefixReuseSource::VramResident, paths[i],
                                   TierPrompts::kBoundary, "resident reference");
            }
        }
        const auto seed = profile_snapshot(options.expert_route_profile_path, profile);
        options.expert_route_profile_path = directory.path / (profile + "-restart");
        {
            ninfer::Engine engine(options);
            for (std::size_t i = 0; i < paths.size(); ++i) {
                restored[i] = run(engine, *inputs[i], observed(kShortOutputs), "SSD restore");
                require_host_reuse(restored[i], ninfer::PrefixReuseSource::HostDisk, paths[i],
                                   TierPrompts::kBoundary, "same-profile SSD restore");
            }
        }
        const auto restart = profile_snapshot(options.expert_route_profile_path, profile);
        require(seed.at("static_placement_digest") == restart.at("static_placement_digest"),
                profile + ": placement changed between starts; numerical comparison is invalid");
        require(seed.at("source_ids") == restart.at("source_ids"), "keep changed on restart");
        for (std::size_t i = 0; i < paths.size(); ++i) {
            compare_profile_transition(expected[i], restored[i], profile + " SSD versus VRAM");
        }
        if (profile == "cal1") {
            cal1_ids = seed.at("source_ids");
        } else if (profile == "code") {
            auto extras           = std::span(ds::kCodeExtraIds).subspan(0);
            bool saw_extra_lookup = false;
            for (std::size_t layer = 0; layer < cal1_ids.size(); ++layer) {
                auto ids         = cal1_ids[layer].get<std::vector<std::int32_t>>();
                const auto added = static_cast<std::size_t>(ds::kCodeWidths[layer] - ds::kExperts);
                const auto layer_extras = extras.first(added);
                ids.insert(ids.end(), layer_extras.begin(), layer_extras.end());
                extras = extras.subspan(added);
                std::ranges::sort(ids);
                require(seed.at("source_ids")[layer] == ids, "wrong code source ID order");
                for (const auto id : layer_extras) {
                    const auto row =
                        static_cast<std::size_t>(std::ranges::lower_bound(ids, id) - ids.begin());
                    saw_extra_lookup = saw_extra_lookup ||
                                       seed.at("decode_lookups")[layer][row] != 0 ||
                                       restart.at("decode_lookups")[layer][row] != 0;
                }
            }
            require(saw_extra_lookup, "code snapshots recorded no extra expert lookups");
        } else {
            require(seed.at("source_ids") == decomp_ids,
                    "decomp snapshot differs from artifact keep");
        }
    }
}

// Numerical comparisons use fixed K5; the online picker can change the arithmetic route.
ninfer::EngineOptions dspark_options(const char* artifact, const char* engram,
                                     ninfer::PrefillMode mode = ninfer::PrefillMode::Full) {
    ninfer::EngineOptions options    = engine_options(artifact, engram, kLanes * kContext, mode);
    options.speculative.backend      = ninfer::SpeculativeBackend::DSpark;
    options.speculative.draft_tokens = 5;
    return options;
}

void logprobs(const char* artifact, const char* engram) {
    ninfer::GenerationResult reference;
    {
        const ninfer::EngineOptions options = engine_options(artifact, engram, kLanes * kContext);
        ninfer::Engine engine(options);
        reference = run(engine, logprob_prompt(), observed(kLogprobOutputs), "plain logprobs");
        require_greedy_records(reference, "plain decode logprobs");
    }
    const ninfer::EngineOptions options = dspark_options(artifact, engram);
    ninfer::Engine engine(options);
    dspark_logprobs(engine, reference, stable_arithmetic(options));
}

// The JSONL records of `path`, which must all parse.
std::vector<nlohmann::json> jsonl(const std::filesystem::path& path) {
    std::ifstream input(path);
    require(input.good(), "cannot read " + path.string());
    std::vector<nlohmann::json> rows;
    for (std::string line; std::getline(input, line);) {
        rows.push_back(nlohmann::json::parse(line));
    }
    return rows;
}

void require_replay_hazard_reuse(const std::filesystem::path& log) {
    const auto trace = jsonl(log);
    std::vector<std::uint64_t> requests;
    for (const auto& row : trace) {
        if (row.at("type") == "request") { requests.push_back(row.at("id").get<std::uint64_t>()); }
        if (row.at("type") == "drops") {
            require(row.at("count") == 0, "replay hazard trace dropped records");
        }
    }
    require(requests.size() == 11, "replay hazard trace lacks a cancellation or continuation");
    const auto rounds = [&](std::size_t index) {
        std::vector<const nlohmann::json*> result;
        for (const auto& row : trace) {
            if (row.at("type") == "round" && row.at("id") == requests.at(index)) {
                result.push_back(&row);
            }
        }
        require(!result.empty(), "replay hazard trace lacks decode for request " +
                                     std::to_string(requests.at(index)));
        return result;
    };
    const auto exposure = [](const nlohmann::json& row) {
        return row.at("draft_hop0_exposure").get<double>();
    };
    const auto final_exposure = [&](std::size_t index) {
        const auto& last = *rounds(index).back();
        require(last.at("full_walk") == true, "replay seed did not settle its final walk");
        // In a causal chain hop zero has ratio one and is reached by every nonempty draft.
        // Even K0 discounts the previous evidence (EWMA span 32).
        const double settled = exposure(last) * (31.0 / 33.0) + (last.at("extent") != 0 ? 1 : 0);
        require(settled > 0, "replay seed has no hop evidence to inherit");
        return settled;
    };
    const auto require_quarter = [&](std::size_t seed, std::size_t continued) {
        require(std::abs(exposure(*rounds(continued).front()) - 0.25 * final_exposure(seed)) < 1e-5,
                "exact-frontier append did not inherit one quarter of the seed's evidence");
    };
    require_quarter(0, 1); // The first turn and its exact-frontier continuation.
    require_quarter(2, 4); // Rebuilt turn, cancelled prefill, then its exact-frontier continuation.
    (void)final_exposure(5); // The long reply being regenerated must have evidence to clear.
    for (const auto retry : {6U, 8U, 10U}) {
        require(exposure(*rounds(retry).front()) == 0,
                "checkpoint regeneration inherited live-frontier evidence");
    }
}

void cancel_revert(const char* artifact, const char* engram, bool dspark,
                   ninfer::PrefillMode prefill_mode,
                   std::optional<std::uint32_t> prefill_step = std::nullopt) {
    auto options            = engine_options(artifact, engram, kCancelContext, prefill_mode);
    options.max_concurrency = 1;
    options.max_context     = kCancelContext;
    options.prefill_step    = prefill_step;
    if (dspark) {
        options.speculative.backend        = ninfer::SpeculativeBackend::DSpark;
        options.speculative.draft_tokens   = 5;
        options.speculative.adaptive_draft = true;
    }
    if (!dspark || prefill_mode != ninfer::PrefillMode::DecoderReplay) {
        exercise_cancel_revert(options);
        return;
    }
    const TemporaryDirectory directory(std::filesystem::temp_directory_path() /
                                       ("deepseek-replay-hazards-" + std::to_string(::getpid())));
    options.speculation_log_path = directory.path / "speculation.jsonl";
    exercise_cancel_revert(options);
    require_replay_hazard_reuse(options.speculation_log_path);
}

// Cancels a continuation while its first step waits for the decode rounds of a running reply: the
// retained lane must return to its frontier.
void cancel_waiting_prefill(const char* artifact, const char* engram, ninfer::PrefillMode mode) {
    auto options                 = engine_options(artifact, engram, 2 * kCancelContext, mode);
    options.max_concurrency      = 2;
    options.max_context          = kCancelContext;
    options.mixed_forward        = ninfer::EngineOptions{}.mixed_forward;
    options.mixed_forward_rounds = 100;
    options.prefill_step         = 4096;
    ninfer::Engine engine(options);
    const Tokens head          = prompt_tokens(kShortPrompt, 820);
    const Tokens reply         = run(engine, head, greedy(8), "first turn").generated_token_ids;
    const std::size_t frontier = head.size() + reply.size() - 1;
    const Tokens next_tail     = suffix_tokens(300, 821);
    const Tokens long_tail     = suffix_tokens(3 * 4096, 822);
    const Tokens next          = concat({&head, &reply, &next_tail});
    ninfer::RequestOptions disposable = greedy(kShortOutputs);
    disposable.execution.cache_write  = false;
    const auto reference              = run(engine, next, disposable, "reference fork");
    require_reused(reference, frontier, "reference fork");

    const auto decoded = [&] { return engine.runtime_stats().committed_decode_tokens; };
    const auto start   = decoded();
    auto running       = wait_for_progress(
        engine.submit(engine.prepare_tokens(prompt_tokens(500, 823), false), cold_greedy(600)),
        [&] { return decoded() > start; }, std::chrono::seconds(60), "running reply");
    const auto prefilled = engine.runtime_stats().computed_prefill_tokens;
    const auto submitted = decoded();
    // Fewer rounds than the first step waits for.
    const ninfer::CancellationView cancel([&] { return decoded() >= submitted + 10; });
    const auto cancelled =
        engine.generate(engine.prepare_tokens(concat({&head, &reply, &long_tail}), false),
                        greedy(16), nullptr, cancel);
    require(cancelled.finish_reason == ninfer::FinishReason::Cancelled &&
                cancelled.generated_token_ids.empty() &&
                engine.runtime_stats().computed_prefill_tokens - prefilled <= 4096,
            "a waiting prompt was not cancelled at its first step");
    require(running.get().generated_token_ids.size() == 600, "the running reply did not finish");
    const auto resumed = run(engine, next, greedy(kShortOutputs), "after the cancelled wait");
    require_reused(resumed, frontier, "after the cancelled wait");
    if (stable_arithmetic(options)) {
        require_equal(resumed.generated_token_ids, reference.generated_token_ids,
                      "after the cancelled wait");
    }
    std::cout << "cancelled wait: the lane returned to its frontier " << frontier << '\n';
}

void telemetry(const char* artifact, const char* engram, const std::filesystem::path& directory) {
    const std::filesystem::path log  = directory / "speculation.jsonl";
    const std::filesystem::path stem = directory / "routes.json";
    require(std::filesystem::is_directory(directory) && !std::filesystem::exists(log),
            "--telemetry needs an existing directory without a speculation log");
    std::uint64_t requests = 0;
    {
        ninfer::EngineOptions options      = dspark_options(artifact, engram);
        options.speculative.adaptive_draft = true;
        options.speculation_log_path       = log;
        options.expert_route_profile_path  = stem;
        ninfer::Engine engine(options);
        (void)run(engine, prompt_tokens(kShortPrompt, 960), greedy(64), "logged solo request");
        ++requests;
        // Without model stops, so the sampled request cannot end at EOS before its 64 tokens.
        ninfer::RequestOptions sampled      = p_less(64, 31);
        sampled.stop.include_model_defaults = false;
        std::vector<ninfer::GenerationHandle> handles;
        handles.push_back(engine.submit(
            engine.prepare_tokens(prompt_tokens(kShortPrompt, 961), false), std::move(sampled)));
        handles.push_back(engine.submit(
            engine.prepare_tokens(prompt_tokens(kShortPrompt, 962), false), observed(64)));
        handles.push_back(engine.submit(
            engine.prepare_tokens(prompt_tokens(kShortPrompt, 963), false), greedy(64)));
        for (ninfer::GenerationHandle& handle : handles) {
            require(handle.wait().generated_token_ids.size() == 64, "logged batch: output limit");
            ++requests;
        }
    }
    // The Engine is gone: the writer drained its queue and the Program wrote its final snapshot.
    const std::vector<nlohmann::json> rows = jsonl(log);
    require(!rows.empty() && rows.front() == nlohmann::json{{"type", "session"}, {"version", 1}},
            "the speculation log does not open with its session");
    std::uint64_t request_records = 0, round_records = 0, timing_records = 0, drafted = 0;
    std::size_t widest = 0;
    // One Engine opens one session, so every record after the first belongs to its batches.
    for (const nlohmann::json& row : std::span(rows).subspan(1)) {
        const std::string type = row.at("type");
        if (type == "request") {
            require(row.at("outcome") == 0 && row.at("output_tokens") == 64,
                    "a request record is not a completed 64-token request");
            ++request_records;
        } else if (type == "round") {
            const auto k = row.at("k").get<std::size_t>();
            require(row.at("id").get<std::uint64_t>() > 0 && k <= 5 && row.at("top1").size() == k &&
                        row.at("published").get<int>() <= row.at("extent").get<int>() + 1,
                    "a round record is malformed: " + row.dump());
            drafted += k;
            widest = std::max(widest, row.at("c").get<std::size_t>());
            ++round_records;
        } else if (type == "timing") {
            require(row.at("replay_ms").get<double>() > 0 && !row.contains("tail_misses") &&
                        row.at("valid") == true,
                    "a timing record is malformed: " + row.dump());
            ++timing_records;
        } else {
            require(type == "drops" && row.at("count") == 0, "unexpected record: " + row.dump());
        }
    }
    require(request_records == requests && round_records > timing_records && timing_records > 0 &&
                drafted > 0 && widest >= 2,
            "the speculation log lacks requests, rounds, timings or a batched round");
    // The newest snapshot of the start's directory (stem.<seconds>-<unique>).
    std::filesystem::path newest;
    std::size_t snapshots = 0;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        if (!entry.is_directory() ||
            !entry.path().filename().string().starts_with("routes.json.")) {
            continue;
        }
        for (const auto& file : std::filesystem::directory_iterator(entry.path())) {
            if (file.path().extension() != ".json") { continue; }
            ++snapshots;
            if (newest.empty() || file.path().filename() > newest.filename()) {
                newest = file.path();
            }
        }
    }
    require(snapshots >= 2, "the route profile lacks its startup and shutdown snapshots");
    std::ifstream input(newest);
    const nlohmann::json profile = nlohmann::json::parse(input);
    std::uint64_t lookups        = 0;
    const auto& matrix           = profile.at("decode_lookups");
    require(matrix.size() == 40, "the route profile is not [40][192]");
    for (const auto& layer : matrix) {
        require(layer.size() == 192, "the route profile is not [40][192]");
        for (const auto& count : layer) { lookups += count.get<std::uint64_t>(); }
    }
    require(profile.at("identity") == nlohmann::json{{"model_id", "deepseek-v4.1-flash"},
                                                     {"weights_id", "gsq-rco-coder"}} &&
                profile.at("rounds").get<std::uint64_t>() > 0 && lookups > 0 &&
                profile.at("codecs").at("iq").at("decode_lookups") == lookups &&
                !profile.contains("movement"),
            "the route profile's identity, rounds or counts are wrong");
    std::cout << "telemetry: " << round_records << " round, " << timing_records << " timing and "
              << request_records << " request records; " << snapshots
              << " route snapshots, the newest with " << lookups << " lookups over "
              << profile.at("rounds") << " rounds\n";
}

// A prompt of 16,384 + 50 tokens: its first step ends 128 tokens early so that the completing step
// holds the decoder tail; the request completes and reproduces its tokens.
void replay_super_chunk_tail(ninfer::Engine& engine, bool same_placement) {
    const Tokens prompt = prompt_tokens(16384 + 50, 950);
    const Tokens first  = generate(engine, prompt, kShortOutputs, "replay tail prompt");
    const Tokens second = generate(engine, prompt, kShortOutputs, "replay tail prompt again");
    if (same_placement) { require_equal(second, first, "replay tail prompt repeat"); }
    std::cout << "replay: a 16,434-token prompt completed\n";
}

void run_replay(const char* artifact, const char* engram) {
    const char* dspark_env = std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_REPLAY_DSPARK");
    const bool drafts      = dspark_env == nullptr || std::string_view(dspark_env) != "0";
    constexpr auto mode    = ninfer::PrefillMode::DecoderReplay;
    {
        const auto options = drafts ? dspark_options(artifact, engram, mode)
                                    : engine_options(artifact, engram, kLanes * kContext, mode);
        ninfer::Engine engine(options);
        if (drafts) { dspark(engine); }
        concurrency(engine, stable_arithmetic(options));
        cancellation(engine, stable_arithmetic(options));
        replay_super_chunk_tail(engine, stable_arithmetic(options));
        // Pair tier tests compare matched snapshots rather than different prefill shapes.
        const bool compare_cold = options.expert_helper_pcis.empty();
        turn_checkpoint(engine, compare_cold);
        dropped_reply(engine, compare_cold);
        retention(engine, compare_cold);
        chat(engine);
        score(engine);
        constrained(engine);
    }
    cancel_revert(artifact, engram, drafts, mode);
    {
        auto options                  = tier_options(artifact, engram, {}, mode);
        options.kv_ram_system_prompts = 2;
        ninfer::Engine engine(options);
        system_prompts(engine, stable_arithmetic(options));
    }
}

} // namespace

int main(int argc, char** argv) {
    const char* artifact = std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS");
    const char* engram   = std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM");
    if (artifact == nullptr || engram == nullptr) {
        std::cout << "skip: NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS and "
                     "NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM are required\n";
        return 77;
    }
    const std::string_view mode = argc >= 2 ? std::string_view(argv[1]) : std::string_view();
    const bool replay_suite     = argc == 4 && std::string_view(argv[2]) == "--prefill-mode" &&
                                  std::string_view(argv[3]) == "replay";
    const bool tiers            = (argc == 2 || replay_suite) && mode == "--kv-tiers";
    const bool prefill_mode     = (argc == 2 || replay_suite) && mode == "--prefill";
    const bool cal1_foreign     = (argc == 2 || replay_suite) && mode == "--decomp-cal1-tier";
    const bool profile_tiers =
        cal1_foreign || ((argc == 2 || replay_suite) && mode == "--expert-profiles");
    const bool logprob_mode   = argc == 2 && mode == "--dspark-logprobs";
    const bool telemetry_mode = argc == 3 && mode == "--telemetry";
    const bool replay_mode =
        argc == 3 && mode == "--prefill-mode" && std::string_view(argv[2]) == "replay";
    if (argc > 1 && !tiers && !prefill_mode && !logprob_mode && !telemetry_mode && !replay_mode &&
        !profile_tiers) {
        std::cerr << "usage: " << argv[0]
                  << " [(--kv-tiers | --prefill | --expert-profiles | --decomp-cal1-tier)"
                     " [--prefill-mode replay] | "
                     "--dspark-logprobs |"
                     " --telemetry DIR | --prefill-mode replay]\n";
        return 2;
    }
    try {
        if (profile_tiers) {
            expert_profile_tiers(artifact, engram,
                                 replay_suite ? ninfer::PrefillMode::DecoderReplay
                                              : ninfer::PrefillMode::Full,
                                 cal1_foreign ? ForeignNamespaces::Cal1 : ForeignNamespaces::All);
            std::cout << "PASS\n";
            return 0;
        }
        if (tiers || logprob_mode || telemetry_mode || replay_mode) {
            if (tiers && replay_suite) { replay_tiers(artifact, engram); }
            if (tiers && !replay_suite) { kv_tiers(artifact, engram); }
            if (logprob_mode) { logprobs(artifact, engram); }
            if (telemetry_mode) { telemetry(artifact, engram, argv[2]); }
            if (replay_mode) { run_replay(artifact, engram); }
            std::cout << "PASS\n";
            return 0;
        }
        if (prefill_mode) {
            const auto prefill =
                replay_suite ? ninfer::PrefillMode::DecoderReplay : ninfer::PrefillMode::Full;
            const Tokens whole = prefill_interruption(artifact, engram, prefill, kPrefillStep);
            const Tokens split = prefill_interruption(artifact, engram, prefill, 4096);
            if (stable_arithmetic(engine_options(artifact, engram, kContext, prefill))) {
                require_equal(split, whole, "4,096-token prefill steps against 16,384-token steps");
            }
            cancel_revert(artifact, engram, false, prefill);
            cancel_revert(artifact, engram, true, prefill);
            cancel_revert(artifact, engram, false, prefill, 4096);
            cancel_waiting_prefill(artifact, engram, prefill);
            std::cout << "PASS\n";
            return 0;
        }
        {
            const ninfer::EngineOptions options =
                engine_options(artifact, engram, kLanes * kContext);
            ninfer::Engine engine(options);
            concurrency(engine, stable_arithmetic(options));
            cancellation(engine, stable_arithmetic(options));
            // Before retention fills the lanes: the checkpoint must win over idle lanes too.
            turn_checkpoint(engine, stable_arithmetic(options));
            dropped_reply(engine, stable_arithmetic(options));
            retention(engine, stable_arithmetic(options));
            chat(engine);
            score(engine);
            constrained(engine);
        }
        capacity_waits(artifact, engram);
        {
            const ninfer::EngineOptions options = dspark_options(artifact, engram);
            ninfer::Engine engine(options);
            dspark(engine);
            concurrency(engine, stable_arithmetic(options));
            cancellation(engine, stable_arithmetic(options));
            // Before retention fills the lanes: the checkpoint must win over idle lanes too.
            turn_checkpoint(engine, stable_arithmetic(options));
            dropped_reply(engine, stable_arithmetic(options));
            retention(engine, stable_arithmetic(options));
            constrained(engine);
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
