// A Qwen4-family leaf (qwen3.8-flash-next or qwen4-35b-a3b, NINFER_QWEN4_LEAF_NS) through the
// public Engine on the real artifact and n-gram table. The build compiles this file once per leaf;
// NINFER_REAL_TEST_ENV names the leaf's environment prefix (`<prefix>_WEIGHTS`, `_NGRAM_TABLE`,
// `_HELPER_PCI`). Helper, mirror and F3 modes exist only for a leaf with the expert-helper trait.
//
//   --program-parity  raw greedy Engine output equals the target Program's own prefill and decode
//                     on the same prompt and capacity (a two-super-chunk prompt);
//   (default)         four concurrent requests preserve their first tokens and share decode
//                     rounds; capacity-limited requests wait and equal their solo runs; a short
//                     prompt interrupts a long prefill between super-chunks; cancellation releases
//                     lanes and leaves later requests unchanged.
//
// B1 requests with identical execution geometry are compared exactly. B1/B4 arithmetic profiles
// can differ in routing and reduction order. Their numerical comparison therefore uses identical
// per-position histories, not free-running answers: full next-token distributions on B1 teacher
// trajectories, and selected-token logprobs/top-1 on each public Engine request's published
// history. The latter also checks post-prefill request/state routing. With --with-helper, decode
// routes follow the mirror set that prior traffic left, so a repeated request is held to its
// solo run's exact first token and to that history replay instead (RepeatedRequests). With
// --with-helper --adaptive, residency moves between the two runs change the prefill split too, so
// only the history replay holds (RepeatCriterion::ReplayOnly, and the C=4 first tokens are
// reported rather than required).

#include "ninfer/engine.h"

#include "artifact/reader.h"
#include "core/device.h"
#include "core/expert_helper_pci.h"
#include "targets/qwen4/impl/runtime/program.h"
#ifdef NINFER_QWEN4_EXPERT_HELPER
#    include "core/hip_device.h"
#    include "targets/qwen4/impl/runtime/expert_helper.h"
#endif
#include NINFER_QWEN4_LEAF_MODEL
#include "ninfer/ops/hyper_connection.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/moe_helper_contract.h"
#include "ninfer/ops/qsa.h"
#include <ninfer/targets/qwen3_6/prepared_prompt.h>
#include NINFER_QWEN4_LEAF_PACKAGE

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <tuple>
#include <utility>
#include <vector>

namespace {

namespace fn = ninfer::targets::NINFER_QWEN4_LEAF_NS;
using Tokens = std::vector<ninfer::TokenId>;

constexpr const char* kWeightsEnv    = NINFER_REAL_TEST_ENV "_WEIGHTS";
constexpr const char* kNgramTableEnv = NINFER_REAL_TEST_ENV "_NGRAM_TABLE";
constexpr const char* kHelperPciEnv  = NINFER_REAL_TEST_ENV "_HELPER_PCI";
using Clock                          = std::chrono::steady_clock;

struct Inputs {
    const char* artifact    = nullptr;
    const char* ngram_table = nullptr;
    ninfer::SpeculativeOptions speculative;
    std::optional<std::string> expert_helper_pci;
    // --with-helper --adaptive: every Engine and Program of the run uses adaptive residency.
    ninfer::ExpertResidency expert_residency = ninfer::ExpertResidency::Static;
};

// The residency `inputs` selects, on Program options (helper builds only).
void apply_residency(fn::ProgramOptions& options, const Inputs& inputs) {
#ifdef NINFER_QWEN4_EXPERT_HELPER
    if (inputs.expert_residency == ninfer::ExpertResidency::Adaptive) {
        // §17.6 test 10: parameters that move records within a suite's traffic.
        options.expert_residency                  = fn::ExpertResidencyMode::Adaptive;
        options.expert_movement.half_life_lookups = 1 << 20;
        options.expert_movement.guard_lookups     = 1 << 18;
        options.expert_movement.hysteresis        = 1.0;
        options.expert_movement.criticality_gate  = false;
    }
#else
    static_cast<void>(options);
    if (inputs.expert_residency != ninfer::ExpertResidency::Static) {
        throw std::invalid_argument("adaptive residency needs a helper build");
    }
#endif
}

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

// Runs `body` with file descriptor 2 redirected to a temporary file and returns what it wrote.
// stderr is unbuffered, so every fprintf in `body` reaches the file before the descriptor is
// restored.
template <typename Body>
std::string captured_stderr(Body&& body) {
    const std::unique_ptr<std::FILE, int (*)(std::FILE*)> file(std::tmpfile(), &std::fclose);
    require(file != nullptr, "cannot create a temporary file for stderr");
    std::fflush(stderr);
    const int saved = ::dup(STDERR_FILENO);
    require(saved >= 0 && ::dup2(::fileno(file.get()), STDERR_FILENO) >= 0,
            "cannot redirect stderr");
    try {
        std::forward<Body>(body)();
    } catch (...) {
        ::dup2(saved, STDERR_FILENO);
        ::close(saved);
        throw;
    }
    std::fflush(stderr);
    const bool restored = ::dup2(saved, STDERR_FILENO) >= 0;
    ::close(saved);
    require(restored, "cannot restore stderr");
    // Nothing went through the FILE's buffer, so the descriptor holds every byte written.
    const int fd = ::fileno(file.get());
    require(::lseek(fd, 0, SEEK_SET) == 0, "cannot rewind the captured stderr");
    std::string text;
    std::array<char, 4096> buffer{};
    for (;;) {
        const ssize_t got = ::read(fd, buffer.data(), buffer.size());
        require(got >= 0, "cannot read the captured stderr");
        if (got == 0) { return text; }
        text.append(buffer.data(), static_cast<std::size_t>(got));
    }
}

// Deterministic in-vocabulary tokens; the content only needs to differ between prompts.
Tokens prompt_tokens(std::uint32_t count, std::uint32_t seed) {
    Tokens tokens(count);
    std::uint32_t state = seed;
    for (auto& token : tokens) {
        state = state * 1664525U + 1013904223U;
        token = static_cast<ninfer::TokenId>(1000U + (state >> 8) % 60000U);
    }
    return tokens;
}

ninfer::RequestOptions greedy(std::uint32_t outputs) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = false;
    options.stop.include_model_defaults       = false;
    return options;
}

ninfer::EngineOptions engine_options(const Inputs& inputs, std::uint32_t lanes,
                                     std::uint32_t context, std::uint32_t kv_tokens) {
    ninfer::EngineOptions options;
    options.artifact_path    = inputs.artifact;
    options.ngram_table_path = inputs.ngram_table;
    options.speculative      = inputs.speculative;
    if (inputs.expert_helper_pci) { options.expert_helper_pci = {*inputs.expert_helper_pci}; }
    options.expert_residency.mode = inputs.expert_residency;
    if (inputs.expert_residency == ninfer::ExpertResidency::Adaptive) {
        // §17.6 test 10: parameters that move records within a suite's traffic.
        options.expert_residency.half_life_lookups = 1 << 20;
        options.expert_residency.hysteresis        = 1.0;
        options.expert_residency.criticality_gate  = false;
    }
    options.max_concurrency = lanes;
    options.max_context     = context;
    options.kv_capacity     = ninfer::KvCapacityPolicy::explicit_capacity(kv_tokens);
    return options;
}

ninfer::GenerationResult run(ninfer::Engine& engine, const Tokens& prompt, std::uint32_t outputs) {
    return engine.generate(engine.prepare_tokens(prompt, false), greedy(outputs));
}

void require_equal(const Tokens& actual, const Tokens& expected, const std::string& label) {
    if (actual == expected) { return; }
    const auto mismatch =
        std::mismatch(actual.begin(), actual.end(), expected.begin(), expected.end());
    throw std::runtime_error(label + ": " + std::to_string(actual.size()) + " tokens against " +
                             std::to_string(expected.size()) + ", first difference at " +
                             std::to_string(mismatch.first - actual.begin()));
}

// --program-parity --------------------------------------------------------------------------

constexpr std::uint32_t kParityContext = 20480;
constexpr std::uint32_t kParityPrompt  = 17000; // crosses a 16,384-token boundary
constexpr std::uint32_t kParityOutputs = 64;

// One lane's prefill of `prompt` and greedy decode to kParityOutputs tokens.
Tokens greedy_decode(fn::Program& program, const Tokens& prompt) {
    const std::optional<fn::Lane> lane = program.open_lane(
        static_cast<std::int64_t>(prompt.size()) + kParityOutputs - 1, fn::LaneSampling{});
    require(lane.has_value(), "Program refused the parity lane");
    const fn::Lane parity_lane = lane.value();
    Tokens out;
    std::span<const ninfer::TokenId> remaining(prompt);
    while (!remaining.empty()) {
        const fn::PrefillStep step = program.prefill_step(parity_lane, remaining);
        remaining                  = remaining.subspan(static_cast<std::size_t>(step.consumed));
        if (step.complete) { out.push_back(step.next_token); }
    }
    require(out.size() == 1, "Program prefill did not sample exactly one token");
    while (out.size() < kParityOutputs) {
        const std::array<fn::Lane, 1> lanes{parity_lane};
        const std::array<ninfer::TokenId, 1> tokens{out.back()};
        std::array<ninfer::TokenId, 1> next{};
        program.decode(lanes, tokens, next);
        out.push_back(next[0]);
    }
    program.close_lane(parity_lane);
    return out;
}

fn::ProgramOptions parity_program_options(const Inputs& inputs) {
    fn::ProgramOptions options;
    options.ngram_table        = inputs.ngram_table;
    options.context_tokens     = static_cast<std::int32_t>(kParityContext);
    options.lanes              = 1;
    options.kv_capacity_tokens = kParityContext;
    return options;
}

Tokens program_greedy(const Inputs& inputs, const Tokens& prompt) {
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(inputs.artifact);
    const fn::LoadedModel model(reader, device);
    fn::Program program(model, parity_program_options(inputs), device);
    return greedy_decode(program, prompt);
}

void program_parity(const Inputs& inputs) {
    const Tokens prompt   = prompt_tokens(kParityPrompt, 7);
    const Tokens expected = program_greedy(inputs, prompt);
    ninfer::Engine engine(engine_options(inputs, 1, kParityContext, kParityContext));
    auto request = greedy(kParityOutputs);
    // Native parity uses the same unconstrained sampling domain as the Program.
    request.output.raw = true;
    const auto result  = engine.generate(engine.prepare_tokens(prompt, false), request);
    require(result.finish_reason == ninfer::FinishReason::OutputLimit,
            "parity request did not reach its output limit");
    require_equal(result.generated_token_ids, expected, "Engine against Program greedy decode");
    std::cout << "program parity: " << expected.size() << " tokens equal after a " << prompt.size()
              << "-token prompt\n";
}

#ifdef NINFER_QWEN4_RESIDENT_EXPERTS
// --resident-tail ----------------------------------------------------------------------------

// A record budget below the routed records' bytes moves the coldest records by the placement prior
// to the host tail, which the experts read through mapped memory: the same bytes through another
// address, so the prefill and greedy decode must equal the all-resident Program's token for token.
void resident_tail_parity(const Inputs& inputs) {
    const Tokens prompt   = prompt_tokens(kParityPrompt, 7);
    const Tokens expected = program_greedy(inputs, prompt);
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(inputs.artifact);
    const fn::LoadedModel model(reader, device);
    fn::ProgramOptions options = parity_program_options(inputs);
    options.expert_cache_bytes = std::size_t{12} << 30;
    fn::Program program(model, options, device);
    const std::int32_t tail_records = program.experts().tail_records();
    require(tail_records > 0 && program.experts().resident_bytes() <= *options.expert_cache_bytes,
            "a 12 GiB record budget left no host tail");
    require_equal(greedy_decode(program, prompt), expected,
                  "host-tail Program against all-resident greedy decode");
    std::cout << "resident tail: " << tail_records << " records from host memory, "
              << expected.size() << " tokens equal after a " << prompt.size() << "-token prompt\n";
}

// --automatic-pool -----------------------------------------------------------------------------

// At the widest configuration (every lane, a 128K context and the largest DFlash2 graph set) the
// automatic pool cannot reach every lane's whole context. It must then size the pool from the
// planned Program bytes so that every routed record stays resident, keep the planned headroom
// free, and still hold one lane's whole context; a request then runs on it.
void automatic_pool(const Inputs& inputs) {
    constexpr std::uint32_t kLanes       = fn::kMaxLanes;
    constexpr std::uint32_t kContext     = 131072;
    Inputs speculative                   = inputs;
    speculative.speculative.backend      = ninfer::SpeculativeBackend::DFlash;
    speculative.speculative.draft_tokens = fn::kDflashMaxK;
    ninfer::EngineOptions options        = engine_options(speculative, kLanes, kContext, 1);
    options.kv_capacity                  = ninfer::KvCapacityPolicy::automatic();
    ninfer::Engine engine(options);
    const ninfer::MemorySummary memory = engine.memory_summary();
    require(memory.expert_tail_bytes == 0, "the automatic pool left " +
                                               std::to_string(memory.expert_tail_bytes) +
                                               " routed-record bytes in the host tail");
    require(memory.kv_capacity >= kContext && memory.kv_capacity < kLanes * kContext,
            "the automatic pool of " + std::to_string(memory.kv_capacity) +
                " tokens is not between one lane's and every lane's context");
    require(memory.available_after_startup_bytes >= memory.kv_capacity_headroom_bytes,
            "startup left less than the automatic headroom free");
    const auto result = run(engine, prompt_tokens(kParityPrompt, 7), 16);
    require(result.generated_token_ids.size() == 16, "a request did not run on the automatic pool");
    std::cout << "automatic pool: " << memory.kv_capacity << " tokens for " << kLanes
              << " lanes of " << kContext << ", every record resident, "
              << memory.available_after_startup_bytes / (1U << 20U) << " MiB free after startup\n";
}
#else
// The slot cache's F3 flex slots, which resident experts do not have.
// --flex-refill ------------------------------------------------------------------------------

void flex_refill_parity(const Inputs& inputs) {
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(inputs.artifact);
    const fn::LoadedModel model(reader, device);
    const Tokens prompt = prompt_tokens(128, 791);
    fn::ProgramOptions options;
    options.ngram_table        = inputs.ngram_table;
    options.context_tokens     = 32768;
    options.kv_capacity_tokens = (40 + 2 * 244) * 64;
    options.lanes              = 2;
    options.expert_helper_pci  = inputs.expert_helper_pci;
    apply_residency(options, inputs);
    // With a helper, leave a real admitted tail even at this small KV capacity. After reclaim only
    // one extent returns, so the fixture still produces tail misses with weighted mirrors.
    if (options.expert_helper_pci) { options.expert_cache_bytes = std::size_t{5} << 30; }
    // Both runs share one Program and so one placement: a helper sizes its bank from the R9700's
    // free memory, which falls from one helper Program to the next in a process. Each run
    // reclaims every extent before its prefill, so its flex slots start empty. The refill run goes
    // first, so that no earlier decode round's demand misses gate its initial fill.
    fn::Program program(model, options, device);
    const auto execute = [&](bool refill) {
        const auto lane   = program.open_lane(33 * 64, fn::LaneSampling{}).value();
        const auto filler = program.open_lane((40 + 2 * 244 - 33) * 64, fn::LaneSampling{}).value();
        require(program.kv_free_tokens() == 0, "refill parity did not fill the QSA pool");
        const auto first = program.prefill_step(lane, prompt);
        require(first.complete, "refill parity prefill did not settle");
        program.close_lane(filler);
        require(program.extents().lent_extents() == 1,
                "refill parity did not lend the highest extent with one spare");
        const auto count_flex = [&](auto predicate) {
            const auto pool  = program.experts().cache().pools[1];
            const auto total = static_cast<std::size_t>(pool.owner.ne[0]);
            const auto fixed = total - static_cast<std::size_t>(program.experts().flex_slots());
            std::vector<std::int32_t> owners(total);
            CUDA_CHECK(cudaMemcpy(owners.data(), pool.owner.data,
                                  owners.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
            return std::count_if(owners.begin() + static_cast<std::ptrdiff_t>(fixed), owners.end(),
                                 predicate);
        };
        const auto populated_flex = [&] {
            return count_flex([](std::int32_t owner) { return owner >= 0; });
        };
        const auto empty_flex = [&] {
            return count_flex(
                [](std::int32_t owner) { return owner == ninfer::ops::kMoeCacheEmptySlot; });
        };
        require(populated_flex() == 0, "returned flex extent did not start empty");
        if (refill) {
            // Fill before the first decode, when there is no preceding demand-miss round.
            while (program.service_expert_refill(true)) { device.synchronize_all(); }
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            require(populated_flex() > 0, "refill parity never populated a returned flex slot");
        }
        Tokens generated{first.next_token};
        std::vector<std::uint16_t> distributions;
        bool miss_gate_exercised = false;
        for (int step = 0; step < 32; ++step) {
            if (refill) { (void)program.service_expert_refill(true); }
            const std::array lanes{lane};
            const std::array tokens{generated.back()};
            std::array<ninfer::TokenId, 1> next{};
            program.decode(lanes, tokens, next);
            if (refill && !miss_gate_exercised &&
                program.forward().last_round_had_demand_misses()) {
                // Leave an actual empty CacheHeld extent with refill requested. The preceding
                // round's miss counters must suppress issuance, not just find no empty slot.
                const auto churn =
                    program.open_lane(program.kv_free_tokens(), fn::LaneSampling{}).value();
                program.close_lane(churn);
                // Reclaim can leave an abandoned helper readback draining. Settle it without
                // consuming Forward's latest round or allowing residency to start a selection.
                const auto deadline = Clock::now() + std::chrono::seconds(30);
                while (program.experts().service_refill(device.stream, device.copy_stream, false) !=
                       fn::ExpertResidency::RefillService::Idle) {
                    require(Clock::now() < deadline, "pending refill readback did not drain");
                    device.synchronize_all();
                }
                device.synchronize_all();
                const auto empty = empty_flex();
                require(empty == program.extents().slots_per_extent() && populated_flex() == 0,
                        "miss-gate fixture did not return an empty extent");
                static_cast<void>(program.service_expert_refill(true));
                device.synchronize_all();
                require(empty_flex() == empty, "a demand-miss round reserved a background slot");
                // No decode ran since that gate consumed the misses. A fresh selection at this
                // idle boundary must reserve one slot, without publishing it yet.
                static_cast<void>(program.service_expert_refill(true));
                device.synchronize_all();
                require(empty_flex() == empty - 1 && populated_flex() == 0,
                        "an idle boundary after a demand-miss round did not reserve a slot");
                miss_gate_exercised = true;
            }
            generated.push_back(next[0]);
            if (!options.expert_helper_pci) {
                const auto tensor = program.state().tail_logits(lane);
                const auto offset = distributions.size();
                distributions.resize(offset + fn::kTokenDomain);
                CUDA_CHECK(cudaMemcpy(distributions.data() + offset, tensor.data,
                                      std::size_t{fn::kTokenDomain} * sizeof(std::uint16_t),
                                      cudaMemcpyDeviceToHost));
            }
        }
        if (refill) {
            require(miss_gate_exercised, "refill parity did not exercise demand-miss gating");
            while (program.service_expert_refill(true)) { device.synchronize_all(); }
        }
        program.close_lane(lane);
        return std::pair{generated, distributions};
    };
    const auto refilled = execute(true);
    if (options.expert_helper_pci) {
        // Refill can change the mirror split even with a single extent. The miss-gate checks
        // above are exact; comparing logits across different splits would not be.
        std::cout << "helper flex refill: extent return and demand-miss gate checked\n";
        return;
    }
    const auto control = execute(false);
    require_equal(refilled.first, control.first, "background flex refill greedy output");
    require(refilled.second == control.second,
            "background flex refill changed represented BF16 decode logits");
    std::cout << "flex refill: 32 decode distributions and 33 tokens exactly equal\n";
}
#endif

// --reuse-parity -----------------------------------------------------------------------------

std::vector<std::uint16_t> logits(fn::Program& program, fn::Lane lane) {
    const auto tensor = program.state().tail_logits(lane);
    std::vector<std::uint16_t> values(static_cast<std::size_t>(fn::kTokenDomain));
    CUDA_CHECK(cudaMemcpy(values.data(), tensor.data, values.size() * sizeof(std::uint16_t),
                          cudaMemcpyDeviceToHost));
    return values;
}

float bf16(std::uint16_t value) {
    const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
    float out                = 0.0F;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

struct DistributionDifference {
    bool top1_equal = false;
    double kl       = 0.0;
    // Expected minus actual log-sum-exp, for selected-token logprob comparisons.
    double log_normalizer_delta = 0.0;
};

struct LogitSummary {
    std::size_t top1;
    double log_normalizer;
};

LogitSummary summarize_logits(std::span<const std::uint16_t> values) {
    const auto less = [](std::uint16_t a, std::uint16_t b) { return bf16(a) < bf16(b); };
    const auto top = static_cast<std::size_t>(std::max_element(values.begin(), values.end(), less) -
                                              values.begin());
    const double maximum = bf16(values[top]);
    double sum           = 0.0;
    for (const auto value : values) { sum += std::exp(bf16(value) - maximum); }
    return {.top1 = top, .log_normalizer = maximum + std::log(sum)};
}

DistributionDifference distribution_difference(std::span<const std::uint16_t> actual,
                                               std::span<const std::uint16_t> expected) {
    const auto actual_summary   = summarize_logits(actual);
    const auto expected_summary = summarize_logits(expected);
    const double log_a          = actual_summary.log_normalizer;
    const double log_e          = expected_summary.log_normalizer;
    double kl                   = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double e = bf16(expected[i]) - log_e;
        kl += std::exp(e) * (e - (bf16(actual[i]) - log_a));
    }
    return {.top1_equal           = actual_summary.top1 == expected_summary.top1,
            .kl                   = kl,
            .log_normalizer_delta = log_e - log_a};
}

struct VerifyRouteErrors {
    std::size_t mismatches = 0;
    std::vector<double> kl;

    void add(const DistributionDifference& difference) {
        require(std::isfinite(difference.kl), "nonfinite route KL");
        mismatches += difference.top1_equal ? 0U : 1U;
        kl.push_back(std::max(0.0, difference.kl));
    }

    [[nodiscard]] double quantile(double fraction) const {
        auto sorted = kl;
        std::sort(sorted.begin(), sorted.end());
        const auto index =
            static_cast<std::size_t>(fraction * static_cast<double>(sorted.size() - 1));
        return sorted[index];
    }
};

void verify_parity(const Inputs& inputs) {
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(inputs.artifact);
    const fn::LoadedModel model(reader, device);
    fn::ProgramOptions options;
    options.ngram_table              = inputs.ngram_table;
    options.context_tokens           = 8192;
    options.lanes                    = 11;
    options.kv_capacity_tokens       = 11 * 8192;
    options.forward.max_verify_width = fn::kDflashWidth;
    // Exact continuation parity requires ordinary prefill to match packed verify's A16 precision.
    options.forward.prefill_activation = ninfer::ops::MoeActivationProfile::A16;
    fn::Program program(model, options, device);
    // Chains of every width 2..kDflashWidth start at offsets spaced by the widest chain.
    constexpr std::int32_t steps  = 256;
    constexpr std::int32_t widest = fn::kDflashWidth;
    constexpr auto arms           = static_cast<std::size_t>(widest - 1);
    static_assert(steps % widest == 0);
    std::array<VerifyRouteErrors, arms> verify_errors;
    std::array<VerifyRouteErrors, arms> floor_errors;
    std::array<VerifyRouteErrors, arms> prefill_errors;
    ninfer::DeviceBuffer prefill_hidden(std::size_t{widest} * fn::kHidden * sizeof(std::uint16_t));
    ninfer::DeviceBuffer prefill_logits(std::size_t{widest} * fn::kVocabRows *
                                        sizeof(std::uint16_t));
    ninfer::WorkspaceArena prefill_work(
        ninfer::ops::hyper_connection_read_workspace_bytes(fn::kHyperConnection, widest));
    for (const std::uint32_t seed : {73U, 901U}) {
        const Tokens prompt = prompt_tokens(seed == 73U ? 1024U : 4097U, seed);
        const auto open     = [&] {
            const auto lane = program.open_lane(static_cast<std::int64_t>(prompt.size()) + steps,
                                                fn::LaneSampling{});
            require(lane.has_value(), "verify parity lane was refused");
            std::span<const ninfer::TokenId> remaining(prompt);
            std::int32_t first = -1;
            while (!remaining.empty()) {
                const auto step = program.prefill_step(*lane, remaining);
                remaining       = remaining.subspan(static_cast<std::size_t>(step.consumed));
                if (step.complete) { first = step.next_token; }
            }
            require(first >= 0, "verify parity prefill did not sample");
            return std::pair{*lane, first};
        };
        const auto [reference_lane, first] = open();
        Tokens chain{first};
        std::vector<std::vector<std::uint16_t>> reference;
        reference.reserve(steps);
        for (std::int32_t step = 0; step < steps; ++step) {
            const std::array lanes{reference_lane};
            const std::array tokens{chain.back()};
            std::array<std::int32_t, 1> next{};
            program.decode(lanes, tokens, next);
            chain.push_back(next[0]);
            reference.push_back(logits(program, reference_lane));
        }
        program.close_lane(reference_lane);
        const auto [lane, repeated_first] = open();
        require(repeated_first == first, "verify parity cold prefill was not reproducible");
        std::array<fn::Lane, widest> floor_lanes{};
        for (auto& floor_lane : floor_lanes) {
            floor_lane = program.open_lane(8192, fn::LaneSampling{}).value();
        }
        const auto prefill_lane = program.open_lane(8192, fn::LaneSampling{}).value();
        Tokens prefix           = prompt;
        ninfer::PinnedHostBuffer before(program.state().continuation_bytes());
        ninfer::PinnedHostBuffer after(program.state().continuation_bytes());
        ninfer::PinnedHostBuffer committed(program.state().continuation_bytes());
        for (std::int32_t offset = 0; offset < steps; offset += widest) {
            const auto frontier = program.state().committed(lane);
            if (offset == 0) {
                program.state().pack_continuation(lane, before.data(), device.stream);
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
            }
            if (offset == 0) {
                const std::array lanes{lane};
                const std::array<std::int32_t, 1> valid{1};
                const auto input = std::span<const std::int32_t>(chain).first(1);
                static_cast<void>(
                    program.forward().verify(lanes, input, 1, valid, fn::RoundSchedule::Policy));
                program.forward().commit_verify(valid);
                program.state().pack_continuation(lane, after.data(), device.stream);
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
                program.reuse_lane(lane, static_cast<std::int64_t>(prompt.size()) + steps, prefix,
                                   fn::LaneSampling{}, before.data());
                static_cast<void>(program.finish_prompt(lane));
                std::array<std::int32_t, 1> next{};
                program.decode(lanes, input, next);
                program.state().pack_continuation(lane, committed.data(), device.stream);
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
                require(std::memcmp(after.data(), committed.data(), after.size()) == 0,
                        "deferred root state differs from ordinary width-one decode");
                program.reuse_lane(lane, static_cast<std::int64_t>(prompt.size()) + steps, prefix,
                                   fn::LaneSampling{}, before.data());
                static_cast<void>(program.finish_prompt(lane));
            }
            for (std::int32_t width = 2; width <= widest; ++width) {
                const std::array lanes{lane};
                const std::array valid{width};
                const auto input = std::span<const std::int32_t>(chain).subspan(
                    static_cast<std::size_t>(offset), static_cast<std::size_t>(width));
                const auto actual =
                    program.forward().verify(lanes, input, width, valid, fn::RoundSchedule::Policy);
                std::vector<std::uint16_t> values(static_cast<std::size_t>(fn::kVocabRows) *
                                                  static_cast<std::size_t>(width));
                CUDA_CHECK(cudaMemcpy(values.data(), actual.data, values.size() * sizeof(values[0]),
                                      cudaMemcpyDeviceToHost));
                require(program.state().committed(lane) == frontier,
                        "verification advanced the logical frontier");
                if (offset == 0) {
                    program.state().pack_continuation(lane, after.data(), device.stream);
                    CUDA_CHECK(cudaStreamSynchronize(device.stream));
                    require(std::memcmp(before.data(), after.data(), before.size()) == 0,
                            "verification changed canonical GDN, PLE or tail logits");
                }
                const std::array<std::int32_t, 1> zero_commit{0};
                program.forward().commit_verify(zero_commit);
                require(program.state().committed(lane) == frontier,
                        "rejecting verification advanced the frontier");
                if (offset == 0) {
                    program.state().pack_continuation(lane, after.data(), device.stream);
                    CUDA_CHECK(cudaStreamSynchronize(device.stream));
                    require(std::memcmp(before.data(), after.data(), before.size()) == 0,
                            "zero commit changed canonical continuation");
                }
                const auto arm = static_cast<std::size_t>(width - 2);
                for (std::int32_t column = 0; column < width; ++column) {
                    const auto distribution = std::span<const std::uint16_t>(values).subspan(
                        static_cast<std::size_t>(column) * fn::kVocabRows, fn::kTokenDomain);
                    const auto difference = distribution_difference(
                        distribution, reference[static_cast<std::size_t>(offset) +
                                                static_cast<std::size_t>(column)]);
                    verify_errors[arm].add(difference);
                }
                program.state().copy_prefix(prefill_lane, lane, frontier, device.stream);
                program.reuse_lane(prefill_lane, 8192, prefix, fn::LaneSampling{});
                fn::ForwardObserver observer;
                observer.after_layer = [&](std::int32_t layer, const ninfer::Tensor& residual,
                                           std::int32_t) {
                    if (layer != fn::kLayers - 1) { return; }
                    // The ordinary prefill path supplies its final residual. Evaluate every
                    // column's public head formula; no verification buffers or records are read.
                    ninfer::Tensor hidden(prefill_hidden.p, ninfer::DType::BF16,
                                          {fn::kHidden, width});
                    ninfer::Tensor output(prefill_logits.p, ninfer::DType::BF16,
                                          {fn::kVocabRows, width});
                    ninfer::Tensor no_write;
                    ninfer::ops::hyper_connection_read(residual, model.view().final_connection,
                                                       hidden, no_write, prefill_work,
                                                       device.stream);
                    ninfer::ops::linear(hidden, model.view().head, output, device.stream);
                };
                program.forward().prefill(prefill_lane, input, {}, &observer);
                CUDA_CHECK(cudaMemcpy(values.data(), prefill_logits.p,
                                      values.size() * sizeof(values[0]), cudaMemcpyDeviceToHost));
                for (std::int32_t column = 0; column < width; ++column) {
                    const auto distribution = std::span<const std::uint16_t>(values).subspan(
                        static_cast<std::size_t>(column) * fn::kVocabRows, fn::kTokenDomain);
                    prefill_errors[arm].add(distribution_difference(
                        distribution, reference[static_cast<std::size_t>(offset) +
                                                static_cast<std::size_t>(column)]));
                }
                if (offset == 0) {
                    // The reference tail is the final column of its same-width head, rather
                    // than the ordinary Last-only prefill head's separate width-one profile.
                    const auto tail          = program.state().tail_logits(prefill_lane);
                    const auto* final_column = static_cast<const std::byte*>(prefill_logits.p) +
                                               static_cast<std::size_t>(width - 1) * tail.bytes();
                    CUDA_CHECK(cudaMemcpyAsync(tail.data, final_column, tail.bytes(),
                                               cudaMemcpyDeviceToDevice, device.stream));
                    program.state().pack_continuation(prefill_lane, committed.data(),
                                                      device.stream);
                    CUDA_CHECK(cudaStreamSynchronize(device.stream));
                    const auto require_stale_rejected = [&] {
                        bool rejected = false;
                        try {
                            program.forward().commit_verify(valid);
                        } catch (const std::logic_error&) { rejected = true; }
                        require(rejected, "a shared-logit writer left a stale verify frame live");
                    };
                    static_cast<void>(program.forward().verify(lanes, input, width, valid,
                                                               fn::RoundSchedule::Policy));
                    static_cast<void>(program.finish_prompt(prefill_lane));
                    require_stale_rejected();
                    static_cast<void>(program.forward().verify(lanes, input, width, valid,
                                                               fn::RoundSchedule::Policy));
                    static_cast<void>(program.forward().score(prefill_lane, input.first(2)));
                    require_stale_rejected();
                    static_cast<void>(program.forward().verify(lanes, input, width, valid,
                                                               fn::RoundSchedule::Policy));
                    program.forward().commit_verify(valid);
                    require(program.state().committed(lane) == frontier + width,
                            "accepted verification has an incorrect frontier");
                    program.state().pack_continuation(lane, after.data(), device.stream);
                    CUDA_CHECK(cudaStreamSynchronize(device.stream));
                    require(std::memcmp(committed.data(), after.data(), committed.size()) == 0,
                            "accepted state differs from ordinary same-width prefill");
                    program.reuse_lane(lane, static_cast<std::int64_t>(prompt.size()) + steps,
                                       prefix, fn::LaneSampling{}, before.data());
                    const auto restored = program.finish_prompt(lane);
                    require(restored.next_token == chain[static_cast<std::size_t>(offset)],
                            "accepted-state test did not restore its source");
                    const auto restore_source = [&] {
                        program.reuse_lane(lane, static_cast<std::int64_t>(prompt.size()) + steps,
                                           prefix, fn::LaneSampling{}, before.data());
                        static_cast<void>(program.finish_prompt(lane));
                    };
                    for (std::int32_t count = 1; count < width; ++count) {
                        const std::array prefix_count{count};
                        static_cast<void>(program.forward().verify(lanes, input, width, valid,
                                                                   fn::RoundSchedule::Policy));
                        program.forward().commit_verify(prefix_count);
                        program.state().pack_continuation(lane, after.data(), device.stream);
                        CUDA_CHECK(cudaStreamSynchronize(device.stream));
                        restore_source();
                        // A non-speculative teacher-forced same-width route has only this
                        // prefix available and commits all of it. Invalid future columns must
                        // not affect the accepted canonical image.
                        static_cast<void>(program.forward().verify(
                            lanes, input, width, prefix_count, fn::RoundSchedule::Policy));
                        program.forward().commit_verify(prefix_count);
                        program.state().pack_continuation(lane, committed.data(), device.stream);
                        CUDA_CHECK(cudaStreamSynchronize(device.stream));
                        require(std::memcmp(after.data(), committed.data(), after.size()) == 0,
                                "partial commit depends on rejected future columns");
                        restore_source();
                    }
                }
            }
            // Each B=W floor row starts from an independently committed width-one checkpoint at
            // its own logical position. A walker lane, restarted from this offset for every
            // width, commits the columns ordinarily; no verification records become floor inputs.
            const auto walker = prefill_lane;
            for (std::int32_t width = 2; width <= widest; ++width) {
                program.state().copy_prefix(walker, lane, frontier, device.stream);
                program.reuse_lane(walker, 8192, prefix, fn::LaneSampling{});
                static_cast<void>(program.finish_prompt(walker));
                Tokens walked = prefix;
                for (std::int32_t column = 0; column < width; ++column) {
                    const auto index =
                        static_cast<std::size_t>(offset) + static_cast<std::size_t>(column);
                    const auto destination = floor_lanes[static_cast<std::size_t>(column)];
                    program.state().copy_prefix(destination, walker, program.committed(walker),
                                                device.stream);
                    program.reuse_lane(destination, 8192, walked, fn::LaneSampling{});
                    const auto restored = program.finish_prompt(destination);
                    require(restored.next_token == chain[index],
                            "copied floor checkpoint changed its tail sampling");
                    if (column + 1 == width) { break; }
                    const std::array walker_lanes{walker};
                    const std::array tokens{chain[index]};
                    std::array<std::int32_t, 1> next{};
                    program.decode(walker_lanes, tokens, next);
                    walked.push_back(chain[index]);
                }
                const auto count  = static_cast<std::size_t>(width);
                const auto lanes  = std::span<const fn::Lane>(floor_lanes).first(count);
                const auto tokens = std::span<const std::int32_t>(chain).subspan(
                    static_cast<std::size_t>(offset), count);
                std::array<std::int32_t, widest> next{};
                program.decode(lanes, tokens, std::span<std::int32_t>(next).first(count));
                const auto arm = static_cast<std::size_t>(width - 2);
                for (std::size_t column = 0; column < count; ++column) {
                    floor_errors[arm].add(distribution_difference(
                        logits(program, lanes[column]),
                        reference[static_cast<std::size_t>(offset) + column]));
                }
            }
            for (std::int32_t column = 0; column < widest; ++column) {
                const auto index =
                    static_cast<std::size_t>(offset) + static_cast<std::size_t>(column);
                const std::array lanes{lane};
                const std::array tokens{chain[index]};
                std::array<std::int32_t, 1> next{};
                program.decode(lanes, tokens, next);
                require(next[0] == chain[index + 1],
                        "ordinary decode changed after provisional chain verification");
                prefix.push_back(chain[index]);
            }
        }
        for (const auto floor_lane : floor_lanes) { program.close_lane(floor_lane); }
        program.close_lane(prefill_lane);
        program.close_lane(lane);
    }
    bool qualified = true;
    for (std::size_t arm = 0; arm < verify_errors.size(); ++arm) {
        const auto& candidate = verify_errors[arm];
        const auto& floor     = floor_errors[arm];
        const auto& prefill   = prefill_errors[arm];
        require(candidate.kl.size() == floor.kl.size() && floor.kl.size() == prefill.kl.size(),
                "floor columns differ from verify columns");
        const auto count = candidate.kl.size();
        // This fixed-panel comparison is empirical, not a confidence claim about correlated
        // generated tokens. Central, high-tail and maximum KL must all fit the measured floor.
        const bool top1_pass =
            candidate.mismatches <= std::max(floor.mismatches, prefill.mismatches);
        bool kl_pass = true;
        for (const double quantile : {0.5, 0.95, 0.99, 1.0}) {
            kl_pass = kl_pass &&
                      candidate.quantile(quantile) <=
                          std::max(floor.quantile(quantile), prefill.quantile(quantile)) + 1e-12;
        }
        qualified = qualified && top1_pass && kl_pass;
        std::cout << "verify width=" << arm + 2 << " top1=" << count - candidate.mismatches << '/'
                  << count << " floor_top1=" << count - floor.mismatches << '/' << count
                  << " KL_p50/p95/p99/max=" << candidate.quantile(0.5) << '/'
                  << candidate.quantile(0.95) << '/' << candidate.quantile(0.99) << '/'
                  << candidate.quantile(1.0) << " floor_KL_p50/p95/p99/max=" << floor.quantile(0.5)
                  << '/' << floor.quantile(0.95) << '/' << floor.quantile(0.99) << '/'
                  << floor.quantile(1.0) << " prefill_top1=" << count - prefill.mismatches << '/'
                  << count << " prefill_KL_p50/p95/p99/max=" << prefill.quantile(0.5) << '/'
                  << prefill.quantile(0.95) << '/' << prefill.quantile(0.99) << '/'
                  << prefill.quantile(1.0) << " top1_pass=" << top1_pass << " KL_pass=" << kl_pass
                  << '\n';
    }
    require(qualified, "packed verification exceeds the measured same-column numerical floor");
}

#include "dflash_program_cases.h"

void reuse_parity(const Inputs& inputs) {
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(inputs.artifact);
    const fn::LoadedModel model(reader, device);
    fn::ProgramOptions options;
    options.ngram_table    = inputs.ngram_table;
    options.context_tokens = 18000;
    fn::Program program(model, options, device);
    ninfer::PinnedHostBuffer checkpoint(program.state().continuation_bytes());
    ninfer::PinnedHostBuffer verify(program.state().continuation_bytes());
    std::size_t matching_top1 = 0;
    std::vector<double> floor_kl;
    for (const std::uint32_t seed : {73U, 901U}) {
        const Tokens tokens = prompt_tokens(17500, seed);
        for (const std::uint32_t split : {63U, 64U, 65U, 4097U, 16385U}) {
            const auto end  = split + 71U;
            const auto lane = program.open_lane(end + 8U, fn::LaneSampling{}).value();
            auto remaining  = std::span(tokens).first(end);
            while (!remaining.empty()) {
                const auto step = program.prefill_step(lane, remaining);
                remaining       = remaining.subspan(static_cast<std::size_t>(step.consumed));
            }
            std::vector<std::vector<std::uint16_t>> cold{logits(program, lane)};
            const std::array<fn::Lane, 1> lanes{lane};
            for (std::uint32_t i = 0; i < 4; ++i) {
                const std::array<ninfer::TokenId, 1> input{tokens[end + i]};
                std::array<ninfer::TokenId, 1> next{};
                program.decode(lanes, input, next);
                cold.push_back(logits(program, lane));
            }
            program.close_lane(lane);

            // An independent cold route starts empty and shifts its first execution boundary, with
            // no completed request, reuse_lane call or continuation transport. This measures the
            // numerical floor of GDN/sub-chunk partitioning on exactly the reference inputs.
            const auto shifted_lane  = program.open_lane(end + 8U, fn::LaneSampling{}).value();
            remaining                = std::span(tokens).first(end);
            std::int32_t prefix_left = static_cast<std::int32_t>(split);
            while (prefix_left > 0) {
                const auto step = program.prefill_step(shifted_lane, remaining, prefix_left);
                require(step.consumed > 0 && step.consumed <= prefix_left && !step.complete,
                        "shifted cold route did not stop at its first boundary");
                prefix_left -= step.consumed;
                remaining = remaining.subspan(static_cast<std::size_t>(step.consumed));
            }
            while (!remaining.empty()) {
                const auto step = program.prefill_step(shifted_lane, remaining);
                remaining       = remaining.subspan(static_cast<std::size_t>(step.consumed));
            }
            std::vector<std::vector<std::uint16_t>> shifted{logits(program, shifted_lane)};
            const std::array<fn::Lane, 1> shifted_lanes{shifted_lane};
            for (std::uint32_t i = 0; i < 4; ++i) {
                const std::array<ninfer::TokenId, 1> input{tokens[end + i]};
                std::array<ninfer::TokenId, 1> next{};
                program.decode(shifted_lanes, input, next);
                shifted.push_back(logits(program, shifted_lane));
            }
            program.close_lane(shifted_lane);
            const auto reused_lane = program.open_lane(end + 8U, fn::LaneSampling{}).value();
            remaining              = std::span(tokens).first(split);
            while (!remaining.empty()) {
                const auto step = program.prefill_step(reused_lane, remaining);
                remaining       = remaining.subspan(static_cast<std::size_t>(step.consumed));
            }
            program.state().pack_continuation(reused_lane, checkpoint.data(), device.stream);
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            // The direct split is independent of checkpoint transport. After recording it, restore
            // the earlier prefix and reproduce its logits exactly before comparing with cold.
            program.reuse_lane(reused_lane, end + 8U, std::span(tokens).first(split),
                               fn::LaneSampling{});
            remaining = std::span(tokens).subspan(split, end - split);
            while (!remaining.empty()) {
                const auto step = program.prefill_step(reused_lane, remaining);
                remaining       = remaining.subspan(static_cast<std::size_t>(step.consumed));
            }
            std::vector<std::vector<std::uint16_t>> direct{logits(program, reused_lane)};
            const std::array<fn::Lane, 1> reused_lanes{reused_lane};
            for (std::uint32_t i = 0; i < 4; ++i) {
                const std::array<ninfer::TokenId, 1> input{tokens[end + i]};
                std::array<ninfer::TokenId, 1> next{};
                program.decode(reused_lanes, input, next);
                direct.push_back(logits(program, reused_lane));
            }
            program.reuse_lane(reused_lane, end + 8U, std::span(tokens).first(split),
                               fn::LaneSampling{}, checkpoint.data());
            program.state().pack_continuation(reused_lane, verify.data(), device.stream);
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            require(std::memcmp(checkpoint.data(), verify.data(), checkpoint.size()) == 0,
                    "restored continuation differs byte-for-byte");
            remaining = std::span(tokens).subspan(split, end - split);
            while (!remaining.empty()) {
                const auto step = program.prefill_step(reused_lane, remaining);
                remaining       = remaining.subspan(static_cast<std::size_t>(step.consumed));
            }
            require(logits(program, reused_lane) == direct[0],
                    "restored suffix differs from direct split logits");
            // Equality to the independently shifted route is stronger than matching its KL/top-1
            // distribution: retention must add no numerical difference above that route's floor.
            require(direct[0] == shifted[0],
                    "reuse exceeds the shifted cold-route floor at suffix");
            const auto initial = distribution_difference(shifted[0], cold[0]);
            floor_kl.push_back(initial.kl);
            double max_kl          = initial.kl;
            std::size_t top1_equal = initial.top1_equal ? 1U : 0U;
            for (std::uint32_t i = 0; i < 4; ++i) {
                const std::array<ninfer::TokenId, 1> input{tokens[end + i]};
                std::array<ninfer::TokenId, 1> next{};
                program.decode(reused_lanes, input, next);
                require(logits(program, reused_lane) == direct[i + 1],
                        "restored decode differs from direct split logits");
                require(direct[i + 1] == shifted[i + 1],
                        "reuse exceeds the shifted cold-route floor at decode");
                const auto difference = distribution_difference(shifted[i + 1], cold[i + 1]);
                floor_kl.push_back(difference.kl);
                std::cout << "route floor seed=" << seed << " split=" << split
                          << " decode=" << i + 1 << " top1=" << difference.top1_equal
                          << " KL=" << difference.kl << '\n';
                max_kl = std::max(max_kl, difference.kl);
                top1_equal += difference.top1_equal ? 1U : 0U;
            }
            program.close_lane(reused_lane);
            matching_top1 += top1_equal;
            std::cout << "reuse seed=" << seed << " split " << split << "+71: " << top1_equal
                      << "/5 cold top-1, max KL " << max_kl
                      << "; shifted cold, direct split and restore logits byte-identical\n";
        }
    }
    std::sort(floor_kl.begin(), floor_kl.end());
    std::cout << "cold-route floor: top-1 " << matching_top1 << '/' << floor_kl.size()
              << ", KL median=" << floor_kl.at(floor_kl.size() / 2)
              << " p95=" << floor_kl.at((floor_kl.size() - 1) * 95 / 100)
              << " max=" << floor_kl.back()
              << "; retention matches every floor distribution exactly\n";
}

void mixer_split_diagnostic(const Inputs& inputs) {
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(inputs.artifact);
    const fn::LoadedModel model(reader, device);
    fn::ProgramOptions options;
    options.ngram_table    = inputs.ngram_table;
    options.context_tokens = 18000;
    fn::Program program(model, options, device);
    const Tokens tokens = prompt_tokens(17500, 73);

    struct Captured {
        std::vector<std::uint16_t> inputs;
        std::vector<std::uint16_t> outputs;
        std::uint32_t columns = 0;
    };

    for (const std::uint32_t split : {63U, 64U, 65U}) {
        const auto count = split + 71U;
        auto capture     = [&](Captured& saved) {
            fn::ForwardObserver observer;
            observer.after_mixer = [&, count](std::int32_t layer, const ninfer::Tensor& input,
                                              const ninfer::Tensor& output, std::int32_t first) {
                if (layer != 0) { return; }
                require(saved.columns <= count && first >= 0 &&
                            first == static_cast<std::int32_t>(saved.columns) && input.ne[1] > 0 &&
                            static_cast<std::uint32_t>(input.ne[1]) <= count - saved.columns,
                        "mixer diagnostic columns are not consecutive");
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
                auto download = [&](const ninfer::Tensor& tensor, std::vector<std::uint16_t>& dst) {
                    dst.resize(static_cast<std::size_t>(count) * fn::kHidden);
                    CUDA_CHECK(
                        cudaMemcpy(dst.data() + static_cast<std::size_t>(first) * fn::kHidden,
                                   tensor.data, tensor.bytes(), cudaMemcpyDeviceToHost));
                };
                download(input, saved.inputs);
                download(output, saved.outputs);
                saved.columns += static_cast<std::uint32_t>(input.ne[1]);
            };
            return observer;
        };
        Captured cold;
        auto cold_observer = capture(cold);
        auto lane          = program.open_lane(count, fn::LaneSampling{}).value();
        program.forward().prefill(lane, std::span(tokens).first(count), {}, &cold_observer);
        program.close_lane(lane);
        Captured segmented;
        auto segmented_observer = capture(segmented);
        lane                    = program.open_lane(count, fn::LaneSampling{}).value();
        program.forward().prefill(lane, std::span(tokens).first(split), {}, &segmented_observer);
        program.forward().prefill(lane, std::span(tokens).subspan(split, 71), {},
                                  &segmented_observer);
        program.close_lane(lane);
        auto difference = [](const auto& actual, const auto& expected) {
            double squared_error     = 0.0;
            double squared_reference = 0.0;
            for (std::size_t i = 0; i < actual.size(); ++i) {
                const double value = bf16(expected[i]);
                const double delta = bf16(actual[i]) - value;
                squared_error += delta * delta;
                squared_reference += value * value;
            }
            return std::sqrt(squared_error / std::max(squared_reference, 1e-30));
        };
        require(cold.columns == count && segmented.columns == count,
                "mixer diagnostic did not capture the complete input history");
        std::cout << "split mixer diagnostic " << split << "+71: layer=0, all " << count
                  << " input columns exact=" << (cold.inputs == segmented.inputs)
                  << " input_nrmse=" << difference(segmented.inputs, cold.inputs)
                  << " output_nrmse=" << difference(segmented.outputs, cold.outputs) << '\n';
    }
}

// --retained ---------------------------------------------------------------------------------

ninfer::RequestOptions reuse_options(std::uint32_t outputs, bool cache_write = true) {
    auto options                         = greedy(outputs);
    options.execution.allow_prefix_reuse = true;
    options.execution.cache_write        = cache_write;
    return options;
}

ninfer::GenerationResult reusable(ninfer::Engine& engine, const Tokens& prompt,
                                  std::uint32_t outputs = 1, bool cache_write = true) {
    return engine.generate(engine.prepare_tokens(prompt, true),
                           reuse_options(outputs, cache_write));
}

#include "gdn_deferral_cases.h"

void idle_timeout_suite(const Inputs& inputs) {
    auto options                  = engine_options(inputs, 3, 4096, 12288);
    options.kv_ram_capacity_bytes = std::size_t{512} << 20;
    options.kv_idle_timeout       = 1;
    ninfer::Engine engine(options);
    const Tokens prefix = prompt_tokens(512, 271);
    const auto original = reusable(engine, prefix);
    (void)reusable(engine, prompt_tokens(512, 272));
    (void)reusable(engine, prompt_tokens(512, 273));
    // No ingress wakes the worker: eviction must be driven by its idle deadline wait.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (engine.runtime_stats().gpu_kv_main_mapped_pages != 8 &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    const auto idle = engine.runtime_stats();
    require(idle.gpu_kv_main_mapped_pages == 8 && idle.kv_ram_captures >= 2,
            "idle deadline did not migrate all but the most recently idle lane");
    const auto restored = reusable(engine, prefix);
    require(restored.prefix_reuse_source == ninfer::PrefixReuseSource::HostRam &&
                restored.reused_prompt_tokens == prefix.size(),
            "timeout continuation did not restore from RAM");
    require_equal(restored.generated_token_ids, original.generated_token_ids,
                  "idle-timeout complete continuation restore");
    std::cout << "idle timeout: no-ingress wake, latest-idle exemption and exact RAM restore\n";
}

// Idle expiry stops once the extents the expert cache can hold cover its flex demand. The pool is
// five NVFP4 extents (244 pages) plus 100 pages, so with headroom 0 and a flex demand of the whole
// five-extent region (checked below) the condition is five lendable extents: free pages >= 1,220
// with every one of them in the region.
void idle_headroom_suite(const Inputs& inputs) {
    constexpr std::uint32_t kPoolTokens   = (5 * 244 + 100) * 64;
    constexpr std::uint32_t kRegionTokens = 5 * 244 * 64;
    const auto make_engine                = [&] {
        auto options                  = engine_options(inputs, 3, 4096, kPoolTokens);
        options.kv_ram_capacity_bytes = std::size_t{512} << 20;
        options.kv_idle_timeout       = 1;
        // The smaller helper tail need not demand all five extents. In that mode require the
        // same lendable region through explicit headroom rather than depending on placement.
        options.kv_idle_headroom = inputs.expert_helper_pci ? kRegionTokens : 0;
        return std::make_unique<ninfer::Engine>(options);
    };
    const auto settle = [](ninfer::Engine& engine, std::chrono::seconds window) {
        std::this_thread::sleep_for(window);
        return engine.runtime_stats();
    };
    {
        // Three short retained lanes stay below the flex region, so all five extents are
        // lendable: every timer expires, yet no lane is captured or released.
        const auto engine = make_engine();
        const auto memory = engine->memory_summary();
        require(memory.expert_flex_region_extents == 5 &&
                    (inputs.expert_helper_pci || memory.expert_flex_demand_extents == 5),
                "idle-headroom suite needs demand plus headroom to cover its five-extent region");
        for (std::uint32_t seed = 281; seed < 284; ++seed) {
            (void)reusable(*engine, prompt_tokens(512, seed));
        }
        const auto before = engine->runtime_stats();
        const auto after  = settle(*engine, std::chrono::seconds(4));
        require(after.kv_ram_captures == 0 &&
                    after.gpu_kv_main_mapped_pages == before.gpu_kv_main_mapped_pages,
                "idle expiry evicted although free KV covered the flex demand");
    }
    {
        // Three 41-page retained lanes (123 pages) overflow the 100 pages below the region into
        // its lowest extent, which is then not lendable. Evicting the oldest lane frees pages 0-40
        // only; the middle lane may also have to go, but the newest (exempt) lane stays, so
        // expiry stops with one or two captures and then no longer evicts.
        const auto engine = make_engine();
        const auto prompt = prompt_tokens(2560, 291);
        (void)reusable(*engine, prompt);
        (void)reusable(*engine, prompt_tokens(2560, 292));
        (void)reusable(*engine, prompt_tokens(2560, 293));
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (engine->runtime_stats().kv_ram_captures == 0 &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        const auto settled = settle(*engine, std::chrono::seconds(3));
        const auto stats   = settle(*engine, std::chrono::seconds(3));
        require(stats.kv_ram_captures >= 1 && stats.kv_ram_captures <= 2 &&
                    stats.kv_ram_captures == settled.kv_ram_captures &&
                    std::uint64_t{stats.gpu_kv_main_free_pages} * 64 >= kRegionTokens,
                "idle expiry did not stop once the cache's flex demand was covered");
        const auto restored = reusable(*engine, prompt);
        require(restored.prefix_reuse_source == ninfer::PrefixReuseSource::HostRam,
                "the oldest lane was not the one evicted to RAM");
    }
    std::cout << "idle headroom: no eviction while demand is covered, eviction stops once it is\n";
}

void retained_suite(const Inputs& inputs) {
    std::size_t cold_token_mismatches = 0;
    ninfer::Engine engine(engine_options(inputs, 4, 55000, 55000));
    ninfer::PromptInput chat;
    chat.options.enable_thinking = false;
    chat.messages.push_back(
        ninfer::ChatMessage{.role  = ninfer::ChatRole::User,
                            .parts = {ninfer::MessagePart{.text = "Name two prime numbers."}}});
    (void)engine.generate(engine.prepare(chat), reuse_options(4));
    const auto regenerated = engine.generate(engine.prepare(chat), reuse_options(4));
    require(regenerated.reused_prompt_tokens > 0 &&
                regenerated.prefix_reuse_path != ninfer::PrefixReusePath::FullReset,
            "chat regeneration failed to restore its exact rewrite checkpoint");
    const auto chat_cold = engine.generate(engine.prepare(chat), greedy(4));
    require_equal(regenerated.generated_token_ids, chat_cold.generated_token_ids,
                  "rewrite restore against cold chat");
    for (const std::uint32_t split : {63U, 64U, 65U, 4097U, 16385U}) {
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
        if (reused.generated_token_ids != cold.generated_token_ids) {
            ++cold_token_mismatches;
            std::cout << "cold/reuse top-1 differs at split " << split << "+71\n";
        }
        const auto exact = reusable(engine, whole);
        require(exact.reused_prompt_tokens == whole.size(),
                "exact hit did not reuse the whole prompt");
        require_equal(exact.generated_token_ids, reused.generated_token_ids, "exact hit");
        std::cout << "Engine reuse " << split << "+71; cached=" << reused.reused_prompt_tokens
                  << ", TTFT " << cold.timings.first_token_seconds << " -> "
                  << reused.timings.first_token_seconds << " s\n";
    }
    Tokens original  = prompt_tokens(512, 888);
    const auto first = reusable(engine, original, 8);
    Tokens turn      = original;
    turn.insert(turn.end(), first.generated_token_ids.begin(), first.generated_token_ids.end());
    const auto second = reusable(engine, turn);
    require(second.reused_prompt_tokens == original.size() + 7,
            "output-tail reuse must exclude the sampled but unappended final token");

    // A disposable continuation must fork to independent allocations, not overwrite the source.
    const Tokens source = prompt_tokens(1024, 901);
    (void)reusable(engine, source);
    Tokens branch     = source;
    const auto suffix = prompt_tokens(65, 902);
    branch.insert(branch.end(), suffix.begin(), suffix.end());
    const auto fork = reusable(engine, branch, 4, false);
    require(fork.reused_prompt_tokens == source.size(),
            "disposable request failed to fork retention");
    const auto original_again = reusable(engine, source);
    require(original_again.reused_prompt_tokens == source.size(),
            "disposable request consumed its source");

    (void)reusable(engine, prompt_tokens(1000, 990));
    (void)reusable(engine, prompt_tokens(1000, 991));
    Tokens completed_branch = branch;
    completed_branch.insert(completed_branch.end(), fork.generated_token_ids.begin(),
                            fork.generated_token_ids.end() - 1);
    const auto branch_after_eviction = reusable(engine, completed_branch);
    require(branch_after_eviction.reused_prompt_tokens < completed_branch.size(),
            "disposable retention was not evicted before ordinary idle state");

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
    const auto resumed_decode = reusable(engine, continuation);
    require(resumed_decode.reused_prompt_tokens >= continuation.size() - 1 &&
                resumed_decode.reused_prompt_tokens <= continuation.size(),
            "decode cancellation did not retain its exact committed frontier");

    const Tokens cancel_prefix = prompt_tokens(512, 903);
    (void)reusable(engine, cancel_prefix);
    Tokens cancelled_prompt = cancel_prefix;
    const auto long_suffix  = prompt_tokens(22000, 904);
    cancelled_prompt.insert(cancelled_prompt.end(), long_suffix.begin(), long_suffix.end());
    const auto computed = engine.runtime_stats().computed_prefill_tokens;
    const ninfer::CancellationView cancel(
        [&] { return engine.runtime_stats().computed_prefill_tokens > computed; });
    const auto cancelled = engine.generate(engine.prepare_tokens(cancelled_prompt, true),
                                           reuse_options(4), nullptr, cancel);
    require(cancelled.finish_reason == ninfer::FinishReason::Cancelled &&
                cancelled.generated_token_ids.empty(),
            "suffix prefill cancellation failed");
    const auto rolled_back = reusable(engine, cancel_prefix);
    require(rolled_back.reused_prompt_tokens == cancel_prefix.size(),
            "cancelled suffix prefill lost its exact occupy frontier");

    // Interleaved turns retain four distinct continuations and then join a compact decode batch.
    // Victim order releases short continuations before the retained 16K-token one, so a
    // disposable request that needs almost the whole pool first reclaims every idle lane by
    // page pressure; it releases its own lane first because it writes no cache.
    (void)reusable(engine, prompt_tokens(54000, 11999), 1, false);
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
        const auto result = handles[i].wait();
        require(result.reused_prompt_tokens == agents[i].size() - 1,
                "interleaved turn lost its retained lane");
    }

    // Page pressure reclaims idle retention, never active state; the evicted prefix becomes cold.
    const auto evicted = agents.front();
    (void)reusable(engine, prompt_tokens(54000, 12000));
    const auto after_pressure = reusable(engine, evicted);
    require(after_pressure.finish_reason == ninfer::FinishReason::OutputLimit &&
                after_pressure.reused_prompt_tokens == 0,
            "retained pressure did not evict its oldest idle prefix");
    std::cout << "retained Engine: exact hits, output tail, source-preserving fork, cancellation, "
                 "C=4 and page pressure pass; cold top-1 mismatches="
              << cold_token_mismatches << '\n';
    // The independent --reuse-parity panel checks these partition-dependent distributions
    // against the cold-route floor. This mode checks the Engine's ownership and reuse behavior.
}

void disk_close_before_drain(const Inputs& inputs, const ninfer::EngineOptions& options,
                             const Tokens& source, const Tokens& expected) {
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(inputs.artifact);
    const fn::LoadedModel model(reader, device);
    auto frontend = fn::Package::make_frontend(model);
    fn::EngineProgram program(model, options, device,
                              fn::EngineProgram::start_host_arenas(options, device));

    struct DiskClaim {
        fn::EngineProgram& owner;
        const std::uint64_t id;

        DiskClaim(fn::EngineProgram& program, const ninfer::runtime::RequestPlanSummary& summary)
            : owner(program), id(summary.disk_entry_id) {
            require(owner.claim_disk_entry(id, summary.disk_execution_frontier,
                                           summary.disk_hash_f_lo, summary.disk_hash_f_hi,
                                           summary.reusable_prompt_tokens, summary.disk_reuse_path,
                                           summary.disk_committed_generation),
                    "disk-close fixture claim");
        }

        ~DiskClaim() { owner.release_disk_entry(id); }

        DiskClaim(const DiskClaim&)            = delete;
        DiskClaim& operator=(const DiskClaim&) = delete;
    };

    for (const bool close_pending : {true, false}) {
        auto prompt = frontend.prepare_tokens(source, true);
        ninfer::runtime::ResolvedExecutionOptions execution;
        execution.requested_output_tokens   = 1;
        execution.reservation_window_tokens = 1;
        execution.allow_prefix_reuse        = true;
        const auto base                     = program.plan_request_base(prompt, execution);
        auto plan                           = program.plan_disk_reuse(prompt, base);
        const auto summary                  = plan.summary();
        require(summary.reuse_source == ninfer::PrefixReuseSource::HostDisk &&
                    summary.reusable_prompt_tokens == source.size(),
                "disk-close fixture has no complete durable source");
        const DiskClaim claim(program, summary);
        program.restore_disk_entry(0, summary.disk_entry_id, plan);
        require(program.pending_disk_restore_ticket() != 0, "disk restore did not own a ticket");
        if (close_pending) {
            // No executor wait or cancellation precedes this close. The adapter owns draining
            // the destination's scatter and state transfers before its pages can be reused.
            program.evict_retained_lane(0, 0);
            require(program.pending_disk_restore_ticket() == 0 && !program.has_retained_lane(0),
                    "closing an SSD destination left a live restore or lane");
        } else {
            program.wait_kv_disk_copies();
            program.wait_kv_ram_copies_on_compute();
            const auto first = program.start_prefill_lane(0, std::move(prompt), std::move(plan), {},
                                                          ninfer::runtime::PrefillPace::Exclusive);
            require(first.complete && !first.round.tokens.empty() && expected.size() == 1 &&
                        first.round.tokens.front() == expected.front(),
                    "SSD close/reopen changed the complete-state continuation");
            program.resolve_prefill_lane(0, true);
            program.evict_retained_lane(0, 0);
        }
    }
    std::cout << "SSD destination close cancels its own pending restore; source restores exactly\n";
}

void tier_suite(const Inputs& inputs, bool disk) {
    const auto directory =
        std::filesystem::temp_directory_path() /
        ("ninfer-flash-tier-" + std::to_string(Clock::now().time_since_epoch().count()));
    if (disk) {
        require(std::filesystem::create_directory(directory), "cannot create disk test directory");
    }
    try {
        auto options                  = engine_options(inputs, 1, 4096, 4096);
        options.kv_ram_capacity_bytes = std::size_t{512} << 20;
        options.kv_ram_system_prompts = 2;
        const Tokens close_prompt     = prompt_tokens(600, 1950);
        Tokens close_expected;
        if (disk) {
            options.kv_disk_capacity_bytes = std::size_t{2048} << 20;
            options.kv_disk_location       = directory;
            options.kv_disk_compress       = ninfer::KvDiskCompress::Zstd;
        }
        {
            ninfer::Engine engine(options);
            const Tokens prefix = prompt_tokens(512, 1701);
            Tokens extended     = prefix;
            const auto suffix   = prompt_tokens(65, 1702);
            extended.insert(extended.end(), suffix.begin(), suffix.end());
            const auto first  = reusable(engine, prefix);
            const auto direct = reusable(engine, extended, 8);
            require(direct.reused_prompt_tokens == prefix.size(),
                    "tier reference did not use direct retained prefix");
            (void)reusable(engine, prompt_tokens(600, 1800));
            if (disk) {
                // The rollback image is the only capture so far. Let its idle spill commit
                // before adding other eviction candidates: RAM reclaim prefers ready, durable
                // entries, so evicting a filler does not prove the source left RAM.
                const auto deadline = Clock::now() + std::chrono::seconds(30);
                auto stats          = engine.runtime_stats();
                while (stats.kv_disk_captures == 0 && Clock::now() < deadline) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    stats = engine.runtime_stats();
                }
                require(stats.kv_ram_captures == 1 && stats.kv_disk_captures == 1 &&
                            stats.kv_disk_entry_count == 1,
                        "rollback frontier did not become the sole durable SSD entry");
                for (std::uint32_t i = 1; i < 6 && stats.kv_ram_evictions == 0; ++i) {
                    (void)reusable(engine, prompt_tokens(600, 1800 + i));
                    stats = engine.runtime_stats();
                }
                require(stats.kv_ram_evictions > 0, "fillers did not force RAM reclaim");
            }
            const auto restored = reusable(engine, prefix);
            constexpr std::array sources{"none", "VRAM", "RAM", "SSD"};
            const auto expected_source =
                disk ? ninfer::PrefixReuseSource::HostDisk : ninfer::PrefixReuseSource::HostRam;
            require(
                restored.prefix_reuse_source == expected_source &&
                    restored.reused_prompt_tokens == prefix.size(),
                "rollback frontier expected " +
                    std::string(sources.at(static_cast<std::size_t>(expected_source))) + ", got " +
                    sources.at(static_cast<std::size_t>(restored.prefix_reuse_source)) + " with " +
                    std::to_string(restored.reused_prompt_tokens) + " reused tokens");
            require_equal(restored.generated_token_ids, first.generated_token_ids,
                          "host restored exact-prefix logits");
            const auto continued = reusable(engine, extended, 8);
            require_equal(continued.generated_token_ids, direct.generated_token_ids,
                          "host restored suffix and decode");
            // One lane forces a disposable turn to secure the full original in RAM before
            // releasing its GPU state. Its branch cannot consume or persist that source.
            const auto branch = reusable(engine, prefix, 1, false);
            require(branch.reused_prompt_tokens == prefix.size(),
                    "RAM-backed disposable fork missed its source");
            const auto source_again = reusable(engine, prefix);
            require(source_again.reused_prompt_tokens == prefix.size(),
                    "disposable host restore consumed its source");
            require_equal(source_again.generated_token_ids, first.generated_token_ids,
                          "disposable source preservation");
            ninfer::PromptInput chat;
            chat.options.enable_thinking = false;
            chat.messages                = {
                ninfer::ChatMessage{
                    .role  = ninfer::ChatRole::System,
                    .parts = {ninfer::MessagePart{.text = "Answer briefly using plain text."}}},
                ninfer::ChatMessage{
                    .role  = ninfer::ChatRole::User,
                    .parts = {ninfer::MessagePart{.text = "Name two prime numbers."}}}};
            auto prepared  = engine.prepare(chat);
            const auto ids = prepared.token_ids();
            std::string rendered;
            std::vector<std::size_t> byte_offsets;
            for (const auto token : ids) {
                byte_offsets.push_back(rendered.size());
                rendered += engine.token_bytes(token);
            }
            const auto boundary = rendered.find("<|im_start|>user\n");
            const auto found    = std::find(byte_offsets.begin(), byte_offsets.end(), boundary);
            require(boundary != std::string::npos && found != byte_offsets.end(),
                    "system frontier is not an exact token boundary");
            const auto system_frontier = static_cast<std::uint32_t>(found - byte_offsets.begin());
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
                      << " Engine: rollback, exact hit, suffix/decode and disposable preservation "
                         "pass; captures="
                      << stats.kv_ram_captures << " RAM restores=" << stats.kv_ram_restores << '\n';
            if (disk) {
                auto request       = reuse_options(1);
                request.output.raw = true;
                close_expected = engine.generate(engine.prepare_tokens(close_prompt, true), request)
                                     .generated_token_ids;
            }
        }
        if (disk) { disk_close_before_drain(inputs, options, close_prompt, close_expected); }
    } catch (...) {
        if (disk) { std::filesystem::remove_all(directory); }
        throw;
    }
    if (disk) { std::filesystem::remove_all(directory); }
}

// Continue the exact committed output frontier, so the reused image contains evidence from
// decode, not the pre-decode prompt checkpoint. Each trial has its own engine and tier.
void dflash_reuse_calibration(const Inputs& inputs) {
    const auto directory =
        std::filesystem::temp_directory_path() /
        ("ninfer-dflash-calibration-" + std::to_string(Clock::now().time_since_epoch().count()));
    require(std::filesystem::create_directory(directory), "cannot create calibration directory");
    try {
        const std::array tiers{ninfer::PrefixReuseSource::VramResident,
                               ninfer::PrefixReuseSource::HostRam,
                               ninfer::PrefixReuseSource::HostDisk};
        for (const auto tier : tiers) {
            auto options                       = engine_options(inputs, 1, 4096, 4096);
            options.speculative.backend        = ninfer::SpeculativeBackend::DFlash;
            options.speculative.adaptive_draft = true;
            options.speculative.draft_tokens   = 3;
            options.kv_idle_timeout            = 0;
            const auto name                    = std::to_string(static_cast<int>(tier));
            options.speculation_log_path       = directory / (name + ".jsonl");
            if (tier == ninfer::PrefixReuseSource::HostRam) {
                options.kv_ram_capacity_bytes = std::size_t{512} << 20U;
            } else if (tier == ninfer::PrefixReuseSource::HostDisk) {
                options.kv_ram_capacity_bytes  = std::size_t{64} << 20U;
                options.kv_disk_capacity_bytes = std::size_t{4096} << 20U;
                options.kv_disk_location       = directory / "disk";
                require(std::filesystem::create_directory(options.kv_disk_location),
                        "cannot create calibration SSD directory");
            }
            {
                ninfer::Engine engine(options);
                auto prompt      = prompt_tokens(512, 7401);
                const auto first = reusable(engine, prompt, 32);
                require(first.generated_token_ids.size() == 32, "hazard training did not finish");
                prompt.insert(prompt.end(), first.generated_token_ids.begin(),
                              first.generated_token_ids.end() - 1);
                if (tier != ninfer::PrefixReuseSource::VramResident) {
                    (void)reusable(engine, prompt_tokens(512, 7402), 1);
                }
                const auto next = reusable(engine, prompt, 32);
                require(next.reused_prompt_tokens == prompt.size() &&
                            next.prefix_reuse_source == tier,
                        "new-turn calibration test missed its exact retained frontier or tier");
                require(next.generated_token_ids.size() == 32, "continued turn did not finish");
                prompt.insert(prompt.end(), next.generated_token_ids.begin(),
                              next.generated_token_ids.end() - 1);
                if (tier != ninfer::PrefixReuseSource::VramResident) {
                    (void)reusable(engine, prompt_tokens(512, 7403), 1);
                }
                auto changed                           = reuse_options(16);
                changed.execution.sampling.temperature = 1.0F;
                changed.execution.sampling.p_less      = true;
                const auto reset = engine.generate(engine.prepare_tokens(prompt, true), changed);
                require(reset.reused_prompt_tokens == prompt.size() &&
                            reset.prefix_reuse_source == tier,
                        "changed-law calibration test missed its exact retained frontier or tier");
            }
            std::ifstream log(options.speculation_log_path);
            require(static_cast<bool>(log), "cannot read calibration telemetry");
            std::optional<std::uint64_t> previous;
            std::size_t requests     = 0;
            float first_exposure     = 0.0F;
            const bool online_picker = inputs.expert_helper_pci.has_value();
            for (std::string line; std::getline(log, line);) {
                const auto row = nlohmann::json::parse(line);
                // The log closes with a drops row even when nothing was dropped.
                if (row.at("type") == "drops") {
                    require(row.at("count").get<std::uint64_t>() == 0,
                            "calibration telemetry was dropped");
                    continue;
                }
                if (row.at("type") != "round") { continue; }
                const auto request  = row.at("id").get<std::uint64_t>();
                const auto exposure = row.at("prior_hazard_exposure").get<float>();
                if (!online_picker) {
                    require(exposure == 0.0F, "the primary table produced online hazard evidence");
                }
                if (previous != request) {
                    ++requests;
                    if (requests == 2 && online_picker) {
                        require(exposure > 0.0F && exposure < first_exposure,
                                "same-law continuation lost or failed to discount its hazards");
                    } else {
                        require(exposure == 0.0F, "cold or changed-law request inherited hazards");
                    }
                    previous = request;
                }
                if (requests == 1) { first_exposure = std::max(first_exposure, exposure); }
            }
            require(requests == 3 && (!online_picker || first_exposure > 0.0F),
                    "calibration test did not observe three turns or helper hazard training");
        }
    } catch (...) {
        std::filesystem::remove_all(directory);
        throw;
    }
    std::filesystem::remove_all(directory);
}

// A RAM tier smaller than one continuation image (~116 MB) with an SSD tier: the serving case of
// 150K-260K-token chats in a 3 GiB arena, where no complete state fits RAM. On one lane, a
// second chat persists the first straight to disk instead of dropping it, and the first chat's
// next turn restores its exact state from disk. On two lanes, an idle expiry persists the older
// lane the same way before releasing it.
void oversize_tier_suite(const Inputs& inputs) {
    const auto directory =
        std::filesystem::temp_directory_path() /
        ("ninfer-flash-oversize-" + std::to_string(Clock::now().time_since_epoch().count()));
    require(std::filesystem::create_directory(directory), "cannot create disk test directory");
    try {
        auto options                   = engine_options(inputs, 1, 4096, 4096);
        options.kv_ram_capacity_bytes  = std::size_t{64} << 20;
        options.kv_disk_capacity_bytes = std::size_t{4096} << 20;
        options.kv_disk_location       = directory;
        options.kv_idle_timeout        = 0;
        {
            ninfer::Engine engine(options);
            const Tokens prefix = prompt_tokens(1000, 2701);
            Tokens extended     = prefix;
            const auto suffix   = prompt_tokens(65, 2702);
            extended.insert(extended.end(), suffix.begin(), suffix.end());
            const auto first  = reusable(engine, prefix);
            const auto direct = reusable(engine, extended, 8);
            require(direct.reused_prompt_tokens == prefix.size(),
                    "oversize reference did not use its retained prefix");
            // The only lane takes another chat; the retained state is too large for RAM.
            (void)reusable(engine, prompt_tokens(700, 2801));
            const auto saved = engine.runtime_stats();
            require(saved.kv_ram_entry_count == 0 && saved.kv_ram_drops == 0 &&
                        saved.kv_disk_captures == 1,
                    "an oversize retained continuation was not written straight to disk");
            const auto restored = reusable(engine, prefix);
            require(restored.reused_prompt_tokens == prefix.size() &&
                        restored.prefix_reuse_source == ninfer::PrefixReuseSource::HostDisk,
                    "the oversize continuation did not restore from disk");
            require_equal(restored.generated_token_ids, first.generated_token_ids,
                          "oversize disk-restored exact-prefix logits");
            const auto continued = reusable(engine, extended, 8);
            require_equal(continued.generated_token_ids, direct.generated_token_ids,
                          "oversize disk-restored suffix and decode");
        }
        options                        = engine_options(inputs, 2, 4096, 8192);
        options.kv_ram_capacity_bytes  = std::size_t{64} << 20;
        options.kv_disk_capacity_bytes = std::size_t{4096} << 20;
        options.kv_disk_location       = directory;
        options.kv_idle_timeout        = 1;
        {
            ninfer::Engine engine(options);
            const Tokens older  = prompt_tokens(900, 2901);
            const auto original = reusable(engine, older);
            const auto before   = engine.runtime_stats().kv_disk_captures;
            // A newer idle lane leaves the older one eligible for expiry.
            (void)reusable(engine, prompt_tokens(600, 2902));
            const auto deadline = Clock::now() + std::chrono::seconds(60);
            while (engine.runtime_stats().kv_disk_captures == before) {
                require(Clock::now() < deadline, "idle expiry never persisted an oversize lane");
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            const auto expired = reusable(engine, older);
            require(expired.reused_prompt_tokens == older.size() &&
                        expired.prefix_reuse_source == ninfer::PrefixReuseSource::HostDisk,
                    "the expired oversize lane did not restore from disk");
            require_equal(expired.generated_token_ids, original.generated_token_ids,
                          "expired oversize disk-restored logits");
            require(engine.runtime_stats().kv_ram_drops == 0,
                    "oversize captures counted RAM drops");
        }
        std::cout << "oversize Engine: admission and idle expiry persist past a RAM tier smaller "
                     "than one continuation; exact disk restores pass\n";
    } catch (...) {
        std::filesystem::remove_all(directory);
        throw;
    }
    std::filesystem::remove_all(directory);
}

void live_tier_suite(const Inputs& inputs) {
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(inputs.artifact);
    const fn::LoadedModel model(reader, device);
    auto frontend                 = fn::Package::make_frontend(model);
    auto options                  = engine_options(inputs, 2, 1024, 2048);
    options.kv_ram_capacity_bytes = std::size_t{1024} << 20;
    fn::EngineProgram program(model, options, device,
                              fn::EngineProgram::start_host_arenas(options, device));
    constexpr std::uint64_t owner = 71;
    auto execute                  = [&](bool suspend, bool relocate = false, bool p_less = false) {
        ninfer::runtime::ResolvedExecutionOptions execution;
        execution.requested_output_tokens    = 16;
        execution.reservation_window_tokens  = 4;
        execution.allow_prefix_reuse         = true;
        execution.sampling.temperature       = 0.8F;
        execution.sampling.p_less            = p_less;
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
        for (std::uint32_t produced = 1; produced < 16; ++produced) {
            if (produced == 4) {
                require(program.grant_window(lane, program.plan_window(lane, 12)),
                        "window growth failed");
            }
            if (produced == 8 && !suspend) {
                // Both arms must use the same funded window and proposal geometry.
                require(program.grant_window(lane, program.plan_window(lane, 16)),
                        "matched live window growth failed");
            }
            if (produced == 8 && suspend) {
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
            result.push_back(round.tokens.front());
            const std::array<std::uint32_t, 1> accepted{1};
            const std::array<std::uint8_t, 1> terminal{static_cast<std::uint8_t>(produced == 15)};
            const std::array<std::uint8_t, 1> flags{0};
            program.resolve_pending_batch(lanes, accepted, terminal, flags);
        }
        if (inputs.speculative.backend == ninfer::SpeculativeBackend::DFlash) {
            const auto stats     = program.speculative_stats_lane(lane);
            std::uint64_t rounds = 0;
            for (const auto count : stats.rounds_per_draft) { rounds += count; }
            require(stats.enabled && stats.rounds + stats.fallback_steps == 15 && rounds == 15,
                    "live suspension lost cumulative request speculative counters");
        }
        program.abort_lane(lane);
        if (suspend) { program.release_suspension_credit(owner); }
        if (relocate) { program.release_suspension_credit(owner + 1); }
        return result;
    };
    for (const bool p_less : {false, true}) {
        if (p_less && inputs.speculative.backend == ninfer::SpeculativeBackend::None) { continue; }
        const auto uninterrupted = execute(false, false, p_less);
        require_equal(execute(true, false, p_less), uninterrupted,
                      "cross-lane live RAM resume after in-place credit growth");
        require_equal(execute(true, true, p_less), uninterrupted,
                      "cross-lane live RAM resume after relocated credit growth");
    }
    std::cout << "live RAM: 4 -> 12 -> 16 output windows; cross-lane resume preserves all 16 "
                 "sampled tokens with penalties\n";
}

void conversation_bench(const Inputs& inputs) {
    const char* path = std::getenv("NINFER_FLASH_NEXT_BENCH_TOKENS");
    require(path != nullptr && *path != '\0',
            "set NINFER_FLASH_NEXT_BENCH_TOKENS to an agent transcript I32 file");
    Tokens transcript(50000);
    std::ifstream file(path, std::ios::binary);
    require(static_cast<bool>(file.read(
                reinterpret_cast<char*>(transcript.data()),
                static_cast<std::streamsize>(transcript.size() * sizeof(ninfer::TokenId)))),
            "agent transcript must contain at least 50000 I32 tokens");
    ninfer::Engine engine(engine_options(inputs, 1, 55000, 55000));
    std::array<double, 4> cold{};
    std::size_t turn = 0;
    for (const auto count : {8192U, 16384U, 32768U, 50000U}) {
        const Tokens prompt(transcript.begin(), transcript.begin() + count);
        const auto result = run(engine, prompt, 1);
        cold.at(turn++)   = result.timings.first_token_seconds;
    }
    turn = 0;
    for (const auto count : {8192U, 16384U, 32768U, 50000U}) {
        const Tokens prompt(transcript.begin(), transcript.begin() + count);
        const auto result = reusable(engine, prompt);
        std::cout << "conversation turn=" << turn + 1 << " prompt=" << count
                  << " cached=" << result.reused_prompt_tokens << " cold_ttft_s=" << cold.at(turn)
                  << " reuse_ttft_s=" << result.timings.first_token_seconds << '\n';
        ++turn;
    }
}

void conversation_ram_bench(const Inputs& inputs) {
    const char* path = std::getenv("NINFER_FLASH_NEXT_BENCH_TOKENS");
    require(path != nullptr && *path != '\0',
            "set NINFER_FLASH_NEXT_BENCH_TOKENS to an agent transcript I32 file");
    Tokens transcript(50000);
    std::ifstream file(path, std::ios::binary);
    require(static_cast<bool>(file.read(
                reinterpret_cast<char*>(transcript.data()),
                static_cast<std::streamsize>(transcript.size() * sizeof(ninfer::TokenId)))),
            "agent transcript must contain at least 50000 I32 tokens");
    auto options                  = engine_options(inputs, 4, 55000, 220000);
    options.kv_ram_capacity_bytes = std::size_t{8192} << 20;
    ninfer::Engine engine(options);
    const std::array<std::uint32_t, 4> lengths{8192, 16384, 32768, 50000};
    std::array<double, 4> cold{};
    for (const bool reuse : {false, true}) {
        for (std::size_t turn = 0; turn < lengths.size(); ++turn) {
            std::vector<ninfer::GenerationHandle> handles;
            for (std::uint32_t agent = 0; agent < 6; ++agent) {
                Tokens prompt(transcript.begin(), transcript.begin() + lengths[turn]);
                // Distinct transcript identities compete for four lanes; each identity is
                // unchanged across its four teacher-forced growing turns.
                prompt.front() = static_cast<ninfer::TokenId>(1000U + agent);
                handles.push_back(engine.submit(engine.prepare_tokens(std::move(prompt), true),
                                                reuse ? reuse_options(1) : greedy(1)));
            }
            double ttft            = 0.0;
            std::uint64_t cached   = 0;
            std::uint32_t ram_hits = 0;
            for (auto& handle : handles) {
                const auto result = handle.wait();
                require(result.finish_reason == ninfer::FinishReason::OutputLimit,
                        "conversation benchmark did not complete");
                ttft += result.timings.first_token_seconds;
                cached += result.reused_prompt_tokens;
                ram_hits +=
                    result.prefix_reuse_source == ninfer::PrefixReuseSource::HostRam ? 1U : 0U;
            }
            ttft /= 6.0;
            if (!reuse) {
                cold[turn] = ttft;
            } else {
                const auto expected = turn == 0 ? 0ULL : 6ULL * lengths[turn - 1];
                require(cached == expected,
                        "RAM conversation benchmark lost a previous-turn prefix");
                std::cout << "conversation RAM C=4 agents=6 turn=" << turn + 1
                          << " prompt=" << lengths[turn] << " cached=" << cached
                          << " RAM_hits=" << ram_hits << " mean_cold_ttft_s=" << cold[turn]
                          << " mean_reuse_ttft_s=" << ttft << '\n';
            }
        }
    }
}

// --engine ----------------------------------------------------------------------------------

constexpr std::uint32_t kLanes         = 4;
constexpr std::uint32_t kEngineContext = 41000;
// 641 QSA pages: the long interruption owner and one short request fit together, two
// kWaitPrompt reservations (329 pages each) do not.
constexpr std::uint32_t kEngineKvTokens = 41000;
constexpr std::uint32_t kShortPrompt    = 300;
constexpr std::uint32_t kShortOutputs   = 48;
constexpr std::uint32_t kWaitPrompt     = 21000;
constexpr std::uint32_t kWaitOutputs    = 32;
constexpr std::uint32_t kLongPrompt     = 40000; // super-chunks 16384, 16384, 7232
// The interrupting request finishes within the mixed_forward_rounds (12) decode rounds that run
// before the resumed owner's next super-chunk: one token from prefill, seven from decode.
constexpr std::uint32_t kInterruptingOutputs = 8;
constexpr std::uint32_t kInterruptedOutputs  = 16;

// One public greedy request: its prompt and published tokens with each token's selected logprob.
struct EngineObservation {
    Tokens prompt;
    Tokens tokens;
    std::vector<float> selected_logprobs;
};

using EngineBatch = std::array<EngineObservation, kLanes>;

// A repeated request's published history, replayed on the Program after the Engine closes.
struct EngineHistory {
    std::string label;
    EngineObservation observation;
};

// Greedy raw output with one top logprob, so every published token carries its selected logprob.
ninfer::RequestOptions observed(std::uint32_t outputs) {
    auto request                = greedy(outputs);
    request.output.raw          = true;
    request.output.top_logprobs = 1;
    return request;
}

// Requires a request made with observed(outputs) to reach its output limit, and pairs each
// published token with its selected logprob.
EngineObservation observation_of(Tokens prompt, ninfer::GenerationResult result,
                                 std::uint32_t outputs, const std::string& label) {
    require(result.finish_reason == ninfer::FinishReason::OutputLimit &&
                result.generated_token_ids.size() == outputs,
            label + ": output limit");
    require(result.content_logprobs.size() == result.generated_token_ids.size(),
            label + ": raw request lost a selected-token logprob");
    EngineObservation observation{.prompt = std::move(prompt),
                                  .tokens = std::move(result.generated_token_ids)};
    observation.selected_logprobs.reserve(result.content_logprobs.size());
    for (std::size_t position = 0; position < result.content_logprobs.size(); ++position) {
        const auto& record = result.content_logprobs[position];
        require(record.token == observation.tokens[position], label + ": token/logprob alignment");
        observation.selected_logprobs.push_back(record.logprob);
    }
    return observation;
}

EngineObservation generate_observed(ninfer::Engine& engine, const Tokens& prompt,
                                    std::uint32_t outputs, const std::string& label) {
    return observation_of(prompt,
                          engine.generate(engine.prepare_tokens(prompt, false), observed(outputs)),
                          outputs, label);
}

// How a request repeated after a scheduling event (a capacity wait, a prefill interruption, the
// cancellation of other requests) must reproduce its solo run in the same Engine.
enum class RepeatCriterion : std::uint8_t {
    // Without the helper both runs execute identical B1 geometry, so their tokens are equal.
    ExactTokens,
    // With the helper, a decode route whose record has a mirror runs on the primary, and the
    // mirror set follows prior traffic, so the two runs may part after the first token through
    // different expert arithmetic alone. Prefill keeps the static split: the first token is still
    // exact. The replay then holds every selected-token logprob and top-1 of the repeated history
    // to an independent B1 Program evaluation of the same history, which a lane or state that the
    // event corrupted moves away from.
    HistoryReplay,
    // With adaptive residency, records move between the cards between the two runs, and prefill
    // splits by the residency at its round's start, so even the first token can differ through
    // expert arithmetic alone. The history replay is the whole criterion.
    ReplayOnly,
};

class RepeatedRequests {
public:
    explicit RepeatedRequests(RepeatCriterion criterion) : criterion_(criterion) {}

    void require_reproduces(EngineObservation repeated, const Tokens& solo, std::string label) {
        if (criterion_ == RepeatCriterion::ExactTokens) {
            require_equal(repeated.tokens, solo, label);
            return;
        }
        require(!repeated.tokens.empty() && !solo.empty() &&
                    (criterion_ == RepeatCriterion::ReplayOnly ||
                     repeated.tokens.front() == solo.front()),
                label + ": the prefill token differs from the solo run");
        const auto parted = std::ranges::mismatch(repeated.tokens, solo).in1;
        std::cout << label << ": "
                  << (parted == repeated.tokens.end()
                          ? std::string("equal to its solo run")
                          : "parts from its solo run at " +
                                std::to_string(parted - repeated.tokens.begin()))
                  << "; replayed after the Engine closes\n";
        histories_.push_back({.label = std::move(label), .observation = std::move(repeated)});
    }

    [[nodiscard]] std::span<const EngineHistory> histories() const { return histories_; }

private:
    RepeatCriterion criterion_;
    std::vector<EngineHistory> histories_;
};

#include "teacher_forced_cases.h"

// exact_first: whether each concurrent request's first token must equal its solo run's (false
// with adaptive residency, whose moves between the runs can change the prefill split).
EngineBatch concurrent_observations(ninfer::Engine& engine, bool exact_first) {
    std::vector<Tokens> prompts;
    std::vector<ninfer::TokenId> first;
    const auto request = observed(kShortOutputs);
    for (std::uint32_t i = 0; i < kLanes; ++i) {
        prompts.push_back(prompt_tokens(kShortPrompt + 17 * i, 100 + i));
        const auto result = engine.generate(engine.prepare_tokens(prompts.back(), false), request);
        require(result.finish_reason == ninfer::FinishReason::OutputLimit &&
                    result.generated_token_ids.size() == kShortOutputs,
                "solo output limit");
        first.push_back(result.generated_token_ids.front());
    }
    const ninfer::RuntimeStats before = engine.runtime_stats();
    std::vector<ninfer::GenerationHandle> handles;
    handles.reserve(prompts.size());
    for (const Tokens& prompt : prompts) {
        handles.push_back(engine.submit(engine.prepare_tokens(prompt, false), request));
    }
    EngineBatch observations;
    for (std::size_t row = 0; row < handles.size(); ++row) {
        const std::string label = "C=4 request " + std::to_string(row);
        observations[row] = observation_of(prompts[row], handles[row].wait(), kShortOutputs, label);
        if (observations[row].tokens.front() != first[row]) {
            require(!exact_first, label + ": first tokens differ");
            std::cout << label << ": first token differs from its solo run after residency moves\n";
        }
    }
    const ninfer::RuntimeStats after = engine.runtime_stats();
    const std::uint64_t rounds       = after.decode_rounds - before.decode_rounds;
    const std::uint64_t rows         = after.decode_row_rounds - before.decode_row_rounds;
    require(rows > rounds, "concurrent requests never shared a decode round");
    std::cout << "C=4: first tokens checked; " << rows << " rows in " << rounds
              << " decode rounds\n";
    return observations;
}

void capacity_waits(ninfer::Engine& engine, RepeatedRequests& repeated) {
    std::vector<Tokens> prompts;
    std::vector<Tokens> solo;
    for (std::uint32_t i = 0; i < 3; ++i) {
        prompts.push_back(prompt_tokens(kWaitPrompt, 200 + i));
        solo.push_back(
            generate_observed(engine, prompts.back(), kWaitOutputs, "solo capacity request")
                .tokens);
    }
    const ninfer::RuntimeStats before = engine.runtime_stats();
    std::vector<ninfer::GenerationHandle> handles;
    handles.reserve(prompts.size());
    for (const Tokens& prompt : prompts) {
        handles.push_back(
            engine.submit(engine.prepare_tokens(prompt, false), observed(kWaitOutputs)));
    }
    std::vector<double> queued;
    for (std::uint32_t i = 0; i < 3; ++i) {
        const std::string label         = "capacity-waiting request " + std::to_string(i);
        ninfer::GenerationResult result = handles[i].wait();
        queued.push_back(result.timings.queued_seconds);
        repeated.require_reproduces(
            observation_of(prompts[i], std::move(result), kWaitOutputs, label), solo[i], label);
    }
    const ninfer::RuntimeStats after = engine.runtime_stats();
    // Only one reservation fits the pool: the later two wait for at least one whole request.
    const auto waited_count =
        std::count_if(queued.begin(), queued.end(), [](double seconds) { return seconds > 0.5; });
    require(waited_count >= 2, "requests beyond the KV capacity did not wait for admission");
    // With room for two reservations, the second request would decode beside the first; under
    // the cap no decode round holds two rows.
    require(after.decode_row_rounds - before.decode_row_rounds ==
                after.decode_rounds - before.decode_rounds,
            "two requests whose reservations exceed the pool decoded together");
    std::cout << "KV-capacity waits: queued " << queued[0] << " / " << queued[1] << " / "
              << queued[2] << " s\n";
}

void prefill_interruption(ninfer::Engine& engine, RepeatedRequests& repeated) {
    const Tokens long_prompt  = prompt_tokens(kLongPrompt, 300);
    const Tokens short_prompt = prompt_tokens(kShortPrompt, 301);
    const Tokens long_solo =
        generate_observed(engine, long_prompt, kInterruptedOutputs, "solo long request").tokens;
    const Tokens short_solo =
        generate_observed(engine, short_prompt, kInterruptingOutputs, "solo short request").tokens;

    const std::uint64_t base = engine.runtime_stats().computed_prefill_tokens;
    ninfer::GenerationHandle owner =
        engine.submit(engine.prepare_tokens(long_prompt, false), observed(kInterruptedOutputs));
    while (engine.runtime_stats().computed_prefill_tokens < base + 16384) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EngineObservation interrupting =
        generate_observed(engine, short_prompt, kInterruptingOutputs, "interrupting request");
    const std::uint64_t computed = engine.runtime_stats().computed_prefill_tokens - base;
    EngineObservation owned =
        observation_of(long_prompt, owner.wait(), kInterruptedOutputs, "interrupted owner");
    repeated.require_reproduces(std::move(interrupting), short_solo, "interrupting request");
    repeated.require_reproduces(std::move(owned), long_solo, "interrupted owner");
    require(computed < kLongPrompt + kShortPrompt,
            "the short request did not finish before the long prefill completed");
    std::cout << "prefill interruption: short request finished after " << computed
              << " prefill tokens\n";
}

void cancellation(ninfer::Engine& engine, RepeatedRequests& repeated) {
    const Tokens reference_prompt = prompt_tokens(kShortPrompt, 400);
    const Tokens reference =
        generate_observed(engine, reference_prompt, kShortOutputs, "reference request").tokens;

    const std::uint64_t decoded = engine.runtime_stats().committed_decode_tokens;
    const ninfer::CancellationView decode_cancel(
        [&] { return engine.runtime_stats().committed_decode_tokens >= decoded + 16; });
    const ninfer::GenerationResult cancelled_decode =
        engine.generate(engine.prepare_tokens(prompt_tokens(kShortPrompt, 401), false),
                        greedy(4000), nullptr, decode_cancel);
    require(cancelled_decode.finish_reason == ninfer::FinishReason::Cancelled,
            "decode cancellation did not finish as cancelled");
    require(cancelled_decode.generated_token_ids.size() < 4000,
            "decode cancellation ran to the output limit");

    const std::uint64_t prefilled = engine.runtime_stats().computed_prefill_tokens;
    const ninfer::CancellationView prefill_cancel(
        [&] { return engine.runtime_stats().computed_prefill_tokens > prefilled; });
    const ninfer::GenerationResult cancelled_prefill =
        engine.generate(engine.prepare_tokens(prompt_tokens(kLongPrompt, 402), false), greedy(16),
                        nullptr, prefill_cancel);
    const std::uint64_t computed = engine.runtime_stats().computed_prefill_tokens - prefilled;
    require(cancelled_prefill.finish_reason == ninfer::FinishReason::Cancelled &&
                cancelled_prefill.generated_token_ids.empty(),
            "prefill cancellation produced output");
    require(computed < kLongPrompt, "prefill cancellation did not stop the prompt early");

    repeated.require_reproduces(
        generate_observed(engine, reference_prompt, kShortOutputs, "request after cancellations"),
        reference, "request after cancellations");
    const ninfer::RuntimeStats stats = engine.runtime_stats();
    require(stats.running_requests == 0 && stats.waiting_requests == 0,
            "cancelled requests still hold lanes");
    std::cout << "cancellation: decode after " << cancelled_decode.generated_token_ids.size()
              << " tokens, prefill after " << computed << " of " << kLongPrompt
              << " prompt tokens; later request checked\n";
}

#include "dflash_engine_cases.h"
#include "dflash_acceptance_cases.h"
#include "dflash_mask_cases.h"

void engine_suite(const Inputs& inputs) {
    EngineBatch observations;
    const bool adaptive = inputs.expert_residency == ninfer::ExpertResidency::Adaptive;
    RepeatedRequests repeated(adaptive                   ? RepeatCriterion::ReplayOnly
                              : inputs.expert_helper_pci ? RepeatCriterion::HistoryReplay
                                                         : RepeatCriterion::ExactTokens);
    {
        ninfer::Engine engine(engine_options(inputs, kLanes, kEngineContext, kEngineKvTokens));
        const ninfer::MemorySummary memory = engine.memory_summary();
        require(memory.kv_capacity >= kEngineKvTokens, "Engine resolved a smaller KV capacity");
        observations = concurrent_observations(engine, !adaptive);
        capacity_waits(engine, repeated);
        prefill_interruption(engine, repeated);
        cancellation(engine, repeated);
    }
    cross_batch_teacher_forcing(inputs, observations, repeated.histories());
}

#ifdef NINFER_QWEN4_EXPERT_HELPER
// The production serving shape with adaptive residency: twelve lanes over a 1,000,000-token KV
// pool, so the helper bank takes the whole budget beside a host tail. Startup must fit the bank and
// the RAM pool's HIP registration; two short requests then run through the Engine.
void helper_residency_startup(const Inputs& inputs, std::string_view pci) {
    Inputs adaptive            = inputs;
    adaptive.expert_helper_pci = ninfer::normalize_helper_pci(pci);
    adaptive.expert_residency  = ninfer::ExpertResidency::Adaptive;
    ninfer::Engine engine(engine_options(adaptive, 12, 262144, 1000000));
    std::vector<ninfer::GenerationHandle> handles;
    handles.reserve(2);
    for (std::uint32_t row = 0; row < 2; ++row) {
        handles.push_back(engine.submit(
            engine.prepare_tokens(prompt_tokens(256, 7300 + row), false), greedy(32)));
    }
    for (auto& handle : handles) {
        require(handle.wait().finish_reason == ninfer::FinishReason::OutputLimit,
                "an adaptive startup request did not complete");
    }
    std::cout << "helper residency startup: C12, 1000000 KV tokens, two requests completed\n";
}

// Injected x4 faults (--helper-residency-fault-expiry, --helper-residency-fault-failure, one per
// process: a poisoned helper keeps its bank until exit): with a copy into RAM held in flight on
// the x4 stream, a passed deadline or a failed completion query must fail the next boundary with
// HipError, commit nothing, poison the helper so the next decode round refuses to run (no round
// with weights the move left half-copied), and leave a teardown that keeps the RAM pool, the host
// store's pinned chunks and the helper's resources (it cannot free memory a held DMA may still
// write), which the test reads from the retention lines teardown prints to stderr.
void helper_residency_fault(const Inputs& inputs, std::string_view pci,
                            fn::ExpertHelper::BulkCopyFault fault) {
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(inputs.artifact);
    const fn::LoadedModel model(reader, device);
    const char* name = fault == fn::ExpertHelper::BulkCopyFault::Expiry ? "expiry" : "failure";
    {
        fn::ProgramOptions options;
        options.ngram_table                  = inputs.ngram_table;
        options.context_tokens               = 32768;
        options.kv_capacity_tokens           = 4 * 32768;
        options.lanes                        = 8;
        options.expert_helper_pci            = ninfer::normalize_helper_pci(pci);
        options.expert_cache_bytes           = std::size_t{5} << 30;
        options.expert_residency             = fn::ExpertResidencyMode::Adaptive;
        options.expert_movement.epoch_rounds = 1 << 30; // only the requested exchange runs
        std::optional<fn::Program> owner;
        fn::Program& program                 = owner.emplace(model, options, device);
        fn::ExpertMovement& movement         = *program.expert_movement();
        const fn::ExpertDirectory& directory = *program.experts().directory();
        const fn::Lane lane                  = program.open_lane(4096, fn::LaneSampling{}).value();
        const auto first                     = program.prefill_step(lane, prompt_tokens(200, 77));
        std::array<std::int32_t, 1> token{first.next_token};
        std::int32_t up = -1, down = -1;
        for (std::int32_t code = 0; code < directory.records() && (up < 0 || down < 0); ++code) {
            if (directory.codec(code) != ninfer::ops::MoeExpertCodec::F3G32) { continue; }
            if (up < 0 && directory.location(code) == fn::ExpertLocation::Ram) { up = code; }
            if (down < 0 && directory.location(code) == fn::ExpertLocation::Helper) { down = code; }
        }
        require(up >= 0 && down >= 0, "no records for the fault case");
        // The hold keeps the copy unfinished, which an expiry needs to fire at all.
        program.expert_helper()->inject_bulk_copy_fault(fn::ExpertHelper::BulkCopyFault::Hold,
                                                        std::chrono::seconds(10));
        movement.request({.kind = fn::ExpertExchangeKind::HelperRam, .up = up, .down = down});
        // The first boundary starts the exchange, the second queues its H->RAM copy.
        static_cast<void>(program.service_expert_refill(true));
        static_cast<void>(program.service_expert_refill(true));
        require(movement.stats().copies[2] == 1 &&
                    program.expert_helper()->bulk_copies_in_flight() == 1,
                "the fault case has no x4 copy in flight");
        program.expert_helper()->inject_bulk_copy_fault(fault);
        bool failed = false;
        try {
            static_cast<void>(program.service_expert_refill(true));
        } catch (const ninfer::HipError& error) {
            failed = true;
            std::cout << "helper residency " << name << ": boundary failed: " << error.what()
                      << '\n';
        }
        require(failed, std::string("the ") + name + " did not fail the boundary");
        require(movement.stats().commits == 0, "a faulted exchange committed");
        bool refused = false;
        try {
            std::array<std::int32_t, 1> next{};
            program.decode(std::array{lane}, token, next);
        } catch (const ninfer::HipError&) { refused = true; }
        require(refused, std::string("a decode round ran on a helper poisoned by the ") + name);
        const std::string teardown = captured_stderr([&] { owner.reset(); });
        std::cerr << teardown;
        for (const char* retained :
             {"expert movement retaining the RAM pool", "expert host store retaining",
              "expert helper retaining unjoined resources"}) {
            require(teardown.find(retained) != std::string::npos,
                    std::string("the ") + name + " teardown did not report: " + retained);
        }
    }
    std::cout << "helper residency fault " << name
              << ": the helper is poisoned, nothing committed, "
              << "teardown kept the pool, the store and the helper\n";
}

// Test 5's schedule (--helper-residency-schedule): adaptive residency under aggressive policy
// parameters, poisoned freed slots and a 20 ms delay in front of each refill copy, across DFlash K3
// verification rounds of up to eight lanes (pipelined helper halves), a 40,000-token prefill whose
// super-chunks have movement boundaries and verification rounds between them, and KV reclaims of
// the lent extents while exchanges are in flight. Every round's tail logits must stay finite; the
// device tables and every record's bytes are verified at the end, the bank both by DMA readback
// and by helper kernels.
void helper_residency_schedule(const Inputs& inputs, std::string_view pci) {
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(inputs.artifact);
    const fn::LoadedModel model(reader, device);
    require(model.view().dflash.has_value(), "the schedule needs the DFlash companion");
    // Eight decoding lanes, plus one for the reclaim churn.
    constexpr std::int32_t kScheduleLanes = 8;
    constexpr std::int32_t kContext       = 49152;
    fn::ProgramOptions options;
    options.ngram_table    = inputs.ngram_table;
    options.context_tokens = kContext;
    // The short lanes, the long lane and one more context: a churn lane of up to kContext tokens
    // needs the lent extents back once the long lane holds its reserve.
    options.kv_capacity_tokens       = (kScheduleLanes - 1) * 4096 + 2 * kContext;
    options.lanes                    = kScheduleLanes + 1;
    options.expert_helper_pci        = ninfer::normalize_helper_pci(pci);
    options.expert_cache_bytes       = std::size_t{5} << 30;
    options.speculative.backend      = ninfer::SpeculativeBackend::DFlash;
    options.speculative.draft_tokens = 3;
    options.expert_residency         = fn::ExpertResidencyMode::Adaptive;
    fn::ExpertMovementParams& params = options.expert_movement;
    params.poison_freed              = true;
    params.reader_delay_us           = 20000;
    params.epoch_rounds              = 2;
    params.half_life_lookups         = 1 << 16;
    params.guard_lookups             = 1 << 10;
    params.hysteresis                = 1.0;
    params.margin_lookups            = 1.0;
    params.criticality_gate          = false;
    params.gen5_starts               = 4;
    params.gen5_in_flight            = 4;
    params.x4_starts                 = 2;
    params.x4_in_flight              = 2;
    fn::Program program(model, options, device);
    fn::ExpertMovement& movement = *program.expert_movement();
    std::vector<std::uint16_t> logits(fn::kTokenDomain);
    const auto require_finite = [&](fn::Lane lane, const char* where) {
        // The verification commit writes the tail logits on the Program's non-blocking stream.
        device.synchronize_all();
        const auto tensor = program.state().tail_logits(lane);
        CUDA_CHECK(cudaMemcpy(logits.data(), tensor.data, logits.size() * sizeof(std::uint16_t),
                              cudaMemcpyDeviceToHost));
        require(
            std::ranges::none_of(logits, [](std::uint16_t v) { return (v & 0x7F80U) == 0x7F80U; }),
            std::string("non-finite logits after ") + where);
    };
    const auto boundary = [&] { static_cast<void>(program.service_expert_refill(true)); };

    // Decoding lanes and their anchors; the long prompt's lane joins once its prefill completes.
    std::vector<fn::Lane> lanes;
    std::vector<std::int32_t> anchors;
    for (std::int32_t row = 0; row < kScheduleLanes - 1; ++row) {
        lanes.push_back(program.open_lane(4096, fn::LaneSampling{}).value());
        boundary();
        const auto step = program.prefill_step(lanes.back(), prompt_tokens(200 + row, 900 + row));
        require(step.complete, "a short schedule prefill did not complete");
        anchors.push_back(step.next_token);
    }
    std::int64_t rounds = 0, reclaims = 0, reclaims_in_flight = 0, prefill_boundaries = 0;
    std::int64_t churns = 0, churn_opens = 0;
    const auto speculative_round = [&] {
        boundary();
        const std::vector<std::uint32_t> limits(lanes.size(), 1U << 20);
        const fn::SpeculativeRows rows =
            program.decode_round(lanes, anchors, limits, fn::RoundLogprobs::Skip);
        program.resolve_round(rows.counts);
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const auto count = rows.counts[row];
            require(count >= 1, "a verification row published no token");
            anchors[row] = rows.tokens[row * static_cast<std::size_t>(rows.width) +
                                       static_cast<std::size_t>(count) - 1];
            require_finite(lanes[row], "a verification round");
        }
        ++rounds;
        // A KV reclaim at a boundary: a lane reserves as much as it may, which takes extents the
        // expert cache holds (and their flex copies) back into KV, and closes again. Only a rise
        // in the extents lent to KV counts, separately when an exchange is in flight.
        if (rounds % 4 == 0) {
            ++churns;
            const bool moving = !movement.idle();
            const auto lent   = program.extents().lent_extents();
            const auto churn  = program.open_lane(
                std::min<std::int64_t>(program.kv_free_tokens(), kContext), fn::LaneSampling{});
            if (churn) {
                ++churn_opens;
                if (program.extents().lent_extents() > lent) {
                    ++reclaims;
                    if (moving) { ++reclaims_in_flight; }
                }
                program.close_lane(*churn);
            }
        }
    };
    for (int round = 0; round < 96; ++round) { speculative_round(); }

    // A 40,000-token prompt: three super-chunks, each followed by a boundary and verification
    // rounds of the other lanes before the next, as the Engine interleaves them.
    const Tokens long_prompt = prompt_tokens(40000, 4242);
    const fn::Lane long_lane = program.open_lane(kContext, fn::LaneSampling{}).value();
    std::size_t consumed     = 0;
    for (;;) {
        boundary();
        const std::int64_t commits = movement.stats().commits;
        const auto step = program.prefill_step(long_lane, std::span(long_prompt).subspan(consumed));
        consumed += static_cast<std::size_t>(step.consumed);
        if (step.complete) {
            lanes.push_back(long_lane);
            anchors.push_back(step.next_token);
            require_finite(long_lane, "the long prefill");
            break;
        }
        for (int round = 0; round < 4; ++round) { speculative_round(); }
        if (movement.stats().commits > commits) { ++prefill_boundaries; }
    }
    for (int round = 0; round < 96; ++round) { speculative_round(); }
    while (!movement.idle()) {
        boundary();
        device.synchronize_all();
    }
    const auto& stats       = movement.stats();
    const std::int64_t done = stats.completed[0] + stats.completed[1] + stats.completed[2];
    require(done > 0 && stats.epochs > 0, "the schedule moved nothing");
    require(reclaims_in_flight > 0,
            "the schedule never reclaimed KV with an exchange in flight (" +
                std::to_string(churns) + " churns, " + std::to_string(churn_opens) + " opened, " +
                std::to_string(reclaims) + " reclaims, " +
                std::to_string(program.extents().lent_extents()) + " extents lent now)");
    require(prefill_boundaries > 0,
            "no movement committed between two super-chunks of the long prefill");
    const auto swept = program.verify_expert_residency({});
    for (const auto lane : lanes) { program.close_lane(lane); }
    std::cout << "helper residency schedule: " << rounds << " K3 rounds of up to " << kScheduleLanes
              << " lanes, " << done << " exchanges (P-RAM " << stats.completed[0] << ", H-RAM "
              << stats.completed[1] << ", P-H " << stats.completed[2] << "), " << stats.commits
              << " commits, " << reclaims << " reclaims (" << reclaims_in_flight << " in flight), "
              << prefill_boundaries << " prefill boundaries with commits, " << swept
              << " records swept\n";
}

// --helper-residency / --helper-residency-policy -------------------------------------------------
//
// Adaptive residency (docs/maintainer/qwen3.8-flash-next-adaptive-residency.md §17.6, tests 5 and
// 7) on a two-lane helper Program with a real host tail. Freed slots are poisoned (0xFF bytes, a
// non-finite value in every codec's scale), so a reader the fences missed produces non-finite
// logits; every decode round's logits must stay finite. The scripted mode requests exchanges of
// every kind for both codecs, including records held in flex slots as tail copies and mirrors and
// a second request for a record already moving (refused), decodes until every accepted exchange
// completed, and verifies the device tables against the directory and the moved records' bytes
// at their new locations after every idle boundary; the policy mode lets aggressive parameters
// plan exchanges from live counts. Both finish with a full sweep of every record's bytes.
void helper_residency(const Inputs& inputs, std::string_view pci, bool scripted) {
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(inputs.artifact);
    const fn::LoadedModel model(reader, device);
    fn::ProgramOptions options;
    options.ngram_table        = inputs.ngram_table;
    options.context_tokens     = 32768;
    options.kv_capacity_tokens = 4 * 32768;
    // Eight lanes (two run) size the helper's non-record reserve as in serving: with a 5 GiB
    // primary cache the bank takes all the R9700 memory the reserve leaves, and the two-lane
    // reserve is too small for the HIP runtime beside a full bank.
    options.lanes                    = 8;
    options.expert_helper_pci        = ninfer::normalize_helper_pci(pci);
    options.expert_cache_bytes       = std::size_t{5} << 30;
    options.expert_residency         = fn::ExpertResidencyMode::Adaptive;
    fn::ExpertMovementParams& params = options.expert_movement;
    params.poison_freed              = true;
    params.reader_delay_us           = 20000;
    params.gen5_starts               = 8;
    params.gen5_in_flight            = 8;
    params.x4_starts                 = 8;
    params.x4_in_flight              = scripted ? 4 : 1;
    if (scripted) {
        params.epoch_rounds = 1 << 30; // the policy never plans: only scripted exchanges run
    } else {
        params.epoch_rounds      = 4;
        params.half_life_lookups = 1 << 16;
        params.guard_lookups     = 1 << 12;
        params.hysteresis        = 1.0;
        params.margin_lookups    = 1.0;
        params.criticality_gate  = false;
        // The movement telemetry goes into this start's route-profile snapshots; the gate script
        // checks the final one.
        const char* directory = std::getenv("TMPDIR");
        options.expert_route_profile_path =
            std::filesystem::path(directory != nullptr ? directory : "/tmp") / "residency-routes";
    }
    fn::Program program(model, options, device);
    fn::ExpertMovement& movement         = *program.expert_movement();
    const fn::ExpertDirectory& directory = *program.experts().directory();
    const auto swept                     = program.verify_expert_residency({});
    require(swept == directory.records(), "the startup sweep must compare every record");

    // Flex slots start with warm mirrors only; tail copies arrive by refill during decode, so the
    // scripted exchanges are requested after kWarmRounds rounds, from the flex state then.
    constexpr int kWarmRounds = 64;
    std::vector<std::int32_t> slot_index(static_cast<std::size_t>(directory.records()));
    // A record of `codec` at `location`, preferring one held in a flex slot when `held`.
    std::vector<bool> taken(slot_index.size(), false);
    // Picks of flex-held records: tail copies in RAM and mirrors in H (the N1 pre-state paths).
    std::array<std::int32_t, 2> held_picks{};
    const auto pick = [&](fn::ExpertLocation location, ninfer::ops::MoeExpertCodec codec,
                          bool held) -> std::int32_t {
        for (const bool want_held : {held, !held}) {
            for (std::int32_t code = 0; code < directory.records(); ++code) {
                const auto at = static_cast<std::size_t>(code);
                if (!taken[at] && directory.location(code) == location &&
                    directory.codec(code) == codec && (slot_index[at] >= 0) == want_held) {
                    taken[at] = true;
                    if (want_held && location != fn::ExpertLocation::Primary) {
                        ++held_picks[location == fn::ExpertLocation::Ram ? 0 : 1];
                    }
                    return code;
                }
            }
        }
        return -1;
    };
    std::vector<std::int32_t> moved;
    std::int64_t requested   = 0;
    std::int32_t verified    = 0;
    std::int64_t bank_checks = 0;
    const auto script        = [&] {
        device.synchronize_all();
        CUDA_CHECK(cudaMemcpy(slot_index.data(), program.experts().cache().slot_index.data,
                              slot_index.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
        using Kind = fn::ExpertExchangeKind;
        using fn::ExpertLocation;
        for (const auto codec :
             {ninfer::ops::MoeExpertCodec::F3G32, ninfer::ops::MoeExpertCodec::Nvfp4G16}) {
            const bool f3 = codec == ninfer::ops::MoeExpertCodec::F3G32;
            const std::array<std::tuple<Kind, ExpertLocation, ExpertLocation>, 3> kinds{
                std::tuple{Kind::PrimaryRam, ExpertLocation::Ram, ExpertLocation::Primary},
                std::tuple{Kind::HelperRam, ExpertLocation::Ram, ExpertLocation::Helper},
                std::tuple{Kind::PrimaryHelper, ExpertLocation::Helper, ExpertLocation::Primary}};
            for (const auto& [kind, up_at, down_at] : kinds) {
                // F3 records held in flex slots: a tail copy moving up, a mirror moving down or up.
                const std::int32_t up   = pick(up_at, codec, f3);
                const std::int32_t down = pick(down_at, codec, f3 && kind == Kind::HelperRam);
                if (up < 0 || down < 0) { continue; }
                movement.request({.kind = kind, .up = up, .down = down});
                moved.push_back(up);
                moved.push_back(down);
                ++requested;
            }
        }
        // A second exchange of an already requested record must be refused when it comes up:
        // the first exchange of `again` is ahead of it in the same FIFO queue and holds it busy
        // or has already moved it out of RAM.
        const std::int32_t again = moved.front();
        const std::int32_t other = pick(fn::ExpertLocation::Primary, directory.codec(again), false);
        require(directory.location(again) == fn::ExpertLocation::Ram && other >= 0,
                "the repeated exchange needs a RAM record and a free P record");
        movement.request({.kind = fn::ExpertExchangeKind::PrimaryRam, .up = again, .down = other});
        require(requested == 6, "the placement lacks records for the scripted exchanges");
        require(held_picks[0] > 0 && held_picks[1] > 0,
                "the scripted exchanges must move a flex-held tail copy and a mirror");
        // Test 6: helper kernels read every chosen record now, so the bank slots the exchanges
        // reuse hold their previous occupants in the R9700's caches when the new bytes arrive.
        verified += program.verify_expert_residency(moved);
    };

    const Tokens prompt = prompt_tokens(256, 17);
    const auto first    = program.open_lane(4096, fn::LaneSampling{}).value();
    const auto second   = program.open_lane(4096, fn::LaneSampling{}).value();
    const auto a        = program.prefill_step(first, prompt);
    const auto b        = program.prefill_step(second, prompt_tokens(300, 23));
    require(a.complete && b.complete, "residency prefill did not settle");
    std::array<ninfer::TokenId, 2> tokens{a.next_token, b.next_token};
    const std::array lanes{first, second};
    std::vector<std::uint16_t> logits(fn::kTokenDomain);
    const int rounds = scripted ? 600 : 1500;
    for (int step = 0; step < rounds; ++step) {
        if (scripted && step == kWarmRounds) { script(); }
        static_cast<void>(program.service_expert_refill(true));
        // Test 6 at every boundary: a record committed into the bank is read by a helper
        // kernel at the first boundary after its commit, before rounds evict the slot's old lines.
        bank_checks += program.verify_bank_records(moved);
        if (movement.idle() && !moved.empty()) {
            verified += program.verify_expert_residency(moved);
        }
        std::array<ninfer::TokenId, 2> next{};
        program.decode(lanes, tokens, next);
        tokens = next;
        for (const auto lane : lanes) {
            const auto tensor = program.state().tail_logits(lane);
            CUDA_CHECK(cudaMemcpy(logits.data(), tensor.data, logits.size() * sizeof(std::uint16_t),
                                  cudaMemcpyDeviceToHost));
            require(std::ranges::none_of(logits,
                                         [](std::uint16_t v) { return (v & 0x7F80U) == 0x7F80U; }),
                    "a decode round after a move produced non-finite logits");
        }
        const auto& stats       = movement.stats();
        const std::int64_t done = stats.completed[0] + stats.completed[1] + stats.completed[2];
        if (scripted && step > kWarmRounds && done == requested && movement.idle()) { break; }
    }
    while (!movement.idle()) {
        static_cast<void>(program.service_expert_refill(true));
        device.synchronize_all();
    }
    const auto& stats       = movement.stats();
    const std::int64_t done = stats.completed[0] + stats.completed[1] + stats.completed[2];
    if (scripted) {
        require(done == requested && stats.dropped == 1,
                "every scripted exchange must complete and the repeated one be refused");
    } else {
        require(stats.epochs > 0 && done > 0, "the policy planned no exchange");
    }
    const auto final_sweep = program.verify_expert_residency({});
    program.close_lane(first);
    program.close_lane(second);
    // Test 8: graph and eager decode from the same residency are bit-identical after the moves.
    // A warm lane decodes each token first, so the graph lane and the eager lane after it route
    // the same records and find them where the warm round left them; a round pair counts only
    // when the expert table is the same before both, and most pairs must.
    if (scripted) {
        const Tokens probe   = prompt_tokens(300, 31);
        const fn::Lane warm  = program.open_lane(1024, fn::LaneSampling{}).value();
        const fn::Lane graph = program.open_lane(1024, fn::LaneSampling{}).value();
        const fn::Lane eager = program.open_lane(1024, fn::LaneSampling{}).value();
        std::int32_t token   = program.prefill_step(warm, probe).next_token;
        require(program.prefill_step(graph, probe).next_token == token &&
                    program.prefill_step(eager, probe).next_token == token,
                "graph/eager lanes disagree after identical prefills");
        const std::vector<ninfer::ops::SamplingConfig> configs(1);
        const auto table = [&] {
            // Admits and refills publish on the Program's non-blocking streams.
            device.synchronize_all();
            std::vector<std::uint64_t> entries(static_cast<std::size_t>(directory.records()));
            CUDA_CHECK(cudaMemcpy(entries.data(), program.experts().expert_table().data,
                                  entries.size() * sizeof(std::uint64_t), cudaMemcpyDeviceToHost));
            return entries;
        };
        const auto round_logits = [&] {
            const ninfer::Tensor tensor = program.forward().logits(1);
            std::vector<std::uint16_t> values(fn::kTokenDomain);
            CUDA_CHECK(cudaMemcpy(values.data(), tensor.data, values.size() * sizeof(std::uint16_t),
                                  cudaMemcpyDeviceToHost));
            return values;
        };
        const auto step = [&](fn::Lane lane, fn::DecodeExecution execution) {
            const std::array lanes_one{lane};
            return program.forward()
                .decode(lanes_one, std::span<const std::int32_t>(&token, 1), configs,
                        fn::RoundLogprobs::Skip, execution)
                .tokens[0];
        };
        std::int32_t compared = 0;
        constexpr int kPairs  = 8;
        for (int pair = 0; pair < kPairs; ++pair) {
            static_cast<void>(step(warm, fn::DecodeExecution::Graph));
            const auto before_graph = table();
            const std::int32_t next = step(graph, fn::DecodeExecution::Graph);
            const auto graph_logits = round_logits();
            const auto before_eager = table();
            const std::int32_t also = step(eager, fn::DecodeExecution::Eager);
            if (before_graph == before_eager) {
                require(graph_logits == round_logits() && next == also,
                        "graph and eager decode differ from the same residency");
                ++compared;
            }
            token = next;
        }
        require(compared * 4 >= kPairs * 3, "too few graph/eager pairs shared their residency");
        for (const fn::Lane lane : {warm, graph, eager}) { program.close_lane(lane); }
        std::cout << "graph vs eager after moves: " << compared << " of " << kPairs
                  << " round pairs bit-identical from the same residency\n";
    }
    // Test 9 (teardown): leave one exchange of each queue mid-copy; ~Program must drain the
    // movement and x4 streams before the pools and registrations go.
    if (scripted) {
        const std::int32_t up =
            pick(fn::ExpertLocation::Ram, ninfer::ops::MoeExpertCodec::F3G32, false);
        const std::int32_t down =
            pick(fn::ExpertLocation::Primary, ninfer::ops::MoeExpertCodec::F3G32, false);
        const std::int32_t bank =
            pick(fn::ExpertLocation::Helper, ninfer::ops::MoeExpertCodec::F3G32, false);
        const std::int32_t tail =
            pick(fn::ExpertLocation::Ram, ninfer::ops::MoeExpertCodec::F3G32, false);
        require(up >= 0 && down >= 0 && bank >= 0 && tail >= 0, "no records for the teardown case");
        const auto started = movement.stats().started;
        const auto copies  = movement.stats().copies;
        movement.request({.kind = fn::ExpertExchangeKind::PrimaryRam, .up = up, .down = down});
        movement.request({.kind = fn::ExpertExchangeKind::HelperRam, .up = tail, .down = bank});
        // The first boundary starts both exchanges, the second queues their first copies.
        static_cast<void>(program.service_expert_refill(true));
        static_cast<void>(program.service_expert_refill(true));
        const auto& now = movement.stats();
        require(now.started[0] == started[0] + 1 && now.started[1] == started[1] + 1 &&
                    now.copies[0] == copies[0] + 1 && now.copies[2] == copies[2] + 1,
                "the teardown case does not leave both first copies in flight");
    }
    std::cout << "helper residency (" << (scripted ? "scripted" : "policy") << "): " << done
              << " exchanges (P-RAM " << stats.completed[0] << ", H-RAM " << stats.completed[1]
              << ", P-H " << stats.completed[2] << "), " << stats.commits << " commits, "
              << stats.epochs << " epochs, " << verified << " boundary checks, " << bank_checks
              << " boundary bank reads, " << final_sweep << " records swept\n";
}

// A real startup and controlled refill: every warm mirror equals its bank record; then seed one
// live frequency after KV has evicted every warm mirror, so copy timing cannot change the
// identity of the selected bank record, and check the refilled bytes against the bank. Finally
// force reservations of that record through KV reclaim and prefill, before and after the
// scheduler started their HIP leg.
void helper_mirrors(const Inputs& inputs, std::string_view pci) {
    constexpr std::int32_t kCapacity = 800000;
    // A lane reserves at most the QSA maximum context, so reserving the whole pool takes lanes.
    constexpr std::int32_t kContext      = ninfer::ops::kFlashNextQsa.native_capacity;
    constexpr std::int32_t kReclaimLanes = (kCapacity + kContext - 1) / kContext;
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(inputs.artifact);
    const fn::LoadedModel model(reader, device);
    fn::ProgramOptions options;
    options.ngram_table        = inputs.ngram_table;
    options.context_tokens     = kContext;
    options.lanes              = kReclaimLanes;
    options.kv_capacity_tokens = kCapacity;
    options.expert_helper_pci  = ninfer::normalize_helper_pci(pci);
    fn::Program program(model, options, device);
    auto& cache     = program.experts();
    const auto warm = program.verify_helper_mirrors();
    require(warm > 0 && warm == cache.warm_mirrors(), "every warm stream copy must match its bank");

    const auto activity = [&] {
        std::array<std::int32_t, ninfer::ops::kMoeMirrorActivityEntries> words{};
        const auto view = cache.mirror_state().activity;
        CUDA_CHECK(cudaMemcpyAsync(words.data(), view.data, sizeof(words), cudaMemcpyDeviceToHost,
                                   device.stream));
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        return words;
    };
    // The placement gate and the mirror slot count; the pacing entry stays as placement set it.
    const auto gate_and_slots = [&](std::int32_t open, std::int32_t slots) {
        const auto words = activity();
        return words[ninfer::ops::kMoeMirrorPlacementOpen] == open &&
               words[ninfer::ops::kMoeMirrorSlots] == slots;
    };
    // Reserves every pool page across the lanes, which reclaims every lent extent.
    const auto occupy_all = [&] {
        std::vector<fn::Lane> lanes;
        while (program.kv_free_tokens() > 0) {
            const auto lane = program.open_lane(
                std::min<std::int64_t>(program.kv_free_tokens(), kContext), fn::LaneSampling{});
            require(lane.has_value(), "qualification lanes must reclaim all extents");
            lanes.push_back(*lane);
        }
        require(gate_and_slots(0, 0) && cache.resident_mirrors(device.stream) == 0,
                "reclaim must clear both the gate and the mirror count");
        return lanes;
    };
    const auto close_all = [&](const std::vector<fn::Lane>& lanes) {
        for (const fn::Lane lane : lanes) { program.close_lane(lane); }
    };
    const auto drain = [&] {
        const auto deadline = Clock::now() + std::chrono::seconds(30);
        while (program.service_expert_refill(true)) {
            require(Clock::now() < deadline, "background refill did not quiesce");
            device.synchronize_all();
        }
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
    };
    close_all(occupy_all());
    drain(); // Return the tail first; the live counts are still zero.
    require(gate_and_slots(1, 0), "return must reopen mirror placement");
    const auto domain = cache.mirror_state().domain;
    std::vector<std::uint32_t> mask(static_cast<std::size_t>(fn::kExpertLayers) *
                                    ninfer::ops::kMoeExpertMaskWords);
    CUDA_CHECK(cudaMemcpy(mask.data(), domain.data, mask.size() * sizeof(std::uint32_t),
                          cudaMemcpyDeviceToHost));
    const auto word = std::ranges::find_if(mask, [](std::uint32_t bits) { return bits != 0; });
    require(word != mask.end(), "qualification requires an F3 bank record");
    std::int32_t bit = 0;
    while ((*word >> bit & 1U) == 0) { ++bit; }
    const auto code       = (word - mask.begin()) * 32 + bit;
    const auto* host      = static_cast<const std::uint64_t*>(cache.host_table().data) + code;
    const auto* expert    = static_cast<const std::uint64_t*>(cache.expert_table().data) + code;
    const auto read_entry = [](const std::uint64_t* entry) {
        std::uint64_t tagged = 0;
        CUDA_CHECK(cudaMemcpy(&tagged, entry, sizeof(tagged), cudaMemcpyDeviceToHost));
        return tagged;
    };
    require(read_entry(host) == 1 && read_entry(expert) == 1, "no retained host copy for H");
    auto* count            = static_cast<std::int32_t*>(cache.cache().frequency.counts.data) + code;
    const std::int32_t hot = fn::kMirrorAdmitCount;
    CUDA_CHECK(cudaMemcpy(count, &hot, sizeof(hot), cudaMemcpyHostToDevice));
    cache.note_decode_round(kReclaimLanes);
    require(program.service_expert_refill(true).has_value(), "live count must start a refill");
    require(gate_and_slots(1, 1) && read_entry(expert) == 1,
            "reservation must count exactly but remain unpublished");
    drain();
    require(gate_and_slots(1, 1) && read_entry(expert) != 1 && program.verify_helper_mirrors() == 1,
            "refilled bytes and resident slot must match the bank");

    // Forced joins. Each case starts from no resident mirror and reserves the same record again.
    // Right after the reservation (phase Selection, its feedback unread) a forced join must
    // release it on the device; once the scheduler has polled the feedback and started the HIP
    // leg, the join releases it (readback running) or publishes it (CUDA copy queued). Either
    // way the count equals the resident mirrors and every resident mirror equals its master.
    const std::int32_t zero = 0;
    const auto reserve      = [&](bool start_helper_leg) {
        CUDA_CHECK(cudaMemcpy(count, &zero, sizeof(zero), cudaMemcpyHostToDevice));
        drain();
        require(read_entry(expert) == 1 && activity()[ninfer::ops::kMoeMirrorSlots] == 0,
                "a forced-join case must start without a resident mirror");
        CUDA_CHECK(cudaMemcpy(count, &hot, sizeof(hot), cudaMemcpyHostToDevice));
        cache.note_decode_round(kReclaimLanes);
        require(program.service_expert_refill(true).has_value(), "the reservation must start");
        if (start_helper_leg) {
            device.synchronize_all();
            static_cast<void>(program.service_expert_refill(true));
        }
    };
    const auto consistent = [&] {
        const std::int32_t slots = activity()[ninfer::ops::kMoeMirrorSlots];
        return slots == (read_entry(expert) != 1 ? 1 : 0) &&
               cache.resident_mirrors(device.stream) == slots &&
               program.verify_helper_mirrors() == slots;
    };

    close_all(occupy_all());
    reserve(false);
    const auto reclaimed = occupy_all();
    require(read_entry(expert) == 1 && program.verify_helper_mirrors() == 0,
            "KV reclaim must release a reservation before its HIP leg");
    close_all(reclaimed);
    reserve(true);
    const auto reclaimed_late = occupy_all();
    require(read_entry(expert) == 1 && program.verify_helper_mirrors() == 0,
            "KV reclaim must settle a reservation whose HIP leg started");
    close_all(reclaimed_late);
    // That reclaim joined a reservation whose readback was queued: it abandoned a readback still
    // in flight, or published a finished one that the reclaim then evicted. Reserving the record
    // again must settle any drain, begin a new readback into the same staging and publish
    // exactly the bank's bytes.
    reserve(false);
    drain();
    require(gate_and_slots(1, 1) && read_entry(expert) != 1 && program.verify_helper_mirrors() == 1,
            "a readback after a forced join must publish the bank's exact bytes");
    close_all(occupy_all());

    const Tokens prompt = prompt_tokens(128, 4409);
    const auto prefill  = [&](bool start_helper_leg) {
        // Opened first, so that only prefill_step joins the reservation.
        const auto lane =
            program.open_lane(static_cast<std::int64_t>(prompt.size()) + 1, fn::LaneSampling{});
        require(lane.has_value(), "the prefill case needs a lane");
        reserve(start_helper_leg);
        const auto step = program.prefill_step(*lane, prompt);
        require(step.complete, "the forced-join prompt must complete in one step");
        program.close_lane(*lane);
    };
    prefill(false);
    require(read_entry(expert) == 1 && consistent(),
            "prefill must release a reservation before its HIP leg");
    prefill(true);
    require(consistent(), "prefill must settle a reservation whose HIP leg started");
    std::cout << "helper mirrors: " << warm
              << " exact warm copies, exact refill, reclaim joins, refill after a forced join and "
                 "prefill joins: ok\n";
}
#endif

// The public helper startup/teardown smoke uses one fixed placement and identical geometry
// across both requests. It does not compare different arithmetic profiles or claim model parity.
void helper_smoke(const Inputs& inputs, std::string_view pci) {
    Inputs enabled            = inputs;
    enabled.expert_helper_pci = {ninfer::normalize_helper_pci(pci)};
    {
        ninfer::Engine engine(engine_options(enabled, 1, 2048, 2048));
        const auto memory = engine.memory_summary();
        require(memory.expert_helper.has_value(), "enabled Engine omitted helper memory");
        const auto& helper = memory.expert_helper.value();
        require(helper.record_bytes > 0 && helper.mailbox_host_bytes > 0 &&
                    helper.cuda_device_bytes > 0 &&
                    memory.workspace.capacity_bytes >= helper.cuda_device_bytes,
                "enabled helper memory is missing or CUDA panels are outside workspace");
        auto request        = greedy(16);
        request.output.raw  = true;
        const auto prompt   = prompt_tokens(128, 6123);
        const auto first    = engine.generate(engine.prepare_tokens(prompt, false), request);
        const auto repeated = engine.generate(engine.prepare_tokens(prompt, false), request);
        require(first.finish_reason == ninfer::FinishReason::OutputLimit &&
                    repeated.finish_reason == ninfer::FinishReason::OutputLimit,
                "helper smoke did not complete both requests");
        require_equal(repeated.generated_token_ids, first.generated_token_ids,
                      "helper repeated request at fixed geometry");
        require(engine.runtime_stats().decode_rounds >= 2,
                "helper smoke did not run consecutive rounds");
    }
    if (ninfer::artifact::Reader(inputs.artifact).find("dflash/feature_projection") == nullptr) {
        std::cout << "helper K7 verification skipped: the artifact has no DFlash2 companion\n";
    } else {
        // Eight concurrent fixed-K7 rows verify up to 64 packed columns per round, above the
        // persistent route's 48: fixed-capacity request DMA and the helper Op's grouped route.
        // The rows start one prefill apart and finish at acceptance-dependent rounds, so how many
        // share a round follows the trajectories (about four on average at 192-token answers);
        // the answers are long enough for the rows to overlap fully for some rounds.
        Inputs speculative                   = enabled;
        speculative.speculative.backend      = ninfer::SpeculativeBackend::DFlash;
        speculative.speculative.draft_tokens = fn::kDflashMaxK;
        constexpr std::uint32_t rows         = 8;
        constexpr std::uint32_t outputs      = 192;
        ninfer::Engine engine(engine_options(speculative, rows, 2048, rows * 2048));
        std::vector<ninfer::GenerationHandle> handles;
        handles.reserve(rows);
        for (std::uint32_t row = 0; row < rows; ++row) {
            handles.push_back(engine.submit(
                engine.prepare_tokens(prompt_tokens(256, 6200 + row), false), greedy(outputs)));
        }
        std::uint64_t k7_row_rounds = 0;
        for (auto& handle : handles) {
            const auto result = handle.wait();
            require(result.finish_reason == ninfer::FinishReason::OutputLimit &&
                        result.speculative.drafted_tokens > 0,
                    "helper K7 request did not draft through its output limit");
            k7_row_rounds += result.speculative.rounds_per_draft.at(fn::kDflashMaxK);
        }
        // Every Flash-Next decode round passes its packed columns, rows times the verification
        // width, to the helper; a round above 48 runs the wide route.
        const auto stats = engine.runtime_stats();
        std::cout << "helper K7 smoke: " << stats.decode_row_rounds << " rows in "
                  << stats.decode_rounds << " decode rounds, " << k7_row_rounds
                  << " K7 row rounds, widest round " << stats.widest_decode_round_tokens
                  << " columns\n";
        require(k7_row_rounds > 0 &&
                    stats.widest_decode_round_tokens >
                        static_cast<std::uint32_t>(ninfer::ops::kMoeHelperPersistentMaxTokens),
                "helper K7 smoke ran no verify round above the persistent route's 48 columns");
    }
    std::cout << "helper Engine startup, consecutive rounds, repeated request, concurrent K7 "
                 "verification and teardown: ok\n";
}
} // namespace

int main(int argc, char** argv) {
    Inputs inputs{.artifact = std::getenv(kWeightsEnv), .ngram_table = std::getenv(kNgramTableEnv)};
    // Explicit opt-in keeps existing suites helper-off by default, including on dual test hosts.
    if (argc >= 2 && std::string_view(argv[1]) == "--with-helper") {
        const char* pci = std::getenv(kHelperPciEnv);
        if (pci == nullptr || *pci == '\0') {
            std::cout << "skip: set " << kHelperPciEnv << '\n';
            return 77;
        }
        inputs.expert_helper_pci = ninfer::normalize_helper_pci(pci);
        --argc;
        ++argv;
        if (argc >= 2 && std::string_view(argv[1]) == "--adaptive") {
            inputs.expert_residency = ninfer::ExpertResidency::Adaptive;
            --argc;
            ++argv;
        }
    }
    if (inputs.artifact == nullptr || *inputs.artifact == '\0' || inputs.ngram_table == nullptr ||
        *inputs.ngram_table == '\0') {
        std::cout << "skip: set " << kWeightsEnv << " and " << kNgramTableEnv << '\n';
        return 77;
    }
    try {
        const std::string_view mode = argc == 2 ? std::string_view(argv[1]) : std::string_view{};
        if (mode.starts_with("--dflash") &&
            ninfer::artifact::Reader(inputs.artifact).find("dflash/feature_projection") ==
                nullptr) {
            std::cout << "skip: " << mode << " requires the DFlash2 companion\n";
            return 77;
        }
#ifdef NINFER_QWEN4_EXPERT_HELPER
        if (mode == "--helper-residency-fault-expiry" ||
            mode == "--helper-residency-fault-failure") {
            const char* pci = std::getenv(kHelperPciEnv);
            if (pci == nullptr || *pci == '\0') {
                std::cout << "skip: set " << kHelperPciEnv << '\n';
                return 77;
            }
            helper_residency_fault(inputs, pci,
                                   mode == "--helper-residency-fault-expiry"
                                       ? fn::ExpertHelper::BulkCopyFault::Expiry
                                       : fn::ExpertHelper::BulkCopyFault::Failure);
            return 0;
        }
        if (mode == "--helper-residency-schedule") {
            const char* pci = std::getenv(kHelperPciEnv);
            if (pci == nullptr || *pci == '\0') {
                std::cout << "skip: set " << kHelperPciEnv << '\n';
                return 77;
            }
            helper_residency_schedule(inputs, pci);
            return 0;
        }
        if (mode == "--helper-residency-startup") {
            const char* pci = std::getenv(kHelperPciEnv);
            if (pci == nullptr || *pci == '\0') {
                std::cout << "skip: set " << kHelperPciEnv << '\n';
                return 77;
            }
            helper_residency_startup(inputs, pci);
            return 0;
        }
        if (mode == "--helper-residency" || mode == "--helper-residency-policy") {
            const char* pci = std::getenv(kHelperPciEnv);
            if (pci == nullptr || *pci == '\0') {
                std::cout << "skip: set " << kHelperPciEnv << '\n';
                return 77;
            }
            helper_residency(inputs, pci, mode == "--helper-residency");
            return 0;
        }
        if (mode == "--helper-mirrors") {
            const char* pci = std::getenv(kHelperPciEnv);
            if (pci == nullptr || *pci == '\0') {
                std::cout << "skip: set " << kHelperPciEnv << '\n';
                return 77;
            }
            helper_mirrors(inputs, pci);
            return 0;
        }
#endif
        if (mode == "--helper-smoke") {
            const char* pci = std::getenv(kHelperPciEnv);
            if (pci == nullptr || *pci == '\0') {
                std::cout << "skip: set " << kHelperPciEnv << '\n';
                return 77;
            }
            helper_smoke(inputs, pci);
        } else if (mode == "--idle-timeout") {
            idle_timeout_suite(inputs);
        } else if (mode == "--idle-headroom") {
            idle_headroom_suite(inputs);
#ifdef NINFER_QWEN4_RESIDENT_EXPERTS
        } else if (mode == "--resident-tail") {
            resident_tail_parity(inputs);
        } else if (mode == "--automatic-pool") {
            automatic_pool(inputs);
#else
        } else if (mode == "--flex-refill") {
            flex_refill_parity(inputs);
#endif
        } else if (mode == "--program-parity") {
            program_parity(inputs);
        } else if (mode == "--reuse-parity") {
            reuse_parity(inputs);
        } else if (mode == "--verify-parity") {
            verify_parity(inputs);
        } else if (mode == "--gdn-deferral") {
            gdn_deferral_cases(inputs);
        } else if (mode == "--gdn-deferral-engine") {
            gdn_deferral_engine_cases(inputs);
        } else if (mode == "--dflash-reuse-calibration") {
            dflash_reuse_calibration(inputs);
        } else if (mode == "--dflash-program") {
            dflash_program_cases(inputs);
        } else if (mode == "--dflash-engine") {
            dflash_engine_cases(inputs);
        } else if (mode == "--dflash-acceptance") {
            dflash_acceptance_cases(inputs);
        } else if (mode == "--dflash-masks" || mode == "--dflash-mask-program") {
            if (mode == "--dflash-masks") {
                dflash_mask_cases(inputs);
            } else {
                dflash_mask_program_cases(inputs);
            }
        } else if (mode == "--dflash-ram-tiers" || mode == "--dflash-disk-tiers" ||
                   mode == "--dflash-live-tiers" || mode == "--dflash-retained") {
            Inputs speculative              = inputs;
            speculative.speculative.backend = ninfer::SpeculativeBackend::DFlash;
            // Fixed K7 carries the full eight-column pending state through every tier.
            speculative.speculative.draft_tokens = fn::kDflashMaxK;
            if (mode == "--dflash-live-tiers") {
                live_tier_suite(speculative);
            } else if (mode == "--dflash-retained") {
                retained_suite(speculative);
            } else {
                tier_suite(speculative, mode == "--dflash-disk-tiers");
            }
        } else if (mode == "--retained") {
            retained_suite(inputs);
        } else if (mode == "--ram-tiers") {
            tier_suite(inputs, false);
        } else if (mode == "--disk-tiers") {
            tier_suite(inputs, true);
        } else if (mode == "--live-tiers") {
            live_tier_suite(inputs);
        } else if (mode == "--oversize-tiers") {
            oversize_tier_suite(inputs);
        } else if (mode == "--conversation-bench") {
            conversation_bench(inputs);
        } else if (mode == "--conversation-ram-bench") {
            conversation_ram_bench(inputs);
        } else if (mode == "--mixer-split-diagnostic") {
            mixer_split_diagnostic(inputs);
        } else if (mode.empty()) {
            engine_suite(inputs);
        } else {
            std::cerr << "usage: " << argv[0]
                      << " [--with-helper] [--helper-smoke|--helper-mirrors|--program-parity|"
                         "--reuse-parity|--verify-parity|--gdn-deferral|--gdn-deferral-engine|"
                         "--dflash-program|--dflash-engine|--dflash-acceptance|--dflash-reuse-"
                         "calibration|"
                         "--dflash-masks|--dflash-"
                         "mask-program|"
                         "--retained|--dflash-retained|--ram-tiers|--disk-tiers|"
                         "--live-tiers|--oversize-tiers|--dflash-ram-tiers|--dflash-disk-tiers|"
                         "--dflash-live-tiers|"
                         "--conversation-bench|--conversation-ram-bench|--mixer-split-diagnostic|"
#ifdef NINFER_QWEN4_RESIDENT_EXPERTS
                         "--resident-tail|--automatic-pool|"
#else
                         "--flex-refill|"
#endif
                         "--idle-timeout|--idle-headroom]\n";
            return 2;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
