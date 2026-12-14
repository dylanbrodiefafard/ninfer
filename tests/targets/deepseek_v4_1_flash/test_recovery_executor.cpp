// Generation recovery of deepseek-v4.1-flash/gsq-rco-coder through the Engine's ConcurrentExecutor,
// with the real DeepSeek frontend and a scripted one-lane Program that publishes forced token
// sequences, so each trigger is deterministic:
//
//   - duplicate tool call: a conversation whose last two rounds repeat one DSML call with the same
//     result; the first attempt repeats the call and its reasoning, is withheld, and the retry,
//     prefilled from the retained lane's turn checkpoint, answers;
//   - repeated reasoning: the first attempt loops a 300-token passage until the detector proves
//     the loop (three occurrences, 4,096 repeated tokens); the retry answers;
//   - reasoning limit (ReasoningLimitAction::Retry): the first attempt uses up a three-token budget
//     and the retry runs without reasoning.
//
// Each retry prompt must equal Frontend::splice_recovery_prompt of the original prompt with the
// cause's feedback, resume at the turn checkpoint (prompt tokens minus one), and the cycle exit
// must be armed exactly while the request reasons. The worker binds a CUDA device, so the test
// runs where one is visible; it skips (77) without NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS.

#include "vocabulary.h"

#include "runtime/engine/concurrent_executor.h"
#include "runtime/kv_tiers/kv_disk_snapshot.h"
#include "runtime/kv_tiers/kv_ram_snapshot.h"
#include "targets/qwen3_6/impl/runtime/kv_gpu_snapshot.h"

#include <ninfer/targets/deepseek_v4_1_flash/frontend.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace ds = ninfer::targets::deepseek_v4_1_flash;
namespace fi = ds::frontend_internal;
namespace rt = ninfer::runtime;
using ninfer::TokenId;
using Tokens = std::vector<TokenId>;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

struct ScriptPlan {
    rt::RequestPlanSummary fields;
    bool reuse = false;

    [[nodiscard]] const rt::RequestPlanSummary& summary() const noexcept { return fields; }
};

[[noreturn]] void absent(std::string_view feature) {
    throw std::logic_error("scripted program has no " + std::string(feature));
}

/**
 * One lane that publishes attempt k's scripted tokens (the k-th prefill's first sampled token, then
 * one per decode round). It retains like the DeepSeek EngineProgram: the prompt and every
 * published token but the last, with a turn checkpoint at the last prompt's final position minus
 * one; a prompt extending the frontier or the checkpoint continues the lane there.
 */
class ScriptProgram {
public:
    std::vector<Tokens> attempts;
    // Every prefilled prompt and the prompt tokens it reused.
    std::vector<Tokens> prefilled;
    std::vector<std::uint32_t> reused;
    // Every cycle-exit gate the executor set.
    std::vector<bool> cycle_gates;

    [[nodiscard]] bool chunked_execution_enabled() const noexcept { return false; }

    [[nodiscard]] rt::AdmissionResources admission_capacity() const noexcept { return {1, 1, 0}; }

    [[nodiscard]] ScriptPlan plan_request_base(const ds::PreparedPrompt& prompt,
                                               const rt::ResolvedExecutionOptions& options) const {
        ScriptPlan plan;
        rt::RequestPlanSummary& fields = plan.fields;
        fields.prompt_tokens           = static_cast<std::uint32_t>(prompt.token_ids().size());
        fields.requested_output_tokens = options.requested_output_tokens;
        fields.effective_output_tokens = options.requested_output_tokens;
        fields.effective_limit_reason  = ninfer::FinishReason::OutputLimit;
        // One page for any request: the probe covers the retry flow, not the executor's page
        // admission of a retry (whose spliced prompt must fit the pages the original admitted).
        fields.lifetime_admission   = {1, 1, 0};
        fields.admission            = fields.lifetime_admission;
        fields.window_output_tokens = options.requested_output_tokens;
        fields.transient_alignment  = 1;
        // A prefill step, the decoded tokens and each retry's prefill step and first token.
        fields.service_work_quanta =
            1 + options.requested_output_tokens +
            2 * ninfer::runtime::GenerationRecoveryContext::maximum_attempts;
        plan.reuse = options.allow_prefix_reuse && !options.force_cold_prefill;
        return plan;
    }

    [[nodiscard]] ScriptPlan plan_request_for_lane(std::uint32_t, const ds::PreparedPrompt& prompt,
                                                   const ScriptPlan& base) const {
        ScriptPlan plan = base;
        if (!retained_ || !base.reuse) { return plan; }
        const std::span<const TokenId> incoming = prompt.token_ids();
        const auto extends                      = [&](std::size_t frontier) {
            return frontier > 0 && incoming.size() > frontier &&
                   std::equal(tokens_.begin(),
                              tokens_.begin() + static_cast<std::ptrdiff_t>(frontier),
                              incoming.begin());
        };
        std::size_t frontier = tokens_.size();
        auto path            = ninfer::PrefixReusePath::AppendAtFrontier;
        if (!extends(frontier)) {
            if (!extends(checkpoint_)) { return plan; }
            frontier = checkpoint_;
            path     = ninfer::PrefixReusePath::RestoreTurnCheckpoint;
        }
        plan.fields.reusable_prompt_tokens = static_cast<std::uint32_t>(frontier);
        plan.fields.reuse_source           = ninfer::PrefixReuseSource::VramResident;
        plan.fields.disk_reuse_path        = path;
        return plan;
    }

    [[nodiscard]] ScriptPlan plan_ram_reuse(const ds::PreparedPrompt&,
                                            const ScriptPlan& base) const {
        return base;
    }

    [[nodiscard]] ScriptPlan plan_disk_reuse(const ds::PreparedPrompt&,
                                             const ScriptPlan& base) const {
        return base;
    }

    [[nodiscard]] bool can_admit_lane(std::uint32_t, const ScriptPlan& plan) const noexcept {
        return !open_ || (retained_ && plan.fields.reusable_prompt_tokens != 0);
    }

    [[nodiscard]] bool
    can_admit_lane_after_releasing(std::uint32_t, const ScriptPlan&,
                                   std::span<const std::uint32_t>) const noexcept {
        return true;
    }

    [[nodiscard]] bool can_admit_lane_after_retained_eviction(std::uint32_t,
                                                              const ScriptPlan&) const noexcept {
        return true;
    }

    [[nodiscard]] bool kv_fits_after_releasing(std::uint32_t, const rt::AdmissionResources&,
                                               std::span<const std::uint32_t>) const noexcept {
        return true;
    }

    // As in the EngineProgram: every VRAM reuse of the retained lane extends its last prompt.
    [[nodiscard]] bool retained_lane_extended_by(std::uint32_t,
                                                 const ScriptPlan& plan) const noexcept {
        return retained_ && plan.fields.reuse_source == ninfer::PrefixReuseSource::VramResident &&
               plan.fields.reusable_prompt_tokens != 0;
    }

    [[nodiscard]] rt::AdmissionResources completion_resources(const ScriptPlan&,
                                                              std::uint32_t) const {
        absent("completion resources");
    }

    [[nodiscard]] bool shrink_window(std::uint32_t, const rt::ExecutionWindow&) {
        absent("execution windows");
    }

    [[nodiscard]] rt::ExecutionWindow plan_window(std::uint32_t, std::uint32_t) const {
        absent("execution windows");
    }

    [[nodiscard]] rt::ExecutionWindow plan_suspended_window(std::uint64_t, std::uint32_t) const {
        absent("execution windows");
    }

    [[nodiscard]] bool grant_window(std::uint32_t, const rt::ExecutionWindow&) {
        absent("execution windows");
    }

    [[nodiscard]] bool reserve_suspension_credit(std::uint64_t, std::size_t) {
        absent("live suspension");
    }

    void release_suspension_credit(std::uint64_t) { absent("live suspension"); }

    [[nodiscard]] bool start_suspend(std::uint32_t, std::uint64_t) { absent("live suspension"); }

    [[nodiscard]] bool suspension_ready(std::uint64_t) const { absent("live suspension"); }

    void finish_suspend(std::uint32_t, std::uint64_t) { absent("live suspension"); }

    [[nodiscard]] bool start_resume(std::uint32_t, std::uint64_t, const rt::ExecutionWindow&) {
        absent("live suspension");
    }

    [[nodiscard]] bool resume_ready(std::uint64_t) const { absent("live suspension"); }

    void finish_resume(std::uint32_t, std::uint64_t) { absent("live suspension"); }

    void discard_suspended(std::uint64_t) { absent("live suspension"); }

    [[nodiscard]] rt::PrefillStepResult
    start_prefill_lane(std::uint32_t, const ds::PreparedPrompt& prompt, const ScriptPlan& plan,
                       rt::TransientRegion, rt::PrefillPace, const ds::OutputSession* = nullptr) {
        const std::uint32_t reuse = plan.fields.reusable_prompt_tokens;
        if (reuse != 0 && !retained_) {
            throw std::logic_error("scripted program: a reuse plan without a retained lane");
        }
        if (prefilled.size() >= attempts.size()) {
            throw std::logic_error("scripted program: no script for another attempt");
        }
        prompt_.assign(prompt.token_ids().begin(), prompt.token_ids().end());
        prefilled.push_back(prompt_);
        reused.push_back(reuse);
        open_       = true;
        retained_   = false;
        checkpoint_ = prompt_.size() - 1;
        generated_.clear();
        script_ = &attempts[prefilled.size() - 1];
        cursor_ = 0;
        rt::PrefillStepResult result;
        result.summary.prompt_tokens        = static_cast<std::uint32_t>(prompt_.size());
        result.summary.reused_prompt_tokens = reuse;
        result.processed_prompt_tokens      = static_cast<std::uint32_t>(prompt_.size()) - reuse;
        result.complete                     = true;
        result.host_input_consumed          = true;
        result.round.tokens                 = std::span<const TokenId>(&next(), 1);
        return result;
    }

    [[nodiscard]] rt::PrefillStepResult advance_prefill_lane(std::uint32_t, rt::PrefillPace) {
        absent("multi-step prefill");
    }

    [[nodiscard]] std::uint32_t prefill_remaining_tokens(std::uint32_t) const { return 0; }

    [[nodiscard]] bool prefill_suspendable(std::uint32_t) const noexcept { return false; }

    void resume_prefill_lane(std::uint32_t) const { absent("prefill suspension"); }

    [[nodiscard]] bool prefill_mixable(std::uint32_t) const noexcept { return false; }

    [[nodiscard]] rt::MixedGeneratedRound
    decode_batch_with_prefill(std::span<const std::uint32_t>, std::span<const rt::RoundBudget>,
                              std::uint32_t) {
        absent("mixed prefill");
    }

    [[nodiscard]] rt::BatchedGeneratedRound decode_batch(std::span<const std::uint32_t> lanes,
                                                         std::span<const rt::RoundBudget>) {
        if (lanes.size() != 1 || !open_ || retained_) {
            throw std::logic_error("scripted program: decode of a lane that is not decoding");
        }
        rt::BatchedGeneratedRound round;
        round.tokens     = std::span<const TokenId>(&next(), 1);
        round.row_counts = std::span<const std::int32_t>(&kOne, 1);
        round.row_stride = 1;
        return round;
    }

    void resolve_prefill_lane(std::uint32_t, bool terminal) { resolve(1, terminal); }

    void resolve_pending_batch(std::span<const std::uint32_t>,
                               std::span<const std::uint32_t> accepted,
                               std::span<const std::uint8_t> terminal,
                               std::span<const std::uint8_t>, std::span<const std::uint8_t> = {}) {
        resolve(accepted[0], terminal[0] != 0);
    }

    void set_suppressed_tokens_lane(std::uint32_t, std::span<const TokenId>) {}

    void clear_suppressed_tokens_lane(std::uint32_t) {}

    void set_typical_cycle_reasoning_lane(std::uint32_t, bool enabled) {
        cycle_gates.push_back(enabled);
    }

    void abort_lane(std::uint32_t) noexcept { close(); }

    [[nodiscard]] bool retain_reusable_lane(std::uint32_t) {
        if (retained_) { return true; }
        if (!open_ || generated_.empty()) { return false; }
        tokens_ = prompt_;
        tokens_.insert(tokens_.end(), generated_.begin(), generated_.end() - 1);
        retained_ = true;
        return true;
    }

    [[nodiscard]] bool copy_reusable_prompt(std::uint32_t, std::uint32_t prompt_tokens,
                                            std::vector<TokenId>& tokens,
                                            std::uint32_t& rewrite_frontier) const {
        tokens.clear();
        rewrite_frontier = 0;
        if (!retained_ || tokens_.size() < prompt_tokens) { return false; }
        tokens.assign(tokens_.begin(), tokens_.begin() + prompt_tokens);
        rewrite_frontier = static_cast<std::uint32_t>(checkpoint_);
        return true;
    }

    [[nodiscard]] bool revert_cancelled_prefill_lane(std::uint32_t) { return false; }

    [[nodiscard]] bool has_retained_lane(std::uint32_t) const noexcept { return retained_; }

    [[nodiscard]] bool retained_lane_cache_writable(std::uint32_t) const noexcept {
        return retained_;
    }

    [[nodiscard]] bool retained_lane_precedes(std::uint32_t, std::uint32_t) const noexcept {
        return false;
    }

    void fork_retained_lane(std::uint32_t, std::uint32_t, const ScriptPlan&) { absent("forks"); }

    void retarget_plan_to_ram(ScriptPlan&, std::uint64_t) { absent("a RAM tier"); }

    [[nodiscard]] bool preserve_retained_lane(std::uint32_t, std::uint64_t&, bool, bool&) {
        absent("a RAM tier");
    }

    void evict_retained_lane(std::uint32_t) {
        if (retained_) { close(); }
    }

    void mark_turn_closed(std::uint32_t) noexcept {}

    [[nodiscard]] bool capture_retained_lane(std::uint32_t, std::uint64_t* = nullptr, bool = true,
                                             bool* = nullptr, std::span<const std::uint64_t> = {}) {
        return false;
    }

    void restore_ram_entry(std::uint32_t, std::uint64_t, const ScriptPlan&) {
        absent("a RAM tier");
    }

    void restore_disk_entry(std::uint32_t, std::uint64_t, const ScriptPlan&) {
        absent("a disk tier");
    }

    [[nodiscard]] bool ram_restore_ready(std::uint64_t) const { return true; }

    [[nodiscard]] bool disk_restore_ready(std::uint64_t) const { return true; }

    [[nodiscard]] bool kv_ram_reclaim_pending() const { return false; }

    void claim_ram_entry(std::uint64_t) { absent("a RAM tier"); }

    void release_ram_entry(std::uint64_t) {}

    void finish_ram_restore(std::uint64_t, rt::CacheReadIntent) { absent("a RAM tier"); }

    [[nodiscard]] bool claim_disk_entry(std::uint64_t, std::uint32_t, std::uint64_t, std::uint64_t,
                                        std::uint32_t, ninfer::PrefixReusePath, std::uint64_t) {
        absent("a disk tier");
    }

    void release_disk_entry(std::uint64_t) {}

    void invalidate_disk_entry(std::uint64_t) {}

    void consume_disk_entry(std::uint64_t) { absent("a disk tier"); }

    void prefetch_disk_plan(std::uint64_t, const ScriptPlan&) { absent("a disk tier"); }

    void pump_disk_restore() {}

    void cancel_disk_restore() {}

    void begin_copy_hold_cancel() {}

    [[nodiscard]] bool copy_hold_cancel_settled() const { return true; }

    void discard_ram_capture(std::uint64_t) {}

    void shutdown_kv_tiers(const ninfer::LoadProgress& = {}) {}

    void set_cache_idle(bool) {}

    [[nodiscard]] rt::kv_tiers::KvRamSnapshot kv_ram_snapshot() const noexcept { return {}; }

    [[nodiscard]] rt::kv_tiers::KvRamCopySeconds harvest_kv_ram_copy_seconds() { return {}; }

    [[nodiscard]] std::optional<rt::kv_tiers::KvDiskSnapshot> try_kv_disk_snapshot() const {
        return std::nullopt;
    }

    [[nodiscard]] rt::kv_tiers::KvDiskCopySeconds harvest_kv_disk_copy_seconds() { return {}; }

    [[nodiscard]] ninfer::targets::qwen3_6::detail::KvGpuSnapshot kv_gpu_snapshot() const noexcept {
        return {};
    }

    [[nodiscard]] bool kv_ram_copies_ready() const { return true; }

    [[nodiscard]] bool kv_disk_copies_ready() const { return true; }

    [[nodiscard]] bool kv_disk_restore_failed() const { return false; }

    [[nodiscard]] bool kv_copies_ready() const { return true; }

    void wait_kv_ram_copies_on_compute() {}

    void wait_kv_ram_copies() {}

    void wait_kv_disk_copies() {}

    [[nodiscard]] std::uint64_t pending_disk_restore_ticket() const noexcept { return 0; }

    [[nodiscard]] std::uint64_t kv_ram_index_version() const noexcept { return 1; }

    [[nodiscard]] std::uint64_t kv_disk_index_version() const { return 1; }

    void synchronize_all() {}

    [[nodiscard]] ninfer::GenerationTimings generation_timings_lane(std::uint32_t) const noexcept {
        return {};
    }

    [[nodiscard]] ninfer::SpeculativeStats speculative_stats_lane(std::uint32_t) const noexcept {
        return {};
    }

    [[nodiscard]] std::uint32_t
    captured_context_checkpoint_tokens_lane(std::uint32_t) const noexcept {
        return 0;
    }

    [[nodiscard]] std::uint32_t
    restored_context_checkpoint_tokens_lane(std::uint32_t) const noexcept {
        return 0;
    }

    [[nodiscard]] ninfer::MemorySummary memory_summary() const noexcept { return {}; }

    void reset_memory_peaks() const noexcept {}

    [[nodiscard]] ninfer::ScoreResult score(const ds::PreparedPrompt&, const ScriptPlan&,
                                            rt::TransientRegion, ninfer::ScoreOptions = {}) {
        absent("scoring");
    }

private:
    static constexpr std::int32_t kOne = 1;

    // The attempt's next scripted token, held until the round resolves.
    const TokenId& next() {
        if (script_ == nullptr || cursor_ >= script_->size()) {
            throw std::logic_error("scripted program: the attempt's script ran out");
        }
        sampled_ = (*script_)[cursor_++];
        return sampled_;
    }

    void resolve(std::uint32_t accepted, bool terminal) {
        if (accepted != 0) { generated_.push_back(sampled_); }
        if (terminal && !retain_reusable_lane(0)) { close(); }
    }

    void close() noexcept {
        open_     = false;
        retained_ = false;
        tokens_.clear();
    }

    Tokens prompt_;
    Tokens generated_;
    Tokens tokens_;
    std::size_t checkpoint_ = 0;
    bool open_              = false;
    bool retained_          = false;
    const Tokens* script_   = nullptr;
    std::size_t cursor_     = 0;
    TokenId sampled_        = -1;
};

struct ScriptPackage {
    using Program         = ScriptProgram;
    using Frontend        = ds::Frontend;
    using RequestBasePlan = ScriptPlan;
    using RequestPlan     = ScriptPlan;
};

struct ScriptLoaded {
    ds::Frontend frontend;
};

struct ScriptMemory {
    void activate(std::size_t bytes, std::size_t alignment) {
        if (bytes != 0 || alignment != 1) {
            throw std::invalid_argument("scripted program has no request transient");
        }
    }

    void deactivate() noexcept {}

    [[nodiscard]] rt::TransientRegion region() const noexcept { return {}; }
};

struct ScriptInstance {
    using Package          = ScriptPackage;
    ScriptProgram* program = nullptr;
    ScriptLoaded* loaded   = nullptr;
    ScriptMemory request_memory;
};

ninfer::ChatMessage text_message(ninfer::ChatRole role, std::string text) {
    ninfer::ChatMessage message;
    message.role = role;
    message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = std::move(text)});
    return message;
}

Tokens concat(std::initializer_list<Tokens> parts) {
    Tokens out;
    for (const Tokens& part : parts) { out.insert(out.end(), part.begin(), part.end()); }
    return out;
}

struct Outcome {
    ninfer::GenerationResult result;
    std::string error;
};

// Runs one p-less request of `input` through a fresh one-lane executor over `program`.
Outcome run(const ds::Frontend& frontend, ScriptProgram& program, const ninfer::PromptInput& input,
            rt::ReasoningLimitAction action, std::optional<std::uint32_t> thinking_budget = {}) {
    ScriptLoaded loaded{frontend};
    ScriptInstance instance;
    instance.program = &program;
    instance.loaded  = &loaded;
    ninfer::EngineOptions options;
    options.max_concurrency      = 1;
    options.max_pending_requests = 2;
    options.pending_timeout_ms   = 30000;
    options.max_context          = 32768;
    options.generation_recovery  = true;
    rt::ConcurrentExecutor<ScriptInstance> executor(instance, options, action);

    ds::PreparedPrompt prompt           = frontend.prepare(input);
    const ninfer::PromptSummary summary = prompt.summary();
    rt::ResolvedRequestOptions request;
    request.execution.sampling.p_less         = true;
    request.execution.sampling.temperature    = 1.5F;
    request.execution.requested_output_tokens = 20000;
    request.output.thinking_token_budget      = thinking_budget;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    const ninfer::CancellationView cancel(
        [deadline] { return std::chrono::steady_clock::now() >= deadline; });
    Outcome outcome;
    try {
        auto submission = executor.submit(std::move(prompt), summary, 0.0, std::move(request),
                                          ninfer::OutputDelivery::TerminalOnly);
        outcome.result  = submission.wait(nullptr, cancel);
    } catch (const ninfer::RequestError& error) {
        outcome.error                  = error.what();
        outcome.result.reasoning_limit = error.reasoning_limit();
    } catch (const std::exception& error) { outcome.error = error.what(); }
    return outcome;
}

// The retry prompt the executor must prefill: the original prompt spliced with the feedback.
Tokens expected_retry(const ds::Frontend& frontend, const ninfer::PromptInput& input,
                      std::span<const ninfer::ToolCall> calls,
                      ninfer::runtime::GenerationRecoveryNotice notice, bool thinking) {
    const ds::PreparedPrompt prompt = frontend.prepare(input);
    const auto context              = ninfer::runtime::GenerationRecoveryContext::analyze(input);
    const std::optional<ds::PreparedPrompt> spliced = frontend.splice_recovery_prompt(
        Tokens(prompt.token_ids().begin(), prompt.token_ids().end()), input,
        context->recovery_insert(calls, 1, notice), context, thinking);
    if (!spliced) { throw std::logic_error("the expected retry prompt does not splice"); }
    return Tokens(spliced->token_ids().begin(), spliced->token_ids().end());
}

void require_retry(const ScriptProgram& program, const Tokens& expected, const std::string& label,
                   bool rewrote_history = false) {
    check(program.prefilled.size() == 2, label + ": one retry prefill");
    if (program.prefilled.size() != 2) { return; }
    check(program.prefilled[1] == expected,
          label + ": the retry prompt is the original spliced with the feedback");
    const auto expected_reuse = rewrote_history ? 0 : program.prefilled[0].size() - 1;
    check(program.reused[1] == expected_reuse,
          label + ": the retry resumes only at a matching checkpoint (reused " +
              std::to_string(program.reused[1]) + " of " +
              std::to_string(program.prefilled[0].size()) + ")");
}

void duplicate_tool_call(const ds::Frontend& frontend, const fi::Tokenizer& tokenizer) {
    std::string thought;
    for (int word = 0; word < 70; ++word) { thought += "step" + std::to_string(word) + " "; }
    thought += "so read the file again.";
    const std::string arguments = R"({"limit": 40, "path": "src/main.cpp"})";
    ninfer::PromptInput input;
    input.messages.push_back(text_message(ninfer::ChatRole::User, "Fix the build."));
    for (const char* id : {"c1", "c2"}) {
        ninfer::ChatMessage turn;
        turn.role              = ninfer::ChatRole::Assistant;
        turn.reasoning_content = thought;
        turn.tool_calls.push_back(
            ninfer::ToolCall{.id = id, .name = "read_file", .arguments_json = arguments});
        input.messages.push_back(std::move(turn));
        ninfer::ChatMessage result = text_message(ninfer::ChatRole::Tool, "int main() {}");
        result.tool_call_id        = id;
        input.messages.push_back(std::move(result));
    }
    input.options.tool_jsons = {
        R"({"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer","minimum":1}},"required":["path"]}}})"};
    const std::string call =
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read_file\">\n"
        "<｜DSML｜ parameter name=\"limit\" string=\"false\">40</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"path\" string=\"true\">src/main.cpp</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>";

    ScriptProgram program;
    program.attempts = {
        concat({tokenizer.encode_trusted(thought), Tokens{fi::kThinkCloseToken},
                tokenizer.encode_trusted(call), Tokens{fi::kEosToken}}),
        concat({tokenizer.encode_trusted("Use the result."), Tokens{fi::kThinkCloseToken},
                tokenizer.encode_trusted("Done."), Tokens{fi::kEosToken}})};
    const auto thought_tokens =
        static_cast<std::uint32_t>(tokenizer.encode_trusted(thought).size());
    const Outcome outcome =
        run(frontend, program, input, rt::ReasoningLimitAction::Close, thought_tokens + 1);
    const ninfer::GenerationResult& result = outcome.result;
    check(outcome.error.empty(), "duplicate tool call: request failed: " + outcome.error);
    check(result.finish_reason == ninfer::FinishReason::StopToken && result.content == "Done." &&
              result.tool_calls.empty() && result.recovery.attempts == 1 &&
              result.recovery.discarded_tool_calls == 1,
          "duplicate tool call: the repeated call is withheld and the retry answers ('" +
              result.content + "', " + std::to_string(result.recovery.attempts) + " attempts)");
    const ninfer::ToolCall repeated{.id = {}, .name = "read_file", .arguments_json = arguments};
    require_retry(program,
                  expected_retry(frontend, input, std::span(&repeated, 1),
                                 ninfer::runtime::GenerationRecoveryNotice::RepeatedReasoning,
                                 true),
                  "duplicate tool call", true);

    ScriptProgram capped;
    capped.attempts = program.attempts;
    const auto rejected =
        run(frontend, capped, input, rt::ReasoningLimitAction::Close, thought_tokens);
    check(rejected.error.find("clean retry is disabled by the reasoning limit") !=
                  std::string::npos &&
              rejected.result.reasoning_limit.forced_closes == 1 && capped.prefilled.size() == 1,
          "duplicate tool call after a forced close is rejected without another prefill");
}

ninfer::PromptInput thinking_question() {
    ninfer::PromptInput input;
    input.messages.push_back(text_message(ninfer::ChatRole::User, "Which is larger, 3 or 4?"));
    return input;
}

void repeated_reasoning(const ds::Frontend& frontend, const fi::Tokenizer& tokenizer) {
    // A 300-token passage of ordinary vocabulary tokens, looped twenty times: the detector proves
    // the loop before the attempt runs out.
    Tokens passage;
    for (TokenId token = 1000; token < 1300; ++token) { passage.push_back(token); }
    Tokens loop;
    for (int copy = 0; copy < 20; ++copy) {
        loop.insert(loop.end(), passage.begin(), passage.end());
    }
    ScriptProgram program;
    program.attempts = {loop,
                        concat({tokenizer.encode_trusted("Four."), Tokens{fi::kThinkCloseToken},
                                tokenizer.encode_trusted("4"), Tokens{fi::kEosToken}})};
    const ninfer::PromptInput input = thinking_question();
    const Outcome outcome = run(frontend, program, input, rt::ReasoningLimitAction::Close, 8192);
    const ninfer::GenerationResult& result = outcome.result;
    check(outcome.error.empty(), "repeated reasoning: request failed: " + outcome.error);
    check(result.finish_reason == ninfer::FinishReason::StopToken && result.content == "4" &&
              result.recovery.attempts == 1 && result.recovery.discarded_reasoning_tokens >= 4096 &&
              result.recovery.discarded_reasoning_tokens < loop.size() &&
              result.reasoning_limit.used_tokens == tokenizer.encode_trusted("Four.").size() &&
              result.reasoning_tokens >=
                  result.reasoning_limit.used_tokens + result.recovery.discarded_reasoning_tokens,
          "repeated reasoning: the proven loop is retried and the retry answers (discarded " +
              std::to_string(result.recovery.discarded_reasoning_tokens) + ")");
    require_retry(program,
                  expected_retry(frontend, input, {},
                                 ninfer::runtime::GenerationRecoveryNotice::RepeatedReasoning,
                                 true),
                  "repeated reasoning");
    // Gated on while each attempt reasons, off once the retry's close ends reasoning.
    check(!program.cycle_gates.empty() && program.cycle_gates.front() &&
              !program.cycle_gates.back(),
          "repeated reasoning: the cycle exit is armed in reasoning only");
}

void reasoning_limit(const ds::Frontend& frontend, const fi::Tokenizer& tokenizer) {
    ScriptProgram program;
    program.attempts = {tokenizer.encode_trusted("step0 step1 step2 step3 step4"),
                        concat({tokenizer.encode_trusted("Four."), Tokens{fi::kEosToken}})};
    const ninfer::PromptInput input = thinking_question();
    const Outcome outcome =
        run(frontend, program, input, rt::ReasoningLimitAction::Retry, std::uint32_t{3});
    const ninfer::GenerationResult& result = outcome.result;
    check(outcome.error.empty(), "reasoning limit: request failed: " + outcome.error);
    check(result.finish_reason == ninfer::FinishReason::StopToken && result.content == "Four." &&
              result.recovery.attempts == 1 && result.reasoning_limit.retries == 1 &&
              result.reasoning_limit.used_tokens == 0 && result.reasoning_limit.limit_reached &&
              result.reasoning_tokens == 3,
          "reasoning limit: the budget retries once without reasoning ('" + result.content +
              "', used " + std::to_string(result.reasoning_limit.used_tokens) + ")");
    require_retry(program,
                  expected_retry(frontend, input, {},
                                 ninfer::runtime::GenerationRecoveryNotice::ReasoningLimit, false),
                  "reasoning limit");
}

} // namespace

int main() {
    const auto tokenizer = load_deepseek_tokenizer();
    if (tokenizer == nullptr) { return kSkipExitCode; }
    const ninfer::artifact::Reader reader(std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS"));
    const auto bytes = reader.payload("frontend/bpe_vocabulary.json").data;
    const ds::Frontend frontend(
        std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
    duplicate_tool_call(frontend, *tokenizer);
    repeated_reasoning(frontend, *tokenizer);
    reasoning_limit(frontend, *tokenizer);
    if (failures == 0) { std::cout << "PASS\n"; }
    return failures == 0 ? 0 : 1;
}
