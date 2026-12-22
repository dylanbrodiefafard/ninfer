// Generation recovery of deepseek-v4.1-flash/gsq-rco-coder through the Engine's ConcurrentExecutor,
// with the real DeepSeek frontend and a scripted Program that publishes forced token
// sequences, so each trigger is deterministic:
//
//   - duplicate tool call: a conversation whose last two rounds repeat one DSML call with the same
//     result; the first attempt repeats the call and its reasoning, is withheld, and the retry,
//     prefilled from the retained lane's turn checkpoint, answers;
//   - repeated reasoning: the first attempt loops a 300-token passage until the detector proves
//     the loop (three occurrences, 4,096 repeated tokens); the retry answers;
//   - reasoning limit (ReasoningLimitAction::Retry): the first attempt uses up a three-token budget
//     and the retry runs without reasoning;
//   - invalid DSML arguments: a deferred rejection retries from an exact continuation; repeated
//     invalid arguments exhaust the allowance, but a framing mismatch never retries;
//   - content close: with thinking off and tools, the first reasoning close in the answer text is
//     hidden, and the text after it is published only with a call. The next turn, whose history
//     lacks the close, resumes at the turn checkpoint.
//
// Each retry prompt must equal Frontend::splice_recovery_prompt of the original prompt with the
// cause's feedback, resume at the turn checkpoint (the prompt's turn frontier), and the cycle exit
// must be armed exactly while the request reasons. The script uses the real tokenizer, read
// from NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS, and does not bind a device.

#include "answer_cycle_probes.h"
#include "vocabulary.h"

#include "runtime/engine/concurrent_executor.h"
#include "runtime/kv_tiers/kv_disk_snapshot.h"
#include "runtime/kv_tiers/kv_ram_snapshot.h"
#include "serve/anthropic_schema.h"
#include "serve/openai_schema.h"
#include "targets/qwen3_6/impl/runtime/kv_gpu_snapshot.h"

#include <ninfer/targets/deepseek_v4_1_flash/frontend.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <latch>
#include <numeric>
#include <optional>
#include <semaphore>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace ds = ninfer::targets::deepseek_v4_1_flash;
namespace fi = ds::frontend_internal;
namespace rt = ninfer::runtime;
using ninfer::TokenId;
using Tokens = std::vector<TokenId>;

constexpr std::uint32_t kPageTokens      = 64;
constexpr std::uint32_t kContextCapacity = 32768;

// Long-lived pressure-test rows need no particular text, but must not simulate a stalled model.
constexpr TokenId advancing_token(std::size_t index) { return 256 + static_cast<TokenId>(index); }

constexpr std::uint32_t pages_for(std::uint32_t positions) noexcept {
    return (positions + kPageTokens - 1) / kPageTokens;
}

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

Tokens concat(std::initializer_list<Tokens> parts) {
    Tokens out;
    for (const Tokens& part : parts) { out.insert(out.end(), part.begin(), part.end()); }
    return out;
}

struct ScriptPlan {
    rt::RequestPlanSummary fields;
    bool reuse       = false;
    bool cache_write = true;
    Tokens suppressed;
    std::uint64_t seed = 0;

    [[nodiscard]] const rt::RequestPlanSummary& summary() const noexcept { return fields; }
};

[[noreturn]] void absent(std::string_view feature) {
    throw std::logic_error("scripted program has no " + std::string(feature));
}

/**
 * Lanes that publish attempt k's scripted tokens (the k-th prefill's first sampled token, then
 * one per decode round except at a scheduled verification). It retains the prompt and every
 * published token but the last, with a turn checkpoint at the last prompt's turn frontier; a
 * prompt extending the frontier or the checkpoint continues the lane there. Sampling is
 * keyed by seed and position: a prompt that ends inside an earlier attempt of the same seed draws
 * the rest of that attempt again instead of its own script.
 */
class ScriptProgram {
public:
    static constexpr bool isolate_edited_tool_retries = true;
    std::uint32_t lane_count                          = 1;
    std::uint32_t kv_pages                            = 1;
    bool paged_context                                = false;
    bool enforce_suppression                          = false;
    std::uint32_t context_capacity                    = kContextCapacity;
    std::vector<Tokens> attempts;
    std::vector<std::vector<std::size_t>> exclusions;
    std::binary_semaphore* first_reasoning_gate = nullptr;
    // A row-local sampling failure after the specified number of committed tokens in its script.
    std::optional<std::pair<std::size_t, std::size_t>> sampling_failure;
    // A round whose expert helper returned damaged data, at this script and cursor; cursor 0 is the
    // prefill.
    std::optional<std::pair<std::size_t, std::size_t>> helper_data_fault;
    std::atomic<std::uint32_t> tier_shutdowns{0};
    enum class CompletionFailure { None, Assembly, Retirement };
    CompletionFailure completion_failure = CompletionFailure::None;
    std::vector<std::uint32_t> prefill_lanes;
    // Returns the first step of a prompt at Shared pace without tokens, and records the decode
    // rounds that ran before the next one.
    bool first_step_waits                  = false;
    std::uint32_t kept_prefix_measurements = 0;
    std::optional<std::uint32_t> waiting_since;
    std::vector<std::uint32_t> rounds_waited;
    // Decode rounds since a prompt began to wait, when another prompt completed its prefill.
    std::optional<std::uint32_t> short_prefill_round;
    std::latch* submissions             = nullptr;
    std::latch* retry_prefill_gate      = nullptr;
    std::latch* completing_prefill_gate = nullptr;
    std::atomic<bool> completing_prefill{false};
    std::uint32_t cancelled_completion_reuse = 0;
    std::uint32_t resolved_prefill_samples   = 0;
    std::latch* rejected_retry_gate          = nullptr;
    std::atomic<bool> settling_rejected_retry{false};
    // Holds `rejected_retry_gate` at this settled script/cursor instead of at a rejected retry.
    std::optional<std::pair<std::size_t, std::size_t>> settlement_gate_at;
    // Holds it inside the round that decodes at this script/cursor.
    std::optional<std::pair<std::size_t, std::size_t>> round_gate_at;
    // At this script/cursor, sample up to four tokens per row.
    std::optional<std::pair<std::size_t, std::size_t>> verification;
    bool peer_settled_with_aborted_row = false;

    // Every prefilled prompt, its turn frontier, its reused prefix length and its output allowance.
    std::vector<Tokens> prefilled;
    std::vector<std::uint32_t> turn_frontiers;
    std::vector<Tokens> prefill_suppressed;
    std::vector<std::uint64_t> prefill_seeds;
    bool scored           = false;
    bool scored_reasoning = false;
    bool allow_reuse      = true;
    bool disposable       = false;
    // Verify every round at full width, as a drafting lane does.
    bool speculative = false;
    std::vector<std::uint32_t> reused;
    std::vector<std::uint32_t> prefill_output_tokens;
    std::vector<bool> prefill_cache_writes;
    // Every cycle-exit gate the executor set.
    std::vector<bool> cycle_gates;

    struct RamProbe {
        // The test controls the copy fence independently of the peer's decode rounds.
        std::atomic<bool> peer_submitted{false}, finish_peer{false}, capture_ready{false};
        std::atomic<bool> peer_decoding{false};
        std::atomic<std::uint32_t> captures{0}, polls{0};
        std::atomic<bool> released_while_reading{false};
        std::optional<std::uint32_t> capture_lane;
        std::size_t peer_script = 1;
        Tokens older_prefix;
        std::uint32_t restores  = 0;
        bool old_entry_live     = true;
        bool restore_stale_once = false;

        struct Entry {
            std::uint64_t id;
            Tokens prefix;
        };

        // A two-entry RAM-only FIFO with no spill destination.
        std::vector<Entry> entries;
    };

    RamProbe* ram = nullptr;

    [[nodiscard]] bool chunked_execution_enabled() const noexcept { return false; }

    [[nodiscard]] rt::AdmissionResources admission_capacity() const noexcept {
        return {lane_count, kv_pages, 0};
    }

    [[nodiscard]] ScriptPlan plan_request_base(const ds::PreparedPrompt& prompt,
                                               const rt::ResolvedExecutionOptions& options) const {
        ScriptPlan plan;
        rt::RequestPlanSummary& fields = plan.fields;
        fields.prompt_tokens           = static_cast<std::uint32_t>(prompt.token_ids().size());
        fields.requested_output_tokens = options.requested_output_tokens;
        const auto capacity_output     = context_capacity - fields.prompt_tokens + 1;
        fields.effective_output_tokens = std::min(options.requested_output_tokens, capacity_output);
        fields.effective_limit_reason  = options.requested_output_tokens <= capacity_output
                                             ? ninfer::FinishReason::OutputLimit
                                             : ninfer::FinishReason::ContextCapacity;
        // Pressure scripts use one slot per retained image. The page-growth cases use the
        // DeepSeek completion geometry, in which the last generated token is not appended.
        const auto pages =
            paged_context
                ? pages_for(fields.prompt_tokens + std::max(fields.effective_output_tokens, 1U) - 1)
                : (options.requested_output_tokens > 20000 ? 2U : 1U);
        fields.lifetime_admission   = {1, pages, 0};
        fields.admission            = fields.lifetime_admission;
        fields.window_output_tokens = options.requested_output_tokens;
        fields.transient_alignment  = 1;
        const auto recovery         = prompt.generation_recovery_context();
        fields.service_work_quanta  = (1ULL + options.requested_output_tokens) *
                                      (1 + (recovery ? recovery->attempt_bound() : 0));
        plan.reuse                  = options.allow_prefix_reuse && !options.force_cold_prefill;
        plan.cache_write            = options.cache_write;
        const auto suppressed =
            std::span(options.suppressed_token_ids).first(options.suppressed_token_count);
        plan.suppressed.assign(suppressed.begin(), suppressed.end());
        plan.seed = options.sampling.seed;
        return plan;
    }

    [[nodiscard]] ScriptPlan plan_request_for_lane(std::uint32_t lane,
                                                   const ds::PreparedPrompt& prompt,
                                                   const ScriptPlan& base) const {
        ScriptPlan plan   = base;
        const auto& state = states_.at(lane);
        if (!state.retained || !base.reuse) { return plan; }
        const std::span<const TokenId> incoming = prompt.token_ids();
        const auto extends                      = [&](std::size_t frontier) {
            return frontier > 0 && incoming.size() > frontier &&
                   std::equal(state.tokens.begin(),
                              state.tokens.begin() + static_cast<std::ptrdiff_t>(frontier),
                              incoming.begin());
        };
        std::size_t frontier = state.tokens.size();
        auto path            = ninfer::PrefixReusePath::AppendAtFrontier;
        if ((prompt.recovery_splice() || !extends(frontier)) && extends(state.checkpoint)) {
            frontier = state.checkpoint;
            path     = ninfer::PrefixReusePath::RestoreTurnCheckpoint;
        } else if (!extends(frontier)) {
            return plan;
        }
        plan.fields.reusable_prompt_tokens = static_cast<std::uint32_t>(frontier);
        plan.fields.reuse_source           = ninfer::PrefixReuseSource::VramResident;
        plan.fields.disk_reuse_path        = path;
        return plan;
    }

    // Stands for the target's measurement: 100 plus the times it has run.
    [[nodiscard]] std::uint32_t longest_kept_prefix(const ds::PreparedPrompt&) {
        return 100 + ++kept_prefix_measurements;
    }

    [[nodiscard]] ScriptPlan plan_ram_reuse(const ds::PreparedPrompt& prompt,
                                            const ScriptPlan& base) const {
        auto plan = base;
        if (!ram || !base.reuse) { return plan; }
        const auto match = [&](std::uint64_t id, std::span<const TokenId> prefix) {
            if (prefix.size() > plan.fields.reusable_prompt_tokens &&
                prompt.token_ids().size() > prefix.size() &&
                std::ranges::equal(prefix, prompt.token_ids().first(prefix.size()))) {
                plan.fields.reuse_source           = ninfer::PrefixReuseSource::HostRam;
                plan.fields.ram_entry_id           = id;
                plan.fields.reusable_prompt_tokens = static_cast<std::uint32_t>(prefix.size());
            }
        };
        if (ram->capture_lane && ram->old_entry_live) { match(1, ram->older_prefix); }
        for (const auto& entry : ram->entries) { match(entry.id, entry.prefix); }
        return plan;
    }

    [[nodiscard]] ScriptPlan plan_disk_reuse(const ds::PreparedPrompt&,
                                             const ScriptPlan& base) const {
        return base;
    }

    [[nodiscard]] bool can_admit_lane(std::uint32_t lane, const ScriptPlan& plan) const noexcept {
        const auto& state = states_.at(lane);
        return (!state.open ||
                (state.retained && plan.cache_write && plan.fields.reusable_prompt_tokens != 0)) &&
               kv_fits_after_releasing(lane, plan.fields.admission, {});
    }

    [[nodiscard]] bool
    can_admit_lane_after_releasing(std::uint32_t lane, const ScriptPlan& plan,
                                   std::span<const std::uint32_t> victims) const noexcept {
        return kv_fits_after_releasing(lane, plan.fields.admission, victims);
    }

    [[nodiscard]] bool can_admit_lane_after_retained_eviction(std::uint32_t lane,
                                                              const ScriptPlan& plan) const {
        std::array<std::uint32_t, kLanes - 1> victims{};
        std::size_t count = 0;
        for (std::uint32_t other = 0; other < lane_count; ++other) {
            if (other != lane && has_retained_lane(other)) { victims[count++] = other; }
        }
        return can_admit_lane_after_releasing(lane, plan, std::span(victims).first(count));
    }

    [[nodiscard]] bool
    kv_fits_after_releasing(std::uint32_t lane, const rt::AdmissionResources& need,
                            std::span<const std::uint32_t> victims) const noexcept {
        std::uint32_t used = 0;
        for (std::uint32_t other = 0; other < lane_count; ++other) {
            if (other != lane && std::ranges::find(victims, other) == victims.end()) {
                used += states_.at(other).reserved_pages;
            }
        }
        return used + need.main_kv_pages <= kv_pages;
    }

    // As in the EngineProgram: every VRAM reuse of the retained lane extends its last prompt.
    [[nodiscard]] bool retained_lane_extended_by(std::uint32_t lane,
                                                 const ScriptPlan& plan) const noexcept {
        return states_.at(lane).retained &&
               plan.fields.reuse_source == ninfer::PrefixReuseSource::VramResident &&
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
    start_prefill_lane(std::uint32_t lane, const ds::PreparedPrompt& prompt, const ScriptPlan& plan,
                       rt::TransientRegion, rt::PrefillPace pace,
                       const ds::OutputSession* = nullptr) {
        if (submissions != nullptr) { submissions->wait(); }
        auto& state               = states_.at(lane);
        const std::uint32_t reuse = plan.fields.reusable_prompt_tokens;
        if (reuse != 0 && !state.retained) {
            throw std::logic_error("scripted program: a reuse plan without a retained lane");
        }
        if (!kv_fits_after_releasing(lane, plan.fields.admission, {})) {
            throw std::logic_error("scripted program: prefill exceeds the physical KV pool");
        }
        if (prefilled.size() >= attempts.size()) {
            throw std::logic_error("scripted program: no script for another attempt");
        }
        state.prompt.assign(prompt.token_ids().begin(), prompt.token_ids().end());
        state.script = prefilled.size();
        if (helper_data_fault == std::pair{state.script, std::size_t{0}}) {
            throw rt::ExpertHelperDataFault("scripted damaged prefill partial");
        }
        if (state.script == 1 && retry_prefill_gate) { retry_prefill_gate->wait(); }
        for (std::size_t earlier = 0; earlier < prefilled.size(); ++earlier) {
            if (prefill_seeds[earlier] != plan.seed ||
                state.prompt.size() <= prefilled[earlier].size()) {
                continue;
            }
            const auto drawn = concat({prefilled[earlier], attempts[earlier]});
            if (drawn.size() > state.prompt.size() &&
                std::equal(state.prompt.begin(), state.prompt.end(), drawn.begin())) {
                attempts[state.script].assign(
                    drawn.begin() + static_cast<std::ptrdiff_t>(state.prompt.size()), drawn.end());
            }
        }
        prefill_seeds.push_back(plan.seed);
        prefilled.push_back(state.prompt);
        turn_frontiers.push_back(prompt.turn_frontier());
        reused.push_back(reuse);
        prefill_output_tokens.push_back(plan.fields.effective_output_tokens);
        prefill_cache_writes.push_back(plan.cache_write);
        prefill_suppressed.push_back(plan.suppressed);
        prefill_lanes.push_back(lane);
        if (ram && lane == ram->capture_lane && !ram->capture_ready.load()) {
            ram->released_while_reading.store(true);
        }
        state.open           = true;
        state.retained       = false;
        state.cache_write    = plan.cache_write;
        state.reserved_pages = plan.fields.admission.main_kv_pages;
        if (!plan.cache_write) {
            state.checkpoint = 0;
        } else if (!prompt.recovery_splice() ||
                   plan.fields.disk_reuse_path != ninfer::PrefixReusePath::RestoreTurnCheckpoint ||
                   plan.fields.reuse_source != ninfer::PrefixReuseSource::VramResident) {
            state.checkpoint = prompt.turn_frontier();
        }
        state.generated.clear();
        state.suppressed = plan.suppressed;
        state.cursor     = 0;
        rt::PrefillStepResult result;
        result.summary.prompt_tokens        = static_cast<std::uint32_t>(state.prompt.size());
        result.summary.reused_prompt_tokens = reuse;
        result.processed_prompt_tokens = static_cast<std::uint32_t>(state.prompt.size()) - reuse;
        result.complete                = true;
        result.host_input_consumed     = true;
        if (first_step_waits && pace == rt::PrefillPace::Shared) {
            waiting_since                  = decode_rounds;
            result.processed_prompt_tokens = 0;
            result.complete                = false;
            return result;
        }
        if (waiting_since) { short_prefill_round = decode_rounds - *waiting_since; }
        state.sampled.front() = next(state);
        result.round.tokens   = std::span(state.sampled).first(1);
        if (scored) { result.round.logprobs = scores(1); }
        if (state.script == 1 && completing_prefill_gate) {
            cancelled_completion_reuse = reuse;
            completing_prefill.store(true, std::memory_order_release);
            completing_prefill_gate->wait();
        }
        return result;
    }

    // Only the first step can wait; it completes the prompt.
    [[nodiscard]] rt::PrefillStepResult advance_prefill_lane(std::uint32_t lane, rt::PrefillPace) {
        if (!waiting_since) { absent("multi-step prefill"); }
        auto& state = states_.at(lane);
        rounds_waited.push_back(decode_rounds - *waiting_since);
        waiting_since.reset();
        rt::PrefillStepResult result;
        result.summary.prompt_tokens   = static_cast<std::uint32_t>(state.prompt.size());
        result.processed_prompt_tokens = result.summary.prompt_tokens;
        result.complete                = true;
        state.sampled.front()          = next(state);
        result.round.tokens            = std::span(state.sampled).first(1);
        return result;
    }

    [[nodiscard]] std::uint32_t prefill_remaining_tokens(std::uint32_t lane) const {
        return waiting_since ? static_cast<std::uint32_t>(states_.at(lane).prompt.size()) : 0;
    }

    [[nodiscard]] bool prefill_suspendable(std::uint32_t) const noexcept {
        return waiting_since.has_value();
    }

    void resume_prefill_lane(std::uint32_t) const {
        if (!waiting_since) { absent("prefill suspension"); }
    }

    [[nodiscard]] bool prefill_mixable(std::uint32_t) const noexcept { return false; }

    [[nodiscard]] rt::MixedGeneratedRound
    decode_batch_with_prefill(std::span<const std::uint32_t>, std::span<const rt::RoundBudget>,
                              std::uint32_t) {
        absent("mixed prefill");
    }

    [[nodiscard]] rt::BatchedGeneratedRound decode_batch(std::span<const std::uint32_t> lanes,
                                                         std::span<const rt::RoundBudget> budgets) {
        rt::BatchedGeneratedRound round;
        const std::uint32_t steps = recheck_steps;
        if (steps != std::exchange(steps_at_last_round, steps)) { ++rechecked_rounds; }
        ++decode_rounds;
        const bool verify = speculative || std::ranges::any_of(lanes, [&](std::uint32_t lane) {
                                const auto& state = states_.at(lane);
                                return verification == std::pair{state.script, state.cursor};
                            });
        round.row_stride  = verify ? kVerifyWidth : 1;
        round.tokens      = std::span(sampled_).first(lanes.size() * round.row_stride);
        if (scored) { round.logprobs = scores(round.tokens.size()); }
        if (verify) { round.row_counts = std::span(row_counts_).first(lanes.size()); }
        verifying_ = verify;
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            auto& state = states_.at(lanes[row]);
            if (!state.open || state.retained) {
                throw std::logic_error("scripted program: decode of a lane that is not decoding");
            }
            if (round_gate_at == std::pair{state.script, state.cursor}) {
                settling_rejected_retry.store(true, std::memory_order_release);
                rejected_retry_gate->wait();
            }
            if (first_reasoning_gate && state.script == 0 && state.cursor == 1 &&
                !first_reasoning_gate->try_acquire_for(std::chrono::seconds(5))) {
                throw std::runtime_error("first reasoning delta did not arrive before decode");
            }
            if (helper_data_fault == std::pair{state.script, state.cursor}) {
                throw rt::ExpertHelperDataFault("scripted damaged partial");
            }
            if (sampling_failure == std::pair{state.script, state.cursor}) {
                round.row_errors[row] = std::make_exception_ptr(ninfer::RequestError(
                    ninfer::RequestErrorKind::InvalidOutputConstraint, "scripted sampling error"));
                continue;
            }
            if (ram && state.script == 0 && !ram->peer_submitted.load()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            if (ram && state.script == ram->peer_script) {
                ram->peer_decoding.store(true);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                // Keep the independent peer making progress while its test fence is held.
                // Its content is not part of the pressure scenario.
                state.sampled.front() = ram->finish_peer.load()
                                            ? fi::kEosToken
                                            : advancing_token(state.generated.size());
                row_counts_[row]      = 1;
            } else {
                const auto licensed = std::min<std::size_t>(
                    {round.row_stride, budgets[row].generated_tokens_remaining,
                     attempts.at(state.script).size() - state.cursor});
                for (std::size_t i = 0; i < licensed; ++i) { state.sampled[i] = next(state); }
                row_counts_[row] = static_cast<std::int32_t>(licensed);
            }
            std::ranges::copy(std::span(state.sampled).first(round.row_stride),
                              sampled_.begin() +
                                  static_cast<std::ptrdiff_t>(row * round.row_stride));
            if (state.script < exclusions.size()) {
                const auto& armed           = exclusions[state.script];
                round.cycle_exclusions[row] = std::ranges::find(armed, state.cursor) != armed.end();
            }
        }
        return round;
    }

    void resolve_prefill_lane(std::uint32_t lane, bool terminal) {
        ++resolved_prefill_samples;
        resolve(lane, 1, terminal);
    }

    void cancel_prefill_lane(std::uint32_t lane) {
        if (completing_prefill_gate && cancelled_completion_reuse != 0) {
            auto& state = states_.at(lane);
            state.tokens.resize(cancelled_completion_reuse);
            state.checkpoint = cancelled_completion_reuse;
            state.retained   = true;
            return;
        }
        abort_lane(lane);
    }

    void resolve_pending_batch(std::span<const std::uint32_t> lanes,
                               std::span<const std::uint32_t> accepted,
                               std::span<const std::uint8_t> terminal,
                               std::span<const std::uint8_t>, std::span<const std::uint8_t> = {}) {
        if (verifying_ && lanes.size() == 2) {
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                peer_settled_with_aborted_row |= row_counts_[row] == kVerifyWidth &&
                                                 accepted[row] == 0 && terminal[row] == 0 &&
                                                 accepted[1 - row] == kVerifyWidth;
            }
        }
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const auto& state = states_[lanes[row]];
            const bool gated  = settlement_gate_at
                                    ? settlement_gate_at == std::pair{state.script, state.cursor}
                                    : state.script == 1 && accepted[row] == 0;
            if (rejected_retry_gate && gated && !terminal[row]) {
                settling_rejected_retry.store(true, std::memory_order_release);
                rejected_retry_gate->wait();
            }
            if (verifying_) {
                // The next round starts at the first token that did not survive settlement.
                states_[lanes[row]].cursor -=
                    static_cast<std::size_t>(row_counts_[row]) - accepted[row];
            }
            resolve(lanes[row], accepted[row], terminal[row] != 0);
        }
    }

    [[nodiscard]] ninfer::ToolTokenSource
    tool_token_source(std::uint32_t /*lane*/, std::uint32_t index, std::uint32_t stride) const {
        if (stride == 1) { return ninfer::ToolTokenSource::Decode; }
        return index + 1 == stride ? ninfer::ToolTokenSource::Bonus
                                   : ninfer::ToolTokenSource::Draft;
    }

    void set_suppressed_tokens_lane(std::uint32_t lane, std::span<const TokenId> tokens) {
        states_.at(lane).suppressed.assign(tokens.begin(), tokens.end());
    }

    void clear_suppressed_tokens_lane(std::uint32_t lane) { states_.at(lane).suppressed.clear(); }

    void set_typical_cycle_reasoning_lane(std::uint32_t, bool enabled) {
        cycle_gates.push_back(enabled);
    }

    void abort_lane(std::uint32_t lane) noexcept {
        if (ram && lane == ram->capture_lane && !ram->capture_ready.load()) {
            ram->released_while_reading.store(true);
        }
        states_.at(lane) = {};
    }

    [[nodiscard]] bool retain_reusable_lane(std::uint32_t lane) {
        auto& state = states_.at(lane);
        if (state.retained) { return true; }
        if (!state.open || state.generated.empty()) { return false; }
        state.tokens = state.prompt;
        state.tokens.insert(state.tokens.end(), state.generated.begin(), state.generated.end() - 1);
        state.retained = true;
        state.reserved_pages =
            paged_context ? pages_for(static_cast<std::uint32_t>(state.tokens.size())) : 1;
        return true;
    }

    [[nodiscard]] bool copy_reusable_prompt(std::uint32_t lane, std::uint32_t prompt_tokens,
                                            std::vector<TokenId>& tokens,
                                            std::uint32_t& rewrite_frontier) const {
        tokens.clear();
        rewrite_frontier  = 0;
        const auto& state = states_.at(lane);
        if (!state.open) { return false; }
        const auto& ledger = state.retained ? state.tokens : state.prompt;
        if (ledger.size() < prompt_tokens) { return false; }
        tokens.assign(ledger.begin(), ledger.begin() + prompt_tokens);
        rewrite_frontier = static_cast<std::uint32_t>(state.checkpoint);
        return true;
    }

    [[nodiscard]] bool revert_cancelled_prefill_lane(std::uint32_t) { return false; }

    [[nodiscard]] bool has_retained_lane(std::uint32_t lane) const noexcept {
        return states_.at(lane).retained;
    }

    [[nodiscard]] bool retained_lane_cache_writable(std::uint32_t lane) const noexcept {
        return has_retained_lane(lane) && states_.at(lane).cache_write;
    }

    [[nodiscard]] bool retained_lane_precedes(std::uint32_t, std::uint32_t) const noexcept {
        return false;
    }

    void fork_retained_lane(std::uint32_t destination, std::uint32_t source,
                            const ScriptPlan& plan) {
        if (source == destination || !has_retained_lane(source) || states_.at(destination).open ||
            plan.fields.reusable_prompt_tokens == 0) {
            throw std::logic_error("scripted program: invalid retained fork");
        }
        states_[destination]             = states_[source];
        states_[destination].cache_write = plan.cache_write;
    }

    void retarget_plan_to_ram(ScriptPlan&, std::uint64_t) { absent("a RAM tier"); }

    [[nodiscard]] bool preserve_retained_lane(std::uint32_t, std::uint64_t&, bool, bool&,
                                              std::span<const std::uint64_t>) {
        absent("a RAM tier");
    }

    void evict_retained_lane(std::uint32_t lane) {
        if (has_retained_lane(lane)) { abort_lane(lane); }
    }

    void mark_turn_closed(std::uint32_t) noexcept {}

    [[nodiscard]] bool capture_retained_lane(std::uint32_t lane, std::uint64_t* id = nullptr,
                                             bool = true, bool* = nullptr,
                                             std::span<const std::uint64_t> keep = {}) {
        if (!ram || !retained_lane_cache_writable(lane)) { return false; }
        if (ram->entries.size() == 2) {
            const auto victim = std::ranges::find_if(ram->entries, [&](const auto& entry) {
                return std::ranges::find(keep, entry.id) == keep.end();
            });
            if (victim == ram->entries.end()) { return false; }
            ram->entries.erase(victim);
        }
        if (!ram->capture_lane) { ram->capture_lane = lane; }
        const auto entry_id = 1 + static_cast<std::uint64_t>(++ram->captures);
        const auto& state   = states_.at(lane);
        ram->entries.push_back(
            {entry_id, Tokens(state.prompt.begin(), state.prompt.begin() + state.checkpoint)});
        if (id) { *id = entry_id; }
        return true;
    }

    void restore_ram_entry(std::uint32_t lane, std::uint64_t id, const ScriptPlan&) {
        if (!has_ram_entry(id)) { absent("the RAM restore entry"); }
        ++ram->restores;
        if (std::exchange(ram->restore_stale_once, false)) {
            throw rt::CacheRestoreFailure("scripted stale plan",
                                          rt::CacheRestoreFailureKind::StalePlan);
        }
        states_.at(lane).retained = true;
    }

    void restore_disk_entry(std::uint32_t, std::uint64_t, const ScriptPlan&) {
        absent("a disk tier");
    }

    [[nodiscard]] bool has_ram_entry(std::uint64_t id) const {
        return ram && (id == 1 ? ram->old_entry_live
                               : std::ranges::find(ram->entries, id, &RamProbe::Entry::id) !=
                                     ram->entries.end());
    }

    [[nodiscard]] bool ram_restore_ready(std::uint64_t) const { return true; }

    [[nodiscard]] bool disk_restore_ready(std::uint64_t) const { return true; }

    [[nodiscard]] bool kv_ram_reclaim_pending() const { return false; }

    void claim_ram_entry(std::uint64_t id) {
        if (!has_ram_entry(id)) { absent("the RAM restore entry"); }
    }

    void release_ram_entry(std::uint64_t) {}

    void finish_ram_restore(std::uint64_t id, rt::CacheReadIntent intent) {
        if (!has_ram_entry(id)) { absent("the RAM restore entry"); }
        if (intent == rt::CacheReadIntent::Consume) { discard_ram_capture(id); }
    }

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

    void discard_ram_capture(std::uint64_t id) {
        if (id == 1) {
            ram->old_entry_live = false;
        } else {
            std::erase_if(ram->entries, [id](const auto& entry) { return entry.id == id; });
        }
    }

    void shutdown_kv_tiers(const ninfer::LoadProgress& = {}) { ++tier_shutdowns; }

    // Rechecks of expert records: off, on, or finding a damaged one, at once or after two decode
    // rounds.
    enum class Recheck { Off, Clean, Damaged, DamagedUnderLoad };
    std::atomic<Recheck> recheck{Recheck::Off};
    std::atomic<std::uint32_t> recheck_steps{0};
    std::atomic<std::uint32_t> decode_rounds{0};
    // Decode rounds that started after a recheck since the round before.
    std::atomic<std::uint32_t> rechecked_rounds{0};
    std::uint32_t steps_at_last_round = 0;

    [[noreturn]] static ninfer::ScoreResult score(const ds::PreparedPrompt&, const ScriptPlan&,
                                                  rt::TransientRegion,
                                                  const ninfer::ScoreOptions& options) {
        if (options.schedule == ninfer::ScoreSchedule::Decode) {
            throw std::invalid_argument("scripted unsupported schedule");
        }
        throw rt::ExpertHelperDataFault("scripted damaged partial");
    }

    [[nodiscard]] std::optional<std::chrono::milliseconds> recheck_experts() {
        if (recheck == Recheck::Off) { return std::nullopt; }
        if (recheck == Recheck::Damaged ||
            (recheck == Recheck::DamagedUnderLoad && decode_rounds >= 2)) {
            throw rt::ExpertHelperDataFault("scripted damaged record");
        }
        ++recheck_steps;
        return std::chrono::milliseconds(1);
    }

    [[nodiscard]] std::vector<ninfer::ExpertHelperFaultStats> expert_helper_faults() const {
        return {{.card                = "0000:16:00.0",
                 .nonfinite_rounds    = helper_data_fault ? 1U : 0U,
                 .out_of_range_rounds = 0,
                 .damaged_records     = 0,
                 .transient_reads     = 0,
                 .rechecked_parts     = recheck_steps}};
    }

    void set_cache_idle(bool) {}

    [[nodiscard]] rt::kv_tiers::KvRamSnapshot kv_ram_snapshot() const noexcept { return {}; }

    [[nodiscard]] rt::kv_tiers::KvRamCopySeconds harvest_kv_ram_copy_seconds() { return {}; }

    [[nodiscard]] std::optional<rt::kv_tiers::KvDiskSnapshot> try_kv_disk_snapshot() const {
        return std::nullopt;
    }

    [[nodiscard]] rt::kv_tiers::KvDiskCopySeconds harvest_kv_disk_copy_seconds() { return {}; }

    [[nodiscard]] ninfer::targets::qwen3_6::detail::KvGpuSnapshot kv_gpu_snapshot() {
        if (std::exchange(fail_next_stats_snapshot_, false)) {
            throw std::runtime_error("scripted retirement error");
        }
        return {};
    }

    [[nodiscard]] bool kv_ram_copies_ready() const {
        if (!ram || !ram->capture_lane || ram->capture_ready.load()) { return true; }
        ++ram->polls;
        return false;
    }

    [[nodiscard]] bool kv_disk_copies_ready() const { return true; }

    [[nodiscard]] bool kv_disk_restore_failed() const { return false; }

    [[nodiscard]] bool kv_copies_ready() const { return kv_ram_copies_ready(); }

    void wait_kv_ram_copies_on_compute() {}

    void wait_kv_ram_copies() {
        if (!kv_ram_copies_ready()) { throw std::logic_error("unexpected blocking RAM wait"); }
    }

    void wait_kv_disk_copies() {}

    [[nodiscard]] std::uint64_t pending_disk_restore_ticket() const noexcept { return 0; }

    [[nodiscard]] std::uint64_t kv_ram_index_version() const noexcept {
        return ram ? 1 + ram->captures.load() : 1;
    }

    [[nodiscard]] std::uint64_t kv_disk_index_version() const { return 1; }

    void synchronize_all() {}

    [[nodiscard]] ninfer::GenerationTimings generation_timings_lane(std::uint32_t) const noexcept {
        return {};
    }

    [[nodiscard]] ninfer::SpeculativeStats speculative_stats_lane(std::uint32_t) const noexcept {
        return {};
    }

    [[nodiscard]] std::uint32_t captured_context_checkpoint_tokens_lane(std::uint32_t) {
        if (completion_failure == CompletionFailure::Assembly) {
            throw std::runtime_error("scripted result assembly error");
        }
        // Retirement refreshes runtime stats after unlinking the request from its lane.
        fail_next_stats_snapshot_ = completion_failure == CompletionFailure::Retirement;
        return 0;
    }

    [[nodiscard]] std::uint32_t
    restored_context_checkpoint_tokens_lane(std::uint32_t) const noexcept {
        return 0;
    }

    [[nodiscard]] ninfer::MemorySummary memory_summary() const noexcept { return {}; }

    void reset_memory_peaks() const noexcept {}

private:
    static constexpr std::uint32_t kVerifyWidth = 4;
    static constexpr std::size_t kLanes         = 4;

    [[nodiscard]] static rt::RoundLogprobs scores(std::size_t slots) {
        static constexpr std::array<float, kLanes * kVerifyWidth> values{};
        static constexpr std::array<TokenId, values.size() * ninfer::kMaximumTopLogprobs> ids{};
        static constexpr std::array<float, ids.size()> alternatives{};
        const auto top_slots = slots * ninfer::kMaximumTopLogprobs;
        return {std::span(values).first(slots), std::span(ids).first(top_slots),
                std::span(alternatives).first(top_slots)};
    }

    std::array<TokenId, kLanes * kVerifyWidth> sampled_{};
    std::array<std::int32_t, kLanes> row_counts_{};
    bool verifying_                = false;
    bool fail_next_stats_snapshot_ = false;

    struct Lane {
        Tokens prompt, generated, tokens;
        std::size_t checkpoint       = 0;
        std::size_t script           = 0;
        std::size_t cursor           = 0;
        std::uint32_t reserved_pages = 0;
        std::array<TokenId, kVerifyWidth> sampled{};
        Tokens suppressed;
        bool open        = false;
        bool retained    = false;
        bool cache_write = false;
    };

    // The attempt's next scripted token, held until the round resolves.
    const TokenId& next(Lane& state) {
        const auto& script = attempts.at(state.script);
        if (state.cursor >= script.size()) {
            throw std::logic_error("scripted program: the attempt's script ran out");
        }
        const auto& token = script[state.cursor++];
        if (enforce_suppression &&
            std::ranges::find(state.suppressed, token) != state.suppressed.end()) {
            throw std::logic_error("scripted program: next token is suppressed");
        }
        return token;
    }

    void resolve(std::uint32_t lane, std::uint32_t accepted, bool terminal) {
        auto& state = states_.at(lane);
        state.generated.insert(state.generated.end(), state.sampled.begin(),
                               state.sampled.begin() + accepted);
        if (terminal && !retain_reusable_lane(lane)) { abort_lane(lane); }
    }

    std::array<Lane, kLanes> states_{};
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

    // The scripted Program has no device work or device state.
    static void bind_worker_device(std::int32_t) noexcept {}
};

ninfer::ChatMessage text_message(ninfer::ChatRole role, std::string text) {
    ninfer::ChatMessage message;
    message.role = role;
    message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = std::move(text)});
    return message;
}

struct Outcome {
    ninfer::GenerationResult result;
    std::string error;
    std::optional<ninfer::RequestErrorKind> error_kind;
    std::vector<ninfer::RecoveryEvent> events;
    std::vector<ninfer::OutputDelta> deltas;
    std::uint32_t widest_decode_round_tokens = 0;
};

class RecoverySink final : public ninfer::OutputSink {
public:
    explicit RecoverySink(Outcome& outcome, std::binary_semaphore* first_reasoning_gate = nullptr)
        : outcome_(outcome), first_reasoning_gate_(first_reasoning_gate) {}

    void publish(ninfer::OutputDelta delta) override {
        if (first_reasoning_gate_ && delta.channel == ninfer::OutputChannel::Reasoning &&
            !delta.text.empty()) {
            std::exchange(first_reasoning_gate_, nullptr)->release();
        }
        outcome_.deltas.push_back(std::move(delta));
    }

    void recovery_event(const ninfer::RecoveryEvent& event) override {
        outcome_.events.push_back(event);
    }

private:
    Outcome& outcome_;
    std::binary_semaphore* first_reasoning_gate_;
};

enum class CancelRetry { No, Prefill, Settlement };

Outcome run(const ds::Frontend& frontend, ScriptProgram& program, const ninfer::PromptInput& input,
            rt::ReasoningLimitAction action, std::optional<std::uint32_t> thinking_budget = {},
            const ninfer::PromptInput* follow_up = nullptr, const ninfer::StopPolicy& stop = {},
            std::uint32_t output_tokens = 20000, CancelRetry cancel_retry = CancelRetry::No,
            ninfer::OutputDelivery delivery = ninfer::OutputDelivery::TerminalOnly) {
    std::latch retry_gate(1);
    if (cancel_retry == CancelRetry::Prefill) { program.retry_prefill_gate = &retry_gate; }
    if (cancel_retry == CancelRetry::Settlement) { program.rejected_retry_gate = &retry_gate; }
    ScriptLoaded loaded{frontend};
    ScriptInstance instance;
    instance.program = &program;
    instance.loaded  = &loaded;
    ninfer::EngineOptions options;
    options.max_concurrency      = program.lane_count;
    options.max_pending_requests = 2;
    options.pending_timeout_ms   = 30000;
    options.max_context          = program.context_capacity;
    options.generation_recovery  = true;
    rt::ConcurrentExecutor<ScriptInstance> executor(instance, options, action);

    rt::ResolvedRequestOptions request;
    request.execution.sampling.p_less         = true;
    request.execution.sampling.temperature    = 1.5F;
    request.execution.requested_output_tokens = output_tokens;
    request.output.thinking_token_budget      = thinking_budget;
    request.stop                              = stop;
    if (program.scored) {
        request.execution.token_logprobs = true;
        request.output.top_logprobs      = 0;
        if (program.scored_reasoning) {
            request.output.logprob_channels = ninfer::LogprobChannels::ContentAndReasoning;
        }
    }
    request.execution.allow_prefix_reuse = program.allow_reuse;
    request.execution.cache_write        = !program.disposable;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    Outcome outcome;
    bool cancellation_sent = false;
    const ninfer::CancellationView cancel([&] {
        const bool requested =
            std::chrono::steady_clock::now() >= deadline ||
            (cancel_retry == CancelRetry::Prefill &&
             std::ranges::any_of(outcome.events,
                                 [](const auto& event) {
                                     return event.kind ==
                                                ninfer::RecoveryEventKind::RetryTriggered ||
                                            event.kind == ninfer::RecoveryEventKind::LoopCut;
                                 })) ||
            (cancel_retry == CancelRetry::Settlement &&
             program.settling_rejected_retry.load(std::memory_order_acquire));
        if (requested && cancel_retry != CancelRetry::No &&
            std::exchange(cancellation_sent, true) && !retry_gate.try_wait()) {
            // The first positive poll signals cancellation. Release the worker only after
            // that signal is visible, either inside prefill or after the settlement snapshot.
            retry_gate.count_down();
        }
        return requested;
    });

    // A cancelled first turn must not cancel its follow-up.
    const ninfer::CancellationView timed_out(
        [&] { return std::chrono::steady_clock::now() >= deadline; });

    RecoverySink sink(outcome, program.first_reasoning_gate);

    const auto submit = [&](const ninfer::PromptInput& chat, ninfer::OutputSink* output) {
        auto prompt        = frontend.prepare(chat);
        const auto summary = prompt.summary();
        return executor
            .submit(std::move(prompt), summary, 0.0, request,
                    output ? delivery : ninfer::OutputDelivery::TerminalOnly)
            .wait(output, output ? cancel : timed_out);
    };
    try {
        outcome.result                     = submit(input, &sink);
        outcome.widest_decode_round_tokens = executor.runtime_stats().widest_decode_round_tokens;
        if (follow_up) { static_cast<void>(submit(*follow_up, nullptr)); }
    } catch (const ninfer::RequestError& error) {
        outcome.error                  = error.what();
        outcome.error_kind             = error.kind();
        outcome.result.recovery        = error.recovery();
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
    if (!context) { throw std::logic_error("expected a supported recovery context"); }
    const std::optional<ds::PreparedPrompt> spliced = frontend.splice_recovery_prompt(
        Tokens(prompt.token_ids().begin(), prompt.token_ids().end()), input,
        context->recovery_insert(calls, 1, notice, calls.empty() ? 0 : 1), context, thinking, {},
        notice == rt::GenerationRecoveryNotice::ToolLoopEscalation
            ? rt::RecoveryOutputMode::TextOnly
            : rt::RecoveryOutputMode::Native,
        rt::ToolCycleMask{
            calls.empty() || notice == rt::GenerationRecoveryNotice::ToolLoopNudge ? 0ULL : 1ULL});
    if (!spliced) { throw std::logic_error("the expected retry prompt does not splice"); }
    return Tokens(spliced->token_ids().begin(), spliced->token_ids().end());
}

void require_retry(const ScriptProgram& program, const Tokens& expected, const std::string& label,
                   bool rewrote_history = false) {
    check(program.prefilled.size() == 2, label + ": one retry prefill");
    if (program.prefilled.size() != 2) { return; }
    check(program.prefilled[1] == expected,
          label + ": the retry prompt is the original spliced with the feedback");
    const auto expected_reuse = rewrote_history ? 0 : program.turn_frontiers[0];
    check(program.reused[1] == expected_reuse,
          label + ": the retry resumes only at a matching checkpoint (reused " +
              std::to_string(program.reused[1]) + " of " +
              std::to_string(program.prefilled[0].size()) + ")");
}

struct RetryPageGrowth {
    std::uint32_t original_pages;
    std::uint32_t retry_pages;
    std::uint32_t original_output;
};

RetryPageGrowth retry_page_growth(std::uint32_t prompt_tokens, const Tokens& retry) {
    const auto original_pages  = pages_for(prompt_tokens + 1024);
    const auto original_output = original_pages * kPageTokens - prompt_tokens + 1;
    const auto retry_tokens    = static_cast<std::uint32_t>(retry.size());
    const auto retry_positions = retry_tokens + original_output - 1;
    check(retry_tokens > prompt_tokens && retry_positions <= kContextCapacity,
          "retry feedback must cross the original page boundary without exhausting context");
    return {original_pages, pages_for(retry_positions), original_output};
}

void nudge_page_funding(const ds::Frontend& frontend, const ninfer::PromptInput& poll,
                        const Tokens& candidate) {
    const auto expected = expected_retry(frontend, poll, poll.messages.at(1).tool_calls,
                                         rt::GenerationRecoveryNotice::ToolLoopNudge, true);
    const auto growth = retry_page_growth(frontend.prepare(poll).summary().prompt_tokens, expected);
    const auto spent  = static_cast<std::uint32_t>(candidate.size());
    const auto legacy_pages =
        pages_for(static_cast<std::uint32_t>(expected.size()) + growth.original_output - spent - 1);
    check(legacy_pages < growth.retry_pages,
          "the discarded call must increase the replacement's funded page count");
    for (const bool fund_retry : {false, true}) {
        ScriptProgram program;
        program.paged_context = true;
        program.kv_pages =
            fund_retry ? growth.retry_pages : std::max(growth.original_pages, legacy_pages);
        program.attempts   = {candidate, candidate};
        const auto outcome = run(frontend, program, poll, rt::ReasoningLimitAction::Close, {},
                                 nullptr, {}, growth.original_output);
        if (fund_retry) {
            check(outcome.error.empty() && outcome.result.tool_calls.size() == 1 &&
                      outcome.result.recovery.outcome == ninfer::RecoveryOutcome::AffirmedRepeat,
                  "a nudge funded by the pool must publish the affirmed poll: " + outcome.error);
            require_retry(program, expected, "funded polling nudge");
            check(program.prefill_output_tokens.size() == 2 &&
                      program.prefill_output_tokens.back() == growth.original_output &&
                      outcome.result.recovery.discarded_output_tokens == spent,
                  "the polling retry must refund the entire withheld call and stop token");
        } else {
            check(outcome.error_kind == ninfer::RequestErrorKind::RecoveryExhausted &&
                      outcome.error.find(rt::kRecoveryKvExhausted) != std::string::npos &&
                      program.prefilled.size() == 1 && !outcome.events.empty() &&
                      outcome.events.back().kind == ninfer::RecoveryEventKind::Exhausted &&
                      outcome.events.back().cause == rt::kRecoveryKvExhausted,
                  "a pool that fits the old smaller allowance must exhaust on KV shortage: " +
                      outcome.error);
        }
    }
    ScriptProgram context_limited;
    context_limited.paged_context = true;
    context_limited.kv_pages      = growth.retry_pages;
    context_limited.context_capacity =
        static_cast<std::uint32_t>(expected.size()) + growth.original_output - 2;
    context_limited.attempts = {candidate};
    const auto shortened = run(frontend, context_limited, poll, rt::ReasoningLimitAction::Close, {},
                               nullptr, {}, growth.original_output);
    check(shortened.error_kind == ninfer::RequestErrorKind::RecoveryExhausted &&
              shortened.error.find(rt::kRecoveryBudgetExhausted) != std::string::npos &&
              context_limited.prefill_output_tokens == std::vector{growth.original_output},
          "the replacement must not shave its refunded allowance to fit the context: " +
              shortened.error);
}

void recovery_source_capture(const ds::Frontend& frontend, const fi::Tokenizer& tokenizer,
                             const ninfer::PromptInput& poll, const Tokens& repeated,
                             const Tokens& answer) {
    enum class Case { Resume, Cancel, Pressure, StaleMark };
    for (const auto test_case : {Case::Resume, Case::Cancel, Case::Pressure, Case::StaleMark}) {
        const bool cancel_retry = test_case != Case::Resume;
        const bool pressure     = test_case == Case::Pressure || test_case == Case::StaleMark;
        ScriptProgram::RamProbe ram;
        ScriptProgram program;
        program.ram            = &ram;
        program.lane_count     = 2;
        program.kv_pages       = 2;
        ram.restore_stale_once = !cancel_retry;
        if (!cancel_retry) {
            const auto original = frontend.prepare(poll);
            ram.older_prefix    = {original.token_ids().front()};
        }
        const auto peer_token = tokenizer.encode_trusted("Working").front();
        program.attempts      = {
            repeated, {peer_token}, answer, concat({Tokens{fi::kThinkCloseToken}, answer})};
        ScriptLoaded loaded{frontend};
        ScriptInstance instance;
        instance.program = &program;
        instance.loaded  = &loaded;
        ninfer::EngineOptions options;
        options.max_concurrency      = 2;
        options.max_pending_requests = 2;
        options.max_context          = 32768;
        options.generation_recovery  = true;
        rt::ConcurrentExecutor<ScriptInstance> executor(instance, options);
        const auto submit = [&](const ninfer::PromptInput& input, bool reuse, bool large = false) {
            auto prompt        = frontend.prepare(input);
            const auto summary = prompt.summary();
            rt::ResolvedRequestOptions request;
            request.execution.requested_output_tokens = large ? 20001 : 20000;
            request.execution.allow_prefix_reuse      = reuse;
            return executor.submit(std::move(prompt), summary, 0.0, request,
                                   ninfer::OutputDelivery::TerminalOnly);
        };
        ninfer::PromptInput other;
        other.options.enable_thinking = false;
        other.messages.push_back(text_message(ninfer::ChatRole::User, "Work independently."));
        const auto deadline  = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        const auto timed_out = [deadline] { return std::chrono::steady_clock::now() >= deadline; };
        const auto wait_for_polls = [&](std::uint32_t polls) {
            while (ram.polls.load() < polls && !timed_out()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            check(ram.polls.load() >= polls,
                  "a runnable peer must allow polling the pending capture");
        };
        auto source = submit(poll, true);
        auto peer   = submit(other, pressure);
        ram.peer_submitted.store(true);
        if (cancel_retry) {
            const auto cancelled = source.wait(nullptr, ninfer::CancellationView([&] {
                                                   return ram.polls.load() >= 2 || timed_out();
                                               }));
            check(cancelled.finish_reason == ninfer::FinishReason::Cancelled &&
                      ram.captures.load() == 1 && !ram.released_while_reading.load(),
                  "cancelling the retry must leave its source pages retained and still being read");
            if (pressure) {
                ram.capture_ready.store(true);
                ram.finish_peer.store(true);
                check(peer.wait(nullptr, ninfer::CancellationView(timed_out)).finish_reason ==
                          ninfer::FinishReason::StopToken,
                      "the other victim must finish and retain its pages before admission");
                // Model intervening RAM traffic after both requests have handed back their lanes.
                // The unrelated entry is newer, so FIFO would choose the cancelled source first.
                if (test_case == Case::StaleMark) { program.discard_ram_capture(2); }
                ram.entries.push_back({99, {}});
                auto replacement = submit(other, false, true);
                const auto admission =
                    replacement.wait(nullptr, ninfer::CancellationView(timed_out));
                const auto captures = test_case == Case::StaleMark ? 3U : 2U;
                check(admission.content == "Result pending." && ram.captures.load() == captures &&
                          !program.has_ram_entry(99) && !ram.released_while_reading.load(),
                      "admission must save both victims before reuse, evicting only the unrelated "
                      "RAM entry and recapturing the source only if its mark is stale");
                auto follow_up = poll;
                follow_up.messages.push_back(text_message(ninfer::ChatRole::Assistant, "Waiting."));
                follow_up.messages.push_back(text_message(ninfer::ChatRole::User, "Continue."));
                auto continuation = submit(follow_up, true);
                const auto restored =
                    continuation.wait(nullptr, ninfer::CancellationView(timed_out));
                check(restored.content == "Result pending." && ram.restores == 1 &&
                          program.reused.back() == program.turn_frontiers.front(),
                      "a later turn must restore the cancelled source's exact RAM checkpoint");
                continue;
            }
            auto replacement = submit(other, false);
            wait_for_polls(ram.polls.load() + 4);
            ram.capture_ready.store(true);
            const auto next = replacement.wait(nullptr, ninfer::CancellationView(timed_out));
            check(next.content == "Result pending." &&
                      program.prefill_lanes.at(2) == program.prefill_lanes.front(),
                  "replacement must immediately reuse the cancelled source slot after its read "
                  "fence");
        } else {
            wait_for_polls(5);
            ram.capture_ready.store(true);
            const auto recovered = source.wait(nullptr, ninfer::CancellationView(timed_out));
            check(recovered.content == "Result pending." && recovered.recovery.attempts == 1 &&
                      ram.captures.load() == 1 && ram.restores == 2 && ram.old_entry_live &&
                      program.reused.at(2) == ram.older_prefix.size(),
                  "pending recovery must save once and fork its older RAM source even after "
                  "replanning");
        }
        check(!ram.released_while_reading.load(),
              "pages must not be reused before their capture fence");
        ram.finish_peer.store(true);
        check(peer.wait(nullptr, ninfer::CancellationView(timed_out)).finish_reason ==
                  ninfer::FinishReason::StopToken,
              "peer must remain runnable until the replacement completes");
    }
}

void queued_tool_retries(const ds::Frontend& frontend, const ninfer::PromptInput& poll,
                         const Tokens& candidate);

void retry_respects_admission_frontier(const ds::Frontend& frontend,
                                       const ninfer::PromptInput& input, const Tokens& script,
                                       const Tokens& answer, const RetryPageGrowth& growth,
                                       std::optional<std::uint32_t> thinking_budget,
                                       const ninfer::PromptInput* unedited_next = nullptr);

void retry_capture_pressure(const ds::Frontend& frontend, const ninfer::PromptInput& input,
                            const Tokens& first, const Tokens& answer,
                            rt::GenerationRecoveryNotice notice, std::uint32_t cap,
                            std::span<const ninfer::ToolCall> rejected = {});

auto trigger_count(const Outcome& response, std::string_view cause) {
    return std::ranges::count_if(response.events, [cause](const auto& event) {
        return event.kind == ninfer::RecoveryEventKind::RetryTriggered && event.cause == cause;
    });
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

    const auto answer =
        concat({tokenizer.encode_trusted("Result pending."), Tokens{fi::kEosToken}});
    {
        ScriptProgram edited;
        edited.lane_count = 2;
        edited.kv_pages   = 2;
        // The first attempt closes naturally and proves a duplicate. Only the edited
        // replacement hits the cap, with evidence for the second ordinary retry.
        auto capped_thought = tokenizer.encode_trusted(thought);
        capped_thought.push_back(capped_thought.back());
        edited.attempts   = {program.attempts.front(), std::move(capped_thought),
                             program.attempts.back()};
        edited.exclusions = {{}, {2}};
        const auto recovered =
            run(frontend, edited, input, rt::ReasoningLimitAction::Close, thought_tokens + 1);
        check(recovered.error.empty() && recovered.result.content == "Done." &&
                  recovered.result.recovery.attempts == 2 &&
                  trigger_count(recovered, "duplicate_tool_call") == 1 &&
                  trigger_count(recovered, "repeated_reasoning") == 1 &&
                  recovered.result.reasoning_limit.forced_closes == 0 &&
                  edited.prefill_cache_writes == std::vector{true, false, false},
              "a cap retry of a disposable edited branch must not write a checkpoint: " +
                  recovered.error);
    }
    const auto first_attempt_tokens = static_cast<std::uint32_t>(program.attempts.front().size());
    const auto repeat = concat({tokenizer.encode_trusted(call), Tokens{fi::kEosToken}});
    auto changed_call = call;
    changed_call.replace(changed_call.find("main.cpp"), std::string_view("main.cpp").size(),
                         "build.cpp");
    const auto different = concat({tokenizer.encode_trusted(changed_call), Tokens{fi::kEosToken}});
    {
        ScriptProgram capped;
        const std::string prose = "I'll check again.";
        const auto first  = concat({tokenizer.encode_trusted(thought), Tokens{fi::kThinkCloseToken},
                                    tokenizer.encode_trusted(prose), repeat});
        capped.attempts   = {first, different};
        const auto budget = static_cast<std::uint32_t>(first.size() + different.size());
        const auto recovered =
            run(frontend, capped, input, rt::ReasoningLimitAction::Close, thought_tokens, nullptr,
                {}, budget, CancelRetry::No, ninfer::OutputDelivery::Streaming);
        const auto& recovery = recovered.result.recovery;
        const auto& limit    = recovered.result.reasoning_limit;
        std::string streamed_reasoning;
        for (const auto& delta : recovered.deltas) {
            if (delta.channel == ninfer::OutputChannel::Reasoning) streamed_reasoning += delta.text;
        }
        check(recovered.error.empty() && recovered.result.content.starts_with(prose) &&
                  recovered.result.tool_calls.size() == 1 &&
                  recovered.result.tool_calls.front().arguments_json.find("build.cpp") !=
                      std::string::npos &&
                  recovered.result.reasoning == thought && streamed_reasoning == thought &&
                  limit.forced_closes == 1 && limit.used_tokens == 0 &&
                  limit.total_used_tokens() == thought_tokens && recovery.attempts == 1 &&
                  recovery.discarded_tool_calls == 1 && !recovery.tool_free_retry &&
                  recovery.outcome == ninfer::RecoveryOutcome::Nudged &&
                  recovery.cause == "tool_loop_nudge" && recovery.period == 1 &&
                  recovery.count == 2 && trigger_count(recovered, "tool_loop_nudge") == 1 &&
                  trigger_count(recovered, "tool_loop_escalation") == 0,
              "a capped duplicate must nudge without resuming analysis or disabling tools: " +
                  recovered.error);
        require_retry(capped,
                      expected_retry(frontend, input, std::span(&repeated, 1),
                                     rt::GenerationRecoveryNotice::ToolLoopNudge, false),
                      "capped nudge");
        const auto published = static_cast<std::uint32_t>(tokenizer.encode_trusted(prose).size());
        check(
            capped.prefill_output_tokens == std::vector{budget, budget - published} &&
                recovery.discarded_output_tokens == first.size() - published,
            "the capped nudge must charge streamed prose but refund reasoning and the DSML batch");
    }

    {
        ScriptProgram capped;
        // Two clean retries run at the cap. The third attempt has the same cycle evidence
        // but must close; its native correction keeps tools but cannot reason again.
        capped.attempts   = {program.attempts.front(), program.attempts.front(),
                             program.attempts.front(), repeat, answer};
        capped.exclusions = {{2}, {2}, {2}};
        const auto recovered =
            run(frontend, capped, input, rt::ReasoningLimitAction::Close, thought_tokens);
        const auto& recovery = recovered.result.recovery;
        const auto& limit    = recovered.result.reasoning_limit;
        check(recovered.error.empty() && recovered.result.content == "Result pending." &&
                  recovered.result.tool_calls.empty() && recovery.attempts == 4 &&
                  recovery.discarded_tool_calls == 2 && recovery.tool_free_retry &&
                  recovery.outcome == ninfer::RecoveryOutcome::ToolFreeAnswer &&
                  recovery.cause == "tool_loop_escalation" && recovery.period == 1 &&
                  recovery.count == 2 && trigger_count(recovered, "repeated_reasoning") == 2 &&
                  trigger_count(recovered, "tool_loop_nudge") == 1 &&
                  trigger_count(recovered, "tool_loop_escalation") == 1 &&
                  limit.forced_closes == 1 && limit.total_used_tokens() == 3ULL * thought_tokens,
              "a capped nudge that repeats a reasoning-backed duplicate must escalate once: " +
                  recovered.error);
    }

    ScriptProgram exact_limit;
    exact_limit.attempts = {program.attempts.front(), answer};
    const auto at_limit  = run(frontend, exact_limit, input, rt::ReasoningLimitAction::Close,
                               thought_tokens, nullptr, {}, first_attempt_tokens);
    check(at_limit.error.empty() && at_limit.result.content == "Result pending." &&
              at_limit.result.recovery.outcome == ninfer::RecoveryOutcome::Nudged &&
              exact_limit.prefill_output_tokens ==
                  std::vector{first_attempt_tokens, first_attempt_tokens},
          "a rejected capped tool call at the old output limit must still fund a nudge: " +
              at_limit.error);
    ScriptProgram exhausted;
    exhausted.attempts = {program.attempts[0], program.attempts[0], program.attempts[0], answer};
    const auto backed  = run(frontend, exhausted, input, rt::ReasoningLimitAction::Close);
    check(backed.error.empty() && backed.result.recovery.attempts == 3 &&
              backed.result.recovery.tool_free_retry &&
              backed.result.content == "Result pending." && backed.result.tool_calls.empty() &&
              trigger_count(backed, "duplicate_tool_call") == 2 &&
              trigger_count(backed, "tool_loop_escalation") == 1,
          "reasoning-backed retries must escalate once to a text answer: " + backed.error);

    const auto sentence = tokenizer.encode_trusted("This answer repeats the same sentence. ");
    Tokens prose;
    while (prose.size() < 5000) { prose.insert(prose.end(), sentence.begin(), sentence.end()); }
    auto poll                          = input;
    poll.messages[1].reasoning_content = "Is it ready?";
    poll.messages[3].reasoning_content.clear();
    for (unsigned count = 3; count <= 6; ++count) {
        auto previous             = poll.messages[1];
        auto tool                 = poll.messages[2];
        previous.tool_calls[0].id = "poll_" + std::to_string(count);
        tool.tool_call_id         = previous.tool_calls[0].id;
        poll.messages.push_back(std::move(previous));
        poll.messages.push_back(std::move(tool));
        if (count == 3) {
            const auto candidate = concat({Tokens{fi::kThinkCloseToken},
                                           tokenizer.encode_trusted(call), Tokens{fi::kEosToken}});
            nudge_page_funding(frontend, poll, candidate);
            queued_tool_retries(frontend, poll, candidate);

            // The retry's prefill sample closes reasoning. EOS must then be eligible to
            // finish the DSML block, which has no other grammar-legal successor.
            ScriptProgram immediate_close;
            immediate_close.enforce_suppression = true;
            immediate_close.attempts            = {candidate, candidate};
            const auto stopped =
                run(frontend, immediate_close, poll, rt::ReasoningLimitAction::Close);
            check(stopped.error.empty() &&
                      stopped.result.finish_reason == ninfer::FinishReason::StopToken &&
                      stopped.result.recovery.attempts == 1 &&
                      trigger_count(stopped, "tool_loop_nudge") == 1 &&
                      stopped.result.tool_calls.size() == 1 &&
                      stopped.result.tool_calls.front().name == repeated.name,
                  "an immediate post-nudge close must let the tool turn stop: " + stopped.error);

            const auto capped_candidate =
                concat({Tokens{program.attempts.front().front()}, candidate});
            retry_capture_pressure(frontend, poll, capped_candidate, answer,
                                   rt::GenerationRecoveryNotice::ToolLoopNudge, 1,
                                   std::span(&repeated, 1));
            ScriptProgram unrelated_failure;
            unrelated_failure.attempts = {candidate, concat({Tokens{fi::kThinkCloseToken}, prose})};
            const auto failed =
                run(frontend, unrelated_failure, poll, rt::ReasoningLimitAction::Close);
            const auto& stats = failed.result.recovery;
            check(failed.error.find("persistent repeated answer text") != std::string::npos &&
                      stats.outcome == ninfer::RecoveryOutcome::Exhausted &&
                      stats.cause == "repeated_content" && stats.period == 0 && stats.count == 0 &&
                      stats.attempts == 1 && trigger_count(failed, "tool_loop_nudge") == 1,
                  "an unrelated exhaustion must clear the earlier nudge's proof: " + failed.error);
            check(std::ranges::count_if(failed.events,
                                        [](const auto& event) {
                                            return event.kind ==
                                                       ninfer::RecoveryEventKind::Finished ||
                                                   event.kind ==
                                                       ninfer::RecoveryEventKind::Exhausted;
                                        }) == 1 &&
                      failed.events.back().kind == ninfer::RecoveryEventKind::Exhausted,
                  "explicit exhaustion must emit exactly one terminal recovery event");

            ScriptProgram capped_nudge;
            capped_nudge.attempts = {program.attempts.front(), repeat};
            const auto weak =
                run(frontend, capped_nudge, poll, rt::ReasoningLimitAction::Close, thought_tokens);
            const auto& stats_after_close = weak.result.recovery;
            check(weak.error.empty() && weak.result.tool_calls.size() == 1 &&
                      stats_after_close.outcome == ninfer::RecoveryOutcome::AffirmedRepeat &&
                      stats_after_close.cause == "tool_loop_nudge" &&
                      stats_after_close.period == 1 && stats_after_close.count == 3 &&
                      stats_after_close.attempts == 1 && !stats_after_close.tool_free_retry &&
                      weak.result.reasoning_limit.forced_closes == 1 &&
                      trigger_count(weak, "tool_loop_escalation") == 0 &&
                      trigger_count(weak, "tool_loop_nudge") == 1 &&
                      capped_nudge.prefilled.size() == 2,
                  "a capped poll must still publish an affirmed repeat after its nudge: " +
                      weak.error);

            const auto first_thought = tokenizer.encode_trusted("Check once.");
            ScriptProgram affirmed_after_close;
            affirmed_after_close.attempts = {concat({first_thought, candidate}),
                                             program.attempts.front()};
            const auto affirmed           = run(frontend, affirmed_after_close, poll,
                                                rt::ReasoningLimitAction::Close, thought_tokens);
            const auto& affirmed_result   = affirmed.result;
            const auto& affirmed_stats    = affirmed_result.reasoning_limit;
            check(affirmed.error.empty() && affirmed_result.tool_calls.size() == 1 &&
                      affirmed_result.tool_calls.front().name == repeated.name &&
                      affirmed_result.tool_calls.front().arguments_json ==
                          repeated.arguments_json &&
                      affirmed_result.recovery.outcome == ninfer::RecoveryOutcome::AffirmedRepeat &&
                      affirmed_result.recovery.attempts == 1 &&
                      affirmed_result.recovery.discarded_tool_calls == 1 &&
                      trigger_count(affirmed, "tool_loop_nudge") == 1 &&
                      trigger_count(affirmed, "tool_loop_escalation") == 0 &&
                      affirmed_after_close.prefilled.size() == 2,
                  "a nudge that reaches its reasoning cap must still publish the affirmed poll: " +
                      affirmed.error);
            check(
                affirmed_stats.forced_closes == 1 && affirmed_stats.used_tokens == thought_tokens &&
                    affirmed_stats.prior_attempt_tokens == first_thought.size() &&
                    affirmed_stats.total_used_tokens() == first_thought.size() + thought_tokens &&
                    affirmed_result.reasoning_tokens == affirmed_stats.total_used_tokens() &&
                    affirmed_result.recovery.discarded_reasoning_tokens == first_thought.size() &&
                    affirmed_result.reasoning == thought,
                "the nudged attempt must refund the first analysis but account for both attempts");
            auto next = poll;
            next.messages.push_back(text_message(ninfer::ChatRole::Assistant, "Result pending."));
            next.messages.push_back(
                text_message(ninfer::ChatRole::User, "Use the result and continue."));
            for (const std::uint32_t pages : {1U, 2U}) {
                ScriptProgram nudge;
                nudge.lane_count = 2;
                nudge.kv_pages   = pages;
                nudge.attempts   = {candidate, candidate, program.attempts[1]};
                const auto nudged =
                    run(frontend, nudge, poll, rt::ReasoningLimitAction::Close, {}, &next);
                check(nudged.error.empty() && nudged.result.tool_calls.size() == 1 &&
                          nudged.result.recovery.discarded_tool_calls == 1 &&
                          nudged.result.recovery.attempts == 1 &&
                          nudged.result.recovery.outcome ==
                              ninfer::RecoveryOutcome::AffirmedRepeat &&
                          nudged.result.recovery.period == 1 && nudged.result.recovery.count == 3 &&
                          trigger_count(nudged, "tool_loop_nudge") == 1,
                      "a nudged request must publish an affirmed poll: " + nudged.error);
                const auto checkpoint_reuse = nudge.turn_frontiers.front();
                check(nudge.reused.size() == 3 && nudge.reused[1] == checkpoint_reuse &&
                          nudge.reused[2] == checkpoint_reuse &&
                          nudge.prefill_lanes[0] == nudge.prefill_lanes[1],
                      "the first nudge must resume the matching turn checkpoint in place");
            }
        }
    }
    for (const bool valid_answer : {false, true}) {
        ScriptProgram escalation;
        escalation.attempts = {concat({Tokens{fi::kThinkCloseToken}, tokenizer.encode_trusted(call),
                                       Tokens{fi::kEosToken}}),
                               valid_answer ? answer : Tokens{fi::kEosToken}};
        const auto escalated = run(frontend, escalation, poll, rt::ReasoningLimitAction::Close);
        check(trigger_count(escalated, "tool_loop_escalation") == 1 &&
                  escalation.prefilled.size() == 2,
              "six unchanged cycles must escalate without a nudge");
        if (valid_answer) {
            check(
                escalated.error.empty() && escalated.result.recovery.tool_free_retry &&
                    escalated.result.recovery.outcome == ninfer::RecoveryOutcome::ToolFreeAnswer &&
                    escalated.result.recovery.period == 1 && escalated.result.recovery.count == 6 &&
                    escalated.result.content == "Result pending." &&
                    escalated.result.tool_calls.empty() &&
                    escalated.result.finish_reason == ninfer::FinishReason::StopToken,
                "escalation must publish a text answer with a natural stop: " + escalated.error);
        } else {
            check(escalated.error.find("bounded recovery exhausted") != std::string::npos &&
                      escalated.result.recovery.outcome == ninfer::RecoveryOutcome::Exhausted,
                  "an empty tool-free replacement must exhaust recovery");
        }
    }
    const auto candidate = concat(
        {Tokens{fi::kThinkCloseToken}, tokenizer.encode_trusted(call), Tokens{fi::kEosToken}});
    // Prose before the rejected DSML batch closes the reasoning item in streaming clients.
    const auto prose_before_call =
        concat({tokenizer.encode_trusted(thought), Tokens{fi::kThinkCloseToken},
                tokenizer.encode_trusted("I'll check again."), tokenizer.encode_trusted(call),
                Tokens{fi::kEosToken}});
    for (const auto cap : {std::optional<std::uint32_t>{}, std::optional{thought_tokens}}) {
        ScriptProgram streaming;
        streaming.attempts = {prose_before_call};
        if (cap) streaming.attempts.push_back(repeat);
        streaming.attempts.push_back(answer);
        const auto streamed =
            run(frontend, streaming, poll, rt::ReasoningLimitAction::Close, cap, nullptr, {}, 20000,
                CancelRetry::No, ninfer::OutputDelivery::Streaming);
        std::string reasoning;
        std::string content;
        bool reasoning_after_prose = false;
        for (const auto& delta : streamed.deltas) {
            if (delta.channel == ninfer::OutputChannel::Reasoning) {
                reasoning_after_prose |= !content.empty();
                reasoning += delta.text;
            } else {
                content += delta.text;
            }
        }
        check(streamed.error.empty() && streamed.result.tool_calls.empty() &&
                  streamed.result.recovery.outcome == ninfer::RecoveryOutcome::ToolFreeAnswer &&
                  streamed.result.reasoning_limit.forced_closes == (cap ? 1U : 0U) &&
                  trigger_count(streamed, "tool_loop_nudge") == (cap ? 1 : 0) &&
                  content.starts_with("I'll check again.") &&
                  content.ends_with("Result pending.") && !reasoning_after_prose &&
                  reasoning == thought && streamed.result.reasoning == reasoning &&
                  streamed.result.content == content,
              "tool-free escalation must continue streamed prose without resuming reasoning: " +
                  streamed.error);
    }
    const auto escalated_prompt =
        expected_retry(frontend, poll, poll.messages[1].tool_calls,
                       rt::GenerationRecoveryNotice::ToolLoopEscalation, false);
    const auto original   = frontend.prepare(poll);
    const auto checkpoint = original.token_ids().first(original.turn_frontier());
    check(!std::ranges::equal(checkpoint, std::span(escalated_prompt).first(checkpoint.size())),
          "the edited escalation must invalidate the source checkpoint");
    const auto escalation_growth =
        retry_page_growth(original.summary().prompt_tokens, escalated_prompt);
    auto unedited_next = poll;
    unedited_next.messages.push_back(text_message(ninfer::ChatRole::Assistant, "Result pending."));
    unedited_next.messages.push_back(text_message(ninfer::ChatRole::User, "Continue."));
    retry_respects_admission_frontier(frontend, poll, candidate, answer, escalation_growth,
                                      std::nullopt, &unedited_next);

    ScriptProgram repetitive_fallback;
    repetitive_fallback.attempts = {program.attempts.front(), prose};
    const auto failed_fallback =
        run(frontend, repetitive_fallback, poll, rt::ReasoningLimitAction::Close);
    const auto& fallback_stats = failed_fallback.result.recovery;
    check(failed_fallback.error.find("repeated_content") != std::string::npos &&
              fallback_stats.outcome == ninfer::RecoveryOutcome::Exhausted &&
              fallback_stats.cause == "tool_loop_escalation" && fallback_stats.period == 1 &&
              fallback_stats.count == 6 && fallback_stats.attempts == 1,
          "failed tool-free validation must retain the proof that selected it: " +
              failed_fallback.error);

    for (const std::uint32_t pages : {1U, 2U}) {
        ScriptProgram escalation;
        escalation.lane_count = 2;
        escalation.kv_pages   = pages;
        escalation.attempts   = {program.attempts.front(), repeat, answer, program.attempts[1]};
        auto next             = poll;
        next.messages.push_back(text_message(ninfer::ChatRole::Assistant, "Result pending."));
        next.messages.push_back(text_message(ninfer::ChatRole::User, "Continue."));
        const auto forced =
            run(frontend, escalation, poll, rt::ReasoningLimitAction::Close, thought_tokens, &next,
                {}, 20000, CancelRetry::No, ninfer::OutputDelivery::Streaming);
        const auto& stats = forced.result.reasoning_limit;
        check(forced.error.empty() && forced.result.content == "Result pending." &&
                  forced.result.reasoning.find(thought) != std::string::npos &&
                  forced.result.recovery.outcome == ninfer::RecoveryOutcome::ToolFreeAnswer &&
                  stats.used_tokens == 0 && stats.total_used_tokens() == thought_tokens &&
                  stats.forced_closes == 1 && stats.forced_tokens.size() == 1 &&
                  stats.forced_tokens.front().token == fi::kThinkCloseToken &&
                  stats.forced_tokens.front().generated_token_index == thought_tokens,
              "terminal escalation after a forced close must preserve published reasoning and its "
              "ledger");
        const auto checkpoint_reuse = pages == 2 ? escalation.turn_frontiers.front() : 0;
        check(escalation.reused.size() == 4 && escalation.reused[1] != 0 &&
                  escalation.reused[2] == 0 && escalation.reused[3] == checkpoint_reuse &&
                  (escalation.prefill_lanes[0] != escalation.prefill_lanes[2]) == (pages == 2),
              "edited retry must preserve exact next-turn reuse if both lanes fit");
    }
    ninfer::StopPolicy stop;
    stop.strings.push_back({.text = "pending."});
    ScriptProgram stop_answer;
    stop_answer.attempts = {program.attempts.front(), repeat, answer};
    const auto stopped   = run(frontend, stop_answer, poll, rt::ReasoningLimitAction::Close,
                               thought_tokens, nullptr, stop);
    check(stopped.error.empty() &&
              stopped.result.finish_reason == ninfer::FinishReason::StopString &&
              stopped.result.content == "Result " &&
              stopped.result.recovery.outcome == ninfer::RecoveryOutcome::ToolFreeAnswer,
          "an explicit stop must end the text-only attempt normally and report the fallback");
    recovery_source_capture(frontend, tokenizer, poll, program.attempts.front(), answer);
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
              result.reasoning_limit.prior_attempt_tokens ==
                  result.recovery.discarded_reasoning_tokens &&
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

TokenId incomplete_utf8_token(const fi::Tokenizer& tokenizer) {
    // The byte-level base vocabulary includes isolated lead bytes.
    for (TokenId token = 0; token < 256; ++token) {
        if (tokenizer.token_bytes(token) == "\xe4") { return token; }
    }
    throw std::logic_error("fixture is missing the UTF-8 lead byte");
}

void cycle_at_reasoning_limit(const ds::Frontend& frontend, const fi::Tokenizer& tokenizer) {
    const auto thought = tokenizer.encode_trusted("First check which number is the larger one.");
    const auto cap     = static_cast<std::uint32_t>(thought.size());
    const auto answer  = concat({tokenizer.encode_trusted("4"), Tokens{fi::kEosToken}});
    const auto first   = concat({thought, Tokens{fi::kThinkCloseToken}, answer});
    const auto fresh   = tokenizer.encode_trusted("Four is larger.");
    const auto second  = concat({fresh, Tokens{fi::kThinkCloseToken}, answer});
    const auto input   = thinking_question();
    const auto retry =
        expected_retry(frontend, input, {}, rt::GenerationRecoveryNotice::RepeatedReasoning, true);

    ScriptProgram program;
    program.attempts   = {first, second};
    program.exclusions = {{2}};
    const auto result = run(frontend, program, input, rt::ReasoningLimitAction::Close, cap, nullptr,
                            {}, 20000, CancelRetry::No, ninfer::OutputDelivery::Streaming);
    const auto& limit = result.result.reasoning_limit;
    std::string streamed_reasoning;
    for (const auto& delta : result.deltas) {
        if (delta.channel == ninfer::OutputChannel::Reasoning) streamed_reasoning += delta.text;
    }
    check(result.error.empty() && result.result.content == "4" &&
              result.result.recovery.attempts == 1 &&
              result.result.recovery.cause == "repeated_reasoning" &&
              result.result.recovery.discarded_reasoning_tokens == cap &&
              limit.forced_closes == 0 && limit.forced_tokens.empty() &&
              limit.used_tokens == fresh.size() && limit.prior_attempt_tokens == cap &&
              result.result.generated_token_ids.size() == cap + second.size() &&
              streamed_reasoning.ends_with("\n\nFour is larger.") &&
              result.result.recovery.discarded_output_tokens == cap &&
              result.result.reasoning == streamed_reasoning,
          "a cycle exclusion at the cap must cleanly retry with a refunded reasoning allowance: " +
              result.error);
    require_retry(program, retry, "cycle at the reasoning cap");

    Tokens content_close = first;
    content_close.back() = fi::kThinkCloseToken;
    ScriptProgram unfunded;
    unfunded.attempts      = {content_close};
    unfunded.exclusions    = {{2}};
    unfunded.paged_context = true;
    // Two body tokens reach the cap; the proposed close and first answer token must be
    // trimmed, then sampled again after the funding check leaves the lane active.
    unfunded.verification = std::pair{0U, cap - 2};
    const auto growth = retry_page_growth(frontend.prepare(input).summary().prompt_tokens, retry);
    unfunded.kv_pages = growth.original_pages;
    const auto closed = run(frontend, unfunded, input, rt::ReasoningLimitAction::Close, cap,
                            nullptr, {}, growth.original_output);
    check(closed.error.empty() && closed.result.content == "4" &&
              closed.result.recovery.attempts == 0 && unfunded.prefilled.size() == 1 &&
              closed.result.reasoning_limit.forced_closes == 1 &&
              closed.result.reasoning_limit.used_tokens == cap &&
              closed.widest_decode_round_tokens == 4 &&
              closed.result.finish_reason == ninfer::FinishReason::StopToken &&
              closed.result.stop_token_kind == ninfer::StopTokenKind::ContentClose &&
              closed.result.generated_token_ids == content_close &&
              closed.result.reasoning_limit.forced_tokens.size() == 1 &&
              closed.result.reasoning_limit.forced_tokens.front().generated_token_index == cap,
          "verification across an unfunded cap must trim its suffix and sample the close next: " +
              closed.error);

    ScriptProgram stopped;
    stopped.attempts   = {first, second};
    stopped.exclusions = {{2}};
    const ninfer::StopPolicy stop{.token_ids = {fi::kThinkCloseToken}};
    const auto stopped_at_close =
        run(frontend, stopped, input, rt::ReasoningLimitAction::Close, cap, nullptr, stop);
    check(stopped_at_close.error.empty() &&
              stopped_at_close.result.finish_reason == ninfer::FinishReason::StopToken &&
              stopped_at_close.result.generated_token_ids ==
                  concat({thought, Tokens{fi::kThinkCloseToken}}) &&
              stopped_at_close.result.reasoning_limit.forced_closes == 0 &&
              stopped_at_close.result.reasoning_limit.forced_tokens.empty() &&
              stopped.prefilled.size() == 1 &&
              std::ranges::none_of(stopped_at_close.events,
                                   [](const auto& event) {
                                       return event.kind ==
                                              ninfer::RecoveryEventKind::RetryTriggered;
                                   }),
          "a caller stop on the canonical close must win over the cap retry: " +
              stopped_at_close.error);

    auto pending              = thought;
    pending.back()            = incomplete_utf8_token(tokenizer);
    const auto stopped_prefix = concat({pending, Tokens{fi::kThinkCloseToken}});
    ScriptProgram flushed;
    flushed.attempts   = {concat({stopped_prefix, answer}), second};
    flushed.exclusions = {{2}};
    const ninfer::StopPolicy reasoning_stop{
        .strings = {{.text = "\ufffd", .channel = ninfer::OutputChannel::Reasoning}}};
    const auto stopped_on_flush = run(frontend, flushed, input, rt::ReasoningLimitAction::Close,
                                      cap, nullptr, reasoning_stop);
    check(stopped_on_flush.error.empty() &&
              stopped_on_flush.result.finish_reason == ninfer::FinishReason::StopString &&
              stopped_on_flush.result.generated_token_ids == stopped_prefix &&
              stopped_on_flush.result.content.empty() &&
              stopped_on_flush.result.reasoning.find("\ufffd") == std::string::npos &&
              stopped_on_flush.result.recovery.cycle_exclusions == 1 &&
              stopped_on_flush.result.recovery.attempts == 0 && flushed.prefilled.size() == 1 &&
              std::ranges::none_of(stopped_on_flush.events,
                                   [](const auto& event) {
                                       return event.kind ==
                                              ninfer::RecoveryEventKind::RetryTriggered;
                                   }),
          "a reasoning stop completed by the close flushing pending UTF-8 must win over the cap "
          "retry: " +
              stopped_on_flush.error);
}

void ordinary_eager_reasoning(const ds::Frontend& frontend, const fi::Tokenizer& tokenizer) {
    // Production publishes the first complete reasoning token from prefill, before the
    // next decode result. Blocking decode makes a delayed publication fail deterministically.
    std::binary_semaphore first_reasoning(0);
    ScriptProgram program;
    program.first_reasoning_gate = &first_reasoning;
    program.attempts             = {
        concat({tokenizer.encode_trusted("Hello, world."), Tokens{fi::kThinkCloseToken},
                tokenizer.encode_trusted("Four."), Tokens{fi::kEosToken}})};
    const auto outcome =
        run(frontend, program, thinking_question(), rt::ReasoningLimitAction::Close, {}, nullptr,
            {}, 32, CancelRetry::No, ninfer::OutputDelivery::Streaming);
    check(outcome.error.empty() && outcome.result.recovery.attempts == 0 &&
              outcome.result.reasoning == "Hello, world." && outcome.result.content == "Four.",
          "an ordinary request must stream its prefill reasoning delta before decode: " +
              outcome.error);
}

void long_capped_attempt_refund(const ds::Frontend& frontend, const fi::Tokenizer& tokenizer) {
    constexpr std::uint32_t cap    = 8192;
    constexpr std::uint32_t output = cap + 16;
    auto failed                    = tokenizer.encode_trusted("Discard this branch.");
    for (auto n = static_cast<std::uint32_t>(failed.size()); n < cap; ++n) {
        failed.push_back(static_cast<TokenId>(1000 + n));
    }
    Tokens fresh;
    for (std::uint32_t n = 0; n < cap; ++n) { fresh.push_back(static_cast<TokenId>(10000 + n)); }
    const auto replacement = concat({fresh, Tokens{fi::kThinkCloseToken},
                                     tokenizer.encode_trusted("Four."), Tokens{fi::kEosToken}});
    for (const auto delivery :
         {ninfer::OutputDelivery::TerminalOnly, ninfer::OutputDelivery::Streaming}) {
        ScriptProgram program;
        program.attempts   = {failed, replacement};
        program.exclusions = {{2}};
        const auto outcome =
            run(frontend, program, thinking_question(), rt::ReasoningLimitAction::Close, cap,
                nullptr, {}, output, CancelRetry::No, delivery);
        const auto& result = outcome.result;
        const auto& limit  = result.reasoning_limit;
        check(outcome.error.empty() && result.content == "Four." &&
                  result.finish_reason == ninfer::FinishReason::StopToken &&
                  result.recovery.attempts == 1 && result.recovery.discarded_output_tokens == cap &&
                  result.generated_token_ids == concat({failed, replacement}) &&
                  program.prefill_output_tokens == std::vector{output, output} &&
                  limit.used_tokens == cap && limit.total_used_tokens() == 2ULL * cap &&
                  limit.forced_closes == 1 &&
                  result.reasoning.starts_with("Discard this branch.") ==
                      (delivery == ninfer::OutputDelivery::Streaming),
              "a replacement after 8,192 discarded tokens must receive both full allowances: " +
                  outcome.error);
    }
}

void preserved_reasoning_refund(const ds::Frontend& frontend, const fi::Tokenizer& tokenizer) {
    auto input                      = thinking_question();
    input.options.preserve_thinking = true;
    Tokens first                    = tokenizer.encode_trusted("Keep this analysis.");
    const auto visible              = static_cast<std::uint32_t>(first.size());
    first.push_back(incomplete_utf8_token(tokenizer));
    const auto cap = visible + 1;
    const Tokens second =
        concat({Tokens{tokenizer.encode_trusted(" Then").front(), fi::kThinkCloseToken},
                tokenizer.encode_trusted("Four."), Tokens{fi::kEosToken}});
    ScriptProgram program;
    program.attempts               = {first, second};
    program.exclusions             = {{2}};
    constexpr std::uint32_t output = 32;
    const auto outcome =
        run(frontend, program, input, rt::ReasoningLimitAction::Close, cap, nullptr, {}, output,
            CancelRetry::No, ninfer::OutputDelivery::Streaming);
    const auto& result = outcome.result;
    check(outcome.error.empty() && result.content == "Four." &&
              result.reasoning.starts_with("Keep this analysis.\n\n") &&
              result.reasoning.find("\ufffd") == std::string::npos &&
              program.prefill_output_tokens == std::vector{output, output} &&
              result.recovery.discarded_output_tokens == cap &&
              result.reasoning_limit.used_tokens == 1 &&
              result.reasoning_limit.total_used_tokens() == cap + 1 &&
              result.reasoning_limit.forced_closes == 0,
          "both streamed reasoning and a pending UTF-8 fragment must be refunded: " +
              outcome.error);
}

void sustained_exclusions(const ds::Frontend& frontend, const fi::Tokenizer& tokenizer) {
    constexpr auto threshold = rt::kReasoningCycleRetryExclusions;
    Tokens thought;
    for (std::uint32_t word = 0; word < threshold + 3; ++word) {
        thought.push_back(static_cast<TokenId>(1000 + word));
    }
    const auto cap   = threshold + 1;
    const auto input = thinking_question();
    // The first generated token comes from prefill, so the twentieth exclusion lands
    // on the twenty-first token, exactly where either length limit wins over the cap retry.
    for (const auto reason :
         {ninfer::FinishReason::OutputLimit, ninfer::FinishReason::ContextCapacity}) {
        ScriptProgram limited;
        limited.attempts = {Tokens(thought.begin(), thought.begin() + cap)};
        limited.exclusions.resize(1);
        for (std::size_t token = 2; token <= cap; ++token) {
            limited.exclusions[0].push_back(token);
        }
        auto output_tokens = cap;
        if (reason == ninfer::FinishReason::ContextCapacity) {
            limited.context_capacity = frontend.prepare(input).summary().prompt_tokens + cap - 1;
            ++output_tokens;
        }
        const auto outcome = run(frontend, limited, input, rt::ReasoningLimitAction::Close, cap,
                                 nullptr, {}, output_tokens);
        check(outcome.error.empty() && outcome.result.finish_reason == reason &&
                  outcome.result.generated_token_ids == limited.attempts.front() &&
                  outcome.result.reasoning_limit.limit_reached &&
                  outcome.result.recovery.cycle_exclusions == threshold &&
                  outcome.result.recovery.discarded_reasoning_tokens == 0 &&
                  outcome.result.recovery.attempts == 0 &&
                  std::ranges::none_of(outcome.events,
                                       [](const auto& event) {
                                           return event.kind ==
                                                  ninfer::RecoveryEventKind::RetryTriggered;
                                       }),
              "the final output/context token must keep its length finish at the cap: " +
                  outcome.error);
    }

    ScriptProgram program;
    const auto response = concat({thought, Tokens{fi::kThinkCloseToken},
                                  tokenizer.encode_trusted("4"), Tokens{fi::kEosToken}});
    program.attempts    = {response, response};
    // Put a pending UTF-8 lead byte on the round that proves the retry.
    program.attempts.front()[threshold] = incomplete_utf8_token(tokenizer);
    program.exclusions.resize(2);
    for (std::size_t token = 2; token <= threshold + 1; ++token) {
        program.exclusions[0].push_back(token);
        if (token <= threshold) { program.exclusions[1].push_back(token); }
    }
    const auto outcome =
        run(frontend, program, thinking_question(), rt::ReasoningLimitAction::Close, threshold + 4);
    check(outcome.error.empty() && outcome.result.recovery.attempts == 1 &&
              outcome.result.recovery.cycle_exclusions == 2 * threshold - 1 &&
              outcome.result.recovery.discarded_reasoning_tokens == threshold + 1 &&
              outcome.result.recovery.discarded_output_tokens == threshold + 1 &&
              outcome.result.reasoning_limit.used_tokens == thought.size() &&
              outcome.result.content == "4",
          "sustained cycle exclusions must retry before the cap, and the next attempt starts at "
          "zero");
    const auto trigger = std::ranges::find(
        outcome.events, ninfer::RecoveryEventKind::RetryTriggered, &ninfer::RecoveryEvent::kind);
    check(trigger != outcome.events.end() && trigger->attempt_cycle_exclusions == threshold &&
              trigger->exclusion_positions == std::array<std::size_t, 3>{2, 11, 21} &&
              outcome.events.back().kind == ninfer::RecoveryEventKind::Finished &&
              outcome.events.back().cause == "stop" &&
              outcome.events.back().generated_tokens == outcome.result.generated_token_ids.size() &&
              outcome.events.back().attempt_cycle_exclusions == threshold - 1 &&
              outcome.events.back().exclusion_positions == std::array<std::size_t, 3>{23, 32, 0},
          "per-attempt exclusion records must locate committed roots and reset between attempts");

    ScriptProgram failed;
    failed.attempts         = {response, response};
    failed.exclusions       = program.exclusions;
    failed.sampling_failure = std::pair<std::size_t, std::size_t>{1, 12};
    const auto error = run(frontend, failed, thinking_question(), rt::ReasoningLimitAction::Close);
    const auto terminal = std::ranges::find(error.events, ninfer::RecoveryEventKind::Finished,
                                            &ninfer::RecoveryEvent::kind);
    check(error.error == "scripted sampling error" && error.result.recovery.attempts == 1 &&
              terminal != error.events.end() && terminal->cause == "request_error" &&
              terminal->attempt_cycle_exclusions == 11 &&
              terminal->cycle_exclusions == threshold + 11 &&
              terminal->exclusion_positions == std::array<std::size_t, 3>{23, 32, 0} &&
              std::ranges::count(error.events, ninfer::RecoveryEventKind::Finished,
                                 &ninfer::RecoveryEvent::kind) == 1,
          "a failed replacement must log its exact final count between sampling milestones");

    using CompletionFailure = ScriptProgram::CompletionFailure;
    for (const auto& [failure, message] :
         {std::pair{CompletionFailure::Assembly, "scripted result assembly error"},
          std::pair{CompletionFailure::Retirement, "scripted retirement error"}}) {
        ScriptProgram completion;
        completion.attempts           = program.attempts;
        completion.exclusions         = program.exclusions;
        completion.completion_failure = failure;
        const auto failed_completion  = run(frontend, completion, thinking_question(),
                                            rt::ReasoningLimitAction::Close, threshold + 4);
        const auto finished =
            std::ranges::find(failed_completion.events, ninfer::RecoveryEventKind::Finished,
                              &ninfer::RecoveryEvent::kind);
        check(failed_completion.error == message && finished != failed_completion.events.end() &&
                  finished->cause == "engine_error" && finished->generated_tokens != 0 &&
                  finished->generated_tokens == outcome.result.generated_token_ids.size() &&
                  std::ranges::count(failed_completion.events, ninfer::RecoveryEventKind::Finished,
                                     &ninfer::RecoveryEvent::kind) == 1,
              std::string(message) + " must emit one error event with the full token count");
    }
}

void check_forced_tool_responses(const ninfer::GenerationResult& result,
                                 const fi::Tokenizer& tokenizer) {
    using namespace ninfer::serve;
    const auto& native = result.tool_calls.front();
    const ToolCall call{
        .id = "call_check", .name = native.name, .arguments_json = native.arguments_json};
    std::vector<TokenLogprobEntry> scores;
    scores.reserve(result.content_logprobs.size());
    for (const auto& record : result.content_logprobs) {
        scores.push_back({.bytes   = std::string(tokenizer.token_bytes(record.token)),
                          .logprob = record.logprob,
                          .top     = {}});
    }
    const auto chat    = nlohmann::json::parse(make_chat_completion_tool_response(
        "id", "deepseek", 0, result.content, result.reasoning, {call}, {}, nullptr,
        ChatLogprobs{.content = scores, .reasoning = {}}));
    const auto& choice = chat.at("choices").at(0);
    std::string scored_text;
    for (const auto& score : choice.at("logprobs").at("content")) {
        scored_text += score.at("token").get<std::string>();
    }
    check(scored_text == result.content && choice.at("message").at("content") == result.content &&
              choice.at("finish_reason") == "tool_calls",
          "Chat Completions must report scores for published prose and no DSML bytes");

    const auto messages = nlohmann::json::parse(make_messages_response(
        "id", "deepseek", result.content, result.reasoning, {call}, "tool_use", {}));
    const auto& blocks  = messages.at("content");
    check(blocks.size() == 2 && blocks.at(0).at("type") == "text" &&
              blocks.at(0).at("text") == result.content && blocks.at(1).at("type") == "tool_use" &&
              blocks.at(1).at("name") == "check" &&
              blocks.at(1).at("input").at("action") == "ready",
          "Anthropic Messages must report prose before the call, without a framing block");
}

void forced_content_tool_call(const ds::Frontend& frontend, const fi::Tokenizer& tokenizer) {
    ninfer::PromptInput input;
    input.messages = {
        text_message(ninfer::ChatRole::User, "Report readiness with the check tool.")};
    input.options.enable_thinking = false;
    input.options.tool_jsons      = {
        R"({"type":"function","function":{"name":"check","parameters":{"type":"object","properties":{"action":{"type":"string","pattern":"^ready$"}},"required":["action"],"additionalProperties":false}}})"};
    const auto word = tokenizer.encode_trusted(" Proceed").front();
    const Tokens prose(256, word);
    const auto opener = tokenizer.encode_trusted("\n\n<｜DSML｜ calls>\n");
    const auto call   = [&](std::string_view action) {
        return tokenizer.encode_trusted(
            "<｜DSML｜ invoke name=\"check\">\n<｜DSML｜ parameter name=\"action\" "
            "string=\"true\">" +
            std::string(action) + "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>");
    };

    for (const bool valid : {true, false}) {
        ScriptProgram program;
        program.scored       = true;
        program.verification = std::pair<std::size_t, std::size_t>{0, prose.size()};
        program.attempts     = {
            concat({prose, opener, call(valid ? "ready" : "wait"), Tokens{fi::kEosToken}})};
        const auto outcome =
            run(frontend, program, input, rt::ReasoningLimitAction::Close, {}, nullptr, {}, 1000,
                CancelRetry::No, ninfer::OutputDelivery::Streaming);
        const auto& result = outcome.result;
        const auto forced =
            std::ranges::find(outcome.events, ninfer::RecoveryEventKind::ForcedToolCall,
                              &ninfer::RecoveryEvent::kind);
        std::string published;
        Tokens scored;
        for (const auto& delta : outcome.deltas) {
            check(delta.channel == ninfer::OutputChannel::Content && !delta.text.empty(),
                  "forced framing must not emit any deltas");
            published += delta.text;
            for (const auto& score : delta.logprobs) { scored.push_back(score.token); }
        }
        check(scored == prose,
              "streaming Chat scores must cover prose only, not the forced opener");
        std::string expected;
        for (const auto token : prose) { expected += tokenizer.token_bytes(token); }
        check(forced != outcome.events.end() && forced->cause == "repeated_content" &&
                  forced->generated_tokens == prose.size() && result.recovery.forced_tool_call &&
                  result.recovery.attempts == 0 && program.prefilled.size() == 1 &&
                  published == expected,
              "force once at the settled content frontier without replaying or retracting prose: " +
                  outcome.error);
        if (valid) {
            check(outcome.error.empty() &&
                      result.recovery.outcome == ninfer::RecoveryOutcome::ForcedToolCall &&
                      result.content == published && result.reasoning.empty() &&
                      result.reasoning_tokens == 0 && result.reasoning_logprobs.empty() &&
                      std::ranges::equal(result.content_logprobs, prose, {},
                                         &ninfer::TokenLogprob::token) &&
                      result.tool_calls.size() == 1 && result.tool_calls.front().name == "check" &&
                      result.tool_calls.front().arguments_json == R"({"action": "ready"})" &&
                      outcome.widest_decode_round_tokens == 4,
                  "a valid forced block publishes one native tool call across verification: " +
                      outcome.error);
            if (result.tool_calls.size() == 1) { check_forced_tool_responses(result, tokenizer); }
        } else {
            check(outcome.error_kind == ninfer::RequestErrorKind::RecoveryExhausted &&
                      result.recovery.outcome == ninfer::RecoveryOutcome::Exhausted &&
                      result.recovery.cause == "repeated_content" && result.tool_calls.empty() &&
                      std::ranges::any_of(outcome.events,
                                          [](const auto& event) {
                                              return event.tool_grammar &&
                                                     event.tool_grammar->cause ==
                                                         ninfer::ToolGrammarIssue::SchemaInvalid;
                                          }),
                  "the forced block still validates decoded arguments and never retries: " +
                      outcome.error);
        }
    }

    auto repeated = input;
    for (unsigned i = 0; i < 3; ++i) {
        auto assistant = text_message(ninfer::ChatRole::Assistant, "");
        const auto id  = "check_" + std::to_string(i);
        assistant.tool_calls.push_back(
            {.id = id, .name = "check", .arguments_json = R"({"action":"ready"})"});
        auto result         = text_message(ninfer::ChatRole::Tool, "pending");
        result.tool_call_id = id;
        repeated.messages.push_back(std::move(assistant));
        repeated.messages.push_back(std::move(result));
    }
    ScriptProgram relapse;
    relapse.attempts    = {concat({prose, opener, call("ready"), Tokens{fi::kEosToken}}),
                           Tokens(600, word)};
    const auto recurred = run(frontend, relapse, repeated, rt::ReasoningLimitAction::Close);
    check(recurred.error_kind == ninfer::RequestErrorKind::RecoveryExhausted &&
              recurred.result.recovery.cause == "repeated_content" &&
              recurred.result.recovery.attempts == 1 && relapse.prefilled.size() == 2 &&
              std::ranges::count(recurred.events, ninfer::RecoveryEventKind::ForcedToolCall,
                                 &ninfer::RecoveryEvent::kind) == 1 &&
              trigger_count(recurred, "tool_loop_nudge") == 1,
          "a loop after a duplicate-tool nudge must not force a second opener: " + recurred.error);
    check(recurred.result.recovery.discarded_output_tokens == relapse.attempts.front().size() &&
              relapse.prefill_output_tokens.size() == 2 &&
              relapse.prefill_output_tokens.front() == relapse.prefill_output_tokens.back(),
          "the nudge after a forced duplicate call refunds the whole unpublished attempt");

    // A thinking request keeps its whole answer, however repetitive, even in a replacement that
    // opens without reasoning. Findings reports repeat short field lines around new descriptions,
    // which the early detector mistakes for a loop.
    const auto report = tokenizer.encode_trusted(deepseek_tests::findings_report());
    rt::RepeatedAnswerSpan detector;
    check(detector.observe(report, [&](TokenId token) { return tokenizer.token_bytes(token); }),
          "the findings report must exercise the known early false positive");
    auto thinking                    = input;
    thinking.options.enable_thinking = true;
    const auto thought               = tokenizer.encode_trusted("Collect the findings.");
    const auto budget                = static_cast<std::uint32_t>(thought.size());
    const auto answer                = concat({report, Tokens{fi::kEosToken}});
    for (const bool replaced : {false, true}) {
        ScriptProgram program;
        if (replaced) {
            program.attempts = {thought, answer};
        } else {
            program.attempts = {concat({thought, Tokens{fi::kThinkCloseToken}, answer})};
        }
        const auto outcome = run(frontend, program, thinking, rt::ReasoningLimitAction::Retry,
                                 replaced ? budget : budget + 1);
        check(outcome.error.empty() && !outcome.result.recovery.forced_tool_call &&
                  outcome.result.recovery.attempts == (replaced ? 1U : 0U) &&
                  outcome.result.finish_reason == ninfer::FinishReason::StopToken &&
                  outcome.result.tool_calls.empty() &&
                  outcome.result.content == deepseek_tests::findings_report(),
              "a thinking request must publish its repetitive final report unchanged: " +
                  outcome.error);
    }

    input.options.tool_jsons.clear();
    ScriptProgram no_tools;
    no_tools.attempts   = {concat({Tokens(600, word), Tokens{fi::kEosToken}})};
    const auto finished = run(frontend, no_tools, input, rt::ReasoningLimitAction::Close);
    check(finished.error.empty() &&
              finished.result.finish_reason == ninfer::FinishReason::StopToken &&
              finished.result.generated_token_ids.size() == 601 &&
              !finished.result.recovery.forced_tool_call,
          "without enabled tools, a short answer loop must reach its natural stop");

    ScriptProgram long_loop;
    long_loop.attempts = {Tokens(5000, word)};
    const auto failed  = run(frontend, long_loop, input, rt::ReasoningLimitAction::Close);
    constexpr auto exact_frontier =
        rt::RepeatedTokenSpan::window + rt::RepeatedTokenSpan::minimum_repeated_tokens;
    check(
        failed.error_kind == ninfer::RequestErrorKind::RecoveryExhausted &&
            failed.result.recovery.cause == "repeated_content" &&
            !failed.result.recovery.forced_tool_call && !failed.events.empty() &&
            failed.events.back().generated_tokens == exact_frontier,
        "without enabled tools, exact long-span repetition must still exhaust at its old frontier");
}

void answer_cycle_recheck_probes(const fi::Tokenizer& tokenizer) {
    using enum deepseek_tests::AnswerCycleExpectation;
    for (const auto& probe : deepseek_tests::answer_cycle_probes()) {
        const auto tokens = tokenizer.encode_trusted(probe.text);
        rt::RepeatedAnswerSpan detector;
        std::size_t hit = 0;
        for (std::size_t n = 1; n <= tokens.size(); ++n) {
            if (detector.observe(std::span(tokens).first(n),
                                 [&](TokenId token) { return tokenizer.token_bytes(token); })) {
                hit = n;
                break;
            }
        }
        if (probe.expectation == MayDetect) {
            // This known early false positive is confined to tool-enabled requests. It must
            // not be mistaken for a long exact repeat by the tools-off path.
            rt::RepeatedTokenSpan exact;
            check(!exact.observe(tokens), std::string(probe.name) + ": unexpected exact repeat");
            continue;
        }
        const bool expected = probe.expectation == Ignore
                                  ? hit == 0
                                  : hit != 0 && hit <= deepseek_tests::kEarlyAnswerCycleDeadline;
        check(expected, std::string(probe.name) + ": unexpected early detection result");
    }
}

void invalid_tool_output(const ds::Frontend& frontend, const fi::Tokenizer& tokenizer) {
    ninfer::PromptInput input;
    input.messages                = {text_message(ninfer::ChatRole::User, "Check status.")};
    input.options.enable_thinking = true;
    input.options.tool_jsons      = {
        R"({"type":"function","function":{"name":"check","parameters":{"type":"object","properties":{"action":{"type":"string","pattern":"^ready$"}},"required":["action"],"additionalProperties":false}}})"};
    const auto call = [&](std::string_view action, bool is_string = true) {
        return concat({tokenizer.encode_trusted(
                           "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"check\">\n"
                           "<｜DSML｜ parameter name=\"action\" string=\"" +
                           std::string(is_string ? "true" : "false") + "\">" + std::string(action) +
                           "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"),
                       Tokens{fi::kEosToken}});
    };
    const auto invalid = concat({Tokens{fi::kThinkCloseToken}, call(std::string(3000, 'x'))});
    const auto valid   = concat({Tokens{fi::kThinkCloseToken}, call("ready")});
    ScriptProgram program;
    program.attempts     = {invalid, valid};
    const auto recovered = run(frontend, program, input, rt::ReasoningLimitAction::Close);
    const auto get_issue = [](const Outcome& outcome) -> const ninfer::ToolGrammarDiagnostic* {
        for (auto it = outcome.events.rbegin(); it != outcome.events.rend(); ++it) {
            if (it->tool_grammar) { return &*it->tool_grammar; }
        }
        return nullptr;
    };
    const auto* issue  = get_issue(recovered);
    const auto& result = recovered.result;
    check(recovered.error.empty() && result.recovery.attempts == 1 &&
              result.recovery.cause == "tool_schema_invalid" && result.content.empty() &&
              result.tool_calls.size() == 1 &&
              result.tool_calls.front().arguments_json == R"({"action": "ready"})",
          "an admitted invalid argument retries and only the corrected call publishes: " +
              recovered.error);
    require_retry(
        program,
        expected_retry(frontend, input, {}, rt::GenerationRecoveryNotice::ToolSchemaRejected, true),
        "deferred tool schema");
    check(issue && issue->cause == ninfer::ToolGrammarIssue::SchemaInvalid &&
              issue->tool == "check" && issue->parameter == "action" &&
              issue->detail.find("pattern") != std::string::npos && issue->mask_admitted == true &&
              issue->source == ninfer::ToolTokenSource::Decode && issue->outcome == "retried" &&
              issue->retry_disposition == ninfer::ToolRetryDisposition::Replaced &&
              issue->attempt == 1 && issue->excerpt.size() == 2048 &&
              issue->excerpt_offset <= issue->byte_offset &&
              issue->byte_offset - issue->excerpt_offset <= issue->excerpt.size() &&
              issue->token_text.size() == 32 && issue->token_ids.size() == 32,
          "the failure record carries bounded parser context and token provenance");
    const auto trigger = std::ranges::find(
        recovered.events, ninfer::RecoveryEventKind::RetryTriggered, &ninfer::RecoveryEvent::kind);
    check(trigger != recovered.events.end() && trigger->generated_tokens > 32 &&
              trigger->generated_tokens + valid.size() == result.generated_token_ids.size() &&
              result.recovery.discarded_output_tokens == trigger->generated_tokens &&
              program.prefill_output_tokens == std::vector{20000U, 20000U},
          "the full rejected sample prefix remains in usage but is refunded to the replacement");

    ScriptProgram exhausted;
    exhausted.attempts      = {invalid, invalid, invalid};
    const auto failure      = run(frontend, exhausted, input, rt::ReasoningLimitAction::Close);
    const auto* final_issue = get_issue(failure);
    check(failure.error_kind == ninfer::RequestErrorKind::RecoveryExhausted &&
              failure.result.recovery.outcome == ninfer::RecoveryOutcome::Exhausted &&
              failure.result.recovery.cause == "tool_schema_invalid" &&
              failure.result.recovery.attempts == 2 && failure.result.content.empty() &&
              failure.result.tool_calls.empty() && final_issue &&
              final_issue->outcome == "exhausted" && final_issue->attempt == 3 &&
              std::ranges::count(failure.events, ninfer::RecoveryEventKind::ToolGrammar,
                                 &ninfer::RecoveryEvent::kind) == 3 &&
              std::ranges::count_if(failure.events,
                                    [](const auto& event) {
                                        return event.tool_grammar &&
                                               event.tool_grammar->outcome == "retried" &&
                                               event.tool_grammar->retry_disposition ==
                                                   ninfer::ToolRetryDisposition::Exhausted;
                                    }) == 2,
          "deferred argument exhaustion returns typed metadata and one record per failed attempt");

    auto numeric_input               = input;
    numeric_input.options.tool_jsons = {
        R"({"type":"function","function":{"name":"check","parameters":{"type":"object","properties":{"action":{"anyOf":[{"type":"number"},{"type":"array","items":{"type":"number"}}]}},"required":["action"],"additionalProperties":false}}})"};
    const auto raw_overflow    = concat({Tokens{fi::kThinkCloseToken}, call("1e400", false)});
    const auto nested_overflow = concat({Tokens{fi::kThinkCloseToken}, call("[1e400]", false)});
    const auto corrected       = concat({Tokens{fi::kThinkCloseToken}, call("0.1e309", false)});
    const auto is_overflow     = [](const ninfer::ToolGrammarDiagnostic* diagnostic) {
        return diagnostic && diagnostic->cause == ninfer::ToolGrammarIssue::SchemaInvalid &&
               diagnostic->tool == "check" && diagnostic->parameter == "action" &&
               diagnostic->detail == "JSON number outside finite binary64 range" &&
               diagnostic->mask_admitted == true;
    };
    ScriptProgram numeric;
    numeric.attempts = {raw_overflow, nested_overflow, corrected};
    const auto numeric_result =
        run(frontend, numeric, numeric_input, rt::ReasoningLimitAction::Close);
    check(numeric_result.error.empty() && numeric_result.result.recovery.attempts == 2 &&
              numeric_result.result.recovery.cause == "tool_schema_invalid" &&
              numeric_result.result.content.empty() &&
              numeric_result.result.tool_calls.size() == 1 &&
              numeric_result.result.tool_calls.front().arguments_json == R"({"action": 1e+308})" &&
              std::ranges::count_if(numeric_result.events,
                                    [&](const auto& event) {
                                        return event.tool_grammar &&
                                               is_overflow(&*event.tool_grammar) &&
                                               event.tool_grammar->outcome == "retried" &&
                                               event.tool_grammar->retry_disposition ==
                                                   ninfer::ToolRetryDisposition::Replaced;
                                    }) == 2,
          "raw and nested overflow take bounded retries and only the representable call publishes");

    ScriptProgram numeric_exhausted;
    numeric_exhausted.attempts = {raw_overflow, nested_overflow, nested_overflow};
    const auto numeric_failure =
        run(frontend, numeric_exhausted, numeric_input, rt::ReasoningLimitAction::Close);
    const auto* numeric_issue = get_issue(numeric_failure);
    check(numeric_failure.error_kind == ninfer::RequestErrorKind::RecoveryExhausted &&
              numeric_failure.result.recovery.outcome == ninfer::RecoveryOutcome::Exhausted &&
              numeric_failure.result.recovery.cause == "tool_schema_invalid" &&
              numeric_failure.result.recovery.attempts == 2 &&
              numeric_failure.result.content.empty() && numeric_failure.result.tool_calls.empty() &&
              is_overflow(numeric_issue) && numeric_issue->outcome == "exhausted" &&
              numeric_issue->attempt == 3 &&
              std::ranges::count_if(numeric_failure.events,
                                    [&](const auto& event) {
                                        return event.tool_grammar &&
                                               is_overflow(&*event.tool_grammar) &&
                                               event.tool_grammar->retry_disposition ==
                                                   ninfer::ToolRetryDisposition::Exhausted;
                                    }) == 2,
          "persistent overflow exhausts the schema retry budget without publishing rejected calls");

    if (trigger != recovered.events.end()) {
        ScriptProgram limited;
        limited.attempts = {invalid};
        const auto limit = run(frontend, limited, input, rt::ReasoningLimitAction::Close, {},
                               nullptr, {}, static_cast<std::uint32_t>(trigger->generated_tokens));
        const auto guard_rejected = [&](const Outcome& outcome) {
            const auto* diagnostic = get_issue(outcome);
            return outcome.error_kind == ninfer::RequestErrorKind::RecoveryExhausted &&
                   outcome.result.recovery.outcome == ninfer::RecoveryOutcome::Exhausted &&
                   outcome.result.recovery.cause == "tool_schema_invalid" &&
                   outcome.result.recovery.attempts == 0 && diagnostic &&
                   diagnostic->cause == ninfer::ToolGrammarIssue::SchemaInvalid &&
                   diagnostic->outcome == "exhausted" && !diagnostic->retry_disposition;
        };
        check(guard_rejected(limit),
              "a rejection on the last licensed output token must not retry");

        ScriptProgram forced;
        forced.attempts   = {concat({tokenizer.encode_trusted("Think"), invalid})};
        const auto capped = run(frontend, forced, input, rt::ReasoningLimitAction::Close, 1);
        check(
            guard_rejected(capped) && capped.result.reasoning_limit.forced_closes == 1,
            "a forced reasoning close forbids the deferred retry with schema-specific exhaustion");

        const auto partial = concat(
            {Tokens{fi::kThinkCloseToken},
             tokenizer.encode_trusted("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"check\">\n"
                                      "<｜DSML｜ parameter name=\"action\" string=\"true\">re")});
        ScriptProgram truncated;
        truncated.attempts = {invalid, partial};
        const auto short_retry =
            run(frontend, truncated, input, rt::ReasoningLimitAction::Close, {}, nullptr, {},
                static_cast<std::uint32_t>(trigger->generated_tokens + partial.size()));
        const auto* truncation = get_issue(short_retry);
        check(
            short_retry.error.empty() &&
                short_retry.result.finish_reason == ninfer::FinishReason::OutputLimit &&
                short_retry.result.tool_calls.empty() && truncation &&
                truncation->cause == ninfer::ToolGrammarIssue::Truncated &&
                std::ranges::any_of(short_retry.events,
                                    [](const auto& event) {
                                        return event.tool_grammar &&
                                               event.tool_grammar->outcome == "retried" &&
                                               event.tool_grammar->retry_disposition ==
                                                   ninfer::ToolRetryDisposition::Truncated;
                                    }),
            "a retry ending inside a tool block preserves the caller limit and records truncation");
    }
    ScriptProgram cancelled;
    cancelled.attempts      = {invalid, valid};
    const auto cancellation = run(frontend, cancelled, input, rt::ReasoningLimitAction::Close, {},
                                  nullptr, {}, 20000, CancelRetry::Prefill);
    const auto* cancelled_retry = get_issue(cancellation);
    check(cancellation.error.empty() &&
              cancellation.result.finish_reason == ninfer::FinishReason::Cancelled &&
              cancellation.result.tool_calls.empty() && cancelled_retry &&
              cancelled_retry->outcome == "retried" &&
              cancelled_retry->retry_disposition == ninfer::ToolRetryDisposition::Cancelled,
          "cancelling a queued schema retry reports cancellation, not exhaustion");

    ScriptProgram late_cancel;
    late_cancel.attempts = {invalid, invalid, valid};
    const auto late      = run(frontend, late_cancel, input, rt::ReasoningLimitAction::Close, {},
                               nullptr, {}, 20000, CancelRetry::Settlement);
    check(late_cancel.settling_rejected_retry.load(std::memory_order_acquire) &&
              late.error.empty() && late.result.finish_reason == ninfer::FinishReason::Cancelled &&
              late.result.tool_calls.empty() &&
              std::ranges::count_if(late.events,
                                    [](const auto& event) {
                                        return event.tool_grammar &&
                                               event.tool_grammar->retry_disposition ==
                                                   ninfer::ToolRetryDisposition::Cancelled;
                                    }) == 2,
          "cancellation after the rejected retry's snapshot wins at the next boundary");

    ScriptProgram malformed;
    malformed.attempts = {
        concat({Tokens{fi::kThinkCloseToken},
                tokenizer.encode_trusted("\n\n<｜DSML｜ calls>\nnot an invoke")})};
    const auto mismatch = run(frontend, malformed, input, rt::ReasoningLimitAction::Close);
    const auto* framing = get_issue(mismatch);
    check(mismatch.error_kind == ninfer::RequestErrorKind::ToolGrammarMismatch &&
              mismatch.result.recovery.attempts == 0 && framing &&
              framing->cause == ninfer::ToolGrammarIssue::FramingMismatch &&
              framing->mask_admitted == false && framing->outcome == "not_retried",
          "a framing disagreement is a request-local internal error, never a retry");

    if (trigger == recovered.events.end() || trigger->generated_tokens < 2) { return; }
    ScriptProgram mixed;
    mixed.lane_count = mixed.kv_pages = 3;
    mixed.verification                = std::pair{1U, trigger->generated_tokens - 2};
    const auto baseline = concat({Tokens{fi::kThinkCloseToken},
                                  tokenizer.encode_trusted("Baseline."), Tokens{fi::kEosToken}});
    Tokens peer_output;
    for (std::size_t i = 0; i < invalid.size() + 8; ++i) {
        peer_output.push_back(advancing_token(i));
    }
    peer_output.push_back(fi::kEosToken);
    mixed.attempts = {baseline, invalid, peer_output, valid, valid};
    ScriptLoaded loaded{frontend};
    ScriptInstance instance{.program = &mixed, .loaded = &loaded};
    ninfer::EngineOptions options;
    options.max_concurrency = options.max_pending_requests = 3;
    options.max_context                                    = 32768;
    options.generation_recovery                            = true;
    rt::ConcurrentExecutor<ScriptInstance> executor(instance, options);
    const auto submit = [&](const ninfer::PromptInput& chat, bool cache_write) {
        rt::ResolvedRequestOptions request;
        request.execution.requested_output_tokens = 2048;
        request.execution.cache_write             = cache_write;
        auto prompt                               = frontend.prepare(chat);
        const auto summary                        = prompt.summary();
        return executor.submit(std::move(prompt), summary, 0.0, request,
                               ninfer::OutputDelivery::TerminalOnly);
    };
    const auto initial = submit(input, true).wait(nullptr, {});
    check(initial.content == "Baseline.", "a writable retained source is established");
    auto branch_input = input;
    branch_input.messages.push_back(text_message(ninfer::ChatRole::Assistant, "Baseline."));
    branch_input.messages.push_back(text_message(ninfer::ChatRole::User, "Check again."));
    auto peer_input     = input;
    peer_input.messages = {text_message(ninfer::ChatRole::User, "Describe your progress.")};
    peer_input.options.enable_thinking = false;
    peer_input.options.tool_jsons.clear();
    std::latch submissions(1);
    // Even if submission fails, release the worker gate before destroying the executor.
    const auto release_gate = [](std::latch* gate) { gate->count_down(); };
    std::unique_ptr<std::latch, decltype(release_gate)> release(&submissions, release_gate);
    mixed.submissions = &submissions;
    auto branch       = submit(branch_input, false);
    auto peer         = submit(peer_input, false);
    release.reset();
    Outcome verified;
    RecoverySink sink(verified);
    verified.result                = branch.wait(&sink, {});
    const auto other               = peer.wait(nullptr, {});
    const auto* verification_issue = get_issue(verified);
    check(verified.result.recovery.attempts == 1 &&
              verified.result.recovery.cause == "tool_schema_invalid" &&
              verified.result.tool_calls.size() == 1 && verified.result.content.empty() &&
              verified.result.generated_token_ids ==
                  concat({Tokens(invalid.begin(), invalid.begin() + static_cast<std::ptrdiff_t>(
                                                                        trigger->generated_tokens)),
                          valid}) &&
              verification_issue && verification_issue->source == ninfer::ToolTokenSource::Draft &&
              verification_issue->retry_disposition == ninfer::ToolRetryDisposition::Replaced &&
              mixed.peer_settled_with_aborted_row && other.generated_token_ids == peer_output &&
              other.finish_reason == ninfer::FinishReason::StopToken,
          "a mid-verification rejection charges only the failing draft prefix, settles zero, and "
          "retries while the peer commits");
    const auto continuation = submit(branch_input, true).wait(nullptr, {});
    check(mixed.prefilled.size() == 5 && mixed.reused[1] > 0 &&
              mixed.prefill_lanes[0] != mixed.prefill_lanes[1] &&
              mixed.prefill_lanes[0] != mixed.prefill_lanes[3] &&
              mixed.prefill_lanes[0] == mixed.prefill_lanes[4] &&
              continuation.reused_prompt_tokens == mixed.reused[1] &&
              continuation.tool_calls.size() == 1,
          "a disposable retry leaves the original writable continuation reusable at the same "
          "frontier");
}

[[nodiscard]] std::uint32_t output_for_pages(const ds::Frontend& frontend,
                                             const ninfer::PromptInput& input,
                                             std::uint32_t pages) {
    const auto tokens = frontend.prepare(input).summary().prompt_tokens;
    if (tokens > pages * kPageTokens) { throw std::logic_error("test prompt exceeds its pages"); }
    return pages * kPageTokens - tokens + 1;
}

// Scripted admissions use the same page rounding as the production completion reservation.
[[nodiscard]] auto submit_paged(rt::ConcurrentExecutor<ScriptInstance>& executor,
                                const ds::Frontend& frontend, const ninfer::PromptInput& input,
                                std::uint32_t output, bool cache_write = true,
                                std::optional<std::uint32_t> thinking_budget = {}) {
    auto prompt        = frontend.prepare(input);
    const auto summary = prompt.summary();
    rt::ResolvedRequestOptions request;
    request.execution.requested_output_tokens = output;
    request.execution.cache_write             = cache_write;
    request.output.thinking_token_budget      = thinking_budget;
    return executor.submit(std::move(prompt), summary, 0.0, request,
                           ninfer::OutputDelivery::TerminalOnly);
}

[[nodiscard]] ninfer::PromptInput plain_question(std::string text) {
    ninfer::PromptInput input;
    input.options.enable_thinking = false;
    input.messages.push_back(text_message(ninfer::ChatRole::User, std::move(text)));
    return input;
}

void queued_tool_retries(const ds::Frontend& frontend, const ninfer::PromptInput& poll,
                         const Tokens& candidate) {
    const auto expected      = expected_retry(frontend, poll, poll.messages[1].tool_calls,
                                              rt::GenerationRecoveryNotice::ToolLoopNudge, true);
    const auto prompt_tokens = frontend.prepare(poll).summary().prompt_tokens;
    const auto growth        = retry_page_growth(prompt_tokens, expected);
    const auto retained_pages =
        pages_for(prompt_tokens + static_cast<std::uint32_t>(candidate.size()) - 1);
    check(growth.retry_pages > growth.original_pages &&
              growth.retry_pages + retained_pages <= 2 * growth.original_pages,
          "the first replacement must fit physical pages but exceed the peers' combined claims");
    std::latch submissions(1);
    ScriptProgram program;
    program.submissions   = &submissions;
    program.paged_context = true;
    program.lane_count    = 2;
    program.kv_pages      = 2 * growth.original_pages;
    program.attempts      = {candidate, candidate, candidate};
    ScriptLoaded loaded{frontend};
    ScriptInstance instance{.program = &program, .loaded = &loaded};
    ninfer::EngineOptions options;
    options.max_concurrency     = program.lane_count;
    options.max_context         = kContextCapacity;
    options.generation_recovery = true;
    rt::ConcurrentExecutor<ScriptInstance> executor(instance, options);
    const auto release_gate = [](std::latch* gate) { gate->count_down(); };
    std::unique_ptr<std::latch, decltype(release_gate)> release(&submissions, release_gate);
    auto first = submit_paged(executor, frontend, poll, growth.original_output);
    auto peer  = submit_paged(executor, frontend, poll, growth.original_output);
    release.reset();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    const ninfer::CancellationView cancel(
        [&] { return std::chrono::steady_clock::now() >= deadline; });
    try {
        (void)first.wait(nullptr, cancel);
        check(false, "the first queued retry must not spend its trimmed peer's entitlement");
    } catch (const ninfer::RequestError& error) {
        check(error.kind() == ninfer::RequestErrorKind::RecoveryExhausted &&
                  std::string_view(error.what()).find(rt::kRecoveryKvExhausted) !=
                      std::string_view::npos &&
                  error.recovery().attempts == 0,
              "the first retry must exhaust on KV shortage before prefill");
    }
    const auto second = peer.wait(nullptr, cancel);
    check(second.recovery.outcome == ninfer::RecoveryOutcome::AffirmedRepeat &&
              second.tool_calls.size() == 1 && program.prefilled.size() == 3 &&
              program.prefilled.back() == expected &&
              program.prefill_lanes.back() == program.prefill_lanes[1],
          "the second queued retry must have its full entitlement after the first is rejected");
}

void cancel_funded_retry(const ds::Frontend& frontend, const ninfer::PromptInput& input,
                         const Tokens& reasoning, const Tokens& answer,
                         const RetryPageGrowth& growth, std::uint32_t thinking_budget) {
    const auto competing = plain_question("May I enter while the retry runs?");
    const auto follow_up = plain_question("Use the entire available pool.");
    ScriptProgram::RamProbe ram;
    ram.peer_submitted.store(true);
    ram.capture_ready.store(true);
    ScriptProgram program;
    program.ram           = &ram;
    program.paged_context = true;
    program.lane_count    = 2;
    program.kv_pages      = growth.retry_pages + 1;
    program.attempts      = {reasoning, answer, answer};
    ScriptLoaded loaded{frontend};
    ScriptInstance instance{.program = &program, .loaded = &loaded};
    ninfer::EngineOptions options;
    options.max_concurrency     = program.lane_count;
    options.max_context         = kContextCapacity;
    options.generation_recovery = true;
    options.pending_timeout_ms  = 250;
    rt::ConcurrentExecutor<ScriptInstance> executor(instance, options,
                                                    rt::ReasoningLimitAction::Retry);
    const auto deadline  = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    const auto timed_out = [&] { return std::chrono::steady_clock::now() >= deadline; };
    const ninfer::CancellationView cancel(timed_out);
    auto source =
        submit_paged(executor, frontend, input, growth.original_output, true, thinking_budget);
    while (!ram.peer_decoding.load() && !timed_out()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    check(ram.peer_decoding.load(), "the grown replacement must be decoding before competition");
    // The old entitlement would say the head fits, contradicting the physical pool. The grown
    // entitlement must instead let admission protect the blocked head until its queue deadline.
    const auto competing_pages = program.kv_pages - growth.original_pages;
    auto head = submit_paged(executor, frontend, competing,
                             output_for_pages(frontend, competing, competing_pages));
    try {
        (void)head.wait(nullptr, cancel);
        check(false, "the grown retry must block the competing admission");
    } catch (const ninfer::RequestError& error) {
        check(error.kind() == ninfer::RequestErrorKind::QueueTimeout,
              "a head blocked by the grown entitlement must time out in the queue");
    }
    const auto cancelled = source.wait(nullptr, ninfer::CancellationView([] { return true; }));
    check(cancelled.finish_reason == ninfer::FinishReason::Cancelled &&
              cancelled.recovery.attempts == 1,
          "cancellation must settle a live, funded replacement");
    const auto admitted = submit_paged(executor, frontend, follow_up,
                                       output_for_pages(frontend, follow_up, program.kv_pages))
                              .wait(nullptr, cancel);
    check(admitted.content == "Four." && program.prefilled.size() == 3 &&
              program.prefill_output_tokens[1] == growth.original_output,
          "cancelling the grown retry must leave the whole pool available for a follow-up");
}

void disposable_notice_retry(const ds::Frontend& frontend, const Tokens& reasoning,
                             const Tokens& answer) {
    auto input = thinking_question();
    // Keep the failed turn's open header in the splice so the disposable frontier matches.
    input.options.preserve_thinking = true;
    const auto prompt_tokens        = frontend.prepare(input).summary().prompt_tokens;
    const auto expected =
        expected_retry(frontend, input, {}, rt::GenerationRecoveryNotice::ReasoningLimit, false);
    const auto growth       = retry_page_growth(prompt_tokens, expected);
    const auto warm         = concat({Tokens{fi::kThinkCloseToken}, answer});
    const auto prompt_pages = pages_for(prompt_tokens);
    const auto ancestor_pages =
        pages_for(prompt_tokens + static_cast<std::uint32_t>(warm.size()) - 1);
    for (const bool spare : {false, true}) {
        ScriptProgram program;
        program.paged_context = true;
        program.lane_count    = spare ? 3 : 2;
        program.kv_pages      = ancestor_pages + growth.retry_pages + (spare ? prompt_pages : 0);
        program.attempts      = {warm, reasoning, answer, warm};
        ScriptLoaded loaded{frontend};
        ScriptInstance instance;
        instance.program = &program;
        instance.loaded  = &loaded;
        ninfer::EngineOptions options;
        options.max_concurrency     = program.lane_count;
        options.max_context         = kContextCapacity;
        options.generation_recovery = true;
        rt::ConcurrentExecutor<ScriptInstance> executor(instance, options,
                                                        rt::ReasoningLimitAction::Retry);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        const ninfer::CancellationView cancel(
            [&] { return std::chrono::steady_clock::now() >= deadline; });
        const auto warm_output = static_cast<std::uint32_t>(warm.size()) + 1;
        check(submit_paged(executor, frontend, input, warm_output)
                      .wait(nullptr, cancel)
                      .finish_reason == ninfer::FinishReason::StopToken,
              "the writable ancestor must be retained before the disposable turn");
        const auto branch =
            submit_paged(executor, frontend, input, growth.original_output, false, 1)
                .wait(nullptr, cancel);
        const auto next =
            submit_paged(executor, frontend, input, warm_output).wait(nullptr, cancel);
        check(branch.content == "Four." && branch.reasoning_limit.retries == 1 &&
                  branch.reasoning_tokens == 1 && branch.reasoning_limit.used_tokens == 0 &&
                  branch.recovery.discarded_output_tokens == 1 && program.prefilled.size() == 4 &&
                  program.prefilled[2] == expected &&
                  program.prefill_output_tokens[2] == growth.original_output,
              "a disposable notice retry must refund its first reasoning token");
        check(program.prefill_lanes.size() == 4 && program.reused[1] == program.turn_frontiers[0] &&
                  program.prefill_lanes[0] != program.prefill_lanes[1] &&
                  program.prefill_lanes[2] != program.prefill_lanes[0] &&
                  (program.prefill_lanes[2] != program.prefill_lanes[1]) == spare &&
                  program.reused[2] == (spare ? prompt_tokens : 0) &&
                  program.prefill_lanes[3] == program.prefill_lanes[0] &&
                  next.reused_prompt_tokens == program.turn_frontiers[0],
              "the retry must fork the disposable frontier or rebuild its own lane without "
              "changing the ancestor");
    }
}

void retry_capture_pressure(const ds::Frontend& frontend, const ninfer::PromptInput& input,
                            const Tokens& first, const Tokens& answer,
                            rt::GenerationRecoveryNotice notice, std::uint32_t cap,
                            std::span<const ninfer::ToolCall> rejected) {
    using rt::GenerationRecoveryNotice;
    const bool before_close  = notice == GenerationRecoveryNotice::RepeatedReasoning;
    const bool capped_nudge  = notice == GenerationRecoveryNotice::ToolLoopNudge;
    const auto action        = notice == GenerationRecoveryNotice::ReasoningLimit
                                   ? rt::ReasoningLimitAction::Retry
                                   : rt::ReasoningLimitAction::Close;
    const auto expected      = expected_retry(frontend, input, rejected, notice, before_close);
    const auto prompt_tokens = frontend.prepare(input).summary().prompt_tokens;
    const auto growth        = retry_page_growth(prompt_tokens, expected);
    const auto committed     = capped_nudge ? first.size() : cap;
    const auto replacement = before_close ? concat({Tokens{fi::kThinkCloseToken}, answer}) : answer;
    const auto peer        = plain_question("Work independently.");
    const auto competing   = plain_question("May I enter while the capture waits?");
    const auto follow_up   = plain_question("Use the entire available pool.");
    const auto peer_output = 1024U;
    const auto peer_pages =
        pages_for(frontend.prepare(peer).summary().prompt_tokens + peer_output - 1);
    std::string cached_text;
    for (int i = 0; i < 64; ++i) { cached_text += "Retained context. "; }
    const auto victim        = plain_question(std::move(cached_text));
    const auto answer_tokens = static_cast<std::uint32_t>(answer.size());
    const auto victim_pages =
        pages_for(frontend.prepare(victim).summary().prompt_tokens + answer_tokens - 1);
    check(victim_pages >= growth.retry_pages - growth.original_pages,
          "the captured victim must have enough pages to cover growth");
    // The competitor fits physically and uses exactly the remaining original entitlement,
    // but it does not fit beside the pending replacement claim.
    const auto competing_output = output_for_pages(frontend, competing, victim_pages);
    check(growth.original_pages >= pages_for(prompt_tokens) + victim_pages,
          "the competitor must fit physically without releasing the captured victim");

    enum class Case { ActiveShortage, Captured, Cancelled };
    for (const auto test_case : {Case::ActiveShortage, Case::Captured, Case::Cancelled}) {
        if ((before_close && test_case == Case::ActiveShortage) ||
            (capped_nudge && test_case != Case::Captured)) {
            continue;
        }
        const bool with_victim = test_case != Case::ActiveShortage;
        ScriptProgram::RamProbe ram;
        ram.peer_submitted.store(true);
        ram.peer_script = with_victim ? 1 : 0;
        ScriptProgram program;
        program.ram           = &ram;
        program.paged_context = true;
        program.lane_count    = test_case == Case::Captured ? 4 : (with_victim ? 3 : 2);
        program.kv_pages = growth.original_pages + peer_pages + (with_victim ? victim_pages : 0);
        if (with_victim) { program.attempts.push_back(answer); }
        program.attempts.insert(program.attempts.end(), {{answer.front()}, first, replacement});
        if (test_case == Case::Captured) { program.attempts.push_back(answer); }
        if (before_close) {
            program.exclusions = {{}, {}, {2}};
            if (test_case == Case::Cancelled) { program.attempts.back() = replacement; }
        }
        ScriptLoaded loaded{frontend};
        ScriptInstance instance;
        instance.program = &program;
        instance.loaded  = &loaded;
        ninfer::EngineOptions options;
        options.max_concurrency     = program.lane_count;
        options.max_context         = kContextCapacity;
        options.generation_recovery = true;
        options.pending_timeout_ms  = 500;
        rt::ConcurrentExecutor<ScriptInstance> executor(instance, options, action);
        const auto deadline  = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        const auto timed_out = [&] { return std::chrono::steady_clock::now() >= deadline; };
        const ninfer::CancellationView cancel(timed_out);
        if (with_victim) {
            check(submit_paged(executor, frontend, victim, answer_tokens)
                          .wait(nullptr, cancel)
                          .finish_reason == ninfer::FinishReason::StopToken,
                  "the pressure victim must finish and retain its pages");
        }
        auto working = submit_paged(executor, frontend, peer, peer_output);
        auto source  = submit_paged(executor, frontend, input, growth.original_output, true, cap);
        if (!with_victim) {
            try {
                (void)source.wait(nullptr, cancel);
                check(false, "the active peer's pages cannot fund retry growth");
            } catch (const ninfer::RequestError& error) {
                check(error.kind() == ninfer::RequestErrorKind::RecoveryExhausted &&
                          std::string_view(error.what()).find(rt::kRecoveryKvExhausted) !=
                              std::string_view::npos,
                      "active pressure must exhaust with a KV shortage");
            }
        } else {
            while (ram.polls.load() < 2 && !timed_out()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            check(ram.polls.load() >= 2 && ram.captures.load() == 1 &&
                      !ram.released_while_reading.load(),
                  "growth must wait for the victim's copy while the active peer runs");
            if (test_case == Case::Captured) {
                auto head = submit_paged(executor, frontend, competing, competing_output);
                const ninfer::CancellationView cancel_if_admitted([&] {
                    if (executor.runtime_stats().running_requests == 3 || timed_out()) {
                        // Settle the fence before cancelling an incorrectly admitted copy-hold.
                        ram.capture_ready.store(true);
                        return true;
                    }
                    return false;
                });
                try {
                    (void)head.wait(nullptr, cancel_if_admitted);
                    check(false, "the pending replacement claim must block fresh admission");
                } catch (const ninfer::RequestError& error) {
                    check(error.kind() == ninfer::RequestErrorKind::QueueTimeout,
                          "the competing head must time out while the capture is pending");
                }
                ram.capture_ready.store(true);
                const auto recovered = source.wait(nullptr, cancel);
                const auto cause     = capped_nudge   ? "tool_loop_nudge"
                                       : before_close ? "repeated_reasoning"
                                                      : "reasoning_limit";
                check(!recovered.content.empty() && recovered.recovery.attempts == 1 &&
                          recovered.recovery.cause == cause &&
                          recovered.reasoning_limit.forced_closes == (capped_nudge ? 1U : 0U) &&
                          recovered.generated_token_ids.size() == committed + replacement.size() &&
                          program.prefilled.size() == 4 && program.prefilled.back() == expected &&
                          program.prefill_output_tokens.back() == growth.original_output,
                      "the settled capture must fund the queued replacement with its exact "
                      "prompt and refunded allowance");
            } else {
                const auto cancelled =
                    source.wait(nullptr, ninfer::CancellationView([] { return true; }));
                check(cancelled.finish_reason == ninfer::FinishReason::Cancelled &&
                          ram.captures.load() == 1 && !ram.released_while_reading.load(),
                      "cancelling growth must not release pages that a capture is reading");
                if (before_close) {
                    check(cancelled.generated_token_ids.size() == cap &&
                              cancelled.recovery.cycle_exclusions == 1 &&
                              cancelled.recovery.attempts == 0,
                          "cancel the settled reasoning attempt before its replacement starts");
                }
                ram.capture_ready.store(true);
            }
        }
        ram.capture_ready.store(true);
        ram.finish_peer.store(true);
        check(working.wait(nullptr, cancel).finish_reason == ninfer::FinishReason::StopToken,
              "the active peer must survive the retry transaction");
        const bool check_checkpoint = before_close && test_case == Case::Cancelled;
        const auto& next            = check_checkpoint ? input : follow_up;
        const auto admitted = submit_paged(executor, frontend, next,
                                           output_for_pages(frontend, next, program.kv_pages))
                                  .wait(nullptr, cancel);
        const auto expected_prefills = with_victim ? (test_case == Case::Captured ? 5U : 4U) : 3U;
        check(!admitted.content.empty() && program.prefilled.size() == expected_prefills &&
                  !ram.released_while_reading.load(),
              "a subsequent full-pool admission must not lose pages after retry settlement");
        if (check_checkpoint) {
            check(admitted.reused_prompt_tokens == frontend.prepare(input).turn_frontier(),
                  "cancelling a pre-close retry must retain its exact turn checkpoint");
        }
    }
}

void retry_respects_admission_frontier(const ds::Frontend& frontend,
                                       const ninfer::PromptInput& input, const Tokens& script,
                                       const Tokens& answer, const RetryPageGrowth& growth,
                                       std::optional<std::uint32_t> thinking_budget,
                                       const ninfer::PromptInput* unedited_next) {
    const auto donor          = plain_question("Finish first.");
    const auto survivor       = plain_question("Continue working.");
    const auto head           = plain_question("Wait for the donor's reservation.");
    const auto donor_pages    = growth.original_pages + 1;
    const auto survivor_pages = donor_pages + 4;
    const auto head_pages     = donor_pages + growth.retry_pages - growth.original_pages;
    ScriptProgram::RamProbe ram;
    ram.peer_submitted.store(true);
    ram.capture_ready.store(true);
    std::latch pending(1);
    ScriptProgram program;
    program.ram           = &ram;
    program.submissions   = &pending;
    program.paged_context = true;
    program.lane_count    = 3;
    program.kv_pages      = donor_pages + survivor_pages + growth.retry_pages;
    Tokens donor_output;
    for (std::size_t i = 0; i < script.size() + 8; ++i) {
        donor_output.push_back(advancing_token(i));
    }
    donor_output.push_back(fi::kEosToken);
    program.attempts = {std::move(donor_output), {answer.front()}, script, answer};
    if (unedited_next) {
        program.attempts.push_back(concat({Tokens{fi::kThinkCloseToken}, answer}));
    }
    ScriptLoaded loaded{frontend};
    ScriptInstance instance;
    instance.program = &program;
    instance.loaded  = &loaded;
    ninfer::EngineOptions options;
    options.max_concurrency      = program.lane_count;
    options.max_pending_requests = 4;
    options.max_context          = kContextCapacity;
    options.generation_recovery  = true;
    rt::ConcurrentExecutor<ScriptInstance> executor(instance, options,
                                                    rt::ReasoningLimitAction::Retry);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    const ninfer::CancellationView cancel(
        [&] { return std::chrono::steady_clock::now() >= deadline; });
    const auto release_gate = [](std::latch* gate) { gate->count_down(); };
    std::unique_ptr<std::latch, decltype(release_gate)> release(&pending, release_gate);
    auto first =
        submit_paged(executor, frontend, donor, output_for_pages(frontend, donor, donor_pages));
    auto peer = submit_paged(executor, frontend, survivor,
                             output_for_pages(frontend, survivor, survivor_pages));
    auto queued =
        submit_paged(executor, frontend, head, output_for_pages(frontend, head, head_pages));
    auto backfill =
        submit_paged(executor, frontend, input, growth.original_output, true, thinking_budget);
    release.reset();
    try {
        (void)backfill.wait(nullptr, cancel);
        check(false,
              "physically feasible growth must not spend the protected head's shadow budget");
    } catch (const ninfer::RequestError& error) {
        check(
            error.kind() == ninfer::RequestErrorKind::RecoveryExhausted &&
                std::string_view(error.what()).find(rt::kRecoveryKvExhausted) !=
                    std::string_view::npos,
            "persistent backfill must exhaust if its replacement would block the frozen frontier");
    }
    check(first.wait(nullptr, cancel).finish_reason == ninfer::FinishReason::StopToken &&
              !queued.wait(nullptr, cancel).content.empty(),
          "the protected head must enter when the donor releases, before the survivor finishes");
    if (unedited_next) {
        const auto next =
            submit_paged(executor, frontend, *unedited_next, 64).wait(nullptr, cancel);
        check(next.reused_prompt_tokens == frontend.prepare(input).turn_frontier() &&
                  next.content == "Result pending.",
              "a rejected edited retry must leave its untouched checkpoint reusable");
    }
    ram.finish_peer.store(true);
    check(peer.wait(nullptr, cancel).finish_reason == ninfer::FinishReason::StopToken,
          "the head must leave the surviving incumbent runnable");
}

void reasoning_limit(const ds::Frontend& frontend, const fi::Tokenizer& tokenizer) {
    ScriptProgram program;
    program.attempts = {tokenizer.encode_trusted("step0 step1 step2 step3 step4"),
                        concat({tokenizer.encode_trusted("Four."), Tokens{fi::kEosToken}})};
    const ninfer::PromptInput input        = thinking_question();
    constexpr std::uint32_t thinking_limit = 3;
    const auto expected =
        expected_retry(frontend, input, {}, rt::GenerationRecoveryNotice::ReasoningLimit, false);
    const auto growth =
        retry_page_growth(frontend.prepare(input).summary().prompt_tokens, expected);
    program.paged_context = true;
    program.kv_pages      = growth.retry_pages;
    const Outcome outcome = run(frontend, program, input, rt::ReasoningLimitAction::Retry,
                                thinking_limit, nullptr, {}, growth.original_output);
    const ninfer::GenerationResult& result = outcome.result;
    check(outcome.error.empty(), "reasoning limit: request failed: " + outcome.error);
    check(result.finish_reason == ninfer::FinishReason::StopToken &&
              result.stop_token_kind == ninfer::StopTokenKind::Eos && result.content == "Four." &&
              result.recovery.attempts == 1 && result.reasoning_limit.retries == 1 &&
              result.reasoning_limit.used_tokens == 0 && result.reasoning_limit.limit_reached &&
              result.reasoning_tokens == 3,
          "reasoning limit: the budget retries once without reasoning ('" + result.content +
              "', used " + std::to_string(result.reasoning_limit.used_tokens) + ")");
    require_retry(program, expected, "reasoning limit");
    check(program.prefill_output_tokens.size() == 2 &&
              program.prefill_output_tokens.back() == growth.original_output &&
              result.reasoning.empty() && result.recovery.discarded_output_tokens == thinking_limit,
          "the reasoning-limit notice must fund the refunded output allowance");
    disposable_notice_retry(frontend, program.attempts[0], program.attempts[1]);
    retry_capture_pressure(frontend, input, program.attempts[0], program.attempts[1],
                           rt::GenerationRecoveryNotice::ReasoningLimit, 1);
    retry_capture_pressure(frontend, input, program.attempts[0], program.attempts[1],
                           rt::GenerationRecoveryNotice::RepeatedReasoning, 2);
    cancel_funded_retry(frontend, input, program.attempts[0], program.attempts[1], growth,
                        thinking_limit);
    retry_respects_admission_frontier(frontend, input, program.attempts[0], program.attempts[1],
                                      growth, thinking_limit);
}

std::string text_of(const fi::Tokenizer& tokenizer, std::span<const TokenId> tokens) {
    std::string text;
    for (const TokenId token : tokens) { text += tokenizer.token_bytes(token); }
    return text;
}

std::string streamed(const Outcome& outcome, ninfer::OutputChannel channel) {
    std::string text;
    for (const auto& delta : outcome.deltas) {
        if (delta.channel == channel) { text += delta.text; }
    }
    return text;
}

std::vector<ninfer::RecoveryEvent> loop_events(const Outcome& outcome) {
    std::vector<ninfer::RecoveryEvent> events;
    std::ranges::copy_if(outcome.events, std::back_inserter(events),
                         [](const auto& event) { return event.loop.has_value(); });
    return events;
}

Tokens repeat(const Tokens& unit, std::size_t copies) {
    Tokens tokens;
    for (std::size_t copy = 0; copy < copies; ++copy) {
        tokens.insert(tokens.end(), unit.begin(), unit.end());
    }
    return tokens;
}

void reasoning_loop_cuts(const ds::Frontend& frontend, const fi::Tokenizer& tokenizer) {
    using enum ninfer::OutputDelivery;
    const auto input   = thinking_question();
    const auto prompt  = frontend.prepare(input);
    const auto thought = tokenizer.encode_trusted("Compare the two numbers first.");
    const auto rest    = tokenizer.encode_trusted(". Four is larger.");
    const auto answer  = concat(
        {Tokens{fi::kThinkCloseToken}, tokenizer.encode_trusted("4"), Tokens{fi::kEosToken}});
    const Tokens unit = tokenizer.encode_trusted(" check the sum again");
    check(unit.size() >= 3 && unit.size() <= 8, "the loop unit must fit the short period");

    for (const std::size_t period : {std::size_t{1}, unit.size()}) {
        for (const bool speculative : {false, true}) {
            for (const auto delivery : {TerminalOnly, Streaming}) {
                const Tokens word(unit.begin(), unit.begin() + static_cast<std::ptrdiff_t>(period));
                ScriptProgram program;
                program.speculative      = speculative;
                program.scored           = true;
                program.scored_reasoning = true;
                // A scripted wide round can reach EOS past the close, which a real one would mask.
                program.enforce_suppression = !speculative;
                // The excluded token is available again right after the first sample.
                program.attempts   = {concat({thought, repeat(word, 400)}),
                                      concat({rest, word, rest, answer})};
                const auto outcome = run(frontend, program, input, rt::ReasoningLimitAction::Close,
                                         8192, nullptr, {}, 20000, CancelRetry::No, delivery);
                const auto& result = outcome.result;
                const auto label   = "reasoning loop of period " + std::to_string(period) +
                                     (speculative ? ", speculative: " : ": ") + outcome.error;
                check(outcome.error.empty() && program.prefilled.size() == 2, label);
                if (program.prefilled.size() != 2) { continue; }
                const std::size_t kept = program.prefilled[1].size() - prompt.token_ids().size();
                const auto first_copy  = thought.size() + period;
                // The hold starts with the round whose tail has repeated for eight tokens.
                check(kept >= first_copy && kept <= first_copy + 8 &&
                          program.prefilled[1] ==
                              concat({program.prefilled[0],
                                      Tokens(program.attempts[0].begin(),
                                             program.attempts[0].begin() +
                                                 static_cast<std::ptrdiff_t>(kept))}) &&
                          program.reused[1] == program.turn_frontiers[0],
                      label +
                          ": the prompt keeps the reasoning before the loop and its checkpoint");
                check(std::ranges::find(program.prefill_suppressed[1], program.attempts[0][kept]) !=
                              program.prefill_suppressed[1].end() &&
                          program.prefill_output_tokens[1] == 20000 - kept,
                      label + ": the next copy is excluded once and kept tokens stay charged");
                const auto expected =
                    concat({Tokens(program.attempts[0].begin(),
                                   program.attempts[0].begin() + static_cast<std::ptrdiff_t>(kept)),
                            rest, word, rest});
                check(result.content == "4" && result.reasoning == text_of(tokenizer, expected) &&
                          std::ranges::equal(result.reasoning_logprobs, expected, {},
                                             &ninfer::TokenLogprob::token) &&
                          (delivery == TerminalOnly ||
                           streamed(outcome, ninfer::OutputChannel::Reasoning) == result.reasoning),
                      label + ": one continuous reasoning text with exact scores");
                const auto& stats = result.recovery;
                const auto events = loop_events(outcome);
                check(stats.attempts == 0 && stats.outcome == ninfer::RecoveryOutcome::None &&
                          stats.reasoning_loop_cuts == 1 && stats.prefill_samples == 1 &&
                          stats.discarded_output_tokens == stats.discarded_reasoning_tokens &&
                          kept + stats.discarded_output_tokens + program.attempts[1].size() ==
                              result.generated_token_ids.size() &&
                          result.reasoning_limit.used_tokens == expected.size() &&
                          result.reasoning_limit.prior_attempt_tokens ==
                              stats.discarded_reasoning_tokens &&
                          result.reasoning_tokens ==
                              expected.size() + stats.discarded_reasoning_tokens,
                      label + ": the dropped tokens are refunded without using an attempt");
                check(events.size() == 1 && events[0].kind == ninfer::RecoveryEventKind::LoopCut &&
                          events[0].cause == "reasoning_loop" &&
                          events[0].loop->position == first_copy + 1 &&
                          events[0].loop->period == period && events[0].loop->repeated == 128 &&
                          events[0].loop->kept_tokens == kept &&
                          events[0].generated_tokens <= first_copy + 128 + 3,
                      label + ": the event names the cause and position");
            }
        }
    }

    const Tokens word{unit.front()};
    {
        // Three cuts continue the reasoning; the fourth loop closes it and keeps all of it.
        ScriptProgram program;
        const auto loop    = concat({rest, repeat(word, 400)});
        program.attempts   = {loop, loop, loop, loop, Tokens(answer.begin() + 1, answer.end())};
        const auto outcome = run(frontend, program, input, rt::ReasoningLimitAction::Close, 8192,
                                 nullptr, {}, 20000, CancelRetry::No, Streaming);
        const auto& stats  = outcome.result.recovery;
        const auto events  = loop_events(outcome);
        check(outcome.error.empty() && outcome.result.content == "4" && stats.attempts == 0 &&
                  stats.reasoning_loop_cuts == 3 && stats.reasoning_loop_closes == 1 &&
                  outcome.result.reasoning_limit.forced_closes == 0 && events.size() == 4 &&
                  events.back().cause == "reasoning_loop_closed" &&
                  program.prefilled.back().back() == fi::kThinkCloseToken &&
                  program.prefill_suppressed.back().size() < program.prefill_suppressed[1].size() &&
                  streamed(outcome, ninfer::OutputChannel::Reasoning) == outcome.result.reasoning,
              "a persistent loop closes the reasoning instead of failing: " + outcome.error);
        std::size_t generated = 0;
        for (const auto& event : events) { generated += event.loop->kept_tokens; }
        check(generated > 0 &&
                  outcome.result.reasoning.size() < 4 * text_of(tokenizer, rest).size() +
                                                        4 * 10 * text_of(tokenizer, word).size(),
              "each cut leaves only the first copies of its loop");
    }
    {
        // A repetition that ends by itself is delayed, never changed.
        ScriptProgram program;
        program.speculative = true;
        const auto thinking = concat({thought, repeat(word, 100), rest});
        program.attempts    = {concat({thinking, answer})};
        const auto outcome  = run(frontend, program, input, rt::ReasoningLimitAction::Close, 8192,
                                  nullptr, {}, 20000, CancelRetry::No, Streaming);
        check(outcome.error.empty() && outcome.events.empty() && program.prefilled.size() == 1 &&
                  streamed(outcome, ninfer::OutputChannel::Reasoning) ==
                      text_of(tokenizer, thinking) &&
                  outcome.result.content == "4",
              "a repetition below the threshold publishes in full: " + outcome.error);
    }
    {
        // The limit releases withheld text.
        ScriptProgram program;
        program.attempts    = {concat({thought, repeat(word, 400)})};
        const auto limit    = static_cast<std::uint32_t>(thought.size() + 60);
        const auto outcome  = run(frontend, program, input, rt::ReasoningLimitAction::Close, {},
                                  nullptr, {}, limit, CancelRetry::No, Streaming);
        const auto expected = text_of(
            tokenizer, std::span(program.attempts[0]).first(static_cast<std::size_t>(limit)));
        check(outcome.error.empty() &&
                  outcome.result.finish_reason == ninfer::FinishReason::OutputLimit &&
                  streamed(outcome, ninfer::OutputChannel::Reasoning) == expected,
              "the output limit publishes the withheld repetition: " + outcome.error);
    }
    {
        // Without prefix reuse the reply finishes exactly as it would without the rule.
        ScriptProgram program;
        program.allow_reuse = false;
        const auto thinking = concat({thought, repeat(word, 300), rest});
        program.attempts    = {concat({thinking, answer})};
        const auto outcome  = run(frontend, program, input, rt::ReasoningLimitAction::Close, 8192,
                                  nullptr, {}, 20000, CancelRetry::No, Streaming);
        const auto events   = loop_events(outcome);
        check(outcome.error.empty() && outcome.result.content == "4" && events.size() == 1 &&
                  events[0].kind == ninfer::RecoveryEventKind::LoopKept &&
                  events[0].cause == "reasoning_loop" && outcome.result.recovery.loop_cuts() == 0 &&
                  streamed(outcome, ninfer::OutputChannel::Reasoning) ==
                      text_of(tokenizer, thinking),
              "a loop that cannot be cut runs on to its natural end: " + outcome.error);
    }
    for (const bool long_prompt : {false, true}) {
        // A disposable turn has no checkpoint: only a short prompt is worth prefilling again.
        auto disposable = input;
        if (long_prompt) {
            std::string text;
            for (int line = 0; line < 4000; ++line) {
                text += "item " + std::to_string(line) + "\n";
            }
            disposable.messages.front().parts.front().text = std::move(text);
        }
        ScriptProgram program;
        program.disposable = true;
        program.attempts   = {concat({thought, repeat(word, 300), rest, answer}),
                              concat({rest, answer})};
        const auto outcome = run(frontend, program, disposable, rt::ReasoningLimitAction::Close,
                                 8192, nullptr, {}, 4000);
        check((program.prefilled[0].size() > 16384) == long_prompt, "the long prompt is too short");
        check(outcome.error.empty() && outcome.result.content == "4" &&
                  program.prefilled.size() == (long_prompt ? 1U : 2U) &&
                  program.reused.back() == 0 &&
                  outcome.result.recovery.reasoning_loop_cuts == (long_prompt ? 0U : 1U) &&
                  loop_events(outcome).size() == 1,
              "a disposable turn is cut only when its prompt is short: " + outcome.error);
    }
    {
        ScriptProgram program;
        program.attempts   = {concat({thought, repeat(word, 400)}), concat({rest, answer})};
        const auto outcome = run(frontend, program, input, rt::ReasoningLimitAction::Close, {},
                                 nullptr, {}, 20000, CancelRetry::Prefill, Streaming);
        check(outcome.error.empty() &&
                  outcome.result.finish_reason == ninfer::FinishReason::Cancelled &&
                  outcome.result.content.empty() && outcome.events.back().cause == "cancelled",
              "cancellation wins over a continuation's prefill: " + outcome.error);
    }
    {
        // The cancellation arrives while the round that proves the loop settles, so the next
        // boundary finds the cut still queued.
        ScriptProgram program;
        program.attempts           = {concat({thought, repeat(word, 400)}), answer};
        program.settlement_gate_at = {0, thought.size() + 129};
        const auto outcome = run(frontend, program, input, rt::ReasoningLimitAction::Close, {},
                                 &input, {}, 20000, CancelRetry::Settlement);
        check(outcome.error.empty() &&
                  outcome.result.finish_reason == ninfer::FinishReason::Cancelled &&
                  outcome.result.generated_token_ids.size() == thought.size() + 129 &&
                  loop_events(outcome).empty() && program.prefilled.size() == 2 &&
                  program.reused[1] == program.turn_frontiers[0],
              "cancelling a queued cut keeps the conversation's checkpoint for the next turn: " +
                  outcome.error);
    }
}

void tool_argument_loops(const ds::Frontend& frontend, const fi::Tokenizer& tokenizer) {
    using enum ninfer::OutputDelivery;
    ninfer::PromptInput input;
    input.messages           = {text_message(ninfer::ChatRole::User, "Write the table.")};
    input.options.tool_jsons = {
        R"({"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"text":{"type":"string","minLength":2}},"required":["text"],"additionalProperties":false}}})"};
    const auto head =
        tokenizer.encode_trusted("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write\">\n"
                                 "<｜DSML｜ parameter name=\"text\" string=\"true\">");
    const auto tail =
        tokenizer.encode_trusted("</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>");
    const auto prose         = tokenizer.encode_trusted("Writing it now.");
    const auto thought       = tokenizer.encode_trusted("The table is short.");
    const auto text_argument = [](const std::string& text) {
        return "{\"text\": " + nlohmann::json(text).dump() + "}";
    };

    // Legitimate repetitive data a model may write: zeros, padding, a separator, encoded bytes.
    for (const std::string_view unit_text : {" 0,", "\n\n", "=-", "AAAAAAAAAAAAAAAA", "00 "}) {
        const Tokens unit = tokenizer.encode_trusted(std::string(unit_text));
        check(!unit.empty() && unit.size() <= 4, "the repeated unit must fit the short period");
        for (const bool thinking : {false, true}) {
            for (const bool repeats_again : {false, true}) {
                input.options.enable_thinking = thinking;
                const auto before =
                    thinking ? concat({thought, Tokens{fi::kThinkCloseToken}, prose}) : prose;
                const auto body =
                    repeats_again ? repeat(unit, 900) : tokenizer.encode_trusted("ok");
                const auto redraw = concat({head, body, tail, Tokens{fi::kEosToken}});
                ScriptProgram program;
                program.speculative = thinking;
                program.attempts    = {concat({before, head, repeat(unit, 2000)}), redraw};
                // The continuation starts after the round that opened the block.
                const auto prompt       = frontend.prepare(input);
                auto session            = frontend.make_output_session(prompt, {}, {});
                std::size_t open        = 0;
                const std::size_t width = program.speculative ? 4 : 1;
                for (bool first = true;; first = false) {
                    const auto round =
                        std::span(program.attempts[0]).subspan(open, first ? 1 : width);
                    const auto decision =
                        session.preview(round, 100000, ninfer::FinishReason::OutputLimit);
                    open += decision.accepted_tokens;
                    const bool in_block = session.preview_in_tool_block();
                    static_cast<void>(session.commit_preview());
                    if (in_block) { break; }
                }
                program.attempts[1].erase(program.attempts[1].begin(),
                                          program.attempts[1].begin() +
                                              static_cast<std::ptrdiff_t>(open - before.size()));
                const auto outcome =
                    run(frontend, program, input, rt::ReasoningLimitAction::Close, {}, nullptr, {},
                        20000, CancelRetry::No, thinking ? Streaming : TerminalOnly);
                const auto& result = outcome.result;
                const auto label   = "argument loop of '" + std::string(unit_text) + "'" +
                                     (thinking ? ", thinking" : "") +
                                     (repeats_again ? ", repeated: " : ": ") + outcome.error;
                check(outcome.error.empty() && program.prefilled.size() == 2 &&
                          result.finish_reason == ninfer::FinishReason::StopToken,
                      label);
                if (program.prefilled.size() != 2) { continue; }
                check(program.prefilled[1] ==
                              concat({program.prefilled[0],
                                      Tokens(program.attempts[0].begin(),
                                             program.attempts[0].begin() +
                                                 static_cast<std::ptrdiff_t>(open))}) &&
                          program.reused[1] == program.turn_frontiers[0] &&
                          program.prefill_output_tokens[1] == 20000 - open &&
                          std::ranges::find_first_of(program.prefill_suppressed[1], unit) ==
                              program.prefill_suppressed[1].end(),
                      label + ": the call is drawn again from its opener without an exclusion");
                check(result.content == text_of(tokenizer, prose) &&
                          result.reasoning == (thinking ? text_of(tokenizer, thought) : "") &&
                          (!thinking ||
                           streamed(outcome, ninfer::OutputChannel::Content) == result.content) &&
                          result.tool_calls.size() == 1 &&
                          result.tool_calls.front().arguments_json ==
                              text_argument(text_of(tokenizer, body)),
                      label + ": text before the call stays and the second draw publishes whole");
                const auto events = loop_events(outcome);
                check(result.recovery.attempts == 0 && result.recovery.tool_loop_redraws == 1 &&
                          result.recovery.reasoning_loop_cuts == 0 &&
                          events.size() == (repeats_again ? 2U : 1U) &&
                          events[0].kind == ninfer::RecoveryEventKind::LoopCut &&
                          events[0].cause == "tool_argument_loop" &&
                          events[0].loop->position ==
                              before.size() + head.size() + events[0].loop->period + 1 &&
                          events[0].loop->repeated == 512 &&
                          (!repeats_again || events[1].kind == ninfer::RecoveryEventKind::LoopKept),
                      label + ": one cut and, when the data repeats, one pass");
            }
        }
    }

    // A cut does not weaken the ordinary retries: an invalid call after a reasoning cut still
    // retries from the original prompt.
    input.options.enable_thinking = true;
    const auto call               = [&](std::string_view text) {
        return concat({Tokens{fi::kThinkCloseToken}, head,
                       tokenizer.encode_trusted(std::string(text)), tail, Tokens{fi::kEosToken}});
    };
    input.options.tool_jsons = {
        R"({"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"text":{"type":"string","pattern":"^ready$"}},"required":["text"],"additionalProperties":false}}})"};
    ScriptProgram program;
    program.attempts   = {concat({thought, Tokens(400, thought.front())}),
                          concat({prose, call("wait")}), call("ready")};
    const auto outcome = run(frontend, program, input, rt::ReasoningLimitAction::Close);
    const auto& stats  = outcome.result.recovery;
    check(outcome.error.empty() && stats.reasoning_loop_cuts == 1 && stats.attempts == 1 &&
              stats.cause == "tool_schema_invalid" && outcome.result.tool_calls.size() == 1 &&
              program.prefilled.size() == 3 &&
              program.prefilled.back() ==
                  expected_retry(frontend, input, {},
                                 rt::GenerationRecoveryNotice::ToolSchemaRejected, true) &&
              program.prefill_output_tokens ==
                  std::vector{20000U, program.prefill_output_tokens[1], 20000U},
          "a later retry starts from the original prompt with the full allowance: " +
              outcome.error);
}

std::vector<ninfer::RecoveryEvent> close_events(const Outcome& outcome) {
    std::vector<ninfer::RecoveryEvent> events;
    std::ranges::copy_if(outcome.events, std::back_inserter(events),
                         [](const auto& event) { return event.hidden_close.has_value(); });
    return events;
}

// Token IDs of the content scores a client received, in order.
Tokens scored_content(const Outcome& outcome) {
    Tokens tokens;
    for (const auto& delta : outcome.deltas) {
        if (delta.channel != ninfer::OutputChannel::Content) { continue; }
        for (const auto& score : delta.logprobs) { tokens.push_back(score.token); }
    }
    return tokens;
}

void hidden_content_closes(const ds::Frontend& frontend, const fi::Tokenizer& tokenizer) {
    using enum ninfer::OutputDelivery;
    using ninfer::FinishReason;
    using ninfer::RecoveryEventKind;
    using ninfer::StopTokenKind;
    ninfer::PromptInput input;
    input.messages           = {text_message(ninfer::ChatRole::User, "Write the table.")};
    input.options.tool_jsons = {
        R"({"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"text":{"type":"string","pattern":"^[^z]*$"}},"required":["text"],"additionalProperties":false}}})"};
    input.options.enable_thinking = false;
    const auto head =
        tokenizer.encode_trusted("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write\">\n"
                                 "<｜DSML｜ parameter name=\"text\" string=\"true\">");
    const auto tail =
        tokenizer.encode_trusted("</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>");
    const auto call = [&](std::string_view text) {
        return concat({head, tokenizer.encode_trusted(std::string(text)), tail});
    };
    const Tokens close{fi::kThinkCloseToken};
    const Tokens eos{fi::kEosToken};
    const auto before = tokenizer.encode_trusted("The table needs two rows.");
    const auto after  = tokenizer.encode_trusted(" Writing it now.");
    const auto word   = tokenizer.encode_trusted(" Proceed").front();
    const auto stream = [&](ScriptProgram& program, const ninfer::PromptInput& chat,
                            const ninfer::StopPolicy& stop = {}, std::uint32_t limit = 20000,
                            const ninfer::PromptInput* follow_up = nullptr) {
        return run(frontend, program, chat, rt::ReasoningLimitAction::Close, {}, follow_up, stop,
                   limit, CancelRetry::No, Streaming);
    };

    for (const bool speculative : {false, true}) {
        for (const auto delivery : {TerminalOnly, Streaming}) {
            // The client sends back what it saw: the text and the call, without the close.
            auto next      = input;
            auto assistant = text_message(ninfer::ChatRole::Assistant,
                                          text_of(tokenizer, concat({before, after})));
            assistant.tool_calls.push_back(
                {.id = "call_1", .name = "write", .arguments_json = R"({"text": "ok"})"});
            auto written         = text_message(ninfer::ChatRole::Tool, "written");
            written.tool_call_id = "call_1";
            next.messages.push_back(std::move(assistant));
            next.messages.push_back(std::move(written));

            ScriptProgram program;
            program.speculative = speculative;
            program.scored      = true;
            program.attempts    = {concat({before, close, after, call("ok"), eos}),
                                   concat({before, eos})};
            const auto outcome  = run(frontend, program, input, rt::ReasoningLimitAction::Close, {},
                                      &next, {}, 20000, CancelRetry::No, delivery);
            const auto& result  = outcome.result;
            const auto visible  = concat({before, after});
            // The same turn without a close. Its scores also cover the framing that opens a call.
            ScriptProgram plain;
            plain.speculative  = speculative;
            plain.scored       = true;
            plain.attempts     = {concat({visible, call("ok"), eos})};
            const auto control = run(frontend, plain, input, rt::ReasoningLimitAction::Close, {},
                                     nullptr, {}, 20000, CancelRetry::No, delivery);
            const auto label   = std::string("a call after a hidden close") +
                                 (speculative ? ", speculative: " : ": ") + outcome.error;
            check(outcome.error.empty() && result.finish_reason == FinishReason::StopToken &&
                      result.stop_token_kind == StopTokenKind::Eos &&
                      result.content == text_of(tokenizer, visible) &&
                      result.tool_calls.size() == 1 &&
                      result.tool_calls.front().arguments_json == R"({"text": "ok"})",
                  label);
            check(std::ranges::equal(result.content_logprobs, control.result.content_logprobs, {},
                                     &ninfer::TokenLogprob::token, &ninfer::TokenLogprob::token) &&
                      result.content_logprobs.size() >= visible.size() &&
                      result.generated_token_ids == program.attempts.front() &&
                      result.reasoning_tokens == 0,
                  label + " scores the same tokens as without the close and counts every token");
            const auto events = close_events(outcome);
            check(events.size() == 2 && events[0].kind == RecoveryEventKind::CloseHidden &&
                      events[0].hidden_close->position == before.size() + 1 &&
                      events[0].hidden_close->following_tokens == 0 &&
                      events[1].kind == RecoveryEventKind::CloseReleased &&
                      events[1].cause == "tool_calls" &&
                      events[1].hidden_close->position == before.size() + 1 &&
                      result.recovery.content_closes_hidden == 1 &&
                      result.recovery.content_closes_released == 1 && result.recovery.attempts == 0,
                  label + " reports the close and its release");
            if (delivery == Streaming) {
                check(streamed(outcome, ninfer::OutputChannel::Content) == result.content &&
                          scored_content(outcome) == scored_content(control),
                      label + " streams each text and score once, in order");
            }
            // The retained lane holds the hidden close, so the next turn must not match it past the
            // text before the close; it resumes at the turn checkpoint at the end of the prompt.
            check(program.prefilled.size() == 2, label + " admits the next turn");
            if (program.prefilled.size() != 2) { continue; }
            const auto& prompt   = program.prefilled[0];
            const auto& followed = program.prefilled[1];
            const auto shared    = concat({prompt, before});
            check(followed.size() > shared.size() &&
                      std::equal(shared.begin(), shared.end(), followed.begin()) &&
                      followed[shared.size()] != fi::kThinkCloseToken &&
                      program.reused == std::vector{0U, program.turn_frontiers[0]},
                  label + " leaves the turn checkpoint for the next turn");
        }
    }

    struct Ending {
        const char* name;
        Tokens tokens;
        std::string_view cause;
        std::uint32_t limit = 20000;
    };

    const auto shown = static_cast<std::uint32_t>(before.size() + close.size());
    for (const auto& ending : {
             Ending{"second close", concat({after, close}), "content_close"},
             Ending{"end of turn", concat({after, eos}), "stop"},
             Ending{"stop string", concat({after, tokenizer.encode_trusted(" HALT"), eos}), "stop"},
             Ending{"token bound", Tokens(400, word), "close_token_bound"},
             Ending{"output limit", after, "output_limit",
                    shown + static_cast<std::uint32_t>(after.size())},
             Ending{"truncated call", concat({after, call("ok")}), "output_limit",
                    shown + static_cast<std::uint32_t>(after.size() + head.size() + 1)},
             Ending{"invalid call", concat({after, call("size"), eos}), "invalid_tool_call"},
         }) {
        for (const bool speculative : {false, true}) {
            ninfer::StopPolicy stop;
            stop.strings.push_back({.text = "HALT"});
            ScriptProgram program;
            program.speculative = speculative;
            program.scored      = true;
            program.attempts    = {concat({before, close, ending.tokens})};
            const auto outcome  = stream(program, input, stop, ending.limit);
            const auto& result  = outcome.result;
            const auto label    = std::string(ending.name) + " after a hidden close" +
                                  (speculative ? ", speculative: " : ": ") + outcome.error;
            check(outcome.error.empty() && result.finish_reason == FinishReason::StopToken &&
                      result.stop_token_kind == StopTokenKind::ContentClose &&
                      result.tool_calls.empty() && result.content == text_of(tokenizer, before) &&
                      streamed(outcome, ninfer::OutputChannel::Content) == result.content &&
                      scored_content(outcome) == before && program.prefilled.size() == 1,
                  label + " ends the turn as at the close");
            const auto events = close_events(outcome);
            check(events.size() == 2 && events[1].kind == RecoveryEventKind::CloseDropped &&
                      events[1].cause == ending.cause &&
                      events[1].hidden_close->following_tokens + shown ==
                          result.generated_token_ids.size() &&
                      result.recovery.content_closes_hidden == 1 &&
                      result.recovery.content_closes_released == 0 &&
                      !result.recovery.forced_tool_call,
                  label + " reports " +
                      (events.size() == 2 ? events[1].cause : std::string("no outcome")));
        }
    }

    // Without the conditions, the same tokens stop at the close.
    for (const bool thinking : {false, true}) {
        auto control = input;
        if (thinking) {
            control.options.enable_thinking = true;
        } else {
            control.options.tool_jsons.clear();
        }
        ScriptProgram program;
        program.speculative = true;
        program.attempts    = {concat(
            {thinking ? concat({after, close}) : Tokens{}, before, close, after, call("ok"), eos})};
        const auto outcome  = stream(program, control);
        check(outcome.error.empty() && outcome.events.empty() &&
                  outcome.result.stop_token_kind == StopTokenKind::ContentClose &&
                  outcome.result.content == text_of(tokenizer, before) &&
                  outcome.result.tool_calls.empty() &&
                  outcome.result.recovery.content_closes_hidden == 0,
              std::string(thinking ? "a thinking turn" : "a chat without tools") +
                  " ends at the close: " + outcome.error);
    }
    // A cancellation drops the withheld text at every token before the call completes, between two
    // rounds or while one runs, whose token is then dropped too. The end token follows the call, so
    // a cancellation between them ends a turn whose text is already released. The lane then serves
    // another request.
    const auto script = concat({before, close, after, call("ok"), eos});
    for (const bool in_round : {false, true}) {
        for (std::size_t settled = before.size() + 1; settled < script.size(); ++settled) {
            ScriptProgram program;
            program.attempts = {script, concat({before, eos})};
            (in_round ? program.round_gate_at : program.settlement_gate_at) = {0, settled};
            const auto outcome  = run(frontend, program, input, rt::ReasoningLimitAction::Close, {},
                                      &input, {}, 20000, CancelRetry::Settlement, Streaming);
            const auto& result  = outcome.result;
            const auto events   = close_events(outcome);
            const bool released = settled + 1 == script.size();
            check(outcome.error.empty() && result.finish_reason == FinishReason::Cancelled &&
                      result.generated_token_ids.size() == settled && events.size() == 2 &&
                      events[1].kind == (released ? RecoveryEventKind::CloseReleased
                                                  : RecoveryEventKind::CloseDropped) &&
                      events[1].cause == (released ? "tool_calls" : "cancelled") &&
                      events[1].hidden_close->following_tokens == settled - before.size() - 1 &&
                      result.content ==
                          text_of(tokenizer, released ? concat({before, after}) : before) &&
                      result.tool_calls.empty() && program.prefilled.size() == 2 &&
                      streamed(outcome, ninfer::OutputChannel::Content) == result.content,
                  "a cancellation " + std::string(in_round ? "in the round " : "") +
                      "after token " + std::to_string(settled) + " of " +
                      std::to_string(script.size()) +
                      " drops exactly the withheld text: " + outcome.error);
        }
    }
    {
        // A looping argument after a hidden close is drawn again; the withheld text survives.
        ScriptProgram program;
        const auto unit    = tokenizer.encode_trusted(" 0,");
        program.attempts   = {concat({before, close, after, head, repeat(unit, 2000)}), Tokens{}};
        auto session       = frontend.make_output_session(frontend.prepare(input), {}, {});
        std::size_t opened = 0;
        for (const auto token : program.attempts[0]) {
            static_cast<void>(
                session.preview(std::span(&token, 1), 100000, FinishReason::OutputLimit));
            const bool in_block = session.preview_in_tool_block();
            static_cast<void>(session.commit_preview());
            ++opened;
            if (in_block) { break; }
        }
        const auto redraw = concat({before, close, after, call("ok"), eos});
        program.attempts[1].assign(redraw.begin() + static_cast<std::ptrdiff_t>(opened),
                                   redraw.end());
        const auto outcome = stream(program, input);
        check(outcome.error.empty() && outcome.result.tool_calls.size() == 1 &&
                  outcome.result.recovery.tool_loop_redraws == 1 &&
                  outcome.result.recovery.content_closes_hidden == 1 &&
                  outcome.result.recovery.content_closes_released == 1 &&
                  close_events(outcome).size() == 2 &&
                  streamed(outcome, ninfer::OutputChannel::Content) ==
                      text_of(tokenizer, concat({before, after})) &&
                  program.prefilled.size() == 2 &&
                  std::ranges::count(program.prefilled[1], fi::kThinkCloseToken) ==
                      std::ranges::count(program.prefilled[0], fi::kThinkCloseToken) + 1,
              "a redrawn call keeps the hidden close and its withheld text: " + outcome.error);
    }
    {
        // A failure of the request while text is withheld still reports an outcome.
        ScriptProgram program;
        program.attempts         = {concat({before, close, after, eos})};
        program.sampling_failure = std::pair<std::size_t, std::size_t>{0, shown + 2};
        const auto outcome       = stream(program, input);
        const auto events        = close_events(outcome);
        check(outcome.error_kind == ninfer::RequestErrorKind::InvalidOutputConstraint &&
                  events.size() == 2 && events[1].kind == RecoveryEventKind::CloseDropped &&
                  events[1].cause == "request_error" &&
                  streamed(outcome, ninfer::OutputChannel::Content) == text_of(tokenizer, before),
              "a request failure reports the unresolved close: " + outcome.error);
    }
    {
        // Text after the close is no evidence of an answer loop, whatever preceded it.
        ScriptProgram program;
        program.attempts   = {concat({Tokens(200, word), close, Tokens(200, word), eos})};
        const auto outcome = stream(program, input);
        check(outcome.error.empty() && !outcome.result.recovery.forced_tool_call &&
                  outcome.result.stop_token_kind == StopTokenKind::ContentClose &&
                  outcome.result.content == text_of(tokenizer, Tokens(200, word)),
              "withheld repetition neither forces a call nor fails the turn: " + outcome.error);
    }
    {
        // A nudged retry of the same request may not hide another close.
        auto repeated = input;
        for (unsigned i = 0; i < 3; ++i) {
            auto turn     = text_message(ninfer::ChatRole::Assistant, "");
            const auto id = "write_" + std::to_string(i);
            turn.tool_calls.push_back(
                {.id = id, .name = "write", .arguments_json = R"({"text": "ok"})"});
            auto reply         = text_message(ninfer::ChatRole::Tool, "pending");
            reply.tool_call_id = id;
            repeated.messages.push_back(std::move(turn));
            repeated.messages.push_back(std::move(reply));
        }
        ScriptProgram program;
        program.attempts   = {concat({before, close, call("ok"), eos}),
                              concat({after, close, after, eos})};
        const auto outcome = stream(program, repeated);
        check(outcome.error.empty() && outcome.result.recovery.attempts == 1 &&
                  outcome.result.recovery.content_closes_hidden == 1 &&
                  outcome.result.stop_token_kind == StopTokenKind::ContentClose &&
                  outcome.result.content == text_of(tokenizer, concat({before, after})) &&
                  outcome.result.tool_calls.empty(),
              "a request hides one close across its attempts: " + outcome.error);
    }
}

void cancel_completing_prefill(const ds::Frontend& frontend) {
    ScriptProgram program;
    program.attempts.assign(3, Tokens{41, fi::kEosToken});
    std::latch release(1);
    program.completing_prefill_gate = &release;
    ScriptLoaded loaded{frontend};
    ScriptInstance instance;
    instance.program = &program;
    instance.loaded  = &loaded;
    ninfer::EngineOptions options;
    options.max_concurrency = 1;
    rt::ConcurrentExecutor<ScriptInstance> executor(instance, options);
    const auto start = [&](std::span<const TokenId> ids) {
        auto prompt        = frontend.prepare_tokens(Tokens(ids.begin(), ids.end()));
        const auto summary = prompt.summary();
        rt::ResolvedRequestOptions request;
        request.execution.requested_output_tokens = 1;
        request.execution.allow_prefix_reuse      = true;
        return executor.submit(std::move(prompt), summary, 0.0, std::move(request),
                               ninfer::OutputDelivery::TerminalOnly);
    };
    const std::array<TokenId, 3> prefix{0, 31, 32};
    const std::array<TokenId, 5> extended{0, 31, 32, 33, 34};
    const std::array<TokenId, 4> next{0, 31, 32, 35};
    const auto seed = start(prefix).wait(nullptr, {});
    check(seed.generated_token_ids.size() == 1, "seed a retained prefill frontier");
    unsigned polls      = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    const ninfer::CancellationView cancel([&] {
        if (!program.completing_prefill.load(std::memory_order_acquire)) {
            // Release the worker on a failed admission assertion, rather than hanging the test.
            if (std::chrono::steady_clock::now() < deadline) { return false; }
        }
        // The first true return stores the cancellation flag. Only then let the worker return
        // its already completed prefill, before the executor decides what to do with the sample.
        if (++polls == 2) { release.count_down(); }
        return true;
    });
    const auto cancelled = start(extended).wait(nullptr, cancel);
    check(cancelled.finish_reason == ninfer::FinishReason::Cancelled &&
              cancelled.generated_token_ids.empty() && program.resolved_prefill_samples == 1 &&
              program.cancelled_completion_reuse == prefix.size(),
          "completing prefill cancellation must not resolve an unissued sample");
    const auto resumed = start(next).wait(nullptr, {});
    check(resumed.reused_prompt_tokens == prefix.size(),
          "cancelling a completing step must leave the old frontier reusable");
}

// Damaged helper data in a decode round, or in the second request's prefill (`cursor` 0), fails
// every request of the Engine with the typed error, the one whose step ran included, and the Engine
// stays unavailable.
void helper_data_fault(const ds::Frontend& frontend, std::size_t cursor) {
    ScriptProgram program;
    program.attempts.assign(2, Tokens{41, 42, 43, 44, fi::kEosToken});
    program.lane_count        = 2;
    program.kv_pages          = 64;
    program.helper_data_fault = std::pair<std::size_t, std::size_t>{1, cursor};
    std::latch submitted(1);
    program.submissions = &submitted;
    ScriptLoaded loaded{frontend};
    ScriptInstance instance;
    instance.program = &program;
    instance.loaded  = &loaded;
    ninfer::EngineOptions options;
    options.max_concurrency = 2;
    rt::ConcurrentExecutor<ScriptInstance> executor(instance, options);
    const auto start = [&](Tokens ids) {
        auto prompt        = frontend.prepare_tokens(std::move(ids));
        const auto summary = prompt.summary();
        rt::ResolvedRequestOptions request;
        request.execution.requested_output_tokens = 64;
        return executor.submit(std::move(prompt), summary, 0.0, std::move(request),
                               ninfer::OutputDelivery::TerminalOnly);
    };
    const auto kind_of = [](const auto& call) -> std::optional<ninfer::RequestErrorKind> {
        try {
            call();
        } catch (const ninfer::RequestError& error) { return error.kind(); } catch (...) {
            return std::nullopt;
        } // An untyped failure has no kind.
        return std::nullopt;
    };
    auto first  = start({0, 31, 32});
    auto second = start({0, 51, 52, 53});
    submitted.count_down();
    // The second request's step fails, so its error is published first.
    for (auto* const request : {&second, &first}) {
        check(kind_of([&] { static_cast<void>(request->wait(nullptr, {})); }) ==
                  ninfer::RequestErrorKind::ExpertHelperFault,
              "damaged helper data must fail every active request with its typed error");
        check(!executor.available(), "the Engine must be unavailable once a request reports it");
    }
    check(!executor.available() && program.tier_shutdowns == 1,
          "damaged helper data must stop the Engine and settle its tiers once");
    check(kind_of([&] { static_cast<void>(start({0, 31})); }) ==
              ninfer::RequestErrorKind::Unavailable,
          "an Engine stopped by damaged helper data must refuse new requests");
    const auto stats = executor.runtime_stats();
    check(stats.expert_helper_faults.size() == 1 &&
              stats.expert_helper_faults.front().nonfinite_rounds == 1,
          "a stopped Engine must still report its helper faults");
}

// Record rechecks run while the worker is idle, let requests through, and stop the Engine when
// they find damage although no request is active.
void idle_record_recheck(const ds::Frontend& frontend) {
    ScriptProgram program;
    program.attempts.assign(2, Tokens{41, fi::kEosToken});
    program.recheck = ScriptProgram::Recheck::Clean;
    ScriptLoaded loaded{frontend};
    ScriptInstance instance;
    instance.program = &program;
    instance.loaded  = &loaded;
    ninfer::EngineOptions options;
    options.max_concurrency = 1;
    rt::ConcurrentExecutor<ScriptInstance> executor(instance, options);
    const auto submit = [&] {
        auto prompt        = frontend.prepare_tokens(Tokens{0, 31, 32});
        const auto summary = prompt.summary();
        rt::ResolvedRequestOptions request;
        request.execution.requested_output_tokens = 1;
        return executor.submit(std::move(prompt), summary, 0.0, std::move(request),
                               ninfer::OutputDelivery::TerminalOnly);
    };
    const auto await = [](const auto& ready) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!ready() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return ready();
    };
    check(await([&] { return program.recheck_steps >= 3; }), "an idle Engine must recheck records");
    check(submit().wait(nullptr, {}).generated_token_ids.size() == 1,
          "a request must run between idle rechecks");
    const std::uint32_t before = program.recheck_steps;
    check(await([&] { return program.recheck_steps >= before + 3; }),
          "rechecks must resume after a request");
    program.recheck = ScriptProgram::Recheck::Damaged;
    check(await([&] { return !executor.available() && program.tier_shutdowns == 1; }),
          "a damaged record must stop an idle Engine");
    bool refused = false;
    try {
        static_cast<void>(submit());
    } catch (const ninfer::RequestError& error) {
        refused = error.kind() == ninfer::RequestErrorKind::Unavailable;
    }
    check(refused, "an Engine stopped by a damaged record must refuse new requests");
}

// Record rechecks also run between the decode rounds of a busy Engine, and damage they find there
// fails the active request with the typed error.
void recheck_under_load(const ds::Frontend& frontend, ScriptProgram::Recheck mode) {
    ScriptProgram program;
    program.attempts.assign(1, Tokens{41, 42, 43, 44, 45, 46, fi::kEosToken});
    program.recheck = mode;
    ScriptLoaded loaded{frontend};
    ScriptInstance instance;
    instance.program = &program;
    instance.loaded  = &loaded;
    ninfer::EngineOptions options;
    options.max_concurrency = 1;
    rt::ConcurrentExecutor<ScriptInstance> executor(instance, options);
    auto prompt        = frontend.prepare_tokens(Tokens{0, 31, 32});
    const auto summary = prompt.summary();
    rt::ResolvedRequestOptions request;
    request.execution.requested_output_tokens = 64;
    auto running = executor.submit(std::move(prompt), summary, 0.0, std::move(request),
                                   ninfer::OutputDelivery::TerminalOnly);
    std::optional<ninfer::RequestErrorKind> failure;
    try {
        static_cast<void>(running.wait(nullptr, {}));
    } catch (const ninfer::RequestError& error) { failure = error.kind(); }
    if (mode == ScriptProgram::Recheck::Clean) {
        check(!failure && program.decode_rounds >= 4 &&
                  program.rechecked_rounds + 1 >= program.decode_rounds,
              "records must be rechecked between the rounds of a busy Engine");
        return;
    }
    check(failure == ninfer::RequestErrorKind::ExpertHelperFault && !executor.available() &&
              program.decode_rounds == 2,
          "a record found damaged under load must stop the Engine with the typed error");
}

// A first prefill step without tokens lets the running replies decode their rounds before the
// prompt advances. A short prompt, or one with nothing beside it, does not wait.
void first_step_waits(const ds::Frontend& frontend) {
    for (const std::size_t prompt_tokens : {std::size_t{5000}, std::size_t{100}}) {
        ScriptProgram program;
        Tokens reply(200);
        std::iota(reply.begin(), reply.end(), 1000);
        program.attempts         = {reply, Tokens{41, fi::kEosToken}, Tokens{42, fi::kEosToken}};
        program.lane_count       = 2;
        program.kv_pages         = 2;
        program.first_step_waits = true;
        std::latch submitted(1);
        program.submissions = &submitted;
        ScriptLoaded loaded{frontend};
        ScriptInstance instance;
        instance.program = &program;
        instance.loaded  = &loaded;
        ninfer::EngineOptions options;
        options.max_concurrency      = 2;
        options.max_context          = kContextCapacity;
        options.mixed_forward_rounds = 7;
        rt::ConcurrentExecutor<ScriptInstance> executor(instance, options);
        const auto submit = [&](std::size_t tokens, std::uint32_t outputs) {
            auto prompt        = frontend.prepare_tokens(Tokens(tokens, 31));
            const auto summary = prompt.summary();
            rt::ResolvedRequestOptions request;
            request.execution.requested_output_tokens = outputs;
            return executor.submit(std::move(prompt), summary, 0.0, std::move(request),
                                   ninfer::OutputDelivery::TerminalOnly);
        };
        auto running = submit(10, 200);
        auto arrived = submit(prompt_tokens, 2);
        submitted.count_down();
        check(running.wait(nullptr, {}).generated_token_ids == reply &&
                  arrived.wait(nullptr, {}).generated_token_ids.front() == 41,
              "both requests must publish their scripted replies");
        const std::vector<std::uint32_t> expected =
            prompt_tokens == 5000 ? std::vector<std::uint32_t>{7} : std::vector<std::uint32_t>{};
        check(program.rounds_waited == expected,
              "a prompt of " + std::to_string(prompt_tokens) +
                  " tokens waited for the wrong number of decode rounds");
        const auto last = submit(5000, 2).wait(nullptr, {});
        check(last.generated_token_ids.front() == 42 && program.rounds_waited == expected,
              "a prompt with nothing beside it must not wait");
        check(last.longest_kept_prefix_tokens == 103 && program.kept_prefix_measurements == 3,
              "a request must report the kept prefix measured once at its admission");
    }
}

// A short prompt runs before a long one that waits for its first step.
void short_prompt_passes_waiting(const ds::Frontend& frontend) {
    ScriptProgram program;
    Tokens reply(400);
    std::iota(reply.begin(), reply.end(), 1000);
    program.attempts         = {reply, Tokens{41, fi::kEosToken}, Tokens{42, fi::kEosToken}};
    program.lane_count       = 3;
    program.kv_pages         = 3;
    program.first_step_waits = true;
    std::latch submitted(1);
    program.submissions = &submitted;
    ScriptLoaded loaded{frontend};
    ScriptInstance instance;
    instance.program = &program;
    instance.loaded  = &loaded;
    ninfer::EngineOptions options;
    options.max_concurrency      = 3;
    options.max_context          = kContextCapacity;
    options.mixed_forward_rounds = 200;
    rt::ConcurrentExecutor<ScriptInstance> executor(instance, options);
    const auto submit = [&](std::size_t tokens, std::uint32_t outputs) {
        auto prompt        = frontend.prepare_tokens(Tokens(tokens, 31));
        const auto summary = prompt.summary();
        rt::ResolvedRequestOptions request;
        request.execution.requested_output_tokens = outputs;
        return executor.submit(std::move(prompt), summary, 0.0, std::move(request),
                               ninfer::OutputDelivery::TerminalOnly);
    };
    auto running  = submit(10, 400);
    auto waiting  = submit(5000, 2);
    auto arriving = submit(100, 2);
    submitted.count_down();
    static_cast<void>(running.wait(nullptr, {}));
    static_cast<void>(waiting.wait(nullptr, {}));
    static_cast<void>(arriving.wait(nullptr, {}));
    check(program.rounds_waited.size() == 1 && program.prefilled.size() == 3 &&
              program.prefilled[2].size() == 100 && program.short_prefill_round &&
              *program.short_prefill_round < 100,
          "a short prompt must not wait for the rounds of a prompt before its first step");
}

// A score that the target refuses leaves the Engine running; one that fails in execution stops it.
void failed_score(const ds::Frontend& frontend) {
    ScriptProgram program;
    ScriptLoaded loaded{frontend};
    ScriptInstance instance;
    instance.program = &program;
    instance.loaded  = &loaded;
    ninfer::EngineOptions options;
    options.max_concurrency = 1;
    rt::ConcurrentExecutor<ScriptInstance> executor(instance, options);
    bool refused = false;
    try {
        static_cast<void>(executor.score(frontend.prepare_tokens(Tokens{0, 31, 32}),
                                         {.schedule = ninfer::ScoreSchedule::Decode}));
    } catch (const std::invalid_argument&) { refused = true; }
    check(refused && executor.available(), "a refused score must leave the Engine running");
    std::optional<ninfer::RequestErrorKind> failure;
    try {
        static_cast<void>(executor.score(frontend.prepare_tokens(Tokens{0, 31, 32})));
    } catch (const ninfer::RequestError& error) { failure = error.kind(); }
    check(failure == ninfer::RequestErrorKind::ExpertHelperFault && !executor.available(),
          "a damaged score must stop the Engine with the typed error");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (program.tier_shutdowns == 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    check(program.tier_shutdowns == 1, "a damaged score must settle the tiers");
}

} // namespace

int main() {
    const auto tokenizer = load_deepseek_tokenizer();
    if (tokenizer == nullptr) { return kSkipExitCode; }
    const ninfer::artifact::Reader reader(std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS"));
    const auto bytes = reader.payload("frontend/bpe_vocabulary.json").data;
    const ds::Frontend frontend(
        std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()),
        ds::artifact_checkpoint(reader));
    duplicate_tool_call(frontend, *tokenizer);
    repeated_reasoning(frontend, *tokenizer);
    cycle_at_reasoning_limit(frontend, *tokenizer);
    ordinary_eager_reasoning(frontend, *tokenizer);
    long_capped_attempt_refund(frontend, *tokenizer);
    preserved_reasoning_refund(frontend, *tokenizer);
    sustained_exclusions(frontend, *tokenizer);
    reasoning_limit(frontend, *tokenizer);
    invalid_tool_output(frontend, *tokenizer);
    forced_content_tool_call(frontend, *tokenizer);
    reasoning_loop_cuts(frontend, *tokenizer);
    tool_argument_loops(frontend, *tokenizer);
    hidden_content_closes(frontend, *tokenizer);
    answer_cycle_recheck_probes(*tokenizer);
    cancel_completing_prefill(frontend);
    helper_data_fault(frontend, 2);
    helper_data_fault(frontend, 0);
    idle_record_recheck(frontend);
    recheck_under_load(frontend, ScriptProgram::Recheck::Clean);
    recheck_under_load(frontend, ScriptProgram::Recheck::DamagedUnderLoad);
    first_step_waits(frontend);
    short_prompt_passes_waiting(frontend);
    failed_score(frontend);
    if (failures == 0) { std::cout << "PASS\n"; }
    return failures == 0 ? 0 : 1;
}
