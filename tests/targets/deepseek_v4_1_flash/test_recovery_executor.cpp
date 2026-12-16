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
//     invalid arguments exhaust the allowance, but a framing mismatch never retries.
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
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <latch>
#include <optional>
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

struct ScriptPlan {
    rt::RequestPlanSummary fields;
    ninfer::ResolvedSamplingParameters sampling;
    Tokens suppressed_tokens;
    bool reuse       = false;
    bool cache_write = true;

    [[nodiscard]] const rt::RequestPlanSummary& summary() const noexcept { return fields; }
};

[[noreturn]] void absent(std::string_view feature) {
    throw std::logic_error("scripted program has no " + std::string(feature));
}

/**
 * Lanes that publish attempt k's scripted tokens (the k-th prefill's first sampled token, then
 * one per decode round except at a scheduled verification). It retains the prompt and every
 * published token but the last, with a turn checkpoint at the last prompt's final position minus
 * one; a prompt extending the frontier or the checkpoint continues the lane there.
 */
class ScriptProgram {
public:
    static constexpr bool isolate_edited_tool_retries = true;
    static constexpr bool pool_funded_recovery        = true;
    std::uint32_t lane_count                          = 1;
    std::uint32_t kv_pages                            = 1;
    bool paged_context                                = false;
    bool enforce_suppression                          = false;
    std::uint32_t context_capacity                    = kContextCapacity;
    std::vector<Tokens> attempts;
    std::vector<std::vector<std::size_t>> exclusions;
    // A row-local sampling failure after the specified number of committed tokens in its script.
    std::optional<std::pair<std::size_t, std::size_t>> sampling_failure;
    enum class CompletionFailure { None, Assembly, Retirement };
    CompletionFailure completion_failure = CompletionFailure::None;
    std::vector<std::uint32_t> prefill_lanes;
    std::latch* submissions             = nullptr;
    std::latch* retry_prefill_gate      = nullptr;
    std::latch* completing_prefill_gate = nullptr;
    std::atomic<bool> completing_prefill{false};
    std::uint32_t cancelled_completion_reuse = 0;
    std::uint32_t resolved_prefill_samples   = 0;
    std::latch* rejected_retry_gate          = nullptr;
    std::atomic<bool> settling_rejected_retry{false};
    // At this script/cursor, sample up to four tokens per row.
    std::optional<std::pair<std::size_t, std::size_t>> verification;
    bool peer_settled_with_aborted_row = false;

    // Every prefilled prompt, its reused prefix length and its output allowance.
    std::vector<Tokens> prefilled;
    std::vector<ninfer::ResolvedSamplingParameters> prefill_sampling;
    std::vector<ninfer::ResolvedSamplingParameters> sampling_changes;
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
        plan.sampling = options.sampling;
        const auto suppressed =
            std::span(options.suppressed_token_ids).first(options.suppressed_token_count);
        plan.suppressed_tokens.assign(suppressed.begin(), suppressed.end());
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
        // A prefill step, the decoded tokens and each retry's prefill step and first token.
        fields.service_work_quanta =
            1 + options.requested_output_tokens +
            2 * ninfer::runtime::GenerationRecoveryContext::maximum_tool_attempts;
        plan.reuse       = options.allow_prefix_reuse && !options.force_cold_prefill;
        plan.cache_write = options.cache_write;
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
                       rt::TransientRegion, rt::PrefillPace, const ds::OutputSession* = nullptr) {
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
        if (state.script == 1 && retry_prefill_gate) { retry_prefill_gate->wait(); }
        prefilled.push_back(state.prompt);
        prefill_sampling.push_back(plan.sampling);
        reused.push_back(reuse);
        prefill_output_tokens.push_back(plan.fields.effective_output_tokens);
        prefill_cache_writes.push_back(plan.cache_write);
        prefill_lanes.push_back(lane);
        if (ram && lane == ram->capture_lane && !ram->capture_ready.load()) {
            ram->released_while_reading.store(true);
        }
        state.open           = true;
        state.retained       = false;
        state.cache_write    = plan.cache_write;
        state.suppressed     = plan.suppressed_tokens;
        state.reserved_pages = plan.fields.admission.main_kv_pages;
        if (!plan.cache_write) {
            state.checkpoint = 0;
        } else if (!prompt.recovery_splice() ||
                   plan.fields.disk_reuse_path != ninfer::PrefixReusePath::RestoreTurnCheckpoint ||
                   plan.fields.reuse_source != ninfer::PrefixReuseSource::VramResident) {
            state.checkpoint = state.prompt.size() - 1;
        }
        state.generated.clear();
        state.cursor = 0;
        rt::PrefillStepResult result;
        result.summary.prompt_tokens        = static_cast<std::uint32_t>(state.prompt.size());
        result.summary.reused_prompt_tokens = reuse;
        result.processed_prompt_tokens = static_cast<std::uint32_t>(state.prompt.size()) - reuse;
        result.complete                = true;
        result.host_input_consumed     = true;
        state.sampled.front()          = next(state);
        result.round.tokens            = std::span(state.sampled).first(1);
        if (state.script == 1 && completing_prefill_gate) {
            cancelled_completion_reuse = reuse;
            completing_prefill.store(true, std::memory_order_release);
            completing_prefill_gate->wait();
        }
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
                                                         std::span<const rt::RoundBudget> budgets) {
        rt::BatchedGeneratedRound round;
        const bool verify = std::ranges::any_of(lanes, [&](std::uint32_t lane) {
            const auto& state = states_.at(lane);
            return verification == std::pair{state.script, state.cursor};
        });
        round.row_stride  = verify ? kVerifyWidth : 1;
        round.tokens      = std::span(sampled_).first(lanes.size() * round.row_stride);
        if (verify) { round.row_counts = std::span(row_counts_).first(lanes.size()); }
        verifying_ = verify;
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            auto& state = states_.at(lanes[row]);
            if (!state.open || state.retained) {
                throw std::logic_error("scripted program: decode of a lane that is not decoding");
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
                state.sampled.front() =
                    ram->finish_peer.load() ? fi::kEosToken : attempts.at(state.script).front();
                row_counts_[row] = 1;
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
            if (rejected_retry_gate && states_[lanes[row]].script == 1 && accepted[row] == 0 &&
                !terminal[row]) {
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

    void set_sampling_lane(std::uint32_t, const ninfer::ResolvedSamplingParameters& sampling) {
        sampling_changes.push_back(sampling);
    }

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

    void shutdown_kv_tiers(const ninfer::LoadProgress& = {}) {}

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

    [[nodiscard]] ninfer::ScoreResult score(const ds::PreparedPrompt&, const ScriptPlan&,
                                            rt::TransientRegion, ninfer::ScoreOptions = {}) {
        absent("scoring");
    }

private:
    static constexpr std::uint32_t kVerifyWidth = 4;
    static constexpr std::size_t kLanes         = 4;
    std::array<TokenId, kLanes * kVerifyWidth> sampled_{};
    std::array<std::int32_t, kLanes> row_counts_{};
    bool verifying_                = false;
    bool fail_next_stats_snapshot_ = false;

    struct Lane {
        Tokens prompt, generated, tokens, suppressed;
        std::size_t checkpoint       = 0;
        std::size_t script           = 0;
        std::size_t cursor           = 0;
        std::uint32_t reserved_pages = 0;
        std::array<TokenId, kVerifyWidth> sampled{};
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

Tokens concat(std::initializer_list<Tokens> parts) {
    Tokens out;
    for (const Tokens& part : parts) { out.insert(out.end(), part.begin(), part.end()); }
    return out;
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
    explicit RecoverySink(Outcome& outcome) : outcome_(outcome) {}

    void publish(ninfer::OutputDelta delta) override {
        outcome_.deltas.push_back(std::move(delta));
    }

    void recovery_event(const ninfer::RecoveryEvent& event) override {
        outcome_.events.push_back(event);
    }

private:
    Outcome& outcome_;
};

enum class CancelRetry { No, Prefill, Settlement };

Outcome run(const ds::Frontend& frontend, ScriptProgram& program, const ninfer::PromptInput& input,
            rt::ReasoningLimitAction action, std::optional<std::uint32_t> thinking_budget = {},
            const ninfer::PromptInput* follow_up = nullptr, const ninfer::StopPolicy& stop = {},
            std::uint32_t output_tokens = 20000, CancelRetry cancel_retry = CancelRetry::No,
            ninfer::OutputDelivery delivery = ninfer::OutputDelivery::TerminalOnly,
            ninfer::LoopProgressArms arms   = {}) {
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
    if (ninfer::loop_progress_enabled(arms, ninfer::LoopProgressArm::PlainRetryReasoning)) {
        request.plain_retry_sampling =
            ninfer::ResolvedSamplingParameters{.temperature = 0.8F, .top_p = 0.9F};
    }
    request.stop        = stop;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    Outcome outcome;
    bool cancellation_sent = false;
    const ninfer::CancellationView cancel([&] {
        const bool requested =
            std::chrono::steady_clock::now() >= deadline ||
            (cancel_retry == CancelRetry::Prefill &&
             std::ranges::find(outcome.events, ninfer::RecoveryEventKind::RetryTriggered,
                               &ninfer::RecoveryEvent::kind) != outcome.events.end()) ||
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

    RecoverySink sink(outcome);

    const auto submit = [&](const ninfer::PromptInput& chat, ninfer::OutputSink* output) {
        auto prompt        = frontend.prepare(chat, arms);
        const auto summary = prompt.summary();
        return executor
            .submit(std::move(prompt), summary, 0.0, request,
                    output ? delivery : ninfer::OutputDelivery::TerminalOnly)
            .wait(output, cancel);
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
    const auto expected_reuse = rewrote_history ? 0 : program.prefilled[0].size() - 1;
    check(program.reused[1] == expected_reuse,
          label + ": the retry resumes only at a matching checkpoint (reused " +
              std::to_string(program.reused[1]) + " of " +
              std::to_string(program.prefilled[0].size()) + ")");
}

struct RetryPageGrowth {
    std::uint32_t original_pages;
    std::uint32_t retry_pages;
    std::uint32_t original_output;
    std::uint32_t remaining_output;
};

RetryPageGrowth retry_page_growth(std::uint32_t prompt_tokens, const Tokens& retry,
                                  std::uint32_t committed) {
    const auto original_pages   = pages_for(prompt_tokens + 1024);
    const auto original_output  = original_pages * kPageTokens - prompt_tokens + 1;
    const auto remaining_output = original_output - committed;
    const auto retry_tokens     = static_cast<std::uint32_t>(retry.size());
    const auto retry_positions  = retry_tokens + remaining_output - 1;
    check(retry_tokens > prompt_tokens + committed && retry_positions <= kContextCapacity,
          "retry feedback must cross the original page boundary without exhausting context");
    return {original_pages, pages_for(retry_positions), original_output, remaining_output};
}

void nudge_page_funding(const ds::Frontend& frontend, const ninfer::PromptInput& poll,
                        const Tokens& candidate) {
    const auto expected = expected_retry(frontend, poll, poll.messages.at(1).tool_calls,
                                         rt::GenerationRecoveryNotice::ToolLoopNudge, true);
    const auto growth = retry_page_growth(frontend.prepare(poll).summary().prompt_tokens, expected,
                                          static_cast<std::uint32_t>(candidate.size()));
    for (const bool fund_retry : {false, true}) {
        ScriptProgram program;
        program.paged_context = true;
        program.kv_pages      = fund_retry ? growth.retry_pages : growth.original_pages;
        program.attempts      = {candidate, candidate};
        const auto outcome    = run(frontend, program, poll, rt::ReasoningLimitAction::Close, {},
                                    nullptr, {}, growth.original_output);
        if (fund_retry) {
            check(outcome.error.empty() && outcome.result.tool_calls.size() == 1 &&
                      outcome.result.recovery.outcome == ninfer::RecoveryOutcome::AffirmedRepeat,
                  "a nudge funded by the pool must publish the affirmed poll: " + outcome.error);
            require_retry(program, expected, "funded polling nudge");
            check(program.prefill_output_tokens.size() == 2 &&
                      program.prefill_output_tokens.back() == growth.remaining_output,
                  "the polling retry must retain the exact unspent output allowance");
        } else {
            check(outcome.error_kind == ninfer::RequestErrorKind::RecoveryExhausted &&
                      outcome.error.find(rt::kRecoveryKvExhausted) != std::string::npos &&
                      program.prefilled.size() == 1 && !outcome.events.empty() &&
                      outcome.events.back().kind == ninfer::RecoveryEventKind::Exhausted &&
                      outcome.events.back().cause == rt::kRecoveryKvExhausted,
                  "a pool sized only for the original must exhaust on KV shortage: " +
                      outcome.error);
        }
    }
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
                          program.reused.back() == program.prefilled.front().size() - 1,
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
        check(capped.prefill_output_tokens ==
                  std::vector{budget, static_cast<std::uint32_t>(different.size())},
              "the capped nudge must use exactly the original remaining output budget");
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

    ScriptProgram unfunded;
    unfunded.attempts    = {program.attempts.front()};
    const auto no_budget = run(frontend, unfunded, input, rt::ReasoningLimitAction::Close,
                               thought_tokens, nullptr, {}, first_attempt_tokens);
    check(no_budget.error.find("no retry or output-token budget remains") != std::string::npos &&
              no_budget.result.recovery.outcome == ninfer::RecoveryOutcome::Exhausted &&
              no_budget.result.recovery.cause == "tool_loop_nudge" &&
              no_budget.result.recovery.attempts == 0 && unfunded.prefilled.size() == 1,
          "an unfunded capped nudge must exhaust without starting a replacement: " +
              no_budget.error);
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
            check(affirmed_stats.forced_closes == 1 &&
                      affirmed_stats.used_tokens == thought_tokens &&
                      affirmed_stats.prior_attempt_tokens == first_thought.size() &&
                      affirmed_stats.total_used_tokens() == first_thought.size() + thought_tokens &&
                      affirmed_result.reasoning_tokens == affirmed_stats.total_used_tokens() &&
                      affirmed_result.recovery.discarded_reasoning_tokens == first_thought.size() &&
                      affirmed_result.reasoning == "Check once.\n\n" + thought,
                  "the nudged attempt must get a fresh allowance and account for both attempts");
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
                const auto checkpoint_reuse = nudge.prefilled.front().size() - 1;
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
    const auto checkpoint = original.token_ids().first(original.token_ids().size() - 1);
    check(!std::ranges::equal(checkpoint, std::span(escalated_prompt).first(checkpoint.size())),
          "the edited escalation must invalidate the source checkpoint");
    const auto escalation_growth =
        retry_page_growth(original.summary().prompt_tokens, escalated_prompt,
                          static_cast<std::uint32_t>(candidate.size()));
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
            run(frontend, escalation, poll, rt::ReasoningLimitAction::Close, thought_tokens, &next);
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
        const auto checkpoint_reuse = pages == 2 ? escalation.prefilled.front().size() - 1 : 0;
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
              streamed_reasoning ==
                  "First check which number is the larger one.\n\nFour is larger." &&
              result.result.reasoning == streamed_reasoning,
          "a cycle exclusion at the cap must cleanly retry with a refunded reasoning allowance: " +
              result.error);
    require_retry(program, retry, "cycle at the reasoning cap");

    ScriptProgram unfunded;
    unfunded.attempts      = {first};
    unfunded.exclusions    = {{2}};
    unfunded.paged_context = true;
    // Two body tokens reach the cap; the proposed close and first answer token must be
    // trimmed, then sampled again after the funding check leaves the lane active.
    unfunded.verification = std::pair{0U, cap - 2};
    const auto growth =
        retry_page_growth(frontend.prepare(input).summary().prompt_tokens, retry, cap);
    unfunded.kv_pages = growth.original_pages;
    const auto closed = run(frontend, unfunded, input, rt::ReasoningLimitAction::Close, cap,
                            nullptr, {}, growth.original_output);
    check(closed.error.empty() && closed.result.content == "4" &&
              closed.result.recovery.attempts == 0 && unfunded.prefilled.size() == 1 &&
              closed.result.reasoning_limit.forced_closes == 1 &&
              closed.result.reasoning_limit.used_tokens == cap &&
              closed.widest_decode_round_tokens == 4 &&
              closed.result.generated_token_ids == first &&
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
              outcome.result.reasoning.find("\n\n") != std::string::npos &&
              outcome.result.reasoning.find("\ufffd\n\n") == std::string::npos &&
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
              trigger->generated_tokens + trigger->remaining_tokens == 20000,
          "the full rejected sample prefix consumes the original output budget");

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
    const auto baseline   = concat({Tokens{fi::kThinkCloseToken},
                                    tokenizer.encode_trusted("Baseline."), Tokens{fi::kEosToken}});
    const auto peer_token = tokenizer.encode_trusted(" working").front();
    Tokens peer_output(invalid.size() + 8, peer_token);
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
    const auto growth =
        retry_page_growth(prompt_tokens, expected, static_cast<std::uint32_t>(candidate.size()));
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
              program.prefill_output_tokens[1] == growth.remaining_output,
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
    const auto growth       = retry_page_growth(prompt_tokens, expected, 1);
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
        check(
            branch.content == "Four." && branch.reasoning_limit.retries == 1 &&
                branch.reasoning_tokens == 1 && program.prefilled.size() == 4 &&
                program.prefilled[2] == expected &&
                program.prefill_output_tokens[2] == growth.remaining_output,
            "a disposable notice retry must keep the exact remaining budget after its first token");
        check(program.prefill_lanes.size() == 4 && program.reused[1] == prompt_tokens - 1 &&
                  program.prefill_lanes[0] != program.prefill_lanes[1] &&
                  program.prefill_lanes[2] != program.prefill_lanes[0] &&
                  (program.prefill_lanes[2] != program.prefill_lanes[1]) == spare &&
                  program.reused[2] == (spare ? prompt_tokens : 0) &&
                  program.prefill_lanes[3] == program.prefill_lanes[0] &&
                  next.reused_prompt_tokens == prompt_tokens - 1,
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
    const auto committed     = capped_nudge ? static_cast<std::uint32_t>(first.size()) : cap;
    const auto growth        = retry_page_growth(prompt_tokens, expected, committed);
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
                          program.prefill_output_tokens.back() == growth.remaining_output,
                      "the settled capture must fund the queued replacement with its exact "
                      "prompt and remaining budget");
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
            check(admitted.reused_prompt_tokens == prompt_tokens - 1,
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
    Tokens donor_output(script.size() + 8, answer.front());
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
        check(next.reused_prompt_tokens == frontend.prepare(input).summary().prompt_tokens - 1 &&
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
    const auto growth = retry_page_growth(frontend.prepare(input).summary().prompt_tokens, expected,
                                          thinking_limit);
    program.paged_context = true;
    program.kv_pages      = growth.retry_pages;
    const Outcome outcome = run(frontend, program, input, rt::ReasoningLimitAction::Retry,
                                thinking_limit, nullptr, {}, growth.original_output);
    const ninfer::GenerationResult& result = outcome.result;
    check(outcome.error.empty(), "reasoning limit: request failed: " + outcome.error);
    check(result.finish_reason == ninfer::FinishReason::StopToken && result.content == "Four." &&
              result.recovery.attempts == 1 && result.reasoning_limit.retries == 1 &&
              result.reasoning_limit.used_tokens == 0 && result.reasoning_limit.limit_reached &&
              result.reasoning_tokens == 3,
          "reasoning limit: the budget retries once without reasoning ('" + result.content +
              "', used " + std::to_string(result.reasoning_limit.used_tokens) + ")");
    require_retry(program, expected, "reasoning limit");
    check(program.prefill_output_tokens.size() == 2 &&
              program.prefill_output_tokens.back() == growth.remaining_output,
          "the reasoning-limit notice must retain the exact unspent output allowance");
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

void loop_progress_arms(const ds::Frontend& frontend, const fi::Tokenizer& tokenizer) {
    using ninfer::ChatRole;
    using ninfer::LoopProgressArm;
    ninfer::PromptInput input;
    input.messages.push_back(text_message(ChatRole::User, "Check whether the build has finished."));
    input.options.tool_jsons = {
        R"({"type":"function","function":{"name":"status","parameters":{"type":"object"}}})"};
    std::string passage = "Archived analysis: ";
    for (int i = 0; i < 90; ++i) {
        passage += "worker " + std::to_string(i) + " checked the outstanding compile unit. ";
    }
    input.messages.push_back(
        ninfer::ChatMessage{.role = ChatRole::Assistant, .reasoning_content = passage});
    input.messages.push_back(text_message(ChatRole::User, "Continue."));
    input.messages.push_back(ninfer::ChatMessage{
        .role = ChatRole::Assistant, .reasoning_content = "Keep this unrelated thought."});
    input.messages.push_back(text_message(ChatRole::User, "Use the status tool."));
    const auto add_poll = [&](ninfer::PromptInput& chat, int round, const std::string& result) {
        const std::string id = "status_" + std::to_string(round);
        chat.messages.push_back(ninfer::ChatMessage{
            .role              = ChatRole::Assistant,
            .reasoning_content = "Proof turn. " + passage,
            .tool_calls = {ninfer::ToolCall{.id = id, .name = "status", .arguments_json = "{}"}}});
        auto tool         = text_message(ChatRole::Tool, result);
        tool.tool_call_id = id;
        chat.messages.push_back(std::move(tool));
    };
    for (int i = 1; i <= 3; ++i) { add_poll(input, i, "Pending."); }
    const auto body = tokenizer.encode_trusted(passage);
    const auto call =
        tokenizer.encode_trusted("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"status\">\n"
                                 "</｜DSML｜ invoke>\n</｜DSML｜ calls>");
    const auto repeat = concat({Tokens{fi::kThinkCloseToken}, call, Tokens{fi::kEosToken}});
    const auto copied = concat({body, repeat});
    const auto answer =
        concat({tokenizer.encode_trusted("It is still pending."), Tokens{fi::kEosToken}});
    const auto thinking_answer = concat({Tokens{fi::kThinkCloseToken}, answer});
    const auto fresh =
        concat({tokenizer.encode_trusted("The job may have just finished."), repeat});
    const auto render = [&](std::span<const TokenId> ids) {
        std::string text;
        for (auto id : ids) { text += tokenizer.token_bytes(id); }
        return text;
    };
    const auto run_arm = [&](ScriptProgram& program, const ninfer::PromptInput& chat,
                             LoopProgressArm arm, std::uint32_t output = 20000,
                             std::optional<std::uint32_t> cap = std::nullopt) {
        return run(frontend, program, chat, rt::ReasoningLimitAction::Close, cap, nullptr, {},
                   output, CancelRetry::No, ninfer::OutputDelivery::TerminalOnly,
                   ninfer::LoopProgressArms{1} << static_cast<std::size_t>(arm));
    };
    const auto has = [](std::string_view text, std::string_view passage_text) {
        return text.find(passage_text) != std::string_view::npos;
    };
    const auto stripped = [&](const ScriptProgram& program, std::size_t attempt) {
        if (program.prefilled.size() <= attempt) { return false; }
        const auto retry = render(program.prefilled[attempt]);
        return !has(retry, "Archived analysis:") && !has(retry, "Proof turn.") &&
               has(retry, "Keep this unrelated thought.");
    };

    ScriptProgram m1;
    m1.attempts               = {copied, thinking_answer};
    const auto stripped_nudge = run_arm(m1, input, LoopProgressArm::StripRecovery);
    check(stripped_nudge.error.empty() && stripped_nudge.result.recovery.attempts == 1 &&
              stripped(m1, 1) && m1.reused[1] == 0 && !m1.prefill_cache_writes[1],
          "M1 nudge must clear proof and nonproof copied history, not unrelated reasoning");

    const auto cap_body = static_cast<std::uint32_t>(body.size());
    const auto m1_arm   = ninfer::LoopProgressArms{1}
                          << static_cast<std::size_t>(LoopProgressArm::StripRecovery);
    auto empty_history  = input;
    for (auto& message : empty_history.messages) { message.reasoning_content.clear(); }
    ScriptProgram no_edit;
    no_edit.lane_count = no_edit.kv_pages = 2;
    no_edit.attempts                      = {copied, thinking_answer};
    no_edit.exclusions                    = {{body.size() - 2}};
    const auto reused_cap =
        run_arm(no_edit, empty_history, LoopProgressArm::StripRecovery, 20000, cap_body);
    check(reused_cap.error.empty() && trigger_count(reused_cap, "repeated_reasoning") == 1 &&
              no_edit.prefill_cache_writes == std::vector{true, true} &&
              no_edit.reused ==
                  std::vector{0U, frontend.prepare(empty_history).summary().prompt_tokens - 1},
          "M1 pre-close retry with no reasoning to remove keeps its writable turn checkpoint");

    auto next_turn = input;
    add_poll(next_turn, 4, "Finished.");
    for (const bool spare : {true, false}) {
        ScriptProgram program;
        ScriptProgram::RamProbe ram;
        ram.peer_submitted.store(true);
        ram.capture_ready.store(true);
        ram.peer_script    = 3;
        program.lane_count = program.kv_pages = spare ? 2 : 1;
        program.ram                           = spare ? nullptr : &ram;
        program.attempts                      = {copied, thinking_answer, thinking_answer};
        program.exclusions                    = {{body.size() - 2}};
        const auto retry =
            run(frontend, program, input, rt::ReasoningLimitAction::Close, cap_body, &next_turn, {},
                20000, CancelRetry::No, ninfer::OutputDelivery::TerminalOnly, m1_arm);
        check(retry.error.empty() && trigger_count(retry, "repeated_reasoning") == 1 &&
                  stripped(program, 1) &&
                  program.prefill_cache_writes == std::vector{true, false, true} &&
                  program.prefill_lanes ==
                      (spare ? std::vector{0U, 1U, 0U} : std::vector{0U, 0U, 0U}) &&
                  program.reused ==
                      std::vector{0U, 0U, frontend.prepare(input).summary().prompt_tokens - 1} &&
                  (spare || (ram.captures.load() == 1 && ram.restores == 1)),
              "M1 pre-close rewrite preserves the original on a spare lane or in RAM: " +
                  retry.error);
    }

    auto short_edit                                                       = empty_history;
    short_edit.messages[short_edit.messages.size() - 2].reasoning_content = "Previous thought.";
    const auto short_thought   = tokenizer.encode_trusted("Check the current status.");
    const auto original_tokens = frontend.prepare(short_edit).summary().prompt_tokens;
    ScriptProgram unfunded_edit;
    unfunded_edit.paged_context = true;
    unfunded_edit.kv_pages      = pages_for(original_tokens + 1024);
    unfunded_edit.attempts      = {concat({short_thought, thinking_answer})};
    unfunded_edit.exclusions    = {{2}};
    const auto closed = run_arm(unfunded_edit, short_edit, LoopProgressArm::StripRecovery,
                                unfunded_edit.kv_pages * kPageTokens - original_tokens + 1,
                                static_cast<std::uint32_t>(short_thought.size()));
    check(closed.error.empty() && closed.result.content == "It is still pending." &&
              closed.result.reasoning_limit.forced_closes == 1 &&
              trigger_count(closed, "repeated_reasoning") == 0 &&
              unfunded_edit.prefilled.size() == 1,
          "an unfunded M1 edit must leave the original lane runnable for the forced close");

    ScriptProgram intake;
    intake.attempts = {thinking_answer};
    auto deduped    = input;
    for (auto& message : std::span(deduped.messages).subspan(5)) {
        message.reasoning_content.clear();
    }
    const auto expected_intake = frontend.prepare(std::move(deduped));
    const auto intake_result   = run_arm(intake, input, LoopProgressArm::StripIntake);
    check(intake_result.error.empty() && !intake.prefilled.empty() &&
              std::ranges::equal(intake.prefilled.front(), expected_intake.token_ids()),
          "M1i keeps the first long reasoning and strips later near-duplicates before encoding");

    auto two_rounds = input;
    two_rounds.messages.resize(two_rounds.messages.size() - 2);
    ScriptProgram intake_proof;
    intake_proof.attempts = {copied, thinking_answer};
    // The two-round proof compares a passage, not the full lead-in.
    const auto retained_proof = run_arm(intake_proof, two_rounds, LoopProgressArm::StripIntake);
    check(retained_proof.error.empty() &&
              trigger_count(retained_proof, "duplicate_tool_call") == 1 &&
              intake_proof.prefilled.size() == 2 &&
              !has(render(intake_proof.prefilled[1]), "Proof turn.") &&
              has(render(intake_proof.prefilled[1]), "Archived analysis:"),
          "M1i preserves the two-round proof without putting stripped reasoning back on retry");

    ScriptProgram intake_poll;
    intake_poll.attempts = {repeat, copied, thinking_answer};
    const auto intake_m2 = run(
        frontend, intake_poll, input, rt::ReasoningLimitAction::Close, {}, nullptr, {}, 20000,
        CancelRetry::No, ninfer::OutputDelivery::TerminalOnly,
        (ninfer::LoopProgressArms{1} << static_cast<std::size_t>(LoopProgressArm::StripIntake)) |
            (ninfer::LoopProgressArms{1}
             << static_cast<std::size_t>(LoopProgressArm::RejectCopiedPoll)));
    check(intake_m2.error.empty() && trigger_count(intake_m2, "copied_tool_poll") == 1 &&
              intake_poll.prefilled.size() == 3 &&
              has(render(intake_poll.prefilled[1]), "Archived analysis:") &&
              !has(render(intake_poll.prefilled[1]), "Proof turn.") && stripped(intake_poll, 2),
          "M2 compares with original proof reasoning while both retries render the M1i prompt");

    ScriptProgram m2;
    m2.attempts         = {repeat, copied, thinking_answer};
    const auto rejected = run_arm(m2, input, LoopProgressArm::RejectCopiedPoll);
    check(rejected.error.empty() && rejected.result.tool_calls.empty() &&
              trigger_count(rejected, "copied_tool_poll") == 1 && stripped(m2, 2) &&
              !rejected.result.recovery.tool_free_retry,
          "M2 rejects the copied parsed poll once and funds a native M1 attempt");

    ScriptProgram poller;
    poller.attempts   = {repeat, fresh};
    const auto fourth = run_arm(poller, input, LoopProgressArm::RejectCopiedPoll);
    check(fourth.error.empty() && fourth.result.tool_calls.size() == 1 &&
              fourth.result.recovery.outcome == ninfer::RecoveryOutcome::AffirmedRepeat,
          "M2 must affirm a fresh short poll");
    if (fourth.result.tool_calls.size() == 1) {
        auto ready = input;
        ready.messages.push_back(ninfer::ChatMessage{.role              = ChatRole::Assistant,
                                                     .reasoning_content = fourth.result.reasoning,
                                                     .tool_calls = fourth.result.tool_calls});
        auto result         = text_message(ChatRole::Tool, "Finished.");
        result.tool_call_id = fourth.result.tool_calls.front().id;
        ready.messages.push_back(std::move(result));
        ScriptProgram after_change;
        after_change.attempts = {
            concat({Tokens{fi::kThinkCloseToken}, tokenizer.encode_trusted("The build finished."),
                    Tokens{fi::kEosToken}})};
        const auto done = run_arm(after_change, ready, LoopProgressArm::RejectCopiedPoll);
        check(done.error.empty() && done.result.recovery.attempts == 0 &&
                  done.result.content == "The build finished.",
              "the fourth poll's changed result ends the unchanged proof");
    }

    auto batch = input;
    batch.messages.resize(5);
    batch.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"queue","parameters":{"type":"object"}}})");
    for (int i = 1; i <= 5; ++i) {
        add_poll(batch, i, "Pending.");
        if (i >= 3) {
            const auto id = "queue_" + std::to_string(i);
            batch.messages[batch.messages.size() - 2].tool_calls.push_back(
                ninfer::ToolCall{.id = id, .name = "queue", .arguments_json = "{}"});
            auto result         = text_message(ChatRole::Tool, "Two jobs waiting.");
            result.tool_call_id = id;
            batch.messages.push_back(std::move(result));
        }
    }
    const auto repeat_batch =
        concat({Tokens{fi::kThinkCloseToken},
                tokenizer.encode_trusted("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"status\">\n"
                                         "</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"queue\">\n"
                                         "</｜DSML｜ invoke>\n</｜DSML｜ calls>"),
                Tokens{fi::kEosToken}});
    for (const auto arm : {LoopProgressArm::NudgeProgress, LoopProgressArm::LatestReminder}) {
        ScriptProgram nudge;
        nudge.attempts    = {repeat, thinking_answer};
        const auto result = run_arm(nudge, input, arm);
        const auto prompt =
            nudge.prefilled.size() == 2 ? render(nudge.prefilled[1]) : std::string{};
        const bool reminder = arm == LoopProgressArm::LatestReminder;
        check(result.error.empty() && has(prompt, "This exact call has already run 3 times") &&
                  !has(prompt, "only when polling") &&
                  (reminder
                       ? has(prompt, "<｜Assistant｜><think><｜latest_reminder｜>Not executed.")
                       : has(prompt, "<tool_result>Not executed. This exact call")),
              "M3/M3r render the same progress notice in the selected native placement");

        ScriptProgram batch_nudge;
        batch_nudge.attempts    = {repeat_batch, thinking_answer};
        const auto batch_result = run_arm(batch_nudge, batch, arm);
        const auto batch_prompt =
            batch_nudge.prefilled.size() == 2 ? render(batch_nudge.prefilled[1]) : std::string{};
        const auto first =
            batch_prompt.find("<tool_result>Not executed. This exact call has already run 5 times");
        const auto second =
            batch_prompt.find("<tool_result>Not executed. This exact call has already run 3 times");
        check(batch_result.error.empty() && !has(batch_prompt, "only when polling") &&
                  (reminder ? has(batch_prompt, "<｜latest_reminder｜>Not executed. The proposed "
                                                "calls have already run 5, 3 times")
                            : first < second && second != std::string::npos),
              "M3/M3r report each unchanged call's own execution count in batch order");
    }

    ScriptProgram m4;
    constexpr std::uint32_t allowance = 40;
    const auto budget                 = static_cast<std::uint32_t>(repeat.size()) + 4 * allowance;
    m4.attempts = {repeat,
                   concat({Tokens(body.begin(), body.begin() + allowance), thinking_answer})};
    const auto limited = run_arm(m4, input, LoopProgressArm::SmallerAllowance, budget);
    check(limited.error.empty() && limited.result.reasoning_limit.budget_tokens == allowance &&
              limited.result.reasoning_limit.used_tokens == allowance &&
              limited.result.reasoning_limit.forced_closes == 1 &&
              m4.prefill_output_tokens.size() == 2 && m4.prefill_output_tokens[1] == 4 * allowance,
          "M4 caps committed retry reasoning without reducing its output reservation");

    ScriptProgram m5;
    m5.attempts            = {repeat, answer};
    const auto no_thinking = run_arm(m5, input, LoopProgressArm::NoNudgeThinking);
    check(no_thinking.error.empty() && no_thinking.result.reasoning_tokens == 0 &&
              m5.prefilled.size() == 2 && m5.prefilled.back().back() == fi::kThinkCloseToken &&
              !no_thinking.result.content.empty(),
          "M5 closes the uncapped nudge's prompt header");

    auto schema_poll = input;
    schema_poll.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"check","parameters":{"type":"object","properties":{"action":{"type":"string","pattern":"^ready$"}},"required":["action"],"additionalProperties":false}}})");
    const auto invalid_poll = tokenizer.encode_trusted(
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"check\">\n"
        "<｜DSML｜ parameter name=\"action\" string=\"true\">wrong</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>");
    ScriptProgram m5_schema;
    m5_schema.enforce_suppression = true;
    m5_schema.attempts = {repeat, concat({invalid_poll, Tokens{fi::kEosToken}}), thinking_answer};
    const auto resumed_thinking = run_arm(m5_schema, schema_poll, LoopProgressArm::NoNudgeThinking);
    check(resumed_thinking.error.empty() &&
              resumed_thinking.result.content == "It is still pending." &&
              resumed_thinking.result.finish_reason == ninfer::FinishReason::StopToken &&
              trigger_count(resumed_thinking, "tool_schema_invalid") == 1 &&
              m5_schema.prefilled.size() == 3 &&
              m5_schema.prefilled[1].back() == fi::kThinkCloseToken &&
              m5_schema.prefilled[2].back() == fi::kThinkOpenToken,
          "M5 then a thinking retry must allow EOS after an immediate reasoning close: " +
              resumed_thinking.error);

    ScriptProgram m6;
    m6.attempts = {repeat, concat({tokenizer.encode_trusted("Fresh thought."), thinking_answer})};
    const auto plain = run_arm(m6, input, LoopProgressArm::PlainRetryReasoning);
    check(plain.error.empty() && m6.prefill_sampling.size() == 2 && m6.prefill_sampling[0].p_less &&
              !m6.prefill_sampling[1].p_less && m6.prefill_sampling[1].temperature == 0.8F &&
              m6.prefill_sampling[1].top_p == 0.9F && m6.sampling_changes.size() == 1 &&
              m6.sampling_changes.front().p_less,
          "M6 uses request plain sampling for replacement reasoning and restores p-less at close");

    auto terminal = input;
    for (int i = 4; i <= 6; ++i) { add_poll(terminal, i, "Pending."); }
    ScriptProgram m7;
    m7.attempts          = {copied, answer};
    const auto escalated = run_arm(m7, terminal, LoopProgressArm::StripTerminal);
    check(escalated.error.empty() && escalated.result.recovery.tool_free_retry && stripped(m7, 1),
          "M7 also clears copied reasoning outside the selected proof on terminal escalation");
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
    loop_progress_arms(frontend, *tokenizer);
    repeated_reasoning(frontend, *tokenizer);
    cycle_at_reasoning_limit(frontend, *tokenizer);
    sustained_exclusions(frontend, *tokenizer);
    reasoning_limit(frontend, *tokenizer);
    invalid_tool_output(frontend, *tokenizer);
    cancel_completing_prefill(frontend);
    if (failures == 0) { std::cout << "PASS\n"; }
    return failures == 0 ? 0 : 1;
}
