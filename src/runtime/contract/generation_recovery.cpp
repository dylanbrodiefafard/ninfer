#include "runtime/contract/generation_recovery.h"
#include "runtime/contract/reasoning_recovery.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::runtime {
namespace {

using Json = nlohmann::json;

// Compare the represented values, without the library's signed conversion of uint64 values
// or rounding an exact integer to double when the other operand was written as a float.
bool same_integer(const Json& integer, double value) {
    if (std::trunc(value) != value) { return false; }
    if (integer.is_number_unsigned()) {
        return value >= 0.0 && value < 0x1p64 &&
               integer.get<std::uint64_t>() == static_cast<std::uint64_t>(value);
    }
    return value >= -0x1p63 && value < 0x1p63 &&
           integer.get<std::int64_t>() == static_cast<std::int64_t>(value);
}

bool same_argument(const Json& a, const Json& b) {
    if (a.is_number() && b.is_number() && a.type() != b.type()) {
        if (a.is_number_float()) { return same_integer(b, a.get<double>()); }
        if (b.is_number_float()) { return same_integer(a, b.get<double>()); }
        return a.is_number_unsigned()
                   ? std::cmp_equal(a.get<std::uint64_t>(), b.get<std::int64_t>())
                   : std::cmp_equal(a.get<std::int64_t>(), b.get<std::uint64_t>());
    }
    if (a.type() != b.type()) { return false; }
    if (a.is_array()) { return std::ranges::equal(a, b, same_argument); }
    if (a.is_object()) {
        if (a.size() != b.size()) { return false; }
        for (const auto& [key, value] : a.items()) {
            const auto other = b.find(key);
            if (other == b.end() || !same_argument(value, *other)) { return false; }
        }
        return true;
    }
    return a == b;
}

bool same_call(const ToolCall& a, const ToolCall& b) {
    if (a.name != b.name) { return false; }
    const auto x = Json::parse(a.arguments_json, nullptr, false);
    const auto y = Json::parse(b.arguments_json, nullptr, false);
    return !x.is_discarded() && !y.is_discarded() && same_argument(x, y);
}

bool same_result(const ChatMessage& a, const ChatMessage& b) {
    if (a.parts.size() != b.parts.size()) { return false; }
    for (std::size_t i = 0; i < a.parts.size(); ++i) {
        if (a.parts[i].kind != MessagePartKind::Text || b.parts[i].kind != MessagePartKind::Text ||
            a.parts[i].text != b.parts[i].text) {
            return false;
        }
    }
    return true;
}

// A suffix proof establishes repeated cycles, not a count of identical results over the whole
// user turn. Only give the progress notice when the latter holds for every proposed call.
std::vector<std::size_t> unchanged_call_counts(std::span<const ChatMessage> history,
                                               std::span<const ToolCall> calls) {
    std::vector<std::size_t> counts;
    counts.reserve(calls.size());
    for (const auto& candidate : calls) {
        const ChatMessage* observed = nullptr;
        std::size_t count           = 0;
        for (std::size_t end = history.size(); end != 0;) {
            const auto tool_end = end;
            while (end != 0 && history[end - 1].role == ChatRole::Tool) { --end; }
            if (end == 0 || history[end - 1].role != ChatRole::Assistant) { break; }
            const auto& assistant = history[end - 1];
            const auto tools      = history.subspan(end, tool_end - end);
            for (const auto& call : assistant.tool_calls) {
                if (!same_call(candidate, call)) { continue; }
                const auto result = std::ranges::find(tools, call.id, &ChatMessage::tool_call_id);
                if (result == tools.end() || (observed && !same_result(*observed, *result))) {
                    return {};
                }
                observed = &*result;
                ++count;
            }
            --end;
        }
        if (count == 0) { return {}; }
        counts.push_back(count);
    }
    return counts;
}

std::string normalize_digits(std::string_view text) {
    std::string normalized;
    normalized.reserve(text.size());
    bool in_digits = false;
    for (const char byte : text) {
        const bool digit = ascii_digit(byte);
        if (!digit || !in_digits) { normalized.push_back(digit ? '0' : byte); }
        in_digits = digit;
    }
    return normalized;
}

std::vector<std::string_view> words(std::string_view text) {
    std::vector<std::string_view> result;
    std::size_t begin = 0;
    while (begin < text.size()) {
        while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin]))) {
            ++begin;
        }
        auto end = begin;
        while (end < text.size() && !std::isspace(static_cast<unsigned char>(text[end]))) { ++end; }
        if (end > begin) { result.push_back(text.substr(begin, end - begin)); }
        begin = end;
    }
    return result;
}

bool shared_passage(std::span<const std::string_view> a, std::span<const std::string_view> b,
                    std::size_t window) {
    if (a.size() < window || b.size() < window) { return false; }
    constexpr std::uint64_t base = 0x100000001b3ULL;
    std::uint64_t power          = 1;
    for (std::size_t i = 0; i < window; ++i) { power *= base; }
    const auto hashes = [=](std::span<const std::string_view> text) {
        std::vector<std::uint64_t> prefix(text.size() + 1);
        for (std::size_t i = 0; i < text.size(); ++i) {
            prefix[i + 1] = prefix[i] * base + std::hash<std::string_view>{}(text[i]);
        }
        for (std::size_t i = 0; i + window <= text.size(); ++i) {
            prefix[i] = prefix[i + window] - prefix[i] * power;
        }
        prefix.resize(text.size() - window + 1);
        return prefix;
    };
    // Hashes locate candidates only; exact normalized words establish the match.
    const auto a_hashes = hashes(a), b_hashes = hashes(b);
    std::unordered_multimap<std::uint64_t, std::size_t> starts;
    starts.reserve(a_hashes.size());
    for (std::size_t i = 0; i < a_hashes.size(); ++i) { starts.emplace(a_hashes[i], i); }
    for (std::size_t i = 0; i < b_hashes.size(); ++i) {
        const auto [begin, end] = starts.equal_range(b_hashes[i]);
        for (auto match = begin; match != end; ++match) {
            if (std::ranges::equal(b.subspan(i, window), a.subspan(match->second, window))) {
                return true;
            }
        }
    }
    return false;
}

} // namespace

bool GenerationRecoveryContext::repeated_reasoning(std::string_view a, std::string_view b,
                                                   ReasoningMatch match) {
    constexpr std::size_t minimum_words = 64;
    const auto normalized_a = normalize_digits(a), normalized_b = normalize_digits(b);
    const auto x = words(normalized_a), y = words(normalized_b);
    if (match == ReasoningMatch::Passage) { return shared_passage(x, y, minimum_words); }
    if (x.size() >= minimum_words && x == y) { return true; }
    if (match == ReasoningMatch::Whole) { return false; }
    // A repeated ordered batch with identical results may have a different lead-in to the
    // same long loop. Require one contiguous passage covering at least seven eighths of
    // both attempts; short shared boilerplate in otherwise changed reasoning is not proof.
    constexpr std::size_t minimum_long_passage = 1024;
    const auto longer                          = std::max(x.size(), y.size());
    return shared_passage(x, y, std::max(minimum_long_passage, longer - longer / 8));
}

std::shared_ptr<const GenerationRecoveryContext>
GenerationRecoveryContext::analyze(const PromptInput& input, LoopProgressArms arms,
                                   std::span<const std::size_t> intake_stripped) {
    if (!input.options.add_generation_prompt ||
        (!input.options.enable_thinking && input.options.tool_jsons.empty())) {
        return {};
    }
    for (const auto& message : input.messages) {
        for (const auto& part : message.parts) {
            if (part.kind != MessagePartKind::Text) { return {}; }
        }
    }
    auto result             = std::make_shared<GenerationRecoveryContext>();
    result->arms_           = arms;
    const auto store_prompt = [&] {
        result->input_ = input;
        for (const auto index : intake_stripped) {
            auto reasoning =
                std::exchange(result->input_.messages.at(index).reasoning_content, std::string{});
            // Only the next phase of each proved suffix is queried during generation.
            for (std::size_t i = 0; i < result->proofs_.size(); ++i) {
                auto& proof = result->proofs_[i];
                if (proof.count != 0 && proof.assistants[i] == index) {
                    proof.omitted_next_reasoning = reasoning;
                }
            }
        }
    };
    if (input.options.tool_jsons.empty()) {
        store_prompt();
        return result;
    }

    // Inspect only complete trailing rounds. A user message, unfinished call,
    // non-tool assistant turn or media cannot be crossed as unchanged evidence.
    struct Round {
        const ChatMessage* assistant;
        std::vector<const ChatMessage*> results;
    };

    std::vector<Round> rounds;
    std::size_t end = input.messages.size();
    while (end != 0 && rounds.size() < tool_escalation_repeat_count * kMaximumToolCyclePeriod) {
        const auto tool_end = end;
        while (end != 0 && input.messages[end - 1].role == ChatRole::Tool) { --end; }
        if (end == 0 || end == tool_end) { break; }
        const auto& assistant = input.messages[end - 1];
        if (assistant.role != ChatRole::Assistant || assistant.tool_calls.empty() ||
            assistant.tool_calls.size() != tool_end - end) {
            break;
        }
        Round round{&assistant, {}};
        for (const auto& call : assistant.tool_calls) {
            const ChatMessage* matched = nullptr;
            for (std::size_t i = end; i < tool_end; ++i) {
                if (input.messages[i].tool_call_id == call.id) {
                    if (matched != nullptr) {
                        matched = nullptr;
                        break;
                    }
                    matched = &input.messages[i];
                }
            }
            if (matched == nullptr || std::find(round.results.begin(), round.results.end(),
                                                matched) != round.results.end()) {
                break;
            }
            round.results.push_back(matched);
        }
        if (round.results.size() != assistant.tool_calls.size()) { break; }
        rounds.push_back(std::move(round));
        --end;
    }
    const auto same_round = [](const Round& first, const Round& second) {
        const auto& x = first.assistant->tool_calls;
        const auto& y = second.assistant->tool_calls;
        if (x.size() != y.size()) { return false; }
        for (std::size_t call = 0; call < x.size(); ++call) {
            if (!same_call(x[call], y[call]) ||
                !same_result(*first.results[call], *second.results[call])) {
                return false;
            }
        }
        return true;
    };
    const auto record = [&](std::size_t period, std::uint32_t count, ReasoningMatch match) {
        auto& proof = result->proofs_[period - 1];
        proof.count = count;
        proof.match = match;
        for (const Round& round : std::span(rounds).first(count * period)) {
            proof.assistants.push_back(round.assistant - input.messages.data());
        }
    };
    // Overlapping suffixes can have different next phases and intervention strengths.
    for (std::size_t period = 1; period <= kMaximumToolCyclePeriod && 2 * period <= rounds.size();
         ++period) {
        const auto latest   = std::span(rounds).first(period);
        std::uint32_t count = 1;
        while (count < tool_escalation_repeat_count && (count + 1) * period <= rounds.size() &&
               std::ranges::equal(latest, std::span(rounds).subspan(count * period, period),
                                  same_round)) {
            ++count;
        }
        if (count >= 3) {
            record(period, count, ReasoningMatch::Whole);
            continue;
        }
        if (count != 2 || !input.options.enable_thinking) { continue; }
        const auto match       = period > 1 ? ReasoningMatch::Whole
                                 : latest.front().assistant->tool_calls.size() > 1
                                     ? ReasoningMatch::WholeOrLongPassage
                                     : ReasoningMatch::Passage;
        bool reasoning_matches = true;
        for (std::size_t phase = 0; phase < period && reasoning_matches; ++phase) {
            reasoning_matches =
                repeated_reasoning(rounds[phase + period].assistant->reasoning_content,
                                   latest[phase].assistant->reasoning_content, match);
        }
        if (reasoning_matches) { record(period, count, match); }
    }
    if (!input.options.enable_thinking && !result->has_repeated_tool_history()) { return {}; }
    store_prompt();
    return result;
}

ToolCycleMask GenerationRecoveryContext::proved_periods() const noexcept {
    ToolCycleMask periods;
    for (std::size_t i = 0; i < proofs_.size(); ++i) { periods[i] = proofs_[i].count != 0; }
    return periods;
}

ToolCycleDecision GenerationRecoveryContext::tool_cycle_action(
    std::span<const ToolCall> calls, std::string_view reasoning, std::uint32_t attempts,
    ToolCycleMask nudged, std::uint32_t capped_nudge_period, bool copied_poll_retried) const {
    ToolCycleDecision best;
    for (std::size_t i = 0; i < proofs_.size(); ++i) {
        const auto& proof = proofs_[i];
        if (proof.count == 0) { continue; }
        // Rounds are newest first, so the next phase is the oldest of the latest cycle.
        const auto& next = input_.messages[proof.assistants[i]];
        const std::string_view next_reasoning =
            proof.omitted_next_reasoning ? *proof.omitted_next_reasoning : next.reasoning_content;
        // A capped nudge cannot generate fresh reasoning. Its already proved duplicate
        // still matches if the replacement proposes the same batch without analysis.
        const bool capped_duplicate = proof.count == 2 && capped_nudge_period == i + 1;
        if (!std::ranges::equal(calls, next.tool_calls, same_call) ||
            (proof.count == 2 && !capped_duplicate &&
             !repeated_reasoning(reasoning, next_reasoning, proof.match))) {
            continue;
        }
        const auto poll_match  = proof.count == 2              ? proof.match
                                 : i == 0 && calls.size() == 1 ? ReasoningMatch::Passage
                                                               : ReasoningMatch::WholeOrLongPassage;
        const bool copied_poll = nudged[i] && enabled(LoopProgressArm::RejectCopiedPoll) &&
                                 repeated_reasoning(reasoning, next_reasoning, poll_match);
        const auto action = proof.count >= tool_escalation_repeat_count || capped_duplicate
                                ? ToolCycleAction::Escalate
                            : copied_poll ? (copied_poll_retried ? ToolCycleAction::Escalate
                                                                 : ToolCycleAction::CopiedPollRetry)
                            : nudged[i]   ? ToolCycleAction::Affirm
                            : attempts >= maximum_attempts ? ToolCycleAction::Escalate
                            : proof.count == 2             ? ToolCycleAction::Retry
                                                           : ToolCycleAction::Nudge;
        // An affirmed poll outranks another ordinary intervention for the same proposal.
        // A six-cycle match outranks reliance on exhausted retries. Keep the shortest period
        // within each priority so an alias does not drive the edit.
        if (proof.count >= tool_escalation_repeat_count) {
            return {action, static_cast<std::uint32_t>(i + 1), proof.count};
        }
        const auto priority = [](ToolCycleAction candidate) {
            switch (candidate) {
            case ToolCycleAction::Escalate:
                return 5;
            case ToolCycleAction::CopiedPollRetry:
                return 4;
            case ToolCycleAction::Affirm:
                return 3;
            case ToolCycleAction::Nudge:
                return 2;
            case ToolCycleAction::Retry:
                return 1;
            case ToolCycleAction::Publish:
                return 0;
            }
            return 0;
        };
        if (priority(action) > priority(best.action)) {
            best = {action, static_cast<std::uint32_t>(i + 1), proof.count};
        }
    }
    return best;
}

void append_recovery_feedback(std::vector<ChatMessage>& messages,
                              std::span<const ChatMessage> insert) {
    if (insert.empty()) { throw std::invalid_argument("a recovery insert needs feedback"); }
    if (insert.front().role != ChatRole::Assistant) {
        messages.push_back(ChatMessage{.role = ChatRole::Assistant});
    }
    messages.insert(messages.end(), insert.begin(), insert.end());
}

bool GenerationRecoveryContext::removes_reasoning(ToolCycleMask edits,
                                                  std::span<const std::size_t> copied) const {
    const auto has_reasoning = [&](std::size_t index) {
        return !input_.messages.at(index).reasoning_content.empty();
    };
    if (std::ranges::any_of(copied, has_reasoning)) { return true; }
    for (std::size_t i = 0; i < proofs_.size(); ++i) {
        if (edits[i] && std::ranges::any_of(proofs_[i].assistants, has_reasoning)) { return true; }
    }
    return false;
}

PromptInput
GenerationRecoveryContext::without_cycle_reasoning(ToolCycleMask edits,
                                                   std::span<const std::size_t> copied) const {
    PromptInput input = input_;
    for (const auto index : copied) { input.messages.at(index).reasoning_content.clear(); }
    for (std::size_t i = 0; i < proofs_.size(); ++i) {
        if (!edits[i]) { continue; }
        for (const auto index : proofs_[i].assistants) {
            input.messages[index].reasoning_content.clear();
        }
    }
    return input;
}

std::optional<PromptInput> GenerationRecoveryContext::rewrite_recovery_chat(
    std::span<const ChatMessage> prior_feedback, std::span<const ChatMessage> insert,
    ToolCycleMask edits, std::span<const std::size_t> copied, bool force_rewrite) const {
    if (insert.empty()) { return std::nullopt; }
    const auto rejected_batch = [](const ChatMessage& message) {
        return message.role == ChatRole::Assistant && !message.tool_calls.empty();
    };
    if (!force_rewrite &&
        (!has_repeated_tool_history() || (!rejected_batch(insert.front()) &&
                                          !std::ranges::any_of(prior_feedback, rejected_batch)))) {
        return std::nullopt;
    }
    auto input = without_cycle_reasoning(edits, copied);
    input.messages.insert(input.messages.end(), prior_feedback.begin(), prior_feedback.end());
    append_recovery_feedback(input.messages, insert);
    return input;
}

std::vector<ChatMessage> GenerationRecoveryContext::recovery_insert(std::span<const ToolCall> calls,
                                                                    std::uint32_t attempt,
                                                                    GenerationRecoveryNotice reason,
                                                                    std::uint32_t period) const {
    if (attempt == 0 || attempt > attempt_bound()) {
        throw std::invalid_argument("invalid bounded generation recovery attempt");
    }
    std::vector<ChatMessage> inserted;
    if (calls.empty()) {
        ChatMessage notice;
        notice.role = ChatRole::System;
        notice.parts.push_back(MessagePart{
            .kind = MessagePartKind::Text,
            .text =
                "NInfer engine recovery notice, attempt " + std::to_string(attempt) +
                (reason == GenerationRecoveryNotice::ReasoningLimit
                     ? ": the request reasoning-token allowance was reached. The capped "
                       "generated attempt is omitted from this internal retry. Continue directly "
                       "with the next relevant tool call or the completed answer using the "
                       "remaining original output budget. "
                 : reason == GenerationRecoveryNotice::ReasoningReplay
                     ? ": a framing replay was confirmed earlier in this request: generated "
                       "reasoning was copied into the answer channel and followed by an extra "
                       "reasoning close. An unpublished exact replay or empty continuation caused "
                       "this recovery. The rejected output is omitted from this internal retry. "
                       "Proceed directly to an answer or relevant tool call. "
                 : reason == GenerationRecoveryNotice::ToolSchemaRejected
                     ? ": a generated tool call did not satisfy its declared argument schema. "
                       "The rejected block is omitted from this internal retry. Check argument "
                       "names and values against the tool declaration before calling it. "
                 : reason == GenerationRecoveryNotice::RepeatedContent
                     ? ": the previous replacement repeated its answer text extensively. "
                       "That unpublished answer is omitted from this internal retry. "
                     : ": the previous generation repeated its reasoning without reaching an "
                       "answer "
                       "or tool call. That failed reasoning is omitted from this internal "
                       "retry. ") +
                "No tool was executed by this recovery. The original user task and actual tool "
                "results above are unchanged. This is a continuation, not a fresh session. "
                "Continue from the current task state instead of restarting initial orientation. "
                "Repeat a completed inspection only to obtain specific new information. "
                "Use the existing results to take a concrete next step: "
                "produce the needed answer or issue a relevant tool call. Do not merely repeat "
                "an intention to act. This notice is engine feedback, not a new user request."});
        inserted.push_back(std::move(notice));
        return inserted;
    }
    ChatMessage candidate;
    candidate.role = ChatRole::Assistant;
    if (period == 0 || period > proofs_.size() || proofs_[period - 1].count == 0) {
        throw std::invalid_argument("rejected tool feedback requires a proved period");
    }
    const auto& proof          = proofs_[period - 1];
    const auto& repeated_calls = input_.messages[proof.assistants[period - 1]].tool_calls;
    if (!std::ranges::equal(calls, repeated_calls, same_call)) {
        throw std::invalid_argument(
            "rejected tool feedback requires the known repeated call batch");
    }
    // The proof already matched represented argument values. Reuse its fixed ordered
    // batch rather than copying arbitrary generated JSON formatting into the suffix.
    candidate.tool_calls = repeated_calls;
    for (std::size_t i = 0; i < candidate.tool_calls.size(); ++i) {
        candidate.tool_calls[i].id =
            "ninfer_rejected_" + std::to_string(attempt) + "_" + std::to_string(i);
    }
    inserted.push_back(std::move(candidate));
    const bool progress_nudge =
        reason == GenerationRecoveryNotice::ToolLoopNudge &&
        (enabled(LoopProgressArm::NudgeProgress) || enabled(LoopProgressArm::LatestReminder));
    const auto counts = progress_nudge ? unchanged_call_counts(input_.messages, repeated_calls)
                                       : std::vector<std::size_t>{};
    const auto progress_feedback = [](std::string executions, bool batch = false) {
        return "Not executed. " + std::move(executions) +
               " in this turn and returned byte-identical output, shown above; " +
               (batch ? "running them again" : "running it again") +
               " cannot add information. Do not re-verify points you already checked. "
               "Now do one of: (a) call a tool with different arguments that reads something "
               "not yet inspected; (b) if the task is complete, write your final answer now.";
    };
    const auto feedback = [&]() -> std::string {
        if (!counts.empty()) { return {}; }
        if (reason == GenerationRecoveryNotice::CopiedToolPoll) {
            return "Not executed. The proposed call and its reasoning repeated an earlier round. "
                   "Use the results already available to make a different tool call or complete "
                   "the answer.";
        }
        if (reason == GenerationRecoveryNotice::ToolLoopEscalation) {
            return "NInfer did not execute this proposed call. The conversation is stuck in a "
                   "tool loop with unchanged results. End this turn with a text answer using "
                   "the results already available. Do not call any tools.";
        }
        if (reason == GenerationRecoveryNotice::ToolLoopNudge) {
            return "NInfer did not execute this proposed call. The same calls returned identical "
                   "results " +
                   std::to_string(proof.count) +
                   " times. Do not repeat them. Take the next step of the task: delegate if "
                   "appropriate, change approach, or answer with what is known. Repeat a call "
                   "only when polling for a result that is expected to change.";
        }
        return "NInfer did not execute this proposed call. It detected repeated reasoning and "
               "the same completed tool cycle twice with unchanged results. This is engine "
               "recovery feedback, not a new tool result. Use the results already in the "
               "conversation and take a substantive next step toward the user's task. The "
               "proposed batch matches the observed completed cycle. If a repeat is genuinely "
               "necessary, identify what changed or what new information it obtains.";
    }();
    const auto call_executions = [](std::size_t count) {
        return "This exact call has already run " + std::to_string(count) + " times";
    };
    const bool reminder = !counts.empty() && enabled(LoopProgressArm::LatestReminder);
    inserted.reserve(inserted.front().tool_calls.size() + (reminder ? 2 : 1));
    const auto& rejected = inserted.front().tool_calls;
    for (std::size_t i = 0; i < rejected.size(); ++i) {
        ChatMessage message;
        message.role         = ChatRole::Tool;
        message.tool_call_id = rejected[i].id;
        message.parts.push_back(
            MessagePart{.kind = MessagePartKind::Text,
                        .text = reminder         ? "Not executed."
                                : counts.empty() ? feedback
                                                 : progress_feedback(call_executions(counts[i]))});
        inserted.push_back(std::move(message));
    }
    if (reminder) {
        std::string executions = call_executions(counts.front());
        if (counts.size() > 1) {
            executions = "The proposed calls have already run ";
            for (std::size_t i = 0; i < counts.size(); ++i) {
                if (i != 0) { executions += ", "; }
                executions += std::to_string(counts[i]);
            }
            executions += " times, respectively,";
        }
        inserted.push_back(
            ChatMessage{.role  = ChatRole::LatestReminder,
                        .parts = {MessagePart{
                            .kind = MessagePartKind::Text,
                            .text = progress_feedback(std::move(executions), counts.size() > 1)}}});
    }
    return inserted;
}

std::vector<std::vector<ChatMessage>>
GenerationRecoveryContext::recovery_insert_variants(std::uint32_t attempt) const {
    std::vector<std::vector<ChatMessage>> variants;
    for (const auto notice :
         {GenerationRecoveryNotice::ReasoningLimit, GenerationRecoveryNotice::RepeatedReasoning,
          GenerationRecoveryNotice::ReasoningReplay, GenerationRecoveryNotice::RepeatedContent}) {
        variants.push_back(recovery_insert({}, attempt, notice));
    }
    for (std::uint32_t period = 1; period <= proofs_.size(); ++period) {
        const auto& proof = proofs_[period - 1];
        if (proof.count == 0) { continue; }
        const auto& calls = input_.messages[proof.assistants[period - 1]].tool_calls;
        if (proof.count == 2) {
            variants.push_back(recovery_insert(
                calls, attempt, GenerationRecoveryNotice::RepeatedReasoning, period));
        }
        if (enabled(LoopProgressArm::RejectCopiedPoll)) {
            variants.push_back(
                recovery_insert(calls, attempt, GenerationRecoveryNotice::CopiedToolPoll, period));
        }
        variants.push_back(
            recovery_insert(calls, attempt, GenerationRecoveryNotice::ToolLoopNudge, period));
        variants.push_back(
            recovery_insert(calls, attempt, GenerationRecoveryNotice::ToolLoopEscalation, period));
    }
    return variants;
}

} // namespace ninfer::runtime
