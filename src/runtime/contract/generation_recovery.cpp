#include "runtime/contract/generation_recovery.h"
#include "runtime/contract/reasoning_recovery.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace ninfer::runtime {
namespace {

bool same_call(const ToolCall& a, const ToolCall& b) {
    if (a.name != b.name) { return false; }
    const auto x = nlohmann::json::parse(a.arguments_json, nullptr, false);
    const auto y = nlohmann::json::parse(b.arguments_json, nullptr, false);
    return !x.is_discarded() && !y.is_discarded() && x == y;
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
GenerationRecoveryContext::analyze(const PromptInput& input) {
    if (!input.options.add_generation_prompt ||
        (!input.options.enable_thinking && input.options.tool_jsons.empty())) {
        return {};
    }
    for (const auto& message : input.messages) {
        for (const auto& part : message.parts) {
            if (part.kind != MessagePartKind::Text) { return {}; }
        }
    }
    auto result = std::make_shared<GenerationRecoveryContext>();
    if (input.options.tool_jsons.empty()) {
        result->input_ = input;
        return result;
    }

    // Inspect only complete trailing rounds. A user message, unfinished call,
    // non-tool assistant turn or media cannot be crossed as unchanged evidence.
    struct Round {
        const ChatMessage* assistant;
        std::vector<const ChatMessage*> results;
    };

    constexpr std::size_t maximum_period = 4;
    std::vector<Round> rounds;
    std::size_t end = input.messages.size();
    while (end != 0 && rounds.size() < tool_escalation_repeat_count * maximum_period) {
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
        // Rounds are newest first: the next proposal repeats the oldest phase of the last cycle.
        const auto& next            = *rounds[period - 1].assistant;
        result->repeated_calls_     = next.tool_calls;
        result->repeated_reasoning_ = count == 2 ? next.reasoning_content : std::string{};
        result->reasoning_match_    = match;
        result->tool_repeat_count_  = count;
        result->cycle_assistants_.clear();
        for (const Round& round : std::span(rounds).first(count * period)) {
            result->cycle_assistants_.push_back(round.assistant - input.messages.data());
        }
    };
    // Prefer the shortest reasoning-free proof. Until it forms, keep the shortest
    // two-cycle proof backed by reasoning in every phase.
    for (std::size_t period = 1; 2 * period <= rounds.size(); ++period) {
        const auto latest   = std::span(rounds).first(period);
        std::uint32_t count = 1;
        while (count < tool_escalation_repeat_count && (count + 1) * period <= rounds.size() &&
               std::ranges::equal(latest, std::span(rounds).subspan(count * period, period),
                                  same_round)) {
            ++count;
        }
        if (count >= 3) {
            record(period, count, ReasoningMatch::Whole);
            break;
        }
        if (count != 2 || result->has_repeated_tool_history() || !input.options.enable_thinking) {
            continue;
        }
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
    result->input_ = input;
    return result;
}

bool GenerationRecoveryContext::repeats(std::span<const ToolCall> calls,
                                        std::string_view reasoning) const {
    return has_repeated_tool_history() && calls.size() == repeated_calls_.size() &&
           std::equal(calls.begin(), calls.end(), repeated_calls_.begin(), same_call) &&
           (tool_repeat_count_ >= 3 ||
            repeated_reasoning(reasoning, repeated_reasoning_, reasoning_match_));
}

ToolCycleAction GenerationRecoveryContext::tool_cycle_action(std::span<const ToolCall> calls,
                                                             std::string_view reasoning,
                                                             std::uint32_t attempts,
                                                             bool nudged) const {
    if (nudged || !repeats(calls, reasoning)) { return ToolCycleAction::Publish; }
    if (tool_repeat_count_ >= tool_escalation_repeat_count) { return ToolCycleAction::Escalate; }
    if (tool_repeat_count_ >= 3) { return ToolCycleAction::Nudge; }
    return attempts >= maximum_attempts ? ToolCycleAction::Escalate : ToolCycleAction::Retry;
}

void append_recovery_feedback(std::vector<ChatMessage>& messages,
                              std::span<const ChatMessage> insert) {
    if (insert.empty()) { throw std::invalid_argument("a recovery insert needs feedback"); }
    if (insert.front().role != ChatRole::Assistant) {
        messages.push_back(ChatMessage{.role = ChatRole::Assistant});
    }
    messages.insert(messages.end(), insert.begin(), insert.end());
}

PromptInput GenerationRecoveryContext::without_cycle_reasoning() const {
    PromptInput input = input_;
    for (const auto index : cycle_assistants_) { input.messages[index].reasoning_content.clear(); }
    return input;
}

std::optional<PromptInput>
GenerationRecoveryContext::rewrite_recovery_chat(std::span<const ChatMessage> prior_feedback,
                                                 std::span<const ChatMessage> insert) const {
    if (!has_repeated_tool_history() || insert.empty()) { return std::nullopt; }
    const auto rejected_batch = [](const ChatMessage& message) {
        return message.role == ChatRole::Assistant && !message.tool_calls.empty();
    };
    if (!rejected_batch(insert.front()) && !std::ranges::any_of(prior_feedback, rejected_batch)) {
        return std::nullopt;
    }
    auto input = without_cycle_reasoning();
    input.messages.insert(input.messages.end(), prior_feedback.begin(), prior_feedback.end());
    append_recovery_feedback(input.messages, insert);
    return input;
}

std::vector<ChatMessage>
GenerationRecoveryContext::recovery_insert(std::span<const ToolCall> calls, std::uint32_t attempt,
                                           GenerationRecoveryNotice reason) const {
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
    if (calls.size() != repeated_calls_.size() || calls.empty() ||
        !std::equal(calls.begin(), calls.end(), repeated_calls_.begin(), same_call)) {
        throw std::invalid_argument(
            "rejected tool feedback requires the known repeated call batch");
    }
    // The proof already matched represented argument values. Reuse its fixed ordered
    // batch rather than copying arbitrary generated JSON formatting into the suffix.
    candidate.tool_calls = repeated_calls_;
    for (std::size_t i = 0; i < candidate.tool_calls.size(); ++i) {
        candidate.tool_calls[i].id =
            "ninfer_rejected_" + std::to_string(attempt) + "_" + std::to_string(i);
    }
    inserted.push_back(std::move(candidate));
    const auto feedback = [&]() -> std::string {
        if (reason == GenerationRecoveryNotice::ToolLoopEscalation) {
            return "NInfer did not execute this proposed call. The conversation is stuck in a "
                   "tool loop with unchanged results. End this turn with a text answer using "
                   "the results already available. Do not call any tools.";
        }
        if (reason == GenerationRecoveryNotice::ToolLoopNudge) {
            return "NInfer did not execute this proposed call. The same calls returned identical "
                   "results " +
                   std::to_string(tool_repeat_count_) +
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
    const auto& proposed = inserted.back().tool_calls;
    for (const auto& call : proposed) {
        ChatMessage message;
        message.role         = ChatRole::Tool;
        message.tool_call_id = call.id;
        message.parts.push_back(MessagePart{.kind = MessagePartKind::Text, .text = feedback});
        inserted.push_back(std::move(message));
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
    if (has_repeated_tool_history()) {
        const auto notice = tool_repeat_count_ >= 3 ? GenerationRecoveryNotice::ToolLoopNudge
                                                    : GenerationRecoveryNotice::RepeatedReasoning;
        variants.push_back(recovery_insert(repeated_calls_, attempt, notice));
        variants.push_back(recovery_insert(repeated_calls_, attempt,
                                           GenerationRecoveryNotice::ToolLoopEscalation));
    }
    return variants;
}

} // namespace ninfer::runtime
