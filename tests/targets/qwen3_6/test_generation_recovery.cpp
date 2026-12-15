#include <ninfer/targets/qwen3_6/generation_recovery.h>
#include "runtime/contract/generation_recovery.h"
#include "runtime/contract/reasoning_recovery.h"
#include "runtime/engine/recovery_prefill.h"
#include <algorithm>
#include <cstddef>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

using namespace ninfer;
using ninfer::runtime::GenerationRecoveryContext;
using ninfer::runtime::RecoveryPrefillInput;
using ninfer::runtime::RecoveryPrefillRoute;
using ninfer::runtime::kRecoveryBudgetExhausted;
using ninfer::runtime::kRecoveryLaneExhausted;
using ninfer::runtime::kRecoveryPrologueExhausted;
using ninfer::runtime::recovery_output_budget_preserved;
using ninfer::runtime::recovery_splice_prefix;
using ninfer::targets::qwen3_6::recovery_suffix_tokens_ok;
using ninfer::runtime::route_recovery_prefill;

int main() {
    std::string reasoning;
    for (int i = 0; i < 80; ++i) { reasoning += "step" + std::to_string(i) + " "; }
    PromptInput input;
    input.options.enable_thinking = true;
    input.options.tool_jsons.push_back(R"({"type":"function","function":{"name":"read"}})");
    ChatMessage user;
    user.role = ChatRole::User;
    user.parts.push_back(MessagePart{.kind = MessagePartKind::Text, .text = "Preserve my task."});
    input.messages.push_back(user);
    for (int i = 0; i < 2; ++i) {
        ChatMessage assistant;
        assistant.role              = ChatRole::Assistant;
        assistant.reasoning_content = reasoning;
        assistant.tool_calls.push_back(
            ToolCall{.id             = "call" + std::to_string(i),
                     .name           = "read",
                     .arguments_json = i ? R"({"limit":100,"filePath":"a.cpp"})"
                                         : R"({"filePath":"a.cpp","limit":100})"});
        input.messages.push_back(assistant);
        ChatMessage result;
        result.role         = ChatRole::Tool;
        result.tool_call_id = assistant.tool_calls[0].id;
        result.parts.push_back(
            MessagePart{.kind = MessagePartKind::Text, .text = "unchanged file"});
        input.messages.push_back(result);
    }
    int failures = 0;
    auto check   = [&](bool condition, const char* label) {
        if (!condition) {
            ++failures;
            std::cerr << label << '\n';
        }
    };
    auto context = GenerationRecoveryContext::analyze(input);
    check(context && context->has_repeated_tool_history(),
          "confirmed unchanged repeated tool/reasoning was not detected");
    if (!context) { return 1; }
    using ninfer::runtime::ToolCycleAction;
    using ninfer::runtime::ToolCycleMask;
    const auto repeats = [](const auto& proof, std::span<const ToolCall> calls,
                            std::string_view text) {
        return proof->tool_cycle_action(calls, text, 0, {}).action != ToolCycleAction::Publish;
    };
    const auto calls = input.messages[3].tool_calls;
    check(repeats(context, calls, reasoning),
          "canonical argument ordering changed duplicate identity");
    // A completed duplicate remains evidence, but explicit caller termination
    // wins over retry/exhaustion. Model EOS alone must still permit recovery.
    const std::vector<TokenId> generated{12, 13, 99};
    StopPolicy caller_stop;
    caller_stop.strings.push_back(StopString{.text = "STOP"});
    using ninfer::runtime::generation_recovery_allowed_at_finish;
    check(!generation_recovery_allowed_at_finish(FinishReason::StopString, generated, caller_stop),
          "completed duplicate bypassed the caller's string stop");
    check(generation_recovery_allowed_at_finish(FinishReason::StopToken, generated, caller_stop),
          "natural model EOS disabled duplicate-call recovery");
    caller_stop.token_ids = {99};
    check(!generation_recovery_allowed_at_finish(FinishReason::StopToken, generated, caller_stop),
          "completed duplicate bypassed an explicitly requested token stop");
    caller_stop.token_ids = {12};
    check(generation_recovery_allowed_at_finish(FinishReason::StopToken, generated, caller_stop),
          "a nonterminal historical token was mistaken for the caller's stop");
    check(!generation_recovery_allowed_at_finish(FinishReason::Cancelled, generated, caller_stop),
          "cancellation permitted a recovery attempt");
    check(
        generation_recovery_allowed_at_finish(FinishReason::OutputLimit, generated, caller_stop) &&
            generation_recovery_allowed_at_finish(FinishReason::ContextCapacity, generated,
                                                  caller_stop),
        "a repeated passage at the budget boundary bypassed recovery exhaustion");
    check(!repeats(context, calls,
                   "The user requested a fresh verification after changing the file."),
          "a repeated call without repeated reasoning triggered recovery");
    auto different_range              = calls;
    different_range[0].arguments_json = R"({"filePath":"a.cpp","limit":100,"offset":101})";
    check(!repeats(context, different_range, reasoning), "reading a new range triggered recovery");
    auto changed                          = input;
    changed.messages.back().parts[0].text = "changed file";
    check(!GenerationRecoveryContext::analyze(changed)->has_repeated_tool_history(),
          "changed results were ignored");
    changed = input;
    changed.messages.insert(changed.messages.begin() + 3, user);
    check(!GenerationRecoveryContext::analyze(changed)->has_repeated_tool_history(),
          "intervening user instruction was ignored");
    changed                                = input;
    changed.messages[1].tool_calls[0].name = "edit";
    check(!GenerationRecoveryContext::analyze(changed)->has_repeated_tool_history(),
          "intervening different operation was ignored");
    changed                              = input;
    changed.messages.back().tool_call_id = "unrelated";
    check(!GenerationRecoveryContext::analyze(changed)->has_repeated_tool_history(),
          "unmatched result was treated as unchanged evidence");
    changed                               = input;
    changed.messages[1].reasoning_content = "Checking status.";
    check(!GenerationRecoveryContext::analyze(changed)->has_repeated_tool_history(),
          "a brief repeated poll triggered recovery");
    // The captured max-stack failure cycles through four distinct completed
    // reads. Prove both full cycles, not merely two occurrences of one call.
    auto cycle = input;
    cycle.messages.resize(1);
    for (int repeat = 0; repeat < 2; ++repeat) {
        for (int phase = 0; phase < 4; ++phase) {
            auto assistant = input.messages[1];
            assistant.reasoning_content =
                "Line" + std::to_string(repeat * 100 + phase) + ": " + reasoning;
            assistant.tool_calls[0].id = "cycle_" + std::to_string(repeat * 4 + phase);
            assistant.tool_calls[0].arguments_json =
                "{\"filePath\":\"registry.cpp\",\"offset\":" + std::to_string(phase * 100) + "}";
            auto result          = input.messages[2];
            result.tool_call_id  = assistant.tool_calls[0].id;
            result.parts[0].text = "unchanged range " + std::to_string(phase);
            cycle.messages.push_back(std::move(assistant));
            cycle.messages.push_back(std::move(result));
        }
    }
    const auto cycle_context = GenerationRecoveryContext::analyze(cycle);
    const auto next_calls    = cycle.messages[1].tool_calls;
    check(cycle_context->has_repeated_tool_history() &&
              repeats(cycle_context, next_calls, "Line7271: " + reasoning),
          "four-read unchanged cycle with different numbers escaped recovery");
    check(!repeats(cycle_context, next_calls,
                   cycle.messages[1].reasoning_content + " New evidence changes this decision."),
          "new substantive reasoning was ignored by the multi-round proof");
    auto mixed_calls = next_calls;
    mixed_calls.push_back(ToolCall{.id = "new", .name = "edit", .arguments_json = R"({"x":1})"});
    check(!repeats(cycle_context, mixed_calls, cycle.messages[1].reasoning_content),
          "a novel call in the proposed batch was discarded with a repeated read");
    check(
        !repeats(cycle_context, cycle.messages[3].tool_calls, cycle.messages[1].reasoning_content),
        "an out-of-phase call was mistaken for the next cycle round");
    auto changed_cycle                       = cycle;
    changed_cycle.messages[10].parts[0].text = "new external result";
    check(!GenerationRecoveryContext::analyze(changed_cycle)->has_repeated_tool_history(),
          "one changed result inside a four-round cycle was ignored");
    changed_cycle = cycle;
    changed_cycle.messages.insert(changed_cycle.messages.begin() + 9, user);
    check(!GenerationRecoveryContext::analyze(changed_cycle)->has_repeated_tool_history(),
          "a user instruction between cycles was crossed");
    const auto retry = context->tool_cycle_action(calls, reasoning, 1, {});
    check(retry.count == 2 && retry.period == 1 && retry.action == ToolCycleAction::Retry &&
              context->tool_cycle_action(calls, reasoning, 2, {}).action ==
                  ToolCycleAction::Escalate,
          "reasoning-backed proof did not escalate after both clean retries");
    for (const int period : {1, 2, 4}) {
        auto history = cycle;
        history.messages.resize(1);
        for (int repeat = 1; repeat <= 7; ++repeat) {
            for (int phase = 0; phase < period; ++phase) {
                auto assistant              = cycle.messages[1 + 2 * phase];
                auto result                 = cycle.messages[2 + 2 * phase];
                assistant.reasoning_content = repeat % 2 ? "Checking once more." : "";
                assistant.tool_calls.front().id += "_" + std::to_string(repeat);
                result.tool_call_id = assistant.tool_calls.front().id;
                history.messages.push_back(std::move(assistant));
                history.messages.push_back(std::move(result));
            }
            const auto proof     = GenerationRecoveryContext::analyze(history);
            const auto& proposal = history.messages[1].tool_calls;
            const auto count     = repeat < 3 ? 0U : static_cast<unsigned>(std::min(repeat, 6));
            const auto action    = repeat < 3   ? ToolCycleAction::Publish
                                   : repeat < 6 ? ToolCycleAction::Nudge
                                                : ToolCycleAction::Escalate;
            const auto selected  = proof->tool_cycle_action(proposal, "", 0, {});
            check(selected.action == action && selected.count == count &&
                      selected.period == (count == 0 ? 0U : static_cast<unsigned>(period)),
                  "reasoning-free proof chose the wrong action, period or count");
            if (repeat >= 3 && repeat <= 5) {
                const auto last_ordinary  = proof->tool_cycle_action(proposal, "", 1, {});
                const auto after_ordinary = proof->tool_cycle_action(proposal, "", 2, {});
                check(last_ordinary.action == ToolCycleAction::Nudge &&
                          after_ordinary.action == ToolCycleAction::Escalate &&
                          after_ordinary.period == static_cast<unsigned>(period) &&
                          after_ordinary.count == count,
                      "unrelated retries must reserve the last replacement for escalation");
            }
            if (repeat == 3) {
                const auto nudged = ToolCycleMask{1} << (period - 1);
                check(proof->tool_cycle_action(proposal, "", 2, nudged).action ==
                          ToolCycleAction::Affirm,
                      "an affirmed poll did not disarm the proof");
                auto broken = history;
                broken.messages.back().parts[0].text += " Changed.";
                check(!GenerationRecoveryContext::analyze(broken)->has_repeated_tool_history(),
                      "reasoning-free proof ignored changed results");
                broken = history;
                broken.messages.insert(
                    broken.messages.begin() + 1 + 2 * static_cast<std::ptrdiff_t>(period), user);
                check(!GenerationRecoveryContext::analyze(broken)->has_repeated_tool_history(),
                      "reasoning-free proof crossed a user turn");
                broken                         = history;
                broken.options.enable_thinking = false;
                check(GenerationRecoveryContext::analyze(broken)
                              ->tool_cycle_action(proposal, "", 0, {})
                              .count == 3,
                      "a non-thinking tool chat lost its reasoning-free proof");
            }
        }
    }
    const auto history_with_phases = [&](std::span<const int> phases, int cycles) {
        auto history = input;
        history.messages.resize(1);
        for (int repeat = 0; repeat < cycles; ++repeat) {
            for (const int phase : phases) {
                auto assistant      = input.messages[1];
                auto result         = input.messages[2];
                auto& call          = assistant.tool_calls.front();
                call.arguments_json = std::to_string(phase);
                call.id             = std::to_string(history.messages.size());
                result.tool_call_id = call.id;
                history.messages.push_back(std::move(assistant));
                history.messages.push_back(std::move(result));
            }
        }
        return history;
    };
    for (const int cycles : {2, 3}) {
        const auto long_cycle = history_with_phases(std::array{0, 1, 2, 3, 4}, cycles);
        check(!GenerationRecoveryContext::analyze(long_cycle)->has_repeated_tool_history(),
              "non-aliased period five established a tool proof");
    }
    const auto overlap        = history_with_phases(std::array{1, 0, 0, 0}, 6);
    const auto overlapping    = GenerationRecoveryContext::analyze(overlap);
    const auto short_proposal = overlap.messages[3].tool_calls;
    const auto short_proof    = overlapping->tool_cycle_action(short_proposal, "", 0, {});
    const auto long_proof =
        overlapping->tool_cycle_action(overlap.messages[1].tool_calls, "", 1, ToolCycleMask{1});
    check(short_proof.action == ToolCycleAction::Nudge && short_proof.period == 1 &&
              short_proof.count == 3 && long_proof.action == ToolCycleAction::Escalate &&
              long_proof.period == 4 && long_proof.count == 6,
          "a short, nudged suffix masked the overlapping escalation");
    auto matching_overlap = overlap;
    for (std::size_t round = 0; round < 24; round += 4) {
        matching_overlap.messages[1 + 2 * round].tool_calls.front().arguments_json = "0";
        matching_overlap.messages[2 + 2 * round].parts.front().text = "a different phase result";
    }
    const auto same_batch = GenerationRecoveryContext::analyze(matching_overlap);
    const auto stronger   = same_batch->tool_cycle_action(short_proposal, "", 1, ToolCycleMask{1});
    check(stronger.action == ToolCycleAction::Escalate && stronger.period == 4 &&
              stronger.count == 6,
          "an affirmed short proof hid a matching six-cycle escalation");
    const auto edited =
        overlapping->without_cycle_reasoning(ToolCycleMask{1} << (long_proof.period - 1));
    check(edited.messages[1].reasoning_content.empty(),
          "escalation edited only the shorter suffix");
    // Multiple calls in a round are matched by ID to results; result ordering
    // does not change the batch, but every call must have exactly one result.
    auto batch = input;
    batch.messages.resize(1);
    for (int repeat = 0; repeat < 2; ++repeat) {
        auto assistant             = input.messages[1];
        assistant.tool_calls[0].id = "a" + std::to_string(repeat);
        assistant.tool_calls.push_back(ToolCall{.id             = "b" + std::to_string(repeat),
                                                .name           = "read",
                                                .arguments_json = R"({"filePath":"b.cpp"})"});
        auto a          = input.messages[2];
        a.tool_call_id  = assistant.tool_calls[0].id;
        auto b          = a;
        b.tool_call_id  = assistant.tool_calls[1].id;
        b.parts[0].text = "unchanged second file";
        batch.messages.push_back(std::move(assistant));
        if (repeat == 0) {
            batch.messages.push_back(std::move(a));
            batch.messages.push_back(std::move(b));
        } else {
            batch.messages.push_back(std::move(b));
            batch.messages.push_back(std::move(a));
        }
    }
    auto batch_context = GenerationRecoveryContext::analyze(batch);
    check(repeats(batch_context, batch.messages[1].tool_calls, reasoning),
          "completed multi-call round or reordered associated results escaped recovery");
    auto counted_batch     = batch;
    const auto enumeration = [](int first) {
        std::string text;
        for (int i = 0; i < 360; ++i) {
            text += "Inspect line " + std::to_string(first + i) + " again. ";
        }
        return text;
    };
    counted_batch.messages[1].reasoning_content = "An initial inspection. " + enumeration(700);
    counted_batch.messages[4].reasoning_content = "Return to prior output. " + enumeration(1000);
    const auto counted                          = GenerationRecoveryContext::analyze(counted_batch);
    check(repeats(counted, counted_batch.messages[4].tool_calls,
                  "A third introduction. " + enumeration(1500)),
          "a near-total repeated passage with changing line numbers failed the batch proof");
    check(!repeats(counted, counted_batch.messages[4].tool_calls,
                   std::string(300, 'x') + " " + reasoning + reasoning),
          "otherwise new analysis satisfied the near-total batch proof");
    batch.messages.back().tool_call_id = "missing";
    check(!GenerationRecoveryContext::analyze(batch)->has_repeated_tool_history(),
          "an incomplete multi-call round established repetition");
    const auto& stored = context->input();
    check(stored.messages[0].parts[0].text == "Preserve my task." &&
              stored.messages[1].reasoning_content == reasoning &&
              stored.messages[2].parts[0].text == "unchanged file" &&
              stored.messages[4].parts[0].text == "unchanged file",
          "recovery insert rewrote stored user text, reasoning, or tool results");
    const auto notice        = context->recovery_insert({}, 1);
    const auto second_notice = context->recovery_insert({}, 2);
    check(notice.size() == 1 && notice[0].role == ChatRole::System &&
              notice[0].tool_calls.empty() && notice[0].tool_call_id.empty() &&
              notice[0].parts[0].text.find("attempt 1") != std::string::npos &&
              notice[0].parts[0].text.find("failed reasoning is omitted") != std::string::npos,
          "reasoning retry did not return one system notice for this attempt");
    check(second_notice.size() == 1 &&
              second_notice[0].parts[0].text.find("attempt 2") != std::string::npos &&
              second_notice[0].parts[0].text != notice[0].parts[0].text,
          "attempt 2 did not stack a distinct system notice");
    check(notice[0].role != ChatRole::User && stored.messages.size() > notice.size(),
          "history was a prefix of the reasoning insert");
    const auto replay_notice =
        context->recovery_insert({}, 1, ninfer::runtime::GenerationRecoveryNotice::ReasoningReplay);
    check(replay_notice.size() == 1 && replay_notice[0].tool_calls.empty() &&
              replay_notice[0].role == ChatRole::System &&
              replay_notice[0].parts[0].text.find(
                  "framing replay was confirmed earlier in this request") != std::string::npos &&
              replay_notice[0].parts[0].text.find("No tool was executed") != std::string::npos,
          "replay recovery fabricated tool observations or lost its actual cause");
    auto proposed              = batch.messages[1].tool_calls;
    proposed[0].id             = "old0";
    proposed[1].id             = "old1";
    proposed[0].arguments_json = R"({ "limit" : 100, "filePath" : "a.cpp" })";
    const auto rejected        = batch_context->recovery_insert(
        proposed, 2, ninfer::runtime::GenerationRecoveryNotice::RepeatedReasoning, 1);
    check(rejected[0].tool_calls[0].arguments_json ==
              batch_context->input().messages[1].tool_calls[0].arguments_json,
          "generated duplicate argument formatting changed the bounded feedback payload");
    check(rejected.size() == 3 && rejected[0].role == ChatRole::Assistant &&
              rejected[0].reasoning_content.empty() && rejected[0].parts.empty() &&
              rejected[0].tool_calls.size() == 2 &&
              rejected[0].tool_calls[0].id == "ninfer_rejected_2_0" &&
              rejected[0].tool_calls[1].id == "ninfer_rejected_2_1" &&
              rejected[1].role == ChatRole::Tool &&
              rejected[1].tool_call_id == "ninfer_rejected_2_0" &&
              rejected[2].role == ChatRole::Tool &&
              rejected[2].tool_call_id == "ninfer_rejected_2_1" &&
              rejected[1].parts[0].text.find("did not execute") != std::string::npos &&
              rejected[2].parts[0].text.find("did not execute") != std::string::npos,
          "two rejected calls did not become one empty assistant plus matching tool feedback");
    check(proposed[0].id == "old0" && proposed[1].id == "old1",
          "recovery insert rewrote the caller's tool-call ids");
    for (const auto& message : rejected) {
        check(message.role != ChatRole::User, "a recovery insert used the user role");
    }
    check(stored.messages.size() > rejected.size() && stored.messages[0].role != rejected[0].role,
          "history was a prefix of the rejected-call insert");
    auto throws_attempt = [&](std::uint32_t attempt) {
        try {
            (void)context->recovery_insert({}, attempt);
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    check(throws_attempt(0) && throws_attempt(4),
          "attempt outside the tool recovery bound was accepted");
    check(stored.messages[1].reasoning_content == reasoning &&
              stored.messages[0].parts[0].text == "Preserve my task." &&
              stored.messages[4].parts[0].text == "unchanged file",
          "a rejected insert cleared stored reasoning or tool-result text");
    PromptInput plain;
    plain.messages.push_back(user);
    plain.options.enable_thinking = true;
    const auto plain_context      = GenerationRecoveryContext::analyze(plain);
    check(plain_context && !plain_context->has_repeated_tool_history(),
          "tool-free reasoning cannot recover");
    plain.options.enable_thinking = false;
    check(!GenerationRecoveryContext::analyze(plain),
          "non-thinking request retained recovery input");
    plain.options.enable_thinking   = true;
    plain.messages[0].parts[0].kind = MessagePartKind::Media;
    check(!GenerationRecoveryContext::analyze(plain), "text-only repair admitted media");
    const std::vector<TokenId> prologue{4, 5, 6};
    const std::vector<TokenId> prefix{1, 2, 3, 4, 5, 6};
    const std::vector<TokenId> close{7, 8};
    const std::vector<TokenId> insert_ids{9, 9};
    check(recovery_suffix_tokens_ok(prefix, prologue, close, insert_ids, "prologue", "prologue",
                                    "close", "close", "insert", "insert"),
          "a prologue-terminated prefix with matching decodes was refused");
    std::vector<TokenId> spliced_ids = prefix;
    spliced_ids.insert(spliced_ids.end(), close.begin(), close.end());
    spliced_ids.insert(spliced_ids.end(), insert_ids.begin(), insert_ids.end());
    spliced_ids.insert(spliced_ids.end(), prologue.begin(), prologue.end());
    const std::vector<TokenId> expected_suffix{1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 4, 5, 6};
    check(spliced_ids == expected_suffix, "the suffix concat did not copy the prologue ids");
    const std::vector<TokenId> empty_ids;
    check(!recovery_suffix_tokens_ok(std::vector<TokenId>{1, 2, 3, 4, 5, 9}, prologue, close,
                                     insert_ids, "prologue", "prologue", "close", "close", "insert",
                                     "insert"),
          "a prefix that does not end in the prologue was accepted");
    check(!recovery_suffix_tokens_ok(prefix, prologue, empty_ids, insert_ids, "prologue",
                                     "prologue", "close", "close", "insert", "insert"),
          "an empty close was accepted");
    check(!recovery_suffix_tokens_ok(prefix, prologue, close, empty_ids, "prologue", "prologue",
                                     "close", "close", "insert", "insert"),
          "an empty insert was accepted");
    check(!recovery_suffix_tokens_ok(prefix, empty_ids, close, insert_ids, "prologue", "prologue",
                                     "close", "close", "insert", "insert"),
          "an empty prologue was accepted");
    check(!recovery_suffix_tokens_ok(prefix, prologue, close, insert_ids, "prologue", "prologuX",
                                     "close", "close", "insert", "insert"),
          "a prologue decode that differs by one byte was accepted");
    check(!recovery_suffix_tokens_ok(prefix, prologue, close, insert_ids, "prologue", "prologue",
                                     "close", "closX", "insert", "insert"),
          "a close decode that differs by one byte was accepted");
    check(!recovery_suffix_tokens_ok(prefix, prologue, close, insert_ids, "prologue", "prologue",
                                     "close", "close", "insert", "inserX"),
          "an insert decode that differs by one byte was accepted");

    const std::vector<TokenId> original_prompt{10, 11, 12};
    const std::vector<TokenId> stacked_prompt{10, 11, 12, 20, 21, 10, 11, 12};
    const auto same_ids = [](std::span<const TokenId> got, const std::vector<TokenId>& expected) {
        return got.size() == expected.size() &&
               std::equal(expected.begin(), expected.end(), got.begin());
    };
    check(same_ids(recovery_splice_prefix(stacked_prompt, original_prompt), stacked_prompt),
          "a held ledger was replaced by the original prompt");
    check(same_ids(recovery_splice_prefix({}, original_prompt), original_prompt),
          "a missing ledger was not replaced by the original prompt");

    RecoveryPrefillInput resident;
    resident.splice_accepted          = true;
    resident.allow_prefix_reuse       = true;
    resident.lane_retained            = true;
    resident.resident_reusable_tokens = 1000;
    resident.can_admit_lane           = true;
    resident.output_budget_preserved  = true;
    resident.pages_fit                = true;
    resident.ram_reusable_tokens      = 5000;
    resident.disk_reusable_tokens     = 9000;
    const auto route = [](RecoveryPrefillInput query) { return route_recovery_prefill(query); };
    auto refused     = resident;
    refused.splice_accepted     = false;
    const auto refused_decision = route(refused);
    check(refused_decision.route == RecoveryPrefillRoute::Exhaust &&
              refused_decision.detail == kRecoveryPrologueExhausted,
          "a refused splice did not exhaust as a missing thinking prologue");
    auto over_budget                    = resident;
    over_budget.output_budget_preserved = false;
    auto over_pages                     = resident;
    over_pages.pages_fit                = false;
    check(route(over_budget).route == RecoveryPrefillRoute::Exhaust &&
              route(over_budget).detail == kRecoveryBudgetExhausted &&
              route(over_pages).route == RecoveryPrefillRoute::Exhaust &&
              route(over_pages).detail == kRecoveryBudgetExhausted,
          "a lost output budget or page reservation did not exhaust");
    auto blocked           = resident;
    blocked.can_admit_lane = false;
    check(route(blocked).route == RecoveryPrefillRoute::Exhaust &&
              route(blocked).detail == kRecoveryLaneExhausted,
          "a lane that cannot be admitted did not exhaust");
    auto forced                 = resident;
    forced.force_cold_prefill   = true;
    auto disabled               = resident;
    disabled.allow_prefix_reuse = false;
    check(route(forced).route == RecoveryPrefillRoute::Cold &&
              route(disabled).route == RecoveryPrefillRoute::Cold,
          "forced or disabled prefix reuse did not stay cold");
    auto blocked_and_forced               = blocked;
    blocked_and_forced.force_cold_prefill = true;
    check(route(blocked_and_forced).route == RecoveryPrefillRoute::Cold,
          "forced cold prefill was exhausted by a lane that cannot be admitted");
    check(route(resident).route == RecoveryPrefillRoute::ResidentSuffix,
          "a retained resident prefix consulted the larger host tiers");
    auto host_disk                     = resident;
    host_disk.resident_reusable_tokens = 0;
    host_disk.ram_reusable_tokens      = 10;
    host_disk.disk_reusable_tokens     = 50;
    check(route(host_disk).route == RecoveryPrefillRoute::HostDisk,
          "a longer disk checkpoint did not win the resident miss");
    auto host_ram                 = host_disk;
    host_ram.ram_reusable_tokens  = 50;
    host_ram.disk_reusable_tokens = 50;
    check(route(host_ram).route == RecoveryPrefillRoute::HostRam,
          "an equal host checkpoint did not prefer RAM");
    auto neither                 = host_disk;
    neither.ram_reusable_tokens  = 0;
    neither.disk_reusable_tokens = 0;
    check(route(neither).route == RecoveryPrefillRoute::Cold,
          "a resident miss with no host checkpoint did not cold-prefill");
    auto stale                     = resident;
    stale.lane_retained            = false;
    stale.resident_reusable_tokens = 1000;
    stale.ram_reusable_tokens      = 10;
    stale.disk_reusable_tokens     = 50;
    check(route(stale).route == RecoveryPrefillRoute::HostDisk,
          "a stale resident count on an unretained lane hid the host checkpoint");

    check(recovery_output_budget_preserved(8, 8, 1) && !recovery_output_budget_preserved(8, 8, 2) &&
              !recovery_output_budget_preserved(9, 8, 1),
          "a spliced prompt at context capacity did not keep exactly one output token");
    check(recovery_output_budget_preserved(140, 200, 50) &&
              !recovery_output_budget_preserved(160, 200, 50),
          "the spliced length did not replace admitted-plus-generated accounting");
    std::cout << "generation recovery failures=" << failures << '\n';
    return failures ? 1 : 0;
}
