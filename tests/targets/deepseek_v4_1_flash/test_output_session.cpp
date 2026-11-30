// The DeepSeek-V4.1-Flash output session the Engine drives: reasoning and content publication,
// stop tokens and stop strings, model-stop and close eligibility, and the reasoning-token budget
// that forces the close. Binds the vocabulary of the artifact named by
// NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS and skips without it.

#include "vocabulary.h"

#include <ninfer/targets/deepseek_v4_1_flash/frontend.h>

#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ds = ninfer::targets::deepseek_v4_1_flash;
namespace fi = ds::frontend_internal;
using Tokens = std::vector<ninfer::TokenId>;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

struct Published {
    std::string reasoning;
    std::string content;
    ninfer::FinishReason finish = ninfer::FinishReason::None;
    std::uint32_t tokens        = 0;
};

// Previews and commits one token per round until a finish or the end of `tokens`.
Published run(ds::OutputSession& session, const Tokens& tokens) {
    Published out;
    for (const ninfer::TokenId token : tokens) {
        const ninfer::runtime::OutputDecision decision =
            session.preview(std::span(&token, 1), 1000, ninfer::FinishReason::OutputLimit);
        for (const ninfer::OutputDelta& delta : session.commit_preview()) {
            (delta.channel == ninfer::OutputChannel::Reasoning ? out.reasoning : out.content) +=
                delta.text;
        }
        out.tokens += decision.accepted_tokens;
        if (decision.finished()) {
            out.finish = decision.finish_reason;
            break;
        }
    }
    return out;
}

Tokens concat(std::initializer_list<Tokens> parts) {
    Tokens out;
    for (const Tokens& part : parts) { out.insert(out.end(), part.begin(), part.end()); }
    return out;
}

} // namespace

int main() {
    const auto tokenizer = load_deepseek_tokenizer();
    if (tokenizer == nullptr) { return kSkipExitCode; }
    const ninfer::artifact::Reader reader(std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS"));
    const auto bytes = reader.payload("frontend/bpe_vocabulary.json").data;
    const ds::Frontend frontend(
        std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()));

    const Tokens thinking_prompt{fi::kBosToken, fi::kUserToken, 100, fi::kAssistantToken,
                                 fi::kThinkOpenToken};
    const Tokens chat_prompt{fi::kBosToken, fi::kUserToken, 100, fi::kAssistantToken,
                             fi::kThinkCloseToken};
    const Tokens reasoning = tokenizer->encode_trusted("Compare a and b.");
    const Tokens content   = tokenizer->encode_trusted("Hello world, done.");
    const Tokens close{fi::kThinkCloseToken};
    const Tokens eos{fi::kEosToken};

    {
        auto session =
            frontend.make_output_session(frontend.prepare_tokens(thinking_prompt), {}, {});
        check(session.in_reasoning() && !session.model_stop_tokens_allowed() &&
                  !session.suppressed_reasoning_end_token(),
              "a thinking turn starts in reasoning with model stops ineligible");
        const Published out = run(session, concat({reasoning, close, content, eos}));
        check(out.reasoning == "Compare a and b." && out.content == "Hello world, done.",
              "reasoning and content publish on their channels: '" + out.reasoning + "' / '" +
                  out.content + "'");
        check(out.finish == ninfer::FinishReason::StopToken && session.terminal(),
              "EOS finishes the turn");
        check(session.reasoning_tokens() == reasoning.size(), "reasoning tokens exclude the close");
    }
    {
        ninfer::StopPolicy stop;
        stop.strings.push_back(ninfer::StopString{.text = "world"});
        auto session = frontend.make_output_session(frontend.prepare_tokens(chat_prompt), stop, {});
        check(session.model_stop_tokens_allowed() &&
                  session.suppressed_reasoning_end_token() == fi::kThinkCloseToken,
              "a chat turn suppresses the close and allows model stops");
        const Published out = run(session, concat({content, eos}));
        check(out.finish == ninfer::FinishReason::StopString && out.content == "Hello ",
              "a content stop string cuts the text: '" + out.content + "'");
    }
    {
        ninfer::OutputOptions output;
        output.thinking_token_budget = 2;
        auto session =
            frontend.make_output_session(frontend.prepare_tokens(thinking_prompt), {}, output);
        const Published before = run(session, Tokens(reasoning.begin(), reasoning.begin() + 2));
        check(before.finish == ninfer::FinishReason::None && session.has_token_masks() &&
                  session.reasoning_limit_forced_close_token() == fi::kThinkCloseToken,
              "the budget forces the close after two reasoning tokens");
        std::vector<std::uint32_t> words((ds::kFrontendTokenDomain + 31) / 32);
        session.fill_token_masks(words);
        std::uint32_t set = 0;
        for (const std::uint32_t word : words) { set += std::popcount(word); }
        const auto at = static_cast<std::size_t>(fi::kThinkCloseToken);
        check(set == 1 && (words[at / 32] >> (at % 32) & 1U) != 0,
              "the forced mask admits only the close");
        bool crossed = false;
        try {
            static_cast<void>(session.preview(std::span(&reasoning[2], 1), 1000,
                                              ninfer::FinishReason::OutputLimit));
        } catch (const std::logic_error&) { crossed = true; }
        check(crossed, "a reasoning token past the budget is rejected");
        static_cast<void>(run(session, close));
        const ninfer::ReasoningLimitStats stats = session.reasoning_limit_stats();
        check(stats.forced_closes == 1 && stats.used_tokens == 2 && stats.limit_reached &&
                  !session.has_token_masks() && !session.in_reasoning(),
              "the forced close ends reasoning and is counted");
    }
    if (failures == 0) { std::cout << "PASS\n"; }
    return failures == 0 ? 0 : 1;
}
