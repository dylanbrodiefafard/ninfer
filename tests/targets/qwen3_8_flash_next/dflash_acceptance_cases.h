// Included inside the real-artifact test's namespace after its Engine helpers.
//
// --dflash-acceptance: the Qwen4-35B-A3B drafter's acceptance on its own distribution, which
// guards the drafter feature tap (kDflashFeatureTap). A wrong tap leaves every output exact, since
// verification corrects each draft, so acceptance is its only symptom. Three chat-templated math
// prompts with thinking on, greedy, fixed K7, at most 1,024 outputs each, model stops included.
// On RTX 5090 with the RTN companion the pooled acceptance length 1 + accepted / rounds was 6.44
// with the layer-(L + 1) mixer read and 4.72 with the stream mean after layer L
// (docs/maintainer/qwen4-35b-a3b-artifact.md, Section 11); 5.5 separates them with margin on both
// sides. The threshold is this drafter's: Flash-Next does not register the mode.
void dflash_acceptance_cases(const Inputs& inputs) {
    constexpr std::array<std::string_view, 3> kPrompts{
        "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips "
        "in May. How many clips did Natalia sell altogether in April and May? Please reason step "
        "by step, and put your final answer within \\boxed{}.",
        "A store sells pencils at 3 for $0.75 and erasers at 2 for $0.90. Maya buys 18 pencils "
        "and 7 erasers, and pays with a $20 bill. How much change does she receive? Please reason "
        "step by step, and put your final answer within \\boxed{}.",
        "Find all real x such that x^4 - 5x^2 + 4 = 0, and compute the sum of their squares. "
        "Please reason step by step, and put your final answer within \\boxed{}.",
    };
    constexpr double kMinimumAcceptanceLength = 5.5;

    auto options                       = engine_options(inputs, 1, 4096, 8192);
    options.speculative.backend        = ninfer::SpeculativeBackend::DFlash;
    options.speculative.draft_tokens   = fn::kDflashMaxK;
    options.speculative.adaptive_draft = false;
    ninfer::Engine engine(options);
    std::uint64_t rounds   = 0;
    std::uint64_t accepted = 0;
    for (const std::string_view text : kPrompts) {
        ninfer::PromptInput input;
        input.messages.push_back(
            {.role  = ninfer::ChatRole::User,
             .parts = {{.kind = ninfer::MessagePartKind::Text, .text = std::string(text)}}});
        input.options.enable_thinking       = true;
        auto request                        = greedy(1024);
        request.stop.include_model_defaults = true;
        const auto result = engine.generate(engine.prepare(std::move(input)), request);
        const auto& stats = result.speculative;
        require(stats.enabled && stats.rounds > 0, "DFlash acceptance ran no speculative round");
        rounds += stats.rounds;
        accepted += stats.accepted_tokens;
        std::cout << "DFlash acceptance outputs=" << result.generated_token_ids.size()
                  << " rounds=" << stats.rounds << " accepted=" << stats.accepted_tokens << '\n';
    }
    const double length = 1.0 + static_cast<double>(accepted) / static_cast<double>(rounds);
    std::cout << "DFlash acceptance length " << length << '\n';
    require(length >= kMinimumAcceptanceLength,
            "DFlash acceptance length " + std::to_string(length) + " is below " +
                std::to_string(kMinimumAcceptanceLength) +
                ": the drafter is likely fed features it was not trained on");
}
