// Included inside the Flash-Next real-artifact test's namespace after the mask helpers.
void dflash_confidence_cases(const Inputs& inputs) {
    constexpr std::uint32_t draft_k                     = 7;
    const auto prompt                                   = prompt_tokens(512, 8014);
    auto options                                        = engine_options(inputs, 1, 4096, 4096);
    options.speculative.backend                         = ninfer::SpeculativeBackend::DFlash;
    options.speculative.draft_tokens                    = draft_k;
    options.speculative.dflash_p_less_draft_temperature = 2.0F;
    auto filtered                                       = greedy(128);
    filtered.execution.sampling.temperature             = 2.0F;
    filtered.execution.sampling.top_k                   = 1;
    filtered.execution.sampling.seed                    = 918;
    filtered.output.raw                                 = true;
    filtered.output.top_logprobs                        = 1;
    auto pless                                          = filtered;
    pless.execution.sampling.p_less                     = true;
    pless.execution.sampling.top_k                      = 0;
    pless.execution.sampling.frequency_penalty          = 0.2F;

    const auto check_output = [](const ninfer::GenerationResult& result, bool singleton) {
        require(result.finish_reason == ninfer::FinishReason::OutputLimit &&
                    result.generated_token_ids.size() == 128 &&
                    result.content_logprobs.size() == result.generated_token_ids.size(),
                "confidence regression: missing outputs or logprobs");
        for (std::size_t i = 0; i < result.generated_token_ids.size(); ++i) {
            const auto& row = result.content_logprobs[i];
            require(row.token == result.generated_token_ids[i] && std::isfinite(row.logprob),
                    "confidence regression: misaligned or invalid target logprob");
            if (singleton) {
                // At top-k=1, the sampled target law is a Dirac at this actual history's top
                // token. Do not compare argmaxes across different BF16 compute geometries.
                require(row.top_count == 1 && row.token == row.top.front().token,
                        "conditioned top-k=1 draw was not the target argmax");
            }
        }
    };
    Tokens ungated_greedy;
    {
        ninfer::Engine engine(options);
        const auto generate = [&](const ninfer::RequestOptions& request) {
            return engine.generate(engine.prepare_tokens(prompt, false), request);
        };
        const auto first = generate(pless);
        check_output(first, false);
        require(first.speculative.rounds_per_draft[draft_k] > 0,
                "ungated regression did not exercise fixed K7");
        // Helper mirrors can follow earlier requests, so only primary repeats are byte-exact.
        if (!inputs.expert_helper_pci) {
            require_equal(generate(pless).generated_token_ids, first.generated_token_ids,
                          "ungated fixed-K seeded output");
            ungated_greedy = generate(greedy(64)).generated_token_ids;
        }
    }
    options.speculative.dflash_confidence_gate = true;
    ninfer::Engine engine(options);
    if (!inputs.expert_helper_pci) {
        require_equal(run(engine, prompt, 64).generated_token_ids, ungated_greedy,
                      "greedy proposal law bypasses the gate at fixed K");
    }
    for (const auto& request : {filtered, pless}) {
        const auto result = engine.generate(engine.prepare_tokens(prompt, false), request);
        check_output(result, !request.execution.sampling.p_less);
        const auto& stats = result.speculative;
        const auto narrow = std::span(stats.rounds_per_draft).subspan(1, draft_k - 1);
        require(std::accumulate(narrow.begin(), narrow.end(), std::uint64_t{0}) > 1 &&
                    stats.accepted_tokens <= stats.drafted_tokens &&
                    stats.rounds + stats.fallback_steps + stats.accepted_tokens + 1 ==
                        result.generated_token_ids.size(),
                "confidence regression: no real narrower replay, or invalid prefix accounting");
    }
    // Exercise the mask graph too. A singleton reasoning close has probability one under
    // p-less, even when the retained hypothesis crosses that boundary.
    auto capped                           = pless;
    capped.execution.sampling.temperature = 0.7F;
    capped.output.raw                     = false;
    capped.output.thinking_token_budget   = 6;
    const auto result = engine.generate(engine.prepare(mask_chat(false, true)), capped);
    require(result.reasoning_limit.used_tokens == 6 && result.reasoning_limit.forced_closes == 1,
            "confidence regression: p-less walk bypassed the singleton reasoning close");
    std::cout << "DFlash confidence: fixed-K identity, narrower filtered and p-less verification, "
                 "and target-law invariants passed\n";
}
