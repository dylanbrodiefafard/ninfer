// Included inside the Flash-Next real-artifact test's namespace after the mask helpers.
struct ConfidenceProbe {
    Tokens prompt;
    Tokens generated;
};

ninfer::RequestOptions confidence_filtered(std::uint32_t limit) {
    auto request               = greedy(limit);
    auto& sampling             = request.execution.sampling;
    sampling.temperature       = 2.0F;
    sampling.top_k             = 1;
    sampling.top_p             = 1.0F;
    sampling.min_p             = 0.0F;
    sampling.p_less            = false;
    sampling.presence_penalty  = 0.0F;
    sampling.frequency_penalty = 0.0F;
    sampling.seed              = 918;
    request.output.raw         = true;
    return request;
}

std::vector<ConfidenceProbe> dflash_confidence_outputs(const Inputs& inputs,
                                                       const std::filesystem::path& log_path) {
    constexpr std::uint32_t draft_k                     = 7;
    const auto prompt                                   = prompt_tokens(512, 8014);
    auto options                                        = engine_options(inputs, 1, 4096, 4096);
    options.speculative.backend                         = ninfer::SpeculativeBackend::DFlash;
    options.speculative.draft_tokens                    = draft_k;
    options.speculative.dflash_p_less_draft_temperature = 2.0F;
    auto filtered                                       = confidence_filtered(128);
    filtered.output.top_logprobs                        = 1;
    auto pless                                          = greedy(128);
    pless.execution.sampling.temperature                = 2.0F;
    pless.execution.sampling.seed                       = 918;
    pless.output.raw                                    = true;
    pless.output.top_logprobs                           = 1;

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
    options.speculation_log_path               = log_path;
    ninfer::Engine engine(options);
    if (!inputs.expert_helper_pci) {
        require_equal(run(engine, prompt, 64).generated_token_ids, ungated_greedy,
                      "greedy proposal law bypasses the gate at fixed K");
    }
    for (const auto& request : {filtered, pless}) {
        const auto result = engine.generate(engine.prepare_tokens(prompt, false), request);
        check_output(result, !request.execution.sampling.p_less);
        const auto& stats = result.speculative;
        require(stats.accepted_tokens <= stats.drafted_tokens &&
                    stats.rounds + stats.fallback_steps + stats.accepted_tokens + 1 ==
                        result.generated_token_ids.size(),
                "confidence regression: invalid prefix accounting");
    }
    auto capped                           = pless;
    capped.execution.sampling.temperature = 0.7F;
    capped.output.raw                     = false;
    capped.output.thinking_token_budget   = 6;
    const auto capped_result = engine.generate(engine.prepare(mask_chat(false, true)), capped);
    require(capped_result.reasoning_limit.used_tokens == 6 &&
                capped_result.reasoning_limit.forced_closes == 1,
            "confidence regression: p-less walk bypassed the singleton reasoning close");

    std::vector<ConfidenceProbe> probes;
    if (!inputs.expert_helper_pci) {
        // The last three requests in the trace seed the tier fixture. Use ordinary output
        // limits here; the fixture replays to a caller stop at an observed full-room cut.
        for (const auto seed : {18040U, 18041U, 18042U}) {
            auto source = prompt_tokens(512, seed);
            auto result = engine.generate(engine.prepare_tokens(source, false), filtered);
            check_output(result, true);
            probes.push_back({std::move(source), std::move(result.generated_token_ids)});
        }
    }
    return probes;
}

bool full_room_cut(const nlohmann::json& row) {
    const auto k       = row.at("k").get<std::int32_t>();
    const auto draft_k = row.at("draft_k").get<std::int32_t>();
    return row.at("c") == 1 && k > 0 && k < draft_k && row.at("draft_extent") == draft_k &&
           row.at("extent") == k;
}

void dflash_confidence_continuations(const Inputs& inputs, const std::filesystem::path& directory,
                                     std::span<const ConfidenceProbe> probes,
                                     std::span<const std::size_t> stops) {
    auto options                                        = engine_options(inputs, 2, 4096, 8192);
    options.speculative.backend                         = ninfer::SpeculativeBackend::DFlash;
    options.speculative.draft_tokens                    = 7;
    options.speculative.dflash_confidence_gate          = true;
    options.speculative.dflash_p_less_draft_temperature = 2.0F;
    options.kv_ram_capacity_bytes                       = std::size_t{512} << 20U;
    options.kv_disk_capacity_bytes                      = std::size_t{2048} << 20U;
    options.kv_disk_location                            = directory;
    options.kv_idle_timeout                             = 0;
    options.speculation_log_path                        = directory / "tiers.jsonl";
    ninfer::Engine engine(options);
    std::uint32_t seed = 18100;
    constexpr std::array tiers{ninfer::PrefixReuseSource::VramResident,
                               ninfer::PrefixReuseSource::HostRam,
                               ninfer::PrefixReuseSource::HostDisk};
    for (std::size_t i = 0; i < tiers.size(); ++i) {
        const auto tier                      = tiers.at(i);
        const auto& probe                    = probes[i];
        const auto stop                      = stops[i];
        auto request                         = confidence_filtered(128);
        request.execution.allow_prefix_reuse = true;
        request.stop.token_ids               = {probe.generated.at(stop)};
        request.stop.publish_stop_token      = true;
        const auto source = engine.generate(engine.prepare_tokens(probe.prompt, true), request);
        require(source.finish_reason == ninfer::FinishReason::StopToken,
                "narrowed continuation fixture did not stop at its full-room cut");
        require_equal(source.generated_token_ids,
                      Tokens(probe.generated.begin(),
                             probe.generated.begin() + static_cast<std::ptrdiff_t>(stop + 1)),
                      "replay through the narrowed source round");
        Tokens frontier = probe.prompt;
        frontier.insert(frontier.end(), source.generated_token_ids.begin(),
                        source.generated_token_ids.end() - 1);
        request                              = confidence_filtered(24);
        request.execution.allow_prefix_reuse = true;
        request.execution.cache_write        = false;
        const auto direct = engine.generate(engine.prepare_tokens(frontier, true), request);
        require(direct.reused_prompt_tokens == frontier.size() &&
                    direct.prefix_reuse_source == ninfer::PrefixReuseSource::VramResident &&
                    direct.generated_token_ids.size() == 24 &&
                    direct.speculative.drafted_tokens > 0,
                "disposable reference did not decode from the narrowed retained frontier");
        const auto pressure = tier == ninfer::PrefixReuseSource::HostDisk  ? 9
                              : tier == ninfer::PrefixReuseSource::HostRam ? 2
                                                                           : 0;
        for (int j = 0; j < pressure; ++j) {
            static_cast<void>(reusable(engine, prompt_tokens(600, seed++)));
        }
        request.execution.cache_write = true;
        const auto resumed = engine.generate(engine.prepare_tokens(frontier, true), request);
        require(resumed.reused_prompt_tokens == frontier.size() &&
                    resumed.prefix_reuse_source == tier,
                "did not resume the exact narrowed frontier from the requested tier");
        require_equal(resumed.generated_token_ids, direct.generated_token_ids,
                      "narrowed continuation versus retained same-seed decode");
    }
}

void check_narrowed_sources(const std::filesystem::path& log_path, std::size_t sources) {
    std::ifstream log(log_path);
    require(static_cast<bool>(log), "cannot read continuation confidence telemetry");
    std::size_t matched = 0;
    bool last_round_cut = false;
    for (std::string line; std::getline(log, line);) {
        const auto row = nlohmann::json::parse(line);
        if (row.at("type") == "drops") {
            require(row.at("count") == 0, "continuation confidence telemetry dropped records");
        } else if (row.at("type") == "round") {
            last_round_cut = full_room_cut(row) && row.at("full_walk") == true;
        } else if (row.at("type") == "request") {
            // Only stopped sources have the original 512-token prompt, not a decoded frontier.
            if (row.at("prompt_tokens") == 512) {
                require(last_round_cut, "source frontier did not end at a full-room narrowed walk");
                ++matched;
            }
            last_round_cut = false;
        }
    }
    require(matched == sources, "missing narrowed sources in continuation telemetry");
}

void dflash_confidence_cases(const Inputs& inputs) {
    const auto directory =
        std::filesystem::temp_directory_path() /
        ("ninfer-dflash-confidence-" + std::to_string(Clock::now().time_since_epoch().count()));
    require(std::filesystem::create_directory(directory),
            "cannot create confidence fixture directory");
    try {
        const auto log_path = directory / "rounds.jsonl";
        const auto probes   = dflash_confidence_outputs(inputs, log_path);
        std::array<bool, 2> narrowed{};
        std::vector<std::vector<std::size_t>> cuts;
        std::vector<std::size_t> request_cuts;
        std::size_t published = 0;
        std::ifstream log(log_path);
        require(static_cast<bool>(log), "cannot read confidence telemetry");
        for (std::string line; std::getline(log, line);) {
            const auto row = nlohmann::json::parse(line);
            if (row.at("type") == "drops") {
                require(row.at("count") == 0, "confidence telemetry dropped records");
            } else if (row.at("type") == "round") {
                published += row.at("published").get<std::size_t>();
                if (full_room_cut(row) && row.at("full_walk") == true) {
                    // The prefill produces token 0. `published` is the last decoded index.
                    request_cuts.push_back(published);
                }
            } else if (row.at("type") == "request") {
                const auto sampler = row.at("sampler").get<fn::LoggedSampler>();
                if (row.at("output_tokens") == 128 && !request_cuts.empty()) {
                    if (sampler == fn::LoggedSampler::Filtered) { narrowed[0] = true; }
                    if (sampler == fn::LoggedSampler::PLess) { narrowed[1] = true; }
                }
                cuts.push_back(std::exchange(request_cuts, {}));
                published = 0;
            }
        }
        require(narrowed[0] && narrowed[1], "filtered and p-less must both narrow with full room");
        if (!probes.empty()) {
            require(cuts.size() >= probes.size(), "missing tier probes in the confidence trace");
            const auto probe_cuts = std::span(cuts).last(probes.size());
            std::vector<std::size_t> stops;
            for (std::size_t i = 0; i < probes.size(); ++i) {
                const auto& generated = probes[i].generated;
                const auto stop       = std::ranges::find_if(probe_cuts[i], [&](std::size_t pos) {
                    const auto prefix = std::span(generated).first(pos);
                    return std::ranges::find(prefix, generated.at(pos)) == prefix.end();
                });
                require(stop != probe_cuts[i].end(), "tier probe has no unique full-room cut stop");
                stops.push_back(*stop);
            }
            dflash_confidence_continuations(inputs, directory, probes, stops);
            check_narrowed_sources(directory / "tiers.jsonl", probes.size());
        }
    } catch (...) {
        std::filesystem::remove_all(directory);
        throw;
    }
    std::filesystem::remove_all(directory);
    std::cout << "DFlash confidence: full-room cuts and conditioned target laws passed\n";
}

void dflash_confidence_widths(const Inputs& inputs) {
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(inputs.artifact);
    const fn::LoadedModel model(reader, device);
    fn::ProgramOptions options;
    options.ngram_table        = inputs.ngram_table;
    options.context_tokens     = 8192;
    options.lanes              = 1;
    options.kv_capacity_tokens = 8192;
    // The fixed-K7 companion sizes the verifier and the helper mailbox together.
    options.speculative.backend      = ninfer::SpeculativeBackend::DFlash;
    options.speculative.draft_tokens = fn::kDflashMaxK;
    options.expert_helper_pci        = inputs.expert_helper_pci;
    if (options.expert_helper_pci) { options.expert_cache_bytes = std::size_t{5} << 30U; }
    fn::Program program(model, options, device);
    constexpr auto widest         = static_cast<std::size_t>(fn::kDflashWidth);
    constexpr std::size_t stride  = fn::kVocabRows;
    constexpr std::uint32_t steps = 64;
    std::array<std::array<VerifyRouteErrors, widest + 1>, widest> errors;
    std::array<std::vector<std::uint16_t>, widest + 1> values;
    constexpr auto ceiling_width = widest;
    for (std::size_t width = 2; width <= ceiling_width; ++width) {
        values[width].resize(width * stride);
    }
    for (const std::uint32_t seed : {73U, 901U}) {
        const auto prompt = prompt_tokens(seed == 73U ? 1024U : 4097U, seed);
        const auto open   = [&] {
            const auto lane =
                program
                    .open_lane(static_cast<std::int64_t>(prompt.size()) + steps, fn::LaneSampling{})
                    .value();
            const auto step = program.prefill_step(lane, prompt);
            require(step.complete, "confidence-width fixture did not finish prefill");
            return std::pair{lane, step.next_token};
        };
        const auto [teacher, anchor] = open();
        const std::array teacher_lanes{teacher};
        Tokens path{anchor};
        for (std::uint32_t i = 1; i < steps; ++i) {
            const std::array input{path.back()};
            std::array<ninfer::TokenId, 1> next{};
            program.decode(teacher_lanes, input, next);
            path.push_back(next.front());
        }
        program.close_lane(teacher);
        const auto [lane, unused_anchor] = open();
        const std::array lanes{lane};
        const auto read_logits = [&](std::span<const ninfer::TokenId> chain,
                                     std::span<std::uint16_t> destination) {
            const auto width = static_cast<std::int32_t>(chain.size());
            const std::array valid{width};
            const auto logits =
                program.forward().verify(lanes, chain, width, valid, fn::RoundSchedule::Policy);
            CUDA_CHECK(cudaMemcpy(destination.data(), logits.data,
                                  chain.size() * stride * sizeof(std::uint16_t),
                                  cudaMemcpyDeviceToHost));
        };
        // Keep one canonical frontier for all widths, then advance with the widest chain.
        for (std::size_t offset = 0; offset < path.size(); offset += ceiling_width) {
            const auto input = std::span(path).subspan(offset, ceiling_width);
            for (std::size_t width = 2; width <= ceiling_width; ++width) {
                read_logits(input.first(width), values[width]);
                const auto commit = width == ceiling_width ? static_cast<std::int32_t>(width) : 0;
                program.forward().commit_verify(std::array{commit});
            }
            // Eager verify does not append draft context; the next positive commit needs
            // the widest chain's features in the drafter's ring, not the pending panel.
            program.flush_context(lanes);
            for (std::size_t lo = 2; lo < ceiling_width; ++lo) {
                for (std::size_t hi = lo + 1; hi <= ceiling_width; ++hi) {
                    for (std::size_t column = 0; column < lo; ++column) {
                        const auto a =
                            std::span(values[lo]).subspan(column * stride, fn::kTokenDomain);
                        const auto b =
                            std::span(values[hi]).subspan(column * stride, fn::kTokenDomain);
                        const auto forward = distribution_difference(a, b);
                        const auto reverse = distribution_difference(b, a);
                        errors[lo][hi].add({.top1_equal = forward.top1_equal,
                                            .kl         = std::max(forward.kl, reverse.kl)});
                    }
                }
            }
        }
        program.close_lane(lane);
    }
    for (std::size_t lo = 2; lo < ceiling_width; ++lo) {
        for (std::size_t hi = lo + 1; hi <= ceiling_width; ++hi) {
            const auto& error = errors[lo][hi];
            const auto p95    = error.quantile(0.95);
            const auto max    = error.quantile(1.0);
            std::cout << "shared-prefix widths=" << lo << ',' << hi
                      << " columns=" << error.kl.size() << " top1_mismatches=" << error.mismatches
                      << " symmetric_max_KL_p95=" << p95 << " max=" << max << '\n';
            require(error.mismatches * 20 <= error.kl.size() && p95 <= 0.08 && max <= 1.0,
                    "confidence shared-prefix logits exceed the cross-width error budget");
        }
    }
}
