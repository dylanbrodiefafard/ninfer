// Included inside the test namespace by test_engine_real.cpp. The same target schedule is
// exercised through fixed and forced-adaptive selection; width-dependent arithmetic is allowed.

void dflash_program_cases(const Inputs& inputs) {
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(inputs.artifact);
    const fn::LoadedModel model(reader, device);
    require(model.view().dflash.has_value(), "DFlash cases require the companion artifact");

    {
        fn::ProgramOptions options;
        options.ngram_table              = inputs.ngram_table;
        options.lanes                    = 2;
        options.context_tokens           = 128;
        options.kv_capacity_tokens       = 256;
        options.speculative.backend      = ninfer::SpeculativeBackend::DFlash;
        options.speculative.draft_tokens = 0;
        fn::Program program(model, options, device);
        std::array prompts{prompt_tokens(1, 73), prompt_tokens(1, 901)};
        std::array<fn::Lane, 2> lanes{};
        std::array<std::int32_t, 2> anchors{};
        const auto bytes = program.state().continuation_bytes();
        std::array before{ninfer::PinnedHostBuffer(bytes), ninfer::PinnedHostBuffer(bytes)};
        std::array actual{ninfer::PinnedHostBuffer(bytes), ninfer::PinnedHostBuffer(bytes)};
        ninfer::PinnedHostBuffer expected(bytes);
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            lanes[row]         = program.open_lane(32, {}).value();
            const auto prefill = program.prefill_step(lanes[row], prompts[row]);
            require(prefill.complete, "root-pair prefill did not complete");
            anchors[row] = prefill.next_token;
            program.state().pack_continuation(lanes[row], before[row].data(), device.stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        const std::array<std::uint32_t, 2> limits{4, 4};
        for (std::int32_t step = 0; step < 2; ++step) {
            static_cast<void>(
                program.decode_round(lanes, anchors, limits, fn::RoundLogprobs::Skip));
            const std::array<std::int32_t, 2> reject{0, 0};
            program.resolve_round(reject);
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                program.state().pack_continuation(lanes[row], actual[row].data(), device.stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                require(std::memcmp(before[row].data(), actual[row].data(), bytes) == 0,
                        "two-row root rejection changed canonical state");
            }
            static_cast<void>(
                program.decode_round(lanes, anchors, limits, fn::RoundLogprobs::Skip));
            const std::array<std::int32_t, 2> accept{1, 1};
            program.resolve_round(accept);
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                program.state().pack_continuation(lanes[row], actual[row].data(), device.stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                program.reuse_lane(lanes[row], 32, prompts[row], {}, before[row].data());
                require(program.finish_prompt(lanes[row]).next_token == anchors[row],
                        "root-pair anchor changed");
            }
            std::array<std::int32_t, 2> next{};
            program.decode(lanes, anchors, next);
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                program.state().pack_continuation(lanes[row], expected.data(), device.stream);
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
                require(std::memcmp(actual[row].data(), expected.data(), bytes) == 0,
                        "two-row deferred root differs from ordinary same-batch width-one decode");
                std::memcpy(before[row].data(), expected.data(), bytes);
                prompts[row].push_back(anchors[row]);
            }
            anchors = next;
        }
        for (const auto lane : lanes) { program.close_lane(lane); }
    }

    {
        fn::ProgramOptions options;
        options.ngram_table        = inputs.ngram_table;
        options.lanes              = 3;
        options.context_tokens     = 128;
        options.kv_capacity_tokens = 384;
        // Configure K7 to distinguish the primary table from the captured ceiling.
        options.speculative.backend        = ninfer::SpeculativeBackend::DFlash;
        options.speculative.draft_tokens   = fn::kDflashMaxK;
        options.speculative.adaptive_draft = true;
#if NINFER_QWEN4_LEAF_EXPERT_HELPER
        options.expert_helper_pci = inputs.expert_helper_pci;
        if (options.expert_helper_pci) { options.expert_cache_bytes = std::size_t{5} << 30U; }
#endif
        fn::Program program(model, options, device);
        std::array<fn::Lane, 3> lanes{};
        std::array<std::int32_t, 3> anchors{};
        // The chain controller prices each length band [2^b, 2^(b+1)) separately, so its anchor
        // rounds need frontiers that stay in one band: 32 prompt tokens leave the 32 the anchors
        // can publish.
        constexpr std::uint32_t kPrompt = NINFER_QWEN4_LEAF_RESIDENT_EXPERTS ? 32 : 1;
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            // The whole 128-token context keeps eight rounds' room above the widest chain.
            lanes[row]        = program.open_lane(128, {}).value();
            const auto prompt = prompt_tokens(kPrompt, 73U + static_cast<std::uint32_t>(row));
            anchors[row]      = program.prefill_step(lanes[row], prompt).next_token;
        }
        // Limits above the widest chain leave every row's cap at the ceiling.
        const std::array<std::uint32_t, 3> limits{32, 32, 32};
        const auto settle = [&](std::span<const fn::Lane> members, std::span<std::int32_t> tips,
                                std::span<const std::uint32_t> member_limits) {
            const auto round =
                program.decode_round(members, tips, member_limits, fn::RoundLogprobs::Skip);
            std::array<std::int32_t, 3> counts{};
            for (std::size_t row = 0; row < members.size(); ++row) {
                counts[row] = round.counts[row];
                tips[row]   = round.tokens[row * static_cast<std::size_t>(round.width) +
                                           static_cast<std::size_t>(counts[row] - 1)];
            }
            program.resolve_round(std::span<const std::int32_t>(counts).first(members.size()));
            return round.width - 1;
        };
#if NINFER_QWEN4_LEAF_EXPERT_HELPER
        if (!options.expert_helper_pci) {
            constexpr std::array<std::uint32_t, 3> kClipped{1, 2, 1};
            constexpr std::array<std::uint32_t, 3> kRootOnly{1, 1, 1};
            require(settle(lanes, anchors, limits) == 2 && settle(lanes, anchors, kClipped) == 2 &&
                        settle(lanes, anchors, kRootOnly) == 0 &&
                        settle(lanes, anchors, limits) == 2,
                    "the primary table lost its C3 arm across clipping or root-only drain");
            require(settle(std::span(lanes).first(2), std::span(anchors).first(2),
                           std::span(limits).first(2)) == 3,
                    "the primary table did not select K3 when the compact batch shrank to C2");
        } else
#endif
        {
#if NINFER_QWEN4_LEAF_EXPERT_HELPER
            // Test the helper warm start at compact C2, where K7 is captured.
            const auto warm_lanes   = std::span(lanes).first(2);
            const auto warm_anchors = std::span(anchors).first(2);
            const auto warm_limits  = std::span(limits).first(2);
            const auto first        = settle(warm_lanes, warm_anchors, warm_limits);
            const auto second       = settle(warm_lanes, warm_anchors, warm_limits);
            require(first > 0 && second > 0 && first <= fn::kDflashMaxK &&
                        second <= fn::kDflashMaxK && (first != 1 || second != fn::kDflashMaxK),
                    "Flash-Next warm start ran the cold K1/K7 bracket or did not draft");
            const auto chosen = settle(lanes, anchors, limits);
            require(chosen >= 0 && chosen <= fn::kDflashMaxK, "the picker left the captured arms");
            // A row that drafts nothing ages its evidence, so K0 does not trap the picker.
            const auto aged = program.state().dflash_lane(lanes[0]).adaptive;
            require(std::any_of(std::begin(aged.hazard_exposure), std::end(aged.hazard_exposure),
                                [](float exposure) { return exposure > 0.0F; }),
                    "the drafting rounds left no content evidence to age");
            program.force_adaptive_arm(0);
            require(settle(lanes, anchors, limits) == 0, "the forced K0 round drafted");
            program.force_adaptive_arm(std::nullopt);
            const auto& relaxed = program.state().dflash_lane(lanes[0]).adaptive;
            for (std::size_t hop = 0; hop < ninfer::runtime::kAdaptiveMaxHops; ++hop) {
                require(relaxed.hazard_failures[hop] ==
                                aged.hazard_failures[hop] * ninfer::runtime::kAdaptiveDiscount &&
                            relaxed.hazard_exposure[hop] ==
                                aged.hazard_exposure[hop] * ninfer::runtime::kAdaptiveDiscount,
                        "a K0 round did not age the request's hazard evidence");
            }
#else
            // The cold chain controller anchors at the geometric arm M = 3 of the K7 ceiling,
            // then at K1, each for one base block of two rounds (adaptive_chain.h).
            for (const std::int32_t arm : {3, 3, 1, 1}) {
                require(settle(lanes, anchors, limits) == arm,
                        "a cold engine did not run its M and K1 anchor blocks");
            }
            const auto chosen = settle(lanes, anchors, limits);
            require(chosen >= 0 && chosen <= fn::kDflashMaxK, "the picker left the captured arms");
            // A row that drafts nothing ages its evidence without a trial, so K0 does not trap
            // the picker.
            const auto aged = program.state().dflash_lane(lanes[0]).adaptive;
            require(std::any_of(aged.common.begin(), aged.common.end(),
                                [](const auto& hop) { return hop.trials > 0.0F; }),
                    "the drafting rounds left no acceptance evidence to age");
            program.force_adaptive_arm(0);
            require(settle(lanes, anchors, limits) == 0, "the forced K0 round drafted");
            program.force_adaptive_arm(std::nullopt);
            auto expected = aged;
            ninfer::runtime::chain_observe(expected, 0, 0, std::nullopt);
            const auto& relaxed = program.state().dflash_lane(lanes[0]).adaptive;
            const auto same     = [](const auto& a, const auto& b) {
                return a.success == b.success && a.trials == b.trials;
            };
            require(std::equal(relaxed.common.begin(), relaxed.common.end(),
                               expected.common.begin(), same) &&
                        std::equal(relaxed.width.begin(), relaxed.width.end(),
                                   expected.width.begin(), same) &&
                        relaxed.last_arm == 0,
                    "a K0 round did not age the request's acceptance evidence");
#endif
            const auto lone = settle(std::span(lanes).first(1), std::span(anchors).first(1),
                                     std::span(limits).first(1));
            require(lone >= 0 && lone <= fn::kDflashMaxK, "the picker left the captured arms");
        }
        // A rejected round is not an acceptance observation: the request's continuation, which
        // carries its hazard evidence, is unchanged.
        ninfer::PinnedHostBuffer before(program.state().continuation_bytes());
        ninfer::PinnedHostBuffer after(before.size());
        program.state().pack_continuation(lanes[1], before.data(), device.stream);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        static_cast<void>(program.decode_round(lanes, anchors, limits, fn::RoundLogprobs::Skip));
        const std::array<std::int32_t, 3> reject{0, 0, 0};
        program.resolve_round(reject);
        program.state().pack_continuation(lanes[1], after.data(), device.stream);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        require(std::memcmp(before.data(), after.data(), before.size()) == 0,
                "a rejected adaptive round changed the request's continuation");
        for (const auto lane : lanes) { program.close_lane(lane); }
    }

    struct Case {
        std::int32_t lanes, k;
        float temperature;
        bool p_less;
    };

    // Forced arms equal fixed arms at every width; K7 greedy also crosses the 2048-slot cyclic
    // wrap with eight-column pending appends.
    for (const auto test :
         {Case{1, 1, 0.0F, false}, Case{1, 3, 0.0F, false}, Case{1, 3, 0.6F, true},
          Case{2, 2, 0.7F, false}, Case{1, 0, 0.6F, true}, Case{1, 7, 0.0F, false},
          Case{1, 7, 0.6F, true}, Case{2, 5, 0.7F, false}}) {
        const auto execute = [&](bool adaptive, bool force = true) {
            fn::ProgramOptions options;
            options.ngram_table         = inputs.ngram_table;
            options.lanes               = test.lanes;
            options.context_tokens      = 4096;
            options.kv_capacity_tokens  = std::int64_t{4096} * test.lanes;
            options.speculative.backend = ninfer::SpeculativeBackend::DFlash;
            // Both arms share the ceiling, so they size identical verify storage and graphs.
            options.speculative.draft_tokens   = static_cast<std::uint32_t>(test.k);
            options.speculative.adaptive_draft = adaptive;
            fn::Program program(model, options, device);
            if (adaptive && force) { program.force_adaptive_arm(test.k); }
            std::vector<fn::Lane> owners;
            std::vector<Tokens> output(static_cast<std::size_t>(test.lanes));
            for (std::int32_t row = 0; row < test.lanes; ++row) {
                fn::LaneSampling sampling;
                sampling.temperature       = test.temperature;
                sampling.p_less            = test.p_less;
                sampling.seed              = 100U + static_cast<std::uint64_t>(row);
                sampling.presence_penalty  = test.p_less ? 0.0F : 0.2F;
                sampling.frequency_penalty = test.p_less ? 0.0F : 0.1F;
                const auto lane            = program.open_lane(4096, sampling).value();
                owners.push_back(lane);
                const Tokens prompt =
                    prompt_tokens(test.k >= 3 && test.temperature == 0.0F ? 2047U : 512U,
                                  73U + static_cast<std::uint32_t>(row));
                auto remaining = std::span<const ninfer::TokenId>(prompt);
                while (!remaining.empty()) {
                    const auto step = program.prefill_step(lane, remaining);
                    remaining       = remaining.subspan(static_cast<std::size_t>(step.consumed));
                    if (step.complete) {
                        output[static_cast<std::size_t>(row)].push_back(step.next_token);
                    }
                }
            }
            bool rejected_once     = false;
            bool partial_once      = false;
            bool published_once    = false;
            bool rejected_pending  = false;
            bool rejected_fallback = false;
            ninfer::PinnedHostBuffer before(program.state().continuation_bytes());
            ninfer::PinnedHostBuffer after(program.state().continuation_bytes());
            for (;;) {
                std::vector<fn::Lane> lanes;
                std::vector<std::int32_t> anchors;
                std::vector<std::uint32_t> limits;
                std::vector<std::size_t> row_of;
                for (std::size_t row = 0; row < owners.size(); ++row) {
                    if (output[row].size() >= 64) { continue; }
                    lanes.push_back(owners[row]);
                    anchors.push_back(output[row].back());
                    limits.push_back(static_cast<std::uint32_t>(64 - output[row].size()));
                    row_of.push_back(row);
                }
                if (lanes.empty()) { break; }
                const bool fallback = program.state().has_dflash() && test.k != 0 && partial_once &&
                                      published_once && rejected_pending && !rejected_fallback;
                if (fallback) { std::fill(limits.begin(), limits.end(), 1U); }
                const bool reject =
                    program.state().has_dflash() &&
                    (!rejected_once || (published_once && !rejected_pending) || fallback);
                if (reject) {
                    program.state().pack_continuation(lanes[0], before.data(), device.stream);
                    CUDA_CHECK(cudaStreamSynchronize(device.stream));
                }
                const auto round =
                    program.decode_round(lanes, anchors, limits, fn::RoundLogprobs::Report);
                std::vector<std::int32_t> committed(round.counts.begin(), round.counts.end());
                if (reject) {
                    committed[0] = 0;
                    if (fallback) {
                        rejected_fallback = true;
                    } else if (rejected_once) {
                        rejected_pending = true;
                    }
                    rejected_once = true;
                } else if (!partial_once && round.width > 1 && committed[0] > 1) {
                    committed[0] = 1;
                    partial_once = true;
                }
                for (std::size_t row = 0; row < lanes.size(); ++row) {
                    const auto start = row * static_cast<std::size_t>(round.width);
                    for (std::int32_t column = 0; column < committed[row]; ++column) {
                        const auto slot = start + static_cast<std::size_t>(column);
                        require(std::isfinite(round.logprobs[slot]),
                                "nonfinite licensed token logprob");
                        output[row_of[row]].push_back(round.tokens[slot]);
                    }
                }
                program.resolve_round(committed);
                published_once = published_once || committed[0] != 0;
                if (reject) {
                    program.state().pack_continuation(lanes[0], after.data(), device.stream);
                    CUDA_CHECK(cudaStreamSynchronize(device.stream));
                    require(std::memcmp(before.data(), after.data(), before.size()) == 0,
                            "rejected graph verification changed complete canonical state");
                }
            }
            // A fixed or forced arm makes the rounds, and so the transactions they reach, a
            // function of the tokens. The free picker's arms follow measured round times, so its
            // run checks only the transactions it reaches.
            if (test.k != 0 && force) {
                require(partial_once && rejected_pending && rejected_fallback,
                        "DFlash case did not exercise partial, pending and root-only transactions");
            }
            program.flush_context(owners);
            // The legacy-stream reads below are not ordered after the commits' count undos.
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            for (std::size_t row = 0; row < owners.size(); ++row) {
                if (test.temperature > 0.0F) {
                    std::vector<std::int32_t> expected(fn::kVocabRows, 0), actual(fn::kVocabRows);
                    for (const auto token : output[row]) {
                        ++expected[static_cast<std::size_t>(token)];
                    }
                    CUDA_CHECK(cudaMemcpy(actual.data(), program.state().token_counts(owners[row]),
                                          actual.size() * sizeof(actual[0]),
                                          cudaMemcpyDeviceToHost));
                    require(actual == expected, "publication/rejection corrupted sampling counts");
                }
                const auto stats = program.speculative_stats(owners[row]);
                std::cout << "DFlash Program C=" << test.lanes << " K=" << test.k
                          << " adaptive_forced=" << adaptive << " T=" << test.temperature
                          << " p_less=" << test.p_less << " row=" << row
                          << " drafted=" << stats.drafted_tokens
                          << " accepted=" << stats.accepted_tokens
                          << " outputs=" << output[row].size() << '\n';
                program.close_lane(owners[row]);
            }
            return output;
        };
        const auto fixed  = execute(false);
        const auto forced = execute(true);
        require(fixed == forced, "picker-forced K differs from fixed K output");
        if (test.lanes == 1 && test.k == 3 && test.temperature == 0.0F) {
            static_cast<void>(execute(true, false));
        }
    }
}
