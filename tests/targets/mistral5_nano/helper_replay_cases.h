// The --helper-replay mode of test_engine_real.cpp and the replay it shares with --live-tiers:
// what an Engine with an expert helper reports, held to the RTX 5090 alone. Included there, inside
// its anonymous namespace.
//
// The criterion. A helper changes the order of the routed experts' sums, and which experts it
// computes follows earlier traffic, so its greedy output may part from a run without it at a near
// tie, after which the two have nothing in common. Therefore every request reports the log
// probability of each token it produced, and a Program without a helper evaluates the same history
// (Program::score): however a run went on, its own numbers must be those of the model. A wrong
// expert, a page or state that an event damaged, or a lane served with another one's state moves
// them away. The same calls through an Engine without a helper give the size of the ordinary
// difference between decode and teacher forcing, which the helper's may exceed only slightly.
//
// That cannot promise to find one wrong expert or one outdated table entry in a single round.
// placement_case therefore also compares the expert table on the RTX 5090, and the records it
// names, with the artifact byte for byte, at every kind of boundary.
//
// The server's KV pool leaves about 2,200 experts at home in host RAM alone. These pools are far
// smaller, so device memory is withheld from the runs to get such a tail; otherwise staging, copies
// on demand and tail copies would never happen. A tail of another size fails. Every state a case is
// named after has a check that it was reached.
//
// The model sometimes carries one rounding into another prediction, also in natural text: a single
// token can then be off by several nats without any fault, in the control as with the helper. So no
// single token is judged and the largest gaps are only printed. A lane served from a wrong or
// damaged state is off in most of its tokens, which the limits below find; one wrong expert is the
// business of placement_case and of the exact passes of test_forward_split_real.cpp.
//
// The limits were chosen before the first measurement and find gross errors. n is the number of
// tokens compared; its terms allow two tokens to be off by kFarGap, which matters only for the
// short comparisons. Once a run has both the helper and the control clearly inside the right
// column, that column replaces them; a helper outside it needs a reason first.
//
//                       before                                after the first run
//   mean                2 x control + 0.02 + 6 / n            1.25 x control + 0.005 + 6 / n
//   worst history       2 x control + 0.05 + 6 / 16           1.5 x control + 0.02 + 6 / 16
//   share beyond 0.5    2 x control + 1 point + 2 / n         1.5 x control + 0.2 points + 2 / n
//   share beyond 3      2 x control + 0.1 points + 2 / n      1.5 x control + 0.05 points + 2 / n

#pragma once

// A request's prompt and output with the log probability it reported for each output token.
struct History {
    std::string label;
    Tokens prompt;
    Tokens output;
    std::vector<float> logprobs;
};

// Differences between reported and replayed log probabilities.
struct ReplayErrors {
    struct Gap {
        double size = 0.0;
        std::string where;
    };

    static constexpr double kLargeGap = 0.5;
    static constexpr double kFarGap   = 3.0;
    // A shorter history has no mean of its own: one token could be all of it.
    static constexpr std::size_t kShortest = 16;
    static constexpr std::size_t kLargest  = 5;

    double mean          = 0.0; // over every output token
    double worst_history = 0.0; // the largest mean of one history of kShortest tokens or more
    std::string worst_label;
    double large_share = 0.0; // of the tokens, those beyond kLargeGap
    double far_share   = 0.0; // and those beyond kFarGap
    std::size_t far    = 0;   // the same as a number
    std::size_t tokens = 0;
    std::vector<Gap> largest; // the kLargest largest, descending
};

ninfer::RequestOptions observed(ninfer::RequestOptions request) {
    request.output.raw          = true;
    request.output.top_logprobs = 0;
    return request;
}

History history_of(std::string label, Tokens prompt, const ninfer::GenerationResult& result,
                   std::uint32_t outputs) {
    require(result.finish_reason == ninfer::FinishReason::OutputLimit &&
                result.generated_token_ids.size() == outputs &&
                result.content_logprobs.size() == outputs,
            label + ": the output or its log probabilities are incomplete");
    History history{.label    = std::move(label),
                    .prompt   = std::move(prompt),
                    .output   = result.generated_token_ids,
                    .logprobs = {}};
    for (std::size_t i = 0; i < outputs; ++i) {
        const ninfer::TokenLogprob& record = result.content_logprobs[i];
        require(record.token == history.output[i], history.label + ": log probability order");
        history.logprobs.push_back(record.logprob);
    }
    return history;
}

// Replays every history on the RTX 5090 alone. The caller has closed every Engine and Program.
std::vector<ReplayErrors> replay(const nano::LoadedModel& model, ninfer::DeviceContext& device,
                                 std::span<const std::vector<History>> runs) {
    std::size_t longest = 0;
    for (const auto& run : runs) {
        for (const History& history : run) {
            longest = std::max(longest, history.prompt.size() + history.output.size());
        }
    }
    nano::ProgramOptions options;
    // Every expert outside VRAM is pinned: with a smaller pool each prompt would read terabytes of
    // them from the artifact.
    options.context_tokens = static_cast<std::int32_t>(longest);
    // The head of the run's Engines without the drafter, whose scores these are held to.
    options.output_head = plain_output_head();
    nano::Program program(model, options, device);
    std::vector<ReplayErrors> out;
    for (const auto& run : runs) {
        ReplayErrors errors;
        std::size_t tokens = 0;
        std::size_t large  = 0;
        std::size_t far    = 0;
        for (const History& history : run) {
            std::vector<std::int32_t> ids(history.prompt.begin(), history.prompt.end());
            ids.insert(ids.end(), history.output.begin(), history.output.end());
            const std::vector<float> scores = program.score(ids);
            double sum                      = 0.0;
            for (std::size_t i = 0; i < history.output.size(); ++i) {
                // scores[p] belongs to token p + 1.
                const double gap =
                    std::abs(static_cast<double>(history.logprobs[i]) -
                             static_cast<double>(scores.at(history.prompt.size() + i - 1)));
                require(std::isfinite(gap), history.label + ": a log probability is not finite");
                sum += gap;
                if (gap > ReplayErrors::kLargeGap) { ++large; }
                if (gap > ReplayErrors::kFarGap) { ++far; }
                if (errors.largest.size() < ReplayErrors::kLargest ||
                    gap > errors.largest.back().size) {
                    if (errors.largest.size() == ReplayErrors::kLargest) {
                        errors.largest.pop_back();
                    }
                    const auto place =
                        std::ranges::find_if(errors.largest, [gap](const ReplayErrors::Gap& other) {
                            return other.size < gap;
                        });
                    errors.largest.insert(
                        place,
                        {.size = gap, .where = history.label + ", token " + std::to_string(i)});
                }
            }
            const double mean = sum / static_cast<double>(history.output.size());
            if (history.output.size() >= ReplayErrors::kShortest && mean >= errors.worst_history) {
                errors.worst_history = mean;
                errors.worst_label   = history.label;
            }
            errors.mean += sum;
            tokens += history.output.size();
        }
        errors.mean /= static_cast<double>(tokens);
        errors.large_share = static_cast<double>(large) / static_cast<double>(tokens);
        errors.far_share   = static_cast<double>(far) / static_cast<double>(tokens);
        errors.far         = far;
        errors.tokens      = tokens;
        out.push_back(errors);
    }
    return out;
}

// Prints both and returns what is wrong with them, or nothing. A control whose own difference is
// as large as another lane's text would make fails too, since the limits follow it.
[[nodiscard]] std::string compare_replay(const ReplayErrors& got, const ReplayErrors& control,
                                         const std::string& label) {
    std::cout << label << ": log probabilities against the replay\n";
    for (const auto& [name, errors] : {std::pair{"  helper", &got}, {"  control", &control}}) {
        std::cout << name << ": " << errors->tokens << " tokens, mean " << errors->mean
                  << ", worst history " << errors->worst_history << " (" << errors->worst_label
                  << "), beyond " << ReplayErrors::kLargeGap << ": " << 100.0 * errors->large_share
                  << "%, beyond " << ReplayErrors::kFarGap << ": " << errors->far
                  << " tokens; largest:";
        for (const ReplayErrors::Gap& gap : errors->largest) {
            std::cout << ' ' << gap.size << " (" << gap.where << ')';
        }
        std::cout << '\n';
    }
    std::cout.flush();
    if (control.mean > 0.5 || control.worst_history > 0.75) {
        return label + ": this run proves nothing: the control without a helper is itself off by " +
               std::to_string(control.mean) + " on average; ";
    }
    const double two_tokens = 2.0 / static_cast<double>(got.tokens);
    const double two_of_16  = 2.0 / static_cast<double>(ReplayErrors::kShortest);
    const bool right = got.mean <= 2.0 * control.mean + 0.02 + ReplayErrors::kFarGap * two_tokens &&
                       got.worst_history <=
                           2.0 * control.worst_history + 0.05 + ReplayErrors::kFarGap * two_of_16 &&
                       got.large_share <= 2.0 * control.large_share + 0.01 + two_tokens &&
                       got.far_share <= 2.0 * control.far_share + 0.001 + two_tokens;
    return right ? std::string{}
                 : label + ": the outputs are not those of the model without a helper; ";
}

// Fails unless about as many experts are at home in host RAM as on the server. The Engine reports
// them together with the copies of the helper's experts.
void require_server_tail(const ninfer::Engine& engine) {
    const ninfer::RoutedExpertStats experts = engine.runtime_stats().routed_experts.value();
    const auto copies       = static_cast<std::int64_t>(kExpertRamBytes / experts.record_bytes);
    const std::int64_t tail = static_cast<std::int64_t>(experts.host_slots) - copies;
    std::cout << "experts at home in host RAM: " << tail << '\n';
    require(tail >= 1500 && tail <= 4000,
            "the tail is not like the server's: adjust the withheld device memory");
}

// The calls of one Engine, with or without a helper.
std::vector<History> helper_calls(const ninfer::EngineOptions& options) {
    constexpr std::uint32_t kOutputs = 48;
    const bool helper                = options.expert_helper_pci.has_value();
    const auto withheld              = withhold_device_memory(options, kSmallPoolUnusedBytes);
    ninfer::Engine engine(options);
    if (helper) { require_server_tail(engine); }
    std::vector<History> histories;
    std::uint64_t drafted  = 0;
    std::uint64_t accepted = 0;
    const auto experts     = [&] { return engine.runtime_stats().routed_experts.value(); };
    const auto generate    = [&](const std::string& label, const Tokens& prompt,
                                 ninfer::RequestOptions request) {
        const std::uint32_t outputs = request.execution.requested_output_tokens;
        const bool reuse            = request.execution.allow_prefix_reuse;
        auto result = engine.generate(engine.prepare_tokens(prompt, reuse), observed(request));
        histories.push_back(history_of(label, prompt, result, outputs));
        drafted += result.speculative.drafted_tokens;
        accepted += result.speculative.accepted_tokens;
        return result;
    };
    const auto chat_tokens = [&](const std::string& text) {
        ninfer::PromptInput chat;
        chat.messages.push_back(
            {.role = ninfer::ChatRole::User, .parts = {ninfer::MessagePart{.text = text}}});
        const auto prepared = engine.prepare(chat);
        const auto ids      = prepared.token_ids();
        return Tokens(ids.begin(), ids.end());
    };
    const Tokens prose = chat_tokens("Explain why the sky is blue, step by step.");
    generate("text", prose, greedy(kOutputs));

    // 13 chats, then 16: all rows of a batch differ in length and content, and their outputs are
    // long enough that all of them decode together.
    constexpr std::uint32_t kBatchOutputs = 384;
    for (const std::uint32_t chats : {13U, 16U}) {
        std::vector<Tokens> prompts;
        std::vector<ninfer::GenerationHandle> handles;
        for (std::uint32_t i = 0; i < chats; ++i) {
            prompts.push_back(i % 2 == 0 ? chat_tokens("Write a short story about the number " +
                                                       std::to_string(100 * chats + i) + ".")
                                         : text_prompt(200 + 37 * i, 100 * chats + i));
            handles.push_back(engine.submit(engine.prepare_tokens(prompts.back(), false),
                                            observed(greedy(kBatchOutputs))));
        }
        const auto deadline = Clock::now() + std::chrono::seconds(120);
        while (engine.runtime_stats().decode_ready_requests != chats) {
            require(Clock::now() < deadline,
                    std::to_string(chats) + " chats never decoded together");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        for (std::uint32_t i = 0; i < chats; ++i) {
            histories.push_back(
                history_of(std::to_string(chats) + " chats, row " + std::to_string(i), prompts[i],
                           handles[i].wait(), kBatchOutputs));
        }
        const std::uint32_t widest = engine.runtime_stats().widest_decode_round_tokens;
        require(widest <= static_cast<std::uint32_t>(nano::kMaxRoundColumns),
                "a round had " + std::to_string(widest) + " columns");
    }

    // Staging: a prompt of several wide steps, interrupted between them by a short one, which
    // uses the slots the long one holds.
    const Tokens long_prompt  = text_prompt(14000, 31);
    const Tokens short_prompt = text_prompt(64, 32);
    const auto wait_for_step  = [&](std::uint64_t computed) {
        return [&engine, computed] {
            return engine.runtime_stats().computed_prefill_tokens > computed;
        };
    };
    const auto before_staging = experts();
    {
        const auto started = wait_for_step(engine.runtime_stats().computed_prefill_tokens);
        auto handle =
            engine.submit(engine.prepare_tokens(long_prompt, false), observed(greedy(kOutputs)));
        while (!started()) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
        const auto interrupting = generate("interrupting prompt", short_prompt, greedy(kOutputs));
        const auto interrupted  = handle.wait();
        histories.push_back(history_of("interrupted prompt", long_prompt, interrupted, kOutputs));
        require(interrupting.timings.first_token_seconds < interrupted.timings.first_token_seconds,
                "the short prompt did not interrupt the long one");
    }

    // Cancellation in a prefill that holds staging slots, and in decode. The requests that follow
    // show whether a slot, page or helper round was left behind. The cancelled prompt has random
    // ids: no output of it is compared, and it uses the tail more than text does.
    {
        const ninfer::CancellationView in_prefill(
            wait_for_step(engine.runtime_stats().computed_prefill_tokens));
        const auto cancelled = engine.generate(
            engine.prepare_tokens(prompt_tokens(14000, 41), false), greedy(4), nullptr, in_prefill);
        require(cancelled.finish_reason == ninfer::FinishReason::Cancelled &&
                    cancelled.generated_token_ids.empty(),
                "the prefill was not cancelled");
        const auto after = experts();
        require(!helper || (after.prefill.promotions > before_staging.prefill.promotions &&
                            after.prefill.mapped_reads > before_staging.prefill.mapped_reads),
                "the long prompts staged or read no expert from host RAM");
        const auto decoded = engine.runtime_stats().committed_decode_tokens;
        const ninfer::CancellationView in_decode(
            [&] { return engine.runtime_stats().committed_decode_tokens >= decoded + 4; });
        require(
            engine.generate(engine.prepare_tokens(prose, false), greedy(256), nullptr, in_decode)
                    .finish_reason == ninfer::FinishReason::Cancelled,
            "the decode was not cancelled");
        generate("text after cancellations", prose, greedy(kOutputs));
        generate("long prompt after cancellations", text_prompt(9000, 42), greedy(kOutputs));
    }

    // Forks: a disposable branch leaves its source unchanged.
    {
        const Tokens source = text_prompt(1024, 901);
        generate("fork source", source, reuse_options(1));
        Tokens branch     = source;
        const auto suffix = text_tokens(65, 902);
        branch.insert(branch.end(), suffix.begin(), suffix.end());
        const auto resident = [&](const ninfer::GenerationResult& result) {
            return result.reused_prompt_tokens == source.size() &&
                   result.prefix_reuse_source == ninfer::PrefixReuseSource::VramResident;
        };
        require(resident(generate("fork", branch, reuse_options(kOutputs, false))),
                "the disposable request did not fork from the RTX 5090");
        require(resident(generate("fork source again", source, reuse_options(kOutputs))),
                "the fork consumed its source");
    }

    // A full pool: sixteen retained chats take every extent back from the expert cache.
    std::vector<Tokens> tenants;
    for (std::uint32_t i = 0; i < 16; ++i) {
        tenants.push_back(text_prompt(kTenantTokens, 5000 + i));
        const auto result =
            generate("full pool, chat " + std::to_string(i), tenants.back(), reuse_options(16));
        tenants.back().insert(tenants.back().end(), result.generated_token_ids.begin(),
                              result.generated_token_ids.end());
    }
    {
        const auto deadline = Clock::now() + std::chrono::seconds(5);
        while (engine.runtime_stats().routed_experts.value().copy_slots != 0 &&
               Clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        require(engine.runtime_stats().routed_experts.value().copy_slots == 0,
                "sixteen chats did not fill the KV pool");
    }

    // One more moves the oldest to RAM; its next turn returns from there.
    generate("chat beyond the pool", text_prompt(kTenantTokens, 6000), reuse_options(16));
    Tokens turn       = tenants.front();
    const auto suffix = text_tokens(65, 6001);
    turn.insert(turn.end(), suffix.begin(), suffix.end());
    const auto returned = generate("chat back from RAM", turn, reuse_options(kOutputs));
    require(returned.prefix_reuse_source == ninfer::PrefixReuseSource::HostRam &&
                returned.reused_prompt_tokens == tenants.front().size() - 1,
            "the oldest chat did not return from RAM");

    require(engine.runtime_stats().kv_ram_restores > 0, "nothing was restored from RAM");

    // Four requests without reuse take 924 pages from the tenants and leave them free at their end.
    // That is more than the two extents give_back needs, so the cache gets one back and refills it.
    // Their outputs are long enough that all four hold their pages at once.
    {
        constexpr std::uint32_t kThrowawayOutputs = 768;
        std::vector<Tokens> prompts;
        std::vector<ninfer::GenerationHandle> handles;
        for (std::uint32_t i = 0; i < 4; ++i) {
            prompts.push_back(text_prompt(14000, 6100 + i));
            handles.push_back(engine.submit(engine.prepare_tokens(prompts.back(), false),
                                            observed(greedy(kThrowawayOutputs))));
        }
        const auto together = Clock::now() + std::chrono::seconds(120);
        while (engine.runtime_stats().decode_ready_requests != handles.size()) {
            require(Clock::now() < together, "the four long prompts never held pages together");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        for (std::uint32_t i = 0; i < 4; ++i) {
            histories.push_back(history_of("throwaway prompt " + std::to_string(i), prompts[i],
                                           handles[i].wait(), kThrowawayOutputs));
        }
        // The free pages include those the cache holds. With two extents' worth of them and one
        // extent wholly free, give_back has returned that one.
        const auto extent_back = [&] {
            return engine.runtime_stats().gpu_kv_main_free_pages >= 816 && experts().copy_slots > 0;
        };
        const auto deadline = Clock::now() + std::chrono::seconds(10);
        while (!extent_back()) {
            require(Clock::now() < deadline, "the cache got no extent back from the full pool");
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    const auto before_text = experts();
    generate("text after the full pool", prose, greedy(4 * kOutputs));
    const auto after = experts();
    std::cout << "decode reads: " << after.decode.vram_hits << " home, " << after.decode.copy_hits
              << " cached, " << after.decode.promotions << " copied, " << after.decode.mapped_reads
              << " mapped; prefill: " << after.prefill.promotions << " staged, "
              << after.prefill.mapped_reads << " mapped; " << drafted << " drafted, " << accepted
              << " accepted\n";
    require(!helper || (after.decode.copy_hits > before_text.decode.copy_hits &&
                        after.decode.promotions > 0),
            "decode used no cached expert after the full pool, or never copied one from host RAM");
    require(!g_mtp || (drafted > 0 && accepted > 0), "the drafter drafted or won nothing");
    return histories;
}

// Compares what the kernels would read with the artifact, at a boundary between rounds or prefill
// steps: the expert table in the RTX 5090's memory, entry by entry, and the bytes at the addresses
// it names.
class TableCheck {
public:
    enum class Scope : std::uint8_t { Cached, Every };

    TableCheck(nano::Program& program, const nano::LoadedModel& model, cudaStream_t stream)
        : program_(program), reader_(model.expert_records()), stream_(stream) {}

    void run(const std::string& where, Scope scope) {
        using ninfer::targets::mistral5::ExpertHome;
        nano::ExpertCacheResidency& cache = *program_.expert_cache();
        const auto& home                  = program_.expert_placement()->home;
        // As the Program does before its next round.
        cache.publish(stream_);
        std::size_t compared = 0;
        std::size_t cached   = 0;
        std::vector<std::int64_t> column(kExperts);
        std::vector<std::byte> got(RecordReader::kRecordBytes);
        std::vector<std::byte> want(RecordReader::kRecordBytes);
        for (std::size_t layer = 0; layer < kRoutedLayers; ++layer) {
            const ninfer::Tensor table = cache.round_table(static_cast<std::int32_t>(layer));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            CUDA_CHECK(
                cudaMemcpy(column.data(), table.data, table.bytes(), cudaMemcpyDeviceToHost));
            for (std::size_t expert = 0; expert < kExperts; ++expert) {
                const std::size_t record = layer * kExperts + expert;
                const bool trunk = layer < static_cast<std::size_t>(nano::Geometry::moe_blocks);
                const bool in_cache =
                    trunk && cache.policy().slot_of(static_cast<std::int32_t>(record)) >= 0;
                const std::string name     = where + ": expert " + std::to_string(expert) +
                                             " of MoE layer " + std::to_string(layer);
                const std::int64_t address = column[expert];
                if (!trunk && !g_mtp) { continue; }
                if (home[record] == ExpertHome::Helper0) {
                    const std::uint32_t word = cache.helper_mask(
                        ExpertHome::Helper0)[layer * nano::ExpertCacheResidency::kMaskWords +
                                             expert / 32];
                    const bool on_helper = ((word >> (expert % 32)) & 1U) != 0;
                    require(on_helper == !in_cache && (address == 0) == on_helper,
                            name + " is computed on neither card or on both");
                } else {
                    require(address != 0, name + " has no address");
                }
                if (address == 0 || (scope == Scope::Cached && !in_cache)) { continue; }
                // A slot of the RTX 5090 or mapped host memory.
                CUDA_CHECK(cudaMemcpy(got.data(), reinterpret_cast<const void*>(address),
                                      got.size(), cudaMemcpyDefault));
                reader_.read(layer, expert, want.data());
                require(got == want, name + " is not the artifact's record");
                ++compared;
                cached += in_cache ? 1 : 0;
            }
        }
        std::cout << "table " << where << ": " << compared << " records equal the artifact's, "
                  << cached << " of them cached\n";
        require(cached > 0, where + ": no expert was cached");
    }

private:
    using RecordReader                  = ninfer::test::mistral5_nano::RecordReader;
    static constexpr auto kExperts      = static_cast<std::size_t>(nano::Geometry::moe.experts);
    static constexpr auto kRoutedLayers = static_cast<std::size_t>(nano::Geometry::routed_layers);

    nano::Program& program_;
    RecordReader reader_;
    cudaStream_t stream_;
};

// A Program with a helper through every change of its expert memory: start, idle copies, staging,
// rounds, a full pool and its return. Homes and the counts file are checked too.
void placement_case(const nano::LoadedModel& model, ninfer::DeviceContext& device) {
    using ninfer::targets::mistral5::ExpertHome;
    const auto counts =
        std::filesystem::temp_directory_path() /
        ("ninfer-nano-counts-" + std::to_string(Clock::now().time_since_epoch().count()));
    {
        nano::ProgramOptions options;
        options.context_tokens     = static_cast<std::int32_t>(kSmallPoolTokens / 2);
        options.lanes              = 3;
        options.kv_capacity_tokens = kSmallPoolTokens;
        // A tail of about 500, less than the server's: with that one the cache holds tail experts
        // only, and no copy of a helper's expert would ever be used.
        options.kv_capacity_headroom_bytes = (std::size_t{7} << 30) + (std::size_t{950} << 20);
        options.prefill_chunk_tokens       = nano::Forward::kMaxChunkTokens;
        options.draft_tokens               = g_mtp ? nano::kMaxDrafts : 0;
        options.expert_host_bytes          = kExpertRamBytes;
        options.expert_helper_pci          = {g_helper_pci.value()};
        options.expert_counts_path         = counts;
        nano::Program program(model, options, device);
        const auto* const placement = program.expert_placement();
        require(placement != nullptr &&
                    placement->home.size() == static_cast<std::size_t>(nano::kRoutedRecords),
                "the Program has no complete placement");
        const std::span trunk(placement->home.data(),
                              static_cast<std::size_t>(nano::kTrunkRecords));
        const std::span draft_head = std::span(placement->home).subspan(trunk.size());
        const auto on_helper       = std::ranges::count(trunk, ExpertHome::Helper0);
        const auto in_host         = std::ranges::count(trunk, ExpertHome::Host);
        std::cout << "homes of the trunk's experts: "
                  << std::ranges::count(trunk, ExpertHome::Primary) << " RTX 5090, " << on_helper
                  << " helper, " << in_host << " host RAM\n";
        require(in_host >= 200 && in_host <= 1000,
                "the tail does not let both kinds of copies compete: adjust the unused memory");
        require(on_helper > 0 && std::ranges::count(placement->home, ExpertHome::Helper1) == 0 &&
                    std::ranges::count(draft_head, ExpertHome::Helper0) == 0,
                "a home names the wrong helper");
        require(!g_mtp || std::ranges::count(draft_head, ExpertHome::Primary) ==
                              static_cast<std::ptrdiff_t>(draft_head.size()),
                "the MTP head is not at home on the RTX 5090");
        require(program.memory().helper_expert_bytes ==
                    static_cast<std::size_t>(on_helper) * nano::ExpertResidency::kRecordBytes,
                "the reported bank is not the placement's");

        const nano::ExpertCacheResidency& cache = *program.expert_cache();
        TableCheck table(program, model, device.stream);
        // The idle Engine's polls: soon while copies are in flight, then only the next bank check.
        const auto idle = [&] {
            const auto deadline = Clock::now() + std::chrono::seconds(60);
            while (program.service_expert_refill(true).value() < std::chrono::seconds(1)) {
                require(Clock::now() < deadline, "the idle background copies never end");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        };
        const auto open = [&](std::int64_t tokens) {
            const auto lane = program.open_lane(tokens, nano::LaneSampling{});
            require(lane.has_value(), "no lane");
            return *lane;
        };
        const auto decode = [&](nano::Lane lane, std::int32_t anchor, int rounds) {
            for (int round = 0; round < rounds; ++round) {
                // As the Engine does between rounds: background copies may run beside them.
                static_cast<void>(program.service_expert_refill(true));
                const std::array lanes{lane};
                const std::array anchors{anchor};
                const std::array<std::uint32_t, 1> limits{4};
                const auto rows =
                    program.decode_round(lanes, anchors, limits, nano::RoundLogprobs::Skip);
                anchor = rows.tokens[static_cast<std::size_t>(rows.counts[0]) - 1];
                program.resolve_round(rows.counts);
            }
        };
        idle();
        table.run("after the start", TableCheck::Scope::Every);

        // A prompt of two steps, the first with four sub-chunks; staging is held between them.
        // Random ids, as no output is compared: the documentation routes too much like the compiled
        // counts, by which the tail holds the experts that are never used.
        const Tokens long_ids = prompt_tokens(20000, 78);
        const std::vector<std::int32_t> prompt(long_ids.begin(), long_ids.end());
        const nano::Lane first_lane = open(30000);
        const auto step             = program.prefill_step(first_lane, prompt);
        require(!step.complete, "the long prompt took one step");
        table.run("during a prefill", TableCheck::Scope::Cached);
        const std::int32_t anchor =
            program
                .prefill_step(first_lane,
                              std::span(prompt).subspan(static_cast<std::size_t>(step.consumed)))
                .next_token;
        const auto& prefill = cache.uses(nano::ExpertTraffic::Prefill);
        require(prefill.demand_copies > 0, "the prefill staged no expert");
        require(prefill.homes > 0 && prefill.helper > 0, "a card computed nothing in prefill");
        table.run("after a prefill", TableCheck::Scope::Cached);

        decode(first_lane, anchor, 200);
        table.run("after 200 rounds", TableCheck::Scope::Cached);

        // Two more lanes reserve the rest of the pool; their pages are mapped at once. The rounds
        // have changed the copies' values since the extents were filled, so some move to the fixed
        // slots.
        const std::uint64_t moves = cache.policy().stats().moves;
        const std::uint64_t drops = cache.policy().stats().kv_drops;
        const std::uint64_t fills = cache.policy().stats().fills;
        const std::array tenants{open(kSmallPoolTokens / 2), open(35000)};
        require(program.extents().lendable_extents() == 0, "the lanes did not fill the KV pool");
        require(cache.policy().stats().kv_drops > drops, "the full pool dropped no cached expert");
        require(cache.policy().stats().moves > moves, "the full pool moved no cached expert");
        table.run("with a full pool", TableCheck::Scope::Cached);

        for (const nano::Lane lane : tenants) { program.close_lane(lane); }
        program.close_lane(first_lane);
        require(program.extents().lendable_extents() == program.extents().extents(),
                "the empty pool kept extents");
        idle();
        require(cache.policy().stats().fills > fills, "the cache did not refill its extents");
        table.run("after the pool came back", TableCheck::Scope::Cached);

        const nano::Lane last_lane = open(1024);
        decode(last_lane, program.prefill_step(last_lane, std::span(prompt).first(300)).next_token,
               100);
        program.close_lane(last_lane);
        table.run("at the end", TableCheck::Scope::Every);
        const auto& uses = cache.uses(nano::ExpertTraffic::Decode);
        std::cout << "decode uses: " << uses.homes << " home, " << uses.tail_copies
                  << " tail copies, " << uses.demand_copies << " copied, " << uses.mapped_reads
                  << " mapped, " << uses.mirrors << " mirrors, " << uses.helper << " helper; "
                  << cache.policy().stats().replaced << " copies replaced within a round\n";
        require(uses.homes > 0 && uses.helper > 0, "a card computed nothing in decode");
        require(uses.tail_copies > 0 && uses.demand_copies > 0,
                "decode never used or copied an expert of host RAM");
        require(uses.mirrors > 0, "decode never used a copy of a helper's expert");
    }
    const nano::ExpertCountsFile saved(counts);
    require(saved.usable() &&
                std::ranges::any_of(saved.stored(), [](std::uint64_t count) { return count != 0; }),
            "the counts were not saved");
    std::filesystem::remove(counts);
}

// The expert floor at its default of 20 extents, in a pool of 23. Eight chats of 219 pages take
// five extents; the oldest then move to RAM after the short idle time, only until 20 extents are
// free again. The other idle times never come due here, so every capture is the floor's. The
// prompts take the server's prefill step of 16,384 tokens, whose four sub-chunks use the whole
// ring.
std::vector<History> floor_calls(ninfer::EngineOptions options) {
    constexpr std::uint32_t kPoolExtents = kFloorPoolExtents;
    constexpr std::uint32_t kChats       = 8;
    constexpr std::uint32_t kFloorExtents =
        ninfer::targets::kMistral5NanoExpertFloorTokens / kExtentTokens;
    static_assert(kFloorExtents == 20 &&
                  ninfer::targets::kMistral5NanoExpertFloorTokens % kExtentTokens == 0);
    options.kv_capacity = ninfer::KvCapacityPolicy::explicit_capacity(kPoolExtents * kExtentTokens);
    options.prefill_chunk = nano::Forward::kMaxChunkTokens;
    options.kv_expert_floor.reset();
    options.kv_idle_floor_timeout = 2;
    const auto withheld           = withhold_device_memory(options, kFloorPoolUnusedBytes);
    ninfer::Engine engine(options);
    require_server_tail(engine);
    const auto free_slots = [&] {
        return engine.runtime_stats().routed_experts.value().copy_slots;
    };
    const std::uint32_t all_slots = free_slots();
    require(all_slots != 0 && all_slots % kPoolExtents == 0, "the idle pool is not all lendable");
    const std::uint32_t floor_slots = all_slots / kPoolExtents * kFloorExtents;

    std::vector<History> histories;
    std::vector<Tokens> chats;
    const auto reuse = [&](const std::string& label, const Tokens& prompt) {
        auto result =
            engine.generate(engine.prepare_tokens(prompt, true), observed(reuse_options(16)));
        histories.push_back(history_of(label, prompt, result, 16));
        return result;
    };
    for (std::uint32_t i = 0; i < kChats; ++i) {
        chats.push_back(text_prompt(14000, 7000 + i));
        const auto result = reuse("floor, chat " + std::to_string(i), chats.back());
        chats.back().insert(chats.back().end(), result.generated_token_ids.begin(),
                            result.generated_token_ids.end());
    }
    // How far the chats took the cache down cannot be observed reliably, since the first may leave
    // while a later one still computes. That any left at all proves it.
    const auto deadline = Clock::now() + std::chrono::seconds(30);
    while (free_slots() < floor_slots && Clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    require(free_slots() >= floor_slots, "idle chats stayed below the expert floor");
    const std::uint64_t moved = engine.runtime_stats().kv_ram_captures;
    require(moved > 0, "no chat left: the cache was never below its floor");
    std::this_thread::sleep_for(std::chrono::seconds(5));
    require(engine.runtime_stats().kv_ram_captures == moved,
            "idle chats left although the expert floor was met");

    const auto next_turn = [&](std::uint32_t chat) {
        Tokens turn       = chats.at(chat);
        const auto suffix = text_tokens(65, 7100 + chat);
        turn.insert(turn.end(), suffix.begin(), suffix.end());
        const auto result = reuse("floor, next turn of chat " + std::to_string(chat), turn);
        require(result.reused_prompt_tokens == chats.at(chat).size() - 1,
                "a chat lost its state around the expert floor");
        return result.prefix_reuse_source;
    };
    // The newest first, since a return from RAM may take the cache below its floor again.
    require(next_turn(kChats - 1) == ninfer::PrefixReuseSource::VramResident,
            "the newest chat left although older ones were idle");
    require(next_turn(0) == ninfer::PrefixReuseSource::HostRam,
            "the oldest chat did not leave below the expert floor");
    const auto prefill = engine.runtime_stats().routed_experts.value().prefill;
    std::cout << "expert floor: " << moved << " captures freed " << floor_slots << " of "
              << all_slots << " cache slots; " << prefill.promotions << " experts staged\n";
    return histories;
}

// Four starts with the helper, two controls and one replay: the calls without and with the drafter,
// the floor and the placement with it.
void helper_replay_suite(const std::filesystem::path& artifact) {
    load_text(ninfer::artifact::Reader(artifact));
    // Five whole extents, which sixteen tenants fill; idle chats leave only under pressure.
    const auto options = [&](bool helper) {
        auto out                  = engine_options(artifact, 16, 16384, kSmallPoolTokens);
        out.kv_ram_capacity_bytes = std::size_t{2} << 30;
        out.kv_idle_timeout       = 3600;
        out.kv_expert_floor       = 0;
        if (!helper) {
            // Every expert outside the RTX 5090 pinned, as in the replay.
            out.expert_helper_pci.reset();
            out.expert_ram_capacity_bytes.reset();
        }
        return out;
    };
    std::vector<std::vector<History>> runs;
    for (const bool drafts : {false, true}) {
        g_mtp = drafts;
        runs.push_back(helper_calls(options(true)));
        runs.push_back(helper_calls(options(false)));
    }
    runs.push_back(floor_calls(options(true)));

    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(artifact);
    const nano::LoadedModel model(reader, device);
    placement_case(model, device);
    const auto errors        = replay(model, device, runs);
    const std::string faults = compare_replay(errors.at(0), errors.at(1), "without drafts") +
                               compare_replay(errors.at(2), errors.at(3), "with drafts") +
                               compare_replay(errors.at(4), errors.at(3), "expert floor");
    require(faults.empty(), faults);
}
