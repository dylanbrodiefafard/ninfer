// Included inside the test namespace by test_engine_real.cpp. Deferred GDN prefixes
// (fold-on-read) against folding at every commit: the same scripted run per route in one
// Program, greedy at fixed widths, must produce byte-identical continuation state (GDN, PLE,
// logits, live DFlash context and features, and DFlash metadata) at every materialization point
// and identical tokens. The script
// covers K changes (including K0) with a pending prefix, zero commits, a lane absent from a round,
// ordinary decode, a fork, prompt continuation by prefill, and a suspend/restore of a pending lane
// through its packed image. With the expert helper the script runs eight requests, so K2+ rounds of
// seven or eight rows run as pipelined halves whose second half reads its descriptors at a nonzero
// row offset.

struct DeferralTrace {
    std::vector<std::vector<std::byte>> images;
    std::vector<ninfer::TokenId> tokens;
    std::vector<std::int32_t> widths;
};

// One Program serves both routes, so they share one expert placement: with the helper that keeps
// arithmetic fixed only because the pinned cache size leaves no flex slots, hence no mirrors.
fn::ProgramOptions gdn_deferral_options(const Inputs& inputs, std::size_t requests) {
    fn::ProgramOptions options;
    options.ngram_table                = inputs.ngram_table;
    options.lanes                      = static_cast<std::int32_t>(requests + 1);
    options.context_tokens             = 256;
    options.kv_capacity_tokens         = static_cast<std::int64_t>(256 * (requests + 1));
    options.speculative.backend        = ninfer::SpeculativeBackend::DFlash;
    options.speculative.draft_tokens   = 3;
    options.speculative.adaptive_draft = true;
    if (inputs.expert_helper_pci) { options.expert_helper_pcis = {*inputs.expert_helper_pci}; }
    apply_residency(options, inputs);
    if (!options.expert_helper_pcis.empty()) { options.expert_cache_bytes = std::size_t{5} << 30; }
    return options;
}

DeferralTrace gdn_deferral_script(fn::Program& program, ninfer::DeviceContext& device,
                                  std::size_t requests, std::int32_t deferred_rows) {
    constexpr std::size_t kMaxRequests = 8;
    const std::size_t kRequests        = requests;
    program.forward().set_deferred_gdn_fold_rows(deferred_rows);

    DeferralTrace trace;
    const auto bytes = program.state().continuation_bytes();
    ninfer::PinnedHostBuffer image(bytes);
    // GDN, PLE and tail logits; the live DFlash state; then the 256-byte DFlash metadata block.
    // Live DFlash state is what the drafter can read: the cyclic-context slots p mod W of the
    // appended positions p in [max(0, L - W), L), L = committed - pending, of every layer's K and
    // V, and the first `pending` pending-feature columns. Other slots and columns are excluded: an
    // open does not clear them, so the second run on reused lanes carries the first run's stale
    // values there, which nothing reads.
    const auto logits                          = program.state().continuation_tail_logits();
    const auto state_end                       = logits.offset + logits.bytes;
    constexpr std::size_t kDflashMetadataBytes = 256;
    const ninfer::CyclicKVCache& context       = program.state().dflash_cache();
    const auto window                          = static_cast<std::int64_t>(context.capacity());
    const std::size_t slot_bytes =
        static_cast<std::size_t>(context.head_dim()) * sizeof(std::uint16_t);
    const std::size_t plane_bytes =
        slot_bytes * context.padded_capacity() * static_cast<std::size_t>(context.num_kv_heads());
    const std::size_t features_offset = state_end + context.lane_host_bytes();
    const std::size_t feature_column_bytes =
        static_cast<std::size_t>(fn::kDflashFeatures) * sizeof(std::uint16_t);
    const auto snapshot = [&](fn::Lane lane) {
        program.state().pack_continuation(lane, image.data(), device.stream);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        const auto* first = static_cast<const std::byte*>(image.data());
        std::vector<std::byte> kept(first, first + state_end);
        const std::int64_t pending  = program.state().dflash_pending_count(lane);
        const std::int64_t appended = program.state().committed(lane) - pending;
        for (std::size_t plane = 0; plane < 2 * static_cast<std::size_t>(context.layer_count());
             ++plane) {
            const auto* base = first + state_end + plane * plane_bytes;
            for (std::int32_t head = 0; head < context.num_kv_heads(); ++head) {
                for (std::int64_t position = std::max<std::int64_t>(0, appended - window);
                     position < appended; ++position) {
                    const auto slot = static_cast<std::size_t>(head) * context.padded_capacity() +
                                      static_cast<std::size_t>(position % window);
                    kept.insert(kept.end(), base + slot * slot_bytes,
                                base + (slot + 1) * slot_bytes);
                }
            }
        }
        kept.insert(kept.end(), first + features_offset,
                    first + features_offset +
                        static_cast<std::size_t>(pending) * feature_column_bytes);
        kept.insert(kept.end(), first + bytes - kDflashMetadataBytes, first + bytes);
        trace.images.push_back(std::move(kept));
    };

    std::array<fn::Lane, kMaxRequests> lanes{};
    std::array<std::int32_t, kMaxRequests> anchors{};
    std::array<Tokens, kMaxRequests> history;
    for (std::size_t row = 0; row < kRequests; ++row) {
        lanes[row]         = program.open_lane(128, {}).value();
        history[row]       = prompt_tokens(17U + 5U * static_cast<std::uint32_t>(row),
                                           401U + static_cast<std::uint32_t>(row));
        const auto prefill = program.prefill_step(lanes[row], history[row]);
        require(prefill.complete, "deferral prefill did not complete");
        anchors[row] = prefill.next_token;
    }
    enum class Commit : std::uint8_t { Licensed, Mixed, Reject };
    // One speculative round over rows `members` (indices into lanes) at width ceiling + 1.
    const auto round = [&](std::span<const std::size_t> members, std::int32_t ceiling,
                           Commit commit) {
        std::array<fn::Lane, kMaxRequests> batch{};
        std::array<std::int32_t, kMaxRequests> inputs_now{};
        std::array<std::uint32_t, kMaxRequests> limits{};
        limits.fill(64);
        for (std::size_t i = 0; i < members.size(); ++i) {
            batch[i]                                             = lanes[members[i]];
            inputs_now[i]                                        = anchors[members[i]];
            program.state().dflash_lane(batch[i]).policy.ceiling = ceiling;
        }
        const auto n = members.size();
        const auto result =
            program.decode_round(std::span(batch).first(n), std::span(inputs_now).first(n),
                                 std::span(limits).first(n), fn::RoundLogprobs::Skip);
        // The adaptive table may cap the requested width at this batch size.
        require(result.width >= 1 && result.width <= ceiling + 1,
                "deferral round ran an unexpected width");
        trace.widths.push_back(result.width);
        std::array<std::int32_t, kMaxRequests> counts{};
        for (std::size_t i = 0; i < n; ++i) {
            counts[i] = commit == Commit::Reject                ? 0
                        : commit == Commit::Mixed && i % 3 == 1 ? 0
                                                                : result.counts[i];
        }
        program.resolve_round(std::span(counts).first(n));
        for (std::size_t i = 0; i < n; ++i) {
            if (counts[i] == 0) { continue; }
            auto& tokens = history[members[i]];
            tokens.push_back(anchors[members[i]]);
            for (std::int32_t column = 0; column < counts[i]; ++column) {
                const auto token = result.tokens[i * static_cast<std::size_t>(result.width) +
                                                 static_cast<std::size_t>(column)];
                trace.tokens.push_back(token);
                if (column + 1 < counts[i]) { tokens.push_back(token); }
            }
            anchors[members[i]] = result.tokens[i * static_cast<std::size_t>(result.width) +
                                                static_cast<std::size_t>(counts[i] - 1)];
        }
    };
    std::vector<std::size_t> all(kRequests);
    std::iota(all.begin(), all.end(), std::size_t{0});
    const std::span<const std::size_t> without_last = std::span(all).first(kRequests - 1);

    round(all, 3, Commit::Licensed);
    require(program.state().gdn_pending_any() ==
                (deferred_rows <= static_cast<std::int32_t>(kRequests)),
            "the first round did not take the requested GDN fold route");
    // A narrower round consumes the wider pending prefixes; zero commits leave nothing pending.
    round(all, 2, Commit::Mixed);
    snapshot(lanes[0]);
    round(all, 3, Commit::Licensed);
    // The last lane is absent: its prefix settles before the round.
    round(without_last, 3, Commit::Licensed);
    snapshot(lanes[kRequests - 1]);
    // K0 consumes width-four prefixes, then a K3 round consumes width-one prefixes.
    round(all, 0, Commit::Licensed);
    round(all, 3, Commit::Licensed);
    round(all, 1, Commit::Reject);
    round(all, 3, Commit::Licensed);

    // Ordinary decode of two pending lanes reads their slots directly.
    {
        const std::array<fn::Lane, 2> pair{lanes[3], lanes[4]};
        const std::array<std::int32_t, 2> tokens{anchors[3], anchors[4]};
        std::array<std::int32_t, 2> next{};
        program.decode(pair, tokens, next);
        for (std::size_t i = 0; i < pair.size(); ++i) {
            history[3 + i].push_back(anchors[3 + i]);
            anchors[3 + i] = next[i];
            trace.tokens.push_back(next[i]);
        }
        snapshot(lanes[3]);
    }
    round(all, 3, Commit::Licensed);

    // Fork of a pending lane into a fresh lane at its frontier.
    {
        const auto fork = program.open_lane(128, {}).value();
        program.state().copy_prefix(fork, lanes[1], program.committed(lanes[1]), device.stream);
        snapshot(fork);
        snapshot(lanes[1]);
        program.close_lane(fork);
    }
    round(all, 2, Commit::Licensed);

    // Prompt continuation of a pending lane at its exact frontier, then prefill of a new turn.
    {
        program.reuse_lane(lanes[2], 128, history[2], {});
        const Tokens turn  = prompt_tokens(9, 977);
        const auto prefill = program.prefill_step(lanes[2], turn);
        require(prefill.complete, "deferral continuation prefill did not complete");
        history[2].insert(history[2].end(), turn.begin(), turn.end());
        anchors[2] = prefill.next_token;
        trace.tokens.push_back(prefill.next_token);
    }
    round(all, 3, Commit::Licensed);

    // Suspend a pending lane through its packed image (the RAM/SSD tier payload), let it run
    // another deferring round, then restore the image: the restore discards the live prefix.
    {
        ninfer::PinnedHostBuffer suspended(bytes);
        const Tokens saved = history[4];
        program.state().pack_continuation(lanes[4], suspended.data(), device.stream);
        round(all, 3, Commit::Licensed);
        history[4] = saved;
        program.reuse_lane(lanes[4], 128, history[4], {}, suspended.data());
        anchors[4] = program.finish_prompt(lanes[4]).next_token;
        trace.tokens.push_back(anchors[4]);
    }
    round(all, 3, Commit::Licensed);
    for (std::size_t row = 0; row < kRequests; ++row) { snapshot(lanes[row]); }
    for (std::size_t row = 0; row < kRequests; ++row) { program.close_lane(lanes[row]); }
    return trace;
}

void gdn_deferral_cases(const Inputs& inputs) {
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(inputs.artifact);
    const fn::LoadedModel model(reader, device);
    require(model.view().dflash.has_value(), "GDN deferral cases require the DFlash companion");
    const std::size_t requests = inputs.expert_helper_pci ? 8 : 6;
    fn::Program program(model, gdn_deferral_options(inputs, requests), device);
    const DeferralTrace deferred = gdn_deferral_script(program, device, requests, 1);
    const DeferralTrace folded = gdn_deferral_script(program, device, requests, fn::kMaxLanes + 1);
    require(deferred.tokens == folded.tokens && deferred.widths == folded.widths,
            "deferred GDN folds changed greedy tokens or round widths");
    require(std::find(deferred.widths.begin(), deferred.widths.end(), 1) != deferred.widths.end() &&
                std::find_if(deferred.widths.begin(), deferred.widths.end(),
                             [](std::int32_t width) { return width >= 3; }) !=
                    deferred.widths.end(),
            "the deferral script did not cover K0 and K2+ rounds");
    require(deferred.images.size() == folded.images.size(), "deferral traces differ in length");
    for (std::size_t index = 0; index < deferred.images.size(); ++index) {
        require(deferred.images[index] == folded.images[index],
                "deferred GDN folds changed continuation image " + std::to_string(index));
    }
    std::cout << "gdn deferral: " << deferred.images.size() << " images, " << deferred.tokens.size()
              << " tokens and " << deferred.widths.size() << " round widths identical\n";
}

// Engine tiers over deferred prefixes: three concurrent greedy DFlash requests (fixed K3, so every
// speculative round of three rows defers) end with pending prefixes in their retained lanes.
// Their continuations, one at a time, then run once after idle expiry moved the lanes to RAM
// (copy-stream capture of a pending lane) and once from the still-resident lanes (exact-prefix
// reuse and a cache_write:false fork of a pending source); every continuation's tokens must agree,
// and the original survives the disposable fork. Primary only, so placement cannot change
// arithmetic.
void gdn_deferral_engine_cases(const Inputs& inputs) {
    constexpr std::size_t kRequests = 3;
    const auto concurrent = [](ninfer::Engine& engine, const std::array<Tokens, kRequests>& prompts,
                               std::uint32_t outputs) {
        std::vector<ninfer::GenerationHandle> handles;
        handles.reserve(kRequests);
        for (std::size_t row = 0; row < kRequests; ++row) {
            handles.push_back(
                engine.submit(engine.prepare_tokens(prompts[row], true), reuse_options(outputs)));
        }
        std::vector<ninfer::GenerationResult> results;
        results.reserve(kRequests);
        for (auto& handle : handles) { results.push_back(handle.wait()); }
        return results;
    };

    struct Outcome {
        std::vector<Tokens> generated;
        std::vector<ninfer::PrefixReuseSource> sources;
    };

    const auto scenario = [&](bool expire) {
        Inputs speculative                   = inputs;
        speculative.speculative.backend      = ninfer::SpeculativeBackend::DFlash;
        speculative.speculative.draft_tokens = 3;
        speculative.expert_helper_pci.reset();
        auto options                  = engine_options(speculative, 4, 4096, 16384);
        options.kv_ram_capacity_bytes = std::size_t{1} << 30;
        options.kv_idle_timeout       = expire ? 1U : 0U;
        ninfer::Engine engine(options);
        std::array<Tokens, kRequests> prompts;
        for (std::size_t row = 0; row < kRequests; ++row) {
            prompts[row] = prompt_tokens(300 + 40 * static_cast<std::uint32_t>(row),
                                         611 + static_cast<std::uint32_t>(row));
        }
        const auto first = concurrent(engine, prompts, 40);
        if (expire) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
            while (engine.runtime_stats().kv_ram_captures < kRequests - 1 &&
                   std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            require(engine.runtime_stats().kv_ram_captures >= kRequests - 1,
                    "idle expiry did not capture the pending retained lanes");
        }
        Outcome outcome;
        std::array<Tokens, kRequests> continued;
        for (std::size_t row = 0; row < kRequests; ++row) {
            continued[row] = prompts[row];
            continued[row].insert(continued[row].end(), first[row].generated_token_ids.begin(),
                                  first[row].generated_token_ids.end());
            const Tokens turn = prompt_tokens(12, 977 + static_cast<std::uint32_t>(row));
            continued[row].insert(continued[row].end(), turn.begin(), turn.end());
            outcome.generated.push_back(first[row].generated_token_ids);
        }
        // Row 0 is a disposable turn: it forks its source, which must survive unchanged. The
        // continuations run one at a time, so both scenarios run the same single-row rounds: run
        // concurrently, their round composition follows restore timing, and batch-dependent
        // arithmetic made greedy tokens differ in about one run in ten even with deferral off.
        std::vector<ninfer::GenerationResult> second;
        second.reserve(kRequests);
        for (std::size_t row = 0; row < kRequests; ++row) {
            second.push_back(reusable(engine, continued[row], 24, row != 0));
        }
        for (const auto& result : second) {
            outcome.generated.push_back(result.generated_token_ids);
            outcome.sources.push_back(result.prefix_reuse_source);
            require(result.reused_prompt_tokens > 0, "a deferral continuation reused nothing");
        }
        const auto again = reusable(engine, continued[0], 24);
        outcome.generated.push_back(again.generated_token_ids);
        return outcome;
    };
    const Outcome resident = scenario(false);
    const Outcome expired  = scenario(true);
    for (std::size_t index = 0; index < resident.generated.size(); ++index) {
        const auto& a = resident.generated[index];
        const auto& b = expired.generated[index];
        if (a != b) {
            std::size_t first = 0;
            while (first < std::min(a.size(), b.size()) && a[first] == b[first]) { ++first; }
            std::cout << "continuation " << index << " first differing token " << first << '\n';
        }
        require(resident.generated[index] == expired.generated[index],
                "continuation " + std::to_string(index) +
                    " of deferred lanes differs between the RAM-restored and resident runs");
    }
    require(resident.generated[kRequests] == resident.generated.back(),
            "the disposable fork changed its pending source");
    require(std::count(expired.sources.begin(), expired.sources.end(),
                       ninfer::PrefixReuseSource::HostRam) >= 1 &&
                std::count(resident.sources.begin(), resident.sources.end(),
                           ninfer::PrefixReuseSource::VramResident) == kRequests,
            "the deferral tier case did not restore from RAM and reuse resident lanes");
    std::cout << "gdn deferral engine: resident, fork and RAM-restored continuations agree\n";
}
