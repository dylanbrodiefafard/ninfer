// Included inside the test namespace by test_engine_real.cpp. Deferred GDN prefixes
// (fold-on-read) against folding at every commit: one scripted primary-only Program run per
// route, greedy at fixed widths, must produce byte-identical continuation images at every
// materialization point and identical tokens. The script covers K changes (including K0) with a
// pending prefix, zero commits, a lane absent from a round, ordinary decode, a fork, prompt
// continuation by prefill, and a suspend/restore of a pending lane through its packed image.

struct DeferralTrace {
    std::vector<std::vector<std::byte>> images;
    std::vector<ninfer::TokenId> tokens;
    std::vector<std::int32_t> widths;
};

DeferralTrace gdn_deferral_script(const fn::LoadedModel& model, const Inputs& inputs,
                                  ninfer::DeviceContext& device, std::int32_t deferred_rows) {
    constexpr std::size_t kRequests = 6;
    fn::ProgramOptions options;
    options.ngram_table                    = inputs.ngram_table;
    options.lanes                          = static_cast<std::int32_t>(kRequests + 1);
    options.context_tokens                 = 256;
    options.kv_capacity_tokens             = 256 * (kRequests + 1);
    options.speculative.backend            = ninfer::SpeculativeBackend::DFlash;
    options.speculative.draft_tokens       = 3;
    options.speculative.adaptive_draft     = true;
    options.forward.deferred_gdn_fold_rows = deferred_rows;
    fn::Program program(model, options, device);

    DeferralTrace trace;
    const auto bytes = program.state().continuation_bytes();
    ninfer::PinnedHostBuffer image(bytes);
    const auto snapshot = [&](fn::Lane lane) {
        program.state().pack_continuation(lane, image.data(), device.stream);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        const auto* first = static_cast<const std::byte*>(image.data());
        trace.images.emplace_back(first, first + bytes);
    };

    std::array<fn::Lane, kRequests> lanes{};
    std::array<std::int32_t, kRequests> anchors{};
    std::array<Tokens, kRequests> history;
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
        std::array<fn::Lane, kRequests> batch{};
        std::array<std::int32_t, kRequests> inputs_now{};
        const std::array<std::uint32_t, kRequests> limits{64, 64, 64, 64, 64, 64};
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
        std::array<std::int32_t, kRequests> counts{};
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
    const std::array<std::size_t, 6> all{0, 1, 2, 3, 4, 5};
    const std::array<std::size_t, 5> without_last{0, 1, 2, 3, 4};

    round(all, 3, Commit::Licensed);
    require(program.state().gdn_pending_any() ==
                (deferred_rows <= static_cast<std::int32_t>(kRequests)),
            "the first round did not take the requested GDN fold route");
    // A narrower round consumes the wider pending prefixes; zero commits leave nothing pending.
    round(all, 2, Commit::Mixed);
    snapshot(lanes[0]);
    round(all, 3, Commit::Licensed);
    // Lane 5 is absent: its prefix settles before the round.
    round(without_last, 3, Commit::Licensed);
    snapshot(lanes[5]);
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
    for (const auto lane : lanes) { snapshot(lane); }
    for (const auto lane : lanes) { program.close_lane(lane); }
    return trace;
}

void gdn_deferral_cases(const Inputs& inputs) {
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(inputs.artifact);
    const fn::LoadedModel model(reader, device);
    require(model.view().dflash.has_value(), "GDN deferral cases require the DFlash companion");
    const DeferralTrace deferred = gdn_deferral_script(model, inputs, device, 1);
    const DeferralTrace folded   = gdn_deferral_script(model, inputs, device, fn::kMaxLanes + 1);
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
