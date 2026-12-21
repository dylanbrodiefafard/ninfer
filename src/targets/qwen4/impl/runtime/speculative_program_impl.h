// Included inside the target namespace by program.cpp. One pending compact packet is resolved
// before another forward; request publication, stops and cancellation stay in the Engine.

void Program::initialize_speculative(Lane lane, RestorePhase phase) {
    auto& stats = lanes_.at(static_cast<std::size_t>(lane)).speculative;
    if (!dflash_) {
        stats = {};
        return;
    }
    if (phase != RestorePhase::Decoding) {
        // Every new request, an exact-frontier append included, starts its evidence afresh;
        // pending context features belong to the committed tokens and stay.
        auto& calibration  = state_.dflash_lane(lane);
        const auto pending = calibration.pending;
        const auto law     = draft_law(open_control(lane).sampling);
#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
        calibration         = {};
        calibration.pending = pending;
        runtime::chain_reset(calibration.adaptive, law);
#else
        runtime::AdaptiveDraftState prior;
        prior.law = law;
#    if NINFER_QWEN4_LEAF_EXPERT_HELPER
        if (phase == RestorePhase::AppendTurn && uses_online_draft_picker()) {
            prior = runtime::adaptive_turn_prior(calibration.adaptive, prior.law);
        }
#    endif
        calibration          = {};
        calibration.pending  = pending;
        calibration.adaptive = prior;
#endif
    }
    stats = {.backend      = SpeculativeBackend::DFlash,
             .enabled      = true,
             .draft_window = speculative_options_.draft_tokens};
    stats.accepted_per_position.assign(kDflashMaxK, 0);
    stats.rounds_per_draft.assign(kDflashWidth, 0);
}

SpeculativeStats Program::speculative_stats(Lane lane) const {
    return lanes_.at(static_cast<std::size_t>(lane)).speculative;
}

void Program::flush_context(std::span<const Lane> lanes) {
    if (dflash_) { dflash_->flush(lanes); }
}

bool Program::helper_placement() const noexcept {
#ifdef NINFER_QWEN4_EXPERT_HELPER
    return helper_ != nullptr;
#else
    return false;
#endif
}

bool Program::uses_online_draft_picker() const noexcept {
#if NINFER_QWEN4_LEAF_EXPERT_HELPER
    if (!helper_placement()) { return false; }
#endif
    return dflash_ != nullptr && speculative_options_.adaptive_draft;
}

void Program::force_adaptive_arm(std::optional<std::int32_t> arm) {
    if (dflash_ == nullptr || !speculative_options_.adaptive_draft ||
        (arm &&
         (*arm < 0 || *arm > static_cast<std::int32_t>(speculative_options_.draft_tokens)))) {
        throw std::invalid_argument(
            "qwen4 forced adaptive arm requires adaptive DFlash2 and K in [0, ceiling]");
    }
    forced_adaptive_arm_ = arm;
    note_lifecycle();
}

runtime::AdaptiveDraftLaw Program::draft_law(const LaneSampling& sampling) noexcept {
    return runtime::adaptive_draft_law(sampling.temperature, sampling.p_less);
}

#if !NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
std::int32_t Program::choose_arm(std::span<const Lane> lanes, std::span<const std::int64_t> room) {
    const auto batch = lanes.size();
    const auto width = static_cast<std::size_t>(
        forward_.options().verify_width_for(static_cast<std::int32_t>(batch)));
    const auto ceiling = width - 1U;
    const auto arms    = std::span<const std::uint32_t>(kAdaptiveArms).first(width);
    std::array<const runtime::AdaptiveDraftState*, kMaxLanes> states{};
    std::array<std::uint32_t, kMaxLanes> caps{};
#    if !NINFER_QWEN4_LEAF_EXPERT_HELPER
    std::array<runtime::AdaptiveDraftLaw, kMaxLanes> laws{};
#    endif
    std::uint32_t cap_k = 0;
    for (std::size_t row = 0; row < batch; ++row) {
        const auto& adaptive = state_.dflash_lane(lanes[row]).adaptive;
        states[row]          = &adaptive;
#    if !NINFER_QWEN4_LEAF_EXPERT_HELPER
        laws[row] = adaptive.law;
#    endif
        caps[row] = static_cast<std::uint32_t>(
            std::clamp<std::int64_t>(room[row], 0, static_cast<std::int64_t>(ceiling)));
        cap_k = std::max(cap_k, caps[row]);
    }
    const auto length = static_cast<std::uint32_t>(pending_length_);
    const auto row_states =
        std::span<const runtime::AdaptiveDraftState* const>(states).first(batch);
    const auto row_caps  = std::span<const std::uint32_t>(caps).first(batch);
    const auto incumbent = runtime::adaptive_batch_next(adaptive_batch_[batch - 1], row_states,
                                                        row_caps, arms, &adaptive_time_, length,
                                                        &adaptive_hops_, kAdaptiveSwitchSeconds);
#    if NINFER_QWEN4_LEAF_EXPERT_HELPER
    const auto probe = runtime::adaptive_probe_chain(adaptive_hops_, arms, cap_k, incumbent);
    const auto arm   = probe ? probe->arm : incumbent;
    if (probe) { pending_role_ = probe->role; }
    pending_incumbent_ = !probe && !adaptive_batch_[batch - 1].measuring;
#    else
    const auto explored = runtime::adaptive_explore_k(
        adaptive_hops_, arms, adaptive_time_, cap_k,
        std::span<const runtime::AdaptiveDraftLaw>(laws).first(batch), row_caps, length);
    const auto arm = explored.value_or(incumbent);
    if (explored) { pending_role_ = runtime::AdaptiveRoundRole::PoolProbe; }
#    endif
    pending_time_source_ =
        runtime::adaptive_round_time(adaptive_time_, static_cast<std::uint32_t>(batch), arm, length)
            .source;
    return static_cast<std::int32_t>(arm);
}

#endif

SpeculativeRows Program::decode_round(std::span<const Lane> lanes,
                                      std::span<const std::int32_t> anchors,
                                      std::span<const std::uint32_t> output_limits,
                                      RoundLogprobs logprobs,
                                      runtime::AdaptiveTimingSample timing_sample) {
    if (pending_batch_ || lanes.empty() ||
        lanes.size() > static_cast<std::size_t>(state_.lanes()) || anchors.size() != lanes.size() ||
        output_limits.size() != lanes.size()) {
        throw std::invalid_argument("qwen4 decode round has invalid membership or pending state");
    }
#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
    round_started_ = std::chrono::steady_clock::now();
    // pending_lanes_ still holds the previous round's compact lanes.
    if (lanes.size() != previous_rows_ ||
        !std::equal(lanes.begin(), lanes.end(), pending_lanes_.begin())) {
        ++membership_;
    }
    previous_rows_ = lanes.size();
#endif
    // Fixed arms draft the startup width and forced arms their qualification width; the adaptive
    // arm is chosen below, once every row's sampling and room are known.
    auto k = dflash_ == nullptr     ? 0
             : forced_adaptive_arm_ ? *forced_adaptive_arm_
                                    : static_cast<std::int32_t>(speculative_options_.draft_tokens);
    const bool online_picker    = uses_online_draft_picker();
    bool any_room               = false;
    std::int32_t pending_length = 0;
#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
    bool exchange_masks = false;
#endif
    std::array<const qwen3_6::OutputSession*, kMaxLanes> outputs{};
    // Proposal tokens each row may verify within its output limit and funded slots, or 0 when a
    // raw one-shot bitset cannot describe future prefixes (session-backed masks are filled
    // independently for every valid hypothesis after proposal IDs exist).
    std::array<std::int64_t, kMaxLanes> draft_room{};
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        if (open_control(lanes[row]).phase != LanePhase::Decoding || output_limits[row] == 0) {
            throw std::logic_error("qwen4 round row is not decode-ready");
        }
        auto config = sampling_config(lanes[row]);
        if (dflash_ && config.p_less != 0 && config.temperature > 0.0F) {
            config.draft_temperature =
                speculative_options_.dflash_p_less_draft_temperature.value_or(
                    state_.dflash_lane(lanes[row]).draft_temperature);
        }
        round_sampling_[row] = config;
        const auto room      = state_.reserved_tokens(lanes[row]) - state_.committed(lanes[row]);
        if (room < 1) { throw std::logic_error("qwen4 round has no funded root slot"); }
        const auto& control = open_control(lanes[row]);
        outputs[row]        = control.mask_armed ? control.mask_output : nullptr;
        draft_room[row] =
            config.allowed_token_words != nullptr && outputs[row] == nullptr
                ? 0
                : std::min(static_cast<std::int64_t>(output_limits[row]) - 1, room - 1);
        any_room            = any_room || draft_room[row] > 0;
        pending_lanes_[row] = lanes[row];
#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
        pending_length = std::max(pending_length, state_.committed(lanes[row]));
        exchange_masks =
            exchange_masks || (outputs[row] != nullptr && outputs[row]->has_token_masks());
#else
        if (online_picker) {
            const auto& evidence = state_.dflash_lane(lanes[row]).adaptive;
            if (speculation_log_) { prior_hazard_exposure_[row] = evidence.hazard_exposure[0]; }
            pending_length = std::max(pending_length, state_.committed(lanes[row]));
        }
#endif
    }
    pending_timing_sample_ = timing_sample;
#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
    pending_chain_    = online_picker && !forced_adaptive_arm_;
    pending_frontier_ = pending_length;
    pending_exchange_ = exchange_masks;
    if (dflash_) {
        // Each row may verify the drafts its room allows within the batch's captured ceiling; Z
        // is the largest of them.
        const auto ceiling = static_cast<std::int64_t>(
            forward_.options().verify_width_for(static_cast<std::int32_t>(lanes.size())) - 1);
        pending_legal_max_ = 0;
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            pending_caps_[row] =
                static_cast<std::uint32_t>(std::clamp<std::int64_t>(draft_room[row], 0, ceiling));
            pending_legal_max_ = std::max(pending_legal_max_, pending_caps_[row]);
        }
    }
    if (pending_chain_) {
        std::array<runtime::ChainRow<kDflashMaxK>, kMaxLanes> rows{};
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            rows[row] = {.evidence = &state_.dflash_lane(lanes[row]).adaptive,
                         .cap      = pending_caps_[row]};
        }
        k = static_cast<std::int32_t>(
            chain_
                .choose(std::span<const runtime::ChainRow<kDflashMaxK>>(rows).first(lanes.size()),
                        pending_legal_max_, pending_frontier_, pending_exchange_, membership_,
                        timing_sample)
                .arm);
    } else if (!any_room) {
#else
    pending_length_ = pending_length;
    pending_role_   = runtime::AdaptiveRoundRole::Selected;
#    if NINFER_QWEN4_LEAF_EXPERT_HELPER
    pending_incumbent_ = false;
#    endif
    pending_time_source_ = runtime::AdaptiveTimeSource::Unknown;
    if (online_picker && !forced_adaptive_arm_) {
        // The picker (runtime/generation/adaptive_draft.h) maximizes the batch's expected
        // published tokens per second of estimated round time over arms [0, ceiling].
        k = choose_arm(lanes, std::span<const std::int64_t>(draft_room).first(lanes.size()));
    } else if (!any_room) {
#endif
        // Table, fixed and forced arms retain their proposal width until every row is root-only;
        // output clipping alone must not change a symmetric proposal's width.
        k = 0;
    }
#if NINFER_QWEN4_LEAF_EXPERT_HELPER
    else if (dflash_ && speculative_options_.adaptive_draft && !forced_adaptive_arm_) {
        k = picker_prior::primary_arm(lanes.size(), k);
    }
#endif
    // Every row drafts the shared width its room allows: the round's dense and attention work
    // covers K + 1 columns per row regardless, and a row's unverified columns would save only
    // their routed-expert work.
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        pending_extents_[row] =
            static_cast<std::int32_t>(std::min<std::int64_t>(k, draft_room[row]));
#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
        if (speculation_log_ && online_picker) {
            const auto& evidence = state_.dflash_lane(lanes[row]).adaptive;
            pending_predicted_[row] =
                runtime::chain_row_yield(evidence, static_cast<std::uint32_t>(k),
                                         pending_caps_[row])
                    .tokens;
            pending_first_hop_[row] = runtime::chain_first_hop(evidence);
        }
#endif
    }
    pending_k_           = k;
    pending_speculative_ = dflash_ != nullptr;
    if (dflash_ == nullptr) {
        decode(lanes, anchors, std::span<std::int32_t>(ordinary_tokens_).first(lanes.size()),
               logprobs == RoundLogprobs::Report
                   ? std::span<float>(ordinary_logprobs_).first(lanes.size())
                   : std::span<float>{},
               logprobs == RoundLogprobs::Report
                   ? std::span<TokenId>(ordinary_top_ids_).first(lanes.size() * kTopLogprobs)
                   : std::span<TokenId>{},
               logprobs == RoundLogprobs::Report
                   ? std::span<float>(ordinary_top_logprobs_).first(lanes.size() * kTopLogprobs)
                   : std::span<float>{});
        std::fill_n(ordinary_counts_.begin(), lanes.size(), 1);
        std::fill_n(ordinary_accepted_.begin(), lanes.size(), 0);
        pending_round_ = {
            .width    = 1,
            .tokens   = std::span<const std::int32_t>(ordinary_tokens_).first(lanes.size()),
            .counts   = std::span<const std::int32_t>(ordinary_counts_).first(lanes.size()),
            .accepted = std::span<const std::int32_t>(ordinary_accepted_).first(lanes.size()),
            .logprobs = std::span<const float>(ordinary_logprobs_).first(lanes.size()),
            .top_ids =
                std::span<const TokenId>(ordinary_top_ids_).first(lanes.size() * kTopLogprobs),
            .top_logprobs =
                std::span<const float>(ordinary_top_logprobs_).first(lanes.size() * kTopLogprobs)};
    } else {
        try {
            upload_masks();
            pending_round_ = forward_.speculate(
                lanes, anchors,
                std::span<const ops::SamplingConfig>(round_sampling_).first(lanes.size()), k,
                std::span<const std::int32_t>(pending_extents_).first(lanes.size()), logprobs,
                std::span<const qwen3_6::OutputSession* const>(outputs).first(lanes.size()));
        } catch (...) {
#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
            // A failed round charges its work and teaches no acceptance.
            if (pending_chain_) {
                std::array<runtime::ChainOutcome<kDflashMaxK>, kMaxLanes> outcomes{};
                for (std::size_t row = 0; row < lanes.size(); ++row) {
                    outcomes[row].evidence = &state_.dflash_lane(lanes[row]).adaptive;
                }
                chain_.resolve(
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - round_started_)
                        .count(),
                    pending_timing_sample_,
                    std::span<const runtime::ChainOutcome<kDflashMaxK>>(outcomes).first(
                        lanes.size()));
                pending_chain_ = false;
            }
#endif
            throw;
        }
        for (const auto lane : lanes) { clear_allowed_tokens(lane); }
    }
    pending_batch_ = true;
    return pending_round_;
}

void Program::resolve_round(std::span<const std::int32_t> counts,
                            std::span<const std::uint64_t> request_ids) {
    if (!pending_batch_ || counts.size() != pending_round_.counts.size() ||
        (!request_ids.empty() && request_ids.size() != counts.size())) {
        throw std::logic_error("qwen4 resolution does not match its pending packet");
    }
    for (std::size_t row = 0; row < counts.size(); ++row) {
        if (counts[row] < 0 || counts[row] > pending_round_.counts[row]) {
            throw std::invalid_argument("qwen4 resolution exceeds its licensed packet");
        }
    }
#if !NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
    const bool online_picker = uses_online_draft_picker();
#endif
    if (pending_speculative_) {
        forward_.resolve_speculative(counts);
        // The round's timing settles with its resolution, after the commit is enqueued.
        last_round_ = {.gather_seconds = forward_.last_gather_seconds(),
                       .replay_ms      = forward_.last_replay_ms(),
                       .sides          = forward_.last_round_sides()};
        round_timing_.add(last_round_.sides);
#if !NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
        if (online_picker) {
            // Device time of the round's graphs, which is within 1% of its wall time at C1.
            const auto rows = static_cast<std::uint32_t>(counts.size());
            const auto arm  = static_cast<std::uint32_t>(pending_k_);
            float seconds   = last_round_.replay_ms / 1000.0F;
#    if NINFER_QWEN4_LEAF_EXPERT_HELPER
            if (pending_timing_sample_ == runtime::AdaptiveTimingSample::Clean && seconds > 0.0F) {
                const auto& misses = last_round_.sides.tail.misses;
                seconds            = adaptive_tail_.at(rows - 1U).normalize(
                    seconds, rows * (arm + 1U), misses[0] + misses[1],
                    picker_prior::kSecondsPerTailMiss, pending_incumbent_);
            }
#    endif
            runtime::adaptive_observe_round_time(adaptive_time_, rows, arm, seconds,
                                                 static_cast<std::uint32_t>(pending_length_),
                                                 pending_timing_sample_);
        }
#endif
#ifdef NINFER_QWEN4_EXPERT_HELPER
        if (movement_) { movement_->note_round(last_round_.sides); }
#endif
    }
    for (std::size_t row = 0; row < counts.size(); ++row) {
        if (!dflash_ || counts[row] == 0) { continue; }
        auto& stats             = open_control(pending_lanes_[row]).speculative;
        const auto extent       = pending_speculative_ ? pending_extents_[row] : 0;
        stats.live_draft_tokens = static_cast<std::uint32_t>(pending_k_);
        ++stats.rounds_per_draft[static_cast<std::size_t>(pending_k_)];
        if (extent == 0) {
            ++stats.fallback_steps;
        } else {
            ++stats.rounds;
            stats.drafted_tokens += static_cast<std::uint32_t>(extent);
            const auto accepted = std::min(pending_round_.accepted[row], counts[row]);
            stats.accepted_tokens += static_cast<std::uint32_t>(accepted);
            for (std::int32_t hop = 0; hop < accepted; ++hop) {
                ++stats.accepted_per_position[static_cast<std::size_t>(hop)];
            }
        }
#if !NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
        // A row that drafts nothing (K0, or no room) is recorded too: its round ages the content
        // evidence without a trial, so a request held at K0 by a run of rejections relaxes
        // toward the engine-global hazards and the picker retries a drafting arm. Matcher
        // licensing can truncate a device walk even when every licensed token is published;
        // such a prefix is not an acceptance observation.
        if (online_picker && pending_speculative_ &&
            (extent == 0 || counts[row] == pending_round_.raw_counts[row])) {
            const auto accepted = extent == 0 ? 0 : pending_round_.accepted[row];
            runtime::adaptive_record_round(
                state_.dflash_lane(pending_lanes_[row]).adaptive,
                static_cast<std::uint32_t>(accepted), static_cast<std::uint32_t>(extent),
                static_cast<std::uint32_t>(pending_k_), &adaptive_hops_, pending_role_);
        }
#endif
        const auto& config = round_sampling_[row];
        if (pending_speculative_ && pending_k_ > 0 && extent > 0 && config.p_less != 0 &&
            config.temperature > 0.0F && config.draft_temperature > 0.0F) {
            stats.p_less_draft_temperature = config.draft_temperature;
            if (!speculative_options_.dflash_p_less_draft_temperature) {
                auto& calibration   = state_.dflash_lane(pending_lanes_[row]);
                constexpr auto grid = ops::kPLessProposalCalibrationTemperatures;
                for (std::int32_t hop = 0; hop < extent; ++hop) {
                    for (std::size_t g = 0; g < grid.size(); ++g) {
                        const auto index = (row * static_cast<std::size_t>(pending_k_) +
                                            static_cast<std::size_t>(hop)) *
                                               grid.size() +
                                           g;
                        const auto value = pending_round_.calibration[index];
                        if (value < 0.0F) { continue; }
                        if (!std::isfinite(value) || value > 1.000001F) {
                            throw std::logic_error("qwen4 proposal calibration is invalid");
                        }
                        if (calibration.calibration_count[g] >= 256) {
                            calibration.calibration_count[g] /= 2;
                            calibration.calibration_sum[g] *= 0.5;
                        }
                        ++calibration.calibration_count[g];
                        calibration.calibration_sum[g] += value;
                    }
                }
                std::size_t best = 2; // The 0.4 prior until evidence separates the grid arms.
                const auto score = [&](std::size_t g) {
                    return (calibration.calibration_sum[g] + 16 * 0.65) /
                           (static_cast<double>(calibration.calibration_count[g]) + 16);
                };
                for (std::size_t g = 0; g < grid.size(); ++g) {
                    if (score(g) > score(best)) { best = g; }
                }
                calibration.draft_temperature = grid[best];
            }
        }
    }
#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
    // The round's service time ends with its settlement, before any trace formatting.
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - round_started_).count();
    if (pending_speculative_ && uses_online_draft_picker()) {
        // A truncated walk only ages the evidence. A forced arm teaches acceptance only.
        std::array<runtime::ChainOutcome<kDflashMaxK>, kMaxLanes> outcomes{};
        for (std::size_t row = 0; row < counts.size(); ++row) {
            outcomes[row] = {.evidence  = &state_.dflash_lane(pending_lanes_[row]).adaptive,
                             .extent    = static_cast<std::uint32_t>(pending_extents_[row]),
                             .depth     = static_cast<std::uint32_t>(pending_round_.accepted[row]),
                             .committed = counts[row] > 0,
                             .complete  = complete_walk(pending_round_, row, counts[row])};
        }
        const auto rows =
            std::span<const runtime::ChainOutcome<kDflashMaxK>>(outcomes).first(counts.size());
        if (pending_chain_) {
            chain_.resolve(seconds, pending_timing_sample_, rows);
        } else {
            chain_.learn(static_cast<std::uint32_t>(pending_k_), rows);
        }
    }
    if (speculation_log_ && pending_speculative_ && !request_ids.empty()) {
        log_chain_round(counts, request_ids, seconds);
    }
    pending_chain_ = false;
#else
    if (speculation_log_ && pending_speculative_ && !request_ids.empty()) {
        log_settled_round(counts, request_ids);
    }
#endif
    pending_batch_       = false;
    pending_speculative_ = false;
    write_route_profile();
}

#if !NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
void Program::log_settled_round(std::span<const std::int32_t> counts,
                                std::span<const std::uint64_t> request_ids) noexcept {
    // The lane rounds and the batch's timing record, submitted together.
    std::array<SpeculationLogRecord, kMaxLanes + 1> records;
    const auto batch          = ++logged_batch_;
    const auto k              = static_cast<std::size_t>(pending_k_);
    constexpr auto candidates = SpeculativeRows::kProposalCandidates;
    for (std::size_t row = 0; row < counts.size(); ++row) {
        const auto& config = round_sampling_[row];
        LoggedSpeculationRound item{.request     = request_ids[row],
                                    .batch       = batch,
                                    .concurrency = counts.size(),
                                    .helper      = helper_placement(),
                                    .k           = k,
                                    .extent      = pending_extents_[row],
                                    .accepted = std::min(pending_round_.accepted[row], counts[row]),
                                    .published = counts[row],
                                    .full_walk = counts[row] == pending_round_.raw_counts[row],
                                    .sampler =
                                        logged_sampler(config.temperature, config.p_less != 0),
                                    .prior_hazard_exposure = prior_hazard_exposure_[row]};
        for (std::size_t hop = 0; hop < k; ++hop) {
            const auto q =
                pending_round_.proposal_q.subspan((row * k + hop) * candidates, candidates);
            item.top1[hop] = *std::max_element(q.begin(), q.end());
        }
        records[row] = item;
    }
    const RoundSides& sides = last_round_.sides;
    std::uint64_t routes    = 0;
    for (const auto& ring : sides.packets) {
        for (const PacketCounts& packet : ring) { routes += packet.routes; }
    }
    records[counts.size()] =
        LoggedRoundTiming{.batch         = batch,
                          .concurrency   = counts.size(),
                          .k             = k,
                          .helper        = sides.helper,
                          .split         = sides.shape.split,
                          .valid         = sides.valid,
                          .explored      = pending_role_ != runtime::AdaptiveRoundRole::Selected,
                          .time_source   = pending_time_source_,
                          .replay_ms     = sides.replay_us * 1e-3,
                          .tail_misses   = sides.tail.misses[0] + sides.tail.misses[1],
                          .link_5090_mb  = sides.link_5090_bytes * 1e-6,
                          .wait_5090_ms  = sides.cuda_wait_us * 1e-3,
                          .busy_r9700_ms = sides.hip_busy_us * 1e-3,
                          .wait_r9700_ms = sides.hip_wait_us * 1e-3,
                          .lead_r9700_ms = sides.hip_lead_us * 1e-3,
                          .helper_routes = routes,
                          .link_r9700_mb = sides.link_r9700_bytes * 1e-6};
    speculation_log_->submit(std::span(records).first(counts.size() + 1));
}
#endif

void Program::note_lifecycle() {
#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS
    ++membership_;
    if (!chain_.pending()) { chain_.interrupt(); }
#endif
}

#if NINFER_QWEN4_LEAF_RESIDENT_EXPERTS

void Program::log_chain_round(std::span<const std::int32_t> counts,
                              std::span<const std::uint64_t> request_ids, double seconds) noexcept {
    std::array<runtime::ChainLogRecord, kMaxLanes + 1> records;
    const auto batch        = ++logged_batch_;
    const auto selection    = pending_chain_         ? runtime::ChainLogSelection::Adaptive
                              : forced_adaptive_arm_ ? runtime::ChainLogSelection::Forced
                                                     : runtime::ChainLogSelection::Fixed;
    const RoundSides& sides = last_round_.sides;
    runtime::ChainLogBatch item{
        .batch    = batch,
        .start_us = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(round_started_.time_since_epoch())
                .count()),
        .c          = static_cast<std::uint32_t>(counts.size()),
        .membership = membership_,
        .frontier   = pending_frontier_,
        .legal_max  = pending_legal_max_,
        .arm        = static_cast<std::uint32_t>(pending_k_),
        .selection  = selection,
        .timing     = pending_timing_sample_,
        .exchange   = pending_exchange_,
        .discarded  = std::ranges::none_of(counts, [](std::int32_t count) { return count > 0; }),
        .seconds    = seconds,
        .device_ms  = last_round_.replay_ms,
        .host_reads = sides.tail.misses[0] + sides.tail.misses[1]};
    if (pending_chain_) {
        const auto& trace     = chain_.trace();
        item.cell             = trace.cell;
        item.role             = trace.role;
        item.incumbent        = trace.incumbent;
        item.block            = trace.block;
        item.position         = trace.position;
        item.length           = trace.length;
        item.events           = trace.events;
        item.head_tail        = trace.head_tail;
        item.head_seconds     = trace.head_seconds;
        item.tail_seconds     = trace.tail_seconds;
        item.audit_credit     = trace.audit_credit;
        item.challenge_credit = trace.challenge_credit;
        static_assert(runtime::kChainLogMaxK >= kDflashMaxK);
        std::copy(trace.tokens.begin(), trace.tokens.end(), item.tokens.begin());
        std::copy(trace.seconds.begin(), trace.seconds.end(), item.arm_seconds.begin());
        std::copy(trace.sources.begin(), trace.sources.end(), item.sources.begin());
    }
    records[0] = item;
    for (std::size_t row = 0; row < counts.size(); ++row) {
        const auto& config = round_sampling_[row];
        const auto raw     = pending_round_.raw_counts[row];
        const auto depth   = pending_round_.accepted[row];
        const bool valid   = pending_round_.mask_valid[row] != 0;
        records[row + 1]   = runtime::ChainLogRow{
            .batch             = batch,
            .request           = request_ids[row],
            .row               = static_cast<std::uint32_t>(row),
            .law               = state_.dflash_lane(pending_lanes_[row]).adaptive.law,
            .temperature       = config.temperature,
            .draft_temperature = config.draft_temperature,
            .cap               = pending_caps_[row],
            .extent            = static_cast<std::uint32_t>(pending_extents_[row]),
            .depth             = static_cast<std::uint32_t>(depth),
            .raw_count         = static_cast<std::uint32_t>(raw),
            .licensed          = static_cast<std::uint32_t>(pending_round_.counts[row]),
            .published         = static_cast<std::uint32_t>(counts[row]),
            .mask_valid        = valid,
            .complete          = complete_walk(pending_round_, row, counts[row]),
            .predicted =
                selection == runtime::ChainLogSelection::Fixed ? 0.0 : pending_predicted_[row],
            .first_hop =
                selection == runtime::ChainLogSelection::Fixed ? 0.0 : pending_first_hop_[row]};
    }
    speculation_log_->submit(std::span(records).first(counts.size() + 1));
}
#endif
