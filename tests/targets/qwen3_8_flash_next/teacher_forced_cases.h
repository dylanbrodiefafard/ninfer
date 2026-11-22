// Included inside the real-artifact test's namespace after its numerical and Engine helpers.

// Positions compared per trajectory: the prefill distribution and the decode positions after it.
// Panel 0 (synthetic regression prompts) pools several prompt seeds at fewer positions each;
// panel 1 (natural prompts) runs one set at full depth.
constexpr std::size_t kTeacherPositions    = 49;
constexpr std::size_t kRegressionPositions = 25;
// Panel 0 seeds: the four lanes of seed s take prompt_tokens(kShortPrompt + 17 lane, s + lane).
constexpr std::array<std::uint32_t, 6> kRegressionSeeds{100, 200, 300, 400, 500, 600};

// Pooled bounds of one panel: KL and selected-token logprob gap statistics over every compared
// position of every trajectory, the pooled top-1 mismatch count, and per-trajectory bounds (a
// trajectory is one prompt's lane), which keep the pool from hiding one damaged lane.
struct TeacherCriterion {
    double mean_kl;
    double p95_kl;
    double maximum_kl;
    double mean_gap;
    double p95_gap;
    double maximum_gap;
    std::size_t mismatches;
    double trajectory_mean_kl;
    double trajectory_mean_gap;
    std::size_t trajectory_mismatches;
};

// B1 and B4 consume each B1 greedy trajectory, position 0 being the prefill distribution. Each
// bound is twice the extremum observed over the qualifying arithmetic profiles, rounded upward.
//   Panel 0, synthetic regression prompts: random-token prompts drive the model into low-margin
//     states where the B1/B4 arithmetic difference is amplified, and one prompt set's statistics
//     vary about tenfold between seeds, so the panel pools the six kRegressionSeeds sets (24
//     trajectories, 600 positions). Qualified on the RTX 5090 alone with BF16 and with FP32
//     per-route prefill contributions, pooled:
//       BF16: KL mean/p95/max .050676/.256528/1.613010; gap .111737/.473660/2.819140; top-1
//         mismatches 41/600; worst trajectory mean KL/gap .199701/.322806, 4/25 mismatches.
//       FP32: KL .064409/.322893/2.023610; gap .140500/.721426/2.864170; mismatches 55/600;
//         worst trajectory .271483/.373880, 7/25 mismatches.
//   Panel 1, natural prompts (one set of four, 196 positions), qualified on the RTX 5090 alone.
//     The prompts are 35-39 tokens, so their prefill runs the [16384,2560] GDN input projection
//     at 35-39 columns, whose route (64x64 GEMM or 40-column small-T MMA) sets the FP32
//     K-reduction association. The B1 and B4 decode routes are the same under both profiles
//     below, which differ only in the post-prefill states and hence in the B1 greedy
//     trajectories the panel compares.
//       64x64 GEMM prefill association (three profiles that differ only above 48 prefill
//         tokens; identical results):
//         KL .001456/.007106/.032054; gap .017395/.081709/.226830; mismatches 3/196, at most
//         1/49 per lane; per-lane means .003201/.036605.
//       Small-T MMA prefill association: KL .001639/.006436/.068282; gap .015735/.065315/
//         .310341; mismatches 2/196, at most 1/49 per lane; per-lane means .001848/.021543.
// The fixture executes only the resident Ops.
constexpr std::array<TeacherCriterion, 2> kTeacherCriteria{{
    {.mean_kl               = .13,
     .p95_kl                = .65,
     .maximum_kl            = 4.1,
     .mean_gap              = .29,
     .p95_gap               = 1.45,
     .maximum_gap           = 5.8,
     .mismatches            = 110,
     .trajectory_mean_kl    = .55,
     .trajectory_mean_gap   = .75,
     .trajectory_mismatches = 14},
    {.mean_kl               = .0033,
     .p95_kl                = .015,
     .maximum_kl            = .14,
     .mean_gap              = .035,
     .p95_gap               = .17,
     .maximum_gap           = .63,
     .mismatches            = 6,
     .trajectory_mean_kl    = .0065,
     .trajectory_mean_gap   = .075,
     .trajectory_mismatches = 2},
}};

// Bounds of the Engine-history replay (the four 48-token answers one C=4 Engine batch gives the
// seed-100 synthetic prompts, replayed B1 on the Program; 192 positions, 48 per lane), each twice
// the extremum measured for its mode, rounded upward.
//   Primary only: the qualification extrema of single-set regression-prompt teacher forcing,
//     selected-token gap mean .100668 and 10 top-1 mismatches overall, per lane gap .210797 and 6
//     mismatches.
//   R9700 helper: the Engine's decode routes run on the helper or, through mirrors that follow
//     prior traffic, on the primary, at a fixed-pool placement that the Engine's KV capacity and
//     graph set move, so its histories differ from the Program's arithmetic more than B4 from B1.
//     Measured over four Engine placements (11308, 11516, 11619 and 11724 fixed records, from
//     KV capacities 121000, 81000, 61000 and 41000 tokens with 128 MiB of helper runtime headroom;
//     the 32 MiB headroom gives the test's 41000 tokens about 48 more) times the six
//     kRegressionSeeds sets, 24 batches: at most 29/192 top-1 mismatches (seed 100: 19 to 26)
//     and selected gap mean .270783 per batch, at most 14/48 mismatches and gap .568346 per lane.
// A replay that consumes another lane's history, or a state corrupted after prefill, disagrees at
// most positions by several nats: above every bound without the helper, and above the helper's
// gap bounds, which carry the check where 28/48 mismatches would admit a damaged lane. Smaller
// arithmetic differences are the teacher-forced panels' to bound. With the helper the per-lane
// bound (mismatches scaled to length) also holds the B1 histories of repeated requests: 32-token
// answers to 21000-token prompts, 16 and 8 tokens around a 40000-token interrupted prefill, and a
// 48-token answer after cancellations, replayed against a Program whose mirror set differs.
// Observed at the 11727-record placement: selected gap at most .122790 per history and at most
// 4/32 top-1 mismatches, against bounds of 1.14 and 19/32, 10/16, 5/8, 28/48.
struct ReplayCriterion {
    double mean_gap;
    std::size_t mismatches;
    double lane_mean_gap;
    std::size_t lane_mismatches;
};

constexpr ReplayCriterion kPrimaryReplayCriterion{
    .mean_gap = .21, .mismatches = 20, .lane_mean_gap = .43, .lane_mismatches = 12};
constexpr ReplayCriterion kHelperReplayCriterion{
    .mean_gap = .55, .mismatches = 58, .lane_mean_gap = 1.14, .lane_mismatches = 28};

struct TeacherErrors {
    std::vector<double> kl;
    std::vector<double> gap;
    std::size_t mismatches = 0;
    double sum_kl          = 0.0;
    double sum_gap         = 0.0;

    void add(const DistributionDifference& difference, double selected_gap) {
        require(std::isfinite(difference.kl) && difference.kl >= -1e-10 &&
                    std::isfinite(selected_gap),
                "invalid teacher-forced distribution metrics");
        kl.push_back(std::max(0.0, difference.kl));
        gap.push_back(selected_gap);
        sum_kl += kl.back();
        sum_gap += selected_gap;
        mismatches += difference.top1_equal ? 0U : 1U;
    }

    void append(const TeacherErrors& other) {
        kl.insert(kl.end(), other.kl.begin(), other.kl.end());
        gap.insert(gap.end(), other.gap.begin(), other.gap.end());
        mismatches += other.mismatches;
        sum_kl += other.sum_kl;
        sum_gap += other.sum_gap;
    }

    [[nodiscard]] double mean_kl() const { return sum_kl / static_cast<double>(kl.size()); }

    [[nodiscard]] double mean_gap() const { return sum_gap / static_cast<double>(gap.size()); }
};

// Linear interpolation matches the qualification's percentile definition.
double teacher_p95(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const double position = .95 * static_cast<double>(values.size() - 1);
    const auto lower      = static_cast<std::size_t>(position);
    const double fraction = position - static_cast<double>(lower);
    return values[lower] +
           fraction * (values[std::min(lower + 1, values.size() - 1)] - values[lower]);
}

// Checks a panel's pooled errors and each trajectory's against the criterion.
void require_teacher_errors(const TeacherErrors& errors,
                            std::span<const TeacherErrors> trajectories,
                            const TeacherCriterion& criterion, const std::string& label) {
    double worst_kl          = 0.0;
    double worst_gap         = 0.0;
    std::size_t worst_misses = 0;
    for (const auto& trajectory : trajectories) {
        worst_kl     = std::max(worst_kl, trajectory.mean_kl());
        worst_gap    = std::max(worst_gap, trajectory.mean_gap());
        worst_misses = std::max(worst_misses, trajectory.mismatches);
    }
    std::cout << label << ": KL mean/p95/max " << errors.mean_kl() << '/' << teacher_p95(errors.kl)
              << '/' << *std::max_element(errors.kl.begin(), errors.kl.end()) << "; selected gap "
              << errors.mean_gap() << '/' << teacher_p95(errors.gap) << '/'
              << *std::max_element(errors.gap.begin(), errors.gap.end()) << "; top1 "
              << errors.kl.size() - errors.mismatches << '/' << errors.kl.size()
              << "; worst trajectory mean KL/gap " << worst_kl << '/' << worst_gap
              << ", mismatches " << worst_misses << '\n';
    require(errors.mean_kl() <= criterion.mean_kl && teacher_p95(errors.kl) <= criterion.p95_kl &&
                *std::max_element(errors.kl.begin(), errors.kl.end()) <= criterion.maximum_kl,
            label + ": conditional KL exceeds its numerical envelope");
    require(errors.mean_gap() <= criterion.mean_gap &&
                teacher_p95(errors.gap) <= criterion.p95_gap &&
                *std::max_element(errors.gap.begin(), errors.gap.end()) <= criterion.maximum_gap,
            label + ": selected-token logprob gap exceeds its numerical envelope");
    require(errors.mismatches <= criterion.mismatches, label + ": conditional top-1 agreement");
    for (std::size_t index = 0; index < trajectories.size(); ++index) {
        const auto& trajectory = trajectories[index];
        require(trajectory.mean_kl() <= criterion.trajectory_mean_kl &&
                    trajectory.mean_gap() <= criterion.trajectory_mean_gap &&
                    trajectory.mismatches <= criterion.trajectory_mismatches,
                label + ": trajectory " + std::to_string(index) +
                    " exceeds its numerical envelope");
    }
}

fn::Lane teacher_prefill(fn::Program& program, const Tokens& prompt, ninfer::TokenId& first) {
    const auto reservation = program.open_lane(static_cast<std::int64_t>(prompt.size()) +
                                                   static_cast<std::int64_t>(kTeacherPositions) - 1,
                                               fn::LaneSampling{});
    if (!reservation.has_value()) { throw std::runtime_error("teacher lane reservation failed"); }
    const fn::Lane lane = reservation.value();
    std::span<const ninfer::TokenId> remaining(prompt);
    while (!remaining.empty()) {
        const auto step = program.prefill_step(lane, remaining);
        remaining       = remaining.subspan(static_cast<std::size_t>(step.consumed));
        if (step.complete) { first = step.next_token; }
    }
    return lane;
}

// Selected-token errors of one published Engine history replayed B1 on the Program.
struct ReplayErrors {
    double gap_sum         = 0.0;
    std::size_t mismatches = 0;
    std::size_t positions  = 0;

    [[nodiscard]] double mean_gap() const { return gap_sum / static_cast<double>(positions); }
};

// Replaying the Engine's published history, rather than another free-running answer, checks
// request-to-lane publication and state routing after prefill without amplifying a near-tie.
// Position 0 is the prefill distribution; each later position first decodes the published token
// before it.
ReplayErrors replay_engine_history(fn::Program& program, const EngineObservation& observation) {
    require(!observation.tokens.empty() && observation.tokens.size() <= kTeacherPositions &&
                observation.selected_logprobs.size() == observation.tokens.size(),
            "Engine replay lost its token-aligned observations");
    ninfer::TokenId ignored_first = -1;
    const auto lane               = teacher_prefill(program, observation.prompt, ignored_first);
    ReplayErrors errors;
    for (std::size_t position = 0; position < observation.tokens.size(); ++position) {
        if (position != 0) {
            const std::array lanes{lane};
            const std::array anchors{observation.tokens[position - 1]};
            std::array<ninfer::TokenId, 1> ignored{};
            program.decode(lanes, anchors, ignored);
        }
        const auto reference = logits(program, lane);
        const auto summary   = summarize_logits(reference);
        const auto token     = observation.tokens[position];
        require(token >= 0 && token < fn::kTokenDomain, "Engine replay token domain");
        const auto selected           = static_cast<std::size_t>(token);
        const double expected_logprob = bf16(reference[selected]) - summary.log_normalizer;
        const double gap = std::abs(expected_logprob - observation.selected_logprobs[position]);
        require(std::isfinite(gap), "nonfinite Engine replay logprob");
        errors.gap_sum += gap;
        errors.mismatches += summary.top1 == selected ? 0U : 1U;
        ++errors.positions;
    }
    program.close_lane(lane);
    return errors;
}

void require_engine_batch_replay(fn::Program& program, const EngineBatch& observations,
                                 const ReplayCriterion& criterion) {
    ReplayErrors total;
    for (std::size_t row = 0; row < observations.size(); ++row) {
        require(observations[row].tokens.size() == kShortOutputs,
                "Engine batch replay needs every lane's full answer");
        const auto errors = replay_engine_history(program, observations[row]);
        std::cout << "Engine teacher replay lane " << row << ": mean selected gap "
                  << errors.mean_gap() << "; top1 " << errors.positions - errors.mismatches << '/'
                  << errors.positions << '\n';
        require(errors.mean_gap() <= criterion.lane_mean_gap &&
                    errors.mismatches <= criterion.lane_mismatches,
                "Engine lane " + std::to_string(row) + " failed independent-history replay");
        total.gap_sum += errors.gap_sum;
        total.mismatches += errors.mismatches;
        total.positions += errors.positions;
    }
    require(total.mean_gap() <= criterion.mean_gap && total.mismatches <= criterion.mismatches,
            "Engine batch failed independent-history replay");
}

// Repeated requests under the helper (RepeatCriterion::HistoryReplay). Each history is held to the
// per-lane bound: the same mean selected-token gap, and the lane's top-1 mismatch rate over its
// kShortOutputs positions applied to the history's own length (rounded up).
void require_engine_history_replays(fn::Program& program, std::span<const EngineHistory> histories,
                                    const ReplayCriterion& criterion) {
    for (const auto& history : histories) {
        const auto errors = replay_engine_history(program, history.observation);
        const std::size_t allowed =
            (criterion.lane_mismatches * errors.positions + kShortOutputs - 1) / kShortOutputs;
        std::cout << "Engine history replay, " << history.label << ": mean selected gap "
                  << errors.mean_gap() << "; top1 " << errors.positions - errors.mismatches << '/'
                  << errors.positions << '\n';
        require(errors.mean_gap() <= criterion.lane_mean_gap && errors.mismatches <= allowed,
                history.label + " failed independent-history replay");
    }
}

// Teacher-forces one set of four prompts at `positions` positions: each prompt's B1 greedy
// trajectory first runs alone, then all four run as one B4 batch on the same B1 histories, and
// every position's B4 distribution is compared with B1's. Adds every position to `errors` and
// appends one TeacherErrors per prompt to `trajectories`.
void teacher_panel(fn::Program& program, const std::array<Tokens, kLanes>& prompts,
                   std::size_t positions, TeacherErrors& errors,
                   std::vector<TeacherErrors>& trajectories) {
    struct SoloTrace {
        std::vector<ninfer::TokenId> tokens;
        std::vector<std::uint16_t> logits;
    };

    const auto vocab = static_cast<std::size_t>(fn::kTokenDomain);
    std::array<SoloTrace, kLanes> solo;
    for (std::size_t row = 0; row < kLanes; ++row) {
        auto& trace = solo[row];
        trace.tokens.resize(positions);
        trace.logits.resize(positions * vocab);
        const auto lane    = teacher_prefill(program, prompts[row], trace.tokens[0]);
        const auto capture = [&](std::size_t position) {
            CUDA_CHECK(cudaMemcpy(trace.logits.data() + position * vocab,
                                  program.state().tail_logits(lane).data,
                                  vocab * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
        };
        capture(0);
        for (std::size_t position = 1; position < positions; ++position) {
            const std::array lanes{lane};
            const std::array anchors{trace.tokens[position - 1]};
            std::array<ninfer::TokenId, 1> next{};
            program.decode(lanes, anchors, next);
            trace.tokens[position] = next[0];
            capture(position);
        }
        program.close_lane(lane);
    }
    std::array<fn::Lane, kLanes> lanes{};
    for (std::size_t row = 0; row < kLanes; ++row) {
        ninfer::TokenId first = -1;
        lanes[row]            = teacher_prefill(program, prompts[row], first);
        require(first == solo[row].tokens[0], "teacher-forced first tokens differ");
    }
    std::array<TeacherErrors, kLanes> per_lane;
    for (std::size_t position = 0; position < positions; ++position) {
        if (position != 0) {
            std::array<ninfer::TokenId, kLanes> anchors{}, ignored{};
            // Every lane stays busy on its own B1 history. B4 choices never feed back.
            // Greedy sampling has no penalties, so its token counters cannot affect logits.
            for (std::size_t row = 0; row < kLanes; ++row) {
                anchors[row] = solo[row].tokens[position - 1];
            }
            program.decode(lanes, anchors, ignored);
        }
        for (std::size_t row = 0; row < kLanes; ++row) {
            const auto batch      = logits(program, lanes[row]);
            const auto reference  = std::span(solo[row].logits).subspan(position * vocab, vocab);
            const auto difference = distribution_difference(batch, reference);
            require(solo[row].tokens[position] >= 0 &&
                        solo[row].tokens[position] < fn::kTokenDomain,
                    "teacher-forced selected token is outside the vocabulary");
            const auto selected = static_cast<std::size_t>(solo[row].tokens[position]);
            const double gap    = std::abs(static_cast<double>(bf16(reference[selected])) -
                                           bf16(batch[selected]) - difference.log_normalizer_delta);
            errors.add(difference, gap);
            per_lane[row].add(difference, gap);
        }
    }
    for (std::size_t row = 0; row < kLanes; ++row) {
        program.close_lane(lanes[row]);
        trajectories.push_back(std::move(per_lane[row]));
    }
}

void cross_batch_teacher_forcing(const Inputs& inputs, const EngineBatch& observations,
                                 std::span<const EngineHistory> histories) {
    ninfer::DeviceContext device(0);
    const ninfer::artifact::Reader reader(inputs.artifact);
    const fn::LoadedModel model(reader, device);
    fn::ProgramOptions options;
    options.ngram_table        = inputs.ngram_table;
    options.context_tokens     = kEngineContext;
    options.kv_capacity_tokens = kEngineKvTokens;
    options.lanes              = static_cast<std::int32_t>(kLanes);
    options.expert_helper_pci  = inputs.expert_helper_pci;
    fn::Program program(model, options, device);

    {
        TeacherErrors pooled;
        std::vector<TeacherErrors> trajectories;
        for (const std::uint32_t seed : kRegressionSeeds) {
            std::array<Tokens, kLanes> prompts;
            for (std::uint32_t row = 0; row < kLanes; ++row) {
                prompts[row] = prompt_tokens(kShortPrompt + 17 * row, seed + row);
            }
            TeacherErrors seed_errors;
            std::vector<TeacherErrors> seed_trajectories;
            teacher_panel(program, prompts, kRegressionPositions, seed_errors, seed_trajectories);
            std::cout << "teacher-forced B1/B4 panel 0 seed " << seed << ": KL mean/p95/max "
                      << seed_errors.mean_kl() << '/' << teacher_p95(seed_errors.kl) << '/'
                      << *std::max_element(seed_errors.kl.begin(), seed_errors.kl.end())
                      << "; top1 " << seed_errors.kl.size() - seed_errors.mismatches << '/'
                      << seed_errors.kl.size() << '\n';
            pooled.append(seed_errors);
            for (auto& trajectory : seed_trajectories) {
                trajectories.push_back(std::move(trajectory));
            }
        }
        require_teacher_errors(pooled, trajectories, kTeacherCriteria[0],
                               "teacher-forced B1/B4 panel 0 (pooled)");
    }

    auto frontend = fn::Package::make_frontend(model);
    constexpr std::array<const char*, kLanes> text{
        "Explain how a hash table resolves collisions. Compare separate chaining with open "
        "addressing, and give a small concrete example of each.",
        "Write a C++ function that merges two sorted integer arrays. Explain the loop invariant "
        "and the time and space complexity.",
        "Describe how the water cycle connects evaporation, condensation, precipitation and "
        "groundwater. Explain what changes during a drought.",
        "Plan a three-day visit to a coastal town using public transport. Include indoor "
        "alternatives for rainy weather and explain how to keep costs low."};
    std::array<Tokens, kLanes> natural;
    for (std::size_t row = 0; row < kLanes; ++row) {
        ninfer::PromptInput input;
        input.options.enable_thinking = false;
        input.messages = {ninfer::ChatMessage{.role  = ninfer::ChatRole::User,
                                              .parts = {ninfer::MessagePart{.text = text[row]}}}};
        const auto prepared = frontend.prepare(std::move(input));
        natural[row] = ninfer::targets::qwen3_6::PreparedPromptAccess::view(prepared).token_ids;
    }
    {
        TeacherErrors pooled;
        std::vector<TeacherErrors> trajectories;
        teacher_panel(program, natural, kTeacherPositions, pooled, trajectories);
        require_teacher_errors(pooled, trajectories, kTeacherCriteria[1],
                               "teacher-forced B1/B4 panel 1");
    }
    const auto& replay =
        inputs.expert_helper_pci.has_value() ? kHelperReplayCriterion : kPrimaryReplayCriterion;
    require_engine_batch_replay(program, observations, replay);
    require_engine_history_replays(program, histories, replay);
}
