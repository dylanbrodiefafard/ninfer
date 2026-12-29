// A prefill step beside decode rounds on both cards and the real artifact: the results are those of
// the same calls one after another, and how much time the overlap saves.
//
// One lane appends steps of 4,096 tokens of natural text (Program::start_prefill_step) while 4, 12
// or all other lanes run speculative rounds of one draft. Both start from the lane states of the
// same calls made alone, and must repeat them bit for bit: the prefill lane's continuation image,
// and every round's tokens, counts and log probabilities. No record of the helper has a second copy
// in host RAM here. Mirrors would follow the traffic before a round, and a round's sums round
// differently on the two cards; without them the split between the cards is always the same.
//
// Last, a lane whose prefill holds the cache's staging slots closes while another lane's step uses
// them beside rounds; that step's result must not change either. And a lane that decoded in the
// round just resolved starts a prefill step while the round's GDP fold is held (fold_hold.h): the
// step waits for the fold.
//
// This runs once for every entry of kSettings. The results are compared within one Program: the
// experts' homes, and with them the last bits, can differ between two.
//
// Score = mixed prefill rate / prefill rate alone + mixed round rate / round rate alone; taking
// turns gives 1. The rates alone are those of a Program without overlap, whose one Forward and
// stream priorities a server that takes turns has. The gain is that of a server that runs
// kRoundsPerStep rounds for every prefill step: its time for both in turn over its time with the
// overlap, where rounds left after the step run alone. They are printed, not judged.
//
// With --widths it measures instead from which suffix length a step should run beside rounds: one
// Program as the server's, suffixes of kWidths tokens on a chat of 20,480 tokens, each alone, while
// the rounds wait, and beside the rounds of 4, 8, 12 and all other lanes. A second pass for 4 and
// 12 lanes leaves the expert cache only the KV extents that it keeps on a server full of chats. The
// results are compared, too. --widths-check only compares, for 4 lanes: every step alone twice and
// beside rounds twice, and says which part of a result differs.
//
// With --mirrors it runs rounds and prefill steps while the expert cache takes mirrors of any of
// the helper's records from its bank (ProgramOptions::mirror_any_expert). The prefill reads no
// mirror and must repeat its result bit for bit, and the mirrors must hold the artifact's bytes.
// The rounds' last bits follow the mirrors, so their agreement is printed, not judged.
//
// With --stress, greedy lanes go through what a server's chats do to a prefill step, twice from the
// same start: with every step and round alone, then with every step beside the rounds of all other
// lanes. The cases are those of kStressCases: turns of 64 to 200 tokens, prompts of more than kStep
// tokens, whose wide steps stage tail experts, a chat that goes on in its lane while the fold of
// its last round is held, a step that is cancelled and one whose lane closes while it runs, and a
// lane that closes while another lane's step reads the staging slots it holds. Each case's round
// tokens, draft counts, log probabilities, first tokens and continuation images must be the same
// in both passes. Both passes make the same calls with the same lanes in every round, so only the
// overlap differs between them.
//
// With --kv-pressure, mirrors of any expert fill the KV extents that no lane reserves. The decoding
// lanes then take those extents back one output window at a time, the last kSteps of them asked
// for while a prefill step is open: resize_lane waits for that step before it takes an extent.
// They then give some back, which runs beside the open step. No call may fail, the prefill must
// repeat the result it has alone, and the mirrors and the helper's masks must agree throughout.
//
// The Program has 16 lanes, those of the recorded measurements; a second build of this file defines
// NINFER_OVERLAP_LANES for the widest Program.
//
// Exit 77 unless NINFER_MISTRAL5_NANO_WEIGHTS and NINFER_MISTRAL5_NANO_HELPER_PCI are set.

#include "targets/mistral5/impl/runtime/program.h"

#include NINFER_MISTRAL5_LEAF_MODEL

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "targets/mistral5_nano/fold_hold.h"
#include "targets/mistral5_nano/record_reader.h"
#include "targets/qwen3_6/impl/frontend/tokenizer.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace nano = ninfer::targets::mistral5_nano;
using Clock    = std::chrono::steady_clock;
using Tokens   = std::vector<std::int32_t>;

constexpr std::int32_t kStep         = 4096;
constexpr std::int32_t kSteps        = 8;         // of one measured prefill
constexpr std::int32_t kPrefillStart = 2 * kStep; // tokens in the prefill's lane before it
constexpr std::int32_t kDecodeStart  = kStep;
constexpr std::int32_t kDecodeRoom   = 3 * kStep;
#ifdef NINFER_OVERLAP_LANES
constexpr std::int32_t kLanes = NINFER_OVERLAP_LANES;
#else
constexpr std::int32_t kLanes = 16;
#endif
static_assert(kLanes <= nano::kMaxLanes);
constexpr std::int32_t kDecodeLanes     = kLanes - 1;
constexpr std::int32_t kDrafts          = 1;
constexpr std::int32_t kMaxRounds       = kDecodeRoom / (kDrafts + 1) - 1; // the lanes' room
constexpr std::int32_t kReferenceRounds = 400;
constexpr double kRoundsPerStep         = 12.0; // the server's --mixed-forward-rounds

struct Setting {
    std::uint32_t sms;   // of the prefill on the RTX 5090, 0 for all
    bool prefill_yields; // to the rounds on the R9700 (ProgramOptions::helper_prefill_yields)
};

constexpr std::array kSettings = {Setting{.sms = 0, .prefill_yields = true},
                                  Setting{.sms = 0, .prefill_yields = false},
                                  Setting{.sms = 136, .prefill_yields = true}};

// As on a server, part of the experts are at home in host RAM only, and the expert cache has slots
// in KV extents that no lane reserves, enough for all of them. In the last comparison the decoding
// lanes reserve those extents, so that the rounds copy experts from host RAM on demand.
constexpr std::int32_t kExtentTokens =
    static_cast<std::int32_t>(nano::KvExtents::kExtentPages) * ninfer::ops::kDsaPageTokens;
constexpr std::int32_t kIdleExtentsPerLane = 2;
constexpr std::int64_t kIdleKvTokens =
    std::int64_t{kDecodeLanes} * kIdleExtentsPerLane * kExtentTokens;
// Device memory left to nobody, which moves about 1,900 more experts to host RAM.
constexpr std::size_t kUnusedBytes = std::size_t{6} << 30;
constexpr std::array<std::int32_t, 3> kRows{4, 12, kDecodeLanes};

// What the lanes hold before a measurement and how much room they have.
struct Layout {
    std::int32_t prefill_start; // tokens in the prefill's lane
    std::int32_t prompt_tokens; // text for its steps, which is also its room
};

constexpr Layout kStepsLayout{.prefill_start = kPrefillStart, .prompt_tokens = kSteps * kStep + 1};

struct Start {
    std::vector<nano::Lane> lanes; // the decoding ones, then the prefill's
    std::vector<Tokens> prefixes;
    std::vector<std::unique_ptr<ninfer::PinnedHostBuffer>> images;
    // The measured prefill's text. With kStepsLayout it is one token longer than the steps, so
    // that none of them ends the prompt.
    Tokens prompt;
};

struct Rounds {
    std::vector<std::int32_t> tokens;
    std::vector<std::int32_t> counts;
    std::vector<float> logprobs;
    std::int64_t finished = 0;
    double seconds        = 0.0; // until the last finished one ended
};

struct Prefill {
    std::vector<std::byte> image;
    double seconds = 0.0;
};

// Seconds of a prefill step and of a round, per entry of kRows, without overlap.
struct Turns {
    double step = 0.0;
    std::array<double, kRows.size()> round{};
};

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

Tokens natural_text(const nano::LoadedModel& model) {
    std::string text;
    for (const char* name : {"/docs/maintainer/concurrent-inference-architecture.md",
                             "/docs/serving.md", "/docs/cli.md"}) {
        std::ifstream file(std::string(NINFER_SOURCE_DIR) + name);
        text.append(std::istreambuf_iterator<char>(file), {});
    }
    const ninfer::targets::qwen3_6::frontend_internal::Tokenizer tokenizer(
        ninfer::targets::qwen3_6::frontend_internal::TekkenResources{
            .tekken_json = model.frontend_resources().tekken_json});
    const std::vector<int> ids = tokenizer.encode(text);
    return {ids.begin(), ids.end()};
}

nano::LaneSampling sampling(std::size_t row) {
    nano::LaneSampling law;
    law.temperature = 1.5F;
    law.p_less      = true;
    law.seed        = row;
    return law;
}

void append(nano::Program& program, nano::Lane lane, std::span<const std::int32_t> tokens) {
    for (std::size_t begin = 0; begin < tokens.size();) {
        // The limit leaves a token behind, so the step never samples.
        const Tokens rest = [&] {
            Tokens all(tokens.begin() + static_cast<std::ptrdiff_t>(begin), tokens.end());
            all.push_back(tokens.front());
            return all;
        }();
        const auto limit =
            static_cast<std::int32_t>(std::min(tokens.size() - begin, std::size_t{kStep}));
        begin += static_cast<std::size_t>(
            program.prefill_step(lane, rest, limit, nano::PrefillTail::Capture).consumed);
    }
}

Start make_start(nano::Program& program, const Tokens& text, const Layout& layout,
                 cudaStream_t stream) {
    const auto needed = static_cast<std::size_t>(layout.prefill_start + layout.prompt_tokens);
    if (text.size() < needed + std::size_t{kDecodeLanes} * 512) {
        throw std::runtime_error("the documentation text is too short");
    }
    Start start;
    for (std::int32_t row = 0; row <= kDecodeLanes; ++row) {
        const bool decodes       = row < kDecodeLanes;
        const auto r             = static_cast<std::size_t>(row);
        const auto first         = text.begin() + (decodes ? row * std::ptrdiff_t{512} : 0);
        const std::int32_t count = decodes ? kDecodeStart : layout.prefill_start;
        const auto lane =
            program.open_lane(count + (decodes ? kDecodeRoom : layout.prompt_tokens), sampling(r));
        if (!lane) { throw std::runtime_error("no lane"); }
        start.lanes.push_back(*lane);
        start.prefixes.emplace_back(first, first + count);
        append(program, *lane, start.prefixes.back());
        start.images.push_back(
            std::make_unique<ninfer::PinnedHostBuffer>(program.state().continuation_bytes()));
        program.state().pack_continuation(*lane, start.images.back()->data(), stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    start.prompt.assign(text.begin() + layout.prefill_start,
                        text.begin() + static_cast<std::ptrdiff_t>(needed));
    return start;
}

// A row's sampling law.
using Law = nano::LaneSampling (*)(std::size_t row);

// Puts every lane back to its start; returns the first `rows` lanes' first sampled tokens.
Tokens restore(nano::Program& program, const Start& start, std::int32_t rows, Law law = sampling) {
    Tokens anchors;
    for (std::size_t row = 0; row < start.lanes.size(); ++row) {
        const nano::Lane lane = start.lanes[row];
        program.reuse_lane(lane, program.state().reserved_tokens(lane), start.prefixes[row],
                           law(row), start.images[row]->data());
        if (row < static_cast<std::size_t>(rows)) {
            anchors.push_back(program.finish_prompt(lane).next_token);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    return anchors;
}

// Whether background copies may fill the cache beside a round.
enum class Refill : std::uint8_t { Allow, Hold };

// `before_resolve` runs between the round and its resolution.
void run_round(nano::Program& program, std::span<const nano::Lane> lanes, Tokens& anchors,
               Rounds& log, Refill refill = Refill::Allow,
               const std::function<void()>& before_resolve = {}) {
    static_cast<void>(program.service_expert_refill(refill == Refill::Allow));
    const std::vector<std::uint32_t> limits(lanes.size(), kDrafts + 1);
    const nano::RoundRows packet =
        program.decode_round(lanes, anchors, limits, nano::RoundLogprobs::Report);
    const Tokens counts(packet.counts.begin(), packet.counts.end());
    const auto width = static_cast<std::size_t>(packet.width);
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const auto count = static_cast<std::size_t>(counts[row]);
        for (std::size_t column = 0; column < count; ++column) {
            log.tokens.push_back(packet.tokens[row * width + column]);
            log.logprobs.push_back(packet.logprobs[row * width + column]);
        }
        anchors[row] = packet.tokens[row * width + count - 1];
    }
    log.counts.insert(log.counts.end(), counts.begin(), counts.end());
    if (before_resolve) { before_resolve(); }
    program.resolve_round(counts);
}

std::vector<std::byte> image_of(nano::Program& program, nano::Lane lane, cudaStream_t stream) {
    const ninfer::PinnedHostBuffer image(program.state().continuation_bytes());
    program.state().pack_continuation(lane, image.data(), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto* const bytes = static_cast<const std::byte*>(image.data());
    return {bytes, bytes + image.size()};
}

std::span<const std::int32_t> step_text(const Start& start, std::int32_t step) {
    return std::span(start.prompt).subspan(static_cast<std::size_t>(step) * kStep);
}

template <class T>
bool same_beginning(const std::vector<T>& a, const std::vector<T>& b) {
    const std::size_t n = std::min(a.size(), b.size());
    return n > 0 && std::memcmp(a.data(), b.data(), n * sizeof(T)) == 0;
}

Prefill prefill_alone(nano::Program& program, const Start& start, cudaStream_t stream) {
    static_cast<void>(restore(program, start, 0));
    Prefill result;
    const nano::Lane lane = start.lanes.back();
    const auto begun      = Clock::now();
    for (std::int32_t step = 0; step < kSteps; ++step) {
        static_cast<void>(
            program.prefill_step(lane, step_text(start, step), kStep, nano::PrefillTail::Capture));
    }
    result.seconds = seconds_since(begun);
    result.image   = image_of(program, lane, stream);
    return result;
}

Rounds rounds_alone(nano::Program& program, const Start& start, std::int32_t rows) {
    Tokens anchors   = restore(program, start, rows);
    const auto lanes = std::span(start.lanes).first(static_cast<std::size_t>(rows));
    Rounds log;
    const auto begun = Clock::now();
    for (; log.finished < kReferenceRounds; ++log.finished) {
        run_round(program, lanes, anchors, log);
    }
    log.seconds = seconds_since(begun);
    return log;
}

bool overlap(nano::Program& program, const Start& start, std::int32_t rows, const Prefill& prefill,
             const Rounds& reference, double step_alone, double round_alone, cudaStream_t stream) {
    Tokens anchors        = restore(program, start, rows);
    const auto lanes      = std::span(start.lanes).first(static_cast<std::size_t>(rows));
    const nano::Lane lane = start.lanes.back();
    Rounds log;
    double seconds   = 0.0;
    const auto begun = Clock::now();
    for (std::int32_t step = 0; step < kSteps; ++step) {
        program.start_prefill_step(lane, step_text(start, step), kStep, nano::PrefillTail::Capture);
        while (!program.prefill_step_finished() && log.finished < kMaxRounds) {
            run_round(program, lanes, anchors, log);
            // The last step may have ended within the round, which then ran partly alone.
            if (step + 1 == kSteps && program.prefill_step_finished()) { break; }
            ++log.finished;
            log.seconds = seconds_since(begun);
        }
        static_cast<void>(program.finish_prefill_step());
        seconds = seconds_since(begun);
    }
    const bool same    = image_of(program, lane, stream) == prefill.image &&
                         same_beginning(log.tokens, reference.tokens) &&
                         same_beginning(log.counts, reference.counts) &&
                         same_beginning(log.logprobs, reference.logprobs);
    const bool covered = log.finished > 0 && log.finished < kMaxRounds;

    const double round = log.seconds / static_cast<double>(std::max<std::int64_t>(log.finished, 1));
    const double p     = step_alone * kSteps / seconds;
    const double d     = round_alone / round;
    const double left  = std::max(0.0, kRoundsPerStep - seconds / kSteps / round);
    const double gain =
        (step_alone + kRoundsPerStep * round_alone) / (seconds / kSteps + left * round_alone);
    std::printf("C%-2d  prefill %6.0f tok/s (%.2f)  rounds %6.1f /s (%.2f)  score %.3f  gain "
                "%.3f  %lld rounds compared%s%s\n",
                rows, kSteps * double{kStep} / seconds, p, 1.0 / round, d, p + d, gain,
                static_cast<long long>(std::min(log.finished, reference.finished)),
                same ? "" : "  RESULTS DIFFER", covered ? "" : "  THE LANES' ROOM ENDED");
    std::fflush(stdout);
    return same && covered;
}

void print_uses(const char* name, const nano::ExpertCacheUses& now,
                const nano::ExpertCacheUses& before) {
    std::printf("%s: %llu at home, %llu cached tail copies, %llu copied, %llu read from host RAM, "
                "%llu on the helper\n",
                name, static_cast<unsigned long long>(now.homes - before.homes),
                static_cast<unsigned long long>(now.tail_copies - before.tail_copies),
                static_cast<unsigned long long>(now.demand_copies - before.demand_copies),
                static_cast<unsigned long long>(now.mapped_reads - before.mapped_reads),
                static_cast<unsigned long long>(now.helper - before.helper));
}

// The step of the last lane, whose staging slots another lane holds and gives up by closing.
bool close_staging_owner(nano::Program& program, const Start& start, cudaStream_t stream) {
    constexpr std::int32_t kRounds = 4; // before the owner closes; a step lasts longer
    const std::int32_t rows        = kRows.front();
    const nano::Lane lane          = start.lanes.back();
    static_cast<void>(restore(program, start, 0));
    static_cast<void>(
        program.prefill_step(lane, step_text(start, 0), kStep, nano::PrefillTail::Capture));
    const std::vector<std::byte> want = image_of(program, lane, stream);

    Tokens anchors         = restore(program, start, rows);
    const auto lanes       = std::span(start.lanes).first(static_cast<std::size_t>(rows));
    const nano::Lane owner = start.lanes[static_cast<std::size_t>(rows)];
    // One token more than the step keeps the prompt open, and with it the hold on the slots.
    static_cast<void>(program.prefill_step(owner, step_text(start, 1).first(kStep + 1), kStep,
                                           nano::PrefillTail::Capture));
    program.start_prefill_step(lane, step_text(start, 0), kStep, nano::PrefillTail::Capture);
    Rounds log;
    for (std::int32_t round = 0; round < kRounds; ++round) {
        run_round(program, lanes, anchors, log);
    }
    const bool overlapped = !program.prefill_step_finished();
    program.close_lane(owner);
    for (std::int32_t round = 0; round < kRounds; ++round) {
        run_round(program, lanes, anchors, log);
    }
    static_cast<void>(program.finish_prefill_step());
    const bool same = image_of(program, lane, stream) == want;
    std::printf("the staging slots' owner closes during a step%s%s\n",
                same ? "" : "  RESULTS DIFFER", overlapped ? "" : "  THE STEP HAD ALREADY ENDED");
    return same && overlapped;
}

// What a step that continues a lane finds of the round the lane just decoded in.
enum class LastFold : std::uint8_t { Held, Done };

struct Continued {
    std::vector<std::byte> image;
    bool early     = false; // the step finished while the fold was held
    bool uncovered = false; // the hold ended before the step had started
};

// A step that continues a lane right after a round it decoded in, then a round of the other lanes.
Continued step_after_round(nano::Program& program, const Start& start, LastFold fold,
                           cudaStream_t stream) {
    // Many times what the step takes alone. A step that waits for the fold is watched as long.
    constexpr std::chrono::seconds kHeld{3};
    constexpr std::int32_t kRounds = 3;
    constexpr std::int32_t kTokens = 512;
    constexpr std::int32_t rows    = kDecodeLanes;
    Tokens anchors                 = restore(program, start, rows);
    const auto lanes               = std::span(start.lanes).first(static_cast<std::size_t>(rows));
    const nano::Lane lane          = lanes.front();
    Rounds log;
    std::optional<ninfer::test::FoldHold> hold;
    for (std::int32_t round = 0; round < kRounds; ++round) {
        run_round(program, lanes, anchors, log, Refill::Allow, [&] {
            if (fold == LastFold::Held && round + 1 == kRounds) {
                hold.emplace(program.state(), lane, kHeld);
            }
        });
        if (fold == LastFold::Done) { CUDA_CHECK(cudaDeviceSynchronize()); }
    }
    const Tokens prefix(static_cast<std::size_t>(program.committed(lane)));
    program.reuse_lane(lane, program.state().reserved_tokens(lane), prefix, sampling(0));
    program.start_prefill_step(lane, step_text(start, 0).first(kTokens), kTokens,
                               nano::PrefillTail::Capture);
    Continued out;
    out.uncovered = hold && !hold->held();
    while (hold && hold->held() && !out.early) {
        // In this order: a step that has finished by now did so while the fold was held.
        out.early = program.prefill_step_finished() && hold->held();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (hold) { hold->release(); }
    Tokens others(anchors.begin() + 1, anchors.end());
    run_round(program, lanes.subspan(1), others, log);
    static_cast<void>(program.finish_prefill_step());
    out.image = image_of(program, lane, stream);
    return out;
}

nano::ProgramOptions program_options(const char* pci) {
    nano::ProgramOptions options;
    constexpr std::int32_t kPrefillRoom = kPrefillStart + kSteps * kStep + 1;
    options.context_tokens =
        std::max(kPrefillRoom, kDecodeStart + kDecodeRoom + kIdleExtentsPerLane * kExtentTokens);
    options.lanes                      = kLanes;
    options.kv_capacity_tokens         = std::int64_t{kDecodeLanes} * (kDecodeStart + kDecodeRoom) +
                                         kPrefillRoom + ninfer::ops::kDsaPageTokens + kIdleKvTokens;
    options.kv_capacity_headroom_bytes = kUnusedBytes;
    options.prefill_chunk_tokens       = kStep;
    options.expert_host_bytes          = 0;
    options.expert_helper_pci          = {pci};
    options.draft_tokens               = kDrafts;
    return options;
}

// Gives the decoding lanes the KV extents that held most of the expert cache.
void crowd_cache(nano::Program& program, const Start& start) {
    for (std::int32_t row = 0; row < kDecodeLanes; ++row) {
        const nano::Lane lane = start.lanes[static_cast<std::size_t>(row)];
        program.resize_lane(lane, program.state().committed(lane),
                            program.state().reserved_tokens(lane) +
                                std::int64_t{kIdleExtentsPerLane} * kExtentTokens);
    }
    std::printf("the decoding lanes reserve more KV: %d of %d extents are left to the cache\n",
                program.extents().held_extents(), program.extents().extents());
}

void print_homes(const nano::Program& program) {
    constexpr auto kRecord           = nano::ExpertResidency::kRecordBytes;
    const nano::ProgramMemory memory = program.memory();
    std::printf(
        "experts: %zu slots on the RTX 5090 beside %zu in KV extents, %zu in host RAM, %zu on "
        "the helper\n",
        memory.resident_expert_bytes / kRecord, memory.flex_cache_bytes / kRecord,
        memory.tail_expert_bytes / kRecord, memory.helper_expert_bytes / kRecord);
}

// Once unmeasured: first launches, and the cache settles on this traffic.
void warm_up(nano::Program& program, const Start& start, cudaStream_t stream) {
    static_cast<void>(prefill_alone(program, start, stream));
    static_cast<void>(rounds_alone(program, start, kRows.front()));
}

Turns take_turns(const nano::LoadedModel& model, const Tokens& text, const char* pci,
                 ninfer::DeviceContext& device) {
    nano::ProgramOptions options = program_options(pci);
    options.overlap_prefill      = false;
    nano::Program program(model, options, device);
    print_homes(program);
    const Start start = make_start(program, text, kStepsLayout, device.stream);
    warm_up(program, start, device.stream);
    Turns turns;
    turns.step = prefill_alone(program, start, device.stream).seconds / kSteps;
    std::printf("without overlap: prefill %.0f tok/s", kStep / turns.step);
    for (std::size_t i = 0; i < kRows.size(); ++i) {
        const Rounds rounds = rounds_alone(program, start, kRows[i]);
        turns.round[i]      = rounds.seconds / static_cast<double>(rounds.finished);
        std::printf(", C%d %.1f rounds/s", kRows[i], 1.0 / turns.round[i]);
    }
    std::printf("\n");
    return turns;
}

bool run(const nano::LoadedModel& model, const Tokens& text, const char* pci,
         const Setting& setting, const Turns& turns, ninfer::DeviceContext& device) {
    nano::ProgramOptions options  = program_options(pci);
    options.overlap_prefill_sms   = setting.sms;
    options.helper_prefill_yields = setting.prefill_yields;
    nano::Program program(model, options, device);
    if (!program.overlaps_prefill()) { throw std::runtime_error("no overlap with a helper"); }
    std::printf("overlap, prefill on %s SMs, %s to the rounds on the R9700\n",
                setting.sms == 0 ? "all" : std::to_string(setting.sms).c_str(),
                setting.prefill_yields ? "yielding" : "not yielding");
    print_homes(program);
    const Start start = make_start(program, text, kStepsLayout, device.stream);
    warm_up(program, start, device.stream);

    const auto before     = program.expert_cache()->uses(nano::ExpertTraffic::Prefill);
    const Prefill prefill = prefill_alone(program, start, device.stream);
    print_uses("records of 8 prefill steps",
               program.expert_cache()->uses(nano::ExpertTraffic::Prefill), before);
    std::printf("alone: prefill %.0f tok/s\n", kSteps * double{kStep} / prefill.seconds);
    bool passed = true;

    // What ran beside each other used of the cache.
    struct Shared {
        std::uint64_t cached  = 0; // cached copies that the prefill read
        std::uint64_t copies  = 0; // demand copies of the rounds, which must queue none
        std::uint64_t in_host = 0; // records that the rounds read in host RAM instead
    };

    const auto compare = [&](std::int32_t rows, double step_alone, double round_alone,
                             const Rounds& reference, Shared& shared) {
        const auto& cache        = *program.expert_cache();
        const auto steps_before  = cache.uses(nano::ExpertTraffic::Prefill);
        const auto rounds_before = cache.uses(nano::ExpertTraffic::Decode);
        const bool right         = overlap(program, start, rows, prefill, reference, step_alone,
                                           round_alone, device.stream);
        const auto steps_after   = cache.uses(nano::ExpertTraffic::Prefill);
        const auto rounds_after  = cache.uses(nano::ExpertTraffic::Decode);
        print_uses("  prefill", steps_after, steps_before);
        print_uses("  rounds", rounds_after, rounds_before);
        shared.cached += steps_after.tail_copies - steps_before.tail_copies;
        shared.copies += rounds_after.demand_copies - rounds_before.demand_copies;
        shared.in_host += rounds_after.mapped_reads - rounds_before.mapped_reads;
        return right;
    };
    Shared roomy;
    for (std::size_t i = 0; i < kRows.size(); ++i) {
        const Rounds reference = rounds_alone(program, start, kRows[i]);
        std::printf("alone: C%d %.1f rounds/s\n", kRows[i],
                    static_cast<double>(reference.finished) / reference.seconds);
        passed = compare(kRows[i], turns.step, turns.round[i], reference, roomy) && passed;
    }
    crowd_cache(program, start);
    // Against this Program's own speeds, since the one without overlap had the whole cache.
    const Prefill crowded  = prefill_alone(program, start, device.stream);
    const Rounds reference = rounds_alone(program, start, kDecodeLanes);
    if (crowded.image != prefill.image) {
        std::printf("the prefill with a smaller cache: RESULTS DIFFER\n");
        passed = false;
    }
    Shared scarce;
    passed =
        compare(kDecodeLanes, crowded.seconds / kSteps,
                reference.seconds / static_cast<double>(reference.finished), reference, scarce) &&
        passed;
    const Prefill again = prefill_alone(program, start, device.stream);
    std::printf("alone again: prefill %.0f tok/s%s\n", kSteps * double{kStep} / again.seconds,
                again.image == prefill.image ? "" : "  RESULTS DIFFER");
    passed = passed && again.image == prefill.image;
    // Every round of `overlap` is prepared while a step is open.
    std::printf("demand copies queued beside a prefill step: %llu\n",
                static_cast<unsigned long long>(roomy.copies + scarce.copies));
    if (roomy.copies + scarce.copies != 0) {
        std::printf("A ROUND QUEUED A COPY BEHIND THE PREFILL'S\n");
        passed = false;
    }
    // Otherwise a step read no slot that a round could take, or no round lacked a record.
    if (roomy.cached == 0 || scarce.cached == 0 || scarce.in_host == 0) {
        std::printf(
            "not covered: the prefill read %llu and %llu cached copies, and the rounds %llu "
            "records in host RAM beside it\n",
            static_cast<unsigned long long>(roomy.cached),
            static_cast<unsigned long long>(scarce.cached),
            static_cast<unsigned long long>(scarce.in_host));
        passed = false;
    }
    const Continued behind = step_after_round(program, start, LastFold::Held, device.stream);
    const Continued after  = step_after_round(program, start, LastFold::Done, device.stream);
    const bool continued   = behind.image == after.image;
    std::printf("a step continues a lane right after its round%s%s%s\n",
                behind.early ? "  THE STEP DID NOT WAIT FOR THE HELD FOLD" : "",
                behind.uncovered ? "  NOT COVERED: THE HOLD ENDED TOO EARLY" : "",
                continued ? "" : "  RESULTS DIFFER");
    passed = passed && continued && !behind.early && !behind.uncovered;
    // Last, because it closes a lane that every other part needs open.
    return close_staging_owner(program, start, device.stream) && passed;
}

// ---- --mirrors -----------------------------------------------------------------------------

// Whether check_mirrors fails without any mirror: a full KV pool may leave the cache none.
enum class MirrorCount : std::uint8_t { Some, Any };

// Reads every kStride-th mirror back through the rounds' table and compares it with the artifact.
bool check_mirrors(nano::Program& program, const nano::LoadedModel& model, cudaStream_t stream,
                   MirrorCount needed = MirrorCount::Some) {
    constexpr std::int32_t kStride    = 8;
    constexpr std::int32_t kExperts   = nano::ExpertCacheResidency::kExperts;
    constexpr std::size_t kBytes      = nano::ExpertCacheResidency::kRecordBytes;
    nano::ExpertCacheResidency& cache = *program.expert_cache();
    const ninfer::test::mistral5_nano::RecordReader reader(model.expert_records());
    cache.publish(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<std::int64_t> table(static_cast<std::size_t>(kExperts));
    std::vector<std::byte> want(kBytes), got(kBytes);
    std::int32_t mirrors = 0, wrong = 0;
    for (std::int32_t layer = 0; layer < nano::Geometry::moe_blocks; ++layer) {
        CUDA_CHECK(cudaMemcpy(table.data(), cache.round_table(layer).data,
                              table.size() * sizeof(table[0]), cudaMemcpyDeviceToHost));
        const auto mask = cache.helper_mask(nano::ExpertHome::Helper0);
        for (std::int32_t e = 0; e < kExperts; ++e) {
            const std::int32_t record = layer * kExperts + e;
            if (cache.policy().slot_of(record) < 0 ||
                cache.policy().home_of(record) != nano::ExpertHome::Helper0) {
                continue;
            }
            const auto word      = mask[static_cast<std::size_t>(
                layer * nano::ExpertCacheResidency::kMaskWords + e / 32)];
            const bool on_helper = ((word >> (static_cast<std::uint32_t>(e) % 32)) & 1U) != 0;
            if (on_helper == cache.policy().mirror_computes(record)) { ++wrong; }
            if (mirrors++ % kStride != 0) { continue; }
            CUDA_CHECK(cudaMemcpy(got.data(),
                                  reinterpret_cast<const void*>(table[static_cast<std::size_t>(e)]),
                                  kBytes, cudaMemcpyDeviceToHost));
            reader.read(static_cast<std::size_t>(layer), static_cast<std::size_t>(e), want.data());
            wrong += got == want ? 0 : 1;
        }
    }
    std::printf("  %d mirrors, every %dth compared with the artifact%s\n", mirrors, kStride,
                wrong == 0 ? "" : "  WRONG RECORDS OR MASKS");
    return wrong == 0 && (mirrors > 0 || needed == MirrorCount::Any);
}

bool run_mirrors(const nano::LoadedModel& model, const Tokens& text, const char* pci,
                 ninfer::DeviceContext& device) {
    nano::ProgramOptions options = program_options(pci);
    options.mirror_any_expert    = true;
    nano::Program program(model, options, device);
    print_homes(program);
    const Start start = make_start(program, text, kStepsLayout, device.stream);
    warm_up(program, start, device.stream);
    const Prefill want     = prefill_alone(program, start, device.stream);
    const Rounds reference = rounds_alone(program, start, kRows.front());
    bool passed            = check_mirrors(program, model, device.stream);

    bool covered      = false; // copies started beside steps, and rounds used mirrors
    const auto beside = [&](std::int32_t rows) {
        program.allow_slow_expert_refill(true);
        const auto before     = program.expert_cache()->uses(nano::ExpertTraffic::Decode);
        const auto fills      = program.expert_cache()->policy().stats().fills;
        Tokens anchors        = restore(program, start, rows);
        const auto lanes      = std::span(start.lanes).first(static_cast<std::size_t>(rows));
        const nano::Lane lane = start.lanes.back();
        Rounds log;
        for (std::int32_t step = 0; step < kSteps; ++step) {
            program.start_prefill_step(lane, step_text(start, step), kStep,
                                       nano::PrefillTail::Capture);
            while (!program.prefill_step_finished() && log.finished < kMaxRounds) {
                // As the Engine does beside prefill: only the slow refill is allowed.
                run_round(program, lanes, anchors, log, Refill::Hold);
                ++log.finished;
            }
            static_cast<void>(program.finish_prefill_step());
        }
        const bool same    = image_of(program, lane, device.stream) == want.image;
        const auto now     = program.expert_cache()->uses(nano::ExpertTraffic::Decode);
        const auto started = program.expert_cache()->policy().stats().fills - fills;
        std::size_t equal  = 0;
        while (rows == kRows.front() &&
               equal < std::min(log.tokens.size(), reference.tokens.size()) &&
               log.tokens[equal] == reference.tokens[equal]) {
            ++equal;
        }
        std::printf("C%d: %lld rounds beside %d steps, %llu mirror uses, %llu on the helper, %llu "
                    "background copies, %zu tokens as alone%s\n",
                    rows, static_cast<long long>(log.finished), kSteps,
                    static_cast<unsigned long long>(now.mirrors - before.mirrors),
                    static_cast<unsigned long long>(now.helper - before.helper),
                    static_cast<unsigned long long>(started), equal,
                    same ? "" : "  THE PREFILL'S RESULT DIFFERS");
        covered = covered || (now.mirrors > before.mirrors && started > 0);
        return same;
    };
    for (const std::int32_t rows : kRows) {
        passed = beside(rows) && passed;
        passed = check_mirrors(program, model, device.stream) && passed;
    }
    crowd_cache(program, start);
    passed = beside(kDecodeLanes) && passed;
    if (!covered) { std::printf("not covered: no background copy or no mirror beside a step\n"); }
    return passed && covered;
}

// ---- --widths ------------------------------------------------------------------------------

constexpr std::array<std::int32_t, 12> kWidths{64,  128,  192,  256,  384,  512,
                                               768, 1024, 1536, 2048, 3072, 4096};
constexpr std::array<std::int32_t, 4> kWidthRows{4, 8, 12, kDecodeLanes};
// The extents left to the expert cache on a full server (--kv-expert-floor 522240), and the lane
// counts measured with them.
constexpr std::int32_t kBusyExtents = 522240 / kExtentTokens;
constexpr std::array<std::int32_t, 2> kBusyRows{4, 12};
constexpr Layout kChatLayout{.prefill_start = 20480, .prompt_tokens = 20480};
// Pairs of a step alone and the same step beside rounds, per width. Even, so that each of the two
// comes first equally often and a drift of the cache through the rounds favours neither.
constexpr std::int32_t kPairs = 12;
// Rounds before each step: the first ones settle after the previous step, the others are timed.
constexpr std::int32_t kSettlingRounds = 1;
constexpr std::int32_t kTimedRounds    = 2;
// Consecutive pairs start their suffixes this far apart in the text.
constexpr std::int32_t kTextStride = 997;

// Differing pairs described per lane count.
constexpr std::int32_t kDescribed = 5;

struct StepOutcome {
    std::vector<std::byte> image;
    std::int32_t first_token = 0;
    float logprob            = 0.0F;
    double seconds           = 0.0; // until the first token
    std::int32_t rounds      = 0;   // beside it
    // The suffix's KV and the page before it, whose last slot the draft head writes (kv_pages_of).
    std::vector<std::byte> pages;
    Rounds continuation; // of its lane after it, only when checked

    [[nodiscard]] bool same_continuation(const StepOutcome& other) const {
        const Rounds& a = continuation;
        const Rounds& b = other.continuation;
        return a.tokens == b.tokens && a.counts == b.counts &&
               (a.logprobs.empty() ? b.logprobs.empty()
                                   : a.logprobs.size() == b.logprobs.size() &&
                                         same_beginning(a.logprobs, b.logprobs));
    }

    [[nodiscard]] bool same_logprob(const StepOutcome& other) const {
        return std::memcmp(&logprob, &other.logprob, sizeof(logprob)) == 0;
    }

    [[nodiscard]] bool same_result(const StepOutcome& other) const {
        return image == other.image && first_token == other.first_token && same_logprob(other) &&
               pages == other.pages && same_continuation(other);
    }
};

struct WidthSamples {
    std::vector<double> round; // alone
    std::vector<double> alone;
    std::vector<double> beside;
    std::vector<double> rounds; // beside each step
};

double quantile(std::vector<double> values, double q) {
    std::ranges::sort(values);
    const double place = q * static_cast<double>(values.size() - 1);
    const auto below   = static_cast<std::size_t>(place);
    const auto above   = std::min(below + 1, values.size() - 1);
    return std::lerp(values[below], values[above], place - static_cast<double>(below));
}

double median(const std::vector<double>& values) { return quantile(values, 0.5); }

// The server's options (start-nano.sh) but for its second copies of the helper's experts, with
// which the results would depend on earlier traffic, and a fixed draft count.
nano::ProgramOptions server_options(const char* pci) {
    nano::ProgramOptions options;
    options.context_tokens       = 409600;
    options.lanes                = kLanes;
    options.kv_capacity_tokens   = 2506752;
    options.prefill_chunk_tokens = 16384;
    options.expert_host_bytes    = 0;
    options.expert_helper_pci    = {pci};
    options.draft_tokens         = kDrafts;
    return options;
}

constexpr auto kAttentionBlocks =
    static_cast<std::int32_t>(nano::Geometry::attention_blocks.size());

// Every sparse-attention layer of the Program, the draft head's last, with its planes.
std::vector<std::array<ninfer::Tensor, 6>> attention_planes(nano::Program& program) {
    std::vector<std::array<ninfer::Tensor, 6>> layers;
    const auto add = [&](const ninfer::ops::DsaPagedState& dsa) {
        layers.push_back({dsa.k_codes, dsa.v_codes, dsa.k_scales, dsa.v_scales, dsa.index_codes,
                          dsa.index_scales});
    };
    for (std::int32_t i = 0; i < kAttentionBlocks; ++i) { add(program.state().dsa(i)); }
    add(program.state().mtp_dsa());
    return layers;
}

// The lane's KV pages of slots [begin, end), both at page boundaries: page by page of each plane of
// each layer. The draft head's last slot reads as 0: a step writes that head's history one slot
// behind, and what an earlier request left in the last one is no result.
std::vector<std::byte> kv_pages_of(nano::Program& program, nano::Lane lane, std::int32_t begin,
                                   std::int32_t end, cudaStream_t stream) {
    constexpr std::int32_t kPage = ninfer::ops::kDsaPageTokens;
    if (begin % kPage != 0 || end % kPage != 0) {
        throw std::logic_error("the suffix does not fill whole KV pages");
    }
    const auto count           = static_cast<std::size_t>((end - begin) / kPage);
    const ninfer::Tensor table = program.state().mtp_dsa().block_tables;
    std::vector<std::int32_t> pages(count);
    CUDA_CHECK(cudaMemcpyAsync(pages.data(),
                               static_cast<const std::int32_t*>(table.data) +
                                   std::int64_t{table.ne[0]} * lane + begin / kPage,
                               count * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto layers = attention_planes(program);
    std::size_t bytes = 0;
    for (const auto& planes : layers) {
        for (const ninfer::Tensor& plane : planes) {
            bytes += static_cast<std::size_t>(plane.ne[0]) * kPage * count;
        }
    }
    const ninfer::PinnedHostBuffer host(bytes);
    auto* to = static_cast<std::byte*>(host.data());
    for (const auto& planes : layers) {
        for (const ninfer::Tensor& plane : planes) {
            const std::size_t page_bytes = static_cast<std::size_t>(plane.ne[0]) * kPage;
            for (const std::int32_t page : pages) {
                CUDA_CHECK(cudaMemcpyAsync(to,
                                           static_cast<const std::byte*>(plane.data) +
                                               static_cast<std::size_t>(page) * page_bytes,
                                           page_bytes, cudaMemcpyDeviceToHost, stream));
                to += page_bytes;
            }
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    // From the end: the draft head's planes, the last of them first.
    std::byte* plane_end = to;
    for (const ninfer::Tensor& plane : std::views::reverse(layers.back())) {
        const auto row = static_cast<std::size_t>(plane.ne[0]);
        std::memset(plane_end - row, 0, row);
        plane_end -= row * kPage * count;
    }
    const auto* const first = static_cast<const std::byte*>(host.data());
    return {first, first + bytes};
}

// The values of one part of a continuation image that differ between two of them.
struct PartDifference {
    std::size_t values = 0;
    std::size_t first  = 0;   // index
    double largest     = 0.0; // relative to the larger magnitude
};

template <class Bits, class Decode>
PartDifference compare_values(std::span<const std::byte> a, std::span<const std::byte> b,
                              Decode decode) {
    PartDifference found;
    for (std::size_t i = 0; i < a.size() / sizeof(Bits); ++i) {
        Bits x{};
        Bits y{};
        std::memcpy(&x, a.data() + i * sizeof(Bits), sizeof(Bits));
        std::memcpy(&y, b.data() + i * sizeof(Bits), sizeof(Bits));
        if (x == y) { continue; }
        if (found.values++ == 0) { found.first = i; }
        const double p    = decode(x);
        const double q    = decode(y);
        const double size = std::max(std::abs(p), std::abs(q));
        if (size > 0.0) { found.largest = std::max(found.largest, std::abs(p - q) / size); }
    }
    return found;
}

// Prints where two results differ: the image by its parts (State::pack_continuation), those of the
// GDP state by block, whose first one names the earliest layer that shows it.
void print_difference(const char* pair, std::int32_t width, const StepOutcome& a,
                      const StepOutcome& b) {
    std::printf("  %d tokens, %s: first token %d / %d, log probability %.9g / %.9g\n", width, pair,
                a.first_token, b.first_token, static_cast<double>(a.logprob),
                static_cast<double>(b.logprob));
    if (a.pages != b.pages) {
        constexpr std::array<const char*, 6> kPlanes{"keys",         "values",     "key scales",
                                                     "value scales", "index keys", "index scales"};
        constexpr std::array<std::size_t, 6> kRowBytes{
            ninfer::ops::kDsaHeadDim,  ninfer::ops::kDsaHeadDim,      ninfer::ops::kDsaKvGroups,
            ninfer::ops::kDsaKvGroups, ninfer::ops::kDsaIndexHeadDim, 1};
        std::size_t begin = 0;
        for (std::int32_t layer = 0; begin < a.pages.size(); ++layer) {
            for (std::size_t p = 0; p < kPlanes.size(); ++p) {
                const std::size_t bytes =
                    kRowBytes[p] * static_cast<std::size_t>(width + ninfer::ops::kDsaPageTokens);
                std::size_t differing = 0;
                std::size_t token     = 0;
                for (std::size_t i = 0; i < bytes; ++i) {
                    if (a.pages[begin + i] == b.pages[begin + i]) { continue; }
                    if (differing++ == 0) { token = i / kRowBytes[p]; }
                }
                begin += bytes;
                if (differing == 0) { continue; }
                std::printf("    %s %d of KV, %s: %zu bytes, first at the suffix's token %lld\n",
                            layer == kAttentionBlocks ? "draft head, layer" : "attention block",
                            layer, kPlanes[p], differing,
                            static_cast<long long>(token) - ninfer::ops::kDsaPageTokens);
            }
        }
    }
    if (!a.same_continuation(b)) { std::printf("    the lane's next rounds differ\n"); }
    const auto float_of = [](std::uint32_t bits) {
        return static_cast<double>(std::bit_cast<float>(bits));
    };
    const auto bf16_of = [&](std::uint16_t bits) { return float_of(std::uint32_t{bits} << 16U); };
    std::size_t at     = 0;
    const auto part    = [&](const std::string& name, std::size_t bytes, bool bf16) {
        const auto x = std::span(a.image).subspan(at, bytes);
        const auto y = std::span(b.image).subspan(at, bytes);
        at += bytes;
        const PartDifference found = bf16 ? compare_values<std::uint16_t>(x, y, bf16_of)
                                          : compare_values<std::uint32_t>(x, y, float_of);
        if (found.values == 0) { return; }
        std::printf("    %s: %zu values, the first at %zu, relative difference up to %.3g\n",
                    name.c_str(), found.values, found.first, found.largest);
    };
    constexpr std::size_t kHostState = sizeof(nano::MtpLaneState);
    constexpr std::size_t kHidden    = std::size_t{nano::Geometry::hidden} * 2;
    constexpr std::size_t kLogits    = std::size_t{nano::kVocabRows} * 2;
    constexpr std::size_t kRecurrent = std::size_t{ninfer::ops::kGdpKeyDim} *
                                       ninfer::ops::kGdpValueDim * ninfer::ops::kGdpControlHeads *
                                       sizeof(float);
    constexpr auto kBlocks           = static_cast<std::size_t>(nano::Geometry::gdp_blocks);
    const std::size_t convolutions =
        a.image.size() - kHostState - kHidden - kLogits - kBlocks * kRecurrent;
    for (std::size_t block = 0; block < kBlocks; ++block) {
        part("convolution window of GDP block " + std::to_string(block), convolutions / kBlocks,
             true);
    }
    for (std::size_t block = 0; block < kBlocks; ++block) {
        part("recurrent state of GDP block " + std::to_string(block), kRecurrent, false);
    }
    part("logits", kLogits, true);
    part("draft head's hidden state", kHidden, true);
    part("drafting evidence", kHostState, false);
}

// Measure: the clock starts with an idle stream. Check: the step follows the lane's restore at
// once, as on the server, and the lane decodes afterwards.
enum class StepPurpose : std::uint8_t { Measure, Check };
constexpr std::int32_t kContinuationRounds = 4;

// The whole suffix as one step that ends the prompt, on the last lane, which returns to its start
// first. With `anchors` the rounds of `lanes` go on beside it, and as on the server its end is seen
// after the round in which it falls.
StepOutcome suffix_step(nano::Program& program, const Start& start,
                        std::span<const std::int32_t> suffix, std::span<const nano::Lane> lanes,
                        Tokens* anchors, Rounds& log, cudaStream_t stream,
                        StepPurpose purpose = StepPurpose::Measure) {
    const nano::Lane lane  = start.lanes.back();
    nano::LaneSampling law = sampling(start.lanes.size() - 1);
    law.top_logprobs       = true; // else the step's log probability is not written
    program.reuse_lane(lane, program.state().reserved_tokens(lane), start.prefixes.back(), law,
                       start.images.back()->data());
    if (purpose == StepPurpose::Measure) { CUDA_CHECK(cudaStreamSynchronize(stream)); }
    StepOutcome outcome;
    const auto begun = Clock::now();
    program.start_prefill_step(lane, suffix);
    if (anchors != nullptr) {
        while (!program.prefill_step_finished()) {
            // The Engine starts no background copies while a prefill has a lane.
            run_round(program, lanes, *anchors, log, Refill::Hold);
            ++log.finished;
            ++outcome.rounds;
        }
    }
    const nano::PrefillStep step = program.finish_prefill_step();
    outcome.seconds              = seconds_since(begun);
    outcome.first_token          = step.next_token;
    outcome.logprob              = step.next_logprob;
    outcome.image                = image_of(program, lane, stream);
    const std::int32_t end       = program.committed(lane);
    outcome.pages                = kv_pages_of(
        program, lane, end - static_cast<std::int32_t>(suffix.size()) - ninfer::ops::kDsaPageTokens,
        end, stream);
    if (purpose == StepPurpose::Check) {
        Tokens anchor{step.next_token};
        for (std::int32_t round = 0; round < kContinuationRounds; ++round) {
            run_round(program, std::span(&lane, 1), anchor, outcome.continuation);
        }
    }
    return outcome;
}

// The smallest width from which on `good` holds for every wider one too.
template <class Good>
std::string cutoff(Good good) {
    std::size_t first = kWidths.size();
    while (first > 0 && good(first - 1)) { --first; }
    return first == kWidths.size() ? "none" : std::to_string(kWidths[first]);
}

/**
 * Times are medians over the pairs. The span of an overlap runs from the step's start to its first
 * token, which follows the last round beside it, so the part of that round after the step counts as
 * overlap that did nothing. With s the step alone, r a round alone, S the span, R its rounds and N
 * the decoding lanes:
 * - The work is (s + R r) / S: the time that taking turns would need for the same, over the span.
 * - The lost lane time is N s if the step runs alone, since all others wait. Beside rounds it is
 *   N (S - R r) + (S - s): what the others lose and what the asking lane waits longer.
 */
void print_widths(std::int32_t rows, const std::array<WidthSamples, kWidths.size()>& widths) {
    std::printf("\nC%d, times in ms\n"
                " width  step alone  beside  round alone  beside  rounds   work (quartiles)     "
                "lost lane ms alone  beside\n",
                rows);
    std::array<double, kWidths.size()> works{};
    std::array<double, kWidths.size()> saved{};
    for (std::size_t w = 0; w < kWidths.size(); ++w) {
        const WidthSamples& samples = widths[w];
        const double round          = median(samples.round);
        std::vector<double> work;
        std::vector<double> lost_alone;
        std::vector<double> lost_beside;
        std::vector<double> gain;
        std::vector<double> round_beside;
        for (std::size_t i = 0; i < samples.alone.size(); ++i) {
            const double step = samples.alone[i];
            const double span = samples.beside[i];
            const double done = samples.rounds[i] * round;
            work.push_back((step + done) / span);
            lost_alone.push_back(rows * step);
            lost_beside.push_back(rows * (span - done) + (span - step));
            gain.push_back(lost_alone.back() - lost_beside.back());
            round_beside.push_back(span / std::max(samples.rounds[i], 1.0));
        }
        works[w] = median(work);
        saved[w] = median(gain);
        std::printf("%6d %11.1f %7.1f %12.1f %7.1f %7.1f   %5.2f (%.2f-%.2f) %19.0f %7.0f\n",
                    kWidths[w], 1e3 * median(samples.alone), 1e3 * median(samples.beside),
                    1e3 * round, 1e3 * median(round_beside), median(samples.rounds), works[w],
                    quantile(work, 0.25), quantile(work, 0.75), 1e3 * median(lost_alone),
                    1e3 * median(lost_beside));
    }
    std::printf("C%d overlap from: %s by lost lane time", rows,
                cutoff([&](std::size_t w) { return saved[w] > 0.0; }).c_str());
    for (const double least : {1.1, 1.2, 1.3}) {
        std::printf(", %s for work %.1f",
                    cutoff([&](std::size_t w) { return works[w] >= least; }).c_str(), least);
    }
    std::printf("\n");
    std::fflush(stdout);
}

bool measure_rows(nano::Program& program, const Start& start, std::int32_t rows,
                  cudaStream_t stream) {
    Tokens anchors   = restore(program, start, rows);
    const auto lanes = std::span(start.lanes).first(static_cast<std::size_t>(rows));
    std::array<WidthSamples, kWidths.size()> widths;
    Rounds log;
    std::int32_t described   = 0;
    bool same                = true;
    const auto& cache        = *program.expert_cache();
    const auto steps_before  = cache.uses(nano::ExpertTraffic::Prefill);
    const auto rounds_before = cache.uses(nano::ExpertTraffic::Decode);
    for (std::int32_t pair = 0; pair < kPairs; ++pair) {
        for (std::size_t place = 0; place < kWidths.size(); ++place) {
            // Up and down the widths in turn, so that no width always follows the same one.
            const std::size_t w     = pair % 4 < 2 ? place : kWidths.size() - 1 - place;
            WidthSamples& samples   = widths[w];
            const std::int32_t text = (pair * static_cast<std::int32_t>(kWidths.size()) +
                                       static_cast<std::int32_t>(place)) *
                                      kTextStride % (kChatLayout.prompt_tokens - kWidths.back());
            const auto suffix =
                std::span<const std::int32_t>(start.prompt)
                    .subspan(static_cast<std::size_t>(text), static_cast<std::size_t>(kWidths[w]));
            const auto step = [&](bool beside) {
                for (std::int32_t round = 0; round < kSettlingRounds + kTimedRounds; ++round) {
                    const auto begun = Clock::now();
                    run_round(program, lanes, anchors, log);
                    ++log.finished;
                    if (round >= kSettlingRounds) { samples.round.push_back(seconds_since(begun)); }
                }
                return suffix_step(program, start, suffix, lanes, beside ? &anchors : nullptr, log,
                                   stream);
            };
            const bool beside_first  = pair % 2 != 0;
            const StepOutcome first  = step(beside_first);
            const StepOutcome second = step(!beside_first);
            const StepOutcome& alone = beside_first ? second : first;
            const StepOutcome& other = beside_first ? first : second;
            if (!alone.same_result(other)) {
                same = false;
                if (described++ < kDescribed) {
                    print_difference("alone / beside rounds", kWidths[w], alone, other);
                }
            }
            samples.alone.push_back(alone.seconds);
            samples.beside.push_back(other.seconds);
            samples.rounds.push_back(other.rounds);
        }
        // A pair of every width takes at most this many rounds, or the lanes' room could end.
        if (log.finished > kMaxRounds / kPairs * (pair + 1)) {
            throw std::runtime_error("the decoding lanes have too little room for the rounds");
        }
    }
    const auto steps_after  = cache.uses(nano::ExpertTraffic::Prefill);
    const auto rounds_after = cache.uses(nano::ExpertTraffic::Decode);
    // The same rounds with no step between or beside them.
    anchors = restore(program, start, rows);
    Rounds reference;
    const auto begun = Clock::now();
    for (; reference.finished < log.finished; ++reference.finished) {
        run_round(program, lanes, anchors, reference);
    }
    reference.seconds      = seconds_since(begun);
    const bool same_rounds = log.tokens == reference.tokens && log.counts == reference.counts &&
                             log.logprobs.size() == reference.logprobs.size() &&
                             same_beginning(log.logprobs, reference.logprobs);
    print_widths(rows, widths);
    print_uses("  steps", steps_after, steps_before);
    print_uses("  rounds", rounds_after, rounds_before);
    std::printf("C%d: %lld rounds compared, %.1f ms each without steps%s%s\n", rows,
                static_cast<long long>(log.finished),
                1e3 * reference.seconds / static_cast<double>(reference.finished),
                same ? "" : "  STEP RESULTS DIFFER", same_rounds ? "" : "  ROUND RESULTS DIFFER");
    std::fflush(stdout);
    return same && same_rounds;
}

// One unmeasured step of every width beside rounds: first launches, and the cache settles on this
// traffic.
void warm_up_widths(nano::Program& program, const Start& start, cudaStream_t stream) {
    Tokens anchors   = restore(program, start, kDecodeLanes);
    const auto lanes = std::span(start.lanes).first(static_cast<std::size_t>(kDecodeLanes));
    Rounds log;
    for (const std::int32_t width : kWidths) {
        const auto suffix =
            std::span<const std::int32_t>(start.prompt).first(static_cast<std::size_t>(width));
        static_cast<void>(suffix_step(program, start, suffix, lanes, &anchors, log, stream));
    }
}

// The decoding lanes reserve one KV extent more in turn until the cache has kBusyExtents left.
void fill_server(nano::Program& program, const Start& start) {
    for (std::int32_t row = 0; program.extents().held_extents() > kBusyExtents;
         row              = (row + 1) % kDecodeLanes) {
        const nano::Lane lane = start.lanes[static_cast<std::size_t>(row)];
        program.resize_lane(lane, program.state().committed(lane),
                            program.state().reserved_tokens(lane) + kExtentTokens);
    }
}

// Every width's step twice alone and twice beside rounds, on kCheckedTexts suffixes each.
bool check_widths(const nano::LoadedModel& model, const Tokens& text, const char* pci,
                  ninfer::DeviceContext& device) {
    constexpr std::int32_t kCheckedTexts = 3;
    const std::int32_t rows              = kWidthRows.front();
    nano::Program program(model, server_options(pci), device);
    if (!program.overlaps_prefill()) { throw std::runtime_error("no overlap with a helper"); }
    print_homes(program);
    const Start start = make_start(program, text, kChatLayout, device.stream);
    warm_up_widths(program, start, device.stream);
    Tokens anchors   = restore(program, start, rows);
    const auto lanes = std::span(start.lanes).first(static_cast<std::size_t>(rows));
    Rounds log;
    bool passed = true;
    std::printf("C%d, differing pairs of %d\n width  alone/alone  beside/beside  alone/beside\n",
                rows, kCheckedTexts);
    for (std::size_t w = 0; w < kWidths.size(); ++w) {
        std::array<std::int32_t, 3> differing{};
        for (std::int32_t n = 0; n < kCheckedTexts; ++n) {
            const auto suffix =
                std::span<const std::int32_t>(start.prompt)
                    .subspan(
                        (w * kCheckedTexts + static_cast<std::size_t>(n)) * kTextStride %
                            static_cast<std::size_t>(kChatLayout.prompt_tokens - kWidths.back()),
                        static_cast<std::size_t>(kWidths[w]));
            const auto step = [&](Tokens* beside) {
                // Another round came last each time, as on the server.
                run_round(program, lanes, anchors, log);
                return suffix_step(program, start, suffix, lanes, beside, log, device.stream,
                                   StepPurpose::Check);
            };
            const StepOutcome alone        = step(nullptr);
            const StepOutcome alone_again  = step(nullptr);
            const StepOutcome beside       = step(&anchors);
            const StepOutcome beside_again = step(&anchors);
            const auto compare = [&](std::size_t kind, const char* pair, const StepOutcome& a,
                                     const StepOutcome& b) {
                if (a.same_result(b)) { return; }
                ++differing.at(kind);
                print_difference(pair, kWidths[w], a, b);
            };
            compare(0, "alone / alone", alone, alone_again);
            compare(1, "beside / beside rounds", beside, beside_again);
            compare(2, "alone / beside rounds", alone, beside);
        }
        std::printf("%6d %12d %14d %13d\n", kWidths[w], differing[0], differing[1], differing[2]);
        std::fflush(stdout);
        passed = passed && std::ranges::all_of(differing, [](std::int32_t n) { return n == 0; });
    }
    return passed;
}

bool measure_widths(const nano::LoadedModel& model, const Tokens& text, const char* pci,
                    ninfer::DeviceContext& device) {
    nano::Program program(model, server_options(pci), device);
    if (!program.overlaps_prefill()) { throw std::runtime_error("no overlap with a helper"); }
    print_homes(program);
    const Start start  = make_start(program, text, kChatLayout, device.stream);
    bool passed        = true;
    const auto measure = [&](std::span<const std::int32_t> row_counts) {
        std::printf("\nthe expert cache has %d of %d KV extents\n",
                    program.extents().held_extents(), program.extents().extents());
        warm_up_widths(program, start, device.stream);
        for (const std::int32_t rows : row_counts) {
            passed = measure_rows(program, start, rows, device.stream) && passed;
        }
    };
    measure(kWidthRows);
    fill_server(program, start);
    measure(kBusyRows);
    return passed;
}

// ---- --stress ------------------------------------------------------------------------------

// Greedy for every row: without mirrors only a fault moves a lane's tokens.
nano::LaneSampling greedy(std::size_t /*row*/) { return nano::LaneSampling{}; }

// A chat of kStep tokens in the prefill's lane and room for the longest prompt of the cases.
constexpr Layout kStressLayout{.prefill_start = kStep, .prompt_tokens = 4 * kStep};
constexpr std::int32_t kSuffixRounds = 2; // beside a step that ends a prompt
constexpr std::int32_t kWideRounds   = 4; // beside a step of kStep tokens, which outlasts them
// The turn that the suffixes, the cancelled step and both closes prefill at the lane's start: its
// place in kTurnTokens and in the text.
constexpr std::array<std::int32_t, 5> kTurnTokens{64, 97, 128, 163, 200};
constexpr std::size_t kPlainTurn = 2;
// How long a round's fold is held: enough for the lane's next step and the other lanes' next round
// to start behind it, also after a stall of the host. That round then waits for the rest of it.
constexpr std::chrono::milliseconds kFoldHeld{2000};

// Whether a step runs beside the rounds that follow its start or has ended before them.
enum class Pace : std::uint8_t { Alone, Beside };

// What a case of the stress leaves to compare between the two paces.
struct Outcome {
    Rounds rounds;                              // of the decoding lanes during the case
    Tokens first_tokens;                        // of the prompts that ended in it
    std::vector<std::vector<std::byte>> images; // of the lanes it names, in its order
    std::int32_t wide_steps = 0;                // steps of kStep tokens followed by a round
    std::int32_t outlasting = 0;                // those of them that the round left open
    std::string fault;                          // what broke within this pace, or nothing
};

// The first part of two outcomes that differs, or nothing.
std::string difference(const Outcome& alone, const Outcome& beside) {
    const auto same_bits = [](const std::vector<float>& a, const std::vector<float>& b) {
        return a.size() == b.size() &&
               (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
    };
    if (alone.rounds.counts != beside.rounds.counts) { return "the rounds' draft counts differ"; }
    if (alone.rounds.tokens != beside.rounds.tokens) { return "the rounds' tokens differ"; }
    if (!same_bits(alone.rounds.logprobs, beside.rounds.logprobs)) {
        return "the rounds' log probabilities differ";
    }
    if (alone.first_tokens != beside.first_tokens) { return "a prompt's first token differs"; }
    if (alone.images.size() != beside.images.size()) { return "the cases took different turns"; }
    for (std::size_t i = 0; i < alone.images.size(); ++i) {
        if (alone.images[i] != beside.images[i]) {
            return "continuation image " + std::to_string(i) + " differs";
        }
    }
    return {};
}

// One pass through the cases at one pace, from the lanes' start. The first kDecodeLanes lanes
// decode, the last one is the prompt's; closed_staging_owner takes the last decoding lane out of
// the rounds for the rest of the pass. The cases run in the order of kStressCases and leave every
// lane open, so that the next pass can start.
class Stress {
public:
    Stress(nano::Program& program, Start& start, Pace pace, cudaStream_t stream)
        : program_(program), start_(start), pace_(pace), stream_(stream),
          anchors_(restore(program, start, kDecodeLanes, greedy)) {}

    // Turns of kTurnTokens at the prompt lane's start, each beside rounds of every other lane.
    Outcome suffixes() {
        Outcome out;
        for (std::size_t turn = 0; turn < kTurnTokens.size(); ++turn) {
            to_start(prompt_row());
            begin(prompt_lane(), turn_text(turn));
            rounds(out, kSuffixRounds);
            static_cast<void>(finish(prompt_lane(), out));
        }
        plain_image_ = out.images.at(kPlainTurn);
        plain_token_ = out.first_tokens.at(kPlainTurn);
        return out;
    }

    // Prompts of more than kStep tokens: their wide steps hold staging slots, the last one ends
    // the prompt.
    Outcome long_prompts() {
        constexpr std::array<std::int32_t, 2> kPromptTokens{kStep + 137, 2 * kStep + 64};
        Outcome out;
        for (std::size_t prompt = 0; prompt < kPromptTokens.size(); ++prompt) {
            to_start(prompt_row());
            prefill_beside(passage(static_cast<std::int32_t>(prompt) * 1500, kPromptTokens[prompt]),
                           out);
        }
        need_open_step(out);
        return out;
    }

    // A chat goes on in its lane right after a round it decoded in. Beside, that round's fold is
    // held, so the step and the next round's draft step start before it, and both must wait.
    Outcome continued_chat() {
        constexpr std::array<std::int32_t, 2> kChatTokens{64, 200};
        Outcome out;
        const nano::Lane lane = start_.lanes.front();
        for (std::size_t turn = 0; turn < kChatTokens.size(); ++turn) {
            std::optional<ninfer::test::FoldHold> hold;
            run_round(program_, decoding(), anchors_, out.rounds, Refill::Hold, [&] {
                if (pace_ == Pace::Beside) { hold.emplace(program_.state(), lane, kFoldHeld); }
            });
            ++out.rounds.finished;
            settle();
            // The chat continues from what the lane holds; reuse_lane reads the prefix's length.
            const Tokens prefix(static_cast<std::size_t>(program_.committed(lane)));
            program_.reuse_lane(lane, program_.state().reserved_tokens(lane), prefix, greedy(0));
            begin(lane,
                  passage(8000 + static_cast<std::int32_t>(turn) * kTextStride, kChatTokens[turn]));
            if (hold && !hold->held()) { out.fault = "the fold's hold ended before the step"; }
            Tokens others(anchors_.begin() + 1, anchors_.end());
            for (std::int32_t round = 0; round < kSuffixRounds; ++round) {
                run_round(program_, decoding().subspan(1), others, out.rounds, Refill::Hold);
                ++out.rounds.finished;
                settle();
                // Its GDP mixers read what the fold writes.
                if (hold && hold->held()) { out.fault = "a round did not wait for the held fold"; }
            }
            std::ranges::copy(others, anchors_.begin() + 1);
            anchors_.front() = finish(lane, out).next_token;
            hold.reset();
            rounds(out, kSuffixRounds);
        }
        return out;
    }

    // A wide step is dropped while it runs, as for a cancelled request; its lane then returns to
    // its start and answers the plain turn.
    Outcome cancelled_step() {
        Outcome out;
        to_start(prompt_row());
        begin(prompt_lane(), passage(3000, 2 * kStep));
        first_round(out);
        program_.drop_prefill_step();
        round(out);
        plain_turn(out, "the turn after the cancelled step");
        need_open_step(out);
        return out;
    }

    // The lane of a wide step closes while the step runs. A lane opened in its place holds the
    // start's image again and answers the plain turn.
    Outcome closed_step() {
        Outcome out;
        const std::size_t row = prompt_row();
        to_start(row);
        begin(prompt_lane(), passage(5000, 2 * kStep));
        first_round(out);
        const std::int64_t reserved = program_.state().reserved_tokens(prompt_lane());
        program_.close_lane(prompt_lane());
        round(out);
        reopen(row, reserved, out);
        plain_turn(out, "the turn of the lane opened after the close");
        need_open_step(out);
        return out;
    }

    // A lane whose prompt waits with the staging slots closes while a wide step of the prompt lane
    // reads them, and again right after a short step of it has started.
    Outcome closed_staging_owner() {
        Outcome out;
        anchors_.pop_back();
        const std::size_t row = anchors_.size();
        const auto hold_slots = [&] {
            to_start(row);
            settle();
            // One token more than the step keeps the prompt open, and with it the hold.
            static_cast<void>(program_.prefill_step(start_.lanes[row], passage(9000, kStep + 1),
                                                    kStep, nano::PrefillTail::Capture));
        };
        const std::int64_t reserved = program_.state().reserved_tokens(start_.lanes[row]);

        hold_slots();
        to_start(prompt_row());
        std::span<const std::int32_t> rest = passage(11000, kStep + 97);
        begin(prompt_lane(), rest);
        first_round(out);
        program_.close_lane(start_.lanes[row]);
        rounds(out, kWideRounds - 1);
        rest = rest.subspan(static_cast<std::size_t>(finish(prompt_lane(), out).consumed));
        prefill_beside(rest, out);
        reopen(row, reserved, out);

        hold_slots();
        to_start(prompt_row());
        begin(prompt_lane(), turn_text(kPlainTurn));
        program_.close_lane(start_.lanes[row]);
        rounds(out, kSuffixRounds);
        same_as_plain(finish(prompt_lane(), out), out, "the turn beside the owner's close");
        reopen(row, reserved, out);
        need_open_step(out);
        return out;
    }

    // What every lane that still decodes holds after the cases.
    Outcome lanes_at_end() {
        Outcome out;
        rounds(out, kSuffixRounds);
        for (const nano::Lane lane : decoding()) {
            out.images.push_back(image_of(program_, lane, stream_));
        }
        return out;
    }

private:
    [[nodiscard]] std::span<const nano::Lane> decoding() const {
        return std::span<const nano::Lane>(start_.lanes).first(anchors_.size());
    }

    [[nodiscard]] std::size_t prompt_row() const { return start_.lanes.size() - 1; }

    [[nodiscard]] nano::Lane prompt_lane() const { return start_.lanes.back(); }

    [[nodiscard]] std::span<const std::int32_t> passage(std::int32_t first,
                                                        std::int32_t tokens) const {
        return std::span<const std::int32_t>(start_.prompt)
            .subspan(static_cast<std::size_t>(first), static_cast<std::size_t>(tokens));
    }

    [[nodiscard]] std::span<const std::int32_t> turn_text(std::size_t turn) const {
        return passage(static_cast<std::int32_t>(turn) * kTextStride, kTurnTokens.at(turn));
    }

    // Alone, nothing of the last call is left on the device when the next one starts.
    void settle() const {
        if (pace_ == Pace::Alone) { CUDA_CHECK(cudaDeviceSynchronize()); }
    }

    // The Engine starts no background copies while a prompt has a lane, as one has here throughout.
    void round(Outcome& out) {
        run_round(program_, decoding(), anchors_, out.rounds, Refill::Hold);
        ++out.rounds.finished;
        settle();
    }

    void rounds(Outcome& out, std::int32_t count) {
        for (std::int32_t done = 0; done < count; ++done) { round(out); }
    }

    // The round after a wide step's start, and whether it left the step open.
    void first_round(Outcome& out) {
        round(out);
        ++out.wide_steps;
        out.outlasting += program_.prefill_step_finished() ? 0 : 1;
    }

    // Beside, a case named after an open step needs one that a whole round ran beside.
    void need_open_step(Outcome& out) const {
        if (pace_ == Pace::Beside && out.outlasting == 0 && out.fault.empty()) {
            out.fault = "not covered: every wide step had ended after its first round";
        }
    }

    // Returns the lane to its start, as a prompt.
    void to_start(std::size_t row) {
        const nano::Lane lane = start_.lanes[row];
        program_.reuse_lane(lane, program_.state().reserved_tokens(lane), start_.prefixes[row],
                            greedy(row), start_.images[row]->data());
    }

    // Starts the next step of the lane's prompt; alone, returns after its end.
    void begin(nano::Lane lane, std::span<const std::int32_t> remaining) {
        settle();
        program_.start_prefill_step(lane, remaining, kStep, nano::PrefillTail::Capture);
        while (pace_ == Pace::Alone && !program_.prefill_step_finished()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    nano::PrefillStep finish(nano::Lane lane, Outcome& out) {
        const nano::PrefillStep step = program_.finish_prefill_step();
        if (step.complete) { out.first_tokens.push_back(step.next_token); }
        out.images.push_back(image_of(program_, lane, stream_));
        return step;
    }

    // The rest of the prompt lane's prompt, each step beside rounds.
    void prefill_beside(std::span<const std::int32_t> rest, Outcome& out) {
        while (!rest.empty()) {
            const bool wide = rest.size() >= static_cast<std::size_t>(kStep);
            begin(prompt_lane(), rest);
            if (wide) { first_round(out); }
            rounds(out, wide ? kWideRounds - 1 : kSuffixRounds);
            rest = rest.subspan(static_cast<std::size_t>(finish(prompt_lane(), out).consumed));
        }
    }

    // The same lane state and text as the plain turn of suffixes() give its token and image.
    void same_as_plain(const nano::PrefillStep& step, Outcome& out, const char* name) const {
        if (step.next_token != plain_token_ || out.images.back() != plain_image_) {
            out.fault = std::string(name) + " differs from the same turn before it";
        }
    }

    void plain_turn(Outcome& out, const char* name) {
        to_start(prompt_row());
        begin(prompt_lane(), turn_text(kPlainTurn));
        rounds(out, kSuffixRounds);
        same_as_plain(finish(prompt_lane(), out), out, name);
    }

    // Opens a lane for the closed one of `row` and prefills its chat, as make_start did.
    void reopen(std::size_t row, std::int64_t reserved, Outcome& out) {
        settle();
        const std::optional<nano::Lane> lane = program_.open_lane(reserved, sampling(row));
        if (!lane) { throw std::runtime_error("no lane for the one that closed"); }
        start_.lanes[row] = *lane;
        append(program_, *lane, start_.prefixes[row]);
        out.images.push_back(image_of(program_, *lane, stream_));
        if (std::memcmp(out.images.back().data(), start_.images[row]->data(),
                        out.images.back().size()) != 0) {
            out.fault = "the lane opened after a close does not hold the start's image";
        }
    }

    nano::Program& program_;
    Start& start_;
    Pace pace_;
    cudaStream_t stream_;
    Tokens anchors_; // of the lanes that decode
    std::vector<std::byte> plain_image_;
    std::int32_t plain_token_ = -1;
};

struct StressCase {
    const char* name;
    Outcome (Stress::*run)();
};

constexpr std::array kStressCases = {
    StressCase{.name = "turns of 64 to 200 tokens", .run = &Stress::suffixes},
    StressCase{.name = "prompts of more than 4,096 tokens", .run = &Stress::long_prompts},
    StressCase{.name = "a chat goes on behind a held fold", .run = &Stress::continued_chat},
    StressCase{.name = "a step is cancelled while it runs", .run = &Stress::cancelled_step},
    StressCase{.name = "a step's lane closes while it runs", .run = &Stress::closed_step},
    StressCase{.name = "the staging slots' owner closes", .run = &Stress::closed_staging_owner},
    StressCase{.name = "every decoding lane afterwards", .run = &Stress::lanes_at_end}};

bool run_stress(const nano::LoadedModel& model, const Tokens& text, const char* pci,
                ninfer::DeviceContext& device) {
    nano::Program program(model, program_options(pci), device);
    if (!program.overlaps_prefill()) { throw std::runtime_error("no overlap with a helper"); }
    print_homes(program);
    Start start       = make_start(program, text, kStressLayout, device.stream);
    const char* stage = "the pass alone";
    try {
        std::vector<Outcome> alone;
        {
            Stress pass(program, start, Pace::Alone, device.stream);
            for (const StressCase& entry : kStressCases) {
                stage = entry.name;
                alone.push_back((pass.*entry.run)());
            }
        }
        const auto before = program.expert_cache()->uses(nano::ExpertTraffic::Prefill);
        Stress pass(program, start, Pace::Beside, device.stream);
        bool passed = true;
        for (std::size_t i = 0; i < kStressCases.size(); ++i) {
            stage                = kStressCases[i].name;
            const Outcome beside = (pass.*kStressCases[i].run)();
            std::string fault    = alone[i].fault.empty() ? beside.fault : alone[i].fault;
            if (fault.empty()) { fault = difference(alone[i], beside); }
            std::printf("stress C%d, %s: %lld rounds and %zu images compared, %d of %d wide steps "
                        "open after a round%s%s\n",
                        kDecodeLanes, stage, static_cast<long long>(beside.rounds.finished),
                        beside.images.size(), beside.outlasting, beside.wide_steps,
                        fault.empty() ? "" : "  FAIL: ", fault.c_str());
            std::fflush(stdout);
            alone[i] = Outcome{}; // frees its images
            passed   = passed && fault.empty();
        }
        const auto after = program.expert_cache()->uses(nano::ExpertTraffic::Prefill);
        print_uses("records of the steps beside rounds", after, before);
        if (after.demand_copies == before.demand_copies) {
            std::printf("stress: FAIL: not covered: no wide step staged a tail expert\n");
            passed = false;
        }
        return passed;
    } catch (const std::exception& error) {
        std::printf("stress C%d, %s: FAIL: %s\n", kDecodeLanes, stage, error.what());
        return false;
    }
}

// ---- --kv-pressure -------------------------------------------------------------------------

// The decoding lanes' reservations in whole KV extents beyond their start, as output windows
// that a server's requests take and give up: a longer one takes an extent from the expert cache
// once the pool has no free pages left, a shorter one lets the pool lend one back.
class Windows {
public:
    Windows(nano::Program& program, const Start& start) : program_(program), start_(start) {}

    // One extent more for the next lane with room for it; false if no lane has any.
    [[nodiscard]] bool grow() { return resize_next(1); }

    // One extent less for the next lane that has grown; false if none has.
    [[nodiscard]] bool shrink() { return resize_next(-1); }

private:
    [[nodiscard]] bool resize_next(std::int32_t extents) {
        const std::int32_t full = extents > 0 ? kIdleExtentsPerLane : 0;
        for (std::size_t tried = 0; tried < grown_.size(); ++tried) {
            const std::size_t row = next_;
            next_                 = (next_ + 1) % grown_.size();
            if (grown_[row] == full) { continue; }
            const nano::Lane lane = start_.lanes[row];
            program_.resize_lane(lane, program_.state().committed(lane),
                                 program_.state().reserved_tokens(lane) +
                                     std::int64_t{extents} * kExtentTokens);
            grown_[row] += extents;
            return true;
        }
        return false;
    }

    nano::Program& program_;
    const Start& start_;
    std::array<std::int32_t, kDecodeLanes>
        grown_{}; // extents per lane, at most kIdleExtentsPerLane
    std::size_t next_ = 0;
};

struct Pressure {
    bool same          = false; // the prefill's image is the one it has alone
    std::int32_t moved = 0;     // extents that changed hands
    // Those of them asked for while a step was open. A request that takes extents from the cache
    // waits for the step first (Program::resize_lane); one that returns them runs beside it.
    std::int32_t moved_open = 0;
};

// The prefill of kSteps steps beside rounds of every decoding lane. After each step's first round
// `window` changes one lane's reservation; the second round then runs with the cache as that left
// it. As beside a prefill on a server, only the slow refill fills the cache.
Pressure prefill_under_pressure(nano::Program& program, const Start& start, const Prefill& want,
                                const std::function<bool()>& window, cudaStream_t stream) {
    Tokens anchors        = restore(program, start, kDecodeLanes);
    const auto lanes      = std::span(start.lanes).first(static_cast<std::size_t>(kDecodeLanes));
    const nano::Lane lane = start.lanes.back();
    Rounds log;
    Pressure out;
    for (std::int32_t step = 0; step < kSteps; ++step) {
        program.start_prefill_step(lane, step_text(start, step), kStep, nano::PrefillTail::Capture);
        run_round(program, lanes, anchors, log, Refill::Hold);
        const bool open         = !program.prefill_step_finished();
        const std::int32_t held = program.extents().held_extents();
        if (window() && program.extents().held_extents() != held) {
            ++out.moved;
            out.moved_open += open ? 1 : 0;
        }
        run_round(program, lanes, anchors, log, Refill::Hold);
        static_cast<void>(program.finish_prefill_step());
    }
    out.same = image_of(program, lane, stream) == want.image;
    return out;
}

bool run_kv_pressure(const nano::LoadedModel& model, const Tokens& text, const char* pci,
                     ninfer::DeviceContext& device) {
    nano::ProgramOptions options = program_options(pci);
    options.mirror_any_expert    = true;
    nano::Program program(model, options, device);
    if (!program.overlaps_prefill()) { throw std::runtime_error("no overlap with a helper"); }
    print_homes(program);
    const Start start = make_start(program, text, kStepsLayout, device.stream);
    const char* stage = "the cache fills with mirrors";
    try {
        warm_up(program, start, device.stream);
        const Prefill want = prefill_alone(program, start, device.stream);
        bool passed        = check_mirrors(program, model, device.stream);
        program.allow_slow_expert_refill(true);
        const auto held = [&] { return program.extents().held_extents(); };
        // `when` says how the counted requests stood to their step.
        const auto line = [&](const Pressure& result, const char* when, bool mirrors_right) {
            const bool covered = result.moved_open > 0;
            std::printf("kv pressure, %s: %d extents changed hands, %d of them %s, the cache holds "
                        "%d of %d%s%s%s\n",
                        stage, result.moved, result.moved_open, when, held(),
                        program.extents().extents(),
                        result.same ? "" : "  FAIL: the prefill's result differs",
                        mirrors_right ? "" : "  FAIL: wrong mirrors or masks",
                        covered ? ""
                                : "  FAIL: not covered: no extent moved for a request made "
                                  "while a step was open");
            std::fflush(stdout);
            return result.same && mirrors_right && covered;
        };

        stage = "the windows nearly fill the pool";
        Windows windows(program, start);
        const std::int32_t lent = held();
        while (held() > kSteps && windows.grow()) {}
        std::printf("kv pressure, %s: the cache keeps %d of the %d extents it held\n", stage,
                    held(), lent);
        if (held() == 0 || held() > kSteps) {
            std::printf("kv pressure, %s: FAIL: not covered: the cache does not keep 1 to %d "
                        "extents for the steps\n",
                        stage, kSteps);
            passed = false;
        }

        stage                = "windows grow beside prefill steps";
        const Pressure taken = prefill_under_pressure(
            program, start, want, [&] { return held() > 0 && windows.grow(); }, device.stream);
        passed = line(taken, "asked for while a step was open",
                      check_mirrors(program, model, device.stream, MirrorCount::Any)) &&
                 passed;

        stage                   = "windows shrink beside prefill steps";
        const Pressure returned = prefill_under_pressure(
            program, start, want, [&] { return windows.shrink(); }, device.stream);
        passed = line(returned, "while a step was open",
                      check_mirrors(program, model, device.stream, MirrorCount::Any)) &&
                 passed;

        stage               = "the prefill alone afterwards";
        const Prefill again = prefill_alone(program, start, device.stream);
        const bool right    = check_mirrors(program, model, device.stream, MirrorCount::Any);
        std::printf("kv pressure, %s:%s%s\n", stage,
                    again.image == want.image ? " as before" : " FAIL: the result differs",
                    right ? "" : "  FAIL: wrong mirrors or masks");
        return passed && right && again.image == want.image;
    } catch (const std::exception& error) {
        std::printf("kv pressure, %s: FAIL: %s\n", stage, error.what());
        return false;
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::span arguments(argv, static_cast<std::size_t>(argc));
    const std::string_view mode = argc == 2 ? arguments[1] : "";
    const bool widths           = mode == "--widths";
    const bool check            = mode == "--widths-check";
    const bool mirrors          = mode == "--mirrors";
    const bool stress           = mode == "--stress";
    const bool pressure         = mode == "--kv-pressure";
    if (argc > 1 && !widths && !check && !mirrors && !stress && !pressure) {
        std::cerr << "usage: " << arguments[0]
                  << " [--widths | --widths-check | --mirrors | --stress | --kv-pressure]\n";
        return 2;
    }
    const char* weights = std::getenv("NINFER_MISTRAL5_NANO_WEIGHTS");
    const char* pci     = std::getenv("NINFER_MISTRAL5_NANO_HELPER_PCI");
    if (weights == nullptr || *weights == '\0' || pci == nullptr || *pci == '\0') {
        std::cout << "skip: set NINFER_MISTRAL5_NANO_WEIGHTS and NINFER_MISTRAL5_NANO_HELPER_PCI\n";
        return 77;
    }
    // Before the first CUDA call: streams of the two Forwards that share one of the default 8
    // hardware queues wait for each other without need.
    if (setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32", 0) != 0) {
        std::perror("setenv");
        return 1;
    }
    try {
        ninfer::DeviceContext device(0);
        const ninfer::artifact::Reader reader(weights);
        const nano::LoadedModel model(reader, device);
        const Tokens text = natural_text(model);
        if (widths || check) {
            const bool same = widths ? measure_widths(model, text, pci, device)
                                     : check_widths(model, text, pci, device);
            std::cout << (same ? "OK" : "FAIL") << " mistral5_nano suffix widths on both cards\n";
            return same ? 0 : 1;
        }
        if (mirrors) {
            const bool right = run_mirrors(model, text, pci, device);
            std::cout << (right ? "OK" : "FAIL") << " mistral5_nano mirrors of any expert\n";
            return right ? 0 : 1;
        }
        if (stress) {
            const bool same = run_stress(model, text, pci, device);
            std::cout << (same ? "OK" : "FAIL") << " mistral5_nano overlap stress on both cards\n";
            return same ? 0 : 1;
        }
        if (pressure) {
            const bool right = run_kv_pressure(model, text, pci, device);
            std::cout << (right ? "OK" : "FAIL")
                      << " mistral5_nano KV pressure with mirrors of any expert\n";
            return right ? 0 : 1;
        }
        const Turns turns = take_turns(model, text, pci, device);
        bool passed       = true;
        for (const Setting& setting : kSettings) {
            passed = run(model, text, pci, setting, turns, device) && passed;
        }
        std::cout << (passed ? "OK" : "FAIL") << " mistral5_nano overlap on both cards\n";
        return passed ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
