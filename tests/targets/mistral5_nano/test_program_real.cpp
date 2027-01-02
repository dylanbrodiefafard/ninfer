// Mistral 5 Nano Program on the real artifact: the lane
// lifecycle the Engine adapter drives, checked through the lanes' retained tail hidden states and
// the BF16 output head's logits of them.
//
//   batched   A lane decoding teacher-forced among other lanes (one round of B = 3 columns, the
//             snapshot GDP and convolution routes and B-column routed experts) follows the solo
//             lane's distributions (one column, the in-place routes): the same argmax at every
//             step and logits within a bounded difference. The two routes differ in reduction
//             order, so the criterion is behavioral, not bitwise.
//   fork      A lane forked by State::copy_prefix and reuse_lane continues exactly as its
//             source: bitwise equal tail hidden states at every step of equal solo rounds.
//   reuse     A lane rewound to its prompt frontier from a packed continuation image (reuse_lane
//             after decoding past it) repeats its first continuation bitwise.
//   masked    Under a random eligibility mask per step, whose tokens are mostly far from the
//             distribution's best, every greedily sampled token, the first one from the retained
//             tail included, is the BF16 head's best allowed one up to one rounding step of its
//             logit. The reported alternatives carry the BF16 head's log probabilities. The case
//             fails if the NVFP4 head alone would have passed either check. It also runs on
//             the adaptive Program below, whose masked rounds are K0.
//   score     Program::score gives the BF16 head's log probabilities of the prompt's tokens.
//
// Then, on a pool of six whole KV extents, all lent to the expert residency as copy slots at
// startup:
//
//   lend      A short lane takes back the lowest extent, a second lane over a whole lane's
//             capacity maps pages that held expert copies (DSA reads no slot before writing it),
//             and closing both lends the extents back, after which a third lane decodes. Each
//             continuation is the solo one bitwise, since expert placement changes no output bit,
//             and copy slots serve routed records.
//
// Then, on a Program with the MTP drafter at a fixed three drafts per round:
//
//   mtp       Greedy speculative decoding, alone and among other lanes, publishes the solo
//             greedy continuation: drafting and verification change how many tokens a round
//             publishes, never which; a case that drafts nothing fails, and so does a batched
//             prose row accepting under half the solo lane's drafts. The verification routes
//             differ from the solo lane's in reduction order, so the criterion is the argmax
//             sequence, as in `batched`.
//   discard   A speculative round resolved with count 0 leaves the lane's continuation image
//             byte-identical, and the lane then continues the solo continuation.
//
// Then, on a Program with the adaptive MTP drafter (K0-3):
//
//   adaptive  Greedy decoding under the chain controller publishes the solo greedy continuation.
//   forced    Forced counts K0, K3, K1 and K0 (one round each, repeated) run their own width
//             with the drafter enabled (K0 included), switch freely, publish the solo greedy
//             continuation, and age the request's evidence at K0 without a trial; a Preserve image
//             carries the evidence exactly, a Checkpoint image only its law, and an image whose
//             counts are invalid is rejected.
//
// Then, on a Program with the drafter whose prefill chunk spans two forward sub-chunks:
//
//   subchunk  A prompt of kSubChunkTokens + 300 tokens appended in one chunk (run block by block
//             over two sub-chunks with one expert table per MoE block) leaves the continuation
//             image and the whole KV pages (every attention block's rows and the MTP history
//             rows) of the same prompt appended in two steps byte for byte, and both lanes then
//             decode the same speculative rounds.
//
// Exit 77 when NINFER_MISTRAL5_NANO_WEIGHTS is unset.

#include "targets/mistral5/impl/runtime/program.h"

#include NINFER_MISTRAL5_LEAF_MODEL

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "ninfer/ops/bf16_projection.h"
#include "ninfer/ops/dsa.h"
#include "ninfer/ops/linear.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace nano = ninfer::targets::mistral5_nano;

// Two 45-token chat prompts (reasoning effort high), prose and code, from the S1 reference set.
constexpr std::array<std::int32_t, 45> kProse{
    1,     36,    3745,   69242, 1322,   7435, 1719,   1449,  1557,  1418,  34037, 23665,
    37,    3,     212988, 1376,  1263,   2092, 79057,  11564, 1263,  57031, 32016, 1721,
    51720, 14469, 1320,   1263,  214051, 2936, 11733,  27177, 36177, 3974,  2906,  1721,
    4609,  1913,  1046,   11624, 1263,   9210, 180486, 1046,  4};
constexpr std::array<std::int32_t, 45> kCode{
    1,     36,   3745,  69242, 1322,  7435, 1719,  1449,  1557,  1418,   34037, 23665,
    37,    3,    19089, 1263,  19553, 2663, 1721,  40383, 1264,  115124, 58291, 1320,
    1263,  3381, 1398,  1638,  5969,  1044, 3208,  1093,  30650, 1044,   26787, 3644,
    41612, 1044, 1413,  10401, 4195,  3273, 10422, 1046,  4};

// Decode steps each case follows.
constexpr std::int32_t kSteps = 16;
// Every lane's reservation: a prompt and its continuation.
constexpr std::int64_t kReserve = static_cast<std::int64_t>(kProse.size()) + kSteps + 1;
// The pinned host expert pool: correctness does not depend on how many records it holds (the
// rest are read from the artifact), and a fixed pool keeps the test's host footprint bounded.
constexpr std::size_t kExpertHostBytes = std::size_t{8} << 30;
// The lend case's pool: two lanes of three extents each.
constexpr std::int32_t kLendExtents = 6;
// Batched-against-solo bound on a step's largest logit difference, in units of the solo step's
// largest logit magnitude: about five BF16 steps at that magnitude (the routes measure 0.0075).
constexpr double kBatchedRelativeBound = 0.02;

// Bound on the mean absolute error of log probabilities taken from the BF16 head: different routes
// round a logit to neighbouring BF16 values at times, a step of 0.0625 to 0.125 at the best logits.
constexpr double kLogprobBound = 0.03;

using Hidden = std::vector<std::uint16_t>; // one BF16 tail hidden column
using Logits = std::vector<std::uint16_t>; // one BF16 logit column

struct Trace {
    std::vector<std::int32_t> tokens; // the sampled token after each step, the first from prefill
    std::vector<Hidden> hidden;       // the tail hidden state each token was sampled from
};

Hidden tail_hidden(nano::Program& program, nano::Lane lane, cudaStream_t stream) {
    const ninfer::Tensor tail = program.state().tail_hidden(lane);
    Hidden host(static_cast<std::size_t>(tail.numel()));
    CUDA_CHECK(
        cudaMemcpyAsync(host.data(), tail.data, tail.bytes(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return host;
}

enum class Head { Bf16, Nvfp4 };

// One output head's logits of a tail hidden state, every token computed by that head.
Logits head_logits(const nano::LoadedModel& model, Head head, const Hidden& hidden,
                   cudaStream_t stream) {
    const nano::ModelView& view = model.view();
    ninfer::DeviceBuffer input(hidden.size() * sizeof(std::uint16_t));
    input.copy_from_host(hidden.data(), input.bytes);
    const std::int32_t rows = view.exact_head.ne[1];
    ninfer::DeviceBuffer output(static_cast<std::size_t>(rows) * sizeof(std::uint16_t));
    const ninfer::Tensor x(input.p, ninfer::DType::BF16,
                           {static_cast<std::int32_t>(hidden.size()), 1});
    ninfer::Tensor y(output.p, ninfer::DType::BF16, {rows, 1});
    if (head == Head::Bf16) {
        ninfer::ops::bf16_projection(x, view.exact_head, y, stream);
    } else {
        ninfer::ops::linear(x, view.head, y, stream);
    }
    Logits host(static_cast<std::size_t>(rows));
    CUDA_CHECK(
        cudaMemcpyAsync(host.data(), output.p, output.bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return host;
}

float bf16_value(std::uint16_t bits) {
    const std::uint32_t word = std::uint32_t{bits} << 16;
    float value              = 0.0F;
    std::memcpy(&value, &word, sizeof(value));
    return value;
}

std::int32_t argmax(const Logits& logits) {
    std::int32_t best = 0;
    for (std::size_t v = 1; v < logits.size(); ++v) {
        if (bf16_value(logits[v]) > bf16_value(logits[static_cast<std::size_t>(best)])) {
            best = static_cast<std::int32_t>(v);
        }
    }
    return best;
}

// The log probabilities of a logit column over the token domain, in FP64.
std::vector<double> log_softmax(const Logits& logits) {
    std::vector<double> out(static_cast<std::size_t>(nano::kTokenDomain));
    double top = -std::numeric_limits<double>::infinity();
    for (std::size_t v = 0; v < out.size(); ++v) {
        out[v] = static_cast<double>(bf16_value(logits[v]));
        top    = std::max(top, out[v]);
    }
    double sum = 0.0;
    for (const double value : out) { sum += std::exp(value - top); }
    for (double& value : out) { value -= top + std::log(sum); }
    return out;
}

// Opens a greedy lane and appends the whole prompt, which samples the first token.
nano::Lane open_prompt(nano::Program& program, std::span<const std::int32_t> prompt, Trace& trace,
                       cudaStream_t stream) {
    const std::optional<nano::Lane> lane = program.open_lane(kReserve, nano::LaneSampling{});
    if (!lane.has_value()) { throw std::runtime_error("no lane for a prompt"); }
    const nano::PrefillStep step = program.prefill_step(*lane, prompt);
    if (!step.complete) { throw std::runtime_error("the prompt took more than one step"); }
    trace.tokens.push_back(step.next_token);
    trace.hidden.push_back(tail_hidden(program, *lane, stream));
    return *lane;
}

// One round over `lanes`; anchors[i] is lane i's input. Appends each lane's sampled token and
// tail hidden state to its trace.
void round(nano::Program& program, std::span<const nano::Lane> lanes,
           std::span<const std::int32_t> anchors, std::span<Trace* const> traces,
           cudaStream_t stream) {
    const std::vector<std::uint32_t> limits(lanes.size(), 1);
    const nano::RoundRows rows =
        program.decode_round(lanes, anchors, limits, nano::RoundLogprobs::Skip);
    const std::vector<std::int32_t> sampled(rows.tokens.begin(), rows.tokens.end());
    program.resolve_round(rows.counts);
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        traces[i]->tokens.push_back(sampled[i]);
        traces[i]->hidden.push_back(tail_hidden(program, lanes[i], stream));
    }
}

// Decodes a lane alone for kSteps greedy steps from its trace's last token.
void decode_solo(nano::Program& program, nano::Lane lane, Trace& trace, cudaStream_t stream) {
    const std::array lanes{lane};
    const std::array<Trace*, 1> traces{&trace};
    for (std::int32_t step = 0; step < kSteps; ++step) {
        const std::array anchors{trace.tokens.back()};
        round(program, lanes, anchors, traces, stream);
    }
}

int expect_bitwise(const std::string& name, const Trace& got, const Trace& want) {
    if (got.tokens != want.tokens) {
        std::cerr << "FAIL: " << name << ": the sampled tokens differ\n";
        return 1;
    }
    for (std::size_t step = 0; step < want.hidden.size(); ++step) {
        if (got.hidden[step] != want.hidden[step]) {
            std::cerr << "FAIL: " << name << ": the tail hidden states differ at step " << step
                      << '\n';
            return 1;
        }
    }
    std::cout << "ok " << name << ": " << want.tokens.size() << " steps bitwise equal\n";
    return 0;
}

// The solo greedy continuation of the prose prompt, the reference of every case.
Trace solo_reference(nano::Program& program, cudaStream_t stream) {
    Trace trace;
    const nano::Lane lane = open_prompt(program, kProse, trace, stream);
    decode_solo(program, lane, trace, stream);
    program.close_lane(lane);
    return trace;
}

int batched_case(nano::Program& program, const nano::LoadedModel& model, const Trace& solo,
                 cudaStream_t stream) {
    // Lanes 0 and 2 decode the prose prompt teacher-forced by the solo continuation; lane 1
    // decodes the code prompt greedily between them.
    Trace first;
    Trace code;
    Trace last;
    const std::array lanes{open_prompt(program, kProse, first, stream),
                           open_prompt(program, kCode, code, stream),
                           open_prompt(program, kProse, last, stream)};
    const std::array<Trace*, 3> traces{&first, &code, &last};
    for (std::int32_t step = 0; step < kSteps; ++step) {
        const std::size_t s = static_cast<std::size_t>(step);
        const std::array anchors{solo.tokens[s], code.tokens.back(), solo.tokens[s]};
        round(program, lanes, anchors, traces, stream);
    }
    for (const nano::Lane lane : lanes) { program.close_lane(lane); }

    int failures = 0;
    for (const Trace* trace : {&first, &last}) {
        double worst = 0.0;
        // Step 0 is the prefill tail, which the batched lanes compute exactly as the solo lane.
        for (std::size_t step = 0; step < solo.hidden.size(); ++step) {
            const Logits want = head_logits(model, Head::Bf16, solo.hidden[step], stream);
            const Logits got  = head_logits(model, Head::Bf16, trace->hidden[step], stream);
            if (argmax(got) != argmax(want)) {
                std::cerr << "FAIL: batched: the argmax differs from solo at step " << step << '\n';
                ++failures;
            }
            double scale = 0.0;
            double diff  = 0.0;
            for (std::size_t v = 0; v < want.size(); ++v) {
                scale = std::max(scale, std::abs(static_cast<double>(bf16_value(want[v]))));
                diff  = std::max(diff, std::abs(static_cast<double>(bf16_value(got[v])) -
                                                static_cast<double>(bf16_value(want[v]))));
            }
            worst = std::max(worst, diff / scale);
        }
        std::cout << (worst <= kBatchedRelativeBound ? "ok" : "FAIL")
                  << " batched: largest logit difference " << worst
                  << " of the step's largest logit (bound " << kBatchedRelativeBound << ")\n";
        failures += worst <= kBatchedRelativeBound ? 0 : 1;
    }
    return failures;
}

int fork_case(nano::Program& program, const Trace& solo, cudaStream_t stream) {
    Trace source;
    const nano::Lane from              = open_prompt(program, kProse, source, stream);
    const std::optional<nano::Lane> to = program.open_lane(kReserve, nano::LaneSampling{});
    if (!to.has_value()) { throw std::runtime_error("no lane for the fork"); }
    const auto frontier = static_cast<std::int32_t>(kProse.size());
    program.state().copy_prefix(*to, from, frontier, stream);
    program.reuse_lane(*to, kReserve, kProse, nano::LaneSampling{});
    Trace forked;
    const nano::PrefillStep step = program.finish_prompt(*to);
    forked.tokens.push_back(step.next_token);
    forked.hidden.push_back(tail_hidden(program, *to, stream));
    decode_solo(program, from, source, stream);
    decode_solo(program, *to, forked, stream);
    program.close_lane(from);
    program.close_lane(*to);
    return expect_bitwise("solo repeat", source, solo) + expect_bitwise("fork", forked, solo);
}

// Opens a greedy lane reserving `reserve` tokens, appends the prose prompt and decodes it alone.
Trace decode_prose(nano::Program& program, std::int64_t reserve, nano::Lane& lane,
                   cudaStream_t stream) {
    const std::optional<nano::Lane> opened = program.open_lane(reserve, nano::LaneSampling{});
    if (!opened.has_value()) { throw std::runtime_error("no lane for a prompt"); }
    lane                         = *opened;
    const nano::PrefillStep step = program.prefill_step(lane, kProse);
    if (!step.complete) { throw std::runtime_error("the prompt took more than one step"); }
    Trace trace;
    trace.tokens.push_back(step.next_token);
    trace.hidden.push_back(tail_hidden(program, lane, stream));
    decode_solo(program, lane, trace, stream);
    return trace;
}

int lend_case(nano::Program& program, const Trace& solo, cudaStream_t stream) {
    const nano::KvExtents& extents = program.extents();
    int failures                   = 0;
    const auto expect              = [&](bool ok, const std::string& what) {
        std::cout << (ok ? "ok" : "FAIL") << " lend: " << what << '\n';
        failures += ok ? 0 : 1;
    };
    expect(extents.extents() == kLendExtents && extents.lendable_extents() == kLendExtents &&
               program.experts().copy_slots() >= kLendExtents * extents.slots_per_extent() &&
               program.experts().held_copy_slots() == program.experts().copy_slots(),
           "every extent starts with the residency");
    const auto copy_hits = [&program] {
        const nano::ExpertResidencyStats& stats = program.experts().stats();
        return stats.decode.copy_hits + stats.prefill.copy_hits;
    };
    const std::uint64_t initial_copy_hits = copy_hits();
    nano::Lane short_lane                 = -1;
    failures += expect_bitwise("lend: short lane",
                               decode_prose(program, kReserve, short_lane, stream), solo);
    nano::Lane wide_lane = -1;
    failures += expect_bitwise(
        "lend: lane over taken-back copy slots",
        decode_prose(program, program.state().lane_capacity(), wide_lane, stream), solo);
    expect(program.experts().held_copy_slots() < program.experts().copy_slots(),
           "a full-context lane takes copy slots back");
    program.close_lane(wide_lane);
    program.close_lane(short_lane);
    expect(extents.lendable_extents() == kLendExtents, "closed lanes leave every extent lendable");
    nano::Lane third_lane = -1;
    failures += expect_bitwise("lend: lane after give_back",
                               decode_prose(program, kReserve, third_lane, stream), solo);
    program.close_lane(third_lane);
    expect(copy_hits() > initial_copy_hits, "copy slots served routed records");
    return failures;
}

int reuse_case(nano::Program& program, const Trace& solo, cudaStream_t stream) {
    Trace first;
    const nano::Lane lane = open_prompt(program, kProse, first, stream);
    ninfer::PinnedHostBuffer image(program.state().continuation_bytes());
    program.state().pack_continuation(lane, image.data(), stream, nano::HazardEvidence::Checkpoint);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    decode_solo(program, lane, first, stream);
    // The lane's GDP state and tail have moved past the prompt; the image rewinds them.
    program.reuse_lane(lane, kReserve, kProse, nano::LaneSampling{}, image.data());
    Trace again;
    const nano::PrefillStep step = program.finish_prompt(lane);
    again.tokens.push_back(step.next_token);
    again.hidden.push_back(tail_hidden(program, lane, stream));
    decode_solo(program, lane, again, stream);
    program.close_lane(lane);
    return expect_bitwise("reuse", again, solo);
}

// Decodes `lanes` greedily with speculative rounds until each trace holds kSteps tokens past its
// first, each round licensing at most the tokens a lane still needs. Returns the rounds run.
std::int32_t decode_speculative(nano::Program& program, std::span<const nano::Lane> lanes,
                                std::span<Trace* const> traces) {
    const auto wanted   = static_cast<std::size_t>(kSteps) + 1;
    std::int32_t rounds = 0;
    for (;;) {
        std::vector<nano::Lane> rows;
        std::vector<Trace*> row_traces;
        std::vector<std::int32_t> anchors;
        std::vector<std::uint32_t> limits;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            if (traces[i]->tokens.size() >= wanted) { continue; }
            rows.push_back(lanes[i]);
            row_traces.push_back(traces[i]);
            anchors.push_back(traces[i]->tokens.back());
            limits.push_back(static_cast<std::uint32_t>(wanted - traces[i]->tokens.size()));
        }
        if (rows.empty()) { return rounds; }
        const nano::RoundRows packet =
            program.decode_round(rows, anchors, limits, nano::RoundLogprobs::Skip);
        const std::vector<std::int32_t> counts(packet.counts.begin(), packet.counts.end());
        for (std::size_t row = 0; row < rows.size(); ++row) {
            const auto first =
                packet.tokens.begin() +
                static_cast<std::ptrdiff_t>(row * static_cast<std::size_t>(packet.width));
            row_traces[row]->tokens.insert(row_traces[row]->tokens.end(), first,
                                           first + counts[row]);
        }
        program.resolve_round(counts);
        ++rounds;
    }
}

int expect_tokens(const std::string& name, const Trace& got, const Trace& want) {
    if (got.tokens != want.tokens) {
        for (std::size_t i = 0; i < std::min(got.tokens.size(), want.tokens.size()); ++i) {
            if (got.tokens[i] != want.tokens[i]) {
                std::cerr << "FAIL: " << name << ": token " << i << " is " << got.tokens[i]
                          << ", solo greedy " << want.tokens[i] << '\n';
                return 1;
            }
        }
        std::cerr << "FAIL: " << name << ": " << got.tokens.size() << " tokens, solo "
                  << want.tokens.size() << '\n';
        return 1;
    }
    return 0;
}

int mtp_case(nano::Program& program, const Trace& solo, cudaStream_t stream) {
    Trace alone;
    const nano::Lane lane = open_prompt(program, kProse, alone, stream);
    const std::array solo_lanes{lane};
    const std::array<Trace*, 1> solo_traces{&alone};
    const std::int32_t solo_rounds       = decode_speculative(program, solo_lanes, solo_traces);
    const ninfer::SpeculativeStats stats = program.speculative_stats(lane);
    program.close_lane(lane);
    int failures = expect_tokens("mtp solo", alone, solo);
    if (stats.drafted_tokens == 0) {
        std::cout << "FAIL mtp solo: no round drafted, so nothing was verified\n";
        ++failures;
    }
    std::cout << (failures == 0 ? "ok" : "FAIL") << " mtp solo: " << kSteps << " tokens in "
              << solo_rounds << " rounds, " << stats.accepted_tokens << " of "
              << stats.drafted_tokens << " drafts accepted\n";

    Trace first;
    Trace code;
    Trace last;
    const std::array lanes{open_prompt(program, kProse, first, stream),
                           open_prompt(program, kCode, code, stream),
                           open_prompt(program, kProse, last, stream)};
    const std::array<Trace*, 3> traces{&first, &code, &last};
    const std::int32_t rounds = decode_speculative(program, lanes, traces);
    std::uint64_t accepted    = 0;
    std::uint64_t drafted     = 0;
    std::array<std::uint64_t, 3> lane_accepted{};
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const nano::Lane open                     = lanes.at(row);
        const ninfer::SpeculativeStats lane_stats = program.speculative_stats(open);
        lane_accepted.at(row)                     = lane_stats.accepted_tokens;
        accepted += lane_stats.accepted_tokens;
        drafted += lane_stats.drafted_tokens;
        std::cout << "  lane " << open << " rounds per draft count:";
        for (const std::uint64_t n : lane_stats.rounds_per_draft) { std::cout << ' ' << n; }
        std::cout << '\n';
        program.close_lane(open);
    }
    int batched =
        expect_tokens("mtp batched", first, solo) + expect_tokens("mtp batched", last, solo);
    if (drafted == 0) {
        std::cout << "FAIL mtp batched: no round drafted, so nothing was verified\n";
        ++batched;
    }
    // Verification rejects a draft scored against another row, so misrouted drafts keep the
    // output and show only as lost acceptance: the prose rows decode the solo lane's prompt and
    // must accept at least half of what it accepted.
    for (const std::size_t row : {std::size_t{0}, std::size_t{2}}) {
        if (2 * lane_accepted.at(row) < stats.accepted_tokens) {
            std::cout << "FAIL mtp batched: prose row " << row << " accepted "
                      << lane_accepted.at(row) << " drafts, the solo lane " << stats.accepted_tokens
                      << '\n';
            ++batched;
        }
    }
    std::cout << (batched == 0 ? "ok" : "FAIL") << " mtp batched: three lanes in " << rounds
              << " rounds, " << accepted << " of " << drafted << " drafts accepted\n";
    return failures + batched;
}

int discard_case(nano::Program& program, const Trace& solo, cudaStream_t stream) {
    Trace trace;
    const nano::Lane lane   = open_prompt(program, kProse, trace, stream);
    const std::size_t bytes = program.state().continuation_bytes();
    ninfer::PinnedHostBuffer before(bytes);
    ninfer::PinnedHostBuffer after(bytes);
    program.state().pack_continuation(lane, before.data(), stream,
                                      nano::HazardEvidence::Checkpoint);
    const std::array lanes{lane};
    const std::array anchors{trace.tokens.back()};
    const std::array<std::uint32_t, 1> limits{static_cast<std::uint32_t>(kSteps)};
    static_cast<void>(program.decode_round(lanes, anchors, limits, nano::RoundLogprobs::Skip));
    const std::array<std::int32_t, 1> discard{0};
    program.resolve_round(discard);
    program.state().pack_continuation(lane, after.data(), stream, nano::HazardEvidence::Checkpoint);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int failures = 0;
    if (program.committed(lane) != static_cast<std::int32_t>(kProse.size()) ||
        std::memcmp(before.data(), after.data(), bytes) != 0) {
        std::cerr << "FAIL: discard: the round changed the lane's committed state\n";
        ++failures;
    }
    const std::array<Trace*, 1> traces{&trace};
    static_cast<void>(decode_speculative(program, lanes, traces));
    program.close_lane(lane);
    failures += expect_tokens("discard", trace, solo);
    std::cout << (failures == 0 ? "ok" : "FAIL")
              << " discard: state unchanged, then the solo continuation\n";
    return failures;
}

// Whether two evidence values hold the same counts, law and last arm.
bool same_evidence(const nano::MtpLaneState& a, const nano::MtpLaneState& b) {
    const auto same = [](const auto& x, const auto& y) {
        return x.success == y.success && x.trials == y.trials;
    };
    return std::equal(a.adaptive.common.begin(), a.adaptive.common.end(), b.adaptive.common.begin(),
                      same) &&
           std::equal(a.adaptive.width.begin(), a.adaptive.width.end(), b.adaptive.width.begin(),
                      same) &&
           a.adaptive.law == b.adaptive.law && a.adaptive.last_arm == b.adaptive.last_arm;
}

int adaptive_case(nano::Program& program, const Trace& solo, cudaStream_t stream) {
    Trace trace;
    const nano::Lane lane = open_prompt(program, kProse, trace, stream);
    const std::array lanes{lane};
    const std::array<Trace*, 1> traces{&trace};
    const std::int32_t rounds            = decode_speculative(program, lanes, traces);
    const ninfer::SpeculativeStats stats = program.speculative_stats(lane);
    program.close_lane(lane);
    const int failures = expect_tokens("adaptive", trace, solo);
    std::cout << (failures == 0 ? "ok" : "FAIL") << " adaptive: " << kSteps << " tokens in "
              << rounds << " rounds, rounds per draft count:";
    for (const std::uint64_t n : stats.rounds_per_draft) { std::cout << ' ' << n; }
    std::cout << '\n';
    return failures;
}

// Decodes the prose prompt greedily under a random mask per step and checks every sampled token
// against both heads' logits of the tail it was sampled from.
int masked_case(const std::string& name, nano::Program& program, const nano::LoadedModel& model,
                cudaStream_t stream) {
    constexpr std::size_t kAllowed = 300;
    std::mt19937 random(7);
    std::uniform_int_distribution<std::int32_t> pick(0, nano::kTokenDomain - 1);
    const std::optional<nano::Lane> lane = program.open_lane(kReserve, nano::LaneSampling{});
    if (!lane.has_value()) { throw std::runtime_error("no lane for a prompt"); }
    std::vector<std::int32_t> allowed(kAllowed);
    const auto arm_mask = [&] {
        std::vector<std::uint32_t> words(static_cast<std::size_t>(nano::kAllowedTokenWords));
        for (std::int32_t& token : allowed) {
            token = pick(random);
            words[static_cast<std::size_t>(token / 32)] |= 1U << (token % 32);
        }
        std::ranges::sort(allowed);
        program.set_allowed_tokens(*lane, words);
    };
    const auto best = [&allowed](const Logits& logits) {
        return *std::ranges::max_element(allowed, {}, [&logits](std::int32_t token) {
            return bf16_value(logits[static_cast<std::size_t>(token)]);
        });
    };
    int failures            = 0;
    int nvfp4_differs       = 0;
    double reported_error   = 0.0; // mean absolute log-probability error of the alternatives
    double rough_error      = 0.0; // the same if the NVFP4 head alone computed them
    double reported         = 0.0;
    const auto check_sample = [&](std::int32_t token) {
        const Hidden hidden = tail_hidden(program, *lane, stream);
        const Logits exact  = head_logits(model, Head::Bf16, hidden, stream);
        const auto value    = [&exact](std::int32_t id) {
            return bf16_value(exact[static_cast<std::size_t>(id)]);
        };
        const float top = value(best(exact));
        // The two BF16 routes round different FP32 reduction orders, so equal sums may differ by
        // one step of the BF16 significand's eight bits.
        const float step = std::ldexp(1.0F, std::ilogb(top) - 7);
        if (!std::ranges::binary_search(allowed, token) || value(token) < top - step) {
            std::cerr << "FAIL: " << name << ": sampled token " << token << " with logit "
                      << value(token) << ", the best allowed one has " << top << '\n';
            ++failures;
        }
        const Logits approximate = head_logits(model, Head::Nvfp4, hidden, stream);
        nvfp4_differs += value(best(approximate)) < top - step ? 1 : 0;
    };
    arm_mask();
    const nano::PrefillStep first = program.prefill_step(*lane, kProse);
    check_sample(first.next_token);
    std::int32_t anchor = first.next_token;
    const std::array lanes{*lane};
    constexpr std::array<std::uint32_t, 1> kLimits{4};
    for (std::int32_t step = 0; step < kSteps; ++step) {
        arm_mask();
        const std::array anchors{anchor};
        const nano::RoundRows rows =
            program.decode_round(lanes, anchors, kLimits, nano::RoundLogprobs::Report);
        if (rows.width != 1) {
            throw std::runtime_error("a round under a mask without a session drafted");
        }
        anchor = rows.tokens[0];
        const std::vector<std::int32_t> top_ids(rows.top_ids.begin(), rows.top_ids.end());
        const std::vector<float> top_logprobs(rows.top_logprobs.begin(), rows.top_logprobs.end());
        program.resolve_round(rows.counts);
        check_sample(anchor);
        // The reported alternatives describe the unmasked distribution.
        const Hidden hidden = tail_hidden(program, *lane, stream);
        const std::vector<double> want =
            log_softmax(head_logits(model, Head::Bf16, hidden, stream));
        const std::vector<double> rough =
            log_softmax(head_logits(model, Head::Nvfp4, hidden, stream));
        for (std::size_t i = 0; i < top_ids.size(); ++i) {
            const auto id = static_cast<std::size_t>(top_ids[i]);
            reported_error += std::abs(static_cast<double>(top_logprobs[i]) - want[id]);
            rough_error += std::abs(rough[id] - want[id]);
            ++reported;
        }
    }
    reported_error /= reported;
    rough_error /= reported;
    if (reported_error > kLogprobBound || rough_error <= kLogprobBound) {
        std::cerr << "FAIL: " << name << ": the reported alternatives' mean error is "
                  << reported_error << ", the NVFP4 head's " << rough_error << '\n';
        ++failures;
    }
    program.close_lane(*lane);
    if (nvfp4_differs == 0) {
        std::cerr << "FAIL: " << name
                  << ": the NVFP4 head alone passes, so the case tests nothing\n";
        ++failures;
    }
    std::cout << (failures == 0 ? "ok" : "FAIL") << ' ' << name << ": " << kSteps + 1
              << " tokens, the NVFP4 head alone misses " << nvfp4_differs
              << "; alternatives' mean log-probability error " << reported_error << ", NVFP4 alone "
              << rough_error << '\n';
    return failures;
}

// Program::score against the BF16 head's distributions of the same prefixes, computed one column at
// a time.
int score_case(nano::Program& program, const nano::LoadedModel& model, cudaStream_t stream) {
    const std::vector<float> scores      = program.score(kProse);
    const std::optional<nano::Lane> lane = program.open_lane(kReserve, nano::LaneSampling{});
    if (!lane.has_value()) { throw std::runtime_error("no lane for a prompt"); }
    const ninfer::Tensor states = program.forward().prefill(*lane, kProse, program.experts());
    std::vector<Hidden> hidden(scores.size(), Hidden(static_cast<std::size_t>(states.ne[0])));
    for (std::size_t i = 0; i < hidden.size(); ++i) {
        const ninfer::Tensor column = states.slice(1, static_cast<std::int32_t>(i), 1);
        CUDA_CHECK(cudaMemcpyAsync(hidden[i].data(), column.data, column.bytes(),
                                   cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    program.close_lane(*lane);
    double error = 0.0;
    double rough = 0.0;
    for (std::size_t i = 0; i < scores.size(); ++i) {
        const auto next   = static_cast<std::size_t>(kProse.at(i + 1));
        const double want = log_softmax(head_logits(model, Head::Bf16, hidden[i], stream))[next];
        error += std::abs(static_cast<double>(scores[i]) - want);
        rough +=
            std::abs(log_softmax(head_logits(model, Head::Nvfp4, hidden[i], stream))[next] - want);
    }
    error /= static_cast<double>(scores.size());
    rough /= static_cast<double>(scores.size());
    const bool ok =
        scores.size() + 1 == kProse.size() && error <= kLogprobBound && rough > kLogprobBound;
    std::cout << (ok ? "ok" : "FAIL") << " score: " << scores.size()
              << " tokens, mean log-probability error " << error << ", NVFP4 alone " << rough
              << '\n';
    return ok ? 0 : 1;
}

int forced_case(nano::Program& program, const Trace& solo, cudaStream_t stream) {
    Trace trace;
    const nano::Lane lane = open_prompt(program, kProse, trace, stream);
    const std::array lanes{lane};
    const auto wanted = static_cast<std::size_t>(kSteps) + 1;
    constexpr std::array<std::int32_t, 4> kArms{0, nano::kMaxDrafts, 1, 0};
    int failures      = 0;
    std::size_t round = 0;
    while (trace.tokens.size() < wanted) {
        const std::int32_t arm = kArms.at(round % kArms.size());
        program.force_adaptive_arm(arm);
        const auto limit = static_cast<std::uint32_t>(wanted - trace.tokens.size());
        const std::array anchors{trace.tokens.back()};
        const std::array limits{limit};
        const nano::MtpLaneState before = program.state().mtp_lane(lane);
        const nano::RoundRows packet =
            program.decode_round(lanes, anchors, limits, nano::RoundLogprobs::Skip);
        if (packet.width != (limit > 1 ? arm : 0) + 1) {
            std::cerr << "FAIL: forced: K" << arm << " ran width " << packet.width << '\n';
            ++failures;
        }
        const std::array counts{packet.counts[0]};
        trace.tokens.insert(trace.tokens.end(), packet.tokens.begin(),
                            packet.tokens.begin() + counts[0]);
        program.resolve_round(counts);
        if (packet.width == 1) {
            nano::MtpLaneState aged = before;
            ninfer::runtime::chain_observe(aged.adaptive, 0, 0, std::nullopt);
            if (!same_evidence(program.state().mtp_lane(lane), aged)) {
                std::cerr << "FAIL: forced: a K0 round did not age the evidence alone\n";
                ++failures;
            }
        }
        ++round;
    }
    program.force_adaptive_arm(std::nullopt);
    failures += expect_tokens("forced", trace, solo);

    // Image round trips of the evidence.
    const std::size_t bytes = program.state().continuation_bytes();
    ninfer::PinnedHostBuffer image(bytes);
    const nano::MtpLaneState kept = program.state().mtp_lane(lane);
    program.state().pack_continuation(lane, image.data(), stream, nano::HazardEvidence::Preserve);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    ninfer::runtime::chain_reset(program.state().mtp_lane(lane).adaptive, kept.adaptive.law);
    program.state().unpack_continuation(lane, image.data(), stream);
    if (!same_evidence(program.state().mtp_lane(lane), kept)) {
        std::cerr << "FAIL: forced: a Preserve image changed the evidence\n";
        ++failures;
    }
    program.state().pack_continuation(lane, image.data(), stream, nano::HazardEvidence::Checkpoint);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    program.state().unpack_continuation(lane, image.data(), stream);
    nano::MtpLaneState stripped;
    ninfer::runtime::chain_reset(stripped.adaptive, kept.adaptive.law);
    if (!same_evidence(program.state().mtp_lane(lane), stripped)) {
        std::cerr << "FAIL: forced: a Checkpoint image kept acceptance evidence\n";
        ++failures;
    }
    // A success count above its trials is not evidence; the image is rejected before any of it
    // replaces the lane's state.
    nano::MtpLaneState invalid = kept;
    invalid.adaptive.common[0] = {.success = 2.0F, .trials = 1.0F};
    std::memcpy(static_cast<std::byte*>(image.data()) + bytes - sizeof(nano::MtpLaneState),
                &invalid, sizeof(invalid));
    bool rejected = false;
    try {
        program.state().unpack_continuation(lane, image.data(), stream);
    } catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) {
        std::cerr << "FAIL: forced: an image with invalid evidence was accepted\n";
        ++failures;
    }
    program.close_lane(lane);
    std::cout << (failures == 0 ? "ok" : "FAIL") << " forced: K0/K3/K1/K0 in " << round
              << " rounds, evidence through images\n";
    return failures;
}

// The subchunk case's prompt: two forward sub-chunks, the second partial.
constexpr std::int32_t kLongPrompt  = nano::Forward::kSubChunkTokens + 300;
constexpr std::int64_t kLongReserve = std::int64_t{kLongPrompt} + kSteps + 1;

int subchunk_case(nano::Program& program, cudaStream_t stream) {
    std::vector<std::int32_t> prompt(static_cast<std::size_t>(kLongPrompt));
    for (std::size_t i = 0; i < prompt.size(); ++i) { prompt[i] = kProse[i % kProse.size()]; }
    const std::optional<nano::Lane> whole = program.open_lane(kLongReserve, nano::LaneSampling{});
    const std::optional<nano::Lane> split = program.open_lane(kLongReserve, nano::LaneSampling{});
    if (!whole.has_value() || !split.has_value()) {
        throw std::runtime_error("no lanes for the subchunk case");
    }
    Trace one;
    Trace two;
    const nano::PrefillStep chunk = program.prefill_step(*whole, prompt);
    const nano::PrefillStep head =
        program.prefill_step(*split, prompt, nano::Forward::kSubChunkTokens);
    const nano::PrefillStep rest =
        program.prefill_step(*split, std::span(prompt).subspan(nano::Forward::kSubChunkTokens));
    if (!chunk.complete || head.complete || !rest.complete) {
        throw std::runtime_error("the subchunk case's prefill steps did not split as planned");
    }
    one.tokens.push_back(chunk.next_token);
    two.tokens.push_back(rest.next_token);
    const std::size_t bytes = program.state().continuation_bytes();
    ninfer::PinnedHostBuffer whole_image(bytes);
    ninfer::PinnedHostBuffer split_image(bytes);
    program.state().pack_continuation(*whole, whole_image.data(), stream,
                                      nano::HazardEvidence::Checkpoint);
    program.state().pack_continuation(*split, split_image.data(), stream,
                                      nano::HazardEvidence::Checkpoint);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    // The pages the prompt fills; the last one is partial, and its unwritten slots are unspecified.
    const auto full_pages = static_cast<std::uint32_t>(kLongPrompt / ninfer::ops::kDsaPageTokens);
    const std::size_t page_bytes =
        ninfer::paged_kv_host_image_bytes(program.state().pool(), full_pages);
    ninfer::PinnedHostBuffer whole_pages(page_bytes);
    ninfer::PinnedHostBuffer split_pages(page_bytes);
    ninfer::pack_paged_kv_allocation_to_host(program.state().pages(*whole), program.state().pool(),
                                             whole_pages.data(), full_pages, stream);
    ninfer::pack_paged_kv_allocation_to_host(program.state().pages(*split), program.state().pool(),
                                             split_pages.data(), full_pages, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int failures = 0;
    if (std::memcmp(whole_image.data(), split_image.data(), bytes) != 0) {
        std::cerr << "FAIL: subchunk: the continuation images differ\n";
        ++failures;
    }
    if (std::memcmp(whole_pages.data(), split_pages.data(), page_bytes) != 0) {
        std::cerr << "FAIL: subchunk: the KV pages differ\n";
        ++failures;
    }
    const std::array<nano::Lane, 1> whole_lane{*whole};
    const std::array<nano::Lane, 1> split_lane{*split};
    const std::array<Trace*, 1> one_trace{&one};
    const std::array<Trace*, 1> two_trace{&two};
    const std::int32_t rounds = decode_speculative(program, whole_lane, one_trace);
    static_cast<void>(decode_speculative(program, split_lane, two_trace));
    const ninfer::SpeculativeStats one_stats = program.speculative_stats(*whole);
    const ninfer::SpeculativeStats two_stats = program.speculative_stats(*split);
    program.close_lane(*whole);
    program.close_lane(*split);
    failures += expect_tokens("subchunk", two, one);
    if (one_stats.drafted_tokens == 0 || one_stats.drafted_tokens != two_stats.drafted_tokens ||
        one_stats.accepted_tokens != two_stats.accepted_tokens ||
        one_stats.rounds_per_draft != two_stats.rounds_per_draft) {
        std::cerr << "FAIL: subchunk: the speculative rounds differ (" << one_stats.accepted_tokens
                  << " of " << one_stats.drafted_tokens << " drafts against "
                  << two_stats.accepted_tokens << " of " << two_stats.drafted_tokens << ")\n";
        ++failures;
    }
    std::cout << (failures == 0 ? "ok" : "FAIL") << " subchunk: " << kLongPrompt
              << "-token prompt in one chunk and in two steps, " << rounds << " rounds, "
              << one_stats.accepted_tokens << " of " << one_stats.drafted_tokens
              << " drafts accepted\n";
    return failures;
}

} // namespace

int main() {
    const char* weights = std::getenv("NINFER_MISTRAL5_NANO_WEIGHTS");
    if (weights == nullptr || *weights == '\0') {
        std::cout << "skip: set NINFER_MISTRAL5_NANO_WEIGHTS\n";
        return 77;
    }
    try {
        ninfer::DeviceContext device(0);
        const ninfer::artifact::Reader reader(weights);
        const nano::LoadedModel model(reader, device);
        nano::ProgramOptions options;
        options.lanes                = 3;
        options.context_tokens       = static_cast<std::int32_t>(kReserve);
        options.prefill_chunk_tokens = static_cast<std::int32_t>(kProse.size());
        options.expert_host_bytes    = kExpertHostBytes;
        Trace solo;
        int failures = 0;
        {
            nano::Program program(model, options, device);
            solo = solo_reference(program, device.stream);
            failures += batched_case(program, model, solo, device.stream);
            failures += fork_case(program, solo, device.stream);
            failures += reuse_case(program, solo, device.stream);
            failures += masked_case("masked", program, model, device.stream);
            failures += score_case(program, model, device.stream);
        }
        {
            nano::ProgramOptions lend = options;
            lend.lanes                = 2;
            lend.context_tokens       = static_cast<std::int32_t>(
                kLendExtents / 2 * nano::KvExtents::kExtentPages * ninfer::ops::kDsaPageTokens);
            nano::Program program(model, lend, device);
            failures += lend_case(program, solo, device.stream);
        }
        // Fixed K3 verifies drafts in every round that has room; the adaptive picker, whose choice
        // depends on measured round times, runs in the Engine suites.
        options.draft_tokens    = nano::kMaxDrafts;
        options.draft_selection = nano::DraftSelection::Fixed;
        {
            nano::Program program(model, options, device);
            failures += mtp_case(program, solo, device.stream);
            failures += discard_case(program, solo, device.stream);
        }
        {
            nano::ProgramOptions adaptive = options;
            adaptive.draft_selection      = nano::DraftSelection::Adaptive;
            nano::Program program(model, adaptive, device);
            failures += adaptive_case(program, solo, device.stream);
            failures += forced_case(program, solo, device.stream);
            failures += masked_case("masked K0", program, model, device.stream);
        }
        {
            nano::ProgramOptions wide = options;
            wide.lanes                = 2;
            wide.context_tokens       = static_cast<std::int32_t>(kLongReserve);
            wide.prefill_chunk_tokens = kLongPrompt;
            nano::Program program(model, wide, device);
            failures += subchunk_case(program, device.stream);
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " mistral5_nano program\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
