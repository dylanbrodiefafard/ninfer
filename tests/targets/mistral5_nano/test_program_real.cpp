// Mistral 5 Nano Program on the real artifact: the lane
// lifecycle the Engine adapter drives, checked through the lanes' retained tail logits.
//
//   pieces    First, without a Program: the inputs and the recurrence of a GDP mixer computed in
//             pieces of kGdpPieceTokens columns, as Forward overlaps them, leave the outputs, the
//             gate values, the recurrent state and the convolution window of the undivided columns
//             bit for bit. Every tensor comes from the artifact's first GDP block; the inputs are
//             random.
//
//   batched   Lanes decoding teacher-forced among other lanes (one round of B columns, B = 3 and
//             kMaxLanes, the snapshot GDP and convolution routes and B-column routed experts)
//             follow a lane that starts at the same token and decodes alone (one column, the
//             in-place routes). The prompts' logits agree bitwise. The rounds differ in reduction
//             order, and the model can carry one rounding into another prediction, so no single
//             step's difference is judged: nearly every step must have the solo step's argmax and
//             be nearer to it than to any other step of either text, which a row served with
//             another row's state or tokens is not, and the median difference is bounded.
//   fork      A lane forked by State::copy_prefix and reuse_lane continues exactly as its
//             source: bitwise equal tail logits at every step of equal solo rounds.
//   reuse     A lane rewound to its prompt frontier from a packed continuation image (reuse_lane
//             after decoding past it) repeats its first continuation bitwise.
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
// Then, on a Program with the MTP drafter at a fixed three drafts per round, with three lanes and
// (mtp only) with kMaxLanes, whose rounds draft fewer tokens with more rows (round_draft_limit) to
// stay within kMaxRoundColumns:
//
//   mtp       Greedy speculative decoding, alone and among other lanes, publishes the solo
//             greedy continuation: drafting and verification change how many tokens a round
//             publishes, never which; a case that drafts nothing fails, and so does a batched
//             prose row accepting under half the solo lane's drafts per token. The verification
//             routes differ from the solo lane's in reduction order, so the criterion is the argmax
//             sequence. A batched row may leave it at a near tie of the solo step, which ends its
//             comparison; more than one row and more than a quarter of them doing so fail.
//   discard   A speculative round resolved with count 0 leaves the lane's continuation image
//             byte-identical, and the lane then continues the solo continuation.
//   Both cases, and settle, also run with the output head rescored (OutputHead::Mxfp8Rescore).
//   settle    What follows a speculative round while the round's GDP fold is held (fold_hold.h)
//             waits for the fold, and leaves the images and tokens of the same calls with the
//             device idle after every round: another round, one without drafts, one that discards
//             a lane, packing an image, closing a lane and opening its slot again, forking a lane,
//             and appending to a kept lane.
//
// Then, on Programs with the MXFP8 copy as the only output head (OutputHead::Mxfp8), which read
// the BF16 matrix from the artifact: first without the drafter and with three lanes,
//
//   batched   as above, against the solo continuations of this head, which are the references of
//             the cases below, too: its greedy text may leave the BF16 head's at a near tie.
//   head      The prompts' and the decode rounds' logits of those continuations against the BF16
//             head's, as far as both heads decoded the same tokens: the logits of an 8-bit matrix
//             differ in many places, the largest logits included.
//
// then with the drafter and one lane, sixteen and kMaxLanes:
//
//   mtp, discard and settle (settle from three lanes on).
//   head      After every prompt and every round of all lanes (4, 48 and 48 columns), each lane's
//             tail logits against the BF16 head's logits of the lane's own pending hidden column,
//             computed here. They differ in many places, the largest logits included, which the
//             rescored head would have replaced by the BF16 head's, and by little.
//
// and on two Programs of one lane without the drafter, one per head:
//
//   score     Program::score() of both prompts as one text, 89 columns that the head computes as
//             64 and 25: the scores of the MXFP8 head differ from the BF16 head's, by little.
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
#include "ninfer/ops/causal_conv1d_silu.h"
#include "ninfer/ops/dsa.h"
#include "ninfer/ops/gated_delta_product.h"
#include "ninfer/ops/gdp_control.h"
#include "ninfer/ops/linear.h"
#include "targets/mistral5_nano/fold_hold.h"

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
#include <iostream>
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
// A logit difference is the largest one of a step, in units of the reference step's largest logit
// magnitude. A single rounding usually changes a step by 0.01 to 0.05 and sometimes by 0.3
// (test_forward_split_real.cpp), so the median over a row's steps is judged: at most twice what
// prefilling instead of decoding the row's first tokens changes, plus this. Chosen before the first
// measurement.
constexpr double kMedianBound = 0.05;
// Steps of a row that one carried rounding may move to another argmax or nearest step.
constexpr std::int32_t kStrayedSteps = 2;
// The largest gap between two logits, in the same units, that counts as a near tie.
constexpr double kNearTie = 0.1;

using Logits = std::vector<std::uint16_t>; // one BF16 tail-logit column

struct Trace {
    std::vector<std::int32_t> tokens; // the sampled token after each step, the first from prefill
    std::vector<Logits> logits;       // the tail logits each token was sampled from
};

// FNV-1a over the bytes, continuing `sum`. The cases print it for a comparison of two builds, which
// must agree when a change claims to keep every bit; no build checks it on its own.
std::uint64_t checksum(const void* data, std::size_t bytes,
                       std::uint64_t sum = 0xcbf29ce484222325U) {
    const auto* const values = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < bytes; ++i) { sum = (sum ^ values[i]) * 0x100000001b3U; }
    return sum;
}

void print_checksum(const std::string& name, std::uint64_t sum) {
    std::cout << "checksum " << name << ": " << sum << '\n';
}

Logits tail_logits(nano::Program& program, nano::Lane lane, cudaStream_t stream) {
    const ninfer::Tensor tail = program.state().tail_logits(lane);
    Logits host(static_cast<std::size_t>(tail.numel()));
    CUDA_CHECK(
        cudaMemcpyAsync(host.data(), tail.data, tail.bytes(), cudaMemcpyDeviceToHost, stream));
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

// Opens a greedy lane and appends the whole prompt, which samples the first token.
nano::Lane open_prompt(nano::Program& program, std::span<const std::int32_t> prompt, Trace& trace,
                       cudaStream_t stream) {
    const std::optional<nano::Lane> lane = program.open_lane(kReserve, nano::LaneSampling{});
    if (!lane.has_value()) { throw std::runtime_error("no lane for a prompt"); }
    const nano::PrefillStep step = program.prefill_step(*lane, prompt);
    if (!step.complete) { throw std::runtime_error("the prompt took more than one step"); }
    trace.tokens.push_back(step.next_token);
    trace.logits.push_back(tail_logits(program, *lane, stream));
    return *lane;
}

// One round over `lanes`; anchors[i] is lane i's input. Appends each lane's sampled token and
// tail logits to its trace.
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
        traces[i]->logits.push_back(tail_logits(program, lanes[i], stream));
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
    for (std::size_t step = 0; step < want.logits.size(); ++step) {
        if (got.logits[step] != want.logits[step]) {
            std::cerr << "FAIL: " << name << ": the tail logits differ at step " << step << '\n';
            return 1;
        }
    }
    std::cout << "ok " << name << ": " << want.tokens.size() << " steps bitwise equal\n";
    return 0;
}

// The solo greedy continuation of a prompt, the reference of every case.
Trace solo_reference(nano::Program& program, std::span<const std::int32_t> prompt,
                     cudaStream_t stream) {
    Trace trace;
    const nano::Lane lane = open_prompt(program, prompt, trace, stream);
    decode_solo(program, lane, trace, stream);
    program.close_lane(lane);
    return trace;
}

// Rows of a full batch start up to this many tokens into their solo continuation, exclusive.
constexpr std::size_t kShifts = static_cast<std::size_t>(nano::kMaxLanes + 1) / 2;

// The solo continuations of both prompts, and for every shift the continuation of a lane whose
// prompt already holds that many tokens of it. A shifted trace has the unshifted one's tokens and
// logits before its prompt's last token.
struct SoloReferences {
    Trace prose;
    Trace code;
    std::array<Trace, kShifts> shifted_prose;
    std::array<Trace, kShifts> shifted_code;
};

// The prompt extended by the first `shift` tokens of its continuation; `trace` receives those.
nano::Lane open_shifted(nano::Program& program, std::span<const std::int32_t> base,
                        const Trace& solo, std::size_t shift, Trace& trace, cudaStream_t stream) {
    const auto count = static_cast<std::ptrdiff_t>(shift);
    std::vector<std::int32_t> prompt(base.begin(), base.end());
    prompt.insert(prompt.end(), solo.tokens.begin(), solo.tokens.begin() + count);
    trace.tokens.assign(solo.tokens.begin(), solo.tokens.begin() + count);
    trace.logits.assign(solo.logits.begin(), solo.logits.begin() + count);
    return open_prompt(program, prompt, trace, stream);
}

// Decodes a shifted lane alone, teacher-forced by the solo continuation.
Trace shifted_reference(nano::Program& program, std::span<const std::int32_t> base,
                        const Trace& solo, std::size_t shift, cudaStream_t stream) {
    Trace trace;
    const nano::Lane lane = open_shifted(program, base, solo, shift, trace, stream);
    const std::array lanes{lane};
    const std::array<Trace*, 1> traces{&trace};
    while (trace.tokens.size() < solo.tokens.size()) {
        const std::array anchors{solo.tokens[trace.tokens.size() - 1]};
        round(program, lanes, anchors, traces, stream);
    }
    program.close_lane(lane);
    return trace;
}

SoloReferences solo_references(nano::Program& program, cudaStream_t stream) {
    SoloReferences references;
    references.prose = solo_reference(program, kProse, stream);
    references.code  = solo_reference(program, kCode, stream);
    for (std::size_t shift = 0; shift < kShifts; ++shift) {
        references.shifted_prose.at(shift) =
            shifted_reference(program, kProse, references.prose, shift, stream);
        references.shifted_code.at(shift) =
            shifted_reference(program, kCode, references.code, shift, stream);
    }
    return references;
}

// Every lane of a Program open at once, no two with the same content: the even rows on the prose
// prompt, the odd rows on the code prompt, rows 2i and 2i + 1 starting i tokens into their solo
// continuation. A row's trace holds those i tokens and logits too, so a complete trace has the
// solo trace's length, and a row served with another row's state or tokens leaves its own.
struct FullBatch {
    std::vector<nano::Lane> lanes;
    std::vector<const Trace*> solo;
    std::vector<std::size_t> offsets;
    std::vector<Trace> traces;
    std::vector<Trace*> trace_pointers;
};

bool prose_row(std::size_t row) { return row % 2 == 0; }

FullBatch open_all(nano::Program& program, const SoloReferences& solo, cudaStream_t stream) {
    FullBatch batch;
    batch.traces.resize(static_cast<std::size_t>(program.lanes()));
    for (std::size_t row = 0; row < batch.traces.size(); ++row) {
        const Trace& reference = prose_row(row) ? solo.prose : solo.code;
        const auto& base       = prose_row(row) ? kProse : kCode;
        const std::size_t head = row / 2;
        Trace& trace           = batch.traces[row];
        batch.lanes.push_back(open_shifted(program, base, reference, head, trace, stream));
        batch.solo.push_back(&reference);
        batch.offsets.push_back(head);
        batch.trace_pointers.push_back(&trace);
    }
    return batch;
}

double largest_logit(const Logits& logits) {
    double largest = 0.0;
    for (const std::uint16_t bits : logits) {
        largest = std::max(largest, std::abs(static_cast<double>(bf16_value(bits))));
    }
    return largest;
}

double largest_gap(const Logits& a, const Logits& b) {
    double gap = 0.0;
    for (std::size_t v = 0; v < a.size(); ++v) {
        gap = std::max(gap, std::abs(static_cast<double>(bf16_value(a[v])) -
                                     static_cast<double>(bf16_value(b[v]))));
    }
    return gap;
}

// Whether `got` is nearer to `other` than `distance`.
bool nearer_than(const Logits& got, const Logits& other, double distance) {
    for (std::size_t v = 0; v < got.size(); ++v) {
        if (std::abs(static_cast<double>(bf16_value(got[v])) -
                     static_cast<double>(bf16_value(other[v]))) >= distance) {
            return false;
        }
    }
    return true;
}

double median(std::vector<double> values) {
    const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
    std::nth_element(values.begin(), middle, values.end());
    return *middle;
}

// Judges one batched row against the solo lane of its shift (see `batched` above).
int judge_row(const std::string& name, const Trace& got, const SoloReferences& references,
              bool prose, std::size_t shift) {
    const Trace& unshifted = prose ? references.prose : references.code;
    const Trace& want =
        prose ? references.shifted_prose.at(shift) : references.shifted_code.at(shift);
    if (got.logits.at(shift) != want.logits.at(shift)) {
        std::cout << "FAIL " << name << ": its prompt's logits differ from the solo lane's\n";
        return 1;
    }
    std::vector<double> differences;
    std::vector<double> control; // the solo lanes of both starts
    std::int32_t strayed = 0;
    for (std::size_t step = shift + 1; step < want.logits.size(); ++step) {
        const double gap   = largest_gap(got.logits[step], want.logits[step]);
        const double scale = largest_logit(want.logits[step]);
        differences.push_back(gap / scale);
        control.push_back(largest_gap(want.logits[step], unshifted.logits[step]) / scale);
        bool other_nearer = false;
        for (const Trace* const text : {&references.prose, &references.code}) {
            for (std::size_t at = 0; at < text->logits.size(); ++at) {
                if (text == &unshifted && at == step) { continue; }
                other_nearer = other_nearer || nearer_than(got.logits[step], text->logits[at], gap);
            }
        }
        const bool same_argmax = argmax(got.logits[step]) == argmax(want.logits[step]);
        if (!same_argmax || other_nearer) {
            ++strayed;
            std::cout << "  " << name << " step " << step << ": "
                      << (same_argmax ? "nearer to another step" : "another argmax")
                      << ", difference " << gap / scale << '\n';
        }
    }
    const double typical = median(differences);
    const double bound   = 2.0 * median(control) + kMedianBound;
    const bool ok        = strayed <= kStrayedSteps && typical <= bound;
    std::cout << (ok ? "ok " : "FAIL ") << name << ", shift " << shift
              << ": logit difference median " << typical << " (bound " << bound << "), largest "
              << *std::max_element(differences.begin(), differences.end()) << "; " << strayed
              << " of " << differences.size() << " steps strayed (at most " << kStrayedSteps
              << "); prefill against decode: median " << median(control) << ", largest "
              << *std::max_element(control.begin(), control.end()) << '\n';
    return ok ? 0 : 1;
}

int batched_case(nano::Program& program, const SoloReferences& references, cudaStream_t stream) {
    // Every row decodes teacher-forced by its solo continuation until its trace is complete.
    FullBatch batch = open_all(program, references, stream);
    for (;;) {
        std::vector<nano::Lane> lanes;
        std::vector<Trace*> traces;
        std::vector<std::int32_t> anchors;
        // Lanes are handed out in row order; the rounds take them in reverse, so that code which
        // confuses a round's row with its lane does not pass.
        for (std::size_t row = batch.lanes.size(); row-- > 0;) {
            const std::size_t known = batch.traces[row].tokens.size();
            if (known > static_cast<std::size_t>(kSteps)) { continue; }
            lanes.push_back(batch.lanes[row]);
            traces.push_back(batch.trace_pointers[row]);
            anchors.push_back(batch.solo[row]->tokens[known - 1]);
        }
        if (lanes.empty()) { break; }
        round(program, lanes, anchors, traces, stream);
    }
    for (const nano::Lane lane : batch.lanes) { program.close_lane(lane); }
    std::uint64_t sum = checksum(nullptr, 0);
    for (const Trace& trace : batch.traces) {
        for (const Logits& logits : trace.logits) {
            sum = checksum(logits.data(), logits.size() * sizeof(logits[0]), sum);
        }
    }
    print_checksum("batched logits of " + std::to_string(batch.lanes.size()), sum);

    int failures = 0;
    for (std::size_t row = 0; row < batch.lanes.size(); ++row) {
        failures += judge_row("batched row " + std::to_string(row) + " of " +
                                  std::to_string(batch.lanes.size()),
                              batch.traces[row], references, prose_row(row), batch.offsets[row]);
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
    forked.logits.push_back(tail_logits(program, *to, stream));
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
    trace.logits.push_back(tail_logits(program, lane, stream));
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
               program.experts().copy_slots() == kLendExtents * extents.slots_per_extent() &&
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
    // The lane's GDP state and tail logits have moved past the prompt; the image rewinds them.
    program.reuse_lane(lane, kReserve, kProse, nano::LaneSampling{}, image.data());
    Trace again;
    const nano::PrefillStep step = program.finish_prompt(lane);
    again.tokens.push_back(step.next_token);
    again.logits.push_back(tail_logits(program, lane, stream));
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
                // A small gap between the solo step's two best logits means a near tie, which the
                // routes' reduction orders may break either way, and not a wrong row.
                std::cerr << "FAIL: " << name << ": token " << i << " is " << got.tokens[i]
                          << ", solo greedy " << want.tokens[i] << "; the solo step's best logit "
                          << bf16_value(want.logits[i][static_cast<std::size_t>(want.tokens[i])])
                          << ", this token's "
                          << bf16_value(want.logits[i][static_cast<std::size_t>(got.tokens[i])])
                          << '\n';
                return 1;
            }
        }
        std::cerr << "FAIL: " << name << ": " << got.tokens.size() << " tokens, solo "
                  << want.tokens.size() << '\n';
        return 1;
    }
    return 0;
}

// Whether `got` leaves the solo continuation at a near tie of the solo step: its token there and
// the solo token have nearly the same logit, so a rounding decides between them.
bool leaves_at_near_tie(const std::string& name, const Trace& got, const Trace& want) {
    const std::size_t length = std::min(got.tokens.size(), want.tokens.size());
    for (std::size_t i = 0; i < length; ++i) {
        if (got.tokens[i] == want.tokens[i]) { continue; }
        const Logits& logits = want.logits[i];
        const double gap =
            (static_cast<double>(bf16_value(logits[static_cast<std::size_t>(want.tokens[i])])) -
             static_cast<double>(bf16_value(logits[static_cast<std::size_t>(got.tokens[i])]))) /
            largest_logit(logits);
        if (gap > kNearTie) { return false; }
        std::cout << "  " << name << " leaves the solo continuation at token " << i
                  << ", a near tie: " << gap << " of the largest logit\n";
        return true;
    }
    return false;
}

int mtp_case(nano::Program& program, const SoloReferences& references, cudaStream_t stream) {
    const Trace& solo = references.prose;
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

    FullBatch batch           = open_all(program, references, stream);
    const std::int32_t rounds = decode_speculative(program, batch.lanes, batch.trace_pointers);
    std::uint64_t accepted    = 0;
    std::uint64_t drafted     = 0;
    std::vector<std::uint64_t> lane_accepted(batch.lanes.size());
    std::size_t limited_rows = 0;
    const auto limit         = static_cast<std::size_t>(
        nano::round_draft_limit(static_cast<std::int32_t>(batch.lanes.size())));
    for (std::size_t row = 0; row < batch.lanes.size(); ++row) {
        const nano::Lane open                     = batch.lanes[row];
        const ninfer::SpeculativeStats lane_stats = program.speculative_stats(open);
        lane_accepted.at(row)                     = lane_stats.accepted_tokens;
        accepted += lane_stats.accepted_tokens;
        drafted += lane_stats.drafted_tokens;
        // The first round holds every lane and drafts the limit of that many rows.
        limited_rows += lane_stats.rounds_per_draft.at(limit) > 0 ? 1U : 0U;
        std::cout << "  lane " << open << " rounds per draft count:";
        for (const std::uint64_t n : lane_stats.rounds_per_draft) { std::cout << ' ' << n; }
        std::cout << '\n';
        program.close_lane(open);
    }
    int batched = 0;
    if (limited_rows != batch.lanes.size()) {
        std::cout << "FAIL mtp batched: only " << limited_rows << " rows recorded a round of "
                  << limit << " drafts, the limit of a full round\n";
        ++batched;
    }
    if (drafted == 0) {
        std::cout << "FAIL mtp batched: no round drafted, so nothing was verified\n";
        ++batched;
    }
    // Verification rejects a draft scored against another row, so misrouted drafts keep the
    // output and show only as lost acceptance: the prose rows decode the solo lane's text and
    // must accept at least half of what it accepted per token. At one draft per round a row of
    // five tokens can accept two at most, so one draft less passes there.
    const std::uint64_t slack = limit == 1 ? 1 : 0;
    std::size_t near_ties     = 0;
    for (std::size_t row = 0; row < batch.lanes.size(); ++row) {
        const std::string name = "mtp batched row " + std::to_string(row);
        if (leaves_at_near_tie(name, batch.traces[row], *batch.solo[row])) {
            ++near_ties; // it drafts for another text from there on
            continue;
        }
        batched += expect_tokens(name, batch.traces[row], *batch.solo[row]);
        const auto steps = static_cast<std::uint64_t>(kSteps);
        if (prose_row(row) && 2 * (lane_accepted.at(row) + slack) * steps <
                                  stats.accepted_tokens * (steps - batch.offsets[row])) {
            std::cout << "FAIL mtp batched: prose row " << row << " accepted "
                      << lane_accepted.at(row) << " drafts, the solo lane " << stats.accepted_tokens
                      << '\n';
            ++batched;
        }
    }
    if (near_ties > std::max<std::size_t>(1, batch.lanes.size() / 4)) {
        std::cout << "FAIL mtp batched: " << near_ties << " rows left the solo continuation\n";
        ++batched;
    }
    std::cout << (batched == 0 ? "ok" : "FAIL") << " mtp batched: " << batch.lanes.size()
              << " lanes in " << rounds << " rounds, " << accepted << " of " << drafted
              << " drafts accepted\n";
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

// What follows a round finds the round's fold held, or the device idle.
enum class AfterRound : std::uint8_t { Hold, Wait };

// The settle case's calls, and everything they leave.
struct Settled {
    std::vector<std::int32_t> tokens;
    std::vector<std::vector<std::byte>> images;
    int early = 0; // calls that finished while the fold they need was held
};

// Many times what a round takes. A call that rightly waits for the fold lasts as long.
constexpr std::chrono::milliseconds kFoldHeld{500};

// Tokens per row of a drafted round of the settle case. Five such rounds, one of one token and one
// appended token fit kReserve.
constexpr std::uint32_t kSettleLimit = 3;

// All lanes of the Program but one, which the fork takes, decode.
Settled settle_sequence(nano::Program& program, AfterRound after, cudaStream_t stream) {
    Settled out;
    std::optional<ninfer::test::FoldHold> hold;
    const auto check_waited = [&](const char* call) {
        if (!hold || !hold->held()) { return; }
        std::cerr << "FAIL: settle: " << call << " did not wait for the last round's fold\n";
        ++out.early;
    };
    const auto pack = [&](nano::Lane lane) {
        const ninfer::PinnedHostBuffer image(program.state().continuation_bytes());
        program.state().pack_continuation(lane, image.data(), stream,
                                          nano::HazardEvidence::Checkpoint);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        check_waited("an image");
        const auto* const bytes = static_cast<const std::byte*>(image.data());
        out.images.emplace_back(bytes, bytes + image.size());
    };
    std::vector<nano::Lane> lanes;
    std::vector<std::int32_t> anchors;
    for (std::int32_t row = 0; row + 1 < program.state().lanes(); ++row) {
        Trace trace;
        lanes.push_back(open_prompt(program, row % 2 == 0 ? kProse : kCode, trace, stream));
        anchors.push_back(trace.tokens.back());
    }
    const auto run = [&](bool keep_second, std::uint32_t limit = kSettleLimit) {
        const std::vector<std::uint32_t> limits(lanes.size(), limit);
        const nano::RoundRows packet =
            program.decode_round(lanes, anchors, limits, nano::RoundLogprobs::Skip);
        check_waited("a round");
        std::vector<std::int32_t> counts(packet.counts.begin(), packet.counts.end());
        if (!keep_second) { counts[1] = 0; }
        for (std::size_t row = 0; row < counts.size(); ++row) {
            const auto begin = packet.tokens.begin() +
                               static_cast<std::ptrdiff_t>(row) * std::ptrdiff_t{packet.width};
            out.tokens.insert(out.tokens.end(), begin, begin + counts[row]);
            if (counts[row] > 0) { anchors[row] = out.tokens.back(); }
        }
        if (after == AfterRound::Hold) { hold.emplace(program.state(), lanes[0], kFoldHeld); }
        program.resolve_round(counts);
        if (after == AfterRound::Wait) { CUDA_CHECK(cudaDeviceSynchronize()); }
    };
    run(true);
    run(true, 1);
    run(false);
    pack(lanes[0]);

    run(true);
    program.close_lane(lanes[1]);
    Trace reopened;
    lanes[1] = open_prompt(program, kCode, reopened, stream);
    check_waited("a prompt in a reopened lane");
    anchors[1] = reopened.tokens.back();
    pack(lanes[1]);

    run(true);
    const std::optional<nano::Lane> fork = program.open_lane(kReserve, nano::LaneSampling{});
    if (!fork.has_value()) { throw std::runtime_error("no lane for the fork"); }
    program.state().copy_prefix(*fork, lanes[0], program.committed(lanes[0]), stream);
    pack(*fork);
    program.close_lane(*fork);

    run(true);
    const std::vector<std::int32_t> prefix(static_cast<std::size_t>(program.committed(lanes[0])));
    program.reuse_lane(lanes[0], kReserve, prefix, nano::LaneSampling{});
    const std::array appended{anchors[0]};
    out.tokens.push_back(program.prefill_step(lanes[0], appended).next_token);
    check_waited("a token appended to a kept lane");
    for (const nano::Lane lane : lanes) {
        pack(lane);
        program.close_lane(lane);
    }
    return out;
}

int settle_case(nano::Program& program, cudaStream_t stream) {
    const Settled want = settle_sequence(program, AfterRound::Wait, stream);
    const Settled got  = settle_sequence(program, AfterRound::Hold, stream);
    int failures       = got.early;
    if (got.tokens != want.tokens) {
        std::cerr << "FAIL: settle: the tokens differ\n";
        ++failures;
    }
    for (std::size_t i = 0; i < want.images.size(); ++i) {
        if (got.images[i] != want.images[i]) {
            std::cerr << "FAIL: settle: image " << i << " differs\n";
            ++failures;
        }
    }
    std::cout << (failures == 0 ? "ok" : "FAIL") << " settle: " << want.images.size()
              << " images and " << want.tokens.size() << " tokens behind held folds\n";
    return failures;
}

// The head case's criteria, from the formats and fixed before any measurement. An E4M3 code keeps
// three mantissa bits, so a weight moves by 2.5% of its value (RMS) and a logit by about that share
// of the spread of the logits, a few hundredths to a tenth, while a BF16 logit of magnitude 8 to 32
// resolves 1/16 to 1/8: a logit of the MXFP8 head often has other bits than the BF16 head's and is
// never far from it. Two BF16 routes differ in about 0.3% of the bits at most (a sum that lies at a
// rounding boundary).
// The largest logits of a column that are compared apart: fewer than the 192 that the rescored
// head replaces by the BF16 head's, so that head leaves them equal.
constexpr std::size_t kHeadTop = 128;
// The least share of all logits, and of those largest ones, with other bits than the BF16 head's.
constexpr double kHeadChanged    = 0.10;
constexpr double kHeadTopChanged = 0.03;
// The most a logit may differ, on average over a column and at all, in units of the column's
// largest BF16 logit magnitude. Another matrix or wrong scales give about 0.15 and 1.
constexpr double kHeadMeanBound    = 0.03;
constexpr double kHeadLargestBound = 0.25;
// Rounds of the head case, of at most this many tokens per row: they fit kReserve.
constexpr std::int32_t kHeadRounds      = 3;
constexpr std::uint32_t kHeadRoundLimit = 4;

// What the head cases have seen so far.
struct HeadDifference {
    std::size_t logits      = 0;
    std::size_t changed     = 0;
    std::size_t top         = 0;
    std::size_t top_changed = 0;
    double largest_mean     = 0.0; // of a column, in units of its largest BF16 logit magnitude
    double largest          = 0.0; // of a logit, in the same units
};

// Adds one column of the MXFP8 head against the BF16 head's column of the same hidden state.
void add_head_difference(const Logits& got, const Logits& want, HeadDifference& seen) {
    const double scale = largest_logit(want);
    double sum         = 0.0;
    for (std::size_t v = 0; v < want.size(); ++v) {
        sum += std::abs(static_cast<double>(bf16_value(got[v])) -
                        static_cast<double>(bf16_value(want[v])));
        seen.changed += got[v] != want[v] ? 1U : 0U;
    }
    seen.logits += want.size();
    seen.largest_mean = std::max(seen.largest_mean, sum / static_cast<double>(want.size()) / scale);
    seen.largest      = std::max(seen.largest, largest_gap(got, want) / scale);

    std::vector<std::size_t> order(want.size());
    for (std::size_t v = 0; v < order.size(); ++v) { order[v] = v; }
    const auto top_end = order.begin() + static_cast<std::ptrdiff_t>(kHeadTop);
    std::nth_element(order.begin(), top_end, order.end(), [&](std::size_t a, std::size_t b) {
        return bf16_value(want[a]) > bf16_value(want[b]);
    });
    for (auto v = order.begin(); v != top_end; ++v) {
        seen.top_changed += got[*v] != want[*v] ? 1U : 0U;
    }
    seen.top += kHeadTop;
}

// Whether the logits seen are those of the MXFP8 head; `bounded` also holds them near the BF16
// head's, which needs columns of exactly the same hidden states.
int judge_head(const std::string& name, const HeadDifference& seen, bool bounded) {
    const double changed = static_cast<double>(seen.changed) / static_cast<double>(seen.logits);
    const double top_changed =
        static_cast<double>(seen.top_changed) / static_cast<double>(seen.top);
    const bool ok =
        changed >= kHeadChanged && top_changed >= kHeadTopChanged &&
        (!bounded || (seen.largest_mean <= kHeadMeanBound && seen.largest <= kHeadLargestBound));
    std::cout << (ok ? "ok " : "FAIL ") << name << ": " << changed << " of all logits (at least "
              << kHeadChanged << ") and " << top_changed << " of each column's " << kHeadTop
              << " largest (at least " << kHeadTopChanged
              << ") differ from the BF16 head's; a column's mean difference at most "
              << seen.largest_mean << ", a logit's " << seen.largest << " of the largest logit";
    if (bounded) {
        std::cout << " (bounds " << kHeadMeanBound << " and " << kHeadLargestBound << ")";
    }
    std::cout << '\n';
    return ok ? 0 : 1;
}

// The head of a Program without the drafter: the solo continuations of the MXFP8 head against
// those of the BF16 head, step by step while both have decoded the same tokens, so that their
// hidden states are the same. Step 0 is the prompt's last column, the others are decode rounds.
int head_decode_case(const SoloReferences& plain, const SoloReferences& bf16) {
    HeadDifference seen;
    std::size_t decoded = 0;
    for (const auto& [got, want] : {std::pair<const Trace&, const Trace&>{plain.prose, bf16.prose},
                                    std::pair<const Trace&, const Trace&>{plain.code, bf16.code}}) {
        for (std::size_t step = 0; step < want.logits.size(); ++step) {
            add_head_difference(got.logits[step], want.logits[step], seen);
            decoded += step > 0 ? 1U : 0U;
            if (got.tokens[step] != want.tokens[step]) { break; }
        }
    }
    if (decoded == 0) {
        std::cout << "FAIL head without the drafter: both texts leave the BF16 head's at their "
                     "first token, so no decode round was compared\n";
        return 1;
    }
    return judge_head("head without the drafter, " + std::to_string(decoded) + " decode rounds",
                      seen, false);
}

// See `head` above. `model` holds the BF16 head in device memory.
int head_case(nano::Program& program, const nano::LoadedModel& model, cudaStream_t stream) {
    const ninfer::DeviceBuffer storage(static_cast<std::size_t>(nano::Geometry::vocab_rows) *
                                       sizeof(std::uint16_t));
    ninfer::Tensor reference(storage.p, ninfer::DType::BF16, {nano::Geometry::vocab_rows, 1});
    HeadDifference seen;
    // The lane's tail logits against the BF16 head's logits of its pending hidden column.
    const auto add = [&](nano::Lane lane) {
        const Logits got = tail_logits(program, lane, stream);
        ninfer::ops::bf16_projection(program.state().mtp_hidden(lane), model.view().head, reference,
                                     stream);
        Logits want(got.size());
        CUDA_CHECK(cudaMemcpyAsync(want.data(), reference.data, reference.bytes(),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        add_head_difference(got, want, seen);
    };
    std::vector<nano::Lane> lanes;
    std::vector<std::int32_t> anchors;
    for (std::int32_t row = 0; row < program.lanes(); ++row) {
        Trace trace;
        lanes.push_back(open_prompt(program, row % 2 == 0 ? kProse : kCode, trace, stream));
        anchors.push_back(trace.tokens.back());
        add(lanes.back());
    }
    const std::vector<std::uint32_t> limits(lanes.size(), kHeadRoundLimit);
    std::int32_t widest = 0;
    for (std::int32_t step = 0; step < kHeadRounds; ++step) {
        const nano::RoundRows packet =
            program.decode_round(lanes, anchors, limits, nano::RoundLogprobs::Skip);
        const std::vector<std::int32_t> counts(packet.counts.begin(), packet.counts.end());
        const auto width = static_cast<std::size_t>(packet.width);
        widest           = std::max(widest, packet.width * static_cast<std::int32_t>(lanes.size()));
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            if (counts[row] > 0) {
                anchors[row] =
                    packet.tokens[row * width + static_cast<std::size_t>(counts[row]) - 1];
            }
        }
        program.resolve_round(counts);
        for (const nano::Lane lane : lanes) { add(lane); }
    }
    for (const nano::Lane lane : lanes) { program.close_lane(lane); }
    return judge_head("head, " + std::to_string(lanes.size()) + " lanes, rounds of up to " +
                          std::to_string(widest) + " columns",
                      seen, true);
}

// The score case's text, kProse and then kCode: 89 scored columns in one chunk, which the head
// computes as kScoreColumns (64, more than any round has) and 25.
constexpr std::size_t kScoreTokens = kProse.size() + kCode.size();
// The least share of the scores with other bits than the BF16 head's.
constexpr double kScoreChanged = 0.5;
// The most a score may differ from the BF16 head's, on average and at all, in nats. A score is the
// target's logit less the column's log-sum-exp, so it moves as a logit does; another matrix or
// wrong scales move it by nats.
constexpr double kScoreMeanBound    = 0.2;
constexpr double kScoreLargestBound = 1.5;

// Program::score() with the MXFP8 head alone against the BF16 head's, each on a Program of its
// own without the drafter, whose prefill chunk holds the whole text.
int score_case(const nano::LoadedModel& model, const nano::ProgramOptions& base,
               ninfer::DeviceContext& device) {
    static_assert(kScoreTokens - 1 > static_cast<std::size_t>(nano::Forward::kScoreColumns),
                  "the text fills one head call of kScoreColumns columns");
    std::vector<std::int32_t> tokens(kProse.begin(), kProse.end());
    tokens.insert(tokens.end(), kCode.begin(), kCode.end());
    nano::ProgramOptions options = base;
    options.lanes                = 1;
    options.draft_tokens         = 0;
    options.context_tokens       = static_cast<std::int32_t>(kScoreTokens);
    options.prefill_chunk_tokens = static_cast<std::int32_t>(kScoreTokens);
    const auto scores            = [&](ninfer::OutputHead head) {
        options.output_head = head;
        nano::Program program(model, options, device);
        return program.score(tokens);
    };
    const std::vector<float> want = scores(ninfer::OutputHead::Bf16);
    const std::vector<float> got  = scores(ninfer::OutputHead::Mxfp8);
    if (want.size() != kScoreTokens - 1 || got.size() != want.size()) {
        std::cout << "FAIL score: " << got.size() << " and " << want.size() << " scores of "
                  << kScoreTokens - 1 << '\n';
        return 1;
    }
    std::size_t changed = 0;
    double sum          = 0.0;
    double largest      = 0.0;
    bool finite         = true;
    for (std::size_t i = 0; i < want.size(); ++i) {
        finite = finite && std::isfinite(got[i]) && std::isfinite(want[i]);
        changed +=
            std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(want[i]) ? 1U : 0U;
        const double gap = std::abs(static_cast<double>(got[i]) - static_cast<double>(want[i]));
        sum += gap;
        largest = std::max(largest, gap);
    }
    const double share = static_cast<double>(changed) / static_cast<double>(want.size());
    const double mean  = sum / static_cast<double>(want.size());
    const bool ok      = finite && share >= kScoreChanged && mean <= kScoreMeanBound &&
                         largest <= kScoreLargestBound;
    std::cout << (ok ? "ok" : "FAIL") << " score, " << want.size() << " columns in head calls of "
              << nano::Forward::kScoreColumns << " and "
              << want.size() - static_cast<std::size_t>(nano::Forward::kScoreColumns) << ": "
              << share << " of the scores (at least " << kScoreChanged
              << ") differ from the BF16 head's, by " << mean << " nats on average (at most "
              << kScoreMeanBound << ") and " << largest << " at most (at most "
              << kScoreLargestBound << ")" << (finite ? "" : "; a score is not finite") << '\n';
    return ok ? 0 : 1;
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
    // Without the drafting evidence, a host struct with padding.
    const std::size_t device_bytes = bytes - sizeof(nano::MtpLaneState);
    print_checksum("subchunk state", checksum(whole_image.data(), device_bytes));
    print_checksum("subchunk pages", checksum(whole_pages.data(), page_bytes));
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
    program.state().pack_continuation(*whole, whole_image.data(), stream,
                                      nano::HazardEvidence::Checkpoint);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    print_checksum("subchunk state after the rounds", checksum(whole_image.data(), device_bytes));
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

// What one run of a GDP mixer up to its recurrence leaves on the device.
struct GdpRun {
    std::vector<std::uint8_t> projection, out, state, window;
};

// Runs the mixer over x BF16 [H,T], `piece` columns at a time; the last piece takes the remainder.
// The state and the convolution window start at zero.
GdpRun run_gdp(const nano::GdpWeights& w, const ninfer::Tensor& x, std::int32_t piece,
               cudaStream_t stream) {
    namespace ops = ninfer::ops;
    using ninfer::DType;
    using ninfer::Tensor;
    constexpr auto kHeads    = ops::kGdpControlHeads;
    constexpr auto kUpdates  = ops::kGdpControlUpdates;
    constexpr auto kValueDim = ops::kGdpControlValueDim;
    const std::int32_t t     = x.ne[1];
    std::vector<ninfer::DeviceBuffer> buffers;
    const auto zeros = [&](DType dtype, std::initializer_list<std::int32_t> shape) {
        Tensor view(nullptr, dtype, shape);
        buffers.emplace_back(view.bytes()).fill(0);
        view.data = buffers.back().p;
        return view;
    };
    const Tensor projection = zeros(DType::BF16, {ops::kGdpControlProjectionRows, t});
    const Tensor qkv        = zeros(DType::BF16, {nano::Geometry::gdp_conv_channels, t});
    const Tensor decay      = zeros(DType::FP32, {kHeads, t});
    const Tensor beta       = zeros(DType::FP32, {kUpdates, kHeads, t});
    const Tensor query      = zeros(DType::BF16, {nano::Geometry::gdp_query_rows, t});
    const Tensor key        = zeros(DType::BF16, {nano::Geometry::gdp_key_rows, t});
    const Tensor value      = zeros(DType::BF16, {nano::Geometry::gdp_value_rows, t});
    const Tensor out        = zeros(DType::BF16, {kValueDim, kHeads, t});
    Tensor window           = zeros(DType::BF16, {nano::Geometry::gdp_conv_channels, 3});
    Tensor state            = zeros(DType::FP32, {ops::kGdpKeyDim, kValueDim, kHeads});
    ninfer::WorkspaceArena workspace(std::max<std::size_t>(
        ops::linear_workspace_capacity_bytes(
            ninfer::QType::FP8_E4M3FN_G32_UE8M0, nano::Geometry::gdp_conv_channels,
            nano::Geometry::hidden, ops::LinearPolicy::AllowA8, 1, t),
        256));
    for (std::int32_t first = 0; first < t;) {
        const std::int32_t count = t - first < 2 * piece ? t - first : piece;
        const auto cut = [&](const Tensor& full, int dim) { return full.slice(dim, first, count); };
        const Tensor columns = cut(x, 1);
        Tensor gates         = cut(projection, 1);
        Tensor g             = cut(decay, 1);
        Tensor b             = cut(beta, 2);
        Tensor rows          = cut(qkv, 1);
        Tensor q             = cut(query, 1);
        Tensor k             = cut(key, 1);
        Tensor v             = cut(value, 1);
        Tensor o             = cut(out, 2);
        ops::linear(columns, w.gate_decay_beta, gates, ops::LinearPolicy::AllowA8, workspace,
                    stream);
        ops::gdp_gating(gates, w.a_log, w.dt_bias, g, b, stream);
        ops::linear(columns, w.query_key_value, rows, ops::LinearPolicy::AllowA8, workspace,
                    stream);
        ops::causal_conv1d_silu_split(rows, w.convolution, window, q, k, v, stream);
        ops::gated_delta_product(
            Tensor(q.data, DType::BF16, {ops::kGdpKeyDim, kHeads, count}),
            Tensor(k.data, DType::BF16, {ops::kGdpKeyDim, kUpdates, kHeads, count}),
            Tensor(v.data, DType::BF16, {kValueDim, kUpdates, kHeads, count}), g, b, state, o,
            stream);
        first += count;
    }
    const auto host = [&](const Tensor& tensor) {
        std::vector<std::uint8_t> bytes(tensor.bytes());
        CUDA_CHECK(cudaMemcpyAsync(bytes.data(), tensor.data, bytes.size(), cudaMemcpyDeviceToHost,
                                   stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return bytes;
    };
    return {.projection = host(projection),
            .out        = host(out),
            .state      = host(state),
            .window     = host(window)};
}

int pieces_case(const nano::LoadedModel& model, cudaStream_t stream) {
    const nano::GdpWeights* weights = nullptr;
    for (std::int32_t block = 0; block < nano::Geometry::blocks && weights == nullptr; ++block) {
        if (!nano::Geometry::is_attention(block)) {
            weights = &model.view().blocks.at(static_cast<std::size_t>(block)).gdp;
        }
    }
    if (weights == nullptr) { throw std::runtime_error("the model has no GDP block"); }
    int failures = 0;
    // A whole sub-chunk, one whose last piece is wide and ends inside every projection's token
    // tile, and the narrowest divided one.
    for (const std::int32_t t : {nano::Forward::kSubChunkTokens, nano::Forward::kSubChunkTokens - 5,
                                 2 * nano::Forward::kGdpPieceTokens}) {
        std::mt19937 generator(static_cast<std::uint32_t>(t));
        std::normal_distribution<float> normal;
        std::vector<std::uint16_t> values(static_cast<std::size_t>(nano::Geometry::hidden) *
                                          static_cast<std::size_t>(t));
        for (std::uint16_t& value : values) {
            value =
                static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(normal(generator)) >> 16U);
        }
        ninfer::DeviceBuffer input(values.size() * sizeof(values[0]));
        input.copy_from_host(values.data(), input.bytes);
        const ninfer::Tensor x(input.p, ninfer::DType::BF16, {nano::Geometry::hidden, t});
        const GdpRun whole  = run_gdp(*weights, x, t, stream);
        const GdpRun pieces = run_gdp(*weights, x, nano::Forward::kGdpPieceTokens, stream);
        const auto expect   = [&](const char* what, const std::vector<std::uint8_t>& got,
                                  const std::vector<std::uint8_t>& want) {
            if (got == want) { return; }
            std::cerr << "FAIL: pieces of " << t << " columns: the " << what << " differ\n";
            ++failures;
        };
        expect("gate projections", pieces.projection, whole.projection);
        expect("outputs", pieces.out, whole.out);
        expect("recurrent states", pieces.state, whole.state);
        expect("convolution windows", pieces.window, whole.window);
        // Zeros everywhere would compare equal.
        if (std::ranges::all_of(whole.out, [](std::uint8_t byte) { return byte == 0; })) {
            std::cerr << "FAIL: pieces of " << t << " columns: the outputs are all zero\n";
            ++failures;
        }
    }
    return failures;
}

} // namespace

int main() {
    const char* weights = std::getenv("NINFER_MISTRAL5_NANO_WEIGHTS");
    if (weights == nullptr || *weights == '\0') {
        std::cout << "skip: set NINFER_MISTRAL5_NANO_WEIGHTS\n";
        return 77;
    }
    // Before the first CUDA call: with the default 8 hardware queues a stream could share one with
    // a held fold and wait for it by accident, which would hide a missing wait.
    if (setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32", 0) != 0) {
        std::perror("setenv");
        return 1;
    }
    try {
        ninfer::DeviceContext device(0);
        const ninfer::artifact::Reader reader(weights);
        const nano::LoadedModel model(reader, device);
        nano::ProgramOptions options;
        options.lanes          = 3;
        options.context_tokens = static_cast<std::int32_t>(kReserve);
        // One step takes the longest prompt of open_all.
        options.prefill_chunk_tokens =
            static_cast<std::int32_t>(kProse.size()) + nano::kMaxLanes / 2;
        options.expert_host_bytes = kExpertHostBytes;
        SoloReferences references;
        const Trace& solo = references.prose;
        int failures      = pieces_case(model, device.stream);
        {
            nano::Program program(model, options, device);
            references = solo_references(program, device.stream);
            failures += batched_case(program, references, device.stream);
            failures += fork_case(program, solo, device.stream);
            failures += reuse_case(program, solo, device.stream);
        }
        nano::ProgramOptions widest = options;
        widest.lanes                = nano::kMaxLanes;
        {
            nano::Program program(model, widest, device);
            failures += batched_case(program, references, device.stream);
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
            failures += mtp_case(program, references, device.stream);
            failures += discard_case(program, solo, device.stream);
            failures += settle_case(program, device.stream);
        }
        {
            widest.draft_tokens    = options.draft_tokens;
            widest.draft_selection = options.draft_selection;
            nano::Program program(model, widest, device);
            failures += mtp_case(program, references, device.stream);
            failures += settle_case(program, device.stream);
        }
        // The rounds' logits from the MXFP8 head, rescored: rounds of up to kRescoreMaxColumns
        // columns and, on every lane, wider ones, which keep the BF16 head.
        for (const nano::ProgramOptions* head : {&options, &widest}) {
            nano::ProgramOptions rescored = *head;
            rescored.output_head          = ninfer::OutputHead::Mxfp8Rescore;
            nano::Program program(model, rescored, device);
            std::cout << "with the MXFP8 output head, " << rescored.lanes << " lanes\n";
            failures += mtp_case(program, references, device.stream);
            failures += discard_case(program, solo, device.stream);
            failures += settle_case(program, device.stream);
        }
        // The MXFP8 copy as the only head, with its own solo continuations as the references.
        SoloReferences plain_references;
        {
            nano::ProgramOptions plain = options;
            plain.draft_tokens         = 0;
            plain.output_head          = ninfer::OutputHead::Mxfp8;
            nano::Program program(model, plain, device);
            std::cout << "with the MXFP8 output head alone, without the drafter\n";
            plain_references = solo_references(program, device.stream);
            failures += batched_case(program, plain_references, device.stream);
            failures += head_decode_case(plain_references, references);
        }
        for (const std::int32_t lanes : {1, 16, nano::kMaxLanes}) {
            nano::ProgramOptions plain = options;
            plain.lanes                = lanes;
            plain.output_head          = ninfer::OutputHead::Mxfp8;
            nano::Program program(model, plain, device);
            std::cout << "with the MXFP8 output head alone, " << plain.lanes << " lanes\n";
            failures += mtp_case(program, plain_references, device.stream);
            failures += discard_case(program, plain_references.prose, device.stream);
            // settle keeps a lane for its fork and discards the second row of a round.
            if (lanes >= 3) { failures += settle_case(program, device.stream); }
            failures += head_case(program, model, device.stream);
        }
        failures += score_case(model, options, device);
        {
            nano::ProgramOptions adaptive = options;
            adaptive.draft_selection      = nano::DraftSelection::Adaptive;
            nano::Program program(model, adaptive, device);
            failures += adaptive_case(program, solo, device.stream);
            failures += forced_case(program, solo, device.stream);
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
