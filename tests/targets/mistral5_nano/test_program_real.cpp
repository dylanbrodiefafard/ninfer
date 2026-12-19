// Mistral 5 Nano Program on the real artifact (plans/mistral5-nano.md, Section 7.1): the lane
// lifecycle the Engine adapter drives, checked through the lanes' retained tail logits.
//
//   batched   A lane decoding teacher-forced among other lanes (one round of B = 3 columns, the
//             snapshot GDP and convolution routes and B-column routed experts) follows the solo
//             lane's distributions (one column, the in-place routes): the same argmax at every
//             step and logits within a bounded difference. The two routes differ in reduction
//             order, so the criterion is behavioral, not bitwise.
//   fork      A lane forked by State::copy_prefix and reuse_lane continues exactly as its
//             source: bitwise equal tail logits at every step of equal solo rounds.
//   reuse     A lane rewound to its prompt frontier from a packed continuation image (reuse_lane
//             after decoding past it) repeats its first continuation bitwise.
//
// Exit 77 when NINFER_MISTRAL5_NANO_WEIGHTS is unset.

#include "targets/mistral5/impl/runtime/program.h"

#include NINFER_MISTRAL5_LEAF_MODEL

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <optional>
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
// Batched-against-solo bound on a step's largest logit difference, in units of the solo step's
// largest logit magnitude: about five BF16 steps at that magnitude (the routes measure 0.0075).
constexpr double kBatchedRelativeBound = 0.02;

using Logits = std::vector<std::uint16_t>; // one BF16 tail-logit column

struct Trace {
    std::vector<std::int32_t> tokens; // the sampled token after each step, the first from prefill
    std::vector<Logits> logits;       // the tail logits each token was sampled from
};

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

// The solo greedy continuation of the prose prompt, the reference of every case.
Trace solo_reference(nano::Program& program, cudaStream_t stream) {
    Trace trace;
    const nano::Lane lane = open_prompt(program, kProse, trace, stream);
    decode_solo(program, lane, trace, stream);
    program.close_lane(lane);
    return trace;
}

int batched_case(nano::Program& program, const Trace& solo, cudaStream_t stream) {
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
        for (std::size_t step = 0; step < solo.logits.size(); ++step) {
            const Logits& want = solo.logits[step];
            const Logits& got  = trace->logits[step];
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
    forked.logits.push_back(tail_logits(program, *to, stream));
    decode_solo(program, from, source, stream);
    decode_solo(program, *to, forked, stream);
    program.close_lane(from);
    program.close_lane(*to);
    return expect_bitwise("solo repeat", source, solo) + expect_bitwise("fork", forked, solo);
}

int reuse_case(nano::Program& program, const Trace& solo, cudaStream_t stream) {
    Trace first;
    const nano::Lane lane = open_prompt(program, kProse, first, stream);
    ninfer::PinnedHostBuffer image(nano::State::continuation_bytes());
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
        nano::Program program(model, options, device);
        const Trace solo = solo_reference(program, device.stream);
        int failures     = 0;
        failures += batched_case(program, solo, device.stream);
        failures += fork_case(program, solo, device.stream);
        failures += reuse_case(program, solo, device.stream);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " mistral5_nano program\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
