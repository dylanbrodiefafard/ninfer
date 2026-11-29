#include "ninfer/ops/speculative_round.h"
#include "ops/op_tester.h"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

// Product shape: the 248320-row count pool of 12 lanes.
constexpr std::int32_t kVocab = 248320;
constexpr std::int32_t kLanes = 12;

// One round's rows as the caller stages them.
struct Round {
    std::int32_t width = 1;
    std::vector<std::int32_t> tokens; // [W,B], row-major by row
    std::vector<std::int32_t> produced, published, enabled, lanes;
};

// Independent oracle: subtract one per unpublished produced token of every enabled row.
void apply_oracle(const Round& round, std::vector<std::int32_t>& counts) {
    for (std::size_t row = 0; row < round.lanes.size(); ++row) {
        if (round.enabled[row] == 0) { continue; }
        for (std::int32_t column = round.published[row]; column < round.produced[row]; ++column) {
            const auto token = round.tokens[row * static_cast<std::size_t>(round.width) +
                                            static_cast<std::size_t>(column)];
            --counts[static_cast<std::size_t>(round.lanes[row]) * kVocab +
                     static_cast<std::size_t>(token)];
        }
    }
}

// Counts that cover every increment a round could undo: each lane's column starts at 5 for the
// tokens the rounds use and at 0 elsewhere, so an undo of an unproduced token would show.
std::vector<std::int32_t> initial_counts(const std::vector<Round>& rounds) {
    std::vector<std::int32_t> counts(static_cast<std::size_t>(kVocab) * kLanes, 0);
    for (const Round& round : rounds) {
        for (std::size_t row = 0; row < round.lanes.size(); ++row) {
            for (std::int32_t column = 0; column < round.width; ++column) {
                const auto token = round.tokens[row * static_cast<std::size_t>(round.width) +
                                                static_cast<std::size_t>(column)];
                counts[static_cast<std::size_t>(round.lanes[row]) * kVocab +
                       static_cast<std::size_t>(token)] = 5;
            }
        }
    }
    return counts;
}

// Rows cover: a disabled row; nothing published (cancellation); a partial prefix; a full
// publication (no-op); a repeated token in one row; and two rows of one lane.
Round chain_round() {
    Round round;
    round.width  = 6;
    round.tokens = {
        11,     12,     13, 14,     15, 16, // row 0: disabled
        21,     22,     23, 24,     25, 26, // row 1: published 0 of 4
        31,     32,     33, 34,     35, 36, // row 2: published 2 of 6
        41,     42,     43, 44,     45, 46, // row 3: published 3 of 3
        248076, 248076, 51, 248076, 52, 53, // row 4: published 1 of 5, repeats
        61,     62,     63, 64,     65, 66, // row 5: lane 2 again, published 4 of 6
    };
    round.produced  = {6, 4, 6, 3, 5, 6};
    round.published = {1, 0, 2, 3, 1, 4};
    round.enabled   = {0, 1, 1, 1, 1, 1};
    round.lanes     = {7, 0, 2, 11, 5, 2};
    return round;
}

// K0: one produced token per row, cancelled or published.
Round k0_round() {
    Round round;
    round.width     = 1;
    round.tokens    = {101, 102, 103};
    round.produced  = {1, 1, 1};
    round.published = {0, 1, 0};
    round.enabled   = {1, 1, 1};
    round.lanes     = {3, 4, 9};
    return round;
}

struct DeviceRound {
    DeviceBuffer tokens, produced, published, enabled, lanes;
};

DeviceRound upload(const Round& round) {
    return {to_device(round.tokens), to_device(round.produced), to_device(round.published),
            to_device(round.enabled), to_device(round.lanes)};
}

void copy_into(DeviceRound& device, const Round& round) {
    device.tokens.copy_from_host(round.tokens.data(), round.tokens.size() * sizeof(std::int32_t));
    device.produced.copy_from_host(round.produced.data(),
                                   round.produced.size() * sizeof(std::int32_t));
    device.published.copy_from_host(round.published.data(),
                                    round.published.size() * sizeof(std::int32_t));
    device.enabled.copy_from_host(round.enabled.data(),
                                  round.enabled.size() * sizeof(std::int32_t));
    device.lanes.copy_from_host(round.lanes.data(), round.lanes.size() * sizeof(std::int32_t));
}

void launch(const DeviceRound& device, std::int32_t width, std::int32_t batch, DeviceBuffer& counts,
            cudaStream_t stream) {
    const Tensor tokens(device.tokens.p, DType::I32, {width, batch});
    const Tensor produced(device.produced.p, DType::I32, {batch});
    const Tensor published(device.published.p, DType::I32, {batch});
    const Tensor enabled(device.enabled.p, DType::I32, {batch});
    const Tensor lanes(device.lanes.p, DType::I32, {batch});
    Tensor pool(counts.p, DType::I32, {kVocab, kLanes});
    ops::speculative_rollback_token_counts(tokens, produced, published, enabled, lanes, pool,
                                           stream);
}

int run_eager(const Round& round, const std::string& label) {
    std::vector<std::int32_t> expected = initial_counts({round});
    DeviceBuffer counts                = to_device(expected);
    const DeviceRound device           = upload(round);
    launch(device, round.width, static_cast<std::int32_t>(round.lanes.size()), counts, nullptr);
    cuda_synchronize();
    apply_oracle(round, expected);
    return verify_exact(label.c_str(), from_device<std::int32_t>(counts, expected.size()),
                        expected);
}

// One captured launch replays three rounds whose device inputs change between replays: the
// published prefixes, enables and lanes are read at run time, not frozen at capture.
int run_graph_replay() {
    Round first      = chain_round();
    Round second     = first;
    second.published = {0, 4, 6, 0, 5, 2};
    second.enabled   = {1, 1, 0, 1, 1, 1};
    Round third      = first;
    third.lanes      = {1, 3, 6, 8, 10, 4};

    std::vector<std::int32_t> expected = initial_counts({first, second, third});
    DeviceBuffer counts                = to_device(expected);
    DeviceRound device                 = upload(first);
    cudaStream_t stream                = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    cudaGraph_t graph    = nullptr;
    cudaGraphExec_t exec = nullptr;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    launch(device, first.width, static_cast<std::int32_t>(first.lanes.size()), counts, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
    cuda_check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");

    int failures = 0;
    for (const Round* round : {&first, &second, &third}) {
        copy_into(device, *round);
        cuda_check(cudaGraphLaunch(exec, stream), "graph launch");
        cuda_synchronize(stream);
        apply_oracle(*round, expected);
        failures += verify_exact("count rollback graph replay",
                                 from_device<std::int32_t>(counts, expected.size()), expected);
    }
    cuda_check(cudaGraphExecDestroy(exec), "graph exec destroy");
    cuda_check(cudaGraphDestroy(graph), "graph destroy");
    cuda_check(cudaStreamDestroy(stream), "stream destroy");
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cerr << "FAIL: no usable CUDA device\n";
        return 1;
    }
    int failures = 0;
    failures += run_eager(chain_round(), "count rollback chain rows");
    failures += run_eager(k0_round(), "count rollback K0 rows");
    failures += run_graph_replay();
    std::cout << (failures ? "FAIL" : "OK") << " speculative_rollback_token_counts\n";
    return failures ? 1 : 0;
}
