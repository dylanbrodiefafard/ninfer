// The DeepSeek-V4.1-Flash decode-round mask exchange on the GPU, without the model: a stand-in
// forward (device memsets) runs on the compute stream while the host node fills the bitsets, and
// only the consumer (a device-to-host copy in place of sampling) waits for them.
//
//   - eager and captured rounds deliver every masked row's bitset to its device row;
//   - a captured graph reads the binding at replay: two replays with different fills and
//     masked rows deliver their own bitsets, and a row without a mask keeps no stale claim;
//   - a fill that throws fails its row only: the row's bitset is unrestricted (all ones), its
//     error is reported, and the other rows are exact;
//   - the host fill overlaps the stand-in forward: the consumer completes once, not after the
//     sum of the fill and the forward.

#include "targets/deepseek_v4_1_flash/impl/runtime/mask_exchange.h"

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "ninfer/types.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace ds = ninfer::targets::deepseek_v4_1_flash;

constexpr std::size_t kRows  = 4;
constexpr std::size_t kWords = 4040;

int failures = 0;

void check(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

std::uint32_t word(std::size_t round, std::size_t row, std::size_t index) {
    return static_cast<std::uint32_t>(round * 0x01000193U ^ row * 0x9E3779B9U ^ index);
}

struct Rig {
    ninfer::DeviceContext device{0};
    ds::MaskExchange exchange{kRows, kWords, device.host_stream};
    // The stand-in forward's working set and the consumer's host copy of the device rows.
    ninfer::DeviceBuffer scratch{std::size_t{256} << 20};
    ninfer::PinnedHostBuffer readback{kRows * kWords * sizeof(std::uint32_t)};

    // One round: fork the exchange, run `forward_passes` memsets, then wait and read every row.
    void enqueue(std::size_t forward_passes) {
        cudaStream_t s    = device.stream;
        cudaEvent_t ready = exchange.enqueue(s, kRows);
        for (std::size_t pass = 0; pass < forward_passes; ++pass) {
            CUDA_CHECK(cudaMemsetAsync(scratch.p, static_cast<int>(pass), scratch.bytes, s));
        }
        CUDA_CHECK(cudaStreamWaitEvent(s, ready, 0));
        CUDA_CHECK(cudaMemcpyAsync(readback.data(), exchange.device_row(0),
                                   kRows * kWords * sizeof(std::uint32_t), cudaMemcpyDeviceToHost,
                                   s));
    }

    [[nodiscard]] std::span<const std::uint32_t> row(std::size_t r) const {
        return {static_cast<const std::uint32_t*>(readback.data()) + r * kWords, kWords};
    }
};

ds::MaskExchange::Fill fill_round(std::size_t round, std::size_t failing_row) {
    return [round, failing_row](std::size_t row, std::span<std::uint32_t> words) {
        for (std::size_t i = 0; i < words.size(); ++i) { words[i] = word(round, row, i); }
        if (row == failing_row) {
            throw ninfer::RequestError(ninfer::RequestErrorKind::InvalidOutputConstraint,
                                       "no eligible token");
        }
    };
}

void check_round(const Rig& rig, std::size_t round, std::span<const std::uint8_t> masked,
                 std::size_t failing_row, const std::string& label) {
    for (std::size_t r = 0; r < kRows; ++r) {
        if (masked[r] == 0) {
            check(!rig.exchange.errors()[r], label + ": an unmasked row has no error");
            continue;
        }
        const std::span<const std::uint32_t> got = rig.row(r);
        if (r == failing_row) {
            check(std::all_of(got.begin(), got.end(), [](std::uint32_t w) { return w == ~0U; }),
                  label + ": a failed row samples unrestricted");
            bool request_error = false;
            try {
                if (rig.exchange.errors()[r]) { std::rethrow_exception(rig.exchange.errors()[r]); }
            } catch (const ninfer::RequestError&) { request_error = true; }
            check(request_error, label + ": a failed row reports its request error");
            continue;
        }
        bool exact = true;
        for (std::size_t i = 0; i < kWords && exact; ++i) { exact = got[i] == word(round, r, i); }
        check(exact && !rig.exchange.errors()[r], label + ": row " + std::to_string(r) + " exact");
    }
}

} // namespace

int main() {
    Rig rig;
    constexpr std::size_t kNoFailure = kRows;

    // Eager: rows 0, 2 and 3 masked, row 2's fill throws.
    {
        const std::uint8_t masked[kRows] = {1, 0, 1, 1};
        rig.exchange.bind(masked, fill_round(1, 2));
        rig.enqueue(4);
        CUDA_CHECK(cudaStreamSynchronize(rig.device.stream));
        check_round(rig, 1, masked, 2, "eager");
    }

    // Captured once, replayed with two bindings.
    ninfer::DecodeGraphDefinition definition;
    definition.capture(rig.device.stream, [&] { rig.enqueue(4); });
    ninfer::DecodeGraphExecutable graph;
    graph.instantiate(definition);
    graph.upload(rig.device.stream);
    {
        const std::uint8_t masked[kRows] = {1, 1, 1, 1};
        rig.exchange.bind(masked, fill_round(2, kNoFailure));
        graph.launch(rig.device.stream);
        CUDA_CHECK(cudaStreamSynchronize(rig.device.stream));
        check_round(rig, 2, masked, kNoFailure, "replay 1");
    }
    {
        const std::uint8_t masked[kRows] = {0, 1, 0, 1};
        rig.exchange.bind(masked, fill_round(3, 3));
        graph.launch(rig.device.stream);
        CUDA_CHECK(cudaStreamSynchronize(rig.device.stream));
        check_round(rig, 3, masked, 3, "replay 2");
    }

    // Overlap: a 20 ms fill beside a stand-in forward of about the same length finishes well
    // before their sum.
    {
        const auto timed = [&](std::chrono::milliseconds fill_time, std::size_t passes) {
            const std::uint8_t masked[kRows] = {1, 0, 0, 0};
            rig.exchange.bind(masked, [fill_time](std::size_t, std::span<std::uint32_t> words) {
                std::this_thread::sleep_for(fill_time);
                std::fill(words.begin(), words.end(), 0U);
            });
            const auto begin = std::chrono::steady_clock::now();
            rig.enqueue(passes);
            CUDA_CHECK(cudaStreamSynchronize(rig.device.stream));
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                             begin)
                .count();
        };
        static_cast<void>(timed(std::chrono::milliseconds(0), 1));
        // Calibrate the stand-in forward to about 20 ms.
        std::size_t passes = 1;
        while (timed(std::chrono::milliseconds(0), passes) < 20.0 && passes < 4096) { passes *= 2; }
        const double forward = timed(std::chrono::milliseconds(0), passes);
        const double both    = timed(std::chrono::milliseconds(20), passes);
        std::cout << "overlap: forward " << forward << " ms, forward with a 20 ms fill " << both
                  << " ms\n";
        check(both < forward + 20.0 * 0.5, "the host fill overlaps the forward");
    }

    rig.exchange.drain(rig.device.stream);
    std::cout << "deepseek mask exchange failures=" << failures << '\n';
    return failures == 0 ? 0 : 1;
}
