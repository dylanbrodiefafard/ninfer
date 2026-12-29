// State::fold_round on a stream that has not reached it yet: whatever the State does next with a
// folded slot on another stream waits for the fold. Each case holds the fold's stream with a host
// function, calls one State function on the main stream and checks that the main stream does not
// finish until the fold may run, and that the lanes then hold what the same calls leave on one
// stream. Needs a CUDA device and no artifact: slots and records are random.

#include "targets/mistral5/impl/runtime/state.h"

#include "core/arena.h"
#include "core/cuda_handles.h"
#include "core/device.h"
#include "ninfer/ops/dsa.h"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

namespace nano = ninfer::targets::mistral5_nano;
using Bytes    = std::vector<std::byte>;

constexpr std::int32_t kLanes  = 3;
constexpr std::int32_t kWidth  = 4;
constexpr std::int32_t kTokens = ninfer::ops::kDsaPageTokens;
// Far longer than any State function's work takes on an idle device.
constexpr std::chrono::milliseconds kHeld{50};

// Keeps a stream from advancing until release(), which the destructor calls.
class Gate {
public:
    explicit Gate(cudaStream_t stream) : stream_(stream) {
        CUDA_CHECK(cudaLaunchHostFunc(
            stream, [](void* open) { static_cast<std::atomic<bool>*>(open)->wait(false); },
            &open_));
    }

    ~Gate() {
        release();
        static_cast<void>(cudaStreamSynchronize(stream_));
    }

    Gate(const Gate&)            = delete;
    Gate& operator=(const Gate&) = delete;

    void release() {
        open_ = true;
        open_.notify_all();
    }

private:
    cudaStream_t stream_;
    std::atomic<bool> open_{false};
};

template <class T>
void fill_random(const ninfer::Tensor& tensor, float low, float high, std::mt19937& random) {
    std::uniform_real_distribution<float> uniform(low, high);
    std::vector<T> values(static_cast<std::size_t>(tensor.numel()));
    for (T& value : values) {
        const float x = uniform(random);
        // A BF16 value is the upper half of the FP32 one.
        if constexpr (sizeof(T) == sizeof(float)) {
            value = x;
        } else {
            std::uint32_t word = 0;
            std::memcpy(&word, &x, sizeof(word));
            value = static_cast<T>(word >> 16);
        }
    }
    CUDA_CHECK(cudaMemcpy(tensor.data, values.data(), tensor.bytes(), cudaMemcpyHostToDevice));
}

// New random slots for every lane.
void fill_slots(nano::State& state, std::uint32_t seed) {
    std::mt19937 random(seed);
    for (std::int32_t lane = 0; lane < state.lanes(); ++lane) {
        if (!state.is_open(lane)) { continue; }
        for (std::int32_t block = 0; block < nano::Geometry::gdp_blocks; ++block) {
            fill_random<std::uint16_t>(state.gdp_convolution(block, lane), -1.0F, 1.0F, random);
            fill_random<float>(state.gdp_recurrent(block, lane), -1.0F, 1.0F, random);
        }
    }
}

void fill_records(nano::State& state) {
    std::mt19937 random(7);
    for (std::int32_t block = 0; block < nano::Geometry::gdp_blocks; ++block) {
        const nano::State::RoundRecords records = state.round_records(block, 2 * kWidth);
        fill_random<std::uint16_t>(records.input, -1.0F, 1.0F, random);
        fill_random<std::uint16_t>(records.key, -0.1F, 0.1F, random);
        fill_random<std::uint16_t>(records.value, -1.0F, 1.0F, random);
        fill_random<float>(records.decay, -0.5F, 0.0F, random); // a log-decay
        fill_random<float>(records.beta, 0.0F, 0.5F, random);
    }
}

// One State function, called on `stream` after the fold.
struct Case {
    const char* name;
    std::function<void(nano::State&, cudaStream_t)> run;
};

class Lanes {
public:
    Lanes(nano::State& state, cudaStream_t stream) : state_(state), stream_(stream) {}

    // The GDP slots of every open lane, on an idle device.
    [[nodiscard]] Bytes read() {
        Bytes all;
        for (std::int32_t lane = 0; lane < state_.lanes(); ++lane) {
            if (!state_.is_open(lane)) { continue; }
            for (std::int32_t block = 0; block < nano::Geometry::gdp_blocks; ++block) {
                append(all, state_.gdp_convolution(block, lane));
                append(all, state_.gdp_recurrent(block, lane));
            }
        }
        return all;
    }

    // Lanes 0 and 1 open with random slots, lane 2 open and zero.
    void reset() {
        for (std::int32_t lane = 0; lane < state_.lanes(); ++lane) {
            if (state_.is_open(lane)) { state_.close(lane, stream_); }
        }
        for (std::int32_t lane = 0; lane < state_.lanes(); ++lane) {
            if (state_.open(kTokens, stream_) != lane) { throw std::runtime_error("no lane"); }
            state_.advance(lane, 1);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        fill_slots(state_, 1);
    }

private:
    static void append(Bytes& all, const ninfer::Tensor& tensor) {
        const std::size_t begin = all.size();
        all.resize(begin + tensor.bytes());
        CUDA_CHECK(
            cudaMemcpy(all.data() + begin, tensor.data, tensor.bytes(), cudaMemcpyDeviceToHost));
    }

    nano::State& state_;
    cudaStream_t stream_;
};

constexpr std::array<ninfer::ops::GdpFoldRow, 2> kFold{
    ninfer::ops::GdpFoldRow{.state_slot = 0, .record_row = 0, .columns = 3},
    ninfer::ops::GdpFoldRow{.state_slot = 1, .record_row = 1, .columns = kWidth}};

} // namespace

int main() {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            std::cout << "skip: no CUDA device\n";
            return 77;
        }
        ninfer::DeviceContext device(0);
        nano::State state(kLanes, kTokens, std::int64_t{kLanes} * kTokens,
                          nano::MtpExecution::Enabled);
        const ninfer::CudaStream apart;
        Lanes lanes(state, device.stream);
        fill_records(state);

        // An image other than lane 0's current state, for unpack; what pack writes is compared too.
        ninfer::PinnedHostBuffer source(state.continuation_bytes());
        ninfer::PinnedHostBuffer packed(state.continuation_bytes());
        lanes.reset();
        fill_slots(state, 2);
        state.pack_continuation(0, source.data(), device.stream);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));

        const std::array<Case, 6> cases{{
            {"pack_continuation",
             [&](nano::State& s, cudaStream_t stream) {
                 s.pack_continuation(0, packed.data(), stream);
             }},
            {"unpack_continuation",
             [&](nano::State& s, cudaStream_t stream) {
                 s.unpack_continuation(0, source.data(), stream);
             }},
            {"copy_prefix",
             [](nano::State& s, cudaStream_t stream) { s.copy_prefix(2, 1, 1, stream); }},
            {"close and open",
             [](nano::State& s, cudaStream_t stream) {
                 s.close(1, stream);
                 if (s.open(kTokens, stream) != 1) { throw std::runtime_error("no lane"); }
             }},
            {"another fold",
             [](nano::State& s, cudaStream_t stream) { s.fold_round(kWidth, kFold, stream); }},
            {"join_fold", [](nano::State& s, cudaStream_t stream) { s.join_fold(stream); }},
        }};
        int failures = 0;
        for (const Case& test : cases) {
            std::memset(packed.data(), 0, packed.size());
            lanes.reset();
            const Bytes before = lanes.read();
            state.fold_round(kWidth, kFold, device.stream);
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            const bool folds = lanes.read() != before;
            test.run(state, device.stream);
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            const Bytes want = lanes.read();
            const Bytes image(static_cast<const std::byte*>(packed.data()),
                              static_cast<const std::byte*>(packed.data()) + packed.size());

            std::memset(packed.data(), 0, packed.size());
            lanes.reset();
            bool waited = false;
            {
                Gate gate(apart.get());
                state.fold_round(kWidth, kFold, apart.get());
                test.run(state, device.stream);
                std::this_thread::sleep_for(kHeld);
                const cudaError_t status = cudaStreamQuery(device.stream);
                if (status != cudaErrorNotReady) { CUDA_CHECK(status); }
                waited = status == cudaErrorNotReady;
                gate.release();
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
            }
            const bool same   = lanes.read() == want &&
                                std::memcmp(packed.data(), image.data(), packed.size()) == 0;
            const bool passed = folds && waited && same;
            std::cout << (passed ? "ok " : "FAIL ") << test.name
                      << (folds ? "" : ": the fold changed no slot")
                      << (waited ? "" : ": it did not wait for the fold")
                      << (same ? "" : ": the lanes differ") << '\n';
            failures += passed ? 0 : 1;
        }
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
