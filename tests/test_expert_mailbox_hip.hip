#include "core/expert_mailbox.h"
#include "expert_mailbox_word_fuzz.h"

#include <hip/hip_runtime.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <string>

// One CTA of 256 independent lanes checks every transported word, including odd-count metadata
// tails, and writes a nonce-bearing output in place into the response payload (out is the slot's
// HIP partial alias), as the helper Op does. With a non-null flag it then publishes the response
// as the Op's completion signal does: the barrier orders every lane's stores before the leader's
// system-scope release store of *value into *flag. bad is an AMD-local atomic counter.
__global__ void nonce(const void* x, const void* ids, const void* weights, void* out,
                      const std::uint32_t* count, std::uint64_t* flag, const std::uint64_t* value,
                      std::uint32_t* bad) {
    const auto n      = *count;
    const auto* input = static_cast<const std::uint32_t*>(x);
    const auto seed   = n == 0 ? 0U : input[0];
    for (std::uint32_t i = threadIdx.x; i < n * 1280; i += blockDim.x) {
        if (input[i] != (seed ^ i)) { atomicAdd(bad, 1U); }
    }
    for (std::uint32_t i = threadIdx.x; i < n * 10; i += blockDim.x) {
        if (static_cast<const std::uint32_t*>(ids)[i] != (seed ^ i ^ 0x12340000U)) {
            atomicAdd(bad, 1U);
        }
        if (static_cast<const std::uint32_t*>(weights)[i] != (seed ^ i ^ 0x56780000U)) {
            atomicAdd(bad, 1U);
        }
    }
    for (std::uint32_t i = threadIdx.x; i < n * 1280; i += blockDim.x) {
        static_cast<std::uint32_t*>(out)[i] = seed ^ i ^ 0xa5a5a5a5U;
    }
    __syncthreads();
    if (threadIdx.x == 0 && flag != nullptr) {
        __hip_atomic_store(flag, *value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// A single lane introduces a bounded helper delay without modifying transport flags.
__global__ void delay(std::uint64_t ticks) {
    const auto start = static_cast<std::uint64_t>(wall_clock64());
    while (static_cast<std::uint64_t>(wall_clock64()) - start < ticks) {
        __builtin_amdgcn_s_sleep(1);
    }
}

void mailbox_test_nonce(const void* x, const void* ids, const void* weights, void* out,
                        const std::uint32_t* count, std::uint64_t* flag, const std::uint64_t* value,
                        std::uint32_t* bad, const ninfer::HipStream& stream) {
    nonce<<<1, 256, 0, static_cast<hipStream_t>(stream.get())>>>(x, ids, weights, out, count, flag,
                                                                 value, bad);
    const auto status = hipGetLastError();
    if (status != hipSuccess) {
        throw ninfer::HipError(std::string("nonce launch: ") + hipGetErrorString(status));
    }
}

// One CTA. Nano's prefill stand-in for the expert Op: FP32-sized word i of answer row r is word
// i % 384 of the row's BF16 [768] activations XOR one id and one weight of the row, the request
// seed and i, so a plane of another request or row shows. n is *count (0 after a failure).
__global__ void nano_answer(const std::uint32_t* x, const std::uint32_t* ids,
                            const std::uint32_t* weights, std::uint32_t* y,
                            const std::uint32_t* count, std::uint32_t seed, bool finite) {
    constexpr std::uint32_t kX = 384, kRoutes = 10, kY = 768;
    for (std::uint32_t w = threadIdx.x; w < *count * kY; w += blockDim.x) {
        const std::uint32_t row = w / kY, i = w % kY;
        const auto bits = x[row * kX + i % kX] ^ ids[row * kRoutes + i % kRoutes] ^
                          weights[row * kRoutes + i / kRoutes % kRoutes] ^ (seed << 20U) ^ i;
        y[w]            = finite ? (bits & 0x807fffffU) | 0x3f000000U : bits;
    }
}

void mailbox_test_nano_answer(const void* x, const void* ids, const void* weights, void* y,
                              const std::uint32_t* count, std::uint32_t seed,
                              const ninfer::HipStream& stream, bool finite) {
    nano_answer<<<1, 256, 0, static_cast<hipStream_t>(stream.get())>>>(
        static_cast<const std::uint32_t*>(x), static_cast<const std::uint32_t*>(ids),
        static_cast<const std::uint32_t*>(weights), static_cast<std::uint32_t*>(y), count, seed,
        finite);
    if (hipGetLastError() != hipSuccess) { throw ninfer::HipError("nano answer launch failed"); }
}

// Single-writer injected runtime failure, before any real packet processing.
__global__ void inject_failure(ninfer::ExpertMailboxView view) {
    view.failure->side     = ninfer::ExpertWireSide::Hip;
    view.failure->sequence = view.control->sequence;
    view.failure->layer    = 0;
    view.failure->ring     = view.ring;
    __hip_atomic_store(reinterpret_cast<std::uint32_t*>(&view.failure->code),
                       static_cast<std::uint32_t>(ninfer::ExpertWireError::Helper),
                       __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

void mailbox_test_fail(ninfer::ExpertMailboxView view, const ninfer::HipStream& stream) {
    inject_failure<<<1, 1, 0, static_cast<hipStream_t>(stream.get())>>>(view);
    if (hipGetLastError() != hipSuccess) {
        throw ninfer::HipError("nonce failure injection launch failed");
    }
}

void mailbox_test_delay(const ninfer::HipStream& stream, std::chrono::milliseconds hold) {
    int device = 0, rate = 0;
    auto status = hipGetDevice(&device);
    if (status == hipSuccess) {
        status = hipDeviceGetAttribute(&rate, hipDeviceAttributeWallClockRate, device);
    }
    if (status != hipSuccess || rate <= 0) { throw ninfer::HipError("nonce clock query failed"); }
    delay<<<1, 1, 0, static_cast<hipStream_t>(stream.get())>>>(
        static_cast<std::uint64_t>(rate) * static_cast<std::uint64_t>(hold.count()));
    status = hipGetLastError();
    if (status != hipSuccess) { throw ninfer::HipError("nonce delay launch failed"); }
}

// One thread keeps a response queued until the host cancels this round. The bound keeps the
// stream joinable even if the test fails before writing the cancellation line.
__global__ void wait_for_cancel(ninfer::ExpertWireLines view, std::uint64_t ticks) {
    const auto sequence = view.control->sequence;
    const auto start    = static_cast<std::uint64_t>(wall_clock64());
    while (__hip_atomic_load(&view.cancellation->sequence, __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_SYSTEM) != sequence &&
           static_cast<std::uint64_t>(wall_clock64()) - start < ticks) {
        __builtin_amdgcn_s_sleep(1);
    }
}

void mailbox_test_wait_for_cancel(ninfer::ExpertPrefillView view, const ninfer::HipStream& stream) {
    stream.bind();
    int device = 0, rate = 0;
    auto status = hipGetDevice(&device);
    if (status == hipSuccess) {
        status = hipDeviceGetAttribute(&rate, hipDeviceAttributeWallClockRate, device);
    }
    if (status != hipSuccess || rate <= 0) {
        throw ninfer::HipError("prefill cancel clock query failed");
    }
    wait_for_cancel<<<1, 1, 0, static_cast<hipStream_t>(stream.get())>>>(
        view, static_cast<std::uint64_t>(rate) * 5000);
    if (hipGetLastError() != hipSuccess) {
        throw ninfer::HipError("prefill cancel gate launch failed");
    }
}

// One CTA. The prefill test's stand-in for the expert Op: result word i of the n imported BF16
// rows (1280 words per row) is the activation word XOR seed. n is *count (0 after a failure).
__global__ void prefill_echo(const std::uint32_t* x, std::uint32_t* out, const std::uint32_t* count,
                             std::uint32_t seed) {
    for (std::uint32_t i = threadIdx.x; i < *count * 1280; i += blockDim.x) {
        out[i] = x[i] ^ seed;
    }
}

void mailbox_test_prefill_echo(const void* x, void* out, const std::uint32_t* count,
                               std::uint32_t seed, const ninfer::HipStream& stream) {
    prefill_echo<<<1, 256, 0, static_cast<hipStream_t>(stream.get())>>>(
        static_cast<const std::uint32_t*>(x), static_cast<std::uint32_t*>(out), count, seed);
    if (hipGetLastError() != hipSuccess) { throw ninfer::HipError("prefill echo launch failed"); }
}

namespace {
using ninfer::mailbox_fuzz::FuzzResult;

std::uint64_t wall_clock_ticks_per_second(const ninfer::HipStream& stream) {
    stream.bind();
    int device = 0, rate_khz = 0;
    auto status = hipGetDevice(&device);
    if (status == hipSuccess) {
        status = hipDeviceGetAttribute(&rate_khz, hipDeviceAttributeWallClockRate, device);
    }
    if (status != hipSuccess || rate_khz <= 0) {
        throw ninfer::HipError("fuzz clock query failed");
    }
    return static_cast<std::uint64_t>(rate_khz) * 1000;
}

// One thread: publishes writer steps 0, 1, ... into *word with system-scope release stores, as the
// helper Op's completion signal does, until `duration_ticks` pass, then release-stores 1 into
// *stop and writes the number of steps to *steps (device memory).
__global__ void fuzz_writer(std::uint64_t* word, std::uint64_t* stop, std::uint64_t duration_ticks,
                            std::uint64_t* steps) {
    const auto start   = static_cast<std::uint64_t>(wall_clock64());
    std::uint64_t step = 0;
    for (; step < ninfer::mailbox_fuzz::kFuzzMaxSteps &&
           static_cast<std::uint64_t>(wall_clock64()) - start < duration_ticks;
         ++step) {
        __hip_atomic_store(word, ninfer::mailbox_fuzz::fuzz_word(step), __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __hip_atomic_store(stop, std::uint64_t{1}, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    *steps = step;
}

// One thread: polls *word with relaxed system-scope loads, as the request import does, issuing the
// stop-flag load with each, until it sees the stop flag (then one last read) or `timeout_ticks`
// pass. Classifies every changed value (FuzzResult).
__global__ void fuzz_reader(const std::uint64_t* word, const std::uint64_t* stop,
                            std::uint64_t timeout_ticks, FuzzResult* result) {
    const auto start = static_cast<std::uint64_t>(wall_clock64());
    FuzzResult r{};
    std::uint64_t last  = 0;
    std::int64_t newest = -2;
    for (bool done = false;;) {
        const auto seen = __hip_atomic_load(word, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        const auto flag = __hip_atomic_load(stop, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        ++r.reads;
        if (seen != last) {
            ++r.changes;
            const std::int64_t step = ninfer::mailbox_fuzz::fuzz_step(seen);
            if (step == -1) {
                ++r.tears;
            } else if (step < newest) {
                ++r.regressions;
            } else {
                r.skips += step > newest + 1 ? 1 : 0;
                newest = step;
            }
            last = seen;
        }
        if (done) { break; }
        done = flag != 0;
        if (static_cast<std::uint64_t>(wall_clock64()) - start >= timeout_ticks) {
            r.timed_out = 1;
            break;
        }
    }
    *result = r;
}
} // namespace

void mailbox_test_fuzz_writer(std::uint64_t* word, std::uint64_t* stop, double seconds,
                              std::uint64_t* steps, const ninfer::HipStream& stream) {
    const auto ticks = static_cast<std::uint64_t>(
        seconds * static_cast<double>(wall_clock_ticks_per_second(stream)));
    fuzz_writer<<<1, 1, 0, static_cast<hipStream_t>(stream.get())>>>(word, stop, ticks, steps);
    if (hipGetLastError() != hipSuccess) { throw ninfer::HipError("fuzz writer launch failed"); }
}

void mailbox_test_fuzz_reader(const std::uint64_t* word, const std::uint64_t* stop,
                              double timeout_seconds, FuzzResult* result,
                              const ninfer::HipStream& stream) {
    const auto ticks = static_cast<std::uint64_t>(
        timeout_seconds * static_cast<double>(wall_clock_ticks_per_second(stream)));
    fuzz_reader<<<1, 1, 0, static_cast<hipStream_t>(stream.get())>>>(word, stop, ticks, result);
    if (hipGetLastError() != hipSuccess) { throw ninfer::HipError("fuzz reader launch failed"); }
}

// Keeps the R9700's link busy until `stop`: alternating 64 MiB host-to-device and device-to-host
// copies between pinned host memory and VRAM on `stream`, one direction at a time.
void mailbox_test_hip_copy_loop(const std::atomic<bool>& stop, const ninfer::HipStream& stream) {
    constexpr std::size_t kBytes = std::size_t{64} << 20;
    stream.bind();
    const ninfer::HipPinnedBuffer host(kBytes);
    const ninfer::HipBuffer device(kBytes);
    const auto queue = static_cast<hipStream_t>(stream.get());
    for (bool upload = true; !stop.load(std::memory_order_relaxed); upload = !upload) {
        auto status =
            upload
                ? hipMemcpyAsync(device.data(), host.data(), kBytes, hipMemcpyHostToDevice, queue)
                : hipMemcpyAsync(host.data(), device.data(), kBytes, hipMemcpyDeviceToHost, queue);
        if (status == hipSuccess) { status = hipStreamSynchronize(queue); }
        if (status != hipSuccess) {
            throw ninfer::HipError(std::string("fuzz copy loop: ") + hipGetErrorString(status));
        }
    }
}
